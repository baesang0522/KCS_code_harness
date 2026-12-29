import ast
from itertools import islice
from pathlib import Path

from src.config import MAX_PAGE_ITEMS, MAX_STRUCTURE_BYTES
from src.tools.files import resolve_project_path
from src.tools.languages import detect_language


_JAVA_KINDS = {
    "class_declaration": "class",
    "interface_declaration": "interface",
    "enum_declaration": "enum",
    "record_declaration": "record",
    "annotation_type_declaration": "annotation",
    "method_declaration": "method",
    "constructor_declaration": "constructor",
    "compact_constructor_declaration": "constructor",
    "annotation_type_element_declaration": "annotation_member",
}


def _python_symbols(tree):
    stack = [(tree, "", None)]

    while stack:
        node, scope, scope_kind = stack.pop()

        if isinstance(
            node,
            (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef),
        ):
            if isinstance(node, ast.ClassDef):
                kind = "class"
            else:
                kind = (
                    "method"
                    if scope_kind == "class"
                    else "function"
                )

            name = node.name
            qualified_name = (
                f"{scope}.{name}"
                if scope
                else name
            )

            start_line = min(
                [node.lineno]
                + [item.lineno for item in node.decorator_list]
            )

            yield {
                "name": name,
                "qualified_name": qualified_name,
                "kind": kind,
                "start_line": start_line,
                "end_line": node.end_lineno,
            }

            scope = qualified_name
            scope_kind = kind

        for child in reversed(list(ast.iter_child_nodes(node))):
            stack.append((child, scope, scope_kind))


def _java_symbols(text: str):
    import tree_sitter_java
    from tree_sitter import Language, Parser

    source = text.encode("utf-8")
    parser = Parser(Language(tree_sitter_java.language()))
    tree = parser.parse(source)

    if tree is None:
        raise RuntimeError("Java 구문 트리를 생성하지 못했습니다.")

    if tree.root_node.has_error:
        raise SyntaxError(
            "Java 구문 오류 또는 현재 파서가 지원하지 않는 문법입니다."
        )

    stack = [(tree.root_node, "")]

    while stack:
        node, scope = stack.pop()

        # 익명 클래스 메서드를 바깥 클래스 소속으로 잘못 표시하지 않는다.
        if (
            node.type == "class_body"
            and node.parent is not None
            and node.parent.type in {
                "object_creation_expression",
                "enum_constant",
            }
        ):
            anonymous = (
                f"<anonymous@{node.start_point.row + 1}:"
                f"{node.start_point.column + 1}>"
            )
            scope = (
                f"{scope}.{anonymous}"
                if scope
                else anonymous
            )

        kind = _JAVA_KINDS.get(node.type)

        if kind:
            name_node = node.child_by_field_name("name")

            if name_node is not None:
                name = source[
                    name_node.start_byte:name_node.end_byte
                ].decode("utf-8")

                qualified_name = (
                    f"{scope}.{name}"
                    if scope
                    else name
                )

                start_line = node.start_point.row + 1
                end_line = node.end_point.row + (
                    1 if node.end_point.column > 0 else 0
                )

                yield {
                    "name": name,
                    "qualified_name": qualified_name,
                    "kind": kind,
                    "start_line": start_line,
                    "end_line": max(start_line, end_line),
                }

                scope = qualified_name

        for child in reversed(node.named_children):
            stack.append((child, scope))


def outline_file(
    root: str | Path,
    path: str | Path,
    *,
    offset: int = 0,
    limit: int = 50,
    encoding: str = "utf-8",
) -> dict:
    """파일을 실행하지 않고 선언 이름과 줄 범위를 추출한다."""
    if type(offset) is not int or type(limit) is not int:
        raise TypeError("offset과 limit은 정수여야 합니다.")

    if offset < 0 or not 1 <= limit <= MAX_PAGE_ITEMS:
        raise ValueError(
            f"offset >= 0, 1 <= limit <= {MAX_PAGE_ITEMS}이어야 합니다."
        )

    project_root = resolve_project_path(root, ".")
    target = resolve_project_path(project_root, path)

    if not target.is_file():
        raise ValueError("일반 파일만 구조 분석할 수 있습니다.")

    relative = target.relative_to(project_root).as_posix()
    language = detect_language(relative)

    result = {
        "path": relative,
        "language": language,
        "status": "ok",
        "symbols": [],
        "has_more": False,
        "next_offset": None,
    }

    if language not in {"python", "java"}:
        result["status"] = "unsupported"
        result["message"] = (
            "현재는 Java와 Python 구조 분석만 지원합니다."
        )
        return result

    with target.open("rb") as stream:
        raw = stream.read(MAX_STRUCTURE_BYTES + 1)

    if len(raw) > MAX_STRUCTURE_BYTES:
        raise ValueError(
            f"구조 분석 파일은 최대 "
            f"{MAX_STRUCTURE_BYTES}바이트까지 지원합니다."
        )

    text = raw.decode(encoding, errors="strict")
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    try:
        if language == "python":
            tree = ast.parse(text, filename=relative)
            symbols = _python_symbols(tree)
        else:
            symbols = _java_symbols(text)

        batch = list(
            islice(symbols, offset, offset + limit + 1)
        )

    except ImportError as error:
        result["status"] = "dependency_missing"
        result["message"] = (
            f"Java 파서 패키지를 확인하세요: {error}"
        )
        return result

    except (SyntaxError, RecursionError) as error:
        result["status"] = "parse_error"
        result["message"] = str(error)
        return result

    result["symbols"] = batch[:limit]
    result["has_more"] = len(batch) > limit
    result["next_offset"] = (
        offset + limit
        if result["has_more"]
        else None
    )

    return result


def find_enclosing_symbol(
    root: str | Path,
    path: str | Path,
    line: int,
    *,
    encoding: str = "utf-8",
) -> dict:
    """오류 줄을 포함하는 가장 안쪽 함수·메서드·생성자를 찾는다."""
    if type(line) is not int or line < 1:
        raise ValueError("line은 1 이상의 정수여야 합니다.")

    matches = []
    offset = 0

    # shortcut: 페이지마다 재파싱한다. 큰 파일에서 느려지면 파싱 결과를 재사용한다.
    while True:
        page = outline_file(
            root,
            path,
            offset=offset,
            limit=MAX_PAGE_ITEMS,
            encoding=encoding,
        )

        if page["status"] != "ok":
            return {
                "status": page["status"],
                "symbol": None,
                "message": page.get("message", ""),
            }

        matches.extend(
            symbol
            for symbol in page["symbols"]
            if symbol["kind"] in {
                "function",
                "method",
                "constructor",
            }
            and symbol["start_line"] <= line <= symbol["end_line"]
        )

        if not page["has_more"]:
            break

        offset = page["next_offset"]

    if not matches:
        return {
            "status": "not_found",
            "symbol": None,
        }

    shortest = min(
        symbol["end_line"] - symbol["start_line"]
        for symbol in matches
    )

    innermost = [
        symbol
        for symbol in matches
        if symbol["end_line"] - symbol["start_line"] == shortest
    ]

    if len(innermost) != 1:
        return {
            "status": "ambiguous",
            "symbol": None,
            "message": "줄 번호만으로 하나의 선언을 선택할 수 없습니다.",
        }

    return {
        "status": "found",
        "symbol": innermost[0],
    }

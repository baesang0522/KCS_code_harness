"""Python AST와 Java 구문 트리에서 선언과 줄 범위를 추출한다."""

import ast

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


def python_symbols(text: str, filename: str):
    tree = ast.parse(text, filename=filename)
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


def java_symbols(text: str):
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

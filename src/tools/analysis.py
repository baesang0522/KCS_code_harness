import codecs
from pathlib import Path

from src.config import (
    CONTEXT_RADIUS,
    MAX_CANDIDATES,
    MAX_READ_LINES,
    MAX_SOURCE_CHARS,
)
from src.tools.files import find_files, read_file
from src.tools.languages import detect_language
from src.tools.logs import parse_error_log
from src.tools.paths import resolve_project_path
from src.tools.structure import find_enclosing_symbol


def _read_context(root, path, line, encoding, remaining):
    try:
        structure = find_enclosing_symbol(
            root,
            path,
            line,
            encoding=encoding,
        )
    except (OSError, ValueError, RuntimeError) as error:
        structure = {
            "status": "error",
            "symbol": None,
            "message": str(error),
        }

    symbol = structure["symbol"]

    details = {
        "structure_status": structure["status"],
        "enclosing_symbol": symbol,
    }

    if structure.get("message"):
        details["structure_message"] = structure["message"]

    start = max(1, line - CONTEXT_RADIUS)
    end = line + CONTEXT_RADIUS
    attempts = []

    if symbol is not None:
        length = symbol["end_line"] - symbol["start_line"] + 1

        if length <= MAX_READ_LINES:
            attempts.append((
                "full_symbol",
                symbol["start_line"],
                symbol["end_line"],
            ))
        else:
            details["fallback_reason"] = "symbol_line_limit"

        start = max(start, symbol["start_line"])
        end = min(end, symbol["end_line"])

        attempts.append((
            "partial_symbol",
            start,
            end,
        ))

    else:
        attempts.append((
            "surrounding_lines",
            start,
            end,
        ))

    attempts.append((
        "target_line_only",
        line,
        line,
    ))

    for scope, start, end in attempts:
        try:
            source = read_file(
                root,
                path,
                start_line=start,
                end_line=end,
                encoding=encoding,
            )
        except (OSError, ValueError) as error:
            if scope == "target_line_only":
                raise

            details["fallback_reason"] = f"read_failed: {error}"
            continue

        lines = source["lines"]

        if not any(item["number"] == line for item in lines):
            details["fallback_reason"] = "target_line_missing"
            continue

        if scope == "full_symbol" and (
            lines[0]["number"] != start
            or lines[-1]["number"] != end
            or len(lines) != end - start + 1
            or any(item.get("truncated") for item in lines)
        ):
            details["fallback_reason"] = "symbol_read_incomplete"
            continue

        size = sum(len(item["text"]) for item in lines)

        if size > remaining and scope != "target_line_only":
            details["fallback_reason"] = "source_char_budget"
            continue

        details["context_scope"] = scope
        return source, size, details

    raise ValueError("로그에 기록된 줄이 소스에 없습니다.")


def collect_error_context(
    root: str | Path,
    error_text: str,
    *,
    encoding: str = "utf-8",
) -> dict:
    """로그의 파일명으로 소스 후보를 찾고 오류 줄 주변을 수집한다."""
    project_root = resolve_project_path(root, ".")
    codecs.lookup(encoding)

    result = parse_error_log(error_text)
    search_cache = {}
    used_chars = 0
    omitted_for_budget = False

    # shortcut: 파일명으로만 후보를 수집한다. 구조 분석을 붙일 때 패키지·모듈을 검증한다.
    for exception in result["exceptions"]:
        for frame in exception["frames"]:
            frame["source_candidates"] = []

            filename = frame["file"]
            line = frame["line"]

            if not filename:
                frame["source_status"] = "no_file"
                continue

            if type(line) is not int or line < 1:
                frame["source_status"] = "no_line"
                continue

            if filename.startswith("<") and filename.endswith(">"):
                frame["source_status"] = "virtual_file"
                continue

            # 운영 서버 경로를 직접 열지 않고 파일명만 검색에 사용한다.
            name = filename.replace("\\", "/").rsplit("/", 1)[-1]

            if name not in search_cache:
                try:
                    search_cache[name] = find_files(
                        project_root,
                        name,
                        limit=MAX_CANDIDATES,
                    )
                except (OSError, ValueError) as error:
                    search_cache[name] = {
                        "error": str(error),
                    }

            search = search_cache[name]

            if "error" in search:
                frame["source_status"] = "search_error"
                frame["source_error"] = search["error"]
                continue

            frame["has_more_candidates"] = search["has_more"]
            frame["next_candidate_offset"] = search["next_offset"]
            frame["source_status"] = (
                "candidates"
                if search["items"]
                else "not_found"
            )

            for item in search["items"]:
                path = item["path"]

                candidate = {
                    "path": path,
                    "language": detect_language(path),
                    "match_basis": "filename",
                }
                frame["source_candidates"].append(candidate)

                remaining = MAX_SOURCE_CHARS - used_chars

                if remaining <= 0:
                    candidate["read_status"] = "budget_exhausted"
                    omitted_for_budget = True
                    continue

                try:
                    source, size, details = _read_context(
                        project_root,
                        path,
                        line,
                        encoding,
                        remaining,
                    )
                except (OSError, ValueError) as error:
                    candidate["read_status"] = "read_error"
                    candidate["error"] = str(error)
                    continue

                if size > remaining:
                    candidate["read_status"] = "budget_exhausted"
                    omitted_for_budget = True
                    continue

                candidate["read_status"] = "ok"
                candidate.update(details)
                candidate["source"] = source

                used_chars += size

    result["source_chars"] = used_chars
    result["source_version_verified"] = False

    if omitted_for_budget:
        result["warnings"].append(
            "코드 본문 예산 때문에 읽지 못한 후보가 있습니다."
        )

    return result

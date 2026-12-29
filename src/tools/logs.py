import re

from src.config import MAX_LOG_CHARS

_NAME = r"[A-Za-z_$][\w$]*(?:\.[A-Za-z_$][\w$]*)*"
_EXCEPTION = re.compile(
    rf"^(?P<type>{_NAME})(?::\s*(?P<message>.*))?$"
)
_JAVA_HEADER = re.compile(
    rf'^(?:(?P<marker>Caused by|Suppressed):\s*'
    rf'|Exception in thread "[^"]+"\s*)?'
    rf"(?P<type>{_NAME})(?::\s*(?P<message>.*))?$"
)
_JAVA_FRAME = re.compile(
    r"^(?:at\s+)?(?P<target>[\w.$/@<>-]+)\("
    r"(?:(?P<special>Native Method|Unknown Source)"
    r"|(?P<file>[^():]+\.java)(?::(?P<line>\d+))?)\)$"
)
_PYTHON_FRAME = re.compile(
    r'^File "(?P<file>.+)", line (?P<line>\d+)'
    r"(?:, in (?P<function>.+))?$"
)
_PYTHON_CHAIN = {
    "The above exception was the direct cause of the following exception:":
        "direct_cause",
    "During handling of the above exception, another exception occurred:":
        "during_handling",
}
_TRACEBACK = "Traceback (most recent call last):"


def _new_exception(marker: str) -> dict:
    return {
        "marker": marker,
        "exception_type": None,
        "message": None,
        "frames": [],
        "shared_frames": 0,
    }


def _parse_java(lines: list[str]) -> tuple[list[dict], list[int]]:
    exceptions, unparsed, current = [], [], None

    for number, raw in enumerate(lines, start=1):
        line = raw.strip()

        if not line:
            continue

        header = _JAVA_HEADER.fullmatch(line)

        if header and (
                header["marker"]
                or "." in header["type"]
                or header["type"].endswith(("Exception", "Error", "Throwable"))
        ):
            current = _new_exception(
                header["marker"] or "exception"
            )
            current["exception_type"] = header["type"]
            current["message"] = header["message"] or ""
            exceptions.append(current)
            continue

        frame = _JAVA_FRAME.fullmatch(line)

        if frame:
            # java.base/ 같은 런타임 모듈 접두사는 클래스명에서 제외한다.
            target = frame["target"].rsplit("/", 1)[-1]
            class_name, separator, function = target.rpartition(".")

            if not separator:
                unparsed.append(number)
                continue

            if current is None:
                current = _new_exception("missing_header")
                exceptions.append(current)

            current["frames"].append({
                "file": frame["file"],
                "line": int(frame["line"]) if frame["line"] else None,
                "function": function,
                "class_name": class_name,
                "location": frame["special"],
                "log_line": number,
            })
            continue

        shared = re.fullmatch(r"\.\.\.\s+(\d+)\s+more", line)

        if shared and current is not None:
            current["shared_frames"] = int(shared[1])
            continue

        unparsed.append(number)

    return exceptions, unparsed



def _parse_python(lines: list[str]) -> tuple[list[dict], list[int]]:
    exceptions, unparsed, current, marker = [], [], None, "traceback"
    for number, raw in enumerate(lines, start=1):
        line = raw.strip()

        if not line:
            continue

        if line in _PYTHON_CHAIN:
            marker = _PYTHON_CHAIN[line]
            current = None
            continue

        if line == _TRACEBACK:
            current = _new_exception(marker)
            exceptions.append(current)
            marker = "traceback"
            continue

        frame = _PYTHON_FRAME.fullmatch(line)

        if frame:
            if current is None:
                current = _new_exception(marker)
                exceptions.append(current)
                marker = "traceback"

            current["frames"].append({
                "file": frame["file"],
                "line": int(frame["line"]),
                "function": frame["function"],
                "class_name": None,
                "location": None,
                "log_line": number,
            })
            continue

        header = _EXCEPTION.fullmatch(line)

        if (
                header
                and not raw[0].isspace()
                and current is not None
                and current["exception_type"] is None
        ):
            current["exception_type"] = header["type"]
            current["message"] = header["message"] or ""
            continue

        # Traceback의 코드 발췌와 밑줄 표시는 프레임 메타데이터에서 제외한다.
        if (
                raw[0].isspace()
                and current is not None
                and current["frames"]
                and current["exception_type"] is None
        ):
            continue

        unparsed.append(number)

    return exceptions, unparsed


def parse_error_log(text: str) -> dict:
    """Java/Python 로그를 해석한다. 블록 순서는 원문 순서를 유지한다."""
    if not isinstance(text, str):
        raise TypeError("오류 로그는 문자열이어야 합니다.")

    if not text.strip():
        raise ValueError("오류 로그가 비어 있습니다.")

    if len(text) > MAX_LOG_CHARS:
        raise ValueError(
            f"로그는 최대 {MAX_LOG_CHARS}자까지 처리합니다."
        )

    lines = text.splitlines()

    if any(
        line.strip() == _TRACEBACK
        or _PYTHON_FRAME.fullmatch(line.strip())
        for line in lines
    ):
        format_name = "python"
        exceptions, unparsed = _parse_python(lines)

    elif any(
        _JAVA_FRAME.fullmatch(line.strip())
        or line.strip().startswith((
            "java.",
            "javax.",
            "Caused by:",
            "Suppressed:",
            'Exception in thread "',
        ))
        for line in lines
    ):
        format_name = "java"
        exceptions, unparsed = _parse_java(lines)

    else:
        return {
            "format": "unknown",
            "exceptions": [],
            "unparsed_lines": [
                number
                for number, line in enumerate(lines, start=1)
                if line.strip()
            ],
            "warnings": [
                "Java/Python 로그 형식을 판별하지 못했습니다."
            ],
        }

    warnings = []

    if unparsed:
        warnings.append(
            "해석하지 못한 줄이 있습니다. 원문을 확인하세요."
        )

    if any(item["exception_type"] is None for item in exceptions):
        warnings.append(
            "예외 이름을 찾지 못한 블록이 있습니다."
        )

    # shortcut: 생략·중첩 관계는 복원하지 않는다. 원인 그래프가 필요하면 추가한다.
    if any(item["shared_frames"] for item in exceptions):
        warnings.append(
            "Java의 '... N more' 공통 프레임은 아직 복원하지 않습니다."
        )

    if any(item["marker"] == "Suppressed" for item in exceptions):
        warnings.append(
            "Suppressed 예외의 부모·자식 관계는 아직 복원하지 않습니다."
        )

    if "ExceptionGroup" in text:
        warnings.append(
            "Python ExceptionGroup의 중첩 구조는 아직 지원하지 않습니다."
        )

    return {
        "format": format_name,
        "exceptions": exceptions,
        "unparsed_lines": unparsed,
        "warnings": warnings,
    }

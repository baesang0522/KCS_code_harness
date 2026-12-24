import os

from itertools import islice
from pathlib import Path
from typing import TextIO

from src.config import (
    EXCLUDED_DIRS,
    MAX_PAGE_ITEMS,
    MAX_PREVIEW_CHARS,
    MAX_READ_LINES,
    MAX_RESULT_CHARS,
    TEXT_EXTENSIONS,
)

_PREVIEW_BEFORE = 60


def _included(path: Path) -> bool:
    return (
        not path.name.startswith(".")
        and os.path.normcase(path.name) not in EXCLUDED_DIRS
        and not path.is_symlink()
        and not path.is_junction()
    )


def _search_scope(root, path):
    project_root = Path(root).resolve(strict=True)
    return project_root, resolve_project_path(project_root, path)


def _page(items, offset: int, limit: int) -> dict:
    if type(offset) is not int or type(limit) is not int:
        raise TypeError("offset과 limit은 정수여야 합니다.")
    if offset <0 or not 1 <= limit <= MAX_PAGE_ITEMS:
        raise ValueError(
            f"offset >= 0, 1 <= limit <= {MAX_PAGE_ITEMS}이어야 합니다."
        )
    batch = list(islice(items, offset, offset + limit + 1))
    has_more = len(batch) > limit
    return {
        "items": batch[:limit],
        "has_more": has_more,
        "next_offset": offset + limit if has_more else None,
    }


def _raise_walk_error(error):
    raise error


def _iter_files(scope: Path):
    if scope.is_file():
        yield scope
        return

    if not scope.is_dir():
        raise ValueError("일반 파일 또는 폴더만 조회할 수 있습니다.")

    for directory, dirs, names in os.walk(scope, followlinks=False, onerror=_raise_walk_error):
        folder = Path(directory)
        dirs[:] = sorted(name for name in dirs if _included(folder / name))

        for name in sorted(names):
            file = folder / name

            if _included(file) and file.is_file():
                yield file


def _read_line(stream: TextIO, query: str = "") -> tuple[int, str] | None:
    """한 행을 소비하고 행 시작 또는 첫 일치 주변의 (문자 오프셋, 본문)을 반환한다."""
    overlap = len(query) + _PREVIEW_BEFORE
    size = max(MAX_RESULT_CHARS + 1, overlap)
    chunk = stream.readline(size)
    if not chunk:
        return None

    offset = 0
    text = chunk
    while len(chunk) == size and not chunk.endswith("\n"):
        chunk = stream.readline(size)
        if not query or query in text:
            # 조각 끝에서 일치해도 미리보기 뒷부분을 확보하고 나머지 행은 건너뛴다.
            text += chunk[:MAX_PREVIEW_CHARS]
            while len(chunk) == size and not chunk.endswith("\n"):
                chunk = stream.readline(size)
            break
        # 경계에 걸친 검색어와 그 앞의 미리보기까지 보존한다.
        offset += len(text) - overlap
        text = text[-overlap:] + chunk
    return offset, text.removesuffix("\n")


def resolve_project_path(root: str | Path, path: str | Path) -> Path:
    """프로젝트 내부 경로인지 검증하고 실제 경로 반환"""
    project_root = Path(root).resolve(strict=True)

    if not project_root.is_dir():
        raise NotADirectoryError(f"Not a directory: {project_root}")

    relative_path = Path(path)

    if relative_path.anchor:
        raise ValueError("프로젝트 기준 상대 경로만 사용할 수 있습니다.")
    if ".." in relative_path.parts:
        raise ValueError("상위 폴더로 이동하는 '..'는 사용할 수 없습니다.")

    target = project_root
    for part in relative_path.parts:
        target /= part
        if not _included(target):
            raise ValueError("숨김 경로, 제외 경로와 링크는 조회할 수 없습니다.")
    target = target.resolve(strict=True)
    if not target.is_relative_to(project_root):
        raise PermissionError("프로젝트 밖 경로에는 접근할 수 없습니다.")
    return target


def list_directory(root, path=".", *, offset: int = 0, limit: int = 50) -> dict:
    """지정 폴더 바로 아래를 조회. 숨김 경로와 링크는 제외"""
    project_root, scope = _search_scope(root, path)

    if not scope.is_dir():
        raise NotADirectoryError(f"Not a directory: {path}")

    def entries():
        for child in sorted(scope.iterdir(), key=lambda p: p.name):
            if not _included(child):
                continue

            if child.is_dir():
                kind = "directory"
            elif child.is_file():
                kind = "file"
            else:
                continue

            yield {
                "path": child.relative_to(project_root).as_posix(),
                "type": kind,
            }
    return _page(entries(), offset, limit)


def find_files(root, name: str, *, path=".", offset: int = 0, limit: int = 20) -> dict:
    """파일명 완전 일치 검색. 같은 이름의 파일도 각각 반환한다."""
    if (
        not isinstance(name, str)
        or not name
        or Path(name).name != name
    ):
        raise ValueError("경로 없이 파일명만 입력해야 합니다.")
    project_root, scope = _search_scope(root, path)
    matches = (
        {"path": file.relative_to(project_root).as_posix()}
        for file in _iter_files(scope)
        if file.name == name
    )

    return _page(matches, offset, limit)


def read_file(root: str | Path, path: str | Path, *, start_line: int = 1, end_line: int = 100,
              encoding: str ="utf-8") -> dict:
    """1부터 시작하는 줄 번호로 지정 구간을 읽는다. 한 줄이 반환 한도를 넘으면 앞부분과 truncated=true를 반환한다."""
    if type(start_line) is not int or type(end_line) is not int:
        raise TypeError("줄 번호는 정수여야 합니다.")

    if start_line < 1 or end_line < start_line:
        raise ValueError("1 <= start_line <= end_line 이어야 합니다.")

    if end_line - start_line + 1 > MAX_READ_LINES:
        raise ValueError(f"한번에 최대 {MAX_READ_LINES}줄까지만 요청할 수 있습니다.")

    project_root, target = _search_scope(root, path)

    if not target.is_file():
        raise ValueError(f"일반 파일만 읽을 수 있습니다: {path}")

    lines = []
    used_chars = 0
    next_start_line = None

    with target.open("r", encoding=encoding, errors="strict") as stream:
        for line_number in range(1, end_line + 1):
            row = _read_line(stream)

            if row is None:
                if not lines and start_line > 1:
                    raise ValueError(
                        f"시작 줄 {start_line}이 파일 범위를 벗어났어."
                    )
                break

            if line_number < start_line:
                continue

            _, text = row
            # 앞 행 때문에 공간이 부족하면 다음 요청에서 이 행부터 읽는다.
            if lines and used_chars + len(text) > MAX_RESULT_CHARS:
                next_start_line = line_number
                break

            item = {"number": line_number, "text": text[:MAX_RESULT_CHARS]}
            if len(text) > MAX_RESULT_CHARS:
                item["truncated"] = True
            lines.append(item)
            used_chars += len(item["text"])

            if line_number == end_line and stream.read(1):
                next_start_line = line_number + 1

    return {
        "path": target.relative_to(project_root).as_posix(),
        "encoding": encoding,
        "lines": lines,
        "has_more": next_start_line is not None,
        "next_start_line": next_start_line,
    }


def search_text(root, query: str, *, path=".", offset: int = 0, limit: int = 20, encoding: str = "utf-8") -> dict:
    """대소문자를 구분하는 단일 행 문자열 검색. 행당 첫 일치를 반환"""
    if (
        not isinstance(query, str)
        or not query
        or "\n" in query
        or "\r" in query
    ):
        raise ValueError("비어 있지 않은 한 줄 검색어를 입력해야 합니다.")

    project_root, scope = _search_scope(root, path)

    if scope.is_file() and scope.suffix.lower() not in TEXT_EXTENSIONS:
        raise ValueError("내용 검색을 지원하지 않는 확장자입니다.")

    def matches():
        for file in _iter_files(scope):
            if file.suffix.lower() not in TEXT_EXTENSIONS:
                continue

            relative = file.relative_to(project_root).as_posix()

            try:
                with file.open(
                        "r",
                        encoding=encoding,
                        errors="strict",
                ) as stream:
                    line_number = 0

                    while True:
                        line_number += 1
                        row = _read_line(stream, query)

                        if row is None:
                            break

                        offset_in_line, text = row
                        column = text.find(query)

                        if column < 0:
                            continue

                        start = max(0, column - _PREVIEW_BEFORE)
                        end = min(
                            len(text),
                            start + MAX_PREVIEW_CHARS,
                        )

                        yield {
                            "path": relative,
                            "line": line_number,
                            "column": offset_in_line + column + 1,
                            "preview": text[start:end],
                            "preview_start_column": offset_in_line + start + 1,
                            "preview_truncated": (
                                    offset_in_line + start > 0 or end < len(text)
                            ),
                        }

            except (OSError, ValueError) as error:
                raise ValueError(
                    f"내용 검색 실패 [{relative}]: {error}"
                ) from error

    return _page(matches(), offset, limit)

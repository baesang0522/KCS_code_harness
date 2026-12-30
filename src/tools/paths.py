"""파일 도구가 공유하는 프로젝트 경계와 탐색 규칙."""

import os
from pathlib import Path

from src.config import EXCLUDED_DIRS
from src.local import local_directory


def _storage_folder(path: Path) -> bool:
    return path.name.rstrip(" .").casefold() == "kcsh" and any(
        (path / name).exists() for name in ("sessions.db", "sessions.db-journal", "sessions.db-wal", "sessions.db-shm")
    )


def included(path: Path) -> bool:
    return (
        not path.name.startswith(".")
        and os.path.normcase(path.name) not in EXCLUDED_DIRS
        and not path.is_symlink()
        and not path.is_junction()
        and not _storage_folder(path)
        and (os.name == "nt" or not path.is_dir() or not path.is_mount())
    )


def search_scope(root, path):
    project_root = local_directory(root)
    return project_root, _resolve(project_root, path)


def _raise_walk_error(error):
    raise error


def iter_files(scope: Path):
    if scope.is_file():
        yield scope
        return

    if not scope.is_dir():
        raise ValueError("일반 파일 또는 폴더만 조회할 수 있습니다.")

    for directory, dirs, names in os.walk(scope, followlinks=False, onerror=_raise_walk_error):
        folder = Path(directory)
        dirs[:] = sorted(name for name in dirs if included(folder / name))

        for name in sorted(names):
            file = folder / name

            if included(file) and file.is_file():
                yield file


def resolve_project_path(root: str | Path, path: str | Path) -> Path:
    """프로젝트 내부 경로인지 검증하고 실제 경로 반환"""
    return _resolve(local_directory(root), path)


def _resolve(project_root, path):
    if any(_storage_folder(p) for p in (project_root, *project_root.parents)):
        raise ValueError("KCS 저장 폴더는 분석 대상에서 제외됩니다.")

    relative_path = Path(path)

    if relative_path.anchor:
        raise ValueError("프로젝트 기준 상대 경로만 사용할 수 있습니다.")
    if ".." in relative_path.parts:
        raise ValueError("상위 폴더로 이동하는 '..'는 사용할 수 없습니다.")

    target = project_root
    for part in relative_path.parts:
        target /= part
        if not included(target):
            raise ValueError("숨김 경로, 제외 경로와 링크는 조회할 수 없습니다.")
    target = target.resolve(strict=True)
    if not target.is_relative_to(project_root) or any(_storage_folder(p) for p in (target, *target.parents)):
        raise PermissionError("프로젝트 밖 경로에는 접근할 수 없습니다.")
    return target

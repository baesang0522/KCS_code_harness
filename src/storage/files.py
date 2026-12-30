"""KCS 전용 폴더의 파일 검사와 운영체제별 잠금·표시 처리."""

import os
import re
import stat

from src.local import local_directory

from .errors import StorageError


def _regular(path):
    if path.is_symlink() or path.is_junction() or (
        path.exists() and (not path.is_file() or path.stat().st_nlink != 1)
    ):
        raise StorageError(f"일반 로컬 파일만 사용할 수 있습니다. {path}")


def hide_storage_folder(folder):
    if os.name != "nt":
        return
    import ctypes

    attributes = folder.stat(follow_symlinks=False).st_file_attributes
    if attributes & (stat.FILE_ATTRIBUTE_HIDDEN | stat.FILE_ATTRIBUTE_REPARSE_POINT):
        return
    if not ctypes.windll.kernel32.SetFileAttributesW(str(folder), attributes | stat.FILE_ATTRIBUTE_HIDDEN):
        raise ctypes.WinError()


def lock_session(path):
    _regular(path)
    lock = path.open("a+b")
    try:
        # 프로세스 강제 종료 시에도 OS가 잠금을 해제한다.
        if os.name == "nt":
            import msvcrt
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as error:
        lock.close()
        raise StorageError("다른 실행에서 사용 중이거나 잠글 수 없는 세션입니다.") from error
    return lock


def check_folder(db_path):
    folder = db_path.parent
    if folder.is_symlink() or folder.is_junction():
        raise StorageError(f"저장 폴더에 링크를 사용할 수 없습니다. {folder}")
    if not folder.exists():
        return
    if not folder.is_dir():
        raise StorageError(f"저장 폴더 이름을 다른 파일이 사용 중입니다. {folder}")
    local_directory(folder)
    for entry in folder.iterdir():
        if not re.fullmatch(r"sessions\.db(?:-journal|-wal|-shm)?|[0-9a-f]{32}\.lock", entry.name):
            raise StorageError(f"KCS 전용 폴더에 다른 파일이 있어 저장을 중단했습니다. {entry}")
        _regular(entry)
        if entry.name.endswith(".lock") and entry.stat().st_size:
            raise StorageError(f"기존 파일을 잠금 파일로 사용할 수 없습니다. {entry}")
        if entry != db_path and not db_path.exists():
            raise StorageError(f"기존 파일이 있는 폴더에 DB를 만들 수 없습니다. {folder}")

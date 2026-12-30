"""저장 위치와 분석 대상에 공통으로 적용하는 로컬 경로 제한."""

import os
import sys
from pathlib import Path


def _check_drive(path):
    if str(path).startswith(("//", "\\\\")):
        raise ValueError("네트워크 공유 경로는 사용할 수 없습니다.")
    if os.name == "nt":
        import ctypes
        # 이동식, 고정식, CD-ROM, RAM 디스크
        if ctypes.windll.kernel32.GetDriveTypeW(path.absolute().anchor) not in (2, 3, 5, 6):
            raise ValueError("로컬 드라이브만 사용할 수 있습니다.")


def local_directory(path):
    path = Path(path)
    _check_drive(path)
    root = path.resolve(strict=True)
    _check_drive(root)
    if not root.is_dir():
        raise NotADirectoryError(str(root))
    if sys.platform == "darwin":
        import ctypes
        # sys/attr.h의 ATTR_VOL_INFO | ATTR_VOL_MOUNTFLAGS로 MNT_LOCAL 확인
        attrs = (ctypes.c_uint32 * 6)(5, 0, 0x80004000)
        result = (ctypes.c_uint32 * 2)()
        if ctypes.CDLL(None).getattrlist(os.fsencode(root), attrs, result, 8, 0) or not result[1] & 0x1000:
            raise ValueError("로컬 볼륨만 사용할 수 있습니다.")
    return root

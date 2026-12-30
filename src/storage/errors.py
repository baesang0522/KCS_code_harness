class StorageError(RuntimeError):
    pass


def check(condition):
    if not condition:
        raise StorageError("세션 기록의 순서나 상태가 올바르지 않습니다.")

from pathlib import Path

from src.config import LANGUAGE_BY_SUFFIX


def detect_language(path: str) -> str:
    return LANGUAGE_BY_SUFFIX.get(
        Path(path).suffix.lower(),
        "unknown",
    )

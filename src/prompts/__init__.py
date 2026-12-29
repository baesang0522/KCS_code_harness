from importlib.resources import files

import yaml

from src.config import MAX_PAGE_ITEMS, MAX_READ_LINES


def _load(name):
    return yaml.safe_load(files(__package__).joinpath(name).read_text(encoding="utf-8"))


_system = _load("system.yml")
SYSTEM = _system["instruction"].format(MAX_READ_LINES=MAX_READ_LINES, MAX_PAGE_ITEMS=MAX_PAGE_ITEMS)
FORMAT_RETRY = _system["format_retry"]
REPEAT_WARNING = _system["repeat_warning"]
ACTIONS = _load("actions.yml")
CODEX_PREFIX = _load("codex.yml")

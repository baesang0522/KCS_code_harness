import json
from inspect import Parameter, signature
from pathlib import Path

from pydantic import ConfigDict, ValidationError, create_model

from src.tools.analysis import collect_error_context
from src.tools.files import find_files, list_directory, read_file, search_text
from src.tools.logs import parse_error_log
from src.tools.structure import find_enclosing_symbol, outline_file


def _input_schema(tool):
    fields = {}
    for name, param in signature(tool).parameters.items():
        if name == "root":
            continue
        kind = str if name == "path" else param.annotation
        default = ... if param.default is Parameter.empty else param.default
        fields[name] = (kind, default)
    return create_model(tool.__name__, __config__=ConfigDict(strict=True, extra="forbid"), **fields)


TOOLS = {
    tool.__name__: (tool, _input_schema(tool))
    for tool in (
        list_directory, find_files, read_file, search_text, outline_file,
        find_enclosing_symbol, parse_error_log, collect_error_context,
    )
}
DEFINITIONS = [
    {"name": name, "description": tool.__doc__, "parameters": schema.model_json_schema()}
    for name, (tool, schema) in TOOLS.items()
]


def run_tool(root: Path, name: str, arguments: str) -> dict:
    if name not in TOOLS:
        raise ValueError("허용되지 않은 도구입니다.")
    tool, schema = TOOLS[name]
    try:
        args = schema.model_validate_json(arguments).model_dump()
    except ValidationError as error:
        return {"error": "인자 형식을 확인하세요.", "details": json.loads(error.json(include_input=False, include_url=False))}

    try:
        if tool is parse_error_log:
            return tool(**args)
        return tool(root, **args)
    except OSError as error:
        return {"error": type(error).__name__, "message": "파일 경로와 읽기 권한을 확인하세요."}
    except (ValueError, LookupError, OverflowError, RuntimeError) as error:
        return {"error": str(error).replace(str(root), ".")}

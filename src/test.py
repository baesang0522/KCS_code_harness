from pathlib import Path
from tempfile import TemporaryDirectory

from src.tools.analysis import collect_error_context
from src.tools.structure import find_enclosing_symbol


def collect_one(root, filename, line):
    log = (
        "Traceback (most recent call last):\n"
        f'  File "/server/{filename}", line {line}, in run\n'
        "RuntimeError: failed"
    )

    result = collect_error_context(root, log)

    return (
        result["exceptions"][0]["frames"][0]["source_candidates"][0]
    )


with TemporaryDirectory() as directory:
    root = Path(directory)

    # 앞뒤 20줄보다 길지만, 전체 읽기 제한 안에 들어오는 함수.
    (root / "full.py").write_text(
        "def run():\n"
        + "    value = 1\n" * 60
        + "    return value\n",
        encoding="utf-8",
    )

    candidate = collect_one(root, "full.py", 31)

    assert candidate["context_scope"] == "full_symbol", candidate
    assert candidate["enclosing_symbol"]["name"] == "run"
    assert candidate["source"]["lines"][0]["number"] == 1
    assert candidate["source"]["lines"][-1]["number"] == 62

    # 전체가 200줄을 넘으면 선언 범위 안에서 주변 코드만 읽음.
    (root / "big.py").write_text(
        "def run():\n"
        + "    value = 1\n" * 250
        + "    return value\n",
        encoding="utf-8",
    )

    candidate = collect_one(root, "big.py", 100)

    assert candidate["context_scope"] == "partial_symbol", candidate
    assert candidate["fallback_reason"] == "symbol_line_limit"
    assert any(
        row["number"] == 100
        for row in candidate["source"]["lines"]
    )

    # 첫 페이지 뒤에 있는 함수도 찾아야 함.
    prefix = "".join(
        f"def f{i}():\n    pass\n\n"
        for i in range(105)
    )
    (root / "paged.py").write_text(
        prefix + "def target():\n    pass\n",
        encoding="utf-8",
    )

    found = find_enclosing_symbol(root, "paged.py", 317)

    assert found["status"] == "found", found
    assert found["symbol"]["name"] == "target"

    # 문법 오류가 있어도 기존 구간 읽기로 돌아와야 함.
    (root / "broken.py").write_text(
        "def run(:\n    pass\n",
        encoding="utf-8",
    )

    candidate = collect_one(root, "broken.py", 2)

    assert candidate["read_status"] == "ok", candidate
    assert candidate["structure_status"] == "parse_error"
    assert candidate["context_scope"] == "surrounding_lines"

    # Java도 실제 메서드 범위를 찾았는지 확인.
    (root / "Demo.java").write_text(
        "package app;\n"
        "class Demo {\n"
        "    void run() {\n"
        "        throw new RuntimeException();\n"
        "    }\n"
        "}\n",
        encoding="utf-8",
    )

    result = collect_error_context(
        root,
        "java.lang.RuntimeException: failed\n"
        "at app.Demo.run(Demo.java:4)",
    )

    candidate = (
        result["exceptions"][0]["frames"][0]["source_candidates"][0]
    )

    assert candidate["structure_status"] == "found", candidate
    assert candidate["context_scope"] == "full_symbol", candidate
    assert candidate["source"]["lines"][0]["number"] == 3
    assert candidate["source"]["lines"][-1]["number"] == 5

print("함수·메서드 범위 연결 검증 통과")
"""압축을 푼 배포 폴더에서 Start.cmd로 실행한다."""

import argparse
import asyncio
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CONFIG = ROOT / "server.json"


def connect(setup):
    from src.server import ServerModel, api_base, list_models

    settings = {}
    if not setup and CONFIG.exists():
        settings = json.loads(CONFIG.read_text(encoding="utf-8-sig"))
        if not isinstance(settings, dict) or not isinstance(settings.get("server"), str):
            raise ValueError("server.json을 읽지 못했어. Setup.cmd로 다시 설정해 줘.")
    base = api_base(settings.get("server") or input("내부 LLM 주소 (예: http://llm.intra:8000) > "))
    print(f"연결할 서버  {base}")
    models = list_models(base)
    selected = settings.get("model")
    if len(models) == 1:
        selected = models[0]
    elif selected not in models:
        for index, name in enumerate(models, 1):
            print(f"  {index}. {name}")
        choice = input("모델 번호 > ").strip()
        if not choice.isdecimal() or not 1 <= int(choice) <= len(models):
            raise ValueError("목록에 있는 번호로 선택해 줘.")
        selected = models[int(choice) - 1]

    config = {"server": base, "model": selected}
    if config != settings:
        CONFIG.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"선택한 모델  {selected}")
    return ServerModel(base, selected)


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="서버 연결 없이 설치 확인")
    mode.add_argument("--setup", action="store_true", help="서버와 모델 재설정")
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 12) or sys.maxsize <= 2**32:
        raise RuntimeError("64비트 Python 3.12가 필요해.")
    sys.path[:0] = [str(ROOT), str(ROOT / "vendor")]
    import sqlite3
    from src.agent import analyze
    from src.structure import outline_file
    from tempfile import TemporaryDirectory

    with TemporaryDirectory() as directory:
        Path(directory, "Check.java").write_text("class Check {}", encoding="utf-8")
        if outline_file(directory, "Check.java")["status"] != "ok":
            raise RuntimeError("Java 파서 초기화 실패. 배포본을 새 폴더에 다시 풀어 줘.")
    print(f"KCS 읽기 전용 | Python {sys.version.split()[0]} | SQLite {sqlite3.sqlite_version} | Java 파서 OK")
    if args.check:
        return

    model = connect(args.setup)
    if args.setup:
        return
    print("질문과 조회한 코드가 위 서버로 전송돼. 전송이 허용된 프로젝트만 선택해 줘.")
    project = input("분석할 프로젝트 폴더 (끌어놓기 가능) > ").strip().strip('"')
    if not project or not Path(project).is_dir():
        raise ValueError("프로젝트 폴더 경로를 확인해 줘.")
    question = input("질문 > ")
    print(asyncio.run(analyze(Path(project), question, model)))


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        sys.exit("실행을 취소했어.")
    except (ImportError, OSError, ValueError, RuntimeError) as error:
        sys.exit(f"KCS 실행 실패  {error}\n설치는 Check.cmd, 서버 설정은 Setup.cmd에서 확인해 줘.")

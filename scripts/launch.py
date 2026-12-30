"""Windows 배포본과 macOS 개발 환경에서 공유하는 서버 실행기."""

import argparse
import json
import shlex
import sys
from contextlib import nullcontext
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CONFIG = ROOT / "server.json"
if sys.platform == "win32":
    CHECK, SETUP = "Check.cmd", "Setup.cmd"
else:
    CHECK, SETUP = "./Start.command --check", "./Start.command --setup"


def connect(setup):
    from src.models.actions import ModelConnectionError
    from src.models.server import ServerModel, api_base, list_models

    settings = {}
    if not setup and CONFIG.exists():
        settings = json.loads(CONFIG.read_text(encoding="utf-8-sig"))
        if not isinstance(settings, dict) or not isinstance(settings.get("server"), str):
            raise ValueError(f"server.json을 읽지 못했어. {SETUP} 명령으로 다시 설정해 줘.")
    base = api_base(settings.get("server") or input("내부 LLM 주소 (예: http://llm.intra:8000) > "))
    print(f"연결할 서버  {base}")
    selected = settings.get("model")
    try:
        models = list_models(base)
    except ModelConnectionError:
        if not isinstance(selected, str) or not selected.strip():
            raise
        print(f"서버 연결 실패. 저장한 모델 {selected}로 세션을 열고 입력 후 다시 연결합니다.")
        return ServerModel(base, selected)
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
    if sys.platform == "darwin":
        mode.add_argument("--server", action="store_true", help="로컬 Gemma 대신 설정한 서버 사용")
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 12) or sys.maxsize <= 2**32:
        raise RuntimeError("64비트 Python 3.12가 필요해.")
    if sys.platform == "win32":
        sys.path[:0] = [str(ROOT), str(ROOT / "vendor")]
    import sqlite3
    from src.tools.structure import outline_file
    from src.terminal import chat
    from tempfile import TemporaryDirectory

    with TemporaryDirectory() as directory:
        Path(directory, "Check.java").write_text("class Check {}", encoding="utf-8")
        if outline_file(directory, "Check.java")["status"] != "ok":
            raise RuntimeError("Java 파서 초기화 실패. tree-sitter와 tree-sitter-java 설치를 확인해 줘.")
    print(f"KCS 읽기 전용 | Python {sys.version.split()[0]} | SQLite {sqlite3.sqlite_version} | Java 파서 OK")
    if args.check:
        return

    if args.setup:
        connect(True)
        return

    if sys.platform == "darwin" and not args.server:
        from scripts.gemma import local_gemma

        server = local_gemma()
    else:
        server = nullcontext(connect(False))
    with server as model:
        chat(select_project(), model)


def select_project():
    print("질문과 조회한 코드가 위 서버로 전송돼. 전송이 허용된 프로젝트만 선택해 줘.")
    project = input("분석할 프로젝트 폴더 (끌어놓기 가능) > ").strip().strip('"')
    # macOS 터미널은 끌어놓은 경로의 공백 등을 역슬래시로 이스케이프한다.
    if sys.platform == "darwin" and not Path(project).is_dir():
        paths = shlex.split(project)
        if len(paths) == 1:
            project = paths[0]
    if not project:
        raise ValueError("프로젝트 폴더 경로를 확인해 줘.")
    return Path(project)


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        sys.exit("실행을 취소했어.")
    except (ImportError, OSError, ValueError, RuntimeError) as error:
        sys.exit(f"KCS 실행 실패  {error}\n설치 확인은 {CHECK}, 서버 설정은 {SETUP} 명령을 사용해 줘.")

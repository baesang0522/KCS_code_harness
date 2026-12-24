import argparse
import asyncio
import sys
from pathlib import Path

from src.agent import analyze
from src.codex_adapter import CodexModel
from src.config import MAX_LOG_CHARS


def main():
    parser = argparse.ArgumentParser(
        prog="kcs-code-harness",
        description="Codex CLI에 질문과 조회한 소스를 전송해 읽기 전용으로 분석합니다.",
    )
    parser.add_argument("project", type=Path, help="분석할 로컬 프로젝트 루트")
    parser.add_argument("request", nargs="?", help="질문 또는 오류 로그 (생략 시 표준 입력)")
    parser.add_argument("--model", help="Codex 모델 (생략 시 CLI 기본 모델)")
    args = parser.parse_args()
    if args.request is None and sys.stdin.isatty():
        parser.error("질문을 입력하거나 오류 로그를 표준 입력으로 전달하세요.")
    try:
        request = args.request if args.request is not None else sys.stdin.read(MAX_LOG_CHARS + 1)
        print(asyncio.run(analyze(args.project, request, CodexModel(model=args.model))))
    except KeyboardInterrupt:
        parser.exit(130, "분석을 취소했습니다.\n")
    except TimeoutError:
        parser.exit(1, "Codex 호출 시간이 초과되었습니다.\n")
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"분석 실패: {error}\n")


if __name__ == "__main__":
    main()

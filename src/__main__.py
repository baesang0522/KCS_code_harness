import argparse
import asyncio
import sys
from pathlib import Path

from src.agent import analyze
from src.config import MAX_LOG_CHARS
from src.models.codex_adapter import CodexModel
from src.terminal import chat, progress


def main():
    parser = argparse.ArgumentParser(
        prog="kcs-code-harness",
        description="Codex CLI에 질문과 조회한 소스를 전송해 읽기 전용으로 분석합니다.",
    )
    parser.add_argument("project", type=Path, help="분석할 로컬 프로젝트 루트")
    parser.add_argument("request", nargs="?", help="질문 또는 오류 로그 (생략 시 터미널 대화 또는 표준 입력)")
    parser.add_argument("--model", help="Codex 모델 (생략 시 CLI 기본 모델)")
    args = parser.parse_args()
    try:
        model = CodexModel(model=args.model)
        if args.request is None and sys.stdin.isatty():
            return chat(args.project, model)
        request = args.request if args.request is not None else sys.stdin.read(MAX_LOG_CHARS + 1)
        print(asyncio.run(analyze(args.project, request, model, progress=progress)))
    except KeyboardInterrupt:
        parser.exit(130, "분석을 취소했습니다.\n")
    except TimeoutError:
        parser.exit(1, "Codex 호출 시간이 초과되었습니다.\n")
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"분석 실패: {error}\n")


if __name__ == "__main__":
    main()

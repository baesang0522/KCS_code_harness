"""외부 CLI와 내부망 실행기가 공유하는 터미널 입출력."""

import asyncio
import sys
from pathlib import Path
from threading import Thread

from src.agent import run_turn
from src.harness.session import Session, StepState
from src.tools.files import resolve_project_path


def progress(message):
    print(f"[KCS] {message}", file=sys.stderr, flush=True)


async def _ask_user(question):
    print(f"[질문] {question}", flush=True)
    # 입력은 한 곳에서만 읽고, run_turn으로 전달한 답변이 이 대기를 깨운다.
    await asyncio.Future()


async def _respond(session, request, model):
    try:
        answer = await run_turn(session, request, model, _ask_user, progress=progress)
        print(answer, flush=True)
    except asyncio.CancelledError:
        progress("요청을 취소했습니다.")
    except Exception as error:
        progress(f"분석 실패: {error}")


def chat(project: Path, model):
    root = resolve_project_path(project, ".")
    session = Session(root)
    task = None

    async def submit(line):
        nonlocal session, task
        command = line.strip()
        turn = session.active_turn
        # Turn이 끝나도 그래프 반환과 답변 출력이 남아 있을 수 있다.
        if not turn and task:
            await task
        if command in ("/cancel", "/new", "/exit"):
            if turn:
                turn.request_cancel()
                await task
            if command == "/exit":
                return True
            if command == "/new":
                session = Session(root)
                progress("새 세션을 시작했습니다.")
            elif not turn:
                progress("진행 중인 요청이 없습니다.")
        elif command == "/retry":
            if turn and turn.waiting == StepState.WAITING_CONNECTION:
                turn.active_step.retry_connection()
            else:
                progress("연결 대기 중에만 재시도할 수 있습니다.")
        elif command:
            if turn:
                try:
                    await run_turn(session, line, model)
                except ValueError as error:
                    progress(error)
            else:
                task = asyncio.create_task(_respond(session, line, model))

    progress("질문을 입력하세요. 실행 중에는 추가 지시, 질문 대기 중에는 답변으로 받습니다.")
    progress("/retry 연결 재시도 · /cancel 취소 · /new 새 세션 · /exit 종료")
    # Ctrl+C가 입력 대기를 바로 중단하도록 메인 스레드에서만 입력을 읽는다.
    with asyncio.Runner() as runner:
        loop = runner.get_loop()
        worker = Thread(target=loop.run_forever)
        worker.start()
        try:
            while True:
                try:
                    line = input()
                except EOFError:
                    line = "/exit"
                if asyncio.run_coroutine_threadsafe(submit(line), loop).result():
                    break
        finally:
            loop.call_soon_threadsafe(loop.stop)
            worker.join()

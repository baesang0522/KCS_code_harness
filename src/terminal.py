"""외부 CLI와 내부망 실행기가 공유하는 터미널 입출력."""

import asyncio
import sys
from contextlib import closing
from datetime import datetime
from pathlib import Path
from threading import Thread

from src.agent import continue_turn, run_turn
from src.harness import StepState
from src.models.actions import parse_question
from src.storage import StorageError, Store
from src.tools.paths import resolve_project_path

KCS_ROOT = Path(__file__).resolve().parents[1]


def progress(message):
    print(f"[KCS] {message}", file=sys.stderr, flush=True)


async def _ask_user(question):
    print(f"[질문] {question}", flush=True)
    # 입력은 한 곳에서만 읽고, run_turn으로 전달한 답변이 이 대기를 깨운다.
    await asyncio.Future()


async def _respond(session, request, model):
    try:
        if request is None:
            answer = await continue_turn(session, model, _ask_user, progress=progress)
        else:
            answer = await run_turn(session, request, model, _ask_user, progress=progress)
        print(answer, flush=True)
    except asyncio.CancelledError:
        if session.active_turn and session.active_turn.waiting:
            progress("대기 중인 요청을 저장했습니다.")
        else:
            progress("요청을 취소했습니다.")
    except StorageError as error:
        progress(f"저장 실패로 실행을 중단했습니다. {error}\nEnter를 눌러 종료한 뒤 다시 실행하세요.")
    except Exception as error:
        progress(f"분석 실패: {error}")


def _select(store):
    def confirm_cancel(message):
        return input(f"{message} 대기 요청을 취소하고 현재 모델로 새 요청을 시작할까요? [y/N] ").strip().lower() == "y"

    status = {StepState.WAITING_USER: " · 답변 대기", StepState.WAITING_CONNECTION: " · 연결 대기"}
    while rows := store.sessions():
        progress("이전 대화 · 0 새 대화 · 번호 선택 · /delete 번호 삭제 · /exit 종료")
        for index, row in enumerate(rows, 1):
            updated = row["updated"]
            when = (datetime.fromtimestamp(updated / 1e9).strftime("%Y-%m-%d %H:%M")
                    if isinstance(updated, int) and updated >= 0 else "시각 오류")
            title = " ".join(str(row["request"]).split())[:60]
            progress(f"[{index}] {title} · {when} · 요청 {row['turns']}건{status.get(row['state'], '')}")
        choice = input().strip()
        if choice == "/exit":
            return None
        if choice in ("0", "/new"):
            break
        number = choice.removeprefix("/delete ").strip()
        if not number.isdecimal() or len(number) > 9 or not 1 <= int(number) <= len(rows):
            progress("목록의 번호를 입력하세요.")
            continue
        sid = rows[int(number) - 1]["id"]
        try:
            if not choice.startswith("/delete "):
                return store.load(sid, confirm_cancel=confirm_cancel)
            if input(f"{number}번 대화와 실행 이력을 삭제할까요? [y/N] ").lower() == "y":
                store.delete(sid)
                progress("세션을 삭제했습니다.")
        except StorageError as error:
            progress(str(error))
    return store.new()


def chat(project: Path, model, *, directory=None):
    root = resolve_project_path(project, ".")
    environment = getattr(model, "environment", None) or getattr(model, "base", type(model).__name__)
    with closing(Store(directory or KCS_ROOT, root, environment, model.model)) as store:
        visibility = " (탐색기에서 보려면 '숨긴 항목' 표시)" if sys.platform == "win32" else ""
        progress(f"저장 위치 {store.path}{visibility}\n"
                 "대화·조회한 소스 코드·오류 로그·도구 결과를 암호화 없이 저장하며 자동 삭제하지 않습니다.\n"
                 "목록에서 /delete 번호로 삭제하세요. 전체 삭제 전에는 KCS를 모두 종료하고 전용 폴더인지 확인하세요.\n"
                 "저장 폴더 접근 권한과 사내 자료 보관 규정을 확인하세요.")
        try:
            session = _select(store)
        except EOFError:
            return
        if session:
            _dialogue(session, model)


def _dialogue(session, model):
    store = session.store
    task = None

    async def submit(line):
        nonlocal session, task
        if store.failed:
            return True
        command = line.strip()
        turn = session.active_turn
        # Turn이 끝나도 그래프 반환과 답변 출력이 남아 있을 수 있다.
        if not turn and task:
            await task
        if command in ("/cancel", "/new", "/exit"):
            if turn:
                if command == "/exit" and turn.waiting:
                    if task:
                        task.cancel()
                        await task
                    return True
                turn.request_cancel()
                if task:
                    await task
                else:
                    turn.cancel()
                    progress("요청을 취소했습니다.")
            if command == "/exit":
                return True
            if command == "/new":
                session = store.new()
                task = None
                progress("새 세션을 시작했습니다.")
            elif not turn:
                progress("진행 중인 요청이 없습니다.")
        elif command == "/retry":
            if turn and turn.waiting == StepState.WAITING_CONNECTION:
                turn.active_step.retry_connection()
                if not task:
                    task = asyncio.create_task(_respond(session, None, model))
            else:
                progress("연결 대기 중에만 재시도할 수 있습니다.")
        elif command:
            if turn:
                try:
                    await run_turn(session, line, model)
                    if not task:
                        task = asyncio.create_task(_respond(session, None, model))
                except ValueError as error:
                    progress(error)
            else:
                task = asyncio.create_task(_respond(session, line, model))

    if turn := session.active_turn:
        if turn.waiting == StepState.WAITING_USER:
            print(f"[질문] {parse_question(turn.active_step.action[1])}", flush=True)
        else:
            progress(f"모델 연결 실패. 재시도 {turn.active_step.connection_retries}회. 수동 재시도 또는 취소를 기다립니다.")
    elif session.turns:
        progress(f"이전 요청 {len(session.turns)}건을 복원했습니다.")
        last = session.turns[-1]
        if last.final_answer:
            print(last.final_answer, flush=True)
        elif last.error:
            progress(f"이전 요청 실패: {last.error}")
    progress("질문을 입력하세요. 실행 중에는 추가 지시, 질문 대기 중에는 답변으로 받습니다.\n"
             "/retry 연결 재시도 · /cancel 취소 · /new 새 세션 · /exit 종료")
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

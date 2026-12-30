import asyncio
from collections.abc import Awaitable, Callable
from pathlib import Path

from src.config import MAX_LOG_CHARS
from src.graph.builder import run_graph
from src.harness import Session, TurnState
from src.storage import StorageError
from src.tools.paths import resolve_project_path


async def analyze(root: Path, request: str, model, *, progress=None) -> str:
    return await run_turn(Session(root), request, model, progress=progress, manual_retry=False)


async def run_turn(session: Session, request: str, model,
                   ask_user: Callable[[str], Awaitable[str]] | None = None, *,
                   progress: Callable[[str], None] | None = None, manual_retry=True) -> str | None:
    """진행 중인 Turn에 입력을 전달하면 None, 새 요청이면 최종 답변을 반환한다."""
    if not request.strip() or len(request) > MAX_LOG_CHARS:
        raise ValueError(f"질문이나 오류 로그를 1~{MAX_LOG_CHARS}자로 입력하세요.")
    if turn := session.active_turn:
        turn.add_input(request)
        return None
    session.start_turn(request)
    return await continue_turn(session, model, ask_user, progress=progress, manual_retry=manual_retry)


async def continue_turn(session, model, ask_user, *, progress=None, manual_retry=True):
    turn = session.active_turn
    try:
        root = resolve_project_path(session.project, ".")
        await run_graph(session, turn, root, model, ask_user, progress, manual_retry)
        return turn.final_answer
    except StorageError:
        raise
    except (asyncio.CancelledError, Exception) as error:
        if isinstance(error, asyncio.CancelledError) and turn.waiting and not turn.cancel_requested and session.store:
            # 대기 중 종료는 그래프만 정리하고 저장된 Step을 보존한다.
            raise
        if turn.state == TurnState.COMPLETED:
            raise
        if turn.cancel_requested or isinstance(error, asyncio.CancelledError):
            if turn.state != TurnState.CANCELLED:
                turn.cancel()
            raise asyncio.CancelledError from error
        turn.fail(str(error))
        raise

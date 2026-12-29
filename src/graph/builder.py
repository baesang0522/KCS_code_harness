import asyncio
from uuid import uuid4

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command
from langsmith import tracing_context

from src.graph.messages import history
from src.graph.nodes import TurnNodes
from src.graph.routes import after_model, next_step
from src.graph.state import GraphState
from src.harness.session import StepState, TurnState


# 추론, 행동 처리, 종료까지 한 Step에 최소 3칸이 필요하다.
RECURSION_LIMIT = 25


def build_graph(nodes):
    graph = StateGraph(GraphState)
    graph.add_node("infer", nodes.infer)
    graph.add_node("tool", nodes.tool)
    graph.add_node("finish", nodes.finish)
    graph.add_node("wait_user", nodes.wait_user)
    graph.add_node("wait_connection", nodes.wait_connection)
    graph.add_edge(START, "infer")
    graph.add_conditional_edges("infer", after_model)
    graph.add_conditional_edges("tool", next_step)
    graph.add_conditional_edges("wait_user", next_step)
    graph.add_edge("wait_connection", "infer")
    graph.add_edge("finish", END)
    return graph.compile(checkpointer=InMemorySaver())


async def run_graph(session, turn, root, model, ask_user, progress, manual_retry):
    nodes = TurnNodes(turn, root, model, history(session), progress, manual_retry, ask_user)
    graph = build_graph(nodes)
    config = {"configurable": {"thread_id": uuid4().hex}, "recursion_limit": RECURSION_LIMIT}
    data = {}
    # 내부망에서는 환경 변수로 활성화된 외부 추적에도 대화를 보내지 않는다.
    with tracing_context(enabled=False):
        while turn.state != TurnState.COMPLETED:
            if turn.cancel_requested:
                raise asyncio.CancelledError
            try:
                result = await graph.ainvoke(data, config)
            except (asyncio.CancelledError, Exception):
                if nodes.reply is not None:
                    nodes.reply.cancel()
                    await asyncio.gather(nodes.reply, return_exceptions=True)
                raise
            if not (pending := result.get("__interrupt__")):
                data = {}
                continue
            if pending[0].value is not None:
                data = Command(resume=await nodes.reply)
                nodes.reply = None
            else:
                if turn.cancel_requested:
                    raise asyncio.CancelledError
                step = turn.steps[-1]
                if step.state == StepState.WAITING_CONNECTION and progress:
                    progress("모델 연결 실패. 수동 재시도 또는 취소를 기다립니다.")
                if step.state == StepState.WAITING_CONNECTION:
                    await step.wait_for_retry(None)
                data = Command(resume=True)

from langgraph.graph import END

from src.graph.state import GraphState


async def next_step(state: GraphState):
    # 다음 추론과 행동 처리까지 한 실행 안에 들어갈 자리를 남긴다.
    return END if state["remaining_steps"] <= 2 else "infer"


async def after_model(state: GraphState):
    match state["name"]:
        case None:
            return await next_step(state)
        case "ask_user":
            return "wait_user"
        case "wait_connection":
            return "wait_connection"
        case "final_answer":
            return "finish"
        case _:
            return "tool"

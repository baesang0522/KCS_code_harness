from typing import TypedDict

from langgraph.managed import RemainingSteps


class GraphState(TypedDict, total=False):
    name: str | None
    answer: str | None
    feedback: str | None
    remaining_steps: RemainingSteps

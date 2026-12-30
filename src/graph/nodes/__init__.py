import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path

from langgraph.types import interrupt

from src.graph.messages import instructions, question_messages, record_tool
from src.graph.state import GraphState
from src.harness.session import StepState, Turn
from src.models.actions import ActionModel, ModelConnectionError, ModelFormatError, parse_question
from src.prompts import FORMAT_RETRY
from src.tools.registry import DEFINITIONS, run_tool


CONNECTION_DELAYS = (1, 2, 4, 8, 16)


@dataclass
class TurnNodes:
    turn: Turn
    root: Path
    model: ActionModel
    messages: list[dict]
    progress: Callable[[str], None] | None
    manual_retry: bool
    ask_user: Callable[[str], Awaitable[str]] | None
    reply: asyncio.Task | None = None
    applied: int = 0

    async def infer(self, state: GraphState):
        while True:
            action = await self._infer(state)
            if action["name"] != "ask_user":
                return action
            step = self.turn.active_step
            if not step.execute():
                return {"name": None}
            question = parse_question(step.action[1])
            if self.ask_user is None:
                raise RuntimeError(f"추가 답변이 필요합니다. 요청에 답변을 포함해 다시 시도하세요. {question}")
            # 질문 대기 전환과 콜백 시작 사이에 다른 입력을 받지 않는다.
            reply = asyncio.Task(
                step.wait_for_call(self.ask_user(question)), loop=asyncio.get_running_loop(), eager_start=True,
            )
            if not reply.done():
                self.reply = reply
                return action
            # 즉답이면 이미 예약된 추가 지시보다 먼저 다음 추론을 시작한다.
            self.messages.extend(question_messages(question, reply.result()))

    async def _infer(self, state: GraphState):
        step = self.turn.active_step
        if step is None:
            step = self.turn.start_step()
            step.infer()
            self.messages.extend(instructions(self.turn.inputs[self.applied:step.input_count]))
            self.applied = step.input_count
            feedback = None
        else:
            feedback = state["feedback"]

        while step.can_infer():
            prompt = self.messages.copy()
            if feedback:
                prompt.append({"role": "system", "content": feedback})
            try:
                action = await step.wait_for_call(self.model.ainvoke(prompt, DEFINITIONS))
            except ModelFormatError as error:
                if step.format_retries >= 2:
                    raise
                step.retry_format()
                feedback = FORMAT_RETRY.format(error=error)
            except (ModelConnectionError, ConnectionError, TimeoutError):
                if step.connection_retries < len(CONNECTION_DELAYS):
                    await step.wait_for_retry(CONNECTION_DELAYS[step.connection_retries])
                elif self.manual_retry:
                    step.wait_connection()
                    return {"name": "wait_connection", "feedback": feedback}
                else:
                    raise
            else:
                if step.state == StepState.SUPERSEDED:
                    break
                name = action["name"]
                step.decide(name, action["arguments"], tool_call_id=action.get("tool_call_id"))
                if step.state == StepState.SUPERSEDED:
                    break
                return {"name": name, "answer": action.get("answer")}
        return {"name": None}

    async def wait_user(self, state: GraphState):
        question = parse_question(self.turn.steps[-1].action[1])
        reply = interrupt(question)
        self.messages.extend(question_messages(question, reply))
        return {}

    async def wait_connection(self, state: GraphState):
        interrupt(None)
        return {}

    def _run_tool(self, name, arguments):
        if self.turn.cancel_requested:
            raise asyncio.CancelledError
        return run_tool(self.root, name, arguments)

    async def tool(self, state: GraphState):
        step = self.turn.active_step
        if step.execute():
            name, arguments = step.action
            if self.progress:
                self.progress(name)
            result = await step.wait_for_call(asyncio.to_thread(self._run_tool, name, arguments))
            if "error" in result:
                step.fail(result)
            else:
                step.complete(result)
            record_tool(self.messages, self.turn, name, arguments, result, step.tool_call_id)
        return {}

    async def finish(self, state: GraphState):
        step = self.turn.active_step
        if step.execute():
            step.complete(state["answer"])
        return {}

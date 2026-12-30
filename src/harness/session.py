"""한 실행 루프에서 접수 순서대로 갱신하는 대화 상태."""

import asyncio
from copy import deepcopy
from enum import StrEnum, auto
from pathlib import Path


class TurnState(StrEnum):
    PENDING = auto()
    RUNNING = auto()
    COMPLETED = auto()
    FAILED = auto()
    CANCELLED = auto()


class StepState(StrEnum):
    PREPARING = auto()
    INFERRING = auto()
    EXECUTING = auto()
    WAITING_USER = auto()
    WAITING_CONNECTION = auto()
    WAITING_APPROVAL = auto()
    COMPLETED = auto()
    FAILED = auto()
    SUPERSEDED = auto()
    CANCELLED = auto()


WAITING = {StepState.WAITING_USER, StepState.WAITING_CONNECTION, StepState.WAITING_APPROVAL}
FINISHED = {StepState.COMPLETED, StepState.FAILED, StepState.SUPERSEDED, StepState.CANCELLED}


class Session:
    def __init__(self, project: Path):
        self.project = project
        self._turns = []

    @property
    def turns(self):
        return tuple(self._turns)

    @property
    def active_turn(self):
        if self._turns and self._turns[-1].state in (TurnState.PENDING, TurnState.RUNNING):
            return self._turns[-1]

    def start_turn(self, request: str) -> "Turn":
        if self.active_turn:
            raise RuntimeError("진행 중인 요청이 있습니다.")
        turn = Turn(request)
        self._turns.append(turn)
        return turn


class Turn:
    def __init__(self, request: str):
        self.request = request
        self._state = TurnState.PENDING
        self._inputs = []
        self._steps = []
        self._seen = set()
        self._cancel_requested = False
        self._error = None

    @property
    def state(self):
        return self._state

    @property
    def inputs(self):
        return tuple(self._inputs)

    @property
    def steps(self):
        return tuple(self._steps)

    @property
    def active_step(self):
        if self._steps and self._steps[-1].state not in FINISHED:
            return self._steps[-1]

    @property
    def waiting(self):
        step = self.active_step
        if step and step.state in WAITING:
            return step.state

    @property
    def final_answer(self):
        if self.state == TurnState.COMPLETED:
            return self._steps[-1].result

    @property
    def error(self):
        return self._error

    @property
    def cancel_requested(self):
        return self._cancel_requested

    def _require_active(self):
        if self.state not in (TurnState.PENDING, TurnState.RUNNING) or self.cancel_requested:
            raise RuntimeError("종료되었거나 취소 중인 요청입니다.")

    def start_step(self) -> "Step":
        self._require_active()
        if self.active_step:
            raise RuntimeError("진행 중인 행동이 있습니다.")
        self._state = TurnState.RUNNING
        step = Step(self, len(self._steps) + 1)
        self._steps.append(step)
        return step

    def add_input(self, text: str):
        self._require_active()
        if not isinstance(text, str) or not text.strip():
            raise ValueError("사용자 입력이 비어 있거나 형식이 올바르지 않습니다.")
        if self.waiting == StepState.WAITING_USER:
            self.active_step._finish(StepState.COMPLETED, text)
        else:
            self._inputs.append(text)
            step = self.active_step
            if step and (step.state == StepState.WAITING_CONNECTION or step._waiting_retry):
                step._finish(StepState.SUPERSEDED)

    def repeated(self, key: str) -> bool:
        self._require_active()
        repeated = key in self._seen
        self._seen.add(key)
        return repeated

    def fail(self, error: str):
        self._require_active()
        if self.active_step:
            self.active_step._finish(StepState.FAILED, error)
        self._error = error
        self._state = TurnState.FAILED

    def request_cancel(self):
        self._require_active()
        self._cancel_requested = True
        if self.active_step:
            self.active_step._wake()

    def cancel(self):
        if self.state not in (TurnState.PENDING, TurnState.RUNNING):
            raise RuntimeError("이미 종료된 요청입니다.")
        self._cancel_requested = True
        if self.active_step:
            self.active_step._finish(StepState.CANCELLED)
        self._state = TurnState.CANCELLED


class Step:
    def __init__(self, turn: Turn, number: int):
        self._turn = turn
        self.number = number
        self._state = StepState.PREPARING
        self._result = None
        self._action = None
        self.tool_call_id = None
        self._started = False
        self._interrupt = None
        self._waiting_retry = False
        self.input_count = 0
        self.format_retries = 0
        self.connection_retries = 0

    @property
    def state(self):
        return self._state

    @property
    def action(self):
        return self._action

    @property
    def result(self):
        return deepcopy(self._result)

    def _require(self, *states):
        self._turn._require_active()
        if self._turn.active_step is not self or self.state not in states:
            raise RuntimeError("현재 행동 상태에서 허용되지 않는 전환입니다.")

    def _finish(self, state, result=None):
        self._result = deepcopy(result)
        self._state = state
        self._wake()

    def _wake(self):
        if self._interrupt is not None and not self._interrupt.done():
            self._interrupt.set_result(None)

    async def wait_for_call(self, call):
        """취소나 직접 답변이 먼저 오면 호출의 늦은 결과를 버린다."""
        async def invoke():
            result = await call
            # 대기 태스크가 재개되기 전에 들어오는 추가 지시와 순서를 보존한다.
            if self.state == StepState.WAITING_USER and not self._turn.cancel_requested:
                self._turn.add_input(result)
            return result

        loop = asyncio.get_running_loop()
        self._interrupt = loop.create_future()
        # 질문 대기 상태로 바뀐 같은 루프 차례에 콜백도 시작한다.
        task = asyncio.Task(invoke(), loop=loop, eager_start=True)
        try:
            if not task.done() and not self._interrupt.done():
                await asyncio.wait((task, self._interrupt), return_when=asyncio.FIRST_COMPLETED)
            if self._turn.cancel_requested:
                raise asyncio.CancelledError
            if self.state == StepState.COMPLETED:
                return self.result
            if self.state == StepState.INFERRING and self._superseded():
                return
            return task.result()
        finally:
            self._interrupt = None
            if not task.done():
                task.cancel()
            # 폐기한 호출에서 뒤늦게 발생한 예외도 회수한다.
            task.add_done_callback(lambda done: None if done.cancelled() else done.exception())

    def _superseded(self):
        if self.input_count != len(self._turn._inputs):
            self._finish(StepState.SUPERSEDED)
            return True
        return False

    def infer(self):
        self._require(StepState.PREPARING)
        self.input_count = len(self._turn._inputs)
        self._state = StepState.INFERRING

    def can_infer(self):
        self._turn._require_active()
        return self.state == StepState.INFERRING and not self._superseded()

    def wait_connection(self):
        self._require(StepState.INFERRING)
        if not self._superseded():
            self._state = StepState.WAITING_CONNECTION

    async def wait_for_retry(self, delay: float | None):
        """자동 재시도 간격 또는 수동 재개를 기다리며 취소와 새 지시를 받는다."""
        self._require(StepState.WAITING_CONNECTION if delay is None else StepState.INFERRING)
        if self._superseded():
            return
        self._waiting_retry = True
        self._interrupt = asyncio.get_running_loop().create_future()
        try:
            await asyncio.wait_for(self._interrupt, delay)
        except TimeoutError:
            pass
        finally:
            self._interrupt = None
            self._waiting_retry = False
        if self._turn.cancel_requested:
            raise asyncio.CancelledError
        if delay is not None and self.state != StepState.SUPERSEDED:
            self.retry_connection()

    def retry_connection(self):
        self._require(StepState.INFERRING, StepState.WAITING_CONNECTION)
        if not self._superseded():
            if self.state == StepState.WAITING_CONNECTION:
                self._wake()
            self.connection_retries += 1
            self._state = StepState.INFERRING

    def retry_format(self):
        self._require(StepState.INFERRING)
        if not self._superseded():
            self.format_retries += 1

    def decide(self, name: str, arguments: str, *, tool_call_id: str | None = None):
        self._require(StepState.INFERRING)
        if not self._superseded():
            self._action = (name, arguments)
            self.tool_call_id = tool_call_id
            self._state = StepState.EXECUTING

    def execute(self):
        self._require(StepState.EXECUTING)
        if self._started:
            raise RuntimeError("이미 실행한 행동입니다.")
        if self._superseded():
            return False
        if self.action[0] == "ask_user":
            self._state = StepState.WAITING_USER
        else:
            self._started = True
        return True

    def complete(self, result: dict | str):
        self._require(StepState.EXECUTING)
        if not self._started:
            raise RuntimeError("행동을 실행하기 전입니다.")
        final = self.action[0] == "final_answer"
        if final and self._superseded():
            return
        self._finish(StepState.COMPLETED, result)
        if final:
            self._turn._state = TurnState.COMPLETED

    def fail(self, error: dict | str):
        self._require(StepState.PREPARING, StepState.INFERRING, StepState.EXECUTING)
        self._finish(StepState.FAILED, error)

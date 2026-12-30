"""한 실행 루프에서 접수 순서대로 갱신하는 대화 상태."""

from enum import StrEnum, auto
from pathlib import Path
from time import time_ns
from uuid import uuid4

from .step import FINISHED, WAITING, Step, StepState


class TurnState(StrEnum):
    PENDING = auto()
    RUNNING = auto()
    COMPLETED = auto()
    FAILED = auto()
    CANCELLED = auto()


class Session:
    def __init__(self, project: Path, store=None):
        self.id = uuid4().hex
        self.store = store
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
        turn = Turn(request, self)
        self._turns.append(turn)
        turn.record("turn_started")
        return turn


class Turn:
    def __init__(self, request: str, session: Session):
        self.session = session
        self.id = uuid4().hex
        self.started = time_ns()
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

    def _remember(self):
        # 입력과 Step은 뒤에만 추가되고 마지막 활성 Step만 변경된다.
        step = self.active_step
        values = {k: v for k, v in vars(step).items() if k not in ("_interrupt", "_waiting_retry")} if step else None
        self._committed = (self._state, self._cancel_requested, self._error,
                           len(self._inputs), len(self._steps), values)

    def record(self, event, step=None, **details):
        if self.session.store:
            try:
                self.session.store.save(self, event, step, **details)
            except Exception:
                if event == "turn_started":
                    self.session._turns.pop()
                else:
                    self._state, self._cancel_requested, self._error, inputs, steps, values = self._committed
                    del self._inputs[inputs:]
                    del self._steps[steps:]
                    if values:
                        vars(self._steps[-1]).update(values)
                raise
            if event == "turn_finished":
                self._committed = None
            else:
                self._remember()
        if step and (step.state in FINISHED or event == "cancel_requested"):
            step._wake()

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
        step.input_count = len(self._inputs)
        self._steps.append(step)
        self.record("step_started", step, input_count=step.input_count)
        return step

    def add_input(self, text: str):
        self._require_active()
        if not isinstance(text, str) or not text.strip():
            raise ValueError("사용자 입력이 비어 있거나 형식이 올바르지 않습니다.")
        step = self.active_step
        answer = self.waiting == StepState.WAITING_USER
        if answer:
            step._finish(StepState.COMPLETED, text)
        else:
            self._inputs.append(text)
            if step and (step.state == StepState.WAITING_CONNECTION or step._waiting_retry):
                step._finish(StepState.SUPERSEDED)

        self.record("input_received", step, text=text, kind="answer" if answer else "instruction")

    def reset_repetition(self):
        self._seen.clear()

    def repeated(self, key: str) -> bool:
        self._require_active()
        repeated = key in self._seen
        self._seen.add(key)
        return repeated

    def _complete(self, step: Step):
        self._state = TurnState.COMPLETED
        self.record("turn_finished", step)

    def fail(self, error: str):
        self._require_active()
        step = self.active_step
        if step:
            step._finish(StepState.FAILED, error)
        self._error = error
        self._state = TurnState.FAILED
        self.record("turn_finished", step)

    def request_cancel(self):
        self._require_active()
        self._cancel_requested = True
        self.record("cancel_requested", self.active_step)

    def cancel(self):
        if self.state not in (TurnState.PENDING, TurnState.RUNNING):
            raise RuntimeError("이미 종료된 요청입니다.")
        self._cancel_requested = True
        step = self.active_step
        if step:
            step._finish(StepState.CANCELLED)
        self._state = TurnState.CANCELLED
        self.record("turn_finished", step)

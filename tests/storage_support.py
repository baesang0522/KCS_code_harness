import asyncio
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import AsyncMock

from src.agent import run_turn
from src.config import CONNECTION_DELAYS
from src.harness import StepState
from src.models.codex_adapter import CodexModel
from src.storage import Store


ASK = {"name": "ask_user", "arguments": '{"question":"어느 환경?"}', "answer": ""}
READ = {"name": "read_file", "arguments": '{"path":"a.py"}', "tool_call_id": "call-한글"}
FINAL = {"name": "final_answer", "arguments": "{}", "answer": "완료"}


def waiting(turn, state=StepState.WAITING_USER):
    step = turn.start_step()
    step.infer()
    if state == StepState.WAITING_USER:
        step.decide(ASK["name"], ASK["arguments"])
        step.execute()
    else:
        for _ in CONNECTION_DELAYS:
            step.retry_connection()
        step.wait_connection()
    return step


class StorageCase(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.root = self.folder / "한글 프로젝트"
        self.root.mkdir()
        (self.root / "a.py").write_text("number = 1", encoding="utf-8")
        self.store = self.open_store()
        self.path = self.store.path
        self.session = self.store.new()
        self.model = CodexModel()

    def open_store(self, project=None, environment="CodexModel", model=None):
        return self.enterContext(closing(Store(self.folder, project or self.root, environment, model)))

    def reopen(self):
        self.store.close()
        self.store = self.open_store()
        self.session = self.store.load(self.session.id)
        return self.session

    def run_actions(self, *actions, text="분석"):
        self.model.ainvoke = AsyncMock(side_effect=actions)
        return asyncio.run(run_turn(self.session, text, self.model))

    def events(self, name=None):
        return [dict(r) for r in self.store.db.execute("SELECT * FROM events ORDER BY number")
                if name is None or r["event"] == name]

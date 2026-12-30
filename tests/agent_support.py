import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from src.harness import Session
from src.models.codex_adapter import CodexModel


LOG = 'Traceback (most recent call last):\n  File "demo.py", line 2, in divide\nZeroDivisionError'
SOURCE = "def divide(n):\n    return 10 / n\n"
FINAL = {"name": "final_answer", "arguments": "{}", "answer": "demo.py:2 divide에서 0으로 나눔"}


def call(name, /, **args):
    return {"name": name, "arguments": json.dumps(args), "answer": ""}


ASK = call("ask_user", question="어느 파일?")


def conversation(invocation):
    if isinstance(invocation.args[0], list):
        return invocation.args[0]
    return json.loads(invocation.args[0].split("\n", 1)[1])["conversation"]


def tool_call(name="read_file", arguments='{"path":"demo.py"}', call_id="call_1"):
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}


class AgentCase(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve() / "project"
        self.root.mkdir()
        (self.root / "demo.py").write_text(SOURCE, encoding="utf-8")
        self.model = CodexModel()
        self.session = Session(self.root)

import asyncio
import json
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path
from queue import Queue
from unittest.mock import AsyncMock, patch

from src.agent import continue_turn, run_turn
from src.harness import StepState, TurnState
from src.models.actions import ModelFormatError
from src.models.codex_adapter import CodexModel
from src.models.server import ServerModel
from src.prompts import ACTIONS
from src.storage import StorageError
from src.terminal import _dialogue, _select, chat

from tests.storage_support import ASK, FINAL, READ, StorageCase, waiting


def dialogue(directory, project, adapter, mode, stage):
    output = Queue()
    prompts = []

    def emit(text, **kwargs):
        output.put(text)

    def expect(text):
        while text not in output.get(timeout=3):
            pass

    def lines():
        if stage == "continuous" or stage == "start":
            yield "분석"
        else:
            yield "1"
        expect("어느 환경?" if mode == "ask" else "수동 재시도")
        if stage in ("continuous", "finish"):
            yield "운영" if mode == "ask" else "/retry"
            expect("완료")
        yield "/exit"

    def next_action(messages):
        prompts.append(messages)
        n = len(prompts)
        if stage == "finish":
            return FINAL
        if n <= 2:
            return {"name": "read_file", "arguments": READ["arguments"], "answer": ""}
        if mode == "ask" and n == 3:
            return ASK
        if mode == "retry":
            if n == 3:
                raise ModelFormatError("형식 오류")
            if n <= 9:
                raise TimeoutError
        return FINAL

    async def codex(prompt, schema):
        return next_action(json.loads(prompt.removeprefix(model.prefix + ACTIONS))["conversation"])

    def server(base, endpoint, payload, **kwargs):
        action = next_action(payload["messages"])
        if action["answer"]:
            message = {"content": action["answer"]}
        else:
            function = {"name": action["name"], "arguments": action["arguments"]}
            message = {"tool_calls": [{"id": str(len(prompts)), "type": "function", "function": function}]}
        return {"choices": [{"message": message}]}

    model = CodexModel() if adapter == "codex" else ServerModel("https://llm", "test")
    with (
        patch("src.graph.nodes.turn.CONNECTION_DELAYS", (0,) * 5),
        patch("builtins.input", side_effect=lines()),
        patch("src.terminal.print", side_effect=emit),
        patch.object(CodexModel, "_execute", side_effect=codex),
        patch("src.models.server._request", side_effect=server),
    ):
        chat(Path(project), model, directory=Path(directory))
    return prompts


class ResumeTests(StorageCase):
    def test_pending_question_and_connection_resume_in_fresh_processes(self):
        # 실제 터미널의 입력 스레드와 이벤트 루프를 유지하고 외부 모델만 대체한다.
        script = (
            "import json, sys; from tests.test_storage_resume import dialogue; "
            "print(json.dumps(dialogue(*sys.argv[1:])))"
        )
        for mode in ("ask", "retry"):
            for adapter in ("codex", "server"):
                with self.subTest(mode=mode, adapter=adapter):
                    folder = self.folder / (mode + adapter)
                    (folder / "control").mkdir(parents=True)

                    def invoke(stage):
                        work = folder / "control" if stage == "continuous" else folder
                        proc = subprocess.run([sys.executable, "-X", "utf8", "-c", script, str(work),
                                               str(self.root), adapter, mode, stage],
                                              capture_output=True, text=True, timeout=12)
                        self.assertEqual(proc.returncode, 0, proc.stderr)
                        return json.loads(proc.stdout)

                    control = invoke("continuous")
                    before = invoke("start")
                    self.assertEqual(len(before), 3 if mode == "ask" else 9)
                    self.assertEqual(invoke("pause"), [])
                    after = invoke("finish")
                    self.assertEqual(len(after), 1)
                    self.assertEqual(before + after, control)
                    self.assertIn("warning", str(after))
                    if mode == "retry":
                        self.assertEqual(after[0], before[-1])
                    else:
                        self.assertEqual(str(after).count("운영"), 1)
                    with closing(sqlite3.connect(folder / "kcsh" / "sessions.db")) as db:
                        self.assertEqual(db.execute("SELECT state FROM turns").fetchall(), [("completed",)])
                        rows = db.execute("SELECT format_retries,connection_retries FROM steps ORDER BY number").fetchall()
                        self.assertEqual(len(rows), 4 if mode == "ask" else 3)
                        self.assertEqual(rows[-1], (0, 0) if mode == "ask" else (1, 6))

    def test_restored_wait_handles_new_input_cancel_or_retry(self):
        for state, command in (
            (StepState.WAITING_USER, "/cancel"), (StepState.WAITING_USER, "/new"),
            (StepState.WAITING_CONNECTION, "/cancel"), (StepState.WAITING_CONNECTION, "/new"),
            (StepState.WAITING_CONNECTION, "범위 변경"), (StepState.WAITING_CONNECTION, "/retry"),
        ):
            with self.subTest(state=state, command=command):
                self.session = self.store.new()
                turn = self.session.start_turn("질문")
                turn.add_input("첫 지시")
                step = waiting(turn, state)
                self.reopen()
                turn = self.session.active_turn
                self.assertEqual(step.id, turn.active_step.id)
                if command in ("/cancel", "/new"):
                    with patch("builtins.input", side_effect=[command, "/exit"]), patch("src.terminal.print"):
                        _dialogue(self.session, self.model)
                    self.assertEqual(self.reopen().turns[-1].state, TurnState.CANCELLED)
                else:
                    if command == "/retry":
                        turn.active_step.retry_connection()
                    else:
                        turn.add_input(command)
                    self.model.ainvoke = AsyncMock(return_value=FINAL)
                    asyncio.run(continue_turn(self.session, self.model, None))
                    messages = self.model.ainvoke.await_args.args[0]
                    self.assertEqual([m["content"] for m in messages[1:]], ["질문", "첫 지시"] + (
                        [] if command == "/retry" else [command]))
                    self.assertEqual(len(turn.steps), 1 if command == "/retry" else 2)
                    if command != "/retry":
                        self.assertEqual(turn.steps[0].state, StepState.SUPERSEDED)

    def test_process_exit_releases_lock_and_preserves_only_committed_state(self):
        script = """
import os, sys
from pathlib import Path
from src.storage import Store

store = Store(Path(sys.argv[1]), Path(sys.argv[2]), "CodexModel", None)
session = store.new()
turn = session.start_turn("재시작")
step = turn.start_step()
step.infer()
step.decide("ask_user", '{"question":"환경?"}')
step.execute()
if sys.argv[3] == "before":
    store.db.execute("BEGIN IMMEDIATE")
    store.db.execute("UPDATE steps SET state='completed'")
elif sys.argv[3] == "after":
    turn.add_input("운영")
print(session.id, flush=True)
os._exit(0)
"""
        for stage in ("waiting", "before", "after"):
            with self.subTest(stage=stage):
                sid = subprocess.check_output([sys.executable, "-c", script, str(self.folder), str(self.root), stage],
                                              text=True, timeout=10).strip()
                session = self.store.load(sid)
                turn = session.turns[0]
                if stage == "after":
                    self.assertEqual(turn.state, TurnState.FAILED)
                    self.assertEqual(turn.steps[0].result, "운영")
                else:
                    self.assertEqual(turn.waiting, StepState.WAITING_USER)
                    self.assertIsNone(turn.steps[0].result)
                self.store.release()

    def test_invalid_reply_does_not_consume_pending_question(self):
        waiting(self.session.start_turn("질문"))
        self.reopen()
        for answer in ("  ", "x" * 200001):
            with self.subTest(length=len(answer)), self.assertRaises(ValueError):
                asyncio.run(run_turn(self.session, answer, self.model))
        self.assertEqual(self.reopen().active_turn.waiting, StepState.WAITING_USER)

    def test_mismatched_model_requires_explicit_cancellation(self):
        for state in (StepState.WAITING_USER, StepState.WAITING_CONNECTION):
            with self.subTest(state=state):
                old = self.open_store(model="A")
                session = old.new()
                waiting(session.start_turn("보존할 요청"), state)
                old.close()
                new = self.open_store(model="B")
                with self.assertRaisesRegex(StorageError, "A.*B"):
                    new.load(session.id)
                with patch("builtins.input", side_effect=["1", "n", "/exit"]), patch("src.terminal.progress"):
                    self.assertIsNone(_select(new))
                self.assertEqual(old.load(session.id).active_turn.waiting, state)
                old.close()
                with patch("builtins.input", side_effect=["1", "y"]), patch("src.terminal.progress"):
                    session = _select(new)
                self.assertEqual(session.turns[-1].state, TurnState.CANCELLED)
                session.start_turn("새 요청").fail("준비 실패")
                models = new.db.execute("SELECT model FROM turns WHERE session_id=? ORDER BY number", (session.id,))
                self.assertEqual([row[0] for row in models], ["A", "B"])
                new.close()
                self.assertIsNone(old.load(session.id).active_turn)

import asyncio
import json
import sqlite3
from contextlib import closing
from unittest.mock import AsyncMock, patch

from src.agent import continue_turn, run_turn
from src.config import CONNECTION_DELAYS
from src.harness import StepState, TurnState
from src.models.server import ServerModel
from src.storage import StorageError
from src.terminal import _select

from tests.storage_support import ASK, FINAL, READ, StorageCase, waiting


class StorageTests(StorageCase):
    def test_tool_event_without_step_rolls_back(self):
        turn = self.session.start_turn("분석")
        with self.assertRaises(StorageError):
            turn.record("tool_finished", duration_ns=1)
        self.assertEqual([event["event"] for event in self.events()], ["turn_started"])
        self.assertFalse(self.store.db.in_transaction)

    def test_model_events_and_tool_body_not_copied(self):
        with patch("src.storage.store.time_ns", return_value=123):
            self.run_actions(READ, FINAL)
        events = self.events()
        self.assertEqual([r["event"] for r in events], [
            "turn_started", "step_started", "model_started", "model_finished", "tool_started",
            "tool_finished", "step_finished", "step_started", "model_started", "model_finished",
            "step_finished", "turn_finished",
        ])
        self.assertEqual([r["number"] for r in events], list(range(1, 13)))
        self.assertEqual(len({r["recorded"] for r in events}), 1)
        self.assertIsNone(json.loads(events[3]["details"])["input_tokens"])
        self.assertGreater(json.loads(events[5]["details"])["size_bytes"], 0)
        self.assertNotIn("number = 1", str(events))
        self.assertNotIn("분석", str(events))
        self.assertEqual(self.store.db.execute("PRAGMA foreign_key_check").fetchall(), [])

    def test_native_usage_allowlist(self):
        model = ServerModel("https://llm", "only")
        response = {"choices": [{"message": {"content": "완료"}}],
                    "usage": {"prompt_tokens": 80, "completion_tokens": 5, "secret": "private-key"}}
        with patch("src.models.server._request", return_value=response):
            asyncio.run(run_turn(self.session, "분석", model))
        detail = json.loads(self.events("model_finished")[0]["details"])
        self.assertEqual((detail["input_tokens"], detail["output_tokens"]), (80, 5))
        self.assertNotIn("private-key", self.path.read_bytes().decode(errors="ignore"))

    def test_scope_lock_and_delete(self):
        turn = self.session.start_turn("질문")
        waiting(turn)
        turn.add_input("답변")
        turn.cancel()
        other = self.open_store()
        for operation in (other.load, other.delete):
            with self.subTest(operation=operation.__name__), self.assertRaisesRegex(StorageError, "사용 중"):
                operation(self.session.id)
        self.store.close()
        for wrong in (self.open_store(project=self.folder), self.open_store(environment="internal")):
            self.assertEqual(wrong.sessions(), [])
            for operation in (wrong.load, wrong.delete):
                with self.subTest(scope=wrong.scope, op=operation.__name__), self.assertRaises(StorageError):
                    operation(self.session.id)
        other.delete(self.session.id)
        for table in ("sessions", "inputs", "turns", "steps", "events"):
            self.assertEqual(other.db.execute(f"SELECT count(*) FROM {table}").fetchone()[0], 0)
        self.assertTrue((self.root / "a.py").is_file())

    def test_session_order_selection_and_deletion_confirmation(self):
        self.run_actions(FINAL, text="첫 요청")
        self.session = self.store.new()
        self.run_actions(FINAL, text="둘째")
        self.run_actions(FINAL, text="추가")
        self.store.close()
        other = self.open_store()
        self.assertEqual([(r["request"], r["turns"]) for r in other.sessions()], [("둘째", 2), ("첫 요청", 1)])
        with patch("builtins.input", side_effect=["9", "/delete 2", "n", "/delete 2", "y", "1"]), \
                patch("src.terminal.progress"):
            self.assertEqual(_select(other).id, self.session.id)
        self.assertEqual(len(other.sessions()), 1)

    def test_transaction_rolls_back_and_blocks_more_work(self):
        for failure in ("waiting_user", "input_received", "tool_started", "tool_finished", "turn_finished"):
            with self.subTest(failure=failure):
                self.store.close()
                self.store = self.open_store()
                self.session = self.store.new()
                turn = self.session.start_turn(failure)
                db = self.store.db
                db.execute(f"""CREATE TEMP TRIGGER stop BEFORE INSERT ON events WHEN NEW.event='{failure}'
                               BEGIN SELECT raise(ABORT, 'disk full'); END""")
                self.model.ainvoke = AsyncMock(side_effect=[READ, FINAL] if "tool" in failure else [FINAL])
                with self.assertRaises(StorageError), patch("src.graph.nodes.turn.run_tool", return_value={}) as tool:
                    if failure in ("waiting_user", "input_received"):
                        waiting(turn)
                        turn.add_input("응답")
                    else:
                        asyncio.run(continue_turn(self.session, self.model, None))
                self.assertTrue(self.store.failed)
                self.assertIsNone(turn.final_answer)
                self.assertEqual(turn.state, TurnState.RUNNING)
                self.assertEqual(turn.active_step.state, {
                    "input_received": StepState.WAITING_USER, "waiting_user": StepState.PREPARING,
                    "tool_started": StepState.INFERRING, "tool_finished": StepState.EXECUTING,
                    "turn_finished": StepState.INFERRING,
                }[failure])
                self.assertIsNone(turn.active_step.result)
                self.assertEqual(tool.call_count, int(failure == "tool_finished"))
                self.assertFalse(db.in_transaction)
                self.assertEqual(db.execute("SELECT count(*) FROM inputs WHERE turn_id=?", (turn.id,)).fetchone()[0], 0)
                self.assertIsNone(db.execute("SELECT ended FROM turns WHERE id=?", (turn.id,)).fetchone()[0])
                self.assertEqual(self.reopen().active_turn is not None, failure == "input_received")

    def test_database_locked(self):
        self.run_actions(FINAL)
        self.store.db.execute("PRAGMA busy_timeout=0")
        with closing(sqlite3.connect(self.path)) as other:
            other.execute("BEGIN IMMEDIATE")
            with self.assertRaises(StorageError):
                self.run_actions(FINAL)
            self.model.ainvoke.assert_not_awaited()
            self.assertEqual(len(self.session.turns), 1)
        self.assertEqual(len(self.reopen().turns), 1)

    def test_load_commit_failure_releases_session_lock(self):
        waiting(self.session.start_turn("질문"))
        sid = self.session.id
        self.store.release()
        self.store.db.execute("PRAGMA busy_timeout=0")
        with closing(sqlite3.connect(self.path)) as reader:
            # 읽기 트랜잭션은 UPDATE를 허용하고 마지막 커밋만 막는다.
            reader.execute("BEGIN")
            reader.execute("SELECT * FROM sessions").fetchall()
            with self.assertRaisesRegex(StorageError, "database is locked"):
                self.store.load(sid)
        self.assertFalse(self.store.db.in_transaction)
        other = self.open_store()
        self.assertEqual(other.load(sid).active_turn.waiting, StepState.WAITING_USER)
        other.close()
        self.assertEqual(self.store.load(sid).active_turn.waiting, StepState.WAITING_USER)

    def test_failed_second_claim_keeps_original_session_locked(self):
        self.session.start_turn("요청").cancel()
        sid = self.session.id
        with self.assertRaises(StorageError):
            self.store.load(sid)
        with self.assertRaisesRegex(StorageError, "사용 중"):
            self.open_store().load(sid)
        self.session.start_turn("후속").cancel()

    def test_interrupted_model_confirmation_releases_lock_and_keeps_wait(self):
        waiting(self.session.start_turn("질문"))
        sid = self.session.id
        self.store.close()
        other = self.open_store(model="other")

        def interrupt(message):
            raise KeyboardInterrupt

        with self.assertRaises(KeyboardInterrupt):
            other.load(sid, confirm_cancel=interrupt)
        self.assertEqual(self.store.load(sid).active_turn.waiting, StepState.WAITING_USER)

    def test_failed_reply_restores_the_same_pending_objects(self):
        waiting(self.session.start_turn("질문"))
        turn = self.reopen().active_turn
        step = turn.active_step
        self.store.db.execute("PRAGMA query_only=ON")
        with self.assertRaises(StorageError):
            turn.add_input("운영")
        self.assertIs(self.session.active_turn, turn)
        self.assertIs(turn.active_step, step)
        self.assertEqual(turn.waiting, StepState.WAITING_USER)
        self.assertIsNone(step.result)
        self.assertEqual(self.reopen().active_turn.waiting, StepState.WAITING_USER)

    def test_unsaved_instruction_and_retry_are_rolled_back(self):
        for command in ("지시", "/retry", "/cancel"):
            with self.subTest(command=command):
                self.store = self.open_store()
                self.session = self.store.new()
                turn = self.session.start_turn(command)
                step = waiting(turn, StepState.WAITING_CONNECTION)
                self.store.db.execute("PRAGMA query_only=ON")
                with self.assertRaises(StorageError):
                    if command == "/retry":
                        step.retry_connection()
                    elif command == "/cancel":
                        turn.request_cancel()
                    else:
                        turn.add_input(command)
                self.assertFalse(turn.cancel_requested)
                self.assertEqual(turn.inputs, ())
                self.assertEqual(step.connection_retries, len(CONNECTION_DELAYS))
                self.assertEqual(turn.waiting, StepState.WAITING_CONNECTION)

    def test_cancel_running_model_records_one_local_duration_even_if_it_returns_late(self):
        async def cancel():
            started = asyncio.Event()

            async def infer(*args):
                started.set()
                try:
                    await asyncio.Future()
                except asyncio.CancelledError:
                    return FINAL

            self.model.ainvoke = AsyncMock(side_effect=infer)
            task = asyncio.create_task(run_turn(self.session, "취소", self.model))
            await asyncio.wait_for(started.wait(), 2)
            self.session.active_turn.request_cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task

        asyncio.run(cancel())
        cancelled, = self.events("model_cancelled")
        self.assertGreaterEqual(cancelled["duration_ns"], 0)
        self.assertEqual(json.loads(cancelled["details"])["attempt"], 1)
        self.assertEqual(cancelled["step_id"], self.events("model_started")[0]["step_id"])
        self.assertFalse(self.events("model_finished") or self.events("model_failed"))
        self.assertEqual(self.reopen().turns[0].state, TurnState.CANCELLED)

    def test_cancelling_after_model_return_does_not_double_count(self):
        async def cancel_at_question(question):
            self.session.active_turn.request_cancel()
            await asyncio.Future()

        self.model.ainvoke = AsyncMock(return_value=ASK)
        with self.assertRaises(asyncio.CancelledError):
            asyncio.run(run_turn(self.session, "질문", self.model, cancel_at_question))
        self.assertEqual(len(self.events("model_finished")), 1)
        self.assertFalse(self.events("model_cancelled"))

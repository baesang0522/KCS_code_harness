import asyncio
import sqlite3
from unittest.mock import AsyncMock, patch

from src.agent import continue_turn, run_turn
from src.graph.messages import history
from src.harness import StepState, TurnState
from src.storage import StorageError
from src.terminal import _select

from tests.storage_support import FINAL, READ, StorageCase, waiting


class RestoreTests(StorageCase):
    def test_mixed_history_round_trip(self):
        turn = self.session.start_turn("분석")
        turn.add_input("추가")
        waiting(turn)
        turn.add_input("운영")
        turn.add_input("짧게")
        waiting(turn)
        turn.add_input("개발")
        turn.fail("중단")
        self.run_actions(READ, dict(READ, arguments="{}"), FINAL)
        self.run_actions(FINAL, text="요약")
        before = history(self.session)
        ids = [s.id for t in self.session.turns for s in t.steps]
        restored = self.reopen()
        self.assertEqual(history(restored), before)
        self.assertEqual(ids, [s.id for t in restored.turns for s in t.steps])
        self.assertEqual(restored.turns[0].inputs, ("추가", "짧게"))
        self.assertEqual(restored.turns[1].steps[1].state, StepState.FAILED)
        self.assertEqual(restored.turns[1].steps[0].tool_call_id, "call-한글")
        self.assertEqual(restored.turns[2].final_answer, "완료")
        self.assertEqual([r[0] for r in self.store.db.execute(
            "SELECT result FROM steps WHERE name='ask_user'")], [None, None])

    def test_superseded_model_is_counted_but_not_replayed(self):
        async def infer(*args):
            if self.model.ainvoke.await_count == 1:
                self.session.active_turn.add_input("새 지시")
                return READ
            return FINAL
        with patch("src.graph.nodes.turn.run_tool") as tool:
            self.model.ainvoke = AsyncMock(side_effect=infer)
            asyncio.run(run_turn(self.session, "분석", self.model))
            self.reopen()
            tool.assert_not_called()
        self.assertEqual(len(self.events("model_finished")), 2)
        self.assertEqual(self.session.turns[0].steps[0].state, StepState.SUPERSEDED)
        self.assertEqual([m["content"] for m in history(self.session)[1:]], ["분석", "새 지시", "완료"])

    def test_recover_incomplete_turns_without_replay(self):
        for stage in ("pending", "preparing", "inferring", "executing", "cancel_requested", "failed", "cancelled"):
            with self.subTest(stage=stage):
                turn = self.session.start_turn(stage)
                if stage == "preparing":
                    turn.start_step()
                if stage == "inferring":
                    turn.start_step().infer()
                if stage == "executing":
                    step = turn.start_step()
                    step.infer()
                    step.decide(READ["name"], READ["arguments"])
                    step.execute()
                if stage == "cancel_requested":
                    waiting(turn)
                    turn.request_cancel()
                if stage == "cancelled":
                    turn.cancel()
                if stage == "failed":
                    turn.fail("준비 실패")
                with patch("src.graph.nodes.turn.run_tool") as tool:
                    self.reopen()
                    tool.assert_not_called()
                last = self.session.turns[-1]
                self.assertIsNone(self.session.active_turn)
                self.assertIsNone(last.active_step)
                self.assertEqual(last.state, TurnState.CANCELLED if stage.startswith("cancel") else TurnState.FAILED)
                if stage == "executing":
                    self.assertIn("미확인", last.error)

    def test_inconsistent_session_refused(self):
        turn = self.session.start_turn("분석")
        waiting(turn)
        self.store.release()
        # 기존 DB에는 생성 시점의 CHECK 제약이 없을 수 있다.
        self.store.db.execute("PRAGMA ignore_check_constraints=ON")
        for update in ("number=9", "state='invalid'", "input_count=4", "name='read_file'",
                       "state='waiting_approval'", "connection_retries=-1"):
            with self.subTest(update=update), self.store.db:
                self.store.db.execute(f"UPDATE steps SET {update}")
                with self.assertRaises(StorageError):
                    self.store.load(self.session.id)
        self.assertEqual(self.store.load(self.session.id).active_turn.waiting, StepState.WAITING_USER)

    def test_new_query_sees_file_changes_and_history_keeps_original(self):
        self.run_actions(READ, FINAL)
        target = self.root / "a.py"
        target.write_text("number = 2")
        self.reopen()
        self.run_actions(READ, FINAL, text="지금은?")
        target.unlink()
        self.run_actions(READ, FINAL, text="다시 확인")
        self.run_actions(FINAL, text="설명 요약")
        self.model.ainvoke.assert_awaited_once()
        old, new, missing, _ = self.reopen().turns
        self.assertIn("number = 1", str(old.steps[0].result))
        self.assertIn("number = 2", str(new.steps[0].result))
        self.assertIn("error", missing.steps[0].result)

    def test_restore_rejects_removed_project_without_querying_model(self):
        waiting(self.session.start_turn("분석"))
        self.reopen()
        self.session.active_turn.add_input("운영")
        self.root.rename(self.folder / "이동")
        self.model.ainvoke = AsyncMock()
        with self.assertRaises(FileNotFoundError):
            asyncio.run(continue_turn(self.session, self.model, None))
        self.model.ainvoke.assert_not_awaited()
        self.assertEqual(self.session.turns[-1].state, TurnState.FAILED)

    def test_file_added_after_empty_search(self):
        find = {"name": "find_files", "arguments": '{"name":"new.py"}'}
        self.run_actions(find, FINAL)
        (self.root / "new.py").touch()
        self.reopen()
        self.run_actions(find, FINAL)
        old, new = self.session.turns
        self.assertEqual(old.steps[0].result["items"], [])
        self.assertEqual(new.steps[0].result["items"], [{"path": "new.py"}])

    def test_new_schema_rejects_fractional_counters_and_invalid_time(self):
        waiting(self.session.start_turn("검사"))
        for field in ("input_count=0.5", "started='bad'", "format_retries=-1", "connection_retries=1.5"):
            with self.subTest(field=field), self.assertRaises(sqlite3.IntegrityError):
                self.store.db.execute(f"UPDATE steps SET {field}")

    def test_old_schema_corruption_rejected_before_use(self):
        turn = self.session.start_turn("검사")
        turn.add_input("추가")
        waiting(turn)
        turn.add_input("답")
        waiting(turn, StepState.WAITING_CONNECTION)
        self.store.release()
        db = self.store.db
        db.execute("PRAGMA ignore_check_constraints=ON")
        for sql in (
            "UPDATE steps SET input_count=0.5 WHERE number=1",
            "UPDATE steps SET connection_retries=0 WHERE number=2",
            "UPDATE steps SET state='inferring' WHERE number=2",
            "UPDATE steps SET format_retries=0.5",
            "UPDATE steps SET started='bad'",
            "UPDATE turns SET started=1.5",
            "UPDATE inputs SET received='bad'",
            "UPDATE events SET event='waiting_user' WHERE event='waiting_connection'",
            "UPDATE events SET recorded='bad'",
            "UPDATE events SET duration_ns=-1",
            "UPDATE events SET number=99 WHERE number=1",
            "UPDATE events SET step_id=NULL WHERE event='waiting_connection'",
            "UPDATE sessions SET updated='bad'",
        ):
            with self.subTest(sql=sql), db:
                db.execute(sql)
                with self.assertRaises(StorageError):
                    self.store.load(self.session.id)
        self.assertEqual(self.store.load(self.session.id).active_turn.waiting, StepState.WAITING_CONNECTION)

    def test_bad_timestamp_does_not_block_other_sessions(self):
        self.run_actions(FINAL)
        bad = self.session.id
        self.session = self.store.new()
        self.run_actions(FINAL)
        self.store.release()
        with self.store.db as db:
            db.execute("PRAGMA ignore_check_constraints=ON")
            db.execute("UPDATE sessions SET updated='bad' WHERE id=?", (bad,))
        with patch("builtins.input", side_effect=["1", "2"]), patch("src.terminal.progress") as output:
            self.assertEqual(_select(self.store).id, self.session.id)
        self.assertIn("시각 오류", str(output.call_args_list))
        self.assertEqual(db.execute("SELECT updated FROM sessions WHERE id=?", (bad,)).fetchone()[0], "bad")

import unittest
from pathlib import Path
from typing import get_type_hints

from src.harness import Session, Step, StepState, Turn, TurnState


def decision(turn, name="read_file"):
    step = turn.start_step()
    step.infer()
    step.decide(name, "{}")
    return step


class SessionTests(unittest.TestCase):
    def setUp(self):
        self.session = Session(Path("project"))
        self.turn = self.session.start_turn("첫 요청")

    def test_step_and_turn_type_hints_resolve_at_runtime(self):
        self.assertIs(get_type_hints(Step.__init__)["turn"], Turn)
        self.assertIs(get_type_hints(Turn.start_step)["return"], Step)

    def test_history_and_turn_local_context(self):
        self.turn.add_input("첫 지시")
        self.turn.add_input("다음 지시")
        self.assertFalse(self.turn.repeated("호출과 결과"))
        self.assertTrue(self.turn.repeated("호출과 결과"))
        tool = decision(self.turn)
        self.assertEqual((tool.number, tool.input_count, tool.action), (1, 2, ("read_file", "{}")))
        tool.execute()
        result = {"items": []}
        tool.complete(result)
        result["items"].append("변경")
        tool.result["items"].append("변경")
        final = decision(self.turn, "final_answer")
        final.execute()
        final.complete("결론")
        self.assertEqual(self.turn.state, TurnState.COMPLETED)
        self.assertEqual(self.turn.final_answer, "결론")
        self.assertIsNone(self.session.active_turn)

        other = Session(self.session.project)
        self.assertEqual(other.turns, ())
        other.start_turn("별도 요청").fail("준비 실패")
        second = self.session.start_turn("후속 요청")
        self.assertEqual([t.request for t in self.session.turns], ["첫 요청", "후속 요청"])
        self.assertEqual(self.turn.inputs, ("첫 지시", "다음 지시"))
        self.assertEqual([(s.number, s.result) for s in self.turn.steps], [(1, {"items": []}), (2, "결론")])
        self.assertEqual(second.inputs, ())
        self.assertEqual(second.steps, ())
        self.assertFalse(second.repeated("호출과 결과"))
        for operation in (self.turn.start_step, self.turn.cancel, lambda: self.turn.add_input("늦음"),
                          lambda: final.complete("변경"), lambda: self.turn.fail("오류")):
            with self.assertRaises(RuntimeError):
                operation()
        self.assertEqual(self.turn.final_answer, "결론")
        self.assertIs(self.session.active_turn, second)

    def test_pending_failure_without_step(self):
        self.assertEqual(self.turn.state, TurnState.PENDING)
        with self.assertRaises(RuntimeError):
            self.session.start_turn("중복")
        self.turn.fail("준비 실패")
        self.assertEqual(self.turn.state, TurnState.FAILED)
        self.assertEqual(self.turn.steps, ())
        with self.assertRaises(RuntimeError):
            self.turn.start_step()
        with self.assertRaises(RuntimeError):
            self.turn.fail("다른 오류")
        self.assertEqual(self.turn.error, "준비 실패")
        self.session.start_turn("다시 요청")

    def check_wait(self, step, state):
        with self.assertRaises(RuntimeError):
            self.session.start_turn("중복")
        with self.assertRaises(RuntimeError):
            self.turn.start_step()
        with self.assertRaises(RuntimeError):
            step.infer()
        self.assertIs(self.session.active_turn, self.turn)
        self.assertEqual(self.turn.state, TurnState.RUNNING)
        self.assertEqual(self.turn.steps, (step,))
        self.assertIs(self.turn.active_step, step)
        self.assertEqual(self.turn.waiting, state)

    def test_answer_finishes_original_step(self):
        step = decision(self.turn, "ask_user")
        step.execute()
        self.check_wait(step, StepState.WAITING_USER)
        with self.assertRaises(RuntimeError):
            step.complete("도구 결과")
        self.turn.add_input("답변")
        self.assertEqual((step.state, step.result), (StepState.COMPLETED, "답변"))
        self.assertEqual(self.turn.inputs, ())
        self.assertIsNone(self.turn.waiting)
        self.assertEqual(self.turn.start_step().number, 2)

    def test_retries_resume_original_step(self):
        step = self.turn.start_step()
        step.infer()
        step.retry_format()
        step.retry_connection()
        step.wait_connection()
        self.check_wait(step, StepState.WAITING_CONNECTION)
        with self.assertRaises(RuntimeError):
            step.retry_format()
        step.retry_connection()
        self.assertIsNone(self.turn.waiting)
        self.assertIs(self.turn.active_step, step)
        self.assertEqual(step.state, StepState.INFERRING)
        self.assertEqual((step.format_retries, step.connection_retries), (1, 2))

    def test_invalid_transitions_and_recovery(self):
        step = self.turn.start_step()
        self.assertEqual(step.state, StepState.PREPARING)
        with self.assertRaises(RuntimeError):
            step.decide("read_file", "{}")
        step.infer()
        with self.assertRaises(RuntimeError):
            step.execute()
        step.decide("read_file", "{}")
        with self.assertRaises(RuntimeError):
            step.complete({})
        step.execute()
        with self.assertRaises(RuntimeError):
            step.execute()
        step.fail("파일 없음")
        self.assertEqual(step.state, StepState.FAILED)
        retry = self.turn.start_step()
        with self.assertRaises(RuntimeError):
            step.complete({})
        self.assertEqual(step.result, "파일 없음")
        self.turn.fail("복구 불가")
        self.assertEqual(retry.state, StepState.FAILED)
        self.assertEqual(self.turn.state, TurnState.FAILED)

    def test_new_instructions_discard_only_uncommitted_work(self):
        inference = self.turn.start_step()
        inference.infer()
        self.turn.add_input("지시 1")
        inference.decide("read_file", "{}")
        self.assertIsNone(inference.action)
        pending = decision(self.turn)
        self.turn.add_input("지시 2")
        self.assertFalse(pending.execute())
        final = decision(self.turn, "final_answer")
        final.execute()
        self.turn.add_input("지시 3")
        final.complete("이전 결론")
        for step in (inference, pending, final):
            self.assertEqual(step.state, StepState.SUPERSEDED)
            with self.assertRaises(RuntimeError):
                step.complete("늦은 결과")
            self.assertIsNone(step.result)
        self.assertIsNone(self.turn.final_answer)
        running = decision(self.turn)
        self.assertTrue(running.execute())
        self.turn.add_input("지시 4")
        running.complete({"count": 0})
        self.assertEqual(running.result, {"count": 0})
        self.assertEqual(decision(self.turn).input_count, 4)

    def test_instruction_stops_retries(self):
        step = self.turn.start_step()
        step.infer()
        self.turn.add_input("변경")
        step.retry_connection()
        self.assertEqual(step.connection_retries, 0)
        self.assertEqual(step.state, StepState.SUPERSEDED)
        waiting = self.turn.start_step()
        waiting.infer()
        waiting.wait_connection()
        self.turn.add_input("다시 변경")
        self.assertEqual(waiting.state, StepState.SUPERSEDED)
        self.assertIsNone(self.turn.waiting)
        self.assertEqual(decision(self.turn).input_count, 2)

    def test_cancel_blocks_late_results_even_after_next_request(self):
        step = decision(self.turn)
        step.execute()
        self.turn.request_cancel()
        with self.assertRaises(RuntimeError):
            step.complete("취소 중")
        self.turn.cancel()
        next_turn = self.session.start_turn("새 요청")
        for operation in (lambda: step.complete("늦은 결과"), self.turn.start_step, self.turn.cancel):
            with self.assertRaises(RuntimeError):
                operation()
        self.assertEqual(self.turn.state, TurnState.CANCELLED)
        self.assertEqual(step.state, StepState.CANCELLED)
        self.assertIsNone(step.result)
        self.assertEqual(next_turn.steps, ())

    def test_cancel_while_waiting(self):
        step = decision(self.turn, "ask_user")
        step.execute()
        self.turn.cancel()
        with self.assertRaises(RuntimeError):
            self.turn.add_input("늦은 답변")
        self.assertIsNone(self.turn.waiting)
        self.assertEqual(step.state, StepState.CANCELLED)
        self.assertIsNone(self.session.active_turn)

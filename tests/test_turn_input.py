import asyncio
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

from src.agent import run_turn
from src.harness import Session, Step, StepState, TurnState


FINAL = {"name": "final_answer", "arguments": "{}", "answer": "새 결론"}
READ = {"name": "read_file", "arguments": "{}"}
ASK = {"name": "ask_user", "arguments": '{"question":"대상?"}'}


class TurnInputTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.new_session()

    def new_session(self):
        self.session = Session(Path.cwd())
        self.model = Mock(ainvoke=AsyncMock())
        self.ask = AsyncMock()

    def run_request(self, text="분석"):
        return run_turn(self.session, text, self.model, self.ask)

    def history(self):
        return self.model.ainvoke.await_args.args[0][1:]

    async def test_during_inference(self):
        for stale in (dict(FINAL, answer="이전 결론"), READ, ASK, {}, RuntimeError()):
            with self.subTest(stale=stale), patch("src.graph.nodes.turn.run_tool") as tool:
                self.new_session()

                async def infer(messages, tools):
                    turn = self.session.active_turn
                    if self.model.ainvoke.await_count == 1:
                        turn.add_input("관리자는 제외해")
                        turn.add_input("요약해")
                        if isinstance(stale, Exception):
                            raise stale
                        return stale
                    return FINAL

                self.model.ainvoke.side_effect = infer
                self.assertEqual(await self.run_request(), "새 결론")
                turn, = self.session.turns
                first, second = turn.steps
                self.assertEqual(first.state, StepState.SUPERSEDED)
                self.assertIsNone(first.action)
                self.assertEqual(second.input_count, 2)
                expected = [{"role": "user", "content": text} for text in ("분석", "관리자는 제외해", "요약해")]
                self.assertEqual(self.history(), expected)
                await self.run_request("후속")
                self.assertEqual(self.history(), expected + [
                    {"role": "assistant", "content": "새 결론"}, {"role": "user", "content": "후속"},
                ])
                tool.assert_not_called()
                self.ask.assert_not_called()

    async def test_before_execution_or_final_commit(self):
        for method, stale in (("execute", READ), ("execute", ASK), ("execute", FINAL), ("complete", FINAL)):
            with self.subTest(method=method, stale=stale), patch("src.graph.nodes.turn.run_tool") as tool:
                self.new_session()
                self.model.ainvoke.side_effect = [stale, FINAL]
                original = getattr(Step, method)

                def insert(step, *args):
                    if step.number == 1:
                        self.session.active_turn.add_input("범위 변경")
                    return original(step, *args)

                with patch.object(Step, method, insert):
                    self.assertEqual(await self.run_request(), "새 결론")
                first, last = self.session.turns[0].steps
                self.assertEqual(first.state, StepState.SUPERSEDED)
                self.assertIsNone(first.result)
                self.assertEqual(last.input_count, 1)
                self.assertEqual(self.history()[-1]["content"], "범위 변경")
                tool.assert_not_called()
                self.ask.assert_not_called()

    async def test_instructions_wait_for_inference(self):
        release = asyncio.Event()
        started = asyncio.Event()

        async def infer(*args):
            started.set()
            await release.wait()
            return ASK

        self.model.ainvoke.side_effect = infer
        task = asyncio.create_task(self.run_request())
        await asyncio.wait_for(started.wait(), 1)
        turn = self.session.active_turn
        self.assertIsNone(await self.run_request("첫 지시"))
        self.assertIsNone(await self.run_request("둘째 지시"))
        await asyncio.sleep(0)
        self.assertFalse(task.done())
        self.assertEqual(len(turn.steps), 1)
        self.model.ainvoke.side_effect = [FINAL]
        release.set()
        self.assertEqual(await task, "새 결론")
        self.ask.assert_not_called()
        self.assertEqual([m["content"] for m in self.history()], ["분석", "첫 지시", "둘째 지시"])

    async def test_multiple_superseded_steps_around_question(self):
        async def infer(*args):
            turn = self.session.active_turn
            match len(turn.steps):
                case 1:
                    turn.add_input("파일만")
                    return FINAL
                case 2:
                    return ASK
                case 3:
                    turn.add_input("함수만")
                    return ASK
                case _:
                    return FINAL

        self.ask.return_value = "demo.py"
        self.model.ainvoke.side_effect = infer
        await self.run_request()
        self.ask.assert_awaited_once_with("대상?")
        self.assertEqual([s.input_count for s in self.session.turns[0].steps], [0, 1, 1, 2])
        expected = ["분석", "파일만", "대상?", "demo.py", "함수만"]
        self.assertEqual([m["content"] for m in self.history()], expected)
        self.model.ainvoke.side_effect = [FINAL]
        await self.run_request("다음")
        self.assertEqual([m["content"] for m in self.history()], expected + ["새 결론", "다음"])

    async def test_answer_from_inside_callback_is_consumed_once(self):
        async def answer(question):
            self.session.active_turn.add_input("직접 답변")
            return "중복"

        self.ask.side_effect = answer
        self.model.ainvoke.side_effect = [ASK, FINAL]
        await self.run_request()
        self.assertEqual([m["content"] for m in self.history()], ["분석", "대상?", "직접 답변"])
        self.assertEqual(self.session.turns[0].inputs, ())

    async def test_callback_returns_before_instruction(self):
        returned = asyncio.Event()

        async def answer(question):
            await asyncio.sleep(0)
            returned.set()
            return "main.py"

        self.ask.side_effect = answer
        self.model.ainvoke.side_effect = [ASK, FINAL, FINAL]
        task = asyncio.create_task(self.run_request())
        await asyncio.wait_for(returned.wait(), 1)
        self.assertIsNone(await self.run_request("테스트도 봐"))
        self.assertEqual(await task, "새 결론")
        turn, = self.session.turns
        self.assertEqual(turn.steps[0].result, "main.py")
        self.assertEqual(turn.inputs, ("테스트도 봐",))
        expected = ["분석", "대상?", "main.py", "테스트도 봐"]
        self.assertEqual([m["content"] for m in self.history()], expected)
        await self.run_request("다음")
        self.assertEqual([m["content"] for m in self.history()], expected + ["새 결론", "다음"])

    async def test_direct_answer_then_instruction(self):
        self.model.ainvoke.side_effect = [ASK, FINAL, FINAL]
        asked = asyncio.Event()

        async def wait(question):
            asked.set()
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                return "늦은 답변"

        self.ask.side_effect = wait
        task = asyncio.create_task(self.run_request())
        await asyncio.wait_for(asked.wait(), 1)
        turn = self.session.active_turn
        with self.assertRaises(ValueError):
            turn.add_input(" ")
        self.assertEqual(turn.waiting, StepState.WAITING_USER)
        self.assertIsNone(await self.run_request("사용자"))
        self.assertIsNone(await self.run_request("짧게"))
        self.assertEqual(await asyncio.wait_for(task, 1), "새 결론")
        self.assertEqual(turn.inputs, ("짧게",))
        self.assertEqual(turn.steps[0].result, "사용자")
        expected = ["분석", "대상?", "사용자", "짧게"]
        self.assertEqual([m["content"] for m in self.history()], expected)
        await self.run_request("다음")
        self.assertEqual([m["content"] for m in self.history()], expected + ["새 결론", "다음"])

    async def test_cancel_queued_tool_before_worker_starts(self):
        self.model.ainvoke.side_effect = [READ, FINAL]
        release = threading.Event()
        queued = asyncio.Event()

        def occupy_worker(name):
            executor.submit(release.wait, 2)
            queued.set()

        with patch("src.graph.nodes.turn.run_tool") as tool:
            with ThreadPoolExecutor(max_workers=1) as executor:
                asyncio.get_running_loop().set_default_executor(executor)
                task = asyncio.create_task(run_turn(self.session, "분석", self.model, self.ask, progress=occupy_worker))
                await asyncio.wait_for(queued.wait(), 1)
                turn = self.session.active_turn
                self.assertEqual(turn.active_step.state, StepState.EXECUTING)
                turn.cancel()
                release.set()
            # 실행 루프에 제어를 돌려주기 전에 워커 대기열을 비운다.
            tool.assert_not_called()
            await self.check_cancelled(task, turn)
            self.assertEqual(await self.run_request("새 요청"), "새 결론")

    async def test_running_tool(self):
        for result in ({"lines": []}, {"error": "없음"}, None):
            with self.subTest(result=result):
                self.new_session()
                started = asyncio.Event()
                release = threading.Event()
                loop = asyncio.get_running_loop()

                def read(*args):
                    loop.call_soon_threadsafe(started.set)
                    if not release.wait(2):
                        raise TimeoutError
                    return result

                self.model.ainvoke.side_effect = [READ, FINAL, FINAL]
                with patch("src.graph.nodes.turn.run_tool", side_effect=read) as tool:
                    task = asyncio.create_task(self.run_request())
                    await asyncio.wait_for(started.wait(), 1)
                    turn = self.session.active_turn
                    try:
                        await self.run_request("추가")
                        if result is None:
                            turn.request_cancel()
                            await self.check_cancelled(task, turn)
                            await self.run_request("다음")
                            self.assertEqual([m["content"] for m in self.history()], ["분석", "추가", "다음"])
                            continue
                    finally:
                        release.set()
                    self.assertEqual(await task, "새 결론")
                    tool.assert_called_once()
                    expected = self.history()
                    self.assertEqual([m["role"] for m in expected], ["user", "assistant", "tool", "user"])
                    self.assertEqual(expected[2]["content"], result)
                    self.assertEqual(expected[3]["content"], "추가")
                    await self.run_request("후속")
                    self.assertEqual(self.history()[:-2], expected)

    async def check_cancelled(self, task, turn):
        with self.assertRaises(asyncio.CancelledError):
            await asyncio.wait_for(task, 1)
        self.assertEqual(turn.state, TurnState.CANCELLED)
        step, = turn.steps
        self.assertEqual(step.state, StepState.CANCELLED)
        self.assertIsNone(step.result)
        self.assertIsNone(self.session.active_turn)
        self.assertEqual(self.model.ainvoke.await_count, 1)

    async def test_cancel_pending_call_and_ignore_late_return(self):
        for question in (False, True):
            for cancel in ("request", "direct", "task"):
                with self.subTest(question=question, cancel=cancel), patch("src.graph.nodes.turn.run_tool") as tool:
                    self.new_session()
                    started = asyncio.Event()
                    interrupted = asyncio.Event()
                    release = asyncio.Event()
                    finished = asyncio.Event()

                    async def pending(*args):
                        started.set()
                        try:
                            await asyncio.Future()
                        except asyncio.CancelledError:
                            interrupted.set()
                            await release.wait()
                            finished.set()
                            return "늦은 답변" if question else READ

                    if question:
                        self.model.ainvoke.return_value = ASK
                        self.ask.side_effect = pending
                    else:
                        self.model.ainvoke.side_effect = pending
                    task = asyncio.create_task(self.run_request())
                    await asyncio.wait_for(started.wait(), 1)
                    turn = self.session.active_turn
                    if cancel == "request":
                        turn.request_cancel()
                    elif cancel == "direct":
                        turn.cancel()
                    else:
                        task.cancel()
                    try:
                        await self.check_cancelled(task, turn)
                        await asyncio.wait_for(interrupted.wait(), 1)
                        self.model.ainvoke.side_effect = [FINAL, FINAL]
                        self.assertEqual(await self.run_request("새 요청"), "새 결론")
                    finally:
                        release.set()
                    await asyncio.wait_for(finished.wait(), 1)
                    await self.run_request("다음")
                    self.assertEqual([m["content"] for m in self.history()], ["분석", "새 요청", "새 결론", "다음"])
                    tool.assert_not_called()

    async def test_cancel_beats_instruction_and_response(self):
        for action in (READ, ASK, FINAL):
            with self.subTest(action=action), patch("src.graph.nodes.turn.run_tool") as tool:
                self.new_session()

                async def infer(*args):
                    turn = self.session.active_turn
                    turn.add_input("변경")
                    turn.request_cancel()
                    return action

                self.model.ainvoke.side_effect = infer
                task = asyncio.create_task(self.run_request())
                await asyncio.sleep(0)
                await self.check_cancelled(task, self.session.turns[0])
                self.ask.assert_not_called()
                tool.assert_not_called()

import asyncio
from contextlib import redirect_stderr
from io import StringIO
from unittest.mock import AsyncMock, patch

from src.agent import run_turn
from src.harness import StepState, TurnState
from src.tools.registry import run_tool

from tests.agent_support import ASK, FINAL, AgentCase, call, conversation


class RetryTests(AgentCase):
    async def test_mixed_retries_do_not_replay_tools_or_leak_feedback(self):
        read = call("read_file", path="demo.py")
        self.model._execute = AsyncMock(side_effect=[
            read, {}, TimeoutError(), dict(FINAL, answer=""), *[ConnectionResetError()] * 4, FINAL, FINAL,
        ])
        with patch("src.graph.nodes.turn.CONNECTION_DELAYS", (0,) * 5), redirect_stderr(StringIO()), \
                patch("src.graph.nodes.turn.run_tool", wraps=run_tool) as tool:
            self.assertEqual(await run_turn(self.session, "설명", self.model), FINAL["answer"])
            tool.assert_called_once_with(self.root, "read_file", read["arguments"])
        first, second = self.session.turns[0].steps
        self.assertEqual((first.format_retries, first.connection_retries), (0, 0))
        self.assertEqual((second.format_retries, second.connection_retries), (2, 5))
        prompts = [conversation(c) for c in self.model._execute.await_args_list]
        self.assertIn("잘못된 응답", prompts[2][-1]["content"])
        self.assertEqual(prompts[2], prompts[3])
        self.assertIn("최종 답변 형식", prompts[4][-1]["content"])
        self.assertEqual(prompts[4:], [prompts[4]] * 5)
        await run_turn(self.session, "후속", self.model)
        self.assertEqual(conversation(self.model._execute.await_args), prompts[1] + [
            {"role": "assistant", "content": FINAL["answer"]}, {"role": "user", "content": "후속"},
        ])

    async def test_connection_wait_and_manual_retry(self):
        async def check_wait(turn, count):
            async with asyncio.timeout(1):
                while turn.waiting != StepState.WAITING_CONNECTION:
                    await asyncio.sleep(0)
            await asyncio.sleep(0)
            self.assertEqual(self.model._execute.await_count, count)
            self.assertEqual(turn.active_step.connection_retries, count - 1)

        for choice in ("retry", "cancel", "input", "retry_then_input", "retry_then_cancel"):
            with self.subTest(choice=choice), patch("src.graph.nodes.turn.CONNECTION_DELAYS", (0,) * 5), \
                    redirect_stderr(StringIO()):
                failures = 7 if choice == "retry" else 6
                self.model._execute = AsyncMock(side_effect=[TimeoutError()] * failures + [FINAL])
                task = asyncio.create_task(run_turn(self.session, "설명", self.model))
                await asyncio.sleep(0)
                turn = self.session.active_turn
                await check_wait(turn, 6)
                step, = turn.steps
                if choice.startswith("retry"):
                    step.retry_connection()
                if choice == "retry":
                    await check_wait(turn, 7)
                    self.assertIs(turn.active_step, step)
                    step.retry_connection()
                if choice.endswith("cancel"):
                    turn.request_cancel()
                    with self.assertRaises(asyncio.CancelledError):
                        await task
                    self.assertEqual(turn.state, TurnState.CANCELLED)
                    self.assertEqual(self.model._execute.await_count, 6)
                    continue
                if choice.endswith("input"):
                    await run_turn(self.session, "범위 변경", self.model)
                self.assertEqual(await task, FINAL["answer"])
                self.assertEqual(self.model._execute.await_count, failures + 1)
                if choice == "retry":
                    self.assertEqual(turn.steps, (step,))
                    self.assertEqual(step.connection_retries, 7)
                else:
                    self.assertEqual(step.state, StepState.SUPERSEDED)
                    self.assertEqual(turn.steps[1].connection_retries, 0)
                    self.assertEqual(conversation(self.model._execute.await_args)[-1]["content"], "범위 변경")

    async def test_interrupt_automatic_retry(self):
        for cancel in (True, False):
            with self.subTest(cancel=cancel), patch("src.graph.nodes.turn.CONNECTION_DELAYS", (60,)):
                self.model._execute = AsyncMock(side_effect=[ConnectionError(), FINAL])
                task = asyncio.create_task(run_turn(self.session, "설명", self.model))
                async with asyncio.timeout(1):
                    while not self.model._execute.await_count:
                        await asyncio.sleep(0)
                turn = self.session.active_turn
                step, = turn.steps
                if cancel:
                    turn.request_cancel()
                    with self.assertRaises(asyncio.CancelledError):
                        await asyncio.wait_for(task, 1)
                    self.assertEqual(self.model._execute.await_count, 1)
                    self.assertEqual(step.state, StepState.CANCELLED)
                else:
                    turn.add_input("변경")
                    self.assertEqual(await asyncio.wait_for(task, 1), FINAL["answer"])
                    self.assertEqual(step.state, StepState.SUPERSEDED)
                    self.assertEqual(conversation(self.model._execute.await_args)[-1]["content"], "변경")
                self.assertEqual(step.connection_retries, 0)

    async def test_manual_retry_keeps_format_feedback_on_same_step(self):
        self.model._execute = AsyncMock(side_effect=[{}, TimeoutError(), ASK, FINAL])
        ask = AsyncMock(return_value="demo.py")

        def retry(message):
            self.assertIn("수동 재시도", message)
            self.session.active_turn.active_step.retry_connection()

        with patch("src.graph.nodes.turn.CONNECTION_DELAYS", ()), patch("src.graph.builder.RECURSION_LIMIT", 3):
            answer = await run_turn(self.session, "분석", self.model, ask, progress=retry)
        self.assertEqual(answer, FINAL["answer"])
        first, last = self.session.turns[0].steps
        self.assertEqual((first.format_retries, first.connection_retries, first.result), (1, 1, "demo.py"))
        self.assertEqual((last.format_retries, last.connection_retries), (0, 0))
        prompts = [conversation(c) for c in self.model._execute.await_args_list]
        self.assertIn("잘못된 응답", prompts[1][-1]["content"])
        self.assertEqual(prompts[1], prompts[2])
        self.assertEqual(prompts[3], prompts[0] + [
            {"role": "assistant", "content": "어느 파일?"}, {"role": "user", "content": "demo.py"},
        ])
        ask.assert_awaited_once_with("어느 파일?")

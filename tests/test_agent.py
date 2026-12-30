import asyncio
import errno
import json
import socket
import ssl
import unittest
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import AsyncMock, Mock, patch

from src.agent import analyze, run_turn
from src.config import MAX_PAGE_ITEMS, MAX_READ_LINES
from src.harness.session import Session, StepState, TurnState
from src.models.codex_adapter import CodexModel
from src.models.server import ServerModel
from src.prompts import SYSTEM
from src.tools.registry import DEFINITIONS, run_tool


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


class AgentTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve() / "project"
        self.root.mkdir()
        (self.root / "demo.py").write_text(SOURCE, encoding="utf-8")
        self.model = CodexModel()
        self.session = Session(self.root)

    async def test_ask_waits_then_reads_in_same_turn(self):
        read = call("read_file", path="demo.py")
        for model in (self.model, ServerModel("llm", "only")):
            session = Session(self.root)
            action = read if model is self.model else dict(read, tool_call_id="call_1")
            model._execute = AsyncMock(side_effect=[ASK, action, FINAL])
            reply = asyncio.get_running_loop().create_future()
            asked = asyncio.Event()

            async def answer(question):
                asked.set()
                return await reply

            ask = AsyncMock(side_effect=answer)
            with patch("src.graph.nodes.run_tool", wraps=run_tool) as tool, redirect_stderr(StringIO()):
                task = asyncio.create_task(run_turn(session, "설명", model, ask))
                await asyncio.wait_for(asked.wait(), 1)
                turn, = session.turns
                self.assertEqual(turn.waiting, StepState.WAITING_USER)
                ask.assert_awaited_once_with("어느 파일?")
                await asyncio.sleep(0)
                self.assertEqual(model._execute.await_count, 1)
                tool.assert_not_called()
                reply.set_result("demo.py")
                self.assertEqual(await task, FINAL["answer"])
                tool.assert_called_once_with(self.root, "read_file", read["arguments"])
            tools = model._execute.await_args_list[0].args[1]
            names = (tools["properties"]["name"]["enum"] if model is self.model
                     else [t["function"]["name"] for t in tools])
            self.assertIn("ask_user", names)
            self.assertEqual(session.turns, (turn,))
            self.assertEqual(turn.state, TurnState.COMPLETED)
            self.assertEqual([s.state for s in turn.steps], [StepState.COMPLETED] * 3)
            self.assertEqual(turn.steps[0].result, "demo.py")
            self.assertEqual(turn.inputs, ())
            self.assertEqual(conversation(model._execute.await_args_list[1]), [
                {"role": "system", "content": SYSTEM}, {"role": "user", "content": "설명"},
                {"role": "assistant", "content": "어느 파일?"}, {"role": "user", "content": "demo.py"},
            ])

    async def test_instruction_queued_as_model_returns_question(self):
        for model in (self.model, ServerModel("llm", "only")):
            with self.subTest(model=type(model).__name__):
                session = Session(self.root)
                ask = AsyncMock(return_value="demo.py")

                async def infer(*args):
                    if model._execute.await_count == 1:
                        asyncio.get_running_loop().call_soon(session.active_turn.add_input, "테스트도 봐")
                        return ASK
                    await asyncio.sleep(0)
                    return FINAL

                model._execute = AsyncMock(side_effect=infer)
                self.assertEqual(await run_turn(session, "설명", model, ask), FINAL["answer"])
                ask.assert_awaited_once_with("어느 파일?")
                turn, = session.turns
                self.assertEqual(turn.inputs, ("테스트도 봐",))
                self.assertEqual(turn.steps[0].result, "demo.py")
                self.assertEqual([s.state for s in turn.steps],
                                 [StepState.COMPLETED, StepState.SUPERSEDED, StepState.COMPLETED])
                self.assertEqual(model._execute.await_count, 3)
                self.assertEqual([m["content"] for m in conversation(model._execute.await_args)[1:]],
                                 ["설명", "어느 파일?", "demo.py", "테스트도 봐"])

    async def test_questions_after_read_and_follow_up_are_session_local(self):
        read = call("read_file", path="demo.py")
        self.model._execute = AsyncMock(side_effect=[
            read, ASK, call("ask_user", question="어느 함수?"), FINAL, FINAL, FINAL,
        ])
        ask = AsyncMock(side_effect=["demo.py", "divide"])
        with redirect_stderr(StringIO()):
            await run_turn(self.session, "설명", self.model, ask)
        self.assertEqual([c.args for c in ask.await_args_list], [("어느 파일?",), ("어느 함수?",)])
        turn, = self.session.turns
        self.assertEqual([s.state for s in turn.steps], [StepState.COMPLETED] * 4)
        expected = [
            {"role": "system", "content": SYSTEM}, {"role": "user", "content": "설명"},
            {"role": "assistant", "name": "read_file", "arguments": read["arguments"]},
            {"role": "tool", "name": "read_file", "content": turn.steps[0].result},
            {"role": "assistant", "content": "어느 파일?"}, {"role": "user", "content": "demo.py"},
            {"role": "assistant", "content": "어느 함수?"}, {"role": "user", "content": "divide"},
        ]
        self.assertEqual(conversation(self.model._execute.await_args_list[2]), expected[:-2])
        self.assertEqual(conversation(self.model._execute.await_args), expected)
        await run_turn(self.session, "다시", self.model)
        self.assertEqual(conversation(self.model._execute.await_args), expected + [
            {"role": "assistant", "content": FINAL["answer"]}, {"role": "user", "content": "다시"},
        ])
        await analyze(self.root, "새 요청", self.model)
        self.assertEqual(conversation(self.model._execute.await_args), [
            {"role": "system", "content": SYSTEM}, {"role": "user", "content": "새 요청"},
        ])

    async def test_invalid_questions_never_reach_caller(self):
        for action in (dict(ASK, arguments="{"), dict(ASK, arguments="[]"), call("ask_user"),
                       call("ask_user", question=" "), call("ask_user", question=1),
                       call("ask_user", question="파일?", extra=True), dict(ASK, answer="답")):
            ask = AsyncMock()
            self.model._execute = AsyncMock(return_value=action)
            with self.subTest(action=action), patch("src.graph.nodes.run_tool") as tool:
                with self.assertRaises(RuntimeError):
                    await run_turn(self.session, "설명", self.model, ask)
                self.assertEqual(self.model._execute.await_count, 3)
                ask.assert_not_called()
                tool.assert_not_called()
                self.assertEqual(self.session.turns[-1].state, TurnState.FAILED)

    async def test_missing_reply_does_not_become_history(self):
        self.model._execute = AsyncMock(side_effect=[ASK, ASK, FINAL])
        with self.assertRaisesRegex(RuntimeError, "추가 답변"):
            await analyze(self.root, "설명", self.model)
        with self.assertRaises(ValueError):
            await run_turn(self.session, "설명", self.model, AsyncMock(return_value=" "))
        self.assertEqual(self.session.turns[0].state, TurnState.FAILED)
        await run_turn(self.session, "다시", self.model)
        self.assertEqual(conversation(self.model._execute.await_args), [
            {"role": "system", "content": SYSTEM}, {"role": "user", "content": "설명"},
            {"role": "user", "content": "다시"},
        ])

    async def test_follow_up_uses_previous_read_and_answer_once(self):
        read = call("read_file", path="demo.py")
        follow_up = "방금 읽은 함수를 더 쉽게 설명해 줘"
        self.model._execute = AsyncMock(side_effect=[read, FINAL, dict(FINAL, answer="10을 n으로 나눠")])
        with redirect_stderr(StringIO()):
            await run_turn(self.session, "divide 설명", self.model)
            answer = await run_turn(self.session, follow_up, self.model)
        self.assertEqual(answer, "10을 n으로 나눠")
        first, second = self.session.turns
        self.assertEqual([first.state, second.state], [TurnState.COMPLETED] * 2)
        self.assertEqual([len(first.steps), len(second.steps)], [2, 1])
        for step in first.steps + second.steps:
            self.assertEqual(step.state, StepState.COMPLETED)
        result = first.steps[0].result
        self.assertEqual(result["lines"][1]["text"], "    return 10 / n")
        self.assertEqual(conversation(self.model._execute.await_args_list[2]), [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": "divide 설명"},
            {"role": "assistant", "name": "read_file", "arguments": read["arguments"]},
            {"role": "tool", "name": "read_file", "content": result},
            {"role": "assistant", "content": FINAL["answer"]},
            {"role": "user", "content": follow_up},
        ])

    async def test_fresh_session_can_answer_immediately(self):
        self.assertIn(f"최대 {MAX_READ_LINES}줄, 목록은 {MAX_PAGE_ITEMS}개", SYSTEM)
        for model in (self.model, ServerModel("llm", "only")):
            model._execute = AsyncMock(return_value=dict(FINAL, answer="안녕"))
            await run_turn(self.session, "이전 요청", model)
            self.assertEqual(await analyze(self.root, "안녕", model), "안녕")
            prompt = model._execute.await_args.args[0]
            if model is self.model:
                rules = prompt.split("\n", 1)[0]
                self.assertIn('{"question":"질문 내용"}', rules)
                self.assertIn("arguments를 '{}'로", rules)
                self.assertTrue(rules.startswith("Codex 자체 도구·셸·검색·파일을 사용하지 않는다. conversation"))
                self.assertIn("final_answer", model._execute.await_args.args[1]["properties"]["name"]["enum"])
            else:
                self.assertNotIn("Codex", str(prompt))
                self.assertNotIn("final_answer", [t["function"]["name"] for t in model._execute.await_args.args[1]])
            self.assertEqual(conversation(model._execute.await_args), [
                {"role": "system", "content": SYSTEM}, {"role": "user", "content": "안녕"},
            ])

    async def test_failed_inference_allows_next_request(self):
        self.model._execute = AsyncMock(side_effect=[call("shell")] * 3 + [FINAL])
        with patch("src.graph.nodes.run_tool") as tool, self.assertRaises(RuntimeError):
            await run_turn(self.session, "실패", self.model)
        tool.assert_not_called()
        self.assertEqual(self.model._execute.await_count, 3)
        failed, = self.session.turns
        step, = failed.steps
        self.assertEqual((step.format_retries, step.connection_retries), (2, 0))
        self.assertIn(failed.error, conversation(self.model._execute.await_args)[-1]["content"])
        self.assertEqual(failed.state, TurnState.FAILED)
        self.assertEqual(failed.steps[0].state, StepState.FAILED)
        self.assertIsNone(failed.active_step)
        self.assertIsNone(self.session.active_turn)
        self.assertEqual(await run_turn(self.session, "다음", self.model), FINAL["answer"])
        self.assertEqual([m["role"] for m in conversation(self.model._execute.await_args)],
                         ["system", "user", "user"])

    async def test_eight_tools_feed_real_results_back_to_codex(self):
        calls = [
            call("list_directory"), call("find_files", name="demo.py"),
            call("read_file", path="demo.py"), call("search_text", query="return"),
            call("outline_file", path="demo.py"), call("find_enclosing_symbol", path="demo.py", line=2),
            call("parse_error_log", text=LOG), call("collect_error_context", error_text=LOG),
        ]
        self.model._execute = AsyncMock(side_effect=[*calls, FINAL])
        with redirect_stderr(StringIO()):
            answer = await analyze(self.root, LOG, self.model)
        self.assertEqual(answer, FINAL["answer"])
        first, *_, last = self.model._execute.await_args_list
        self.assertEqual(first.args[1]["properties"]["name"]["enum"], [c["name"] for c in calls + [ASK, FINAL]])
        payload = json.loads(last.args[0].split("\n", 1)[1])
        for tool in payload["tools"]:
            self.assertNotIn("root", tool["parameters"]["properties"])
        results = [m["content"] for m in payload["conversation"] if m["role"] == "tool"]
        self.assertEqual(len(results), 8)
        self.assertFalse(any("error" in result for result in results))
        source = results[-1]["exceptions"][0]["frames"][0]["source_candidates"][0]
        self.assertEqual(source["path"], "demo.py")
        self.assertEqual(source["enclosing_symbol"]["name"], "divide")
        self.assertEqual(source["source"]["lines"][-1], {"number": 2, "text": "    return 10 / n"})
        self.assertEqual((self.root / "demo.py").read_text(), SOURCE)
        self.assertEqual(list(self.root.iterdir()), [self.root / "demo.py"])

    async def test_bad_arguments_can_be_corrected_and_repeat_only_warns(self):
        read = call("read_file", path="demo.py", start_line=1, end_line=1)
        reordered = dict(read, arguments='{"end_line":1,"start_line":1,"path":"demo.py"}')
        self.model._execute = AsyncMock(side_effect=[
            dict(read, arguments="{"), read, reordered, reordered, FINAL, read, FINAL,
        ])
        with redirect_stderr(StringIO()):
            await run_turn(self.session, LOG, self.model)
            await run_turn(self.session, "재조회", self.model)
        failed = self.session.turns[0].steps[0]
        self.assertEqual(failed.state, StepState.FAILED)
        messages = conversation(self.model._execute.await_args_list[4])
        self.assertEqual(messages[3]["content"], json.loads(json.dumps(failed.result)))
        self.assertFalse(any("warning" in m for m in conversation(self.model._execute.await_args)))
        self.assertIn("error", messages[3]["content"])
        self.assertNotIn("error", messages[-5]["content"])
        self.assertEqual(messages[-5]["content"], messages[-3]["content"])
        self.assertNotIn("warning", messages[-5])
        self.assertIn("warning", messages[-3])
        self.assertIn("warning", messages[-1])

    async def test_long_turn_resumes_at_step_boundaries(self):
        reads = [call("read_file", path="demo.py", start_line=n) for n in range(1, 15)]
        self.model._execute = AsyncMock(side_effect=[*reads[:7], ASK, *reads[7:], FINAL])
        ask = AsyncMock(return_value="demo.py")
        with patch("src.graph.builder.RECURSION_LIMIT", 3), patch("src.graph.nodes.run_tool", wraps=run_tool) as tool:
            self.assertEqual(await run_turn(self.session, LOG, self.model, ask), FINAL["answer"])
        turn, = self.session.turns
        self.assertEqual([s.number for s in turn.steps], list(range(1, 17)))
        self.assertEqual([s.action[0] for s in turn.steps], ["read_file"] * 7 + ["ask_user"]
                         + ["read_file"] * 7 + ["final_answer"])
        self.assertEqual([c.args[2] for c in tool.call_args_list], [r["arguments"] for r in reads])
        ask.assert_awaited_once_with("어느 파일?")
        self.assertEqual(self.model._execute.await_count, 16)
        messages = conversation(self.model._execute.await_args)
        self.assertEqual([m["content"] for m in messages if m["role"] == "user"], [LOG, "demo.py"])
        self.assertEqual([m["content"] for m in messages if m["role"] == "tool"],
                         [s.result for s in turn.steps if s.action[0] == "read_file"])

    def test_project_scope_and_strict_arguments(self):
        (self.root / ".secret.py").write_text("SECRET")
        (self.root.parent / "outside.py").write_text("SECRET")
        for args in (
            {"path": "../outside.py"}, {"path": str(self.root.parent / "outside.py")},
            {"path": ".secret.py"}, {"path": "demo.py", "root": ".."},
            {"path": "demo.py", "start_line": True}, {"path": "demo.py", "unknown": 1},
        ):
            with self.subTest(args=args):
                result = run_tool(self.root, "read_file", json.dumps(args))
                self.assertIn("error", result)
                self.assertNotIn("SECRET", str(result))
        for name in ("outline_file", "search_text"):
            args = {"path": ".secret.py"}
            if name == "search_text":
                args["query"] = "SECRET"
            self.assertIn("error", run_tool(self.root, name, json.dumps(args)))
        with self.assertRaises(ValueError):
            run_tool(self.root, "write_file", "{}")

    def test_link_outside_project_is_not_readable(self):
        outside = self.root.parent / "outside.py"
        outside.write_text("SECRET")
        try:
            (self.root / "link.py").symlink_to(outside)
        except OSError as error:
            self.skipTest(str(error))
        self.assertIn("error", run_tool(self.root, "read_file", '{"path":"link.py"}'))
        self.assertEqual(run_tool(self.root, "search_text", '{"query":"SECRET"}')["items"], [])

    async def test_untrusted_model_output(self):
        for action in (dict(FINAL, answer=" "), dict(FINAL, arguments="[]"), call("shell"),
                       dict(FINAL, name="read_file"), []):
            with self.subTest(action=action):
                self.model._execute = AsyncMock(return_value=action)
                with self.assertRaises(RuntimeError):
                    await analyze(self.root, LOG, self.model)
                self.assertEqual(self.model._execute.await_count, 3)

    async def test_mixed_retries_do_not_replay_tools_or_leak_feedback(self):
        read = call("read_file", path="demo.py")
        self.model._execute = AsyncMock(side_effect=[
            read, {}, TimeoutError(), dict(FINAL, answer=""), *[ConnectionResetError()] * 4, FINAL, FINAL,
        ])
        with patch("src.graph.nodes.CONNECTION_DELAYS", (0,) * 5), redirect_stderr(StringIO()), \
                patch("src.graph.nodes.run_tool", wraps=run_tool) as tool:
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
            with self.subTest(choice=choice), patch("src.graph.nodes.CONNECTION_DELAYS", (0,) * 5), \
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
            with self.subTest(cancel=cancel), patch("src.graph.nodes.CONNECTION_DELAYS", (60,)):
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

        with patch("src.graph.nodes.CONNECTION_DELAYS", ()), patch("src.graph.builder.RECURSION_LIMIT", 3):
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

    async def test_server_response_and_transport_errors(self):
        model = ServerModel("llm", "only")
        good = json.dumps({"choices": [{"message": {"content": FINAL["answer"]}}]}).encode()
        for failure in (408, 429, 500, 502, 503, 504, TimeoutError(), ConnectionRefusedError(),
                        socket.gaierror(socket.EAI_AGAIN, "temporary"), OSError(errno.ENETDOWN, "offline"),
                        b"", b"{", b'{"choices":[]}',
                        b'{"choices":[{"message":{"content":null}}]}'):
            with self.subTest(failure=failure), patch("src.models.server.HTTPConnection") as client, \
                    patch("src.models.server.os.getenv", return_value=None), patch("src.graph.nodes.CONNECTION_DELAYS", (0,) * 5):
                status = failure if isinstance(failure, int) else 200
                first = failure if isinstance(failure, Exception) else Mock(status=status, read=Mock(return_value=failure))
                client.return_value.getresponse.side_effect = [first, Mock(status=200, read=Mock(return_value=good))]
                self.assertEqual(await run_turn(self.session, "설명", model), FINAL["answer"])
                step, = self.session.turns[-1].steps
                expected = (1, 0) if isinstance(failure, bytes) else (0, 1)
                self.assertEqual((step.format_retries, step.connection_retries), expected)
                self.assertEqual(client.call_count, 2)

    async def test_server_permanent_failures_stop_immediately(self):
        for failure in (400, 401, 403, 404, 501, PermissionError(), ssl.SSLCertVerificationError(),
                        socket.gaierror(socket.EAI_NONAME, "invalid"), RuntimeError("내부 오류")):
            with self.subTest(failure=failure), patch("src.models.server.HTTPConnection") as client, \
                    patch("src.models.server.os.getenv", return_value=None):
                response = Mock(status=failure) if isinstance(failure, int) else failure
                client.return_value.getresponse.side_effect = [response]
                with self.assertRaises(RuntimeError):
                    await run_turn(self.session, "설명", ServerModel("llm", "only"))
                self.assertEqual(client.call_count, 1)
                turn = self.session.turns[-1]
                self.assertEqual(turn.state, TurnState.FAILED)
                self.assertTrue(turn.error)

    async def check_model_failure(self, model, reason):
        if reason:
            with self.assertRaisesRegex(RuntimeError, reason):
                await run_turn(self.session, "설명", model)
            turn = self.session.turns[-1]
            self.assertEqual(turn.state, TurnState.FAILED)
            self.assertNotIn("SECRET", turn.error)
        else:
            self.assertEqual(await run_turn(self.session, "설명", model), FINAL["answer"])
            turn = self.session.turns[-1]
            self.assertEqual(turn.state, TurnState.COMPLETED)
            step, = turn.steps
            self.assertEqual(step.connection_retries, 1)

    async def test_https_quota_rate_limit_and_tls_failures(self):
        model = ServerModel("https://llm", "only")
        good = json.dumps({"choices": [{"message": {"content": FINAL["answer"]}}]}).encode()
        for failure, reason in (
            (b'{"error":{"code":"insufficient_quota","message":"SECRET"}}', "사용 한도"),
            (b'{"error":{"type":"insufficient_quota"}}', "사용 한도"),
            (b'{"error":{"code":"rate_limit_exceeded"}}', None),
            (b"Too Many Requests", None),
            (ssl.SSLEOFError(), None),
            (ssl.SSLCertVerificationError(), "SSLCertVerificationError"),
        ):
            with self.subTest(failure=failure), patch("src.models.server.HTTPSConnection") as client, \
                    patch("src.models.server.os.getenv", return_value=None), patch("src.graph.nodes.CONNECTION_DELAYS", (0,) * 5):
                first = Mock(status=429, read=Mock(return_value=failure)) if isinstance(failure, bytes) else failure
                client.return_value.getresponse.side_effect = [first, Mock(status=200, read=Mock(return_value=good))]
                await self.check_model_failure(model, reason)
                self.assertEqual(client.call_count, 1 if reason else 2)

    async def test_cli_failed_turn_uses_tool_events_and_error_diagnostics(self):
        async def start(*args, **kwargs):
            if cli.await_count == 1:
                return Mock(returncode=1, communicate=AsyncMock(return_value=(events, stderr)))
            Path(args[args.index("--output-last-message") + 1]).write_text(json.dumps(FINAL))
            return Mock(returncode=0, communicate=AsyncMock(return_value=(b'{"type":"turn.completed"}', b"")))

        unavailable = b'{"type":"turn.failed","error":{"message":"HTTP 503"}}'
        for events, stderr, reason in (
            (b'{"type":"item.started","item":{"type":"command_execution"}}\n' + unavailable, b"", "자체 도구"),
            (b'{"type":"item.completed","item":{"type":"agent_message","text":"HTTP 403"}}\n' + unavailable,
             b"", None),
            (b'{"type":"item.completed","item":{"type":"reasoning","text":"HTTP 403"}}\n' + unavailable,
             b"", None),
            (b'{"type":"turn.failed","error":{"message":"HTTP 403"}}', b"", "인증"),
            (b'{"type":"error","message":"HTTP 503"}', b"", None),
            (b"", b"dns error: Name or service not known (NXDOMAIN)", "서버 주소"),
            (b"", b"Temporary failure in name resolution", None),
        ):
            with self.subTest(events=events, stderr=stderr), \
                    patch("src.models.codex_adapter.asyncio.create_subprocess_exec", side_effect=start) as cli, \
                    patch("src.graph.nodes.CONNECTION_DELAYS", (0,) * 5):
                await self.check_model_failure(self.model, reason)
                self.assertEqual(cli.await_count, 1 if reason else 2)

    async def test_cli_recovers_from_disconnect_and_invalid_json(self):
        completed = b'{"type":"turn.completed"}'
        responses = iter([b"connection reset", b"HTTP 503", b"HTTP 429", b"", b"{", json.dumps(FINAL).encode()])

        async def start(*args, **kwargs):
            data = next(responses)
            if data.startswith((b"connection", b"HTTP")):
                return Mock(returncode=1, communicate=AsyncMock(return_value=(b"", data)))
            Path(args[args.index("--output-last-message") + 1]).write_bytes(data)
            return Mock(returncode=0, communicate=AsyncMock(return_value=(completed, b"")))

        with patch("src.models.codex_adapter.asyncio.create_subprocess_exec", side_effect=start) as cli, \
                patch("src.graph.nodes.CONNECTION_DELAYS", (0,) * 5):
            self.assertEqual(await run_turn(self.session, "분석", self.model), FINAL["answer"])
            self.assertEqual(cli.await_count, 6)
        step, = self.session.turns[0].steps
        self.assertEqual((step.format_retries, step.connection_retries), (2, 3))

    async def test_cli_permanent_failures_are_not_retried_or_echoed(self):
        for reason in (b"401", b"403", b"429 quota", b"certificate error sending request", b"internal error"):
            process = Mock(returncode=1, communicate=AsyncMock(return_value=(b"", reason + b" SECRET")))
            with self.subTest(reason=reason), patch("src.models.codex_adapter.asyncio.create_subprocess_exec",
                                                    side_effect=[process]) as cli:
                with self.assertRaises(RuntimeError):
                    await run_turn(self.session, "분석", self.model)
                cli.assert_awaited_once()
                turn = self.session.turns[-1]
                self.assertEqual(turn.state, TurnState.FAILED)
                self.assertNotIn("SECRET", turn.error)

    async def test_cli_rejects_native_tools_and_missing_completion(self):
        async def start(*args, **kwargs):
            self.assertEqual(args[args.index("--sandbox") + 1], "read-only")
            self.assertIn("--ephemeral", args)
            self.assertIn("shell_tool", args)
            self.assertIn('web_search="disabled"', args)
            self.assertNotEqual(kwargs["cwd"], self.root)
            Path(args[args.index("--output-last-message") + 1]).write_text(json.dumps(call("list_directory")))
            return Mock(returncode=0, communicate=AsyncMock(return_value=(events, b"")))

        completed = b'{"type":"turn.completed"}'
        with patch("src.models.codex_adapter.asyncio.create_subprocess_exec", side_effect=start):
            for events in (b"", b'{"type":"item.started","item":{"type":"command_execution"}}\n' + completed):
                with self.assertRaises(RuntimeError):
                    await self.model.ainvoke([], DEFINITIONS)
            events = completed
            self.assertEqual(await self.model.ainvoke([], DEFINITIONS), call("list_directory"))

    async def test_timeout_kills_cli(self):
        process = Mock(returncode=None, communicate=AsyncMock(side_effect=[asyncio.TimeoutError(), (b"", b"")]))
        with patch("src.models.codex_adapter.asyncio.create_subprocess_exec", return_value=process):
            with self.assertRaises(TimeoutError):
                await self.model.ainvoke([], DEFINITIONS)
        process.kill.assert_called_once()

import asyncio
import os
import sys
import threading
import unittest
from contextlib import chdir, redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from io import StringIO
from queue import Queue
from unittest.mock import patch

from src.harness import Step
from src.main import main
from src.models.codex_adapter import CodexModel


FINAL = {"name": "final_answer", "arguments": "{}", "answer": "완료"}
ASK = {"name": "ask_user", "arguments": '{"question":"대상?"}'}
READ = {"name": "read_file", "arguments": "{}"}


class TerminalTests(unittest.TestCase):
    def setUp(self):
        self.model = self.enterContext(patch.object(CodexModel, "ainvoke"))
        self.stdout = self.enterContext(redirect_stdout(StringIO()))
        self.stderr = self.enterContext(redirect_stderr(StringIO()))

    def history(self):
        return [m["content"] for m in self.model.await_args.args[0][1:]]

    def test_single_request_and_redirected_stdin_do_not_prompt(self):
        for args, text in ((["질문"], "질문"), ([], "오류\n로그\n")):
            with self.subTest(args=args), patch.object(sys, "argv", ["kcs", ".", *args]), \
                    patch.object(sys, "stdin", StringIO("오류\n로그\n")), patch("builtins.input") as read:
                self.model.reset_mock()
                self.model.return_value = FINAL
                main()
                self.model.assert_awaited_once()
                self.assertEqual(self.history(), [text])
                read.assert_not_called()
        self.assertEqual(self.stdout.getvalue(), "완료\n완료\n")

    def test_single_request_fails_without_waiting_for_answer_or_retry(self):
        with patch.object(sys, "argv", ["kcs", ".", "질문"]), patch("builtins.input") as read, \
                patch("src.graph.nodes.turn.CONNECTION_DELAYS", (0,) * 5), \
                patch("src.harness.step.Step.wait_connection", side_effect=AssertionError) as wait:
            self.model.side_effect = [ASK] + [TimeoutError()] * 6
            for reason in ("대상?", "시간이 초과"):
                with self.assertRaises(SystemExit) as error:
                    main()
                self.assertEqual(error.exception.code, 1)
                self.assertIn(reason, self.stderr.getvalue())
            self.assertEqual(self.model.await_count, 7)
            wait.assert_not_called()
            read.assert_not_called()

    def dialogue(self, lines):
        output = Queue()

        def expect(text):
            while text not in output.get(timeout=2):
                pass

        with TemporaryDirectory() as folder, chdir(folder), patch("src.terminal.KCS_ROOT", Path(folder)), \
                patch.object(sys, "argv", ["kcs", "."]), patch("sys.stdin.isatty", return_value=True), \
                patch("builtins.input", side_effect=lines(expect)), \
                patch("src.terminal.print", side_effect=lambda text, **kw: output.put(text)) as printed:
            main()
        return [call.args[0] for call in printed.call_args_list]

    def test_session_follows_installation_across_working_directories(self):
        with TemporaryDirectory() as temp:
            workspace = Path(temp).resolve()
            app, project = workspace / "KCS", workspace / "project"
            app.mkdir()
            project.mkdir()
            old = workspace / "kcsh" / "sessions.db"
            old.parent.mkdir()
            old.write_bytes(b"old database")
            with (
                patch("src.terminal.KCS_ROOT", app),
                patch.dict(os.environ, KCS_START_DIR=str(workspace)),
                patch.object(sys, "argv", ["kcs", str(project)]),
                patch("sys.stdin.isatty", return_value=True),
                patch("src.terminal._dialogue") as dialogue,
            ):
                with chdir(workspace):
                    dialogue.side_effect = lambda session, model: session.start_turn("이전 요청").cancel()
                    main()
                self.assertTrue((app / "kcsh/sessions.db").is_file())
                with chdir(project), patch("builtins.input", return_value="1"):
                    dialogue.side_effect = None
                    main()
                self.assertEqual(dialogue.call_args.args[0].turns[0].request, "이전 요청")
            self.assertFalse((project / "kcsh").exists())
            self.assertEqual(old.read_bytes(), b"old database")

    def test_command_queued_at_final_answer_commit(self):
        complete = Step.complete
        submit = asyncio.run_coroutine_threadsafe

        async def infer(*args):
            await asyncio.sleep(0)
            return FINAL

        self.model.side_effect = infer
        for command in ("/exit", "/new"):
            committed = threading.Event()
            queued = threading.Event()

            def finish(step, result):
                complete(step, result)
                committed.set()
                if not queued.wait(2):
                    raise TimeoutError("명령 접수 대기 시간 초과")

            def enqueue(coro, loop):
                if committed.is_set():
                    future = submit(coro, loop)
                    queued.set()
                    return future
                return submit(coro, loop)

            def lines(expect):
                yield "분석"
                self.assertTrue(committed.wait(2))
                yield command
                if command == "/new":
                    expect("완료")
                    yield "/exit"

            with self.subTest(command=command), patch.object(Step, "complete", finish), \
                    patch("asyncio.run_coroutine_threadsafe", enqueue):
                output = self.dialogue(lines)
                expected = ["완료", "[KCS] 새 세션을 시작했습니다."] if command == "/new" else ["완료"]
                self.assertEqual(output[2:], expected)

    def test_answer_follow_up_and_new_session(self):
        self.model.side_effect = [ASK, FINAL, FINAL, FINAL]

        def lines(expect):
            yield "분석"
            expect("대상?")
            self.model.assert_awaited_once()
            yield "demo.py"
            expect("완료")
            yield "후속"
            expect("완료")
            self.assertEqual(self.history(), ["분석", "대상?", "demo.py", "완료", "후속"])
            yield "/new"
            yield "다음"
            expect("완료")
            yield "/exit"

        self.dialogue(lines)
        self.assertEqual(self.history(), ["다음"])
        self.assertEqual(self.model.await_count, 4)

    def test_instructions_discard_stale_call_and_cancel_stops_late_tool(self):
        release = threading.Event()
        started = threading.Event()

        async def infer(*args):
            if self.model.await_count == 1:
                started.set()
                await asyncio.to_thread(release.wait, 2)
                return READ
            if self.model.await_count == 3:
                started.set()
                try:
                    await asyncio.Future()
                except asyncio.CancelledError:
                    return READ
            return FINAL

        def lines(expect):
            yield "분석"
            self.assertTrue(started.wait(2))
            started.clear()
            yield "파일만"
            yield "짧게"
            release.set()
            expect("완료")
            self.assertEqual(self.history(), ["분석", "파일만", "짧게"])
            yield "중단 대상"
            self.assertTrue(started.wait(2))
            yield "/cancel"
            yield "새 요청"
            expect("완료")
            yield "/exit"

        self.model.side_effect = infer
        with patch("src.graph.nodes.turn.run_tool") as tool:
            self.dialogue(lines)
            tool.assert_not_called()
        self.assertEqual(self.model.await_count, 4)
        self.assertEqual(self.history(), ["분석", "파일만", "짧게", "완료", "중단 대상", "새 요청"])

    def test_connection_retry_cancel_and_failure_recovery(self):
        self.model.side_effect = [TimeoutError(), FINAL, TimeoutError(), RuntimeError("설정 오류"), FINAL]

        def lines(expect):
            yield "재시도"
            expect("수동 재시도")
            self.model.assert_awaited_once()
            yield "/retry"
            expect("완료")
            self.assertEqual(self.history(), ["재시도"])
            yield "대기"
            expect("수동 재시도")
            yield "/cancel"
            expect("취소했습니다")
            yield "실패"
            expect("설정 오류")
            yield "복구"
            expect("완료")
            raise EOFError

        with patch("src.graph.nodes.turn.CONNECTION_DELAYS", ()):
            self.dialogue(lines)
        self.assertEqual(self.model.await_count, 5)
        self.assertEqual(self.history(), ["재시도", "완료", "대기", "실패", "복구"])

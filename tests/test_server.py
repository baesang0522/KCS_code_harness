import json
import socket
import subprocess
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from http.client import parse_headers
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import patch

from src.agent import run_turn
from src.harness import Session
from src.models.actions import ModelFormatError
from src.models.server import ServerModel
from src.terminal import chat

from tests.agent_support import tool_call


class ServerChatTests(unittest.TestCase):
    def test_exit_while_server_holds_response(self):
        script = """
import os, sys
from pathlib import Path
from src.models.server import ServerModel
from src.terminal import chat

os.environ["KCS_API_KEY"] = ""
from tempfile import TemporaryDirectory
with TemporaryDirectory() as tmp:
    chat(Path.cwd(), ServerModel(sys.argv[1], "only"), directory=Path(tmp))
"""
        with socket.create_server(("127.0.0.1", 0)) as server:
            server.settimeout(10)
            address = f"127.0.0.1:{server.getsockname()[1]}"
            with subprocess.Popen(
                [sys.executable, "-X", "utf8", "-c", script, address],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            ) as client:
                try:
                    client.stdin.write(b"question\n")
                    client.stdin.flush()
                    connection, _ = server.accept()
                    connection.settimeout(5)
                    with connection, connection.makefile("rb") as request:
                        self.assertEqual(request.readline().split()[:2], [b"POST", b"/v1/chat/completions"])
                        size = int(parse_headers(request)["Content-Length"])
                        self.assertEqual(len(request.read(size)), size)
                        client.stdin.write(b"/exit\n")
                        client.stdin.flush()
                        self.assertEqual(client.wait(timeout=2), 0)
                finally:
                    if client.poll() is None:
                        client.kill()
                self.assertEqual(client.stdout.read(), b"")
                self.assertIn("요청을 취소했습니다.", client.stderr.read().decode())

    def test_cancel_discards_late_answer_and_tool(self):
        for action in (
            {"content": "늦은 답변"},
            {"tool_calls": [tool_call()]},
        ):
            started = Event()
            release = Event()

            def send(*args):
                started.set()
                release.wait(5)

            def lines():
                yield "분석"
                self.assertTrue(started.wait(2))
                yield "/cancel"
                release.set()
                yield "/exit"

            with self.subTest(action=action), patch("src.models.server.HTTPSConnection") as https, \
                    patch("src.models.server.os.getenv", return_value=None), \
                    patch("builtins.input", side_effect=lines()), patch("src.graph.nodes.turn.run_tool") as tool, \
                    redirect_stdout(StringIO()) as output, redirect_stderr(StringIO()) as progress:
                client = https.return_value
                client.request.side_effect = send
                response = client.getresponse.return_value
                response.status = 200
                response.read.return_value = json.dumps({"choices": [{"message": action}]})
                with TemporaryDirectory() as tmp:
                    chat(Path.cwd(), ServerModel("https://llm", "only"), directory=Path(tmp))
                client.sock.shutdown.assert_called_once_with(socket.SHUT_RDWR)
                response.read.assert_called_once_with()
                self.assertIn("요청을 취소했습니다.", progress.getvalue())
                self.assertEqual(output.getvalue(), "")
                tool.assert_not_called()


class ServerTests(unittest.IsolatedAsyncioTestCase):
    async def test_rejects_invalid_native_responses(self):
        for message in (
            {"tool_calls": [tool_call("shell")]},
            {"tool_calls": [tool_call("final_answer")]},
            {"tool_calls": [tool_call(), tool_call()]},
            {"tool_calls": [tool_call(arguments="{")]},
            {"tool_calls": [tool_call(arguments="[]")]},
            {"tool_calls": [tool_call(call_id="")]},
            {"tool_calls": [tool_call("ask_user", "{}")]},
            {"content": "<|tool_call>call:read_file{}<tool_call|>"},
            {"content": " "},
        ):
            reply = {"choices": [{"message": message}]}
            with self.subTest(message=message), patch("src.models.server._request", return_value=reply), \
                    self.assertRaises(ModelFormatError):
                await ServerModel("llm", "only").ainvoke([], [{"name": "read_file"}])

    async def test_native_retry_question_and_repeat(self):
        replies = [
            {"tool_calls": [tool_call("shell")]},
            {"tool_calls": [tool_call("ask_user", '{"question":"파일?"}')]},
            {"tool_calls": [tool_call(call_id="first")]},
            {"tool_calls": [tool_call(call_id="second")]},
            {"content": "완료"},
        ]

        async def ask(question):
            self.assertEqual(question, "파일?")
            return "demo.py"

        with TemporaryDirectory() as directory, patch("src.models.server._request") as request:
            request.side_effect = [{"choices": [{"message": m}]} for m in replies]
            root = Path(directory)
            (root / "demo.py").write_text("value = 1")
            answer = await run_turn(Session(root), "확인", ServerModel("llm", "only"), ask)
            self.assertEqual(answer, "완료")
            initial, retry, *_, final = [c.args[2]["messages"] for c in request.call_args_list]
            self.assertNotEqual(initial[0], retry[0])
            self.assertEqual(initial[0], final[0])
            self.assertEqual([m["content"] for m in final[2:4]], ["파일?", "demo.py"])
            self.assertEqual([m["tool_call_id"] for m in final if m["role"] == "tool"], ["first", "second"])
            self.assertIn("warning", json.loads(final[-1]["content"]))

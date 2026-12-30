import json
import socket
import subprocess
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from http.client import parse_headers
from io import StringIO
from pathlib import Path
from queue import Queue
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import patch
from zipfile import ZipFile

from scripts import build_windows, launch
from src.agent import run_turn
from src.harness.session import Session
from src.models.actions import ModelFormatError
from src.models.server import ServerModel, api_base
from src.terminal import chat


def tool_call(name="read_file", arguments='{"path":"demo.py"}', call_id="call_1"):
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}


class WindowsSetupTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.config = Path(temp.name) / "server.json"
        self.enterContext(patch.object(launch, "CONFIG", self.config))
        self.enterContext(redirect_stdout(StringIO()))

    def test_both_archives_include_prompts_and_pyyaml(self):
        root = self.config.parent
        with ZipFile(root / "empty.zip", "w"), ZipFile(root / "pyyaml.zip", "w") as wheel:
            wheel.writestr("yaml/__init__.py", "")
        with ZipFile(root / "graph.zip", "w") as wheel:
            wheel.writestr("langgraph/graph/__init__.py", "")
        with ZipFile(root / "pointer.zip", "w") as wheel:
            wheel.writestr("jsonpointer.py", "")
            wheel.writestr("jsonpointer.data/scripts/jsonpointer", "")

        script = """
import sys
from pathlib import Path
from scripts import build_windows

def download(url, digest):
    if "/langgraph-" in url:
        return build_windows.DIST / "graph.zip"
    if "/jsonpointer-" in url:
        return build_windows.DIST / "pointer.zip"
    return build_windows.DIST / ("pyyaml.zip" if "/pyyaml-" in url else "empty.zip")

build_windows.DIST = Path(sys.argv[1])
build_windows.download = download
build_windows.build("https://llm.intra")
"""
        subprocess.run([sys.executable, "-E", "-S", "-B", "-c", script, str(root)],
                       cwd=build_windows.ROOT, check=True, stdout=subprocess.DEVNULL)
        setup = """
import asyncio
import json
from unittest.mock import patch
import launch

with patch("src.models.server.list_models", return_value=["only"]):
    launch.main()

from src.agent import run_turn
from src.harness.session import Session
from src.models.server import ServerModel

async def reply(question):
    assert question == "대상?"
    return "demo.py"

async def conversation():
    model = ServerModel("https://llm.intra", "only")
    session = Session(launch.ROOT)
    assert await run_turn(session, "분석", model, reply) == "완료"
    assert await run_turn(session, "후속", model, reply) == "다음"
    assert [step.result for step in session.turns[0].steps] == ["demo.py", "완료"]

answers = [
    {"tool_calls": [{"id": "ask1", "type": "function", "function": {
        "name": "ask_user", "arguments": json.dumps({"question": "대상?"})}}]},
    {"content": "완료"},
    {"content": "다음"},
]
responses = [{"choices": [{"message": a}]} for a in answers]
with patch("src.models.server._request", side_effect=responses) as server:
    asyncio.run(conversation())
    assert server.call_count == 3
    assert {"role": "user", "content": "demo.py"} in server.call_args.args[2]["messages"]
"""
        for variant in ("existing-python", "embedded"):
            with self.subTest(variant=variant), ZipFile(root / f"KCS-win-x64-{variant}.zip") as archive:
                self.assertEqual(json.loads(archive.read("KCS/server.json")), {"server": "https://llm.intra/v1"})
                self.assertIn("KCS/vendor/yaml/__init__.py", archive.namelist())
                self.assertIn("KCS/vendor/langgraph/graph/__init__.py", archive.namelist())
                self.assertIn("KCS/vendor/jsonpointer.py", archive.namelist())
                self.assertNotIn("KCS/vendor/jsonpointer.data/scripts/jsonpointer", archive.namelist())
                self.assertNotIn("KCS/src/models/codex_adapter.py", archive.namelist())
                self.assertNotIn("KCS/src/session.py", archive.namelist())
                for name in ("__init__.py", "session.py"):
                    self.assertEqual(archive.read(f"KCS/src/harness/{name}"),
                                     (build_windows.ROOT / "src" / "harness" / name).read_bytes())
                for name in ("__init__.py", "system.yml", "actions.yml", "codex.yml"):
                    self.assertEqual(archive.read(f"KCS/src/prompts/{name}"),
                                     (build_windows.ROOT / "src" / "prompts" / name).read_bytes())
                # 빈 테스트 wheel 대신 현재 Python에 설치된 실행 의존성을 사용한다.
                archive.extractall(root / variant, [n for n in archive.namelist() if not n.startswith("KCS/vendor/")])
                app = root / variant / "KCS"
                result = subprocess.run([sys.executable, "-E", "-B", "-c", setup, "--setup"], cwd=app,
                                        input="https://llm.intra\n", text=True, capture_output=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("Java 파서 OK", result.stdout)
                self.assertEqual(json.loads((app / "server.json").read_text()),
                                 {"server": "https://llm.intra/v1", "model": "only"})

    def test_first_connection_selects_only_model_and_remembers_address(self):
        with patch("src.models.server.list_models", return_value=["only"]), patch(
            "builtins.input", side_effect=["llm.intra:8000"]
        ):
            model = launch.connect(False)
            again = launch.connect(False)
        self.assertEqual(model.base, "http://llm.intra:8000/v1")
        self.assertEqual(again.model, "only")
        self.assertEqual(json.loads(self.config.read_text()), {"server": model.base, "model": "only"})

    def test_multiple_models_and_failed_setup_preserve_choice(self):
        with patch("src.models.server.list_models", return_value=["a", "b"]), patch(
            "builtins.input", side_effect=["https://llm.intra/api/v1/", "2", "bad.intra", "0"]
        ):
            model = launch.connect(True)
            with self.assertRaises(ValueError):
                launch.connect(True)
            self.assertEqual(launch.connect(False).model, "b")
        self.assertEqual(model.base, "https://llm.intra/api/v1")

    def test_invalid_or_secret_bearing_urls_are_not_saved(self):
        for address in ("", "http://", "file:///foo", "https://key@llm", "llm?key=secret"):
            with self.subTest(address=address), self.assertRaises(ValueError):
                api_base(address)

    def test_offline_check_setup_and_chat_use_only_selected_server(self):
        root = self.config.parent
        (root / "demo.py").write_text("def demo(n): return n", encoding="utf-8")
        answers = iter([
            {"content": None, "tool_calls": [tool_call()]},
            {"content": "demo.py:1"},
            {"content": "n"},
        ])
        prompts = []
        output = Queue()

        def request(base, endpoint, payload=None, *, connected=None):
            self.assertEqual(base, "https://llm.intra/v1")
            if endpoint == "/models":
                return {"data": [{"id": "a"}, {"id": "b"}]}
            self.assertEqual(endpoint, "/chat/completions")
            self.assertEqual(payload["model"], "b")
            self.assertNotIn("response_format", payload)
            self.assertEqual(payload["tool_choice"], "auto")
            self.assertFalse(payload["parallel_tool_calls"])
            self.assertIn("read_file", [t["function"]["name"] for t in payload["tools"]])
            prompts.append(payload["messages"])
            return {"choices": [{"message": next(answers)}]}

        def lines():
            yield "https://llm.intra"
            yield "2"
            yield f'"{root}"'
            yield "demo 위치?"
            self.assertEqual(output.get(timeout=2), "demo.py:1")
            yield "그 함수의 인자는?"
            self.assertEqual(output.get(timeout=2), "n")
            yield "/exit"

        def display(text, **kwargs):
            if "file" not in kwargs:
                output.put(text)

        self.enterContext(patch.object(sys, "path", sys.path.copy()))
        self.enterContext(patch.object(sys, "argv", ["launch.py", "--check"]))
        with patch("src.models.server._request", side_effect=request) as server, \
                patch("builtins.input", side_effect=lines()) as read, patch("src.terminal.print", side_effect=display):
            launch.main()
            server.assert_not_called()
            read.assert_not_called()
            sys.argv[1] = "--setup"
            launch.main()
            self.assertEqual(json.loads(self.config.read_text()), {"server": "https://llm.intra/v1", "model": "b"})
            sys.argv.pop()
            if sys.platform == "darwin":
                sys.argv.append("--server")
            launch.main()
        self.assertEqual(server.call_count, 5)
        self.assertEqual(len(prompts), 3)
        self.assertEqual([m["role"] for m in prompts[-1]], ["system", "user", "assistant", "tool", "assistant", "user"])
        self.assertEqual(prompts[0], prompts[1][:2])
        self.assertEqual(prompts[1], prompts[-1][:4])
        self.assertEqual(prompts[1][2]["tool_calls"], [tool_call()])
        self.assertEqual(prompts[1][3]["tool_call_id"], "call_1")
        self.assertIn("def demo(n): return n", prompts[1][3]["content"])
        self.assertEqual(prompts[-1][-2]["content"], "demo.py:1")
        self.assertEqual(prompts[-1][-1]["content"], "그 함수의 인자는?")


class ServerChatTests(unittest.TestCase):
    def test_exit_while_server_holds_response(self):
        script = """
import os, sys
from pathlib import Path
from src.models.server import ServerModel
from src.terminal import chat

os.environ["KCS_API_KEY"] = ""
chat(Path.cwd(), ServerModel(sys.argv[1], "only"))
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
                    patch("builtins.input", side_effect=lines()), patch("src.graph.nodes.run_tool") as tool, \
                    redirect_stdout(StringIO()) as output, redirect_stderr(StringIO()) as progress:
                client = https.return_value
                client.request.side_effect = send
                response = client.getresponse.return_value
                response.status = 200
                response.read.return_value = json.dumps({"choices": [{"message": action}]})
                chat(Path.cwd(), ServerModel("https://llm", "only"))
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

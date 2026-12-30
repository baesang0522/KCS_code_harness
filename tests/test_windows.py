import json
import subprocess
import sys
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from queue import Queue
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

from scripts import build_windows, launch
from src.models.server import api_base

from tests.agent_support import tool_call


class WindowsSetupTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.config = Path(temp.name) / "server.json"
        self.enterContext(patch("src.terminal.KCS_ROOT", self.config.parent))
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
import os
from unittest.mock import patch
import launch

with patch("src.models.server.list_models", return_value=["only"]):
    launch.main()

from src.agent import run_turn
from src.models.server import ServerModel
from src.terminal import chat

async def reply(question):
    assert question == "대상?"
    return "demo.py"

async def conversation(session, model):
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
os.chdir(launch.ROOT.parent)
project = launch.ROOT.parent / "project"
project.mkdir()
with (patch("src.models.server._request", side_effect=responses) as server,
      patch("src.terminal._dialogue", lambda session, model: asyncio.run(conversation(session, model)))):
    chat(project, ServerModel("https://llm.intra", "only"))
    assert (launch.ROOT / "kcsh/sessions.db").is_file()
    assert not (project / "kcsh").exists()
    assert not (launch.ROOT.parent / "kcsh").exists()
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
                self.assertIn("KCS/src/storage/schema.sql", archive.namelist())
                start = archive.read("KCS/Start.cmd")
                self.assertNotIn(b"KCS_START_DIR", start)
                for name in build_windows.SOURCES:
                    self.assertEqual(archive.read(f"KCS/src/{name}"), (build_windows.ROOT / "src" / name).read_bytes())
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

    def test_stored_server_unavailable_still_allows_session_selection(self):
        from src.models.actions import ModelConnectionError
        self.config.write_text(json.dumps({"server": "https://llm", "model": "a"}))
        with patch("src.models.server.list_models", side_effect=ModelConnectionError):
            self.assertEqual(launch.connect(False).model, "a")
            self.config.write_text(json.dumps({"server": "https://llm"}))
            with self.assertRaises(ModelConnectionError):
                launch.connect(False)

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
            self.assertFalse((root / "kcsh").exists())
            sys.argv.pop()
            if sys.platform == "darwin":
                sys.argv.append("--server")
            launch.main()
        self.assertTrue((root / "kcsh/sessions.db").is_file())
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

import json
import sys
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from queue import Queue
from tempfile import TemporaryDirectory
from unittest.mock import patch

from scripts.windows import launch
from src.server import ServerModel, api_base


class WindowsSetupTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.config = Path(temp.name) / "server.json"
        self.enterContext(patch.object(launch, "CONFIG", self.config))
        self.enterContext(redirect_stdout(StringIO()))

    def test_first_connection_selects_only_model_and_remembers_address(self):
        with patch("src.server.list_models", return_value=["only"]), patch(
            "builtins.input", side_effect=["llm.intra:8000"]
        ):
            model = launch.connect(False)
            again = launch.connect(False)
        self.assertEqual(model.base, "http://llm.intra:8000/v1")
        self.assertEqual(again.model, "only")
        self.assertEqual(json.loads(self.config.read_text()), {"server": model.base, "model": "only"})

    def test_multiple_models_and_failed_setup_preserve_choice(self):
        with patch("src.server.list_models", return_value=["a", "b"]), patch(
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
            {"name": "read_file", "arguments": '{"path":"demo.py"}', "answer": ""},
            {"name": "final_answer", "arguments": "{}", "answer": "demo.py:1"},
            {"name": "final_answer", "arguments": "{}", "answer": "n"},
        ])
        prompts = []
        output = Queue()

        def request(base, endpoint, payload=None):
            self.assertEqual(base, "https://llm.intra/v1")
            if endpoint == "/models":
                return {"data": [{"id": "a"}, {"id": "b"}]}
            self.assertEqual(endpoint, "/chat/completions")
            self.assertEqual(payload["model"], "b")
            prompts.append(payload["messages"][0]["content"])
            return {"choices": [{"message": {"content": json.dumps(next(answers))}}]}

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
        with patch("src.server._request", side_effect=request) as server, \
                patch("builtins.input", side_effect=lines()) as read, patch("src.terminal.print", side_effect=display):
            launch.main()
            server.assert_not_called()
            read.assert_not_called()
            sys.argv[1] = "--setup"
            launch.main()
            self.assertEqual(json.loads(self.config.read_text()), {"server": "https://llm.intra/v1", "model": "b"})
            sys.argv.pop()
            launch.main()
        self.assertEqual(server.call_count, 5)
        self.assertEqual(len(prompts), 3)
        self.assertIn("def demo(n): return n", prompts[-1])
        self.assertIn("demo.py:1", prompts[-1])
        self.assertIn("그 함수의 인자는?", prompts[-1])


class ServerTests(unittest.IsolatedAsyncioTestCase):
    async def test_rejects_unlisted_action(self):
        reply = {"choices": [{"message": {"content": '{"name":"shell","arguments":"{}","answer":""}'}}]}
        with patch("src.server._request", return_value=reply), self.assertRaises(RuntimeError):
            await ServerModel("llm", "only").ainvoke([], [{"name": "read_file"}])

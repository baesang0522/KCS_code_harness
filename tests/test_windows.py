import json
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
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


class ServerTests(unittest.IsolatedAsyncioTestCase):
    async def test_rejects_unlisted_action(self):
        reply = {"choices": [{"message": {"content": '{"name":"shell","arguments":"{}","answer":""}'}}]}
        with patch("src.server._request", return_value=reply), self.assertRaises(RuntimeError):
            await ServerModel("llm", "only").ainvoke([], [{"name": "read_file"}])

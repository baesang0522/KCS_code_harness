import asyncio
import json
import unittest
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import AsyncMock, Mock, patch

from src.agent import DEFINITIONS, analyze, run_tool
from src.codex_adapter import CodexModel


LOG = 'Traceback (most recent call last):\n  File "demo.py", line 2, in divide\nZeroDivisionError'
SOURCE = "def divide(n):\n    return 10 / n\n"
FINAL = {"name": "final_answer", "arguments": "{}", "answer": "demo.py:2 divide에서 0으로 나눔"}


def call(name, /, **args):
    return {"name": name, "arguments": json.dumps(args), "answer": ""}


class AgentTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve() / "project"
        self.root.mkdir()
        (self.root / "demo.py").write_text(SOURCE, encoding="utf-8")
        self.model = CodexModel()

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
        self.assertEqual(first.args[1]["properties"]["name"]["enum"], [c["name"] for c in calls])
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
        read = call("read_file", path="demo.py")
        self.model._execute = AsyncMock(side_effect=[dict(read, arguments="{"), read, read, FINAL])
        with redirect_stderr(StringIO()):
            await analyze(self.root, LOG, self.model)
        prompt = self.model._execute.await_args_list[-1].args[0]
        messages = json.loads(prompt.split("\n", 1)[1])["conversation"]
        self.assertIn("error", messages[3]["content"])
        self.assertNotIn("warning", messages[-3])
        self.assertIn("warning", messages[-1])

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
        for action in (FINAL, call("shell"), dict(FINAL, name="read_file"), []):
            with self.subTest(action=action), self.assertRaises(RuntimeError):
                self.model._execute = AsyncMock(return_value=action)
                await analyze(self.root, LOG, self.model)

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
        with patch("src.codex_adapter.asyncio.create_subprocess_exec", side_effect=start):
            for events in (b"", b'{"type":"item.started","item":{"type":"command_execution"}}\n' + completed):
                with self.assertRaises(RuntimeError):
                    await self.model.ainvoke([], DEFINITIONS)
            events = completed
            self.assertEqual(await self.model.ainvoke([], DEFINITIONS), call("list_directory"))

    async def test_timeout_kills_cli(self):
        process = Mock(returncode=None, communicate=AsyncMock(side_effect=[asyncio.TimeoutError(), (b"", b"")]))
        with patch("src.codex_adapter.asyncio.create_subprocess_exec", return_value=process):
            with self.assertRaises(TimeoutError):
                await self.model.ainvoke([], DEFINITIONS)
        process.kill.assert_called_once()

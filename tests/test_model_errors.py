import asyncio
import errno
import json
import socket
import ssl
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

from src.agent import run_turn
from src.harness import TurnState
from src.models.server import ServerModel
from src.tools.registry import DEFINITIONS

from tests.agent_support import FINAL, AgentCase, call


class ModelErrorTests(AgentCase):
    async def test_server_response_and_transport_errors(self):
        model = ServerModel("llm", "only")
        good = json.dumps({"choices": [{"message": {"content": FINAL["answer"]}}]}).encode()
        for failure in (408, 429, 500, 502, 503, 504, TimeoutError(), ConnectionRefusedError(),
                        socket.gaierror(socket.EAI_AGAIN, "temporary"), OSError(errno.ENETDOWN, "offline"),
                        b"", b"{", b'{"choices":[]}',
                        b'{"choices":[{"message":{"content":null}}]}'):
            with self.subTest(failure=failure), patch("src.models.server.HTTPConnection") as client, \
                    patch("src.models.server.os.getenv", return_value=None), patch("src.graph.nodes.turn.CONNECTION_DELAYS", (0,) * 5):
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
                    patch("src.models.server.os.getenv", return_value=None), patch("src.graph.nodes.turn.CONNECTION_DELAYS", (0,) * 5):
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
                    patch("src.graph.nodes.turn.CONNECTION_DELAYS", (0,) * 5):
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
                patch("src.graph.nodes.turn.CONNECTION_DELAYS", (0,) * 5):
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

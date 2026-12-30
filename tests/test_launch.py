import os
import shutil
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from scripts import launch


@unittest.skipUnless(os.name == "posix", "macOS 터미널 경로 및 셸 검증")
class MacLauncherTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("uv"), "uv 필요")
    def test_check_from_another_directory(self):
        script = launch.ROOT.parent / "Start.command"
        with TemporaryDirectory() as cwd:
            result = subprocess.run([script, "--check"], cwd=cwd, text=True, capture_output=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Java 파서 OK", result.stdout)

    def test_dragged_project_with_spaces(self):
        with TemporaryDirectory() as temp:
            project = Path(temp) / "한글 프로젝트"
            project.mkdir()
            with (
                patch.object(sys, "platform", "darwin"), patch.object(sys, "argv", ["launch.py", "--server"]),
                patch.object(launch, "connect") as connect, patch("src.terminal.chat") as chat,
                patch("builtins.input", return_value=str(project).replace(" ", r"\ ")),
                patch("builtins.print"),
            ):
                launch.main()
            chat.assert_called_once_with(project, connect.return_value)

    def test_default_starts_local_gemma_and_cleans_up_after_interrupt(self):
        from scripts import gemma

        with TemporaryDirectory() as temp:
            cache = Path(temp) / "Desktop/Gemma4-12B-local/cache/models--google--gemma-4-12B-it-qat-q4_0-gguf"
            (cache / "refs").mkdir(parents=True)
            (cache / "refs/main").write_text("rev\n")
            model = cache / "snapshots/rev" / gemma.FILENAME
            model.parent.mkdir(parents=True)
            model.touch()
            (model.parent / ("mmproj-" + gemma.FILENAME)).touch()
            with (
                patch.object(sys, "platform", "darwin"), patch.object(sys, "argv", ["launch.py"]),
                patch.object(Path, "home", return_value=Path(temp)),
                patch.dict(os.environ, {"KCS_API_KEY": "external"}),
                patch.object(shutil, "which", return_value="/bin/llama-server"),
                patch.object(subprocess, "Popen") as spawn,
                patch.object(gemma, "list_models", side_effect=[gemma.ModelConnectionError(), [gemma.MODEL]]),
                patch.object(gemma.time, "sleep"), patch.object(launch, "connect") as external,
                patch("builtins.input", return_value=temp), patch("builtins.print"),
                patch("src.terminal.chat", side_effect=KeyboardInterrupt) as chat,
            ):
                process = spawn.return_value
                process.poll.return_value = None
                with self.assertRaises(KeyboardInterrupt):
                    launch.main()
                external.assert_not_called()
                command = spawn.call_args.args[0]
                self.assertEqual(command[command.index("-m") + 1], str(model))
                self.assertEqual(command[command.index("--host") + 1], "127.0.0.1")
                self.assertEqual(command[command.index("-c") + 1], "32768")
                self.assertIn("--offline", command)
                self.assertEqual(chat.call_args.args[1].model, gemma.MODEL)
                self.assertNotIn("KCS_API_KEY", spawn.call_args.kwargs["env"])
                self.assertEqual(os.environ["KCS_API_KEY"], "external")
                process.terminate.assert_called_once()
                process.wait.assert_called_once()
                process.kill.assert_not_called()

    def test_startup_failure_reaps_unresponsive_server(self):
        from scripts import gemma

        with (
            patch.object(gemma, "model_path", return_value=Path("dummy.gguf")),
            patch.object(shutil, "which", return_value="llama-server"),
            patch.object(subprocess, "Popen") as spawn, patch("builtins.print"),
            patch.object(gemma, "list_models", return_value=["wrong-model"]),
        ):
            process = spawn.return_value
            process.poll.return_value = None
            process.wait.side_effect = [subprocess.TimeoutExpired("llama-server", 8), 0]
            with self.assertRaisesRegex(RuntimeError, "모델을 확인"):
                with gemma.local_gemma():
                    self.fail("준비되지 않은 모델로 대화를 시작함")
            process.terminate.assert_called_once()
            process.kill.assert_called_once()
            self.assertEqual(process.wait.call_count, 2)

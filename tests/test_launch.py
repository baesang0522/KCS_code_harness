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
                patch.object(sys, "platform", "darwin"), patch.object(sys, "argv", ["launch.py"]),
                patch.object(launch, "connect") as connect, patch("src.terminal.chat") as chat,
                patch("builtins.input", return_value=str(project).replace(" ", r"\ ")),
                patch("builtins.print"),
            ):
                launch.main()
            chat.assert_called_once_with(project, connect.return_value)

import json
import sqlite3
import stat
import sys
from contextlib import closing
from unittest.mock import Mock, patch

from src.storage import StorageError
from src.storage.files import hide_storage_folder
from src.tools.files import resolve_project_path
from src.tools.registry import run_tool

from tests.storage_support import FINAL, StorageCase


class StorageFilesTests(StorageCase):
    def test_lazy_creation_and_scope(self):
        self.assertEqual(self.store.sessions(), [])
        self.assertFalse(self.path.parent.exists())
        self.run_actions(FINAL)
        self.assertEqual(self.path, self.folder / "kcsh" / "sessions.db")
        self.assertTrue(self.path.exists())
        self.assertEqual(self.store.db.execute("PRAGMA user_version").fetchone()[0], 1)
        self.assertFalse((self.root / "kcsh").exists())
        if sys.platform == "win32":
            self.assertTrue(self.path.parent.stat().st_file_attributes & stat.FILE_ATTRIBUTE_HIDDEN)

    def test_hide_only_verified_storage_on_create_and_reopen(self):
        with patch("src.storage.files.hide_storage_folder") as hide:
            self.store.sessions()
            hide.assert_not_called()
            self.run_actions(FINAL)
            hide.assert_called_once_with(self.path.parent)
            hide.reset_mock()
            self.reopen()
            hide.assert_called_once_with(self.path.parent)

    def test_windows_folder_visibility_preserves_other_attributes(self):
        folder = Mock()
        flags = stat.FILE_ATTRIBUTE_DIRECTORY | stat.FILE_ATTRIBUTE_ARCHIVE
        info = folder.stat.return_value
        info.st_file_attributes = flags
        with patch("src.storage.files.os") as platform, patch("ctypes.windll", create=True) as api:
            set_attributes = api.kernel32.SetFileAttributesW
            platform.name = "posix"
            hide_storage_folder(folder)
            set_attributes.assert_not_called()
            platform.name = "nt"
            hide_storage_folder(folder)
            set_attributes.assert_called_once_with(str(folder), flags | stat.FILE_ATTRIBUTE_HIDDEN)
            for attribute in (stat.FILE_ATTRIBUTE_HIDDEN, stat.FILE_ATTRIBUTE_REPARSE_POINT):
                info.st_file_attributes = flags | attribute
                hide_storage_folder(folder)
            set_attributes.assert_called_once()
            info.st_file_attributes = flags
            set_attributes.return_value = 0
            with patch("ctypes.WinError", return_value=PermissionError(), create=True), self.assertRaises(PermissionError):
                hide_storage_folder(folder)

    def test_visibility_failure_does_not_block_session(self):
        with patch("src.storage.files.hide_storage_folder", side_effect=PermissionError), self.assertLogs("src.storage"):
            self.run_actions(FINAL)
        self.assertEqual(self.reopen().turns[0].final_answer, "완료")

    def test_unsupported_schema_or_corrupt_db_is_not_replaced(self):
        self.path.parent.mkdir()
        with closing(sqlite3.connect(self.path)) as db:
            db.execute("PRAGMA user_version=99")
        for content in (self.path.read_bytes(), b"broken"):
            with self.subTest(size=len(content)):
                self.path.write_bytes(content)
                with self.assertRaises(StorageError):
                    self.open_store().sessions()
                self.assertEqual(self.path.read_bytes(), content)

    def test_reject_storage_links_and_files(self):
        outside = self.folder / "elsewhere"
        outside.mkdir()
        base = self.path.parent
        base.symlink_to(outside, target_is_directory=True)
        with self.assertRaises(StorageError):
            self.store.sessions()
        base.unlink()
        base.mkdir()
        self.path.symlink_to(outside / "other")
        with self.assertRaises(StorageError):
            self.session.start_turn("분석")
        self.assertEqual(list(outside.iterdir()), [])

    def test_reserved_directory_and_shares(self):
        folder = self.root / "kcsh"
        folder.mkdir()
        (folder / "sessions.db").touch()
        (folder / "hidden.py").write_text("secret")
        (folder / "inner").mkdir()
        for path in (folder, folder / "inner", "//host/share", r"\\host\share"):
            with self.subTest(root=path), self.assertRaises(ValueError):
                resolve_project_path(path, ".")
        for name, args in (
            ("list_directory", {}), ("search_text", {"query": "secret"}),
            ("find_files", {"name": "hidden.py"}), ("read_file", {"path": "kcsh/hidden.py"}),
            ("outline_file", {"path": "kcsh/hidden.py"}), ("list_directory", {"path": "kcsh"}),
        ):
            with self.subTest(name=name, args=args):
                result = run_tool(self.root, name, json.dumps(args))
                self.assertNotIn("secret", str(result))
                if "path" in args:
                    self.assertIn("error", result)
                else:
                    self.assertNotIn("kcsh", str(result))

    def test_kcsh_name_alone_does_not_hide_sources_or_allow_database_creation(self):
        folder = self.path.parent
        folder.mkdir()
        source = folder / "work.py"
        source.write_text("existing")
        with self.assertRaises(StorageError):
            self.session.start_turn("분석")
        self.assertEqual(source.read_text(), "existing")
        self.assertFalse(self.path.exists())
        self.assertEqual(resolve_project_path(folder, "work.py"), source)
        result = run_tool(self.folder, "find_files", '{"name":"work.py"}')
        self.assertEqual(result["items"], [{"path": "kcsh/work.py"}])

    def test_existing_db_and_unrelated_files_do_not_mix(self):
        self.path.parent.mkdir()
        self.run_actions(FINAL)
        self.store.close()
        before = self.path.read_bytes()
        (self.path.parent / "work.xlsx").touch()
        with patch("src.storage.files.hide_storage_folder") as hide, self.assertRaises(StorageError):
            self.open_store().sessions()
        hide.assert_not_called()
        self.assertEqual(self.path.read_bytes(), before)

    def test_orphaned_sqlite_files_are_protected(self):
        self.path.parent.mkdir()
        journal = self.path.with_name("sessions.db-journal")
        journal.write_bytes(b"pending")
        with self.assertRaises(StorageError):
            self.store.sessions()
        with self.assertRaises(ValueError):
            resolve_project_path(self.folder, "kcsh/sessions.db-journal")
        self.assertEqual(journal.read_bytes(), b"pending")
        self.assertFalse(self.path.exists())

    def test_unknown_database_with_same_version_is_not_used(self):
        self.path.parent.mkdir()
        with closing(sqlite3.connect(self.path)) as db:
            db.execute("CREATE TABLE business (id INTEGER)")
            db.execute("PRAGMA user_version=1")
        with patch("src.storage.files.hide_storage_folder") as hide, self.assertRaises(StorageError):
            self.session.start_turn("분석")
        hide.assert_not_called()
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])

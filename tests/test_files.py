import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from src.config import MAX_PREVIEW_CHARS, MAX_RESULT_CHARS
from src.tools.analysis import collect_error_context
from src.tools.files import read_file, search_text


class LongLineTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.file = self.root / "a.min.js"

    def test_search_in_and_after_long_lines(self):
        prefix = "가" * MAX_RESULT_CHARS
        self.file.write_text(
            prefix * 3 + "\n" + prefix + "target" + prefix + "target\n" + prefix * 3 + "target",
            encoding="utf-8",
        )
        (self.root / "b.py").write_text("target", encoding="utf-8")
        page = search_text(self.root, "target", limit=2)
        first, second = page["items"]
        self.assertEqual((first["line"], first["column"]), (2, len(prefix) + 1))
        self.assertEqual(first["preview"], "가" * 60 + "target" + "가" * (MAX_PREVIEW_CHARS - 66))
        self.assertTrue(first["preview_truncated"])
        self.assertEqual((second["line"], second["column"]), (3, 3 * len(prefix) + 1))
        rest = search_text(self.root, "target", offset=page["next_offset"])
        self.assertEqual([item["path"] for item in rest["items"]], ["b.py"])

    def test_read_marks_truncation_and_resumes_at_next_line(self):
        exact = "x" * MAX_RESULT_CHARS
        self.file.write_text(exact + "\n" + exact * 3 + "\nlast", encoding="utf-8")
        first = read_file(self.root, self.file.name)
        self.assertEqual(first["lines"], [{"number": 1, "text": exact}])
        second = read_file(self.root, self.file.name, start_line=first["next_start_line"])
        self.assertEqual(second["lines"], [{"number": 2, "text": exact, "truncated": True}])
        last = read_file(self.root, self.file.name, start_line=second["next_start_line"])
        self.assertEqual(last["lines"], [{"number": 3, "text": "last"}])
        self.assertFalse(last["has_more"])

    def test_truncated_function_is_not_reported_as_complete(self):
        source = 'def run(): return "' + "x" * MAX_RESULT_CHARS + '"'
        (self.root / "demo.py").write_text(source, encoding="utf-8")
        log = 'Traceback (most recent call last):\n  File "demo.py", line 1, in run\nRuntimeError'
        result = collect_error_context(self.root, log)
        candidate = result["exceptions"][0]["frames"][0]["source_candidates"][0]
        self.assertEqual(candidate["context_scope"], "partial_symbol")
        self.assertTrue(candidate["source"]["lines"][0]["truncated"])

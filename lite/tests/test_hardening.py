import os, sys, tempfile, unittest
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_diff_lite.cli import main
from common_checks import run


class TestEvalDiffHardening(unittest.TestCase):
    def _cmp(self, data):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "t.json")
            with open(p, "wb") as fh:
                fh.write(data)
            return run(main, ["compare", "--baseline", p, "--candidate", p])

    def test_non_utf8_message(self):
        code, out, err = self._cmp(b"\xff\xfe{}")
        self.assertEqual(code, 2)
        self.assertIn("not valid UTF-8", err)
        self.assertNotIn("unexpected", err)

    def test_deeply_nested_message(self):
        code, out, err = self._cmp(b"[" * 100000 + b"]" * 100000)
        self.assertEqual(code, 2)
        self.assertIn("nested too deeply", err)
        self.assertNotIn("Traceback", err)

    def test_demo_does_not_nag(self):
        with tempfile.TemporaryDirectory() as d:
            code, out, err = run(main, ["demo", "--out-dir", d])
            self.assertEqual(code, 0)
            self.assertNotIn("gumroad", out + err)

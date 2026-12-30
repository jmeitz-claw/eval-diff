"""CSV input containing NUL bytes must be rejected with the offending row."""
import contextlib
import io
import os
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG = "eval_diff_lite" if os.path.isdir(os.path.join(ROOT, "eval_diff_lite")) else "eval_diff"
sys.path.insert(0, ROOT)
cli = __import__(PKG + ".cli", fromlist=["x"])
Z = b"\x00"
NL = b"\n"


class CsvNul(unittest.TestCase):
    def test_csv_nul_rejected_with_row(self):
        cases = [
            ("header", [b"task_id,passed,no" + Z + b"te", b"a,true,x"], 1),
            ("task", [b"task_id,passed", b"a,true", b"b" + Z + b",true"], 3),
            ("status", [b"task_id,passed", b"a,true" + Z], 2),
            ("extra", [b"task_id,passed", b"a,true," + Z], 2),
            ("ignored", [b"task_id,passed,note", b"", b"a,true,x" + Z + b"y"], 3),
            ("quoted", [b"task_id,passed,note", b'a,true,"two', b'lines' + Z + b'"'], 3),
            ("only", [Z], 1),
        ]
        with tempfile.TemporaryDirectory(prefix="ed-nul-") as d:
            good = os.path.join(d, "good.csv")
            with open(good, "wb") as fh:
                fh.write(NL.join([b"task_id,passed", b"a,true", b""]))
            baddir = os.path.join(d, "inputs")
            os.mkdir(baddir)
            bad = os.path.join(baddir, "bad.csv")
            out = os.path.join(d, "out.json")
            for name, lines, row in cases:
                for ending in (NL, b"\r" + NL):
                    with open(bad, "wb") as fh:
                        fh.write(ending.join(lines) + ending)
                    for side in ("baseline", "candidate"):
                        with self.subTest(case=name, ending=ending, side=side):
                            b, c = (bad, good) if side == "baseline" else (good, bad)
                            stdout, stderr = io.StringIO(), io.StringIO()
                            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                                rc = cli.main(["compare", "--baseline", b, "--candidate", c, "--out-json", out])
                            err = stderr.getvalue()
                            self.assertEqual(rc, 2, stdout.getvalue() + err)
                            self.assertIn("CSV row %d in %s contains a NUL byte" % (row, bad), err)
                            self.assertNotIn("Traceback", err)
                            self.assertNotIn("unexpected", err.lower())
                            self.assertNotIn(chr(0), err)
                            self.assertFalse(os.path.exists(out))

            env = dict(os.environ, PYTHONPATH=ROOT, PYTHONDONTWRITEBYTECODE="1")
            env.pop("GITHUB_STEP_SUMMARY", None)
            p = subprocess.run([sys.executable, "-m", PKG + ".cli", "compare", "--baseline", baddir,
                                "--candidate", good], cwd=d, env=env, stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, timeout=60)
            self.assertEqual(p.returncode, 2, p.stderr)
            self.assertIn("CSV row 1 in ", p.stderr.decode("utf-8", "replace"))
            self.assertIn("contains a NUL byte", p.stderr.decode("utf-8", "replace"))

    def test_csv_literal_backslash_zero_is_accepted(self):
        with tempfile.TemporaryDirectory(prefix="ed-nul-ok-") as d:
            path = os.path.join(d, "ok.csv")
            with open(path, "wb") as fh:
                fh.write(NL.join([b"task_id,passed", b"a" + bytes([92]) + b"x00,true", b""]))
            parser = __import__(PKG + ".parser", fromlist=["x"])
            self.assertEqual(parser.load_traces(path)[0].task_id, "a" + chr(92) + "x00")


if __name__ == "__main__":
    unittest.main()

"""Regression tests for the 2026-12-29 robustness pass (EvalDiff Lite)."""
import json
import os
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run_cli(*args, cwd=None):
    env = dict(os.environ, PYTHONPATH=ROOT)
    p = subprocess.run([sys.executable, "-m", "eval_diff_lite.cli", *args], cwd=cwd or ROOT,
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env, timeout=60)
    return p.returncode, p.stdout.decode("utf-8", "replace"), p.stderr.decode("utf-8", "replace")


def wj(path, obj):
    with open(path, "w", encoding="utf-8") as fh:
        if isinstance(obj, (bytes,)):
            fh.close()
            with open(path, "wb") as fb:
                fb.write(obj)
            return path
        json.dump(obj, fh)
    return path


class RobustnessPass1(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="ed-reg-")
        self.b = wj(os.path.join(self.tmp, "b.json"), [{"task_id": "a", "passed": True, "cost_usd": 1.0}])
        self.c = wj(os.path.join(self.tmp, "c.json"), [{"task_id": "a", "passed": True, "cost_usd": 1.0}])

    def load(self, path):
        sys.path.insert(0, ROOT)
        from eval_diff_lite.parser import load_traces
        return load_traces(path)

    def test_string_false_passed_is_failure(self):
        p = wj(os.path.join(self.tmp, "s.json"), [{"task_id": "a", "passed": "false"},
                                                   {"task_id": "b", "passed": "0"},
                                                   {"task_id": "c", "success": "false"},
                                                   {"task_id": "d", "passed": "true"}])
        runs = {r.task_id: r.passed for r in self.load(p)}
        self.assertEqual(runs, {"a": False, "b": False, "c": False, "d": True})

    def test_string_false_regression_detected_by_cli(self):
        b = wj(os.path.join(self.tmp, "sb.json"), [{"task_id": "a", "passed": "true"}])
        c = wj(os.path.join(self.tmp, "sc.json"), [{"task_id": "a", "passed": "false"}])
        rc, out, err = run_cli("compare", "--baseline", b, "--candidate", c)
        self.assertEqual(rc, 1, out + err)
        self.assertIn("regressions=1", out)

    def test_unrecognized_passed_string_is_clean_error(self):
        p = wj(os.path.join(self.tmp, "u.json"), [{"task_id": "a", "passed": "maybe"}])
        rc, out, err = run_cli("compare", "--baseline", p, "--candidate", self.c)
        self.assertEqual(rc, 2)
        self.assertIn("passed", err)
        self.assertNotIn("unexpected", err)

    def test_infinite_steps_do_not_crash(self):
        p = os.path.join(self.tmp, "inf.json")
        with open(p, "w") as fh:
            fh.write('[{"task_id": "a", "passed": true, "tool_calls": [{"name": "x", "exit_code": Infinity}]}]')
        rc, out, err = run_cli("compare", "--baseline", p, "--candidate", p)
        self.assertEqual(rc, 0, out + err)
        self.assertNotIn("unexpected", err)

    def test_utf8_bom_accepted(self):
        p = os.path.join(self.tmp, "bom.json")
        with open(p, "wb") as fh:
            fh.write(b'\xef\xbb\xbf[{"task_id": "a", "passed": true}]')
        rc, out, err = run_cli("compare", "--baseline", p, "--candidate", p)
        self.assertEqual(rc, 0, out + err)

    def test_non_utf8_is_clean_error(self):
        p = os.path.join(self.tmp, "lat.json")
        with open(p, "wb") as fh:
            fh.write(b'[{"task_id": "\xff", "passed": true}]')
        rc, out, err = run_cli("compare", "--baseline", p, "--candidate", self.c)
        self.assertEqual(rc, 2)
        self.assertIn("UTF-8", err)
        self.assertNotIn("unexpected", err)

    def test_deep_json_is_clean_error(self):
        p = os.path.join(self.tmp, "deep.json")
        with open(p, "w") as fh:
            fh.write("[" * 100000 + "]" * 100000)
        rc, out, err = run_cli("compare", "--baseline", p, "--candidate", self.c)
        self.assertEqual(rc, 2)
        self.assertIn("deeply", err)
        self.assertNotIn("Traceback", err)

    def test_demo_and_init_bad_dirs_clean_errors(self):
        for args in (["demo", "--out-dir", ""], ["demo", "--out-dir", os.path.join(self.b, "sub")],
                     ["demo", "--out-dir", "x" * 5000]):
            rc, out, err = run_cli(*args, cwd=self.tmp)
            self.assertEqual(rc, 2, str(args) + err)
            self.assertNotIn("unexpected", err, str(args))
            self.assertNotIn("Traceback", err)

    def test_output_symlink_not_followed(self):
        victim = os.path.join(self.tmp, "victim.txt")
        with open(victim, "w") as fh:
            fh.write("keep me")
        link = os.path.join(self.tmp, "out.json")
        os.symlink(victim, link)
        rc, out, err = run_cli("compare", "--baseline", self.b, "--candidate", self.c, "--out-json", link)
        self.assertEqual(rc, 0, err)
        with open(victim) as fh:
            self.assertEqual(fh.read(), "keep me")
        self.assertFalse(os.path.islink(link))

    def test_output_cannot_overwrite_input(self):
        with open(self.b) as fh:
            before = fh.read()
        rc, out, err = run_cli("compare", "--baseline", self.b, "--candidate", self.c, "--out-json", self.b)
        self.assertEqual(rc, 2)
        self.assertIn("overwrite", err)
        with open(self.b) as fh:
            self.assertEqual(fh.read(), before)

    def test_output_inside_input_directory_refused(self):
        d = os.path.join(self.tmp, "traces")
        os.makedirs(d)
        wj(os.path.join(d, "b.json"), [{"task_id": "a", "passed": True}])
        rc, out, err = run_cli("compare", "--baseline", d, "--candidate", d,
                               "--out-json", os.path.join(d, "report.json"))
        self.assertEqual(rc, 2)
        self.assertIn("inside input directory", err)


if __name__ == "__main__":
    unittest.main()

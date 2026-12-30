"""Round 3 regression tests: skipped JUnit cases, McNemar overflow, MCP id_normalize, compact records."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG = "eval_diff_lite" if os.path.isdir(os.path.join(ROOT, "eval_diff_lite")) else "eval_diff"
PAID = PKG == "eval_diff"
sys.path.insert(0, ROOT)
parser = __import__(PKG + ".parser", fromlist=["x"])
engine = __import__(PKG + ".diff_engine", fromlist=["x"])
models = __import__(PKG + ".models", fromlist=["x"])


def cli(*args):
    p = subprocess.run([sys.executable, "-m", PKG + ".cli", *args], cwd=ROOT, stdout=subprocess.PIPE,
                       stderr=subprocess.PIPE, env=dict(os.environ, PYTHONPATH=ROOT), timeout=120)
    return p.returncode, p.stdout.decode("utf-8", "replace"), p.stderr.decode("utf-8", "replace")


def w(path, text):
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)
    return path


class Round3(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="ed-r3-")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def p(self, name):
        return os.path.join(self.tmp, name)

    def test_junit_skipped_excluded_and_warned(self):
        b = w(self.p("b.xml"), '<testsuite><testcase classname="C" name="a"/><testcase classname="C" name="b"><skipped/></testcase>'
              '<testcase classname="C" name="c"><error/></testcase></testsuite>')
        c = w(self.p("c.xml"), '<testsuite><testcase classname="C" name="a"><skipped/></testcase><testcase classname="C" name="b"><failure/></testcase>'
              '<testcase classname="C" name="c"/></testsuite>')
        rc, out, err = cli("compare", "--baseline", b, "--candidate", c, "--json")
        self.assertEqual(rc, 0, err + out)
        rep = json.loads(out[out.index("{"):])
        self.assertEqual(rep["summary"]["regressions"], 0)
        self.assertEqual(rep["summary"]["improvements"], 1)
        self.assertEqual(rep["summary"]["skipped_tasks"], ["C::a", "C::b"])
        self.assertEqual({d["task_id"]: d["outcome_change"] for d in rep["task_diffs"]},
                         {"C::a": "skipped", "C::b": "skipped", "C::c": "improvement"})
        self.assertEqual(rep["baseline_metrics"]["skipped_count"], 1)
        self.assertEqual(rep["baseline_metrics"]["failed_count"], 1)
        self.assertTrue(any("skipped" in x for x in rep["warnings"]), rep["warnings"])
        runs = {r.task_id: r for r in parser.load_traces(b)}
        self.assertEqual(runs["C::b"].status, "skipped")
        self.assertEqual(runs["C::c"].errors, 1)
        self.assertFalse(runs["C::c"].passed)

    def test_skipped_not_counted_as_regression_text(self):
        b = w(self.p("b.xml"), '<testsuite><testcase name="a"/><testcase name="b"/></testsuite>')
        c = w(self.p("c.xml"), '<testsuite><testcase name="a"><skipped/></testcase><testcase name="b"/></testsuite>')
        rc, out, err = cli("compare", "--baseline", b, "--candidate", c)
        self.assertEqual(rc, 0, err)
        self.assertIn("regressions=0", out)
        self.assertIn("skipped", out)

    def test_mcnemar_large_flip_counts(self):
        self.assertEqual(engine.mcnemar_exact_p(2000, 0), 0.0)
        p = engine.mcnemar_exact_p(1100, 900)
        self.assertGreaterEqual(p, 0.0)
        self.assertLess(p, 0.001)
        self.assertEqual(engine.mcnemar_exact_p(10, 3), 0.092285)

    def test_records_are_compact(self):
        r = parser.load_traces(w(self.p("b.json"), '[{"task_id": "a", "passed": true}]'))[0]
        self.assertFalse(hasattr(r, "__dict__"))
        self.assertEqual(dict(r.metadata), {})
        with self.assertRaises(TypeError):
            r.metadata["x"] = 1


@unittest.skipUnless(PAID, "paid only")
class Round3Paid(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="ed-r3p-")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def mcp(self, args):
        req = {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
               "params": {"name": "eval_diff_compare", "arguments": args}}
        p = subprocess.run([sys.executable, "-m", PKG + ".mcp_server"], input=json.dumps(req) + "\n", text=True,
                           capture_output=True, env=dict(os.environ, PYTHONPATH=ROOT), timeout=60)
        return json.loads(p.stdout.strip().splitlines()[-1])

    def test_mcp_id_normalize(self):
        b = w(os.path.join(self.tmp, "b.json"), '[{"task_id": "Task A", "passed": true}]')
        c = w(os.path.join(self.tmp, "c.json"), '[{"task_id": "task  a", "passed": false}]')
        r0 = self.mcp({"baseline_path": b, "candidate_path": c})
        rep0 = json.loads(r0["result"]["content"][0]["text"])
        self.assertEqual(rep0["summary"]["matched_tasks"], 0)
        r1 = self.mcp({"baseline_path": b, "candidate_path": c, "id_normalize": True})
        rep1 = json.loads(r1["result"]["content"][0]["text"])
        self.assertEqual(rep1["summary"]["matched_tasks"], 1)
        self.assertEqual(rep1["summary"]["regressions"], 1)
        r2 = self.mcp({"baseline_path": b, "candidate_path": c, "id_normalize": "yes"})
        self.assertTrue(r2["result"].get("isError"))
        lst = subprocess.run([sys.executable, "-m", PKG + ".mcp_server"], text=True, capture_output=True,
                             input=json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}) + "\n",
                             env=dict(os.environ, PYTHONPATH=ROOT), timeout=60)
        self.assertIn("id_normalize", lst.stdout)

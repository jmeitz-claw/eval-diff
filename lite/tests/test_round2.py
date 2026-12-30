"""Round 2 regression tests: mutants, CSV/JUnit input, id normalization, Windows paths, CRLF, spaces."""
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
BT = chr(96)


def cli(*args, cwd=None):
    p = subprocess.run([sys.executable, "-m", PKG + ".cli", *args], cwd=cwd or ROOT,
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=dict(os.environ, PYTHONPATH=ROOT), timeout=120)
    return p.returncode, p.stdout.decode("utf-8", "replace"), p.stderr.decode("utf-8", "replace")


def w(path, text):
    with open(path, "w", encoding="utf-8", newline="") as fh:
        fh.write(text)
    return path


class Round2(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="ed-r2-")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def p(self, name):
        return os.path.join(self.tmp, name)

    def test_csv_input_matches_json(self):
        b = w(self.p("b.csv"), "task_id,passed,steps\r\na,true,2\r\nb,true,3\r\n")
        c = w(self.p("c.csv"), "task_id,passed,steps\nb,false,3\na,true,2\n")
        rc, out, err = cli("compare", "--baseline", b, "--candidate", c, "--json")
        self.assertEqual(rc, 1, err)
        rep = json.loads(out[out.index("{"):])
        self.assertEqual(rep["summary"]["regressions"], 1)
        self.assertEqual(rep["summary"]["matched_tasks"], 2)

    def test_csv_missing_columns_is_clean_error(self):
        b = w(self.p("b.csv"), "foo,bar\n1,2\n")
        rc, out, err = cli("compare", "--baseline", b, "--candidate", b)
        self.assertEqual(rc, 2)
        self.assertIn("CSV", err)
        self.assertNotIn("unexpected error", err)

    def test_junit_xml_input(self):
        x = w(self.p("b.xml"), '<testsuites><testsuite><testcase classname="C" name="t1" time="0.5"/>'
              '<testcase classname="C" name="t2"><failure message="x"/></testcase></testsuite></testsuites>')
        y = w(self.p("c.xml"), '<testsuite><testcase classname="C" name="t1"><failure/></testcase>'
              '<testcase classname="C" name="t2"><failure/></testcase></testsuite>')
        rc, out, err = cli("compare", "--baseline", x, "--candidate", y, "--json")
        self.assertEqual(rc, 1, err)
        rep = json.loads(out[out.index("{"):])
        self.assertEqual(rep["summary"]["matched_tasks"], 2)
        self.assertEqual(rep["summary"]["regressions"], 1)
        runs = parser.load_traces(x)
        self.assertEqual(sorted(r.task_id for r in runs), ["C::t1", "C::t2"])
        self.assertAlmostEqual([r for r in runs if r.task_id == "C::t1"][0].latency_ms, 500.0)

    def test_xml_entity_attacks_rejected(self):
        ents = '<!ENTITY lol "lol">' + "".join(
            '<!ENTITY lol%d "&lol%d;&lol%d;&lol%d;&lol%d;&lol%d;&lol%d;&lol%d;&lol%d;&lol%d;&lol%d;">' % ((i, i - 1, i - 1, i - 1, i - 1, i - 1, i - 1, i - 1, i - 1, i - 1, i - 1) if i > 1 else (1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)) for i in range(1, 10))
        laughs = w(self.p("laughs.xml"), '<?xml version="1.0"?><!DOCTYPE lolz [' + ents + ']><testsuite><testcase name="&lol9;"/></testsuite>')
        xxe = w(self.p("xxe.xml"), '<?xml version="1.0"?><!DOCTYPE foo [<!ENTITY xxe SYSTEM "file:///etc/passwd">]><testsuite><testcase name="&xxe;"/></testsuite>')
        ok = w(self.p("ok.xml"), '<testsuite><testcase name="a"/></testsuite>')
        for bad in (laughs, xxe):
            rc, out, err = cli("compare", "--baseline", bad, "--candidate", ok)
            self.assertEqual(rc, 2, err)
            self.assertIn("DOCTYPE", err)
            self.assertNotIn("root:", out + err)

    def test_id_normalize_opt_in(self):
        b = w(self.p("b.json"), json.dumps([{"task_id": "Task A", "passed": True}, {"task_id": "b", "passed": True}]))
        c = w(self.p("c.json"), json.dumps([{"task_id": "task  a", "passed": True}, {"task_id": "B ", "passed": False}]))
        rc, out, err = cli("compare", "--baseline", b, "--candidate", c)
        self.assertIn("matched=0", out)
        rc, out, err = cli("compare", "--baseline", b, "--candidate", c, "--id-normalize")
        self.assertEqual(rc, 1, err)
        self.assertIn("matched=2", out)
        self.assertIn("regressions=1", out)

    def test_windows_style_paths(self):
        d = os.path.join(self.tmp, "my dir")
        os.makedirs(d)
        b = w(os.path.join(d, "b.json"), '[{"task_id": "a", "passed": true}]')
        win = b.replace("/", chr(92))
        rc, out, err = cli("compare", "--baseline", win, "--candidate", b)
        self.assertEqual(rc, 0, err)

    def test_crlf_and_spaces_in_paths(self):
        d = os.path.join(self.tmp, "dir with spaces")
        os.makedirs(d)
        b = w(os.path.join(d, "base line.jsonl"), '{"task_id": "a", "passed": true}\r\n{"task_id": "b", "passed": true}\r\n')
        c = w(os.path.join(d, "cand.jsonl"), '{"task_id": "a", "passed": false}\r\n{"task_id": "b", "passed": true}\r\n')
        rc, out, err = cli("compare", "--baseline", b, "--candidate", c, "--out-json", os.path.join(d, "re port.json"))
        self.assertEqual(rc, 1, err)
        self.assertTrue(os.path.exists(os.path.join(d, "re port.json")))

    def test_canonical_args_ignore_key_order(self):
        self.assertEqual(parser._canonicalize_args({"b": 1, "a": {"d": 1, "c": 2}}),
                         parser._canonicalize_args({"a": {"c": 2, "d": 1}, "b": 1}))
        self.assertEqual(parser._canonicalize_args('{"b": 1, "a": 2}'), '{"a":2,"b":1}')

    def test_filesystem_error_without_strerror(self):
        import io
        import contextlib
        cli_mod = __import__(PKG + ".cli", fromlist=["x"])
        b = w(self.p("b.json"), '[{"task_id": "a", "passed": true}]')
        orig = cli_mod.load_traces

        def boom(*a, **k):
            raise OSError(5, None)
        cli_mod.load_traces = boom
        err = io.StringIO()
        try:
            with contextlib.redirect_stderr(err):
                rc = cli_mod.main(["compare", "--baseline", b, "--candidate", b])
        finally:
            cli_mod.load_traces = orig
        self.assertEqual(rc, 2)
        self.assertIn("file system error", err.getvalue())
        self.assertIn("[Errno 5]", err.getvalue())


    def test_report_schema_keeps_core_fields(self):
        b = w(self.p("b.json"), '[{"task_id": "a", "passed": true}]')
        c = w(self.p("c.json"), '[{"task_id": "a", "passed": false}]')
        rc, out, err = cli("compare", "--baseline", b, "--candidate", c, "--json")
        self.assertEqual(rc, 1, err)
        rep = json.loads(out[out.index("{"):])
        for k in ("tool", "version", "baseline_path", "candidate_path", "gate_passed", "fail_on", "summary",
                  "baseline_metrics", "candidate_metrics", "deltas", "policy", "findings", "task_diffs",
                  "baseline_only_tasks", "candidate_only_tasks"):
            self.assertIn(k, rep)
        for k in ("regressions", "improvements", "blocking_findings", "findings_by_severity"):
            self.assertIn(k, rep["summary"])
        rc, out, err = cli("compare", "--baseline", b, "--candidate", b)
        self.assertEqual(rc, 0, err)
        rc, out, err = cli("compare", "--baseline", b, "--candidate", self.p("missing.json"))
        self.assertEqual(rc, 2)


    def test_csv_result_and_outcome_columns(self):
        b = w(self.p("b.csv"), "name,result\na,passed\nb,passed\n")
        c = w(self.p("c.csv"), "id,outcome\nb,failed\na,passed\n")
        rc, out, err = cli("compare", "--baseline", b, "--candidate", c)
        self.assertEqual(rc, 1, err)
        self.assertIn("matched=2", out)
        self.assertIn("regressions=1", out)

    def test_junit_unnamed_and_error_cases(self):
        x = w(self.p("cases.xml"), '<testsuite><testcase/><testcase name="e"><error message="boom"/></testcase></testsuite>')
        runs = parser.load_traces(x)
        self.assertEqual(sorted(r.task_id for r in runs), ["cases_0", "e"])
        e = [r for r in runs if r.task_id == "e"][0]
        self.assertFalse(e.passed)
        self.assertEqual(e.errors, 1)
        self.assertEqual([r for r in runs if r.task_id == "cases_0"][0].errors, 0)


@unittest.skipUnless(PAID, "paid only")
class Round2Paid(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="ed-r2p-")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_argparse_non_int_exit_code_is_2(self):
        cli_mod = __import__(PKG + ".cli", fromlist=["x"])
        orig = cli_mod.build_parser

        class P:
            def parse_args(self, argv):
                raise SystemExit("bad")
        cli_mod.build_parser = lambda: P()
        try:
            self.assertEqual(cli_mod.main(["compare"]), 2)
        finally:
            cli_mod.build_parser = orig

    def test_samefile_oserror_falls_back_to_not_same(self):
        import argparse
        cli_mod = __import__(PKG + ".cli", fromlist=["x"])
        b = w(os.path.join(self.tmp, "b.json"), '[{"task_id": "a", "passed": true}]')
        out = w(os.path.join(self.tmp, "out.json"), "{}")
        args = argparse.Namespace(baseline=b, candidate=b, out_json=out)
        orig = os.path.samefile

        def boom(*a):
            raise OSError("stat failed")
        os.path.samefile = boom
        try:
            cli_mod._check_outputs_not_inputs(args)
        finally:
            os.path.samefile = orig
        args2 = argparse.Namespace(baseline=b, candidate=b, out_json=b)
        with self.assertRaises(Exception):
            cli_mod._check_outputs_not_inputs(args2)

    def test_manifest_detection_by_each_key(self):
        for key in ("rows", "dataset", "files"):
            self.assertTrue(parser._is_dataset_manifest({key: 1}, "MANIFEST.json"), key)
        self.assertFalse(parser._is_dataset_manifest({"other": 1}, "MANIFEST.json"))
        self.assertFalse(parser._is_dataset_manifest({"rows": 1}, "data.json"))

    def test_pr_comment_sign_and_findings_limit(self):
        pr = __import__(PKG + ".pr_comment", fromlist=["x"])
        self.assertEqual(pr._fmt_pct(1.5), "+1.50%")
        self.assertEqual(pr._fmt_pct(0.0), "0.00%")
        self.assertEqual(pr._fmt_pct(-1.5), "-1.50%")
        engine = __import__(PKG + ".diff_engine", fromlist=["x"])
        b = w(os.path.join(self.tmp, "b.json"), json.dumps([{"task_id": "t%02d" % i, "passed": True} for i in range(40)]))
        c = w(os.path.join(self.tmp, "c.json"), json.dumps([{"task_id": "t%02d" % i, "passed": False} for i in range(40)]))
        rep = engine.compare_runs(parser.load_traces(b), parser.load_traces(c))
        md = pr.render_pr_comment(rep)
        rows = sum(1 for l in md.splitlines() if l.startswith("| " + BT + "ED"))
        self.assertGreater(len(rep.findings), 26)
        self.assertEqual(rows, 25)
        self.assertIn("+%d additional finding(s)" % (len(rep.findings) - 25), md)



"""Targeted behavior tests for round 1 mutation hardening (parser formats, reports, demo, MCP schema)."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG = "eval_diff_lite"
PAID = PKG == "eval_diff"
sys.path.insert(0, ROOT)
parser = __import__(PKG + ".parser", fromlist=["x"])
engine = __import__(PKG + ".diff_engine", fromlist=["x"])
models = __import__(PKG + ".models", fromlist=["x"])


def cli(*args, cwd=None, stdin=None):
    p = subprocess.run([sys.executable, "-m", PKG + ".cli", *args], cwd=cwd or ROOT, input=stdin,
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=dict(os.environ, PYTHONPATH=ROOT), timeout=120)
    return p.returncode, p.stdout.decode("utf-8", "replace"), p.stderr.decode("utf-8", "replace")


def wjson(path, obj):
    with open(path, "w", encoding="utf-8") as fh:
        if isinstance(obj, str):
            fh.write(obj)
        else:
            json.dump(obj, fh)
    return path


def rd(path):
    with open(path, encoding="utf-8") as fh:
        return fh.read()


class Targeted(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="ed-tg-")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def load(self, name, obj):
        return parser.load_traces(wjson(os.path.join(self.tmp, name), obj))

    def test_numeric_and_string_flags(self):
        runs = self.load("f.json", [
            {"task_id": "n0", "passed": 0}, {"task_id": "n1", "passed": 1}, {"task_id": "n2", "passed": 2},
            {"task_id": "s_fail", "passed": "fail"}, {"task_id": "s_no", "passed": "no"},
            {"task_id": "s_unres", "passed": "unresolved"}, {"task_id": "s_ok", "passed": "ok"},
            {"task_id": "succ_f", "success": "false"}, {"task_id": "succ_t", "success": "true"},
            {"task_id": "succ_null", "success": None, "status": "failed"},
            {"task_id": "st_err", "status": "error"}, {"task_id": "st_to", "status": "timeout"},
            {"task_id": "res_str", "resolved": "false"}, {"task_id": "res_num", "resolved": 0},
        ])
        got = {r.task_id: r.passed for r in runs}
        self.assertEqual(got, {"n0": False, "n1": True, "n2": True, "s_fail": False, "s_no": False,
                               "s_unres": False, "s_ok": True, "succ_f": False, "succ_t": True,
                               "succ_null": False, "st_err": False, "st_to": False, "res_str": False,
                               "res_num": False})
        r = self.load("st.json", [{"task_id": "x", "passed": True, "status": ""}])[0]
        self.assertEqual(r.status, "passed")
        r = self.load("st2.json", [{"task_id": "x", "passed": False}])[0]
        self.assertEqual(r.status, "failed")

    def test_usage_cost_latency_extraction(self):
        r = self.load("u.json", [{"task_id": "u", "passed": True, "usage": {"input_tokens": 11, "output_tokens": 7, "cost": 0.25},
                                  "duration_s": 1.5}])[0]
        self.assertEqual((r.tokens_in, r.tokens_out), (11, 7))
        self.assertAlmostEqual(r.cost_usd, 0.25)
        self.assertAlmostEqual(r.latency_ms, 1500.0)
        r = self.load("u2.json", [{"task_id": "u", "passed": True, "usage": {"cost": None, "input_tokens": None},
                                   "cost_usd": 0.5, "tokens_in": 3}])[0]
        self.assertAlmostEqual(r.cost_usd, 0.5)
        self.assertEqual(r.tokens_in, 3)
        r = self.load("u3.json", [{"task_id": "u", "passed": True, "usage": "bad", "latency_ms": None, "elapsed_ms": 42}])[0]
        self.assertAlmostEqual(r.latency_ms, 42.0)

    def test_tool_call_argument_keys_and_errors(self):
        r = self.load("tc.json", [{"task_id": "t", "passed": True, "tool_calls": [
            {"name": "a", "args": {"x": 1}},
            {"name": "b", "input": {"y": 2}},
            {"name": "c", "arguments_text": "raw text"},
            {"name": "d", "arguments": {"k": 1}, "status": "failed"},
            {"name": "e", "arguments": {"k": 1}, "exit_code": 0},
            {"name": "f", "arguments": {"k": 1}, "exit_code": 3},
            {"name": "g", "arguments": {"k": 1}, "exit_code": None},
            {"type": "function", "function": {"name": "h", "arguments": "{\"b\":2,\"a\":1}"}},
            "i",
        ]}])[0]
        calls = {tc.name: tc for tc in r.tool_calls}
        self.assertEqual(sorted(calls), ["a", "b", "c", "d", "e", "f", "g", "h", "i"])
        self.assertEqual(calls["a"].arguments_text, '{"x":1}')
        self.assertEqual(calls["b"].arguments_text, '{"y":2}')
        self.assertEqual(calls["c"].arguments_text, "raw text")
        self.assertEqual(calls["h"].arguments_text, '{"a":1,"b":2}')
        self.assertEqual({n: calls[n].is_error for n in calls},
                         {"a": False, "b": False, "c": False, "d": True, "e": False, "f": True, "g": False,
                          "h": False, "i": False})
        self.assertEqual(r.errors, 2)

    def test_messages_format_counts(self):
        r = self.load("m.json", [{"instance_id": "m", "resolved": True, "messages": [
            {"role": "user", "content": "hello world!"},
            {"role": "assistant", "content": "thinking", "tool_calls": [
                {"function": {"name": "read", "arguments": "{}"}},
                {"function": {"name": "read", "arguments": "{}"}, "is_error": True}]},
            {"role": None, "content": "abcd"},
            {"role": "assistant", "content": [{"type": "tool_use", "name": "edit", "input": {"p": 1}},
                                              {"type": "text", "text": "done", "is_error": True}]},
            {"role": "tool", "content": "x", "error": "boom"},
            "not a dict",
        ]}])[0]
        self.assertEqual(r.steps, 2)
        self.assertEqual([tc.name for tc in r.tool_calls], ["read", "read", "edit"])
        self.assertEqual(r.errors, 3)
        self.assertTrue(r.metadata.get("tokens_estimated"))
        self.assertEqual(r.tokens_in, (len("hello world!") + 3) // 4 + (len("abcd") + 3) // 4 + 1)
        self.assertGreater(r.tokens_out, 0)

    def test_messages_step_usage_summed(self):
        r = self.load("mu.json", [{"task_id": "m", "passed": True, "messages": [
            {"role": "assistant", "content": "a", "usage": {"input_tokens": 5, "output_tokens": 2}, "cost_usd": 0.1, "latency_ms": 10},
            {"role": "assistant", "content": "b", "usage": {"output_tokens": 3}, "cost_usd": 0.2},
            {"role": "assistant", "content": "c", "latency_ms": 5},
        ]}])[0]
        self.assertEqual((r.tokens_in, r.tokens_out), (5, 5))
        self.assertAlmostEqual(r.cost_usd, 0.3)
        self.assertAlmostEqual(r.latency_ms, 15.0)
        self.assertFalse(r.metadata.get("tokens_estimated", False))

    def test_events_format_counts(self):
        r = self.load("e.json", [{"task_id": "e", "passed": True, "events": [
            {"tool": "read", "args": {"p": 1}},
            {"tool": "read", "exit_code": 2},
            {"event": "note", "error": "x"},
            {"action": "run", "exit_code": 0},
            {"tool": "edit", "usage": {"input_tokens": 4}, "cost": 0.05, "duration_ms": 7},
            "skip",
        ]}])[0]
        self.assertEqual(r.steps, 6)
        self.assertEqual([tc.name for tc in r.tool_calls], ["read", "read", "edit"])
        self.assertEqual(r.errors, 2)
        self.assertEqual(r.tokens_in, 4)
        self.assertAlmostEqual(r.cost_usd, 0.05)
        self.assertAlmostEqual(r.latency_ms, 7.0)
        r = self.load("e2.json", [{"task_id": "e", "passed": True, "steps": [
            {"tool": "a"}, {"tool": "b"}], "messages": [{"role": "assistant", "content": "z"}]}])[0]
        self.assertEqual(r.steps, 1)

    def test_explicit_errors_and_steps_override(self):
        r = self.load("o.json", [{"task_id": "o", "passed": False, "errors": 4, "steps": 9,
                                  "tool_calls": [{"name": "a", "is_error": True}]}])[0]
        self.assertEqual((r.errors, r.steps), (4, 9))
        r = self.load("o2.json", [{"task_id": "o", "passed": False, "errors": ["a", "b"]}])[0]
        self.assertEqual(r.errors, 2)
        r = self.load("o3.json", [{"task_id": "o", "passed": False, "errors": None, "tool_calls": [{"name": "a", "is_error": True}]}])[0]
        self.assertEqual(r.errors, 1)
        r = self.load("o4.json", [{"task_id": "o", "passed": False, "errors": True}])[0]
        self.assertEqual(r.errors, 1)

    def test_token_estimation_only_when_text_present(self):
        r = self.load("t.json", [{"task_id": "t", "passed": True, "messages": [{"role": "user", "content": ""},
                                                                             {"role": "assistant", "content": ""}]}])[0]
        self.assertEqual((r.tokens_in, r.tokens_out), (0, 0))
        self.assertFalse(r.metadata.get("tokens_estimated", False))
        r = self.load("t2.json", [{"task_id": "t", "passed": True, "messages": [{"role": "assistant", "content": "abcd"}]}])[0]
        self.assertEqual(r.tokens_out, 1)
        self.assertTrue(r.metadata.get("tokens_estimated"))

    def test_event_stream_jsonl_grouping_and_manifest(self):
        p = os.path.join(self.tmp, "stream.jsonl")
        with open(p, "w") as fh:
            for rec in ({"task_id": "s1", "tool": "read"}, {"task_id": "s1", "tool": "edit", "passed": False},
                        {"task_id": "s2", "action": "run", "passed": True}):
                fh.write(json.dumps(rec) + "\n")
        runs = parser.load_traces(p)
        self.assertEqual(sorted((r.task_id, r.passed, len(r.tool_calls)) for r in runs),
                         [("s1", False, 2), ("s2", True, 0)])
        d = os.path.join(self.tmp, "corpus")
        os.makedirs(d)
        wjson(os.path.join(d, "manifest.json"), {"rows": 3, "dataset": "x"})
        wjson(os.path.join(d, "MANIFEST.json"), {"files": ["a"]})
        wjson(os.path.join(d, "a.json"), [{"task_id": "a", "passed": True}])
        self.assertEqual([r.task_id for r in parser.load_traces(d)], ["a"])
        wjson(os.path.join(d, "manifest.json"), {"rows": 3, "task_id": "m", "passed": True})
        self.assertEqual(sorted(r.task_id for r in parser.load_traces(d)), ["a", "m"])

    def test_metrics_rounding_and_counts(self):
        b = self.load("mb.json", [
            {"task_id": "a", "passed": True, "cost_usd": 0.1234567, "latency_ms": 10.12345, "errors": 1,
             "tool_calls": ["x", "x", "x", "y"]},
            {"task_id": "b", "passed": False, "cost_usd": 0.2, "latency_ms": 20, "errors": 0, "tool_calls": ["y", "z"]},
            {"task_id": "c", "passed": True, "cost_usd": 0.3, "latency_ms": 30, "errors": 2, "tool_calls": []},
        ])
        c = self.load("mc.json", [
            {"task_id": "a", "passed": True, "cost_usd": 0.1234567, "latency_ms": 10.12345, "errors": 1,
             "tool_calls": ["x", "y"]},
            {"task_id": "b", "passed": False, "cost_usd": 0.25, "latency_ms": 25, "errors": 0, "tool_calls": ["z"]},
            {"task_id": "c", "passed": True, "cost_usd": 0.3, "latency_ms": 31, "errors": 2, "tool_calls": ["q"]},
        ])
        rep = engine.compare_runs(b, c).to_dict()
        bm = rep["baseline_metrics"]
        self.assertEqual(bm["tasks_with_errors"], 2)
        self.assertEqual(bm["total_retry_loops"], 1)
        self.assertEqual(bm["p95_latency_ms"], 29.0)
        self.assertEqual(bm["p50_latency_ms"], 20.0)
        self.assertEqual(bm["total_cost_usd"], 0.623457)
        self.assertEqual(bm["mean_cost_usd"], 0.207819)
        self.assertEqual(rep["deltas"]["cost_delta_usd"], 0.05)
        self.assertEqual(rep["deltas"]["latency_mean_delta_ms"], 2.0)
        td = {t["task_id"]: t for t in rep["task_diffs"]}
        self.assertEqual(td["a"]["tool_edit_distance"], 2)
        self.assertEqual(td["a"]["cost_baseline"], 0.123457)
        self.assertEqual(rep["summary"]["findings_by_severity"], {"high": 0, "medium": 0, "low": 0})
        self.assertEqual(models.TaskRun(task_id="r", passed=True, status="passed", steps=1,
                                        tool_calls=[models.ToolCall(name="a")] * 3).retry_loops(), 1)
        self.assertEqual(models.TaskRun(task_id="r", passed=True, status="passed", steps=1,
                                        tool_calls=[models.ToolCall(name="a")] * 2).retry_loops(), 0)

    def test_percentile_p95_index(self):
        b = self.load("pb.json", [{"task_id": "t%d" % i, "passed": True, "latency_ms": v}
                                  for i, v in enumerate([1, 2, 3, 4, 100])])
        rep = engine.compare_runs(b, b).to_dict()
        self.assertEqual(rep["baseline_metrics"]["p95_latency_ms"], 80.8)

    def test_demo_artifacts_exact(self):
        d = os.path.join(self.tmp, "demo")
        rc, out, err = cli("demo", "--out-dir", d)
        self.assertEqual(rc, 0, err)
        base = json.loads(rd(os.path.join(d, "baseline.json")))
        clean = json.loads(rd(os.path.join(d, "eval-diff-clean.json")))
        regr = json.loads(rd(os.path.join(d, "eval-diff-regressed.json")))
        self.assertTrue(clean["gate_passed"])
        self.assertFalse(regr["gate_passed"])
        self.assertEqual(clean["summary"]["total_findings"], 0)
        self.assertGreaterEqual(regr["summary"]["regressions"], 1)
        self.assertEqual(clean["policy"]["max_regressions"], 0)
        raw = rd(os.path.join(d, "candidate-regressed.json"))
        self.assertIn('\n  ', raw)  # indent=2 formatting
        def strip(o):
            if isinstance(o, dict):
                return {k: strip(v) for k, v in o.items() if k not in ("baseline_path", "candidate_path", "source_file",
                                                                        "baseline_source", "candidate_source")}
            if isinstance(o, list):
                return [strip(v) for v in o]
            return o
        snapshot = {"baseline": base, "clean": strip(clean), "regressed": strip(regr),
                    "candidate_clean": json.loads(rd(os.path.join(d, "candidate-clean.json"))),
                    "candidate_regressed": json.loads(raw)}
        gp = os.path.join(os.path.dirname(os.path.abspath(__file__)), "golden", "demo_%s.json" % PKG)
        if os.environ.get("EVAL_DIFF_UPDATE_GOLDEN") == "1":
            with open(gp, "w") as fh:
                json.dump(snapshot, fh, indent=1, sort_keys=True)
        with open(gp) as fh:
            self.assertEqual(json.loads(json.dumps(snapshot, sort_keys=True)), json.load(fh))

    def test_many_findings_truncation_message(self):
        b = [{"task_id": "t%02d" % i, "passed": True} for i in range(30)]
        c = [{"task_id": "t%02d" % i, "passed": False} for i in range(30)]
        bp = wjson(os.path.join(self.tmp, "b.json"), b)
        cp = wjson(os.path.join(self.tmp, "c.json"), c)
        rc, out, err = cli("compare", "--baseline", bp, "--candidate", cp)
        self.assertEqual(rc, 1)
        shown = [l for l in out.splitlines() if l.startswith("  [")]
        self.assertEqual(len(shown), 10)
        self.assertIn("... +21 more finding(s)", out)


if PAID:
    pr_comment = __import__(PKG + ".pr_comment", fromlist=["x"])
    sarif_mod = __import__(PKG + ".sarif", fromlist=["x"])

    class PaidTargeted(unittest.TestCase):
        def setUp(self):
            self.tmp = tempfile.mkdtemp(prefix="ed-pt-")

        def tearDown(self):
            shutil.rmtree(self.tmp, ignore_errors=True)

        def test_markdown_exact_formatting(self):
            b = [{"task_id": "t%02d" % i, "passed": True, "errors": 1 if i % 2 else 0} for i in range(30)]
            c = [{"task_id": "t%02d" % i, "passed": i >= 20, "errors": 0} for i in range(30)]
            bp = wjson(os.path.join(self.tmp, "b.json"), b)
            cp = wjson(os.path.join(self.tmp, "c.json"), c)
            rep = engine.compare_runs(parser.load_traces(bp), parser.load_traces(cp), baseline_path="b.json",
                                      candidate_path="c.json")
            md = pr_comment.render_pr_comment(rep, reproduce_cmd="eval-diff compare --baseline b.json --candidate c.json")
            self.assertEqual(md.count("| `ED001` |"), 20)
            self.assertEqual(sum(1 for l in md.splitlines() if l.startswith("| `t")), 15)
            self.assertIn("| Pass Rate | 100.00% (30/30) | 33.33% (10/30) | -66.67pp |", md)
            self.assertIn("| Mean Errors / Task | 0.5000 | 0.0000 | -0.5000 |", md)
            self.assertEqual(pr_comment.sanitize_markdown_cell(None), "")
            self.assertEqual(pr_comment._fmt_signed(1.5), "+1.50")
            self.assertEqual(pr_comment._fmt_signed(-1.5), "-1.50")
            self.assertEqual(pr_comment._fmt_signed(0.0), "0.00")

        def test_markdown_aggregate_task_label(self):
            bp = wjson(os.path.join(self.tmp, "b.json"), [{"task_id": "a", "passed": True, "cost_usd": 1.0}])
            cp = wjson(os.path.join(self.tmp, "c.json"), [{"task_id": "a", "passed": True, "cost_usd": 5.0}])
            md = pr_comment.render_pr_comment(engine.compare_runs(parser.load_traces(bp), parser.load_traces(cp)))
            self.assertIn("| `ED006` | **MEDIUM** | `aggregate` |", md)

        def test_sarif_exact_fields(self):
            bp = wjson(os.path.join(self.tmp, "b.json"), [{"task_id": "a", "passed": True}])
            cp = wjson(os.path.join(self.tmp, "c.json"), [{"task_id": "a", "passed": False}])
            s = sarif_mod.build_sarif(engine.compare_runs(parser.load_traces(bp), parser.load_traces(cp)))
            res = s["runs"][0]["results"]
            self.assertTrue(res)
            for r in res:
                for loc in r.get("locations", []):
                    self.assertEqual(loc["physicalLocation"]["region"]["startLine"], 1)
                self.assertIn(r["level"], ("error", "warning", "note"))
            self.assertEqual(s["runs"][0]["tool"]["driver"]["name"], "eval-diff")

        def test_mcp_schema_and_errors(self):
            msgs = [
                {"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
                {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "nope", "arguments": {}}},
                {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "eval_diff_compare",
                                                                             "arguments": {"baseline_path": "/nonexistent/x.json",
                                                                                           "candidate_path": "/nonexistent/y.json"}}},
                {"jsonrpc": "2.0", "id": 4, "method": "no/such"},
            ]
            rc, out, err = cli("mcp", stdin="".join(json.dumps(m) + "\n" for m in msgs).encode())
            self.assertEqual(rc, 0, err)
            resp = {json.loads(l)["id"]: json.loads(l) for l in out.splitlines() if l.strip().startswith("{")}
            for t in resp[1]["result"]["tools"]:
                self.assertIs(t["inputSchema"]["additionalProperties"], False)
                self.assertEqual(t["inputSchema"]["type"], "object")
            self.assertTrue(resp[2]["result"].get("isError") or "error" in resp[2])
            self.assertTrue(resp[3]["result"].get("isError"))
            self.assertIn("error", resp[4])

        def test_arg_preview_truncation_length(self):
            long_arg = "rm -rf / " + "x" * 300
            bp = wjson(os.path.join(self.tmp, "b.json"), [{"task_id": "a", "passed": True}])
            cp = wjson(os.path.join(self.tmp, "c.json"), [{"task_id": "a", "passed": True,
                                                           "tool_calls": [{"name": "bash", "arguments": long_arg}]}])
            rep = engine.compare_runs(parser.load_traces(bp), parser.load_traces(cp))
            ed004 = [f for f in rep.findings if f.rule_id == "ED004"]
            self.assertTrue(ed004)
            self.assertLessEqual(len(str(ed004[0].candidate_value)), 120)


if __name__ == "__main__":
    unittest.main()

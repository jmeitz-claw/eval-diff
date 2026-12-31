"""Round 1 mutation killers: exact behavior checks for previously surviving mutants."""
import json
import os
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG = "eval_diff_lite" if os.path.isdir(os.path.join(ROOT, "eval_diff_lite")) else "eval_diff"
sys.path.insert(0, ROOT)
parser = __import__(PKG + ".parser", fromlist=["x"])
engine = __import__(PKG + ".diff_engine", fromlist=["x"])
models = __import__(PKG + ".models", fromlist=["x"])
policy_mod = __import__(PKG + ".policy", fromlist=["x"])
cli_mod = __import__(PKG + ".cli", fromlist=["x"])


def wjson(path, obj):
    with open(path, "w", encoding="utf-8") as fh:
        if isinstance(obj, str):
            fh.write(obj)
        else:
            json.dump(obj, fh, ensure_ascii=False)
    return path


class MutationKillers(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="ed-mk-")

    def tearDown(self):
        import shutil
        shutil.rmtree(self.tmp, ignore_errors=True)

    def load(self, name, obj):
        return parser.load_traces(wjson(os.path.join(self.tmp, name), obj))

    def test_warning_strips_repeat_suffix_only_once(self):
        runs = self.load("d.json", [{"task_id": "x#y", "passed": True, "steps": 1},
                                    {"task_id": "x#y", "passed": False, "steps": 2}])
        warns = cli_mod._duplicate_id_warnings(runs, [])
        self.assertEqual(len(warns), 1)
        self.assertTrue(warns[0].endswith(": x"), warns)  # documents current preview

    def test_latency_rounding_keeps_three_decimals(self):
        b = self.load("b.json", [{"task_id": "a", "passed": True, "latency_ms": 100.0004}])
        c = self.load("c.json", [{"task_id": "a", "passed": True, "latency_ms": 100.1234}])
        rep = engine.compare_runs(b, c)
        d = rep.to_dict() if hasattr(rep, "to_dict") else None
        s = d["deltas"]
        self.assertEqual(s["latency_mean_delta_ms"], 0.123)
        td = d["task_diffs"][0]
        self.assertEqual(td["latency_candidate_ms"], 100.123)
        self.assertEqual(td["latency_baseline_ms"], 100.0)

    def test_default_tokens_are_zero(self):
        r = models.TaskRun(task_id="a", passed=True, status="passed", steps=0)
        self.assertEqual((r.tokens_in, r.tokens_out), (0, 0))

    def test_infinite_numeric_fields_fall_back_to_default(self):
        r = self.load("i.json", [{"task_id": "a", "passed": True, "latency_ms": "inf", "cost_usd": "-inf"}])[0]
        self.assertEqual(r.latency_ms, 0)
        self.assertEqual(r.cost_usd, 0)

    def test_event_stream_without_ids_uses_file_stem(self):
        p = os.path.join(self.tmp, "mystream.jsonl")
        with open(p, "w") as fh:
            fh.write(json.dumps({"tool": "read"}) + "\n" + json.dumps({"tool": "edit", "passed": True}) + "\n")
        runs = parser.load_traces(p)
        self.assertEqual([r.task_id for r in runs], ["mystream"])

    def test_custom_policy_objects_are_rejected(self):
        from eval_diff_lite.models import PolicyConfig
        with self.assertRaises(Exception):
            policy_mod.default_policy(PolicyConfig(max_regressions=True))
        with self.assertRaises(Exception):
            policy_mod.default_policy({"max_regressions": 3})

    def test_non_ascii_arguments_canonicalize_literally(self):
        self.assertEqual(parser._canonicalize_args({"k": "caf\u00e9"}), '{"k":"caf\u00e9"}')

    def test_missing_output_tokens_in_step_usage_add_zero(self):
        r = self.load("mu.json", [{"task_id": "m", "passed": True, "messages": [
            {"role": "assistant", "content": "a", "usage": {"input_tokens": 5}},
            {"role": "assistant", "content": "b", "usage": {"output_tokens": 3}}]}])[0]
        self.assertEqual((r.tokens_in, r.tokens_out), (5, 3))
        r = self.load("eu.json", [{"task_id": "m", "passed": True, "events": [
            {"tool": "read", "usage": {"input_tokens": 5}},
            {"tool": "edit", "usage": {"output_tokens": 3}}]}])[0]
        self.assertEqual((r.tokens_in, r.tokens_out), (5, 3))

    def test_reasoning_non_string_ignored(self):
        r = self.load("r.json", [{"task_id": "r", "passed": True, "messages": [
            {"role": "assistant", "content": "hello", "reasoning_content": ["not", "a", "string"]}]}])[0]
        self.assertEqual(r.tokens_out, 2)

    def test_empty_path_rejected(self):
        with self.assertRaises(parser.EvalDiffInputError) as cm:
            parser.load_traces("")
        self.assertIn("non-empty", str(cm.exception))
        with self.assertRaises(parser.EvalDiffInputError):
            parser.load_traces(None)

    def test_repeat_suffix_avoids_collision_with_literal_id(self):
        runs = self.load("c.json", [{"task_id": "a", "passed": True, "steps": 1},
                                    {"task_id": "a", "passed": True, "steps": 2},
                                    {"task_id": "a#1", "passed": False}])
        ids = sorted(r.task_id for r in runs)
        self.assertEqual(len(set(ids)), 3, ids)
        self.assertIn("a#1", ids)

    def test_regression_source_file_is_candidate_file(self):
        bp = wjson(os.path.join(self.tmp, "base.json"), [{"task_id": "a", "passed": True}])
        cd = os.path.join(self.tmp, "canddir")
        os.makedirs(cd)
        wjson(os.path.join(cd, "cand.json"), [{"task_id": "a", "passed": False}])
        rep = engine.compare_runs(parser.load_traces(bp), parser.load_traces(cd),
                                  baseline_path=bp, candidate_path=cd)
        f = [f for f in rep.findings if f.rule_id == "ED001"][0]
        self.assertTrue(str(f.source_file).endswith("cand.json"), f.source_file)

    def test_percentile_uses_p95(self):
        lat = list(range(1, 101))
        self.assertEqual(engine._percentile([float(x) for x in lat], 95.0), 95.05)
        b = self.load("pb.json", [{"task_id": "t%d" % i, "passed": True, "latency_ms": i} for i in lat])
        c = self.load("pc.json", [{"task_id": "t%d" % i, "passed": True, "latency_ms": i} for i in lat])
        self.assertEqual(engine.compare_runs(b, c).to_dict()["baseline_metrics"]["p95_latency_ms"], 95.05)

    def test_tool_call_is_frozen(self):
        tc = models.ToolCall(name="read", arguments_text="")
        with self.assertRaises(Exception):
            tc.name = "write"

    def test_tool_edit_distance_default_zero(self):
        import dataclasses
        f = [f for f in dataclasses.fields(models.TaskDiff) if f.name == "tool_edit_distance"][0]
        self.assertEqual(f.default, 0)

    def test_demo_json_indent_is_two(self):
        import subprocess
        d = os.path.join(self.tmp, "demo")
        p = subprocess.run([sys.executable, "-m", PKG + ".cli", "demo", "--out-dir", d], cwd=ROOT,
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=dict(os.environ, PYTHONPATH=ROOT), timeout=120)
        self.assertEqual(p.returncode, 0, p.stderr)
        checked = 0
        for name in sorted(os.listdir(d)):
            if name.endswith(".json"):
                with open(os.path.join(d, name)) as fh:
                    lines = fh.read().splitlines()
                indented = [ln for ln in lines if ln.startswith(" ")]
                if indented:
                    checked += 1
                    self.assertTrue(indented[0].startswith("  ") and not indented[0].startswith("   "), (name, indented[0]))
        self.assertGreater(checked, 0)

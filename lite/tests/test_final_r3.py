"""Behavior checks for mutants that survived the round 3 sample."""
import contextlib
import dataclasses
import io
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG = "eval_diff_lite" if os.path.isdir(os.path.join(ROOT, "eval_diff_lite")) else "eval_diff"
sys.path.insert(0, ROOT)
cli = __import__(PKG + ".cli", fromlist=["x"])
models = __import__(PKG + ".models", fromlist=["x"])
engine = __import__(PKG + ".diff_engine", fromlist=["x"])
parser = __import__(PKG + ".parser", fromlist=["x"])
policy = __import__(PKG + ".policy", fromlist=["x"])
demo = __import__(PKG + ".demo", fromlist=["x"])


def run(tid="a", **kw):
    values = dict(task_id=tid, passed=True, status="passed", steps=1)
    values.update(kw)
    return models.TaskRun(**values)


class FinalRound3(unittest.TestCase):
    def test_output_guard_when_samefile_fails(self):
        with tempfile.TemporaryDirectory() as d:
            a = os.path.join(d, "a.json")
            b = os.path.join(d, "b.json")
            for p in (a, b):
                with open(p, "w") as fh:
                    fh.write("[]")
            from types import SimpleNamespace
            args = SimpleNamespace(baseline=a, candidate=a, policy=None, out_json=b)
            with mock.patch.object(cli.os.path, "samefile", side_effect=OSError("gone")):
                self.assertIsNone(cli._check_outputs_not_inputs(args))
            args.out_json = a
            with self.assertRaises(models.EvalDiffInputError):
                cli._check_outputs_not_inputs(args)

    def test_argument_errors_return_two(self):
        for code in (None, "bad argument"):
            with mock.patch.object(cli, "build_parser") as bp:
                bp.return_value.parse_args.side_effect = SystemExit(code)
                self.assertEqual(cli.main(["compare"]), 2)
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(cli.main(["compare"]), 2)

    def test_demo_policy_defaults(self):
        self.assertEqual(models.PolicyConfig().max_regressions, 0)
        self.assertFalse(hasattr(demo, "_demo" + "_policy"))

    def test_latency_and_cost_rounding(self):
        b = [run("a", latency_ms=1.1111, cost_usd=0.1234567),
             run("b", latency_ms=2.2222), run("c", latency_ms=3.3333),
             run("d", latency_ms=10.1234)]
        c = [run("a", latency_ms=1.2345), run("b", latency_ms=2.2222),
             run("c", latency_ms=3.3333), run("d", latency_ms=10.5555)]
        rep = engine.compare_runs(b, c)
        for metrics, runs in ((rep.baseline_metrics, b), (rep.candidate_metrics, c)):
            lat = [r.latency_ms for r in runs]
            self.assertEqual(metrics["p50_latency_ms"], round(engine._percentile(lat, 50.0), 3))
        self.assertEqual(
            rep.deltas["latency_mean_delta_ms"],
            round(rep.candidate_metrics["mean_latency_ms"] - rep.baseline_metrics["mean_latency_ms"], 3))
        self.assertEqual(b[0].to_dict()["cost_usd"], 0.123457)

    def test_significance_range(self):
        b = [run()]
        for bad in (-0.5, 0.0, 1.01, 2.0):
            with self.subTest(bad=bad):
                with self.assertRaises(models.EvalDiffConfigError):
                    engine.compare_runs(b, [run()], min_significance=bad)
        for good in (0.0001, 1.0):
            engine.compare_runs(b, [run()], min_significance=good)

    def test_denied_tool_source_precedence(self):
        pol = models.PolicyConfig(denied_tools=["bash"], denied_arg_patterns=["forbidden"])
        for source in ("actual.json", ""):
            cand = [run(tool_calls=[models.ToolCall("bash", '{"x": "forbidden"}')], source_file=source)]
            # Custom tool restrictions are paid-only: Lite refuses the custom policy object.
            with self.assertRaises(models.EvalDiffConfigError):
                engine.compare_runs([run()], cand, policy=pol, candidate_path="fallback.json")
            rep = engine.compare_runs([run()], cand, candidate_path="fallback.json")
            self.assertEqual([f for f in rep.findings if f.rule_id == "ED004"], [])

    def test_severity_counts_match_findings(self):
        b = [run("a", tool_calls=[models.ToolCall("read")]), run("b")]
        c = [run("a", passed=False, status="failed", tool_calls=[models.ToolCall("other")]), run("b")]
        rep = engine.compare_runs(b, c)
        # Force a known mix of severities to verify counting independently of policy rules.
        severities = ["low", "low", "medium", "high", "low"]
        original = engine.Finding
        made = []
        def make(*args, **kw):
            f = original(*args, **kw)
            f.severity = severities[len(made) % len(severities)]
            made.append(f)
            return f
        many = [run("t%d" % i) for i in range(5)]
        changed = [run("t%d" % i, passed=False, status="failed") for i in range(5)]
        with mock.patch.object(engine, "Finding", side_effect=make):
            rep = engine.compare_runs(many, changed)
        expected = {sev: sum(f.severity == sev for f in rep.findings) for sev in ("high", "medium", "low")}
        found = []
        def walk(o):
            if isinstance(o, dict):
                if set(o) == {"high", "medium", "low"}:
                    found.append(o)
                for v in o.values():
                    walk(v)
            elif isinstance(o, list):
                for v in o:
                    walk(v)
        walk(rep.to_dict())
        self.assertGreater(expected["low"], 0)
        self.assertTrue(found)
        for f in found:
            self.assertEqual(f, expected)

    def test_model_defaults_and_streaming_json(self):
        self.assertEqual(models.ToolCall("read").to_dict(),
                         {"name": "read", "arguments_text": "", "step_index": 0, "is_error": False})
        defaults = {f.name: f.default for f in dataclasses.fields(models.TaskRun)}
        self.assertEqual(defaults["tokens_in"], 0)
        obj = {"a": [1, [2, {"b": []}], []], "f": [1.25, -0.0, 0.0], "": {}}
        self.assertEqual("".join(models.iter_indent2(obj)), json.dumps(obj, indent=2))
        self.assertEqual("".join(models.iter_indent2([1, 2], 2)),
                         "[\n      1,\n      2\n    ]")

    def test_json_array_with_leading_whitespace_and_separators(self):
        whitespace = " " + chr(9) + chr(13) + chr(10)
        text = whitespace + "[1" + chr(9) + ",2, 3,4]" + whitespace
        self.assertEqual(list(parser._iter_json_array(text)), [1, 2, 3, 4])
        with self.assertRaises(ValueError):
            list(parser._iter_json_array('[1 "x"]'))
        with self.assertRaises(ValueError):
            list(parser._iter_json_array("[1x2]"))

    def test_csv_short_rows_and_default_policy_only(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "a.csv")
            with open(p, "w") as fh:
                fh.write("task_id,passed,steps" + chr(10) + "a,true" + chr(10) + "b,false," + chr(10))
            runs = parser.load_traces(p)
            self.assertEqual([(r.task_id, r.passed) for r in runs], [("a", True), ("b", False)])
        for bad in ({"max_cost_increase_pct": True}, {"max_cost_increase_pct": 5}, "policy.json", 3):
            with self.subTest(bad=bad):
                with self.assertRaises(models.EvalDiffConfigError):
                    policy.default_policy(bad)
        self.assertEqual(policy.default_policy(None).to_dict(), models.PolicyConfig().to_dict())
        self.assertEqual(policy.default_policy(models.PolicyConfig()).to_dict(), models.PolicyConfig().to_dict())


if __name__ == "__main__":
    unittest.main()

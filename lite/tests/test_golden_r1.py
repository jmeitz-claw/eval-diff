"""Golden behavior tests: exact report snapshots over random pairs plus CLI surface checks.

Golden files live in tests/golden/. Set EVAL_DIFF_UPDATE_GOLDEN=1 to regenerate."""
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG = "eval_diff_lite"
GOLD = os.path.join(os.path.dirname(os.path.abspath(__file__)), "golden")
sys.path.insert(0, ROOT)
parser = __import__(PKG + ".parser", fromlist=["x"])
engine = __import__(PKG + ".diff_engine", fromlist=["x"])
policy_mod = __import__(PKG + ".policy", fromlist=["x"])

TOOLS = ["read", "edit", "test", "grep", "bash"]


class _WF:
    def __init__(self, p):
        self.fh = open(p, "w")
    def write(self, data):
        return self.fh.write(data)
    def __del__(self):
        try:
            self.fh.close()
        except Exception:
            pass


def _norm_demo(data, d):
    for v in sorted({d, os.path.realpath(d), os.path.relpath(d, ROOT), os.path.basename(d)}, key=len, reverse=True):
        data = data.replace(v.encode(), b"D")
    return data


def _rd(p):
    with open(p, "rb") as fh:
        return fh.read()


def cli(*args, cwd=None, env=None, stdin=None):
    e = dict(os.environ, PYTHONPATH=ROOT)
    e.pop("GITHUB_STEP_SUMMARY", None)
    if env:
        e.update(env)
    p = subprocess.run([sys.executable, "-m", PKG + ".cli", *args], cwd=cwd or ROOT, input=stdin,
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=e, timeout=120)
    return p.returncode, p.stdout.decode("utf-8", "replace"), p.stderr.decode("utf-8", "replace")


def gen_pair(rng):
    n = rng.randint(1, 25)
    b, c = [], []
    fmt = rng.choice(["native", "messages", "events"])
    for i in range(n):
        tid = "task_%02d" % i
        def mk(pass_p):
            k = rng.randint(0, 6)
            tools = [rng.choice(TOOLS) for _ in range(k)]
            rec = {"task_id": tid, "passed": rng.random() < pass_p, "latency_ms": rng.randint(0, 3000),
                   "cost_usd": round(rng.uniform(0, 0.2), 4)}
            if fmt == "native":
                rec["steps"] = rng.randint(0, 12)
                rec["tool_calls"] = [{"name": t, "arguments": {"p": rng.randint(0, 2)}} for t in tools]
                if rng.random() < 0.3:
                    rec["errors"] = rng.randint(0, 2)
            elif fmt == "messages":
                rec["messages"] = [{"role": "user", "content": "do " + tid}]
                for t in tools:
                    rec["messages"].append({"role": "assistant", "content": "", "tool_calls": [
                        {"function": {"name": t, "arguments": json.dumps({"p": rng.randint(0, 2)})}}]})
                    rec["messages"].append({"role": "tool", "content": "ok"})
                rec["tokens_in"] = rng.randint(0, 900)
                rec["tokens_out"] = rng.randint(0, 300)
            else:
                rec["events"] = [{"tool": t, "args": {"p": rng.randint(0, 2)},
                                  "exit_code": 1 if rng.random() < 0.15 else 0} for t in tools]
            if rng.random() < 0.1:
                rec["trajectory_id"] = "traj%03d" % rng.randint(0, 999)
            return rec
        rb = mk(0.75)
        rc_ = mk(0.6)
        if rng.random() < 0.9:
            b.append(rb)
        if rng.random() < 0.9:
            c.append(rc_)
        if rng.random() < 0.08:  # repeated ids
            b.append(mk(0.7))
            if rng.random() < 0.7:
                c.append(mk(0.7))
    if not b:
        b.append({"task_id": "zz", "passed": True})
    if not c:
        c.append({"task_id": "zz", "passed": True})
    return b, c


POLICIES = [
    None,
    {"max_regressions": 2, "max_pass_rate_drop": 0.1},
    {"forbid_new_tools": True, "denied_tools": ["bash"], "max_steps_increase_pct": 5},
    {"allowed_tools": ["read", "edit"], "require_all_baseline_tasks": False, "max_retry_loop_increase": 1},
    {"denied_arg_patterns": ["\"p\":2"], "max_latency_p95_increase_pct": 10, "max_tokens_increase_pct": 5,
     "max_cost_increase_pct": 5, "max_error_rate_increase": 0.05},
]


def normalize(d):
    d = json.loads(json.dumps(d))
    for k in ("baseline_path", "candidate_path"):
        if k in d:
            d[k] = os.path.basename(d[k])
    for f in d.get("findings", []):
        if f.get("source_file"):
            f["source_file"] = os.path.basename(f["source_file"])
    for t in d.get("task_diffs", []):
        for k in ("baseline_source", "candidate_source"):
            if t.get(k):
                t[k] = os.path.basename(t[k])
    return d


def build_golden(tmp):
    rng = random.Random(20261229)
    out = []
    for i in range(60):
        b, c = gen_pair(rng)
        bp = os.path.join(tmp, "b%d.json" % i)
        cp = os.path.join(tmp, "c%d.json" % i)
        with open(bp, "w") as _fh:
            json.dump(b, _fh)
        with open(cp, "w") as _fh:
            json.dump(c, _fh)
        pol = POLICIES[i % len(POLICIES)]
        fail_on = ["medium", "high", "low", "any"][i % 4]
        kw = {}
        if i % 7 == 3:
            kw["min_significance"] = 0.05
        pcfg = policy_mod.parse_policy_dict(pol) if pol is not None else None
        rep = engine.compare_runs(parser.load_traces(bp), parser.load_traces(cp), policy=pcfg,
                                  fail_on=fail_on, baseline_path=bp, candidate_path=cp, **kw)
        out.append({"case": i, "fail_on": fail_on, "policy": pol, "report": normalize(rep.to_dict())})
    return out


class Golden(unittest.TestCase):
    def test_golden_reports(self):
        tmp = tempfile.mkdtemp(prefix="ed-gold-")
        try:
            got = build_golden(tmp)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        path = os.path.join(GOLD, "reports_%s.json" % PKG)
        if os.environ.get("EVAL_DIFF_UPDATE_GOLDEN") == "1":
            os.makedirs(GOLD, exist_ok=True)
            with open(path, "w") as fh:
                json.dump(got, fh, indent=1, sort_keys=True)
        with open(path) as fh:
            want = json.load(fh)
        self.assertEqual(len(got), len(want))
        bad = [g["case"] for g, wnt in zip(got, want) if json.dumps(g, sort_keys=True) != json.dumps(wnt, sort_keys=True)]
        self.assertEqual(bad, [], "golden report mismatch in cases %s" % bad)


class CliSurface(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="ed-cli-")
        self.b = os.path.join(self.tmp, "b.json")
        self.c = os.path.join(self.tmp, "c.json")
        json.dump([{"task_id": "a", "passed": True, "steps": 2, "latency_ms": 100, "tool_calls": ["read"]},
                   {"task_id": "b", "passed": True, "steps": 3, "latency_ms": 200, "tool_calls": ["read", "edit"]},
                   {"task_id": "c", "passed": False, "steps": 1, "latency_ms": 50}], _WF(self.b))
        json.dump([{"task_id": "a", "passed": True, "steps": 2, "latency_ms": 110, "tool_calls": ["read"]},
                   {"task_id": "b", "passed": False, "steps": 5, "latency_ms": 260, "tool_calls": ["read", "bash"]},
                   {"task_id": "c", "passed": True, "steps": 1, "latency_ms": 50}], _WF(self.c))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_version_and_help(self):
        rc, out, err = cli("--version")
        self.assertEqual(rc, 0)
        self.assertRegex(out.strip(), r"^eval-diff \d+\.\d+\.\d+( \(lite\))?$")
        rc, out, err = cli("--help")
        self.assertEqual(rc, 0)
        self.assertIn("compare", out)
        self.assertIn("demo", out)
        rc, out, err = cli("compare", "--help")
        self.assertEqual(rc, 0)
        for flag in ("--baseline", "--candidate", "--fail-on", "--min-significance"):
            self.assertIn(flag, out)
        rc, out, err = cli()
        self.assertEqual(rc, 2)
        rc, out, err = cli("no-such-command")
        self.assertEqual(rc, 2)

    def test_compare_text_output_exact(self):
        rc, out, err = cli("compare", "--baseline", self.b, "--candidate", self.c)
        self.assertEqual(rc, 1, out + err)
        lines = out.splitlines()
        self.assertEqual(lines[0], "EvalDiff FAIL | matched=3 pass_rate=66.7%->66.7% regressions=1 improvements=1 "
                                  "findings=3 blocking=3 (fail_on=medium)")
        self.assertIn("  [HIGH] ED001 [b]: Task 'b' regressed from PASS to FAIL (total regressions=1, max_regressions=0)", lines)
        self.assertIn("  McNemar exact p-value for pass/fail flips: 1.0", lines)
        self.assertEqual(err, "")

    def test_compare_pass_and_fail_on_levels(self):
        rc, out, err = cli("compare", "--baseline", self.b, "--candidate", self.b)
        self.assertEqual(rc, 0)
        self.assertTrue(out.startswith("EvalDiff PASS | matched=3 pass_rate=66.7%->66.7% regressions=0 improvements=0 findings=0 blocking=0"))
        for level, want in (("high", 1), ("medium", 1), ("low", 1), ("any", 1)):
            rc, out, err = cli("compare", "--baseline", self.b, "--candidate", self.c, "--fail-on", level)
            self.assertEqual(rc, want, level)
        rc, out, err = cli("compare", "--baseline", self.b, "--candidate", self.c, "--fail-on", "HIGH")
        self.assertEqual(rc, 2)

    def test_missing_required_and_errors(self):
        rc, out, err = cli("compare", "--baseline", self.b)
        self.assertEqual(rc, 2)
        self.assertIn("--candidate", err)
        rc, out, err = cli("compare", "--baseline", os.path.join(self.tmp, "nope.json"), "--candidate", self.c)
        self.assertEqual(rc, 2)
        self.assertIn("does not exist", err)
        rc, out, err = cli("compare", "--baseline", self.tmp, "--candidate", self.c)
        self.assertIn(rc, (0, 1))

    def test_demo_outputs_exact(self):
        d = os.path.join(self.tmp, "demo")
        rc, out, err = cli("demo", "--out-dir", d)
        self.assertEqual(rc, 0, err)
        files = sorted(os.listdir(d))
        self.assertIn("baseline.json", files)
        self.assertIn("candidate-clean.json", files)
        self.assertIn("candidate-regressed.json", files)
        self.assertIn("written to:", out)
        self.assertRegex(out, r"Clean upgrade:\s+gate_passed=True findings=0")
        self.assertRegex(out, r"Regressed upgrade: gate_passed=False findings=\d+ rules=ED")
        rc2, out2, err2 = cli("compare", "--baseline", os.path.join(d, "baseline.json"),
                              "--candidate", os.path.join(d, "candidate-regressed.json"))
        self.assertEqual(rc2, 1)
        # deterministic demo
        d2 = os.path.join(self.tmp, "demo2")
        cli("demo", "--out-dir", d2)
        for f in sorted(os.listdir(d)):
            if f.endswith((".json", ".md", ".sarif")) and "report" not in f:
                a = _norm_demo(_rd(os.path.join(d, f)), d)
                b = _norm_demo(_rd(os.path.join(d2, f)), d2)
                self.assertEqual(a, b, f)

    def test_deterministic_reports(self):
        o1 = os.path.join(self.tmp, "o1.json")
        o2 = os.path.join(self.tmp, "o2.json")
        cli("compare", "--baseline", self.b, "--candidate", self.c, "--out-json", o1)
        cli("compare", "--baseline", self.b, "--candidate", self.c, "--out-json", o2)
        self.assertEqual(_rd(o1), _rd(o2))
        rep = json.loads(_rd(o1))
        self.assertEqual(rep["summary"]["regressions"], 1)
        self.assertEqual(rep["summary"]["improvements"], 1)
        self.assertEqual([t["task_id"] for t in rep["task_diffs"]], ["a", "b", "c"])
        self.assertEqual([t["outcome_change"] for t in rep["task_diffs"]],
                         ["unchanged_pass", "regression", "improvement"])
        self.assertEqual(rep["deltas"]["new_tools"], ["bash"])
        self.assertEqual(rep["deltas"]["dropped_tools"], ["edit"])


if __name__ == "__main__":
    unittest.main()

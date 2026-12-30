"""Round 1 regression tests (2026-12-29): duplicate ids, duplicate keys, McNemar, umask."""
import json
import os
import random
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
from math import comb

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG = "eval_diff_lite"
sys.path.insert(0, ROOT)
parser = __import__(PKG + ".parser", fromlist=["x"])
engine = __import__(PKG + ".diff_engine", fromlist=["x"])
policy_mod = __import__(PKG + ".policy", fromlist=["x"])
models = __import__(PKG + ".models", fromlist=["x"])


def run_cli(*args, cwd=None, umask=None):
    env = dict(os.environ, PYTHONPATH=ROOT)
    def pre():
        if umask is not None:
            os.umask(umask)
    p = subprocess.run([sys.executable, "-m", PKG + ".cli", *args], cwd=cwd or ROOT, preexec_fn=pre,
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env, timeout=120)
    return p.returncode, p.stdout.decode("utf-8", "replace"), p.stderr.decode("utf-8", "replace")


def w(path, text):
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text if isinstance(text, str) else json.dumps(text))
    return path


class Round1(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="ed-r1-")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def cmp(self, b, c, **kw):
        bp = w(os.path.join(self.tmp, "b.json"), b)
        cp = w(os.path.join(self.tmp, "c.json"), c)
        return engine.compare_runs(parser.load_traces(bp), parser.load_traces(cp), **kw)

    # ---- duplicate task ids ----
    def test_reordered_duplicates_same_content_no_false_regression(self):
        b = [{"task_id": "a", "passed": True}, {"task_id": "a", "passed": False}]
        c = [{"task_id": "a", "passed": False}, {"task_id": "a", "passed": True}]
        rep = self.cmp(b, c)
        self.assertEqual(rep.summary["regressions"], 0)
        self.assertEqual(rep.summary["improvements"], 0)
        self.assertEqual(rep.summary["matched_tasks"], 2)

    def test_reordered_duplicates_changed_content_pairs_by_content(self):
        b = [{"task_id": "a", "passed": True, "steps": 3}, {"task_id": "a", "passed": False, "steps": 5}]
        c = [{"task_id": "a", "passed": False, "steps": 6}, {"task_id": "a", "passed": True, "steps": 3}]
        rep = self.cmp(b, c)
        self.assertEqual(rep.summary["matched_tasks"], 2)
        self.assertEqual(rep.summary["regressions"], 0)
        self.assertEqual(rep.summary["baseline_only_tasks"], 0)

    def test_duplicate_pairing_invariant_under_permutation(self):
        rng = random.Random(5)
        for _ in range(30):
            b, c = [], []
            for t in range(4):
                for k in range(rng.randint(1, 3)):
                    rec = {"task_id": "t%d" % t, "passed": rng.random() < 0.5, "steps": rng.randint(1, 6),
                           "tool_calls": [rng.choice(["r", "e"]) for _ in range(rng.randint(0, 3))]}
                    b.append(dict(rec))
                    c.append(dict(rec, passed=rec["passed"] if rng.random() < 0.8 else not rec["passed"]))
            ref = self.cmp(b, c).summary
            b2, c2 = list(b), list(c)
            rng.shuffle(b2)
            rng.shuffle(c2)
            got = self.cmp(b2, c2).summary
            for key in ("regressions", "improvements", "matched_tasks"):
                self.assertEqual(ref[key], got[key], key)

    def test_duplicates_paired_by_trajectory_id(self):
        b = [{"task_id": "a", "passed": True, "trajectory_id": "T1", "steps": 1},
             {"task_id": "a", "passed": True, "trajectory_id": "T2", "steps": 9}]
        c = [{"task_id": "a", "passed": False, "trajectory_id": "T2", "steps": 9},
             {"task_id": "a", "passed": True, "trajectory_id": "T1", "steps": 2}]
        rep = self.cmp(b, c)
        regs = [td.task_id for td in rep.task_diffs if td.outcome_change == "regression"]
        self.assertEqual(regs, ["a#t=T2"])
        self.assertEqual(rep.summary["improvements"], 0)

    def test_duplicate_ids_stay_unique(self):
        p = w(os.path.join(self.tmp, "d.json"), [{"task_id": "a", "passed": True}] * 3 + [{"task_id": "b", "passed": True}])
        ids = [r.task_id for r in parser.load_traces(p)]
        self.assertEqual(len(set(ids)), 4)

    def test_cli_warns_on_content_paired_duplicates(self):
        bp = w(os.path.join(self.tmp, "b.json"), [{"task_id": "a", "passed": True}, {"task_id": "a", "passed": True}])
        rc, out, err = run_cli("compare", "--baseline", bp, "--candidate", bp)
        self.assertEqual(rc, 0, err)
        self.assertIn("paired by stable content", out)

    # ---- duplicate JSON keys ----
    def test_duplicate_keys_in_trace_rejected(self):
        for name, text in (("d.json", '[{"task_id": "a", "passed": true, "passed": false}]'),
                           ("d.jsonl", '{"task_id": "a", "passed": true, "passed": false}\n'),
                           ("n.json", '[{"task_id": "a", "passed": true, "meta": {"x": 1, "x": 2}}]')):
            p = w(os.path.join(self.tmp, name), text)
            rc, out, err = run_cli("compare", "--baseline", p, "--candidate", p)
            self.assertEqual(rc, 2, name)
            self.assertIn("Duplicate JSON key", err)

    # ---- McNemar ----
    def test_mcnemar_known_values(self):
        f = engine.mcnemar_exact_p
        self.assertEqual(f(0, 0), 1.0)
        self.assertAlmostEqual(f(5, 0), 2 * 1 / 32, delta=1e-6)
        self.assertAlmostEqual(f(1, 0), 1.0, delta=1e-6)
        self.assertAlmostEqual(f(3, 3), 1.0, delta=1e-6)
        self.assertAlmostEqual(f(8, 1), 2 * (1 + 9) / 512, delta=1e-6)
        self.assertEqual(f(2, 7), f(7, 2))

    def test_mcnemar_matches_direct_binomial_oracle(self):
        rng = random.Random(11)
        for _ in range(1200):
            b, c = rng.randint(0, 40), rng.randint(0, 40)
            n = b + c
            if n == 0:
                exp = 1.0
            else:
                exp = min(1.0, 2.0 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)
            self.assertAlmostEqual(engine.mcnemar_exact_p(b, c), exp, delta=1e-6)

    def _flip_case(self, regs, imps, same=10):
        b, c = [], []
        for i in range(regs):
            b.append({"task_id": "r%d" % i, "passed": True}); c.append({"task_id": "r%d" % i, "passed": False})
        for i in range(imps):
            b.append({"task_id": "i%d" % i, "passed": False}); c.append({"task_id": "i%d" % i, "passed": True})
        for i in range(same):
            b.append({"task_id": "s%d" % i, "passed": True}); c.append({"task_id": "s%d" % i, "passed": True})
        return b, c

    def test_report_contains_p_value_and_default_behavior_unchanged(self):
        b, c = self._flip_case(1, 0)
        rep = self.cmp(b, c)
        self.assertEqual(rep.summary["mcnemar_p_value"], 1.0)
        self.assertIsNone(rep.summary["min_significance"])
        self.assertFalse(rep.gate_passed)

    def test_min_significance_ignores_nonsignificant_outcome_findings(self):
        b, c = self._flip_case(1, 0)
        bp = w(os.path.join(self.tmp, "b.json"), b)
        cp = w(os.path.join(self.tmp, "c.json"), c)
        rc, out, err = run_cli("compare", "--baseline", bp, "--candidate", cp)
        self.assertEqual(rc, 1)
        rc, out, err = run_cli("compare", "--baseline", bp, "--candidate", cp, "--min-significance", "0.05")
        self.assertEqual(rc, 0, out + err)
        self.assertIn("outcome_change_significant=False", out)
        b, c = self._flip_case(8, 0)
        rep = self.cmp(b, c, min_significance=0.05)
        self.assertFalse(rep.gate_passed)
        self.assertTrue(rep.summary["outcome_change_significant"])

    def test_min_significance_does_not_mask_other_rules(self):
        b, c = self._flip_case(1, 0)
        c = [dict(x) for x in c]
        rep = self.cmp(b, c[:-1], min_significance=0.05)  # drop one baseline task -> ED009
        self.assertFalse(rep.gate_passed)

    def test_invalid_min_significance_exit_2(self):
        bp = w(os.path.join(self.tmp, "b.json"), [{"task_id": "a", "passed": True}])
        for v in ("0", "1.5", "-0.1", "abc", "nan"):
            rc, out, err = run_cli("compare", "--baseline", bp, "--candidate", bp, "--min-significance", v)
            self.assertEqual(rc, 2, v + out + err)
            self.assertNotIn("Traceback", err)
            self.assertIn("min-significance", err, v)

    # ---- umask ----
    def test_report_permissions_follow_umask(self):
        bp = w(os.path.join(self.tmp, "b.json"), [{"task_id": "a", "passed": True}])
        for mask, want in ((0o022, 0o644), (0o077, 0o600), (0o002, 0o664)):
            out = os.path.join(self.tmp, "o%o.json" % mask)
            rc, o, err = run_cli("compare", "--baseline", bp, "--candidate", bp, "--out-json", out, umask=mask)
            self.assertIn(rc, (0, 1), err)
            self.assertEqual(stat.S_IMODE(os.stat(out).st_mode), want, oct(mask))
            ref = os.path.join(self.tmp, "ref%o" % mask)
            old = os.umask(mask)
            try:
                with open(ref, "w") as fh:
                    fh.write("x")
            finally:
                os.umask(old)
            self.assertEqual(stat.S_IMODE(os.stat(out).st_mode), stat.S_IMODE(os.stat(ref).st_mode))


if __name__ == "__main__":
    unittest.main()

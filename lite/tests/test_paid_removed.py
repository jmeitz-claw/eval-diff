"""Guard tests: paid-only custom policy code must not come back in EvalDiff Lite.

Checks imports, behavior, the source tree, and the built wheel/sdist in dist/ (when present).
Symbol names are assembled from pieces so this file itself never contains them.
"""
import importlib
import io
import os
import pkgutil
import re
import tarfile
import unittest
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG = "eval_diff_lite"

REMOVED = tuple(a + b for a, b in (
    ("parse_", "policy_dict"),
    ("starter_", "policy_json"),
    ("load_", "policy"),
    ("_policy", "_pairs"),
    ("_demo", "_policy"),
    ("_KNOWN", "_KEYS"),
    ("_check_non", "_negative_int"),
    ("_check_non", "_negative_float"),
    ("_check", "_bool"),
    ("_check_str", "_list"),
))
REMOVED_RE = [(s, re.compile(r"(?<![A-Za-z0-9_])" + re.escape(s) + r"(?![A-Za-z0-9_])")) for s in REMOVED]


def scan_text(name, text):
    return ["%s: %s" % (name, s) for s, rx in REMOVED_RE if rx.search(text)]


def scan_archive(path):
    leaks = []
    count = 0
    if path.endswith(".whl"):
        with zipfile.ZipFile(path) as z:
            items = [(i.filename, z.read(i)) for i in z.infolist() if not i.is_dir()]
    else:
        with tarfile.open(path, "r:*") as t:
            items = [(m.name, t.extractfile(m).read()) for m in t.getmembers() if m.isfile()]
    for name, data in items:
        count += 1
        leaks += scan_text(os.path.basename(path) + "!" + name, data.decode("utf-8", "replace"))
    return count, leaks


def _runs():
    from eval_diff_lite.models import TaskRun, ToolCall
    base = [TaskRun(task_id="a", passed=True, status="passed", steps=2, tool_calls=[ToolCall("read")]),
            TaskRun(task_id="b", passed=True, status="passed", steps=2, tool_calls=[ToolCall("read")])]
    cand = [TaskRun(task_id="a", passed=False, status="failed", steps=3, tool_calls=[ToolCall("bash", '{"x": "forbidden"}')]),
            TaskRun(task_id="b", passed=True, status="passed", steps=2, tool_calls=[ToolCall("read")])]
    return base, cand


class PaidPolicyRemoved(unittest.TestCase):
    def test_removed_symbols_not_importable(self):
        pkg = importlib.import_module(PKG)
        mods = [pkg]
        for info in pkgutil.walk_packages(pkg.__path__, pkg.__name__ + "."):
            if not info.name.endswith(".__main__"):
                mods.append(importlib.import_module(info.name))
        leaks = ["%s.%s" % (m.__name__, s) for m in mods for s in REMOVED if hasattr(m, s)]
        self.assertEqual(leaks, [])
        top = importlib.import_module(PKG)
        self.assertNotIn("load_" + "policy", getattr(top, "__all__", []))

    def test_compare_runs_uses_only_default_policy(self):
        from eval_diff_lite.diff_engine import compare_runs
        from eval_diff_lite.models import EvalDiffConfigError, PolicyConfig
        base, cand = _runs()
        want = compare_runs(base, cand).to_dict()
        self.assertEqual(compare_runs(base, cand, policy=PolicyConfig()).to_dict(), want)
        custom = [
            PolicyConfig(max_regressions=5),
            PolicyConfig(max_pass_rate_drop=1.0),
            PolicyConfig(denied_tools=["bash"]),
            PolicyConfig(allowed_tools=["read"]),
            PolicyConfig(denied_arg_patterns=["forbidden"]),
            PolicyConfig(forbid_new_tools=True),
            PolicyConfig(require_all_baseline_tasks=False),
            PolicyConfig(max_steps_increase_pct=1000.0),
            {"max_regressions": 5},
            "policy.json",
        ]
        for pol in custom:
            with self.subTest(pol=pol):
                with self.assertRaises(EvalDiffConfigError):
                    compare_runs(base, cand, policy=pol)

    def test_default_policy_still_flags_regressions(self):
        from eval_diff_lite.diff_engine import compare_runs
        base, cand = _runs()
        rep = compare_runs(base, cand)
        self.assertFalse(rep.gate_passed)
        self.assertEqual(rep.policy, __import__(PKG + ".models", fromlist=["x"]).PolicyConfig().to_dict())

    def test_source_tree_has_no_removed_symbols(self):
        leaks = []
        for base, dirs, files in os.walk(ROOT):
            dirs[:] = [d for d in dirs if d not in ("__pycache__", "dist", "build") and not d.endswith(".egg-info")]
            for f in files:
                if f.endswith((".py", ".md", ".toml", ".in", ".json", ".txt")) or f in ("MANIFEST.in",):
                    p = os.path.join(base, f)
                    with io.open(p, encoding="utf-8", errors="replace") as fh:
                        leaks += scan_text(os.path.relpath(p, ROOT), fh.read())
        self.assertEqual(leaks, [])

    def test_built_archives_have_no_removed_symbols(self):
        dist = os.path.join(ROOT, "dist")
        arts = []
        if os.path.isdir(dist):
            arts = [os.path.join(dist, f) for f in sorted(os.listdir(dist))
                    if f.endswith(".whl") or f.endswith(".tar.gz")]
        if not arts:
            self.skipTest("dist not built")
        leaks = []
        for a in arts:
            count, found = scan_archive(a)
            self.assertGreater(count, 0)
            leaks += found
        self.assertEqual(leaks, [])


if __name__ == "__main__":
    unittest.main()

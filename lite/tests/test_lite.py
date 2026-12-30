import json, os, shutil, sys, tempfile, unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_diff_lite.cli import main
from common_checks import LiteChecks, PaidSymbolChecks, run


class TestEvalDiffLite(PaidSymbolChecks, LiteChecks, unittest.TestCase):
    main = staticmethod(main)
    gum = "https://meitzcraft7.gumroad.com/l/sazloi"
    paid = [["mcp"], ["init"], ["compare", "--baseline", "a", "--candidate", "b", "--policy", "p.json"],
            ["compare", "--baseline", "a", "--candidate", "b", "--out-sarif", "x"]]
    package = "eval_diff_lite"
    allowed_modules = {"__init__.py", "__main__.py", "cli.py", "demo.py", "models.py", "parser.py", "policy.py",
                       "diff_engine.py"}

    def test_demo_and_compare(self):
        with tempfile.TemporaryDirectory() as d:
            code, out, err = run(main, ["demo", "--out-dir", d])
            self.assertEqual(code, 0, out + err)
            self.assertIn("PASSED", out)
            self.assertFalse([f for f in os.listdir(d) if f.endswith(".sarif") or f.endswith(".md")])
            base = os.path.join(d, "baseline.json")
            report = os.path.join(d, "report.json")
            code, out, err = run(main, ["compare", "--baseline", base, "--candidate",
                                        os.path.join(d, "candidate-clean.json")])
            self.assertEqual(code, 0, out + err)
            self.assertIn("EvalDiff PASS", out)
            code, out, err = run(main, ["compare", "--baseline", base, "--candidate",
                                        os.path.join(d, "candidate-regressed.json"), "--out-json", report])
            self.assertEqual(code, 1, out + err)
            self.assertIn("EvalDiff FAIL", out)
            self.assertIn("latency p95 ms", out)
            with open(report) as fh:
                self.assertFalse(json.load(fh)["gate_passed"])
            code, out, err = run(main, ["compare", "--baseline", base, "--candidate", os.path.join(d, "missing.json")])
            self.assertEqual(code, 2)

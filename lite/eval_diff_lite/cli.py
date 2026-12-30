"""Command-line interface for EvalDiff Lite (eval-diff)."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import List, Optional

from eval_diff_lite import __version__
from eval_diff_lite.demo import run_demo
from eval_diff_lite.diff_engine import compare_runs
from eval_diff_lite.models import EvalDiffConfigError, EvalDiffInputError, iter_report_json
from eval_diff_lite.parser import load_traces, normalize_task_ids
from eval_diff_lite.policy import VALID_FAIL_ON, PolicyConfig, validate_fail_on

UPGRADE = ("EvalDiff Lite is free and MIT licensed. The paid edition adds the MCP server, custom policy gates, "
           "SARIF, PR comments, the GitHub Actions template and CI project scaffolding: "
           "https://meitzcraft7.gumroad.com/l/sazloi")
PAID_COMMANDS = {
    "mcp": "the MCP server",
    "init": "CI project scaffolding (policy file and GitHub Actions workflow)",
}
PAID_OPTIONS = {
    "--policy": "custom policy gates",
    "--out-sarif": "SARIF output",
    "--out-md": "PR comment output",
    "--write-step-summary": "GitHub step summaries",
}



def _parse_min_significance(value):
    if value is None:
        return None
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise EvalDiffConfigError(f"Invalid --min-significance value {value!r}; expected a number in (0, 1]")
    if not (v > 0.0 and v <= 1.0) or v != v:
        raise EvalDiffConfigError(f"Invalid --min-significance value {value!r}; expected a number in (0, 1]")
    return v


def _duplicate_id_warnings(base_runs, cand_runs):
    """Warn when repeated task_ids were paired by content rather than trajectory_id."""
    warns = []
    for label, runs in (("baseline", base_runs), ("candidate", cand_runs)):
        content_paired = sorted({r.task_id.split("#", 1)[0] for r in runs if r.metadata.get("eval_diff_repeat_pairing") == "content"})
        if content_paired:
            preview = ", ".join(content_paired[:5]) + (" ..." if len(content_paired) > 5 else "")
            warns.append(
                f"{label}: repeated task_id(s) without distinct trajectory_id values were paired by "
                f"stable content order, not file order: {preview}"
            )
    return warns


def _terminal_safe(text: str) -> str:
    """Replace C0/C1 control characters (except tab) and bidi/format controls before printing."""
    import unicodedata

    out = []
    for ch in text:
        if ch == "\t":
            out.append(ch)
            continue
        if unicodedata.category(ch) in ("Cc", "Cf") and ch not in ("\u200c", "\u200d"):
            out.append("?")
            continue
        out.append(ch)
    return "".join(out)



def _chain_newline(chunks):
    for ch in chunks:
        yield ch
    yield "\n"


def _write_chunks(path: str, chunks) -> None:
    """Atomically write streamed text chunks (same safety and permissions as _write_text)."""
    import tempfile

    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    if os.path.isdir(path) and not os.path.islink(path):
        raise IsADirectoryError(21, "output path is a directory", path)
    fd, tmp = tempfile.mkstemp(prefix=".eval-diff-", suffix=".tmp", dir=parent or ".")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            buf = []
            size = 0
            for ch in chunks:
                buf.append(ch)
                size += len(ch)
                if size >= 1 << 20:
                    fh.write("".join(buf))
                    buf, size = [], 0
            if buf:
                fh.write("".join(buf))
        current = os.umask(0)
        os.umask(current)
        os.chmod(tmp, 0o666 & ~current)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _write_text(path: str, content: str) -> None:
    """Atomically write text via a temp file in the same directory and os.replace.

    A symlinked destination path is replaced itself instead of being followed, and an
    interrupted or failed write never leaves a half-written report behind.
    """
    import tempfile

    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    if os.path.isdir(path) and not os.path.islink(path):
        raise IsADirectoryError(21, "output path is a directory", path)
    fd, tmp = tempfile.mkstemp(prefix=".eval-diff-", suffix=".tmp", dir=parent or ".")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
        current = os.umask(0)
        os.umask(current)
        os.chmod(tmp, 0o666 & ~current)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _check_outputs_not_inputs(args) -> None:
    """Refuse report paths that would overwrite or pollute the input traces/policy."""
    inputs = [p for p in (getattr(args, "baseline", None), getattr(args, "candidate", None),
                          getattr(args, "policy", None)) if p]
    for flag in ("out_json", "out_md", "out_sarif"):
        out = getattr(args, flag, None)
        if not out:
            continue
        real_out = os.path.realpath(out)
        for p in inputs:
            real_in = os.path.realpath(p)
            same = real_out == real_in
            if not same and os.path.exists(out) and os.path.exists(p):
                try:
                    same = os.path.samefile(p, out)
                except OSError:
                    same = False
            if same:
                raise EvalDiffInputError("--%s %r would overwrite input %r" % (flag.replace("_", "-"), out, p))
            if os.path.isdir(p):
                try:
                    inside = os.path.commonpath([real_in, real_out]) == real_in
                except ValueError:
                    inside = False
                if inside:
                    raise EvalDiffInputError(
                        "--%s %r is inside input directory %r; a report written there would be "
                        "loaded as a trace on the next run" % (flag.replace("_", "-"), out, p)
                    )


def _cmd_compare(args: argparse.Namespace) -> int:
    _check_outputs_not_inputs(args)
    fail_on = validate_fail_on(args.fail_on)
    base_runs = load_traces(args.baseline)
    cand_runs = load_traces(args.candidate)
    if getattr(args, "id_normalize", False):
        base_runs = normalize_task_ids(base_runs)
        cand_runs = normalize_task_ids(cand_runs)

    report = compare_runs(
        baseline_runs=base_runs,
        candidate_runs=cand_runs,
        policy=PolicyConfig(),
        fail_on=fail_on,
        baseline_path=args.baseline,
        candidate_path=args.candidate,
        min_significance=_parse_min_significance(getattr(args, "min_significance", None)),
    )
    report.warnings.extend(_duplicate_id_warnings(base_runs, cand_runs))

    if args.out_json:
        _write_chunks(args.out_json, _chain_newline(iter_report_json(report)))

    s = report.summary
    bm = report.baseline_metrics
    cm = report.candidate_metrics
    verdict = "PASS" if report.gate_passed else "FAIL"
    print(
        f"EvalDiff {verdict} | matched={s['matched_tasks']} "
        f"pass_rate={bm['pass_rate'] * 100:.1f}%->{cm['pass_rate'] * 100:.1f}% "
        f"regressions={s['regressions']} improvements={s['improvements']} "
        f"findings={s['total_findings']} blocking={s['blocking_findings']} (fail_on={fail_on})"
    )
    for key, label in (("p95_latency_ms", "latency p95 ms"), ("total_tokens", "tokens"), ("total_cost_usd", "cost usd")):
        if key in bm and key in cm:
            print(f"  {label}: {bm[key]} -> {cm[key]}")
    _ms = report.summary.get("min_significance")
    _sig_note = "" if _ms is None else f" (min_significance={_ms}, outcome_change_significant={report.summary.get('outcome_change_significant')})"
    print(f"  McNemar exact p-value for pass/fail flips: {report.summary.get('mcnemar_p_value')}{_sig_note}")
    for w in report.warnings:
        print(_terminal_safe(f"  warning: {w}"))
    for finding in report.findings[:10]:
        tid = f" [{finding.task_id}]" if finding.task_id else ""
        print(_terminal_safe(f"  [{finding.severity.upper()}] {finding.rule_id}{tid}: {finding.message}"))
    if len(report.findings) > 10:
        print(f"  ... +{len(report.findings) - 10} more finding(s)")
    if args.json:
        for _piece in iter_report_json(report):
            sys.stdout.write(_piece)
        sys.stdout.write("\n")
    return 0 if report.gate_passed else 1


def _cmd_demo(args: argparse.Namespace) -> int:
    result = run_demo(args.out_dir)
    print(f"EvalDiff demo written to: {result['out_dir']}")
    print(
        f"  Clean upgrade:     gate_passed={result['clean_gate_passed']} "
        f"findings={result['clean_findings']}"
    )
    print(
        f"  Regressed upgrade: gate_passed={result['regressed_gate_passed']} "
        f"findings={result['regressed_findings']} rules={','.join(result['regressed_rule_ids'])}"
    )
    ok = result["clean_gate_passed"] and not result["regressed_gate_passed"]
    print("demo: %s" % ("PASSED - clean upgrade passed and the regressed upgrade was caught" if ok else "FAILED"))
    return 0 if ok else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="eval-diff",
        description="EvalDiff Lite: deterministic behavioral diff for AI agent model/prompt/tool upgrades.",
        epilog=UPGRADE,
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__} (lite)")

    sub = parser.add_subparsers(dest="command", required=True)

    p_cmp = sub.add_parser("compare", help="Compare baseline and candidate trace runs.")
    p_cmp.add_argument("--baseline", required=True, help="Baseline trace file (.json/.jsonl) or directory.")
    p_cmp.add_argument("--candidate", required=True, help="Candidate trace file (.json/.jsonl) or directory.")
    p_cmp.add_argument("--id-normalize", action="store_true", help="Match task ids that differ only in case or whitespace.")
    p_cmp.add_argument("--out-json", default=None, help="Write structured JSON report to path.")
    p_cmp.add_argument("--json", action="store_true", help="Also print the full JSON report to stdout.")
    p_cmp.add_argument(
        "--fail-on",
        default="medium",
        choices=list(VALID_FAIL_ON),
        help="Minimum severity that fails the gate (default: medium).",
    )
    p_cmp.add_argument(
        "--min-significance",
        default=None,
        metavar="ALPHA",
        help=(
            "Only let pass/fail outcome findings (ED001, ED002) block the gate when the exact "
            "McNemar p-value is <= ALPHA (0 < ALPHA <= 1). Default: off."
        ),
    )
    p_cmp.set_defaults(func=_cmd_compare)

    p_demo = sub.add_parser("demo", help="Run self-contained clean vs regressed model-upgrade demo.")
    p_demo.add_argument("--out-dir", default="eval-diff-demo", help="Output directory for demo artifacts.")
    p_demo.set_defaults(func=_cmd_demo)

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args_list = list(sys.argv[1:] if argv is None else argv)
    if args_list and args_list[0] in PAID_COMMANDS:
        print("'%s' (%s) is part of the paid EvalDiff edition: https://meitzcraft7.gumroad.com/l/sazloi"
              % (args_list[0], PAID_COMMANDS[args_list[0]]), file=sys.stderr)
        return 2
    for arg in args_list[1:]:
        opt = arg.split("=", 1)[0]
        if opt in PAID_OPTIONS:
            print("'%s' (%s) is part of the paid EvalDiff edition: https://meitzcraft7.gumroad.com/l/sazloi"
                  % (opt, PAID_OPTIONS[opt]), file=sys.stderr)
            return 2
    parser = build_parser()
    try:
        args = parser.parse_args(args_list)
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else 2
        return code

    try:
        return int(args.func(args))
    except (EvalDiffInputError, EvalDiffConfigError) as exc:
        print(_terminal_safe(f"eval-diff error: {exc}"), file=sys.stderr)
        return 2
    except RecursionError:
        print("eval-diff error: input is nested too deeply to parse", file=sys.stderr)
        return 2
    except OSError as exc:
        target = getattr(exc, "filename", None)
        where = f" ({target})" if target else ""
        print(_terminal_safe(f"eval-diff error: file system error{where}: {exc.strerror or exc}"), file=sys.stderr)
        return 2
    except (ValueError, OverflowError) as exc:
        print(f"eval-diff error: invalid value: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # pragma: no cover - defensive fallback
        print(f"eval-diff unexpected error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

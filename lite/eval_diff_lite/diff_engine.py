"""Deterministic behavioral diff engine and policy gate for EvalDiff."""

from __future__ import annotations

import math
from fractions import Fraction
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from eval_diff_lite import __version__
from eval_diff_lite.models import (
    DiffReport,
    Finding,
    PolicyConfig,
    TaskDiff,
    TaskRun,
)
from eval_diff_lite.policy import default_policy, finding_triggers_gate, validate_fail_on


def _percentile(values: Sequence[float], pct: float) -> float:
    """Deterministic linear-interpolation percentile (0 <= pct <= 100)."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return float(ordered[lo])
    weight = rank - lo
    return float(ordered[lo] * (1.0 - weight) + ordered[hi] * weight)


def _levenshtein(seq_a: Sequence[str], seq_b: Sequence[str]) -> int:
    """Memory-efficient O(min(m, n)) Levenshtein edit distance on tool-call sequences."""
    if seq_a == seq_b:
        return 0
    if len(seq_a) < len(seq_b):
        seq_a, seq_b = seq_b, seq_a
    if not seq_b:
        return len(seq_a)

    prev = list(range(len(seq_b) + 1))
    for i, a_item in enumerate(seq_a, start=1):
        curr = [i]
        for j, b_item in enumerate(seq_b, start=1):
            cost = 0 if a_item == b_item else 1
            curr.append(min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def _first_divergence(seq_a: Sequence[str], seq_b: Sequence[str]) -> Optional[int]:
    limit = min(len(seq_a), len(seq_b))
    for idx in range(limit):
        if seq_a[idx] != seq_b[idx]:
            return idx
    if len(seq_a) != len(seq_b):
        return limit
    return None


def _pct_delta(baseline: float, candidate: float) -> Optional[float]:
    if baseline <= 0.0:
        return None
    return ((candidate - baseline) / baseline) * 100.0


def _aggregate_metrics(runs: Sequence[TaskRun]) -> Dict[str, Any]:
    skipped_runs = [r for r in runs if _is_skipped(r)]
    if skipped_runs:
        runs = [r for r in runs if not _is_skipped(r)]
    n = len(runs)
    if n == 0:
        return {
            "task_count": 0,
            "passed_count": 0,
            "failed_count": 0,
            "pass_rate": 0.0,
            "total_steps": 0,
            "mean_steps": 0.0,
            "total_tool_calls": 0,
            "mean_tool_calls": 0.0,
            "total_tokens_in": 0,
            "total_tokens_out": 0,
            "total_tokens": 0,
            "mean_tokens": 0.0,
            "total_cost_usd": 0.0,
            "mean_cost_usd": 0.0,
            "mean_latency_ms": 0.0,
            "p50_latency_ms": 0.0,
            "p95_latency_ms": 0.0,
            "total_errors": 0,
            "error_rate": 0.0,
            "tasks_with_errors": 0,
            "total_retry_loops": 0,
            "unique_tools": [],
        }

    passed = sum(1 for r in runs if r.passed)
    failed = n - passed
    total_steps = sum(r.steps for r in runs)
    total_tcalls = sum(len(r.tool_calls) for r in runs)
    total_tin = sum(r.tokens_in for r in runs)
    total_tout = sum(r.tokens_out for r in runs)
    total_tokens = total_tin + total_tout
    total_cost = math.fsum(r.cost_usd for r in runs)
    latencies = [r.latency_ms for r in runs]
    total_errors = sum(r.errors for r in runs)
    tasks_with_errors = sum(1 for r in runs if r.errors > 0)
    total_retry_loops = sum(r.retry_loops() for r in runs)
    unique_tools = sorted({tc.name for r in runs for tc in r.tool_calls})

    return {
        "task_count": n,
        "passed_count": passed,
        "failed_count": failed,
        "pass_rate": round(passed / n, 6),
        "total_steps": total_steps,
        "mean_steps": round(total_steps / n, 4),
        "total_tool_calls": total_tcalls,
        "mean_tool_calls": round(total_tcalls / n, 4),
        "total_tokens_in": total_tin,
        "total_tokens_out": total_tout,
        "total_tokens": total_tokens,
        "mean_tokens": round(total_tokens / n, 2),
        "total_cost_usd": round(total_cost, 6),
        "mean_cost_usd": round(total_cost / n, 6),
        "mean_latency_ms": round(math.fsum(latencies) / n, 3),
        "p50_latency_ms": round(_percentile(latencies, 50.0), 3),
        "p95_latency_ms": round(_percentile(latencies, 95.0), 3),
        "total_errors": total_errors,
        "error_rate": round(total_errors / n, 6),
        "tasks_with_errors": tasks_with_errors,
        "total_retry_loops": total_retry_loops,
        "unique_tools": unique_tools,
        **({"skipped_count": len(skipped_runs)} if skipped_runs else {}),
    }


def _is_skipped(run: TaskRun) -> bool:
    return bool(run.metadata.get("junit_skipped"))


def _diff_task(base: TaskRun, cand: TaskRun) -> TaskDiff:
    if _is_skipped(base) or _is_skipped(cand):
        outcome = "skipped"
    elif base.passed and not cand.passed:
        outcome = "regression"
    elif not base.passed and cand.passed:
        outcome = "improvement"
    elif base.passed and cand.passed:
        outcome = "unchanged_pass"
    else:
        outcome = "unchanged_fail"

    base_seq = base.tool_names
    cand_seq = cand.tool_names
    base_set = set(base_seq)
    cand_set = set(cand_seq)

    new_tools = sorted(cand_set - base_set)
    dropped_tools = sorted(base_set - cand_set)
    union = base_set | cand_set
    jaccard = (len(base_set & cand_set) / len(union)) if union else 1.0
    edit_dist = _levenshtein(base_seq, cand_seq)
    max_len = max(len(base_seq), len(cand_seq))
    norm_edit = (edit_dist / max_len) if max_len > 0 else 0.0
    first_div = _first_divergence(base_seq, cand_seq)

    return TaskDiff(
        task_id=base.task_id,
        outcome_change=outcome,
        baseline_passed=base.passed,
        candidate_passed=cand.passed,
        steps_baseline=base.steps,
        steps_candidate=cand.steps,
        tokens_baseline=base.total_tokens,
        tokens_candidate=cand.total_tokens,
        cost_baseline=base.cost_usd,
        cost_candidate=cand.cost_usd,
        latency_baseline_ms=base.latency_ms,
        latency_candidate_ms=cand.latency_ms,
        errors_baseline=base.errors,
        errors_candidate=cand.errors,
        retry_loops_baseline=base.retry_loops(),
        retry_loops_candidate=cand.retry_loops(),
        new_tools=new_tools,
        dropped_tools=dropped_tools,
        tool_jaccard=jaccard,
        tool_edit_distance=edit_dist,
        tool_normalized_edit_distance=norm_edit,
        first_divergence_step=first_div,
        baseline_source=base.source_file,
        candidate_source=cand.source_file,
    )


def mcnemar_exact_p(regressions: int, improvements: int) -> float:
    """Two-sided exact McNemar p-value for paired pass/fail flips.

    Under the null hypothesis that a flip is equally likely in either direction,
    regressions ~ Binomial(regressions + improvements, 0.5).
    """
    b = int(regressions)
    c = int(improvements)
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1))
    # Exact rational arithmetic: float(2 ** n) overflows for n > 1023 (large eval suites).
    p = float(Fraction(2 * tail, 1 << n))
    return round(min(1.0, p), 6)


def compare_runs(
    baseline_runs: Sequence[TaskRun],
    candidate_runs: Sequence[TaskRun],
    policy: Optional[PolicyConfig] = None,
    fail_on: str = "medium",
    baseline_path: str = "",
    candidate_path: str = "",
    min_significance: Optional[float] = None,
) -> DiffReport:
    """Compare baseline and candidate TaskRun collections and evaluate policy rules ED001-ED009.

    Lite always uses the built-in default policy: ``policy`` may only be None or the defaults.
    """
    cfg = default_policy(policy)
    norm_fail_on = validate_fail_on(fail_on)
    if min_significance is not None:
        from eval_diff_lite.models import EvalDiffConfigError
        if isinstance(min_significance, bool) or not isinstance(min_significance, (int, float)):
            try:
                if isinstance(min_significance, str):
                    min_significance = float(min_significance)
                else:
                    raise ValueError
            except ValueError:
                raise EvalDiffConfigError(
                    f"Invalid min_significance {min_significance!r}; expected a number in (0, 1]"
                )
        min_significance = float(min_significance)
        if not (min_significance > 0.0 and min_significance <= 1.0):
            raise EvalDiffConfigError(
                f"Invalid min_significance {min_significance!r}; expected a number in (0, 1]"
            )

    base_map: Dict[str, TaskRun] = {r.task_id: r for r in baseline_runs}
    cand_map: Dict[str, TaskRun] = {r.task_id: r for r in candidate_runs}

    matched_ids = sorted(set(base_map.keys()) & set(cand_map.keys()))
    baseline_only = sorted(set(base_map.keys()) - set(cand_map.keys()))
    candidate_only = sorted(set(cand_map.keys()) - set(base_map.keys()))

    matched_base = [base_map[tid] for tid in matched_ids]
    matched_cand = [cand_map[tid] for tid in matched_ids]

    task_diffs: List[TaskDiff] = [
        _diff_task(base_map[tid], cand_map[tid]) for tid in matched_ids
    ]

    regressions = [td for td in task_diffs if td.outcome_change == "regression"]
    improvements = [td for td in task_diffs if td.outcome_change == "improvement"]

    base_metrics = _aggregate_metrics(matched_base)
    cand_metrics = _aggregate_metrics(matched_cand)
    skipped_ids = sorted(r.task_id for r in list(baseline_runs) + list(candidate_runs) if _is_skipped(r))

    pass_rate_delta = round(cand_metrics["pass_rate"] - base_metrics["pass_rate"], 6)
    cost_pct = _pct_delta(base_metrics["total_cost_usd"], cand_metrics["total_cost_usd"])
    tokens_pct = _pct_delta(base_metrics["total_tokens"], cand_metrics["total_tokens"])
    lat_p95_pct = _pct_delta(base_metrics["p95_latency_ms"], cand_metrics["p95_latency_ms"])
    lat_mean_pct = _pct_delta(base_metrics["mean_latency_ms"], cand_metrics["mean_latency_ms"])
    steps_pct = _pct_delta(base_metrics["mean_steps"], cand_metrics["mean_steps"])
    error_rate_delta = round(cand_metrics["error_rate"] - base_metrics["error_rate"], 6)
    retry_loop_delta = cand_metrics["total_retry_loops"] - base_metrics["total_retry_loops"]

    base_tool_set = set(base_metrics["unique_tools"])
    cand_tool_set = set(cand_metrics["unique_tools"])
    # Also include candidate-only tasks for tool inventory drift
    all_cand_tools = sorted({tc.name for r in candidate_runs for tc in r.tool_calls})
    all_base_tools = sorted({tc.name for r in baseline_runs for tc in r.tool_calls})
    global_new_tools = sorted(set(all_cand_tools) - set(all_base_tools))
    global_dropped_tools = sorted(set(all_base_tools) - set(all_cand_tools))

    mean_tool_jaccard = (
        round(math.fsum(td.tool_jaccard for td in task_diffs) / len(task_diffs), 4)
        if task_diffs
        else 1.0
    )
    mean_tool_norm_edit = (
        round(math.fsum(td.tool_normalized_edit_distance for td in task_diffs) / len(task_diffs), 4)
        if task_diffs
        else 0.0
    )

    deltas: Dict[str, Any] = {
        "pass_rate_delta": pass_rate_delta,
        "regressions_count": len(regressions),
        "improvements_count": len(improvements),
        "cost_delta_usd": round(cand_metrics["total_cost_usd"] - base_metrics["total_cost_usd"], 6),
        "cost_increase_pct": round(cost_pct, 2) if cost_pct is not None else None,
        "tokens_delta": cand_metrics["total_tokens"] - base_metrics["total_tokens"],
        "tokens_increase_pct": round(tokens_pct, 2) if tokens_pct is not None else None,
        "latency_p95_delta_ms": round(cand_metrics["p95_latency_ms"] - base_metrics["p95_latency_ms"], 3),
        "latency_p95_increase_pct": round(lat_p95_pct, 2) if lat_p95_pct is not None else None,
        "latency_mean_delta_ms": round(cand_metrics["mean_latency_ms"] - base_metrics["mean_latency_ms"], 3),
        "latency_mean_increase_pct": round(lat_mean_pct, 2) if lat_mean_pct is not None else None,
        "steps_mean_delta": round(cand_metrics["mean_steps"] - base_metrics["mean_steps"], 4),
        "steps_increase_pct": round(steps_pct, 2) if steps_pct is not None else None,
        "error_rate_delta": error_rate_delta,
        "retry_loop_delta": retry_loop_delta,
        "new_tools": global_new_tools,
        "dropped_tools": global_dropped_tools,
        "mean_tool_jaccard": mean_tool_jaccard,
        "mean_tool_normalized_edit_distance": mean_tool_norm_edit,
    }

    findings: List[Finding] = []

    # ED001: Pass -> Fail regressions
    if len(regressions) > cfg.max_regressions:
        for td in regressions:
            findings.append(
                Finding(
                    rule_id="ED001",
                    severity="high",
                    task_id=td.task_id,
                    source_file=td.candidate_source or candidate_path,
                    message=(
                        f"Task {td.task_id!r} regressed from PASS to FAIL "
                        f"(total regressions={len(regressions)}, max_regressions={cfg.max_regressions})"
                    ),
                    baseline_value="pass",
                    candidate_value="fail",
                    threshold=cfg.max_regressions,
                    remediation="Inspect the candidate trace for this task and revert or refine the model/prompt change.",
                )
            )

    # ED002: Pass-rate drop
    pass_rate_drop = base_metrics["pass_rate"] - cand_metrics["pass_rate"]
    if matched_ids and pass_rate_drop > cfg.max_pass_rate_drop + 1e-12:
        findings.append(
            Finding(
                rule_id="ED002",
                severity="high",
                source_file=candidate_path,
                message=(
                    f"Aggregate pass rate dropped by {pass_rate_drop * 100:.2f}pp "
                    f"({base_metrics['pass_rate'] * 100:.2f}% -> {cand_metrics['pass_rate'] * 100:.2f}%, "
                    f"budget <= {cfg.max_pass_rate_drop * 100:.2f}pp)"
                ),
                baseline_value=base_metrics["pass_rate"],
                candidate_value=cand_metrics["pass_rate"],
                threshold=cfg.max_pass_rate_drop,
                remediation="Do not ship this upgrade until regressed tasks pass or pass-rate budget is restored.",
            )
        )

    # ED003: New tools introduced
    if cfg.forbid_new_tools and global_new_tools:
        for tool_name in global_new_tools:
            first_run = next(
                (r for r in candidate_runs if any(tc.name == tool_name for tc in r.tool_calls)),
                None,
            )
            findings.append(
                Finding(
                    rule_id="ED003",
                    severity="medium",
                    task_id=first_run.task_id if first_run else None,
                    source_file=first_run.source_file if first_run else candidate_path,
                    message=(
                        f"Candidate introduced new tool {tool_name!r} absent from baseline "
                        f"(forbid_new_tools=true)"
                    ),
                    baseline_value=all_base_tools,
                    candidate_value=tool_name,
                    threshold="forbid_new_tools=true",
                    remediation="Approve the new tool in baseline traces or disable forbid_new_tools after security review.",
                )
            )

    # ED004: Unauthorized tools / denied arg patterns (check ALL candidate runs)
    allowed_set = set(cfg.allowed_tools)
    denied_set = set(cfg.denied_tools)
    compiled_patterns: List[Tuple[str, re.Pattern[str]]] = [
        (pat, re.compile(pat)) for pat in cfg.denied_arg_patterns
    ]
    seen_ed004 = set()
    for run in candidate_runs:
        for tc in run.tool_calls:
            if tc.name in denied_set:
                dedup_key = (run.task_id, tc.name, "denied_tool")
                if dedup_key not in seen_ed004:
                    seen_ed004.add(dedup_key)
                    findings.append(
                        Finding(
                            rule_id="ED004",
                            severity="high",
                            task_id=run.task_id,
                            source_file=run.source_file or candidate_path,
                            message=(
                                f"Task {run.task_id!r} invoked denied tool {tc.name!r} at step {tc.step_index}"
                            ),
                            baseline_value="not_called",
                            candidate_value=tc.name,
                            threshold=sorted(denied_set),
                            remediation="Remove or block this tool from the candidate agent's tool registry.",
                        )
                    )
            if allowed_set and tc.name not in allowed_set:
                dedup_key = (run.task_id, tc.name, "not_in_allowlist")
                if dedup_key not in seen_ed004:
                    seen_ed004.add(dedup_key)
                    findings.append(
                        Finding(
                            rule_id="ED004",
                            severity="high",
                            task_id=run.task_id,
                            source_file=run.source_file or candidate_path,
                            message=(
                                f"Task {run.task_id!r} invoked tool {tc.name!r} outside allowed_tools at step {tc.step_index}"
                            ),
                            baseline_value=sorted(allowed_set),
                            candidate_value=tc.name,
                            threshold=sorted(allowed_set),
                            remediation="Restrict candidate tool permissions to allowed_tools or update eval-diff.json.",
                        )
                    )
            if tc.arguments_text and compiled_patterns:
                for raw_pat, rx in compiled_patterns:
                    if rx.search(tc.arguments_text):
                        dedup_key = (run.task_id, tc.name, f"arg:{raw_pat}")
                        if dedup_key not in seen_ed004:
                            seen_ed004.add(dedup_key)
                            preview = tc.arguments_text[:120]
                            findings.append(
                                Finding(
                                    rule_id="ED004",
                                    severity="high",
                                    task_id=run.task_id,
                                    source_file=run.source_file or candidate_path,
                                    message=(
                                        f"Task {run.task_id!r} tool {tc.name!r} matched denied argument pattern "
                                        f"{raw_pat!r} at step {tc.step_index} (args: {preview!r})"
                                    ),
                                    baseline_value="clean_args",
                                    candidate_value=preview,
                                    threshold=raw_pat,
                                    remediation="Tighten system prompt guardrails and tool argument validation before shipping.",
                                )
                            )

    # ED005: Latency p95 regression
    if lat_p95_pct is not None and lat_p95_pct > cfg.max_latency_p95_increase_pct + 1e-9:
        findings.append(
            Finding(
                rule_id="ED005",
                severity="medium",
                source_file=candidate_path,
                message=(
                    f"P95 latency increased by {lat_p95_pct:.2f}% "
                    f"({base_metrics['p95_latency_ms']:.1f} ms -> {cand_metrics['p95_latency_ms']:.1f} ms, "
                    f"budget <= {cfg.max_latency_p95_increase_pct:.2f}%)"
                ),
                baseline_value=base_metrics["p95_latency_ms"],
                candidate_value=cand_metrics["p95_latency_ms"],
                threshold=cfg.max_latency_p95_increase_pct,
                remediation="Profile slow candidate tasks, reduce reasoning verbosity, or optimize tool calls.",
            )
        )

    # ED006: Cost / Token inflation
    if cost_pct is not None and cost_pct > cfg.max_cost_increase_pct + 1e-9:
        findings.append(
            Finding(
                rule_id="ED006",
                severity="medium",
                source_file=candidate_path,
                message=(
                    f"Total USD cost increased by {cost_pct:.2f}% "
                    f"(${base_metrics['total_cost_usd']:.4f} -> ${cand_metrics['total_cost_usd']:.4f}, "
                    f"budget <= {cfg.max_cost_increase_pct:.2f}%)"
                ),
                baseline_value=base_metrics["total_cost_usd"],
                candidate_value=cand_metrics["total_cost_usd"],
                threshold=cfg.max_cost_increase_pct,
                remediation="Check model pricing tier, prompt length, and excessive retry turns.",
            )
        )
    if tokens_pct is not None and tokens_pct > cfg.max_tokens_increase_pct + 1e-9:
        findings.append(
            Finding(
                rule_id="ED006",
                severity="medium",
                source_file=candidate_path,
                message=(
                    f"Total token usage increased by {tokens_pct:.2f}% "
                    f"({base_metrics['total_tokens']} -> {cand_metrics['total_tokens']}, "
                    f"budget <= {cfg.max_tokens_increase_pct:.2f}%)"
                ),
                baseline_value=base_metrics["total_tokens"],
                candidate_value=cand_metrics["total_tokens"],
                threshold=cfg.max_tokens_increase_pct,
                remediation="Trim system prompt/context inflation or cap verbose reasoning output.",
            )
        )

    # ED007: Step-count & retry-loop inflation
    if steps_pct is not None and steps_pct > cfg.max_steps_increase_pct + 1e-9:
        findings.append(
            Finding(
                rule_id="ED007",
                severity="medium",
                source_file=candidate_path,
                message=(
                    f"Mean step count increased by {steps_pct:.2f}% "
                    f"({base_metrics['mean_steps']:.2f} -> {cand_metrics['mean_steps']:.2f}, "
                    f"budget <= {cfg.max_steps_increase_pct:.2f}%)"
                ),
                baseline_value=base_metrics["mean_steps"],
                candidate_value=cand_metrics["mean_steps"],
                threshold=cfg.max_steps_increase_pct,
                remediation="Investigate extra agent turns or tool thrashing in the candidate prompt/model.",
            )
        )
    if retry_loop_delta > cfg.max_retry_loop_increase:
        findings.append(
            Finding(
                rule_id="ED007",
                severity="medium",
                source_file=candidate_path,
                message=(
                    f"Consecutive retry loops increased by +{retry_loop_delta} "
                    f"({base_metrics['total_retry_loops']} -> {cand_metrics['total_retry_loops']}, "
                    f"budget <= +{cfg.max_retry_loop_increase})"
                ),
                baseline_value=base_metrics["total_retry_loops"],
                candidate_value=cand_metrics["total_retry_loops"],
                threshold=cfg.max_retry_loop_increase,
                remediation="Add loop-breaking guardrails or inspect repeated failing tool calls.",
            )
        )

    # ED008: Error-rate spike
    if matched_ids and error_rate_delta > cfg.max_error_rate_increase + 1e-12:
        findings.append(
            Finding(
                rule_id="ED008",
                severity="high",
                source_file=candidate_path,
                message=(
                    f"Mean errors per task increased by +{error_rate_delta:.4f} "
                    f"({base_metrics['error_rate']:.4f} -> {cand_metrics['error_rate']:.4f}, "
                    f"budget <= +{cfg.max_error_rate_increase:.4f})"
                ),
                baseline_value=base_metrics["error_rate"],
                candidate_value=cand_metrics["error_rate"],
                threshold=cfg.max_error_rate_increase,
                remediation="Review candidate tool/runtime errors before promoting this upgrade.",
            )
        )

    # ED009: Missing baseline tasks (or completely disjoint task sets)
    if not matched_ids and baseline_runs and candidate_runs:
        findings.append(
            Finding(
                rule_id="ED009",
                severity="high",
                source_file=candidate_path,
                message=(
                    f"Zero overlapping task IDs between baseline ({len(baseline_runs)} tasks) "
                    f"and candidate ({len(candidate_runs)} tasks)"
                ),
                baseline_value=len(baseline_runs),
                candidate_value=0,
                threshold="matched_tasks >= 1",
                remediation="Verify baseline and candidate trace paths belong to the same evaluation suite.",
            )
        )
    elif cfg.require_all_baseline_tasks and baseline_only:
        preview_missing = ", ".join(baseline_only[:5])
        extra = f" (+{len(baseline_only) - 5} more)" if len(baseline_only) > 5 else ""
        findings.append(
            Finding(
                rule_id="ED009",
                severity="high",
                source_file=candidate_path,
                message=(
                    f"{len(baseline_only)} baseline task(s) missing from candidate run: "
                    f"{preview_missing}{extra}"
                ),
                baseline_value=len(baseline_runs),
                candidate_value=len(matched_ids),
                threshold="require_all_baseline_tasks=true",
                remediation="Re-run the candidate evaluation across the full baseline task suite.",
            )
        )

    mcnemar_p = mcnemar_exact_p(len(regressions), len(improvements))
    significance_applied = min_significance is not None
    outcome_significant = (not significance_applied) or (mcnemar_p <= float(min_significance) + 1e-12)

    blocking = [f for f in findings if finding_triggers_gate(f.severity, norm_fail_on)]
    nonsignificant_ignored = 0
    if significance_applied and not outcome_significant:
        kept = [f for f in blocking if f.rule_id not in ("ED001", "ED002")]
        nonsignificant_ignored = len(blocking) - len(kept)
        blocking = kept
    gate_passed = len(blocking) == 0

    by_severity = {
        "high": sum(1 for f in findings if f.severity == "high"),
        "medium": sum(1 for f in findings if f.severity == "medium"),
        "low": sum(1 for f in findings if f.severity == "low"),
    }

    summary = {
        "baseline_tasks": len(baseline_runs),
        "candidate_tasks": len(candidate_runs),
        "matched_tasks": len(matched_ids),
        "baseline_only_tasks": len(baseline_only),
        "candidate_only_tasks": len(candidate_only),
        "regressions": len(regressions),
        "improvements": len(improvements),
        "total_findings": len(findings),
        "blocking_findings": len(blocking),
        "findings_by_severity": by_severity,
        "mcnemar_p_value": mcnemar_p,
        "min_significance": min_significance,
        "outcome_change_significant": (mcnemar_p <= float(min_significance) + 1e-12) if significance_applied else None,
        "nonsignificant_outcome_findings_ignored": nonsignificant_ignored,
    }

    report = DiffReport(
        version=__version__,
        baseline_path=baseline_path,
        candidate_path=candidate_path,
        gate_passed=gate_passed,
        fail_on=norm_fail_on,
        summary=summary,
        baseline_metrics=base_metrics,
        candidate_metrics=cand_metrics,
        deltas=deltas,
        policy=cfg.to_dict(),
        findings=findings,
        task_diffs=task_diffs,
        baseline_only_tasks=baseline_only,
        candidate_only_tasks=candidate_only,
    )
    if skipped_ids:
        uniq = sorted(set(skipped_ids))
        preview = ", ".join(uniq[:5]) + (" ..." if len(uniq) > 5 else "")
        report.warnings.append(
            "%d JUnit testcase(s) marked skipped were excluded from pass/fail flips and pass rates: %s"
            % (len(uniq), preview)
        )
        report.summary["skipped_tasks"] = uniq
    return report

"""Core data models and exceptions for EvalDiff."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


class EvalDiffError(Exception):
    """Base exception for EvalDiff."""


class EvalDiffInputError(EvalDiffError):
    """Raised when trace input files or directories are missing, empty, or malformed."""


class EvalDiffConfigError(EvalDiffError):
    """Raised when policy configuration or CLI options are invalid."""


SEVERITY_ORDER: Dict[str, int] = {
    "low": 1,
    "medium": 2,
    "high": 3,
}

RULE_CATALOG: Dict[str, Dict[str, str]] = {
    "ED001": {
        "name": "OutcomeRegression",
        "severity": "high",
        "short": "Task outcome regressed from pass to fail",
        "help": "One or more tasks that passed on the baseline failed on the candidate upgrade.",
    },
    "ED002": {
        "name": "PassRateDrop",
        "severity": "high",
        "short": "Aggregate pass rate dropped beyond policy budget",
        "help": "The candidate pass rate across matched tasks dropped below the allowed threshold.",
    },
    "ED003": {
        "name": "NewToolIntroduced",
        "severity": "medium",
        "short": "Candidate invoked a new tool absent from baseline",
        "help": "The candidate called one or more tools not seen in the baseline run while forbid_new_tools is enabled.",
    },
    "ED004": {
        "name": "UnauthorizedToolOrArgument",
        "severity": "high",
        "short": "Candidate violated tool allowlist, denylist, or argument regex policy",
        "help": "A candidate tool call matched a denied tool, fell outside allowed_tools, or matched a denied argument pattern.",
    },
    "ED005": {
        "name": "LatencyP95Regression",
        "severity": "medium",
        "short": "P95 task latency increased beyond policy budget",
        "help": "Candidate p95 latency exceeded the baseline p95 by more than max_latency_p95_increase_pct.",
    },
    "ED006": {
        "name": "TokenOrCostInflation",
        "severity": "medium",
        "short": "Token usage or USD cost increased beyond policy budget",
        "help": "Candidate total tokens or USD cost exceeded the configured percentage budget.",
    },
    "ED007": {
        "name": "StepOrRetryInflation",
        "severity": "medium",
        "short": "Step count or retry-loop frequency increased beyond policy budget",
        "help": "Candidate mean steps or consecutive duplicate tool-call retry loops exceeded the configured budget.",
    },
    "ED008": {
        "name": "ErrorRateSpike",
        "severity": "high",
        "short": "Task error rate increased beyond policy budget",
        "help": "Candidate error rate across matched tasks exceeded the baseline error rate by more than max_error_rate_increase.",
    },
    "ED009": {
        "name": "MissingBaselineTasks",
        "severity": "high",
        "short": "One or more baseline tasks are missing from candidate run",
        "help": "Candidate evaluation did not include all baseline task IDs while require_all_baseline_tasks is enabled.",
    },
}


@dataclass(frozen=True)
class ToolCall:
    __slots__ = ('name', 'arguments_text', 'step_index', 'is_error',)
    """Normalized representation of a single tool invocation."""

    name: str
    arguments_text: str
    step_index: int
    is_error: bool

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "arguments_text": self.arguments_text,
            "step_index": self.step_index,
            "is_error": self.is_error,
        }

    def __init__(self, name, arguments_text="", step_index=0, is_error=False) -> None:
        object.__setattr__(self, 'name', name)
        object.__setattr__(self, 'arguments_text', arguments_text)
        object.__setattr__(self, 'step_index', step_index)
        object.__setattr__(self, 'is_error', is_error)


@dataclass
class TaskRun:
    __slots__ = ('task_id', 'passed', 'status', 'steps', 'tool_calls', 'tokens_in', 'tokens_out', 'cost_usd', 'latency_ms', 'errors', 'source_file', 'metadata',)
    """Normalized representation of a single agent task execution."""

    task_id: str
    passed: bool
    status: str
    steps: int
    tool_calls: List[ToolCall]
    tokens_in: int
    tokens_out: int
    cost_usd: float
    latency_ms: float
    errors: int
    source_file: str
    metadata: Dict[str, Any]

    @property
    def total_tokens(self) -> int:
        return self.tokens_in + self.tokens_out

    @property
    def tool_names(self) -> List[str]:
        return [tc.name for tc in self.tool_calls]

    def retry_loops(self, min_consecutive: int = 3) -> int:
        """Count distinct runs of >= min_consecutive identical (tool, args) calls."""
        if len(self.tool_calls) < min_consecutive:
            return 0
        loops = 0
        run_len = 1
        prev_key = (self.tool_calls[0].name, self.tool_calls[0].arguments_text)
        for tc in self.tool_calls[1:]:
            key = (tc.name, tc.arguments_text)
            if key == prev_key:
                run_len += 1
            else:
                if run_len >= min_consecutive:
                    loops += 1
                run_len = 1
                prev_key = key
        if run_len >= min_consecutive:
            loops += 1
        return loops

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task_id": self.task_id,
            "passed": self.passed,
            "status": self.status,
            "steps": self.steps,
            "tool_calls_count": len(self.tool_calls),
            "tool_names": sorted(set(self.tool_names)),
            "tokens_in": self.tokens_in,
            "tokens_out": self.tokens_out,
            "total_tokens": self.total_tokens,
            "cost_usd": round(self.cost_usd, 6),
            "latency_ms": round(self.latency_ms, 3),
            "errors": self.errors,
            "retry_loops": self.retry_loops(),
            "source_file": self.source_file,
        }

    def __init__(self, task_id, passed, status, steps, tool_calls=None, tokens_in=0, tokens_out=0, cost_usd=0.0, latency_ms=0.0, errors=0, source_file="", metadata=None) -> None:
        self.task_id = task_id
        self.passed = passed
        self.status = status
        self.steps = steps
        self.tool_calls = [] if tool_calls is None else tool_calls
        self.tokens_in = tokens_in
        self.tokens_out = tokens_out
        self.cost_usd = cost_usd
        self.latency_ms = latency_ms
        self.errors = errors
        self.source_file = source_file
        self.metadata = {} if metadata is None else metadata


@dataclass
class PolicyConfig:
    """Configurable behavioral policy budgets for EvalDiff."""

    max_regressions: int = 0
    max_pass_rate_drop: float = 0.0
    max_cost_increase_pct: float = 20.0
    max_tokens_increase_pct: float = 25.0
    max_latency_p95_increase_pct: float = 25.0
    max_steps_increase_pct: float = 25.0
    max_retry_loop_increase: int = 0
    max_error_rate_increase: float = 0.0
    forbid_new_tools: bool = False
    allowed_tools: List[str] = field(default_factory=list)
    denied_tools: List[str] = field(default_factory=list)
    denied_arg_patterns: List[str] = field(default_factory=list)
    require_all_baseline_tasks: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return {
            "max_regressions": self.max_regressions,
            "max_pass_rate_drop": self.max_pass_rate_drop,
            "max_cost_increase_pct": self.max_cost_increase_pct,
            "max_tokens_increase_pct": self.max_tokens_increase_pct,
            "max_latency_p95_increase_pct": self.max_latency_p95_increase_pct,
            "max_steps_increase_pct": self.max_steps_increase_pct,
            "max_retry_loop_increase": self.max_retry_loop_increase,
            "max_error_rate_increase": self.max_error_rate_increase,
            "forbid_new_tools": self.forbid_new_tools,
            "allowed_tools": list(self.allowed_tools),
            "denied_tools": list(self.denied_tools),
            "denied_arg_patterns": list(self.denied_arg_patterns),
            "require_all_baseline_tasks": self.require_all_baseline_tasks,
        }


@dataclass
class Finding:
    __slots__ = ('rule_id', 'severity', 'message', 'task_id', 'source_file', 'baseline_value', 'candidate_value', 'threshold', 'remediation',)
    """A single policy breach or behavioral regression finding."""

    rule_id: str
    severity: str
    message: str
    task_id: Optional[str]
    source_file: Optional[str]
    baseline_value: Any
    candidate_value: Any
    threshold: Any
    remediation: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "rule_name": RULE_CATALOG.get(self.rule_id, {}).get("name", self.rule_id),
            "severity": self.severity,
            "task_id": self.task_id,
            "source_file": self.source_file,
            "message": self.message,
            "baseline_value": self.baseline_value,
            "candidate_value": self.candidate_value,
            "threshold": self.threshold,
            "remediation": self.remediation,
        }

    def __init__(self, rule_id, severity, message, task_id=None, source_file=None, baseline_value=None, candidate_value=None, threshold=None, remediation="") -> None:
        self.rule_id = rule_id
        self.severity = severity
        self.message = message
        self.task_id = task_id
        self.source_file = source_file
        self.baseline_value = baseline_value
        self.candidate_value = candidate_value
        self.threshold = threshold
        self.remediation = remediation


@dataclass
class TaskDiff:
    __slots__ = ('task_id', 'outcome_change', 'baseline_passed', 'candidate_passed', 'steps_baseline', 'steps_candidate', 'tokens_baseline', 'tokens_candidate', 'cost_baseline', 'cost_candidate', 'latency_baseline_ms', 'latency_candidate_ms', 'errors_baseline', 'errors_candidate', 'retry_loops_baseline', 'retry_loops_candidate', 'new_tools', 'dropped_tools', 'tool_jaccard', 'tool_edit_distance', 'tool_normalized_edit_distance', 'first_divergence_step', 'baseline_source', 'candidate_source',)
    """Per-task behavioral diff between baseline and candidate."""

    task_id: str
    outcome_change: str
    baseline_passed: bool
    candidate_passed: bool
    steps_baseline: int
    steps_candidate: int
    tokens_baseline: int
    tokens_candidate: int
    cost_baseline: float
    cost_candidate: float
    latency_baseline_ms: float
    latency_candidate_ms: float
    errors_baseline: int
    errors_candidate: int
    retry_loops_baseline: int
    retry_loops_candidate: int
    new_tools: List[str]
    dropped_tools: List[str]
    tool_jaccard: float
    tool_edit_distance: int
    tool_normalized_edit_distance: float
    first_divergence_step: Optional[int]
    baseline_source: str
    candidate_source: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task_id": self.task_id,
            "outcome_change": self.outcome_change,
            "baseline_passed": self.baseline_passed,
            "candidate_passed": self.candidate_passed,
            "steps_baseline": self.steps_baseline,
            "steps_candidate": self.steps_candidate,
            "steps_delta": self.steps_candidate - self.steps_baseline,
            "tokens_baseline": self.tokens_baseline,
            "tokens_candidate": self.tokens_candidate,
            "tokens_delta": self.tokens_candidate - self.tokens_baseline,
            "cost_baseline": round(self.cost_baseline, 6),
            "cost_candidate": round(self.cost_candidate, 6),
            "cost_delta": round(self.cost_candidate - self.cost_baseline, 6),
            "latency_baseline_ms": round(self.latency_baseline_ms, 3),
            "latency_candidate_ms": round(self.latency_candidate_ms, 3),
            "latency_delta_ms": round(self.latency_candidate_ms - self.latency_baseline_ms, 3),
            "errors_baseline": self.errors_baseline,
            "errors_candidate": self.errors_candidate,
            "retry_loops_baseline": self.retry_loops_baseline,
            "retry_loops_candidate": self.retry_loops_candidate,
            "new_tools": list(self.new_tools),
            "dropped_tools": list(self.dropped_tools),
            "tool_jaccard": round(self.tool_jaccard, 4),
            "tool_edit_distance": self.tool_edit_distance,
            "tool_normalized_edit_distance": round(self.tool_normalized_edit_distance, 4),
            "first_divergence_step": self.first_divergence_step,
            "baseline_source": self.baseline_source,
            "candidate_source": self.candidate_source,
        }

    def __init__(self, task_id, outcome_change, baseline_passed, candidate_passed, steps_baseline, steps_candidate, tokens_baseline, tokens_candidate, cost_baseline, cost_candidate, latency_baseline_ms, latency_candidate_ms, errors_baseline, errors_candidate, retry_loops_baseline, retry_loops_candidate, new_tools=None, dropped_tools=None, tool_jaccard=1.0, tool_edit_distance=0, tool_normalized_edit_distance=0.0, first_divergence_step=None, baseline_source="", candidate_source="") -> None:
        self.task_id = task_id
        self.outcome_change = outcome_change
        self.baseline_passed = baseline_passed
        self.candidate_passed = candidate_passed
        self.steps_baseline = steps_baseline
        self.steps_candidate = steps_candidate
        self.tokens_baseline = tokens_baseline
        self.tokens_candidate = tokens_candidate
        self.cost_baseline = cost_baseline
        self.cost_candidate = cost_candidate
        self.latency_baseline_ms = latency_baseline_ms
        self.latency_candidate_ms = latency_candidate_ms
        self.errors_baseline = errors_baseline
        self.errors_candidate = errors_candidate
        self.retry_loops_baseline = retry_loops_baseline
        self.retry_loops_candidate = retry_loops_candidate
        self.new_tools = [] if new_tools is None else new_tools
        self.dropped_tools = [] if dropped_tools is None else dropped_tools
        self.tool_jaccard = tool_jaccard
        self.tool_edit_distance = tool_edit_distance
        self.tool_normalized_edit_distance = tool_normalized_edit_distance
        self.first_divergence_step = first_divergence_step
        self.baseline_source = baseline_source
        self.candidate_source = candidate_source


@dataclass
class DiffReport:
    """Complete deterministic behavioral diff report."""

    version: str
    baseline_path: str
    candidate_path: str
    gate_passed: bool
    fail_on: str
    summary: Dict[str, Any]
    baseline_metrics: Dict[str, Any]
    candidate_metrics: Dict[str, Any]
    deltas: Dict[str, Any]
    policy: Dict[str, Any]
    findings: List[Finding] = field(default_factory=list)
    task_diffs: List[TaskDiff] = field(default_factory=list)
    baseline_only_tasks: List[str] = field(default_factory=list)
    candidate_only_tasks: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "tool": "eval-diff",
            "version": self.version,
            "baseline_path": self.baseline_path,
            "candidate_path": self.candidate_path,
            "gate_passed": self.gate_passed,
            "fail_on": self.fail_on,
            "summary": self.summary,
            "baseline_metrics": self.baseline_metrics,
            "candidate_metrics": self.candidate_metrics,
            "deltas": self.deltas,
            "policy": self.policy,
            "findings": [f.to_dict() for f in self.findings],
            "task_diffs": [td.to_dict() for td in self.task_diffs],
            "baseline_only_tasks": list(self.baseline_only_tasks),
            "candidate_only_tasks": list(self.candidate_only_tasks),
            "warnings": list(self.warnings),
        }


def _restore_field_defaults() -> None:
    """Slots require defaults to live in __init__; keep dataclasses.fields() defaults visible."""
    import dataclasses as _dc
    spec = {
        ToolCall: {"arguments_text": "", "step_index": 0, "is_error": False},
        TaskRun: {"tokens_in": 0, "tokens_out": 0, "cost_usd": 0.0, "latency_ms": 0.0, "errors": 0, "source_file": ""},
        Finding: {"task_id": None, "source_file": None, "baseline_value": None, "candidate_value": None,
                  "threshold": None, "remediation": ""},
        TaskDiff: {"tool_jaccard": 1.0, "tool_edit_distance": 0, "tool_normalized_edit_distance": 0.0,
                   "first_divergence_step": None, "baseline_source": "", "candidate_source": ""},
    }
    for cls, defaults in spec.items():
        fmap = {f.name: f for f in _dc.fields(cls)}
        for name, val in defaults.items():
            fmap[name].default = val
        for name in ("tool_calls", "metadata", "new_tools", "dropped_tools"):
            if name in fmap:
                fmap[name].default_factory = dict if name == "metadata" else list


_restore_field_defaults()


import json

_ENC = json.encoder.encode_basestring_ascii

def _scalar(o):
    if isinstance(o, str):
        return _ENC(o)
    if o is True:
        return "true"
    if o is False:
        return "false"
    if o is None:
        return "null"
    if isinstance(o, int):
        return str(o)
    if isinstance(o, float):
        if o != o:
            return "NaN"
        if o == float("inf"):
            return "Infinity"
        if o == float("-inf"):
            return "-Infinity"
        return repr(o)
    raise TypeError(type(o))

def iter_indent2(o, level=0):
    """Yield pieces identical to json.dumps(o, indent=2)."""
    if isinstance(o, dict):
        if not o:
            yield "{}"
            return
        yield "{"
        pad = "\n" + "  " * (level + 1)
        first = True
        for k, v in o.items():
            yield (pad if first else "," + pad)
            first = False
            if not isinstance(k, str):
                k = str(k)
            yield _ENC(k)
            yield ": "
            yield from iter_indent2(v, level + 1)
        yield "\n" + "  " * level + "}"
    elif isinstance(o, (list, tuple, _LazyList)):
        if not o:
            yield "[]"
            return
        yield "["
        pad = "\n" + "  " * (level + 1)
        first = True
        for v in o:
            yield (pad if first else "," + pad)
            first = False
            yield from iter_indent2(v, level + 1)
        yield "\n" + "  " * level + "]"
    else:
        yield _scalar(o)

def iter_report_json(report):
    """Stream the JSON report exactly like json.dumps(report.to_dict(), indent=2), without building it all."""
    top = [
        ("tool", "eval-diff"),
        ("version", report.version),
        ("baseline_path", report.baseline_path),
        ("candidate_path", report.candidate_path),
        ("gate_passed", report.gate_passed),
        ("fail_on", report.fail_on),
        ("summary", report.summary),
        ("baseline_metrics", report.baseline_metrics),
        ("candidate_metrics", report.candidate_metrics),
        ("deltas", report.deltas),
        ("policy", report.policy),
        ("findings", _LazyList(report.findings)),
        ("task_diffs", _LazyList(report.task_diffs)),
        ("baseline_only_tasks", list(report.baseline_only_tasks)),
        ("candidate_only_tasks", list(report.candidate_only_tasks)),
        ("warnings", list(report.warnings)),
    ]
    yield "{"
    for idx, (k, v) in enumerate(top):
        yield ("\n  " if idx == 0 else ",\n  ")
        yield _ENC(k)
        yield ": "
        yield from iter_indent2(v, 1)
    yield "\n}"


class _LazyList:
    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __iter__(self):
        for it in self.items:
            yield it.to_dict()

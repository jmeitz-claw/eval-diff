"""EvalDiff: Deterministic behavioral diff & policy gate for AI agent upgrades."""

from __future__ import annotations

__version__ = "1.0.1"

from eval_diff_lite.models import (
    DiffReport,
    EvalDiffConfigError,
    EvalDiffError,
    EvalDiffInputError,
    Finding,
    PolicyConfig,
    TaskDiff,
    TaskRun,
    ToolCall,
)
from eval_diff_lite.parser import load_traces
from eval_diff_lite.diff_engine import compare_runs

__all__ = [
    "__version__",
    "DiffReport",
    "EvalDiffConfigError",
    "EvalDiffError",
    "EvalDiffInputError",
    "Finding",
    "PolicyConfig",
    "TaskDiff",
    "TaskRun",
    "ToolCall",
    "compare_runs",
    "load_traces",
]

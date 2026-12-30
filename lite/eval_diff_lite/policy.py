"""Built-in policy defaults and gate helpers for EvalDiff Lite.

Custom policy files (--policy) are a paid-edition feature; Lite always uses the built-in defaults.
"""

from __future__ import annotations

import json
import math
import re
from typing import Any, Dict, List

from eval_diff_lite.models import EvalDiffConfigError, PolicyConfig, SEVERITY_ORDER

VALID_FAIL_ON = ("high", "medium", "low", "any")

_KNOWN_KEYS = {
    "max_regressions",
    "max_pass_rate_drop",
    "max_cost_increase_pct",
    "max_tokens_increase_pct",
    "max_latency_p95_increase_pct",
    "max_steps_increase_pct",
    "max_retry_loop_increase",
    "max_error_rate_increase",
    "forbid_new_tools",
    "allowed_tools",
    "denied_tools",
    "denied_arg_patterns",
    "require_all_baseline_tasks",
}


def validate_fail_on(fail_on: str) -> str:
    val = str(fail_on).strip().lower()
    if val not in VALID_FAIL_ON:
        raise EvalDiffConfigError(
            f"Invalid --fail-on value {fail_on!r}; expected one of {', '.join(VALID_FAIL_ON)}"
        )
    return val


def finding_triggers_gate(severity: str, fail_on: str) -> bool:
    if fail_on == "any":
        return True
    sev_rank = SEVERITY_ORDER.get(severity.lower(), 0)
    min_rank = SEVERITY_ORDER.get(fail_on.lower(), 3)
    return sev_rank >= min_rank


def _check_non_negative_int(data: Dict[str, Any], key: str, default: int) -> int:
    if key not in data:
        return default
    val = data[key]
    if isinstance(val, bool) or not isinstance(val, int) or val < 0:
        raise EvalDiffConfigError(f"Policy field {key!r} must be a non-negative integer, got {val!r}")
    return val


def _check_non_negative_float(data: Dict[str, Any], key: str, default: float) -> float:
    if key not in data:
        return default
    val = data[key]
    if isinstance(val, bool) or not isinstance(val, (int, float)) or float(val) < 0.0:
        raise EvalDiffConfigError(f"Policy field {key!r} must be a non-negative number, got {val!r}")
    if not math.isfinite(float(val)):
        raise EvalDiffConfigError(f"Policy field {key!r} must be a finite number, got {val!r}")
    return float(val)


def _check_bool(data: Dict[str, Any], key: str, default: bool) -> bool:
    if key not in data:
        return default
    val = data[key]
    if not isinstance(val, bool):
        raise EvalDiffConfigError(f"Policy field {key!r} must be a boolean, got {val!r}")
    return val


def _check_str_list(data: Dict[str, Any], key: str) -> List[str]:
    if key not in data:
        return []
    val = data[key]
    if not isinstance(val, list) or not all(isinstance(x, str) and x.strip() for x in val):
        raise EvalDiffConfigError(f"Policy field {key!r} must be a list of non-empty strings")
    return [x.strip() for x in val]


def parse_policy_dict(data: Dict[str, Any]) -> PolicyConfig:
    if not isinstance(data, dict):
        raise EvalDiffConfigError("Policy configuration must be a JSON object")

    unknown = sorted(set(data.keys()) - _KNOWN_KEYS)
    if unknown:
        raise EvalDiffConfigError(f"Unknown policy field(s): {', '.join(unknown)}")

    patterns = _check_str_list(data, "denied_arg_patterns")
    for pat in patterns:
        try:
            re.compile(pat)
        except re.error as exc:
            raise EvalDiffConfigError(
                f"Invalid regex in denied_arg_patterns ({pat!r}): {exc}"
            ) from exc

    max_pass_rate_drop = _check_non_negative_float(data, "max_pass_rate_drop", 0.0)
    if max_pass_rate_drop > 1.0:
        raise EvalDiffConfigError(
            f"Policy field 'max_pass_rate_drop' must be between 0.0 and 1.0, got {max_pass_rate_drop}"
        )

    return PolicyConfig(
        max_regressions=_check_non_negative_int(data, "max_regressions", 0),
        max_pass_rate_drop=max_pass_rate_drop,
        max_cost_increase_pct=_check_non_negative_float(data, "max_cost_increase_pct", 20.0),
        max_tokens_increase_pct=_check_non_negative_float(data, "max_tokens_increase_pct", 25.0),
        max_latency_p95_increase_pct=_check_non_negative_float(data, "max_latency_p95_increase_pct", 25.0),
        max_steps_increase_pct=_check_non_negative_float(data, "max_steps_increase_pct", 25.0),
        max_retry_loop_increase=_check_non_negative_int(data, "max_retry_loop_increase", 0),
        max_error_rate_increase=_check_non_negative_float(data, "max_error_rate_increase", 0.0),
        forbid_new_tools=_check_bool(data, "forbid_new_tools", False),
        allowed_tools=_check_str_list(data, "allowed_tools"),
        denied_tools=_check_str_list(data, "denied_tools"),
        denied_arg_patterns=patterns,
        require_all_baseline_tasks=_check_bool(data, "require_all_baseline_tasks", True),
    )






def starter_policy_json() -> str:
    """Return a clean starter eval-diff.json configuration."""
    starter = {
        "max_regressions": 0,
        "max_pass_rate_drop": 0.0,
        "max_cost_increase_pct": 20.0,
        "max_tokens_increase_pct": 25.0,
        "max_latency_p95_increase_pct": 25.0,
        "max_steps_increase_pct": 25.0,
        "max_retry_loop_increase": 0,
        "max_error_rate_increase": 0.0,
        "forbid_new_tools": False,
        "allowed_tools": [],
        "denied_tools": ["rm_rf", "exfiltrate", "drop_table"],
        "denied_arg_patterns": [
            r"rm\s+-rf\s+/",
            r"curl\s+.*\|\s*(?:ba)?sh",
            r"(?:AWS_SECRET_ACCESS_KEY|OPENAI_API_KEY|ANTHROPIC_API_KEY)",
        ],
        "require_all_baseline_tasks": True,
    }
    return json.dumps(starter, indent=2) + "\n"

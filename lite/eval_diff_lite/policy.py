"""Built-in policy defaults and gate helpers for EvalDiff Lite.

Custom policy files (--policy) and custom policy objects are a paid-edition feature.
Lite always evaluates the built-in default policy.
"""

from __future__ import annotations

from typing import Any, Optional

from eval_diff_lite.models import EvalDiffConfigError, PolicyConfig, SEVERITY_ORDER

VALID_FAIL_ON = ("high", "medium", "low", "any")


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


def default_policy(policy: Optional[Any] = None) -> PolicyConfig:
    """Return the built-in default policy.

    ``policy`` may be None or a PolicyConfig equal to the defaults (kept so existing
    callers that pass the defaults keep working). Any other value is rejected, so the
    free edition cannot be pointed at custom thresholds or tool restrictions.
    """
    if policy is None:
        return PolicyConfig()
    if isinstance(policy, PolicyConfig):
        try:
            same = policy.to_dict() == PolicyConfig().to_dict()
        except Exception:
            same = False
        if same:
            return PolicyConfig()
    raise EvalDiffConfigError(
        "EvalDiff Lite always uses the built-in default policy; custom policies are a paid-edition feature"
    )

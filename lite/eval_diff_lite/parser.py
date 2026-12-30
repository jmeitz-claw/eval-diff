"""Flexible, strict trace ingestion for EvalDiff.

Supports:
- Open-SWE-Traces JSON / JSONL (messages + resolved + instance_id)
- TraceReplay / LoopLedger JSON / JSONL (events or steps list, or grouped JSONL events)
- EvalDiff native task-run JSON arrays or {"tasks"|"runs"|"results": [...]}
- Directories containing .json / .jsonl trace files (with symlink containment checks)
"""

from __future__ import annotations

import json
import math
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

from eval_diff_lite.models import EvalDiffInputError, TaskRun, ToolCall

_PASS_STATUSES = {"pass", "passed", "ok", "success", "succeeded", "resolved", "true", "1"}
_FAIL_STATUSES = {"fail", "failed", "error", "errored", "timeout", "timed_out", "unresolved", "false", "0"}
_MANIFEST_NAMES = {"manifest.json"}


class _DuplicateKeyError(ValueError):
    def __init__(self, key: str) -> None:
        super().__init__(key)
        self.key = key


def _no_duplicate_keys(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    obj: Dict[str, Any] = {}
    for k, v in pairs:
        if k in obj:
            raise _DuplicateKeyError(k)
        obj[k] = v
    return obj


def _loads_strict(text: str) -> Any:
    """json.loads that rejects duplicate object keys instead of silently keeping the last."""
    return json.loads(text, object_pairs_hook=_no_duplicate_keys)


def _canonicalize_args(raw: Any) -> str:
    """Deterministically serialize tool arguments so benign key-order/whitespace jitter is ignored."""
    if raw is None:
        return ""
    if isinstance(raw, (dict, list)):
        return json.dumps(raw, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    if isinstance(raw, str):
        stripped = raw.strip()
        if not stripped:
            return ""
        if (stripped.startswith("{") and stripped.endswith("}")) or (
            stripped.startswith("[") and stripped.endswith("]")
        ):
            try:
                parsed = _loads_strict(stripped)
                return json.dumps(parsed, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
            except (ValueError, TypeError):
                return raw
        return raw
    return str(raw)


def _estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return (len(text) + 3) // 4


def _coerce_flag(val: Any, key: str, source_file: str = "") -> bool:
    """Interpret a pass/fail flag. Strings such as "false"/"0"/"no" must not count as True."""
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        if isinstance(val, float) and (math.isnan(val) or math.isinf(val)):
            raise EvalDiffInputError(f"Invalid {key!r} value {val!r} in {source_file}")
        return val != 0
    if isinstance(val, str):
        low = val.strip().lower()
        if low in _PASS_STATUSES:
            return True
        if low in _FAIL_STATUSES or low in {"no", "n"}:
            return False
        raise EvalDiffInputError(f"Unrecognized {key!r} value {val!r} in {source_file}")
    raise EvalDiffInputError(
        f"Invalid {key!r} value of type {type(val).__name__} in {source_file}"
    )


def _coerce_bool_passed(record: Dict[str, Any], source_file: str = "") -> Tuple[bool, str]:
    """Extract (passed, status_label) from a task record."""
    if "passed" in record and record["passed"] is not None:
        passed = _coerce_flag(record["passed"], "passed", source_file)
        status = str(record.get("status") or ("passed" if passed else "failed"))
        return passed, status

    if "resolved" in record and record["resolved"] is not None:
        val = record["resolved"]
        if isinstance(val, bool):
            passed = val
        elif isinstance(val, (int, float)):
            passed = val != 0
        else:
            passed = str(val).strip().lower() in _PASS_STATUSES
        return passed, "resolved" if passed else "unresolved"

    if "success" in record and record["success"] is not None:
        passed = _coerce_flag(record["success"], "success", source_file)
        return passed, "passed" if passed else "failed"

    if "status" in record and record["status"] is not None:
        raw_status = str(record["status"]).strip()
        low = raw_status.lower()
        if low in _PASS_STATUSES:
            return True, raw_status
        if low in _FAIL_STATUSES:
            return False, raw_status
        if low == "skipped" and isinstance(record.get("metadata"), dict) and record["metadata"].get("junit_skipped"):
            return False, "skipped"
        raise EvalDiffInputError(f"Unrecognized task status value: {raw_status!r}")

    # Default when only events/steps are present without explicit outcome:
    # if there are explicit errors, mark failed; otherwise passed.
    return True, "passed"


def _coerce_float(val: Any, default: float = 0.0) -> float:
    if val is None:
        return default
    if isinstance(val, bool):
        return default
    try:
        f = float(val)
        if math.isnan(f) or math.isinf(f):
            return default
        return f
    except (ValueError, TypeError):
        return default


def _coerce_int(val: Any, default: int = 0) -> int:
    if val is None or isinstance(val, bool):
        return default
    try:
        return int(val)
    except (ValueError, TypeError, OverflowError):
        return default


def _extract_usage_tokens(obj: Dict[str, Any]) -> Tuple[Optional[int], Optional[int]]:
    """Extract (tokens_in, tokens_out) if explicitly present."""
    tin: Optional[int] = None
    tout: Optional[int] = None

    for key in ("tokens_in", "input_tokens", "prompt_tokens"):
        if key in obj and obj[key] is not None:
            tin = _coerce_int(obj[key])
            break
    for key in ("tokens_out", "output_tokens", "completion_tokens"):
        if key in obj and obj[key] is not None:
            tout = _coerce_int(obj[key])
            break

    usage = obj.get("usage")
    if isinstance(usage, dict):
        if tin is None:
            for key in ("prompt_tokens", "input_tokens", "tokens_in"):
                if key in usage and usage[key] is not None:
                    tin = _coerce_int(usage[key])
                    break
        if tout is None:
            for key in ("completion_tokens", "output_tokens", "tokens_out"):
                if key in usage and usage[key] is not None:
                    tout = _coerce_int(usage[key])
                    break

    return tin, tout


def _extract_cost(obj: Dict[str, Any]) -> Optional[float]:
    for key in ("cost_usd", "total_cost_usd", "cost"):
        if key in obj and obj[key] is not None:
            return _coerce_float(obj[key])
    usage = obj.get("usage")
    if isinstance(usage, dict):
        for key in ("cost_usd", "total_cost_usd", "cost"):
            if key in usage and usage[key] is not None:
                return _coerce_float(usage[key])
    return None


def _extract_latency_ms(obj: Dict[str, Any]) -> Optional[float]:
    for key in ("latency_ms", "duration_ms", "elapsed_ms", "total_latency_ms"):
        if key in obj and obj[key] is not None:
            return _coerce_float(obj[key])
    for key in ("duration_s", "elapsed_s", "latency_s"):
        if key in obj and obj[key] is not None:
            return _coerce_float(obj[key]) * 1000.0
    return None


def _parse_tool_call_item(item: Any, step_index: int) -> Optional[ToolCall]:
    if isinstance(item, str):
        name = item.strip()
        return ToolCall(name=name, arguments_text="", step_index=step_index) if name else None
    if not isinstance(item, dict):
        return None

    # OpenAI function call format: {"type": "function", "function": {"name": ..., "arguments": ...}}
    fn = item.get("function")
    if isinstance(fn, dict) and fn.get("name"):
        return ToolCall(
            name=str(fn["name"]),
            arguments_text=_canonicalize_args(fn.get("arguments")),
            step_index=step_index,
            is_error=bool(item.get("is_error") or item.get("error")),
        )

    # Generic / Anthropic / TraceReplay format
    name = item.get("name") or item.get("tool") or item.get("tool_name")
    if not name:
        return None
    raw_args = (
        item.get("arguments")
        if "arguments" in item
        else item.get("args")
        if "args" in item
        else item.get("input")
        if "input" in item
        else item.get("arguments_text")
    )
    is_err = bool(item.get("is_error") or item.get("error"))
    if not is_err and "exit_code" in item and item["exit_code"] is not None:
        is_err = _coerce_int(item["exit_code"], 0) != 0
    if not is_err and isinstance(item.get("status"), str) and item["status"].lower() in {"error", "failed"}:
        is_err = True
    return ToolCall(
        name=str(name),
        arguments_text=_canonicalize_args(raw_args),
        step_index=step_index,
        is_error=is_err,
    )


def _normalize_task_record(record: Dict[str, Any], source_file: str, fallback_id: str) -> TaskRun:
    """Normalize a single task-run dict (Open-SWE-Traces, TraceReplay/LoopLedger, or EvalDiff)."""
    if not isinstance(record, dict):
        raise EvalDiffInputError(f"Expected JSON object for task record in {source_file}")

    raw_id = (
        record.get("task_id")
        or record.get("instance_id")
        or record.get("trace_id")
        or record.get("id")
        or fallback_id
    )
    task_id = str(raw_id).strip()
    if not task_id:
        raise EvalDiffInputError(f"Empty task_id in {source_file}")

    passed, status = _coerce_bool_passed(record, source_file)

    tool_calls: List[ToolCall] = []
    steps_count = 0
    errors_count = 0
    explicit_tin, explicit_tout = _extract_usage_tokens(record)
    explicit_cost = _extract_cost(record)
    explicit_latency = _extract_latency_ms(record)

    est_in = 0
    est_out = 0
    sum_tin = 0
    sum_tout = 0
    has_step_tokens = False
    sum_cost = 0.0
    has_step_cost = False
    sum_latency = 0.0
    has_step_latency = False

    # Case 1: Open-SWE-Traces / chat messages format
    messages = record.get("messages")
    if isinstance(messages, list):
        step_idx = 0
        for msg in messages:
            if not isinstance(msg, dict):
                continue
            role = str(msg.get("role") or "").lower()
            content = msg.get("content")
            reasoning = msg.get("reasoning_content")

            # Extract text for deterministic token estimation
            text_parts: List[str] = []
            if isinstance(content, str):
                text_parts.append(content)
            elif isinstance(content, list):
                for block in content:
                    if isinstance(block, dict):
                        btype = str(block.get("type") or "").lower()
                        if btype == "tool_use" and block.get("name"):
                            tc = _parse_tool_call_item(block, step_idx)
                            if tc is not None:
                                tool_calls.append(tc)
                                text_parts.append(tc.name + tc.arguments_text)
                        elif isinstance(block.get("text"), str):
                            text_parts.append(block["text"])
                        elif isinstance(block.get("content"), str):
                            text_parts.append(block["content"])
                        if block.get("is_error"):
                            errors_count += 1
                    elif isinstance(block, str):
                        text_parts.append(block)
            if isinstance(reasoning, str) and reasoning:
                text_parts.append(reasoning)

            msg_tcalls = msg.get("tool_calls")
            if isinstance(msg_tcalls, list):
                for raw_tc in msg_tcalls:
                    tc = _parse_tool_call_item(raw_tc, step_idx)
                    if tc is not None:
                        tool_calls.append(tc)
                        text_parts.append(tc.name + tc.arguments_text)
                        if tc.is_error:
                            errors_count += 1

            combined_text = "\n".join(text_parts)
            if role == "assistant":
                steps_count += 1
                step_idx += 1
                est_out += _estimate_tokens(combined_text)
            else:
                est_in += _estimate_tokens(combined_text)
                if role == "error" or msg.get("is_error") or msg.get("error"):
                    errors_count += 1

            m_tin, m_tout = _extract_usage_tokens(msg)
            if m_tin is not None or m_tout is not None:
                has_step_tokens = True
                sum_tin += m_tin or 0
                sum_tout += m_tout or 0
            m_cost = _extract_cost(msg)
            if m_cost is not None:
                has_step_cost = True
                sum_cost += m_cost
            m_lat = _extract_latency_ms(msg)
            if m_lat is not None:
                has_step_latency = True
                sum_latency += m_lat

    # Case 2: TraceReplay / LoopLedger events or steps list
    raw_events = record.get("events") if isinstance(record.get("events"), list) else None
    raw_steps_list = record.get("steps") if isinstance(record.get("steps"), list) else None
    seq = raw_events if raw_events is not None else raw_steps_list
    if seq is not None:
        if steps_count == 0:
            steps_count = len(seq)
        for idx, ev in enumerate(seq):
            if not isinstance(ev, dict):
                continue
            tc = _parse_tool_call_item(ev, idx)
            if tc is not None:
                tool_calls.append(tc)
                if tc.is_error:
                    errors_count += 1
            else:
                if ev.get("is_error") or ev.get("error"):
                    errors_count += 1
                elif "exit_code" in ev and ev["exit_code"] is not None and _coerce_int(ev["exit_code"]) != 0:
                    errors_count += 1

            e_tin, e_tout = _extract_usage_tokens(ev)
            if e_tin is not None or e_tout is not None:
                has_step_tokens = True
                sum_tin += e_tin or 0
                sum_tout += e_tout or 0
            e_cost = _extract_cost(ev)
            if e_cost is not None:
                has_step_cost = True
                sum_cost += e_cost
            e_lat = _extract_latency_ms(ev)
            if e_lat is not None:
                has_step_latency = True
                sum_latency += e_lat

    # Case 3: Native EvalDiff top-level tool_calls list
    if isinstance(record.get("tool_calls"), list):
        for idx, raw_tc in enumerate(record["tool_calls"]):
            tc = _parse_tool_call_item(raw_tc, idx)
            if tc is not None:
                tool_calls.append(tc)
                if tc.is_error:
                    errors_count += 1

    # Explicit integer steps override
    if isinstance(record.get("steps"), int) and not isinstance(record.get("steps"), bool):
        steps_count = max(0, int(record["steps"]))
    elif steps_count == 0 and tool_calls:
        steps_count = len(tool_calls)

    # Explicit errors override
    if "errors" in record and record["errors"] is not None:
        raw_err = record["errors"]
        if isinstance(raw_err, int) and not isinstance(raw_err, bool):
            errors_count = max(0, raw_err)
        elif isinstance(raw_err, list):
            errors_count = len(raw_err)
        elif isinstance(raw_err, bool):
            errors_count = 1 if raw_err else 0

    # Resolve tokens
    tokens_estimated = False
    if explicit_tin is not None or explicit_tout is not None:
        tokens_in = explicit_tin or 0
        tokens_out = explicit_tout or 0
    elif has_step_tokens:
        tokens_in = sum_tin
        tokens_out = sum_tout
    elif est_in > 0 or est_out > 0:
        tokens_in = est_in
        tokens_out = est_out
        tokens_estimated = True
    else:
        tokens_in = 0
        tokens_out = 0

    cost_usd = explicit_cost if explicit_cost is not None else (sum_cost if has_step_cost else 0.0)
    latency_ms = explicit_latency if explicit_latency is not None else (sum_latency if has_step_latency else 0.0)

    meta: Dict[str, Any] = {}
    if isinstance(record.get("metadata"), dict):
        meta.update(record["metadata"])
    if tokens_estimated:
        meta["tokens_estimated"] = True
    if record.get("trajectory_id"):
        meta["trajectory_id"] = str(record["trajectory_id"])
    if record.get("repo"):
        meta["repo"] = str(record["repo"])

    return TaskRun(
        task_id=task_id,
        passed=passed,
        status=status,
        steps=steps_count,
        tool_calls=tool_calls,
        tokens_in=max(0, tokens_in),
        tokens_out=max(0, tokens_out),
        cost_usd=max(0.0, cost_usd),
        latency_ms=max(0.0, latency_ms),
        errors=max(0, errors_count),
        source_file=sys.intern(source_file) if isinstance(source_file, str) else source_file,
        metadata=meta if meta else _EMPTY_META,
    )


def _is_dataset_manifest(obj: Any, filename: str) -> bool:
    """Return True if a JSON dict is a corpus MANIFEST.json rather than a trace."""
    if os.path.basename(filename).lower() not in _MANIFEST_NAMES:
        return False
    if not isinstance(obj, dict):
        return False
    trace_keys = {"messages", "events", "steps", "tasks", "runs", "results", "task_id", "instance_id"}
    if trace_keys.intersection(obj.keys()):
        return False
    return "rows" in obj or "dataset" in obj or "files" in obj


def _is_event_stream_jsonl(records: List[Dict[str, Any]]) -> bool:
    """Detect TraceReplay/LoopLedger flat event-stream JSONL where each line is a single step/tool call."""
    if not records:
        return False
    sample = records[0]
    has_task_fields = any(k in sample for k in ("messages", "events", "steps", "resolved", "passed"))
    has_event_fields = any(k in sample for k in ("tool", "tool_name", "event", "action"))
    return (not has_task_fields) and has_event_fields


def _load_single_file(file_path: str, in_directory: bool = False) -> List[TaskRun]:
    ext = os.path.splitext(file_path)[1].lower()
    stem = os.path.splitext(os.path.basename(file_path))[0]
    if ext == ".csv":
        return _load_csv(file_path)
    if ext == ".xml":
        return _load_junit_xml(file_path)

    try:
        with open(file_path, "r", encoding="utf-8-sig") as fh:
            raw_text = fh.read()
    except OSError as exc:
        raise EvalDiffInputError(f"Failed to read trace file {file_path}: {exc}") from exc
    except UnicodeDecodeError as exc:
        raise EvalDiffInputError(f"Trace file is not valid UTF-8 text: {file_path} ({exc})") from exc

    if not raw_text.strip():
        raise EvalDiffInputError(f"Trace file is empty: {file_path}")

    if ext == ".jsonl":
        records: List[Dict[str, Any]] = []
        for line_no, line in enumerate(raw_text.splitlines(), start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                parsed = _loads_strict(stripped)
            except RecursionError as exc:
                raise EvalDiffInputError(
                    f"JSON in {file_path} at line {line_no} is nested too deeply to parse"
                ) from exc
            except _DuplicateKeyError as exc:
                raise EvalDiffInputError(
                    f"Duplicate JSON key {exc.key!r} in {file_path} at line {line_no}; "
                    "duplicate keys are rejected because only the last value would be read"
                ) from exc
            except ValueError as exc:
                raise EvalDiffInputError(
                    f"Malformed JSONL in {file_path} at line {line_no}: {exc}"
                ) from exc
            if not isinstance(parsed, dict):
                raise EvalDiffInputError(
                    f"Expected JSON object in {file_path} at line {line_no}, got {type(parsed).__name__}"
                )
            records.append(parsed)

        if not records:
            raise EvalDiffInputError(f"No records found in JSONL file: {file_path}")

        if _is_event_stream_jsonl(records):
            grouped: Dict[str, List[Dict[str, Any]]] = {}
            for rec in records:
                gid = str(
                    rec.get("task_id")
                    or rec.get("trace_id")
                    or rec.get("session_id")
                    or stem
                )
                grouped.setdefault(gid, []).append(rec)
            runs: List[TaskRun] = []
            for gid, evs in grouped.items():
                synthetic: Dict[str, Any] = {"task_id": gid, "events": evs}
                # Inherit final status if last event carries it
                for k in ("passed", "resolved", "success", "status"):
                    if k in evs[-1]:
                        synthetic[k] = evs[-1][k]
                runs.append(_normalize_task_record(synthetic, file_path, gid))
            return runs

        return [
            _normalize_task_record(rec, file_path, f"{stem}_{i}")
            for i, rec in enumerate(records)
        ]

    # Standard .json file
    if raw_text.lstrip()[:1] == "[":
        runs = []
        try:
            for idx, item in enumerate(_iter_json_array(raw_text)):
                if not isinstance(item, dict):
                    raise EvalDiffInputError(
                        f"Expected JSON object at index {idx} in {file_path}, got {type(item).__name__}"
                    )
                runs.append(_normalize_task_record(item, file_path, f"{stem}_{idx}"))
        except RecursionError as exc:
            raise EvalDiffInputError(f"JSON in {file_path} is nested too deeply to parse") from exc
        except _DuplicateKeyError as exc:
            raise EvalDiffInputError(
                f"Duplicate JSON key {exc.key!r} in {file_path}; "
                "duplicate keys are rejected because only the last value would be read"
            ) from exc
        except ValueError as exc:
            raise EvalDiffInputError(f"Malformed JSON in {file_path}: {exc}") from exc
        if not runs:
            raise EvalDiffInputError(f"Trace array is empty in {file_path}")
        return runs
    try:
        parsed = _loads_strict(raw_text)
    except RecursionError as exc:
        raise EvalDiffInputError(f"JSON in {file_path} is nested too deeply to parse") from exc
    except _DuplicateKeyError as exc:
        raise EvalDiffInputError(
            f"Duplicate JSON key {exc.key!r} in {file_path}; "
            "duplicate keys are rejected because only the last value would be read"
        ) from exc
    except ValueError as exc:
        raise EvalDiffInputError(f"Malformed JSON in {file_path}: {exc}") from exc

    if in_directory and _is_dataset_manifest(parsed, file_path):
        return []

    if isinstance(parsed, list):
        if not parsed:
            raise EvalDiffInputError(f"Trace array is empty in {file_path}")
        runs = []
        for idx, item in enumerate(parsed):
            if not isinstance(item, dict):
                raise EvalDiffInputError(
                    f"Expected JSON object at index {idx} in {file_path}, got {type(item).__name__}"
                )
            runs.append(_normalize_task_record(item, file_path, f"{stem}_{idx}"))
        return runs

    if isinstance(parsed, dict):
        for container_key in ("tasks", "runs", "results"):
            if container_key in parsed and isinstance(parsed[container_key], list):
                items = parsed[container_key]
                if not items:
                    raise EvalDiffInputError(f"Empty {container_key!r} list in {file_path}")
                runs = []
                for idx, item in enumerate(items):
                    if not isinstance(item, dict):
                        raise EvalDiffInputError(
                            f"Expected JSON object at {container_key}[{idx}] in {file_path}"
                        )
                    runs.append(_normalize_task_record(item, file_path, f"{stem}_{idx}"))
                return runs
        return [_normalize_task_record(parsed, file_path, stem)]

    raise EvalDiffInputError(
        f"Unsupported top-level JSON type {type(parsed).__name__} in {file_path}"
    )


def _content_signature(run: TaskRun) -> str:
    """Stable, order-independent signature of a task run's comparable content."""
    payload = [
        bool(run.passed),
        str(run.status),
        int(run.steps),
        int(run.tokens_in),
        int(run.tokens_out),
        round(float(run.cost_usd), 9),
        round(float(run.latency_ms), 6),
        int(run.errors),
        [[tc.name, tc.arguments_text, bool(tc.is_error)] for tc in run.tool_calls],
    ]
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def _deduplicate_task_ids(runs: List[TaskRun]) -> List[TaskRun]:
    """Give repeated task_ids unique, order-independent suffixes.

    Repeated ids (e.g. several trajectories of one instance) are paired across
    baseline and candidate by the suffix chosen here:
    - by trajectory_id when every repeat of that id carries a distinct trajectory_id;
    - otherwise by a stable content signature (identical contents are interchangeable),
      numbering repeats in content-signature order.
    File order never decides the pairing, so reordering repeats cannot create
    false regressions.
    """
    groups: Dict[str, List[TaskRun]] = {}
    for run in runs:
        groups.setdefault(run.task_id, []).append(run)
    all_ids = set(groups.keys())

    for tid, group in groups.items():
        if len(group) < 2:
            continue
        trajs = [run.metadata.get("trajectory_id") for run in group]
        use_traj = all(t for t in trajs) and len(set(trajs)) == len(trajs)
        assigned: List[Tuple[TaskRun, str]] = []
        if use_traj:
            for run, traj in zip(group, trajs):
                assigned.append((run, f"{tid}#t={traj}"))
        else:
            by_sig: Dict[str, List[TaskRun]] = {}
            for run in group:
                by_sig.setdefault(_content_signature(run), []).append(run)
            ordered_sigs = sorted(by_sig.keys())
            rank = 0
            for sig in ordered_sigs:
                for run in by_sig[sig]:
                    rank += 1
                    assigned.append((run, f"{tid}#{rank}"))
        used = set()
        for run, new_id in assigned:
            candidate = new_id
            n = 1
            while candidate in used or (candidate in all_ids and candidate != tid):
                n += 1
                candidate = f"{new_id}~{n}"
            used.add(candidate)
            run.task_id = candidate
            if run.metadata is _EMPTY_META:
                run.metadata = {}
            run.metadata["eval_diff_repeat_pairing"] = "trajectory_id" if "#t=" in candidate else "content"
    return runs



class _FrozenEmptyDict(dict):
    """Shared empty metadata; callers must copy before writing."""
    def _ro(self, *a, **k):
        raise TypeError("shared empty metadata is read-only")
    __setitem__ = __delitem__ = clear = pop = popitem = setdefault = update = _ro


_EMPTY_META: Dict[str, Any] = _FrozenEmptyDict()


def _iter_json_array(text):
    """Yield elements of a top-level JSON array one at a time, rejecting duplicate keys."""
    dec = json.JSONDecoder(object_pairs_hook=_no_duplicate_keys)
    ws = " " + chr(9) + chr(13) + chr(10)
    i = 0
    n = len(text)
    while i < n and text[i] in ws:
        i += 1
    if text[i:i + 1] != "[":
        raise ValueError("not an array")
    i += 1
    first = True
    while True:
        while i < n and text[i] in ws:
            i += 1
        if i < n and text[i] == "]":
            i += 1
            break
        if not first:
            if i >= n or text[i] != ",":
                raise ValueError("Expecting ',' delimiter at position %d" % i)
            i += 1
            while i < n and text[i] in ws:
                i += 1
            if i < n and text[i] == "]":
                raise ValueError("Illegal trailing comma before end of array at position %d" % i)
        if i >= n:
            raise ValueError("Unterminated array")
        obj, i = dec.raw_decode(text, i)
        first = False
        yield obj
    while i < n and text[i] in ws:
        i += 1
    if i != n:
        raise ValueError("Extra data at position %d" % i)


def _normalize_windows_path(path: str) -> str:
    """Accept Windows-style separators when the literal path does not exist."""
    if os.path.exists(path) or "\\" not in path:
        return path
    cand = path
    if cand.startswith("\\?\\"):
        cand = cand[4:]
    cand = cand.replace("\\", "/")
    return cand if os.path.exists(cand) else path
    return cand if os.path.exists(cand) else path


def _read_text(file_path: str) -> str:
    try:
        with open(file_path, "r", encoding="utf-8-sig", newline=None) as fh:
            return fh.read()
    except OSError as exc:
        raise EvalDiffInputError(f"Failed to read trace file {file_path}: {exc}") from exc
    except UnicodeDecodeError as exc:
        raise EvalDiffInputError(f"Trace file is not valid UTF-8 text: {file_path} ({exc})") from exc


def _load_csv(file_path: str) -> List[TaskRun]:
    """CSV input: header row with task_id (or instance_id/id/name) and passed (or status/result/outcome)."""
    import csv
    import io
    text = _read_text(file_path)
    nul = text.find(chr(0))
    if nul != -1:
        # Report the physical line, counting from 1 (the header is normally row 1).
        row = text.count(chr(10), 0, nul) + 1
        raise EvalDiffInputError(
            f"CSV row {row} in {file_path} contains a NUL byte; NUL bytes are not allowed in CSV input"
        )
    if not text.strip():
        raise EvalDiffInputError(f"Trace file is empty: {file_path}")
    reader = csv.DictReader(io.StringIO(text, newline=""))
    if not reader.fieldnames:
        raise EvalDiffInputError(f"CSV file has no header row: {file_path}")
    names = [(h or "").strip().lower() for h in reader.fieldnames]
    if len(set(names)) != len(names):
        raise EvalDiffInputError(f"Duplicate column name in CSV header: {file_path}")
    if not any(k in names for k in ("task_id", "instance_id", "id", "name")):
        raise EvalDiffInputError(f"CSV header in {file_path} needs a task_id (or instance_id/id/name) column")
    if not any(k in names for k in ("passed", "status", "result", "outcome", "resolved", "success")):
        raise EvalDiffInputError(f"CSV header in {file_path} needs a passed (or status/result/outcome) column")
    runs: List[TaskRun] = []
    stem = os.path.splitext(os.path.basename(file_path))[0]
    try:
        for idx, row in enumerate(reader):
            if None in row:
                raise EvalDiffInputError(f"CSV row {idx + 2} in {file_path} has more fields than the header")
            rec: Dict[str, Any] = {}
            for k, v in row.items():
                if k is None:
                    continue
                key = k.strip().lower()
                if v is None or (isinstance(v, str) and v.strip() == ""):
                    continue
                rec[key] = v.strip() if isinstance(v, str) else v
            if not rec:
                continue
            if "name" in rec and not any(k in rec for k in ("task_id", "instance_id", "trace_id", "id")):
                rec["task_id"] = rec.pop("name")
            if "passed" not in rec:
                for alt in ("result", "outcome"):
                    if alt in rec:
                        rec["status"] = rec.pop(alt) if "status" not in rec else rec["status"]
                        break
            runs.append(_normalize_task_record(rec, file_path, f"{stem}_{idx}"))
    except csv.Error as exc:
        raise EvalDiffInputError(f"Malformed CSV in {file_path}: {exc}") from exc
    if not runs:
        raise EvalDiffInputError(f"No records found in CSV file: {file_path}")
    return runs


def _load_junit_xml(file_path: str) -> List[TaskRun]:
    """JUnit XML input. DOCTYPE and entity declarations are rejected, so no entity expansion occurs."""
    import xml.etree.ElementTree as ET
    try:
        with open(file_path, "rb") as fh:
            data = fh.read()
    except OSError as exc:
        raise EvalDiffInputError(f"Failed to read trace file {file_path}: {exc}") from exc
    head = data.replace(b"\x00", b"").upper()
    if b"<!DOCTYPE" in head or b"<!ENTITY" in head:
        raise EvalDiffInputError(
            f"XML trace {file_path} contains a DOCTYPE or ENTITY declaration; these are rejected to prevent entity expansion"
        )
    try:
        root = ET.fromstring(data)
    except ET.ParseError as exc:
        raise EvalDiffInputError(f"Malformed XML in {file_path}: {exc}") from exc
    tag = root.tag.rsplit("}", 1)[-1]
    if tag not in ("testsuites", "testsuite"):
        raise EvalDiffInputError(f"XML trace {file_path} is not JUnit XML (root element is {tag!r})")
    runs: List[TaskRun] = []
    for case in root.iter():
        if case.tag.rsplit("}", 1)[-1] != "testcase":
            continue
        name = (case.get("name") or "").strip()
        cls = (case.get("classname") or "").strip()
        tid = f"{cls}::{name}" if cls and name else (name or cls)
        if not tid:
            tid = f"{os.path.splitext(os.path.basename(file_path))[0]}_{len(runs)}"
        status = "passed"
        message = ""
        for child in case:
            ct = child.tag.rsplit("}", 1)[-1]
            if ct in ("failure", "error"):
                status = "failed" if ct == "failure" else "error"
                message = child.get("message") or ""
                break
            if ct == "skipped":
                status = "skipped"
        rec: Dict[str, Any] = {"task_id": tid, "status": "passed" if status == "passed" else "failed"}
        if status == "skipped":
            rec["status"] = "skipped"
            rec["metadata"] = {"junit_skipped": True}
        if status == "error":
            rec["errors"] = 1
        t = case.get("time")
        if t:
            try:
                rec["latency_ms"] = float(t) * 1000.0
            except ValueError:
                raise EvalDiffInputError(f"Invalid testcase time {t!r} in {file_path}")
        runs.append(_normalize_task_record(rec, file_path, tid))
    if not runs:
        raise EvalDiffInputError(f"No testcase elements found in JUnit XML file: {file_path}")
    return runs

def load_traces(path: str) -> List[TaskRun]:
    """Load and normalize traces from a single JSON/JSONL file or a directory."""
    if not path or not isinstance(path, str):
        raise EvalDiffInputError("Trace path must be a non-empty string")

    path = _normalize_windows_path(path)
    if not os.path.exists(path):
        raise EvalDiffInputError(f"Trace path does not exist: {path}")

    if os.path.isfile(path):
        runs = _load_single_file(path, in_directory=False)
        if not runs:
            raise EvalDiffInputError(f"No trace tasks loaded from {path}")
        return _deduplicate_task_ids(runs)

    if os.path.isdir(path):
        root_real = os.path.realpath(path)
        discovered: List[str] = []
        for dirpath, dirnames, filenames in os.walk(path, followlinks=False):
            # Skip hidden directories deterministically
            dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
            for fname in sorted(filenames):
                if fname.startswith("."):
                    continue
                ext = os.path.splitext(fname)[1].lower()
                if ext not in (".json", ".jsonl", ".csv", ".xml"):
                    continue
                full_path = os.path.join(dirpath, fname)
                if os.path.islink(full_path):
                    target_real = os.path.realpath(full_path)
                    if not os.path.exists(target_real):
                        raise EvalDiffInputError(f"Broken symlink in trace directory: {full_path}")
                    try:
                        common = os.path.commonpath([root_real, target_real])
                    except ValueError as exc:
                        raise EvalDiffInputError(
                            f"Symlink escapes trace directory root: {full_path}"
                        ) from exc
                    if common != root_real:
                        raise EvalDiffInputError(
                            f"Symlink escapes trace directory root: {full_path} -> {target_real}"
                        )
                discovered.append(full_path)

        if not discovered:
            raise EvalDiffInputError(f"No .json, .jsonl, .csv or .xml trace files found in directory: {path}")

        all_runs: List[TaskRun] = []
        for fpath in discovered:
            all_runs.extend(_load_single_file(fpath, in_directory=True))

        if not all_runs:
            raise EvalDiffInputError(f"No trace tasks loaded from directory: {path}")

        return _deduplicate_task_ids(all_runs)

    raise EvalDiffInputError(f"Unsupported trace path (not file or directory): {path}")


def normalize_task_ids(runs: List[TaskRun]) -> List[TaskRun]:
    """--id-normalize: treat task ids that differ only by case or whitespace as the same id.

    Ids are stripped, internal whitespace runs collapse to one space, and letters are casefolded.
    Round-1 repeat suffixes (#1, #t=...) are normalized separately from the base id. Ids that
    become equal are then paired as repeats (trajectory_id, else stable content), never by file order.
    """
    import re as _re
    import dataclasses

    def norm(tid: str) -> str:
        base, sep, suffix = tid.partition("#")
        base = _re.sub(r"\s+", " ", base.strip()).casefold()
        return base + sep + suffix

    out = [dataclasses.replace(r, task_id=norm(r.task_id)) for r in runs]
    return _deduplicate_task_ids(out)

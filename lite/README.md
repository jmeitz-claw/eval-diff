# EvalDiff Lite

Compare an AI agent's baseline and candidate eval traces and see what got worse: task results, tools, steps, latency, tokens and cost.

Free and MIT licensed. Runs locally on your computer with Python 3.9+ and no dependencies. No account, no telemetry.

## Quickstart

EvalDiff Lite is available on [PyPI](https://pypi.org/project/eval-diff-cli/).

```bash
pip install eval-diff-cli
eval-diff demo
eval-diff compare --baseline evals/baseline --candidate evals/candidate
```

## What's included

- `eval-diff compare --baseline A --candidate B` prints a PASS/FAIL summary with each finding; `--out-json` or `--json` gives the full JSON report; `--fail-on` sets the severity that fails.
- Uses the built-in default thresholds.
- `eval-diff demo` runs a clean upgrade and a regressed upgrade.

## Upgrade

The paid edition adds the MCP server, custom policy gates (`--policy`), SARIF, PR comments, the GitHub Actions template and CI project scaffolding: [EvalDiff on Gumroad](https://meitzcraft7.gumroad.com/l/sazloi).

Source and docs: [https://github.com/jmeitz-claw/eval-diff](https://github.com/jmeitz-claw/eval-diff)

## Round 1 behavior (v1.0.1, local)

- **Duplicate task IDs.** Repeated `task_id` values are paired across baseline and candidate by `trajectory_id` when every repeat has a distinct `trajectory_id`; otherwise repeats are ordered by a stable content signature and numbered in that order. File order never decides the pairing, so reordering repeats does not create false regressions. When content pairing is used, the CLI prints a warning.
- **Duplicate JSON keys are rejected.** If an object in a trace file, a JSONL line or a nested object repeats a key, EvalDiff exits 2 with an error naming the key. It does not silently keep the last value.
- **McNemar exact test.** Reports include `mcnemar_p_value`, the two-sided exact McNemar p-value for pass/fail flips (1.0 when there are no flips). `--min-significance ALPHA` (0 < ALPHA <= 1) is off by default. When set, ED001/ED002 outcome findings stop blocking only if p > ALPHA; other rules still block.
- **Report permissions** follow the process umask, like a normal new file, instead of 0600.
- Mean cost, latency and tool-similarity sums use `math.fsum`, so reports are identical on Python 3.9 and 3.12+.

## Input formats and options (v1.0.1)

- **CSV input (`.csv`).** The header row needs a task id column (`task_id`, `instance_id`, `trace_id`, `id` or `name`) and an outcome column (`passed`, `status`, `result`, `outcome`, `resolved` or `success`). Other columns such as `steps`, `latency_ms`, `tokens_in`, `tokens_out` and `cost_usd` are read when present. CRLF line endings are fine. A missing required column, a duplicate header name or a malformed row is a clean error (exit 2). A NUL byte anywhere in a CSV file is also rejected (exit 2); the error names the first physical line containing one, with the header normally on row 1.
- **JUnit XML input (`.xml`).** Each `<testcase>` becomes a task with id `classname::name`. A `<failure>` or `<error>` child means failed, and `<error>` also counts as an error. A `<skipped>` child marks the case as skipped: skipped cases are excluded from pass/fail flips and pass rates, are shown with outcome `skipped` in the report, and are listed in a report warning. The `time` attribute (seconds) becomes latency. Files containing a `<!DOCTYPE` or `<!ENTITY` declaration are rejected before parsing, so entities are never expanded (exit 2).
- Directories may contain `.json`, `.jsonl`, `.csv` and `.xml` files.
- **`--id-normalize`** (compare, opt-in). Task ids are stripped, internal whitespace is collapsed and letters are casefolded before matching, so ids that differ only in case or spacing match. Ids that become equal are paired as repeats by trajectory_id or stable content, never by file order.
- **`--min-significance ALPHA`** (compare, optional, 0 < ALPHA <= 1, default off). Reports include `mcnemar_p_value`, the two-sided exact McNemar p-value for pass/fail flips. When ALPHA is set, ED001/ED002 outcome findings stop blocking only if p > ALPHA; other rules still block.
- **Duplicate JSON keys are rejected.** A repeated key in a trace file, a JSONL line or a nested object is an error naming the key (exit 2), rather than silently keeping the last value.
- Paths written with Windows-style backslash separators are accepted when the literal path does not exist.


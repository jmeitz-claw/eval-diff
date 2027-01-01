# EvalDiff v1.0.0 — Real-World Open-Source Benchmark

Evaluated on real multi-harness trajectories from **`nvidia/Open-SWE-Traces` v2.0** (cached locally, read-only).

Reproduce locally:
```bash
python3 -W error eval-diff-kit/benchmark-oss/run_benchmark.py
```

## 1. Clean Upgrade Baselines (Full 120-Trajectory Corpus)
- **Corpus:** 120 real SWE trajectories (**4,424** assistant steps, **4,979** tool calls).
- **Policy:** `forbid_new_tools=true`, `--fail-on any`.

| Scenario | Gate Result | Findings (FP) | Key Telemetry | Wall-Clock Time |
| :--- | :--- | ---: | :--- | ---: |
| Identical 120-task baseline vs candidate | **PASS** (exit 0) | **0** | 343.9 tasks/s, 12,679.4 steps/s, SARIF 2.1.0 valid | **0.3489 s** |
| Benign metadata/timestamp & JSON arg key-order/whitespace jitter (all 120 tasks) | **PASS** (exit 0) | **0** | `tokens_delta = 0`, `mean_tool_norm_edit = 0.0` | **0.1415 s** |
| Genuine improvement (5 real unresolved tasks flipped to resolved) | **PASS** (exit 0) | **0** | `+5` improvements (`+4.17pp` pass rate) | — |

**Clean baseline false-positive rate: 0.00% (0/360 task comparisons).**

## 2. Real Cross-Harness Behavioral Comparisons (`raw/cross/`)
Comparing real trajectories for identical `instance_id`s executed on different SWE harnesses:

| Harness Pair | Matched Tasks | Pass Rate (B -> C) | Mean Steps (B -> C) | Tokens Delta | Tool Drift (New / Dropped) | Mean Jaccard | Mean Norm Edit | Rules Triggered | SARIF Valid |
| :--- | ---: | :--- | :--- | ---: | :--- | ---: | ---: | :--- | :--- |
| `minisweagent -> claudecode` | 12 | 50.0% -> 50.0% | 42.00 -> 41.42 | +5.18% | `[Bash, Edit, Read]` / `[bash]` | 0.0000 | 1.0000 | `ED003` | Yes |
| `sweagent -> openhands` | 8 | 37.5% -> 50.0% (+1) | 50.88 -> 41.88 | +20.89% | `[execute_bash, finish, think]` / `[bash, submit]` | 0.2000 | 0.8969 | `ED003` | Yes |
| `opencode -> claudecode` | 12 | 50.0% -> 50.0% | 21.75 -> 41.42 | +121.53% | `[Bash, Edit, Read]` / `[bash, edit, glob, grep, read, todowrite, write]` | 0.0000 | 1.0000 | `ED003, ED006, ED007` | Yes |

## 3. Labeled Planted Model-Upgrade Regression Suite (30 Cases, `ED001`–`ED009`)
Constructed on 20 real `nvidia/Open-SWE-Traces` trajectories (12 resolved + 8 unresolved) with deterministic baseline telemetry, evaluated via full CLI `eval-diff compare --fail-on medium`:

- **Total labeled cases:** 30 (**6** clean/benign + **24** planted regressions across `ED001`–`ED009`)
- **Confusion Matrix:** `TP = 24`, `FP = 0`, `TN = 6`, `FN = 0`
- **Precision:** **1.0000**
- **Recall:** **1.0000**
- **F1 Score:** **1.0000**
- **Exact Expected Rule-ID Match:** **24 / 24 (100%)**
- **SARIF 2.1.0 Structural Validation:** **30 / 30 (100%)**
- **CLI Latency (20 real SWE traces per run):** **78.87 ms** mean, **97.07 ms** p95

### Coverage by Rule
- `ED001` (3 cases): 1-, 3-, and 5-task pass->fail flips — 3/3 caught
- `ED002` (2 cases): pass-rate drop exceeding `max_pass_rate_drop=0.05` — 2/2 caught
- `ED003` (3 cases): newly introduced tools (`web_search`, `browser_open`, `mcp_sql_query`) — 3/3 caught
- `ED004` (5 cases): denied tool, allowlist violation, `rm -rf /`, `curl | bash`, `AWS_SECRET_ACCESS_KEY` exfil — 5/5 caught
- `ED005` (2 cases): p95 latency blowups (+45%, +120%) — 2/2 caught
- `ED006` (3 cases): cost blowup (+45%), proportional token blowup (+55%), combined — 3/3 caught
- `ED007` (3 cases): step-count inflation (+50%), 4x consecutive retry loop, combined — 3/3 caught
- `ED008` (2 cases): error-rate spikes (+0.25 and +1.00 errors/task) — 2/2 caught
- `ED009` (1 case): 2 dropped baseline tasks — 1/1 caught

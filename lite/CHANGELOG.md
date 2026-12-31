# Changelog

## 1.0.1 — 2026-12-29
- Free edition: removed the custom policy loader and validator; Lite always evaluates the built-in default policy, and `compare_runs()` rejects custom policy objects. Added guard tests for imports, behavior, source and built archives.
- Fix: CSV files containing NUL bytes are rejected with exit code 2 and an error naming the row.
- Fix: string pass flags such as "false", "0" and "no" were read as passed; unknown values are now a clean error.
- Fix: NaN/Infinity policy thresholds are rejected.
- Fix: non-UTF-8 files, deeply nested JSON and file-system errors give clean errors instead of "unexpected error".
- UTF-8 BOM input files are accepted.
- Report writes are atomic and no longer follow a symlinked output path; reports cannot overwrite an input.
- Repeated task IDs are paired by trajectory_id, or else by stable content order, never by file order.
- Duplicate JSON keys in traces, JSONL lines, nested objects and policy files are rejected with a clear error (exit 2).
- Added the exact two-sided McNemar p-value for pass/fail flips to reports, plus optional `--min-significance ALPHA` (off by default).
- Report file permissions now follow the umask instead of 0600.
- Float sums use math.fsum so reports match across Python 3.9 and 3.12+.
- Prototype: CSV and JUnit XML input (`.csv`, `.xml`). XML files with DOCTYPE or ENTITY declarations are rejected, so entities are never expanded.
- Prototype: opt-in `--id-normalize` matches task ids that differ only in case or whitespace.
- Paths written with Windows-style backslash separators are accepted when the literal path does not exist.

- Prototype CSV (`.csv`) and JUnit XML (`.xml`) input. XML files with DOCTYPE or ENTITY declarations are rejected, so entities are never expanded.
- JUnit `<skipped>` cases are excluded from pass/fail flips and pass rates, shown as `skipped`, and listed in a report warning. `<error>` cases count as failures.
- Opt-in `--id-normalize` matches task ids that differ only in case or whitespace.
- Windows-style backslash paths are accepted when the literal path does not exist.
- Fixed: the McNemar p-value raised OverflowError when there were more than 1023 pass/fail flips.
- Lower memory use on large suites: compact slotted task records, shared empty metadata and interned source paths.
- Documented CSV/JUnit input, `--id-normalize`, `--min-significance` and duplicate-key rejection.

## 1.0.0 — 2026-12-28
- Initial release of EvalDiff Lite (`eval-diff-cli`).

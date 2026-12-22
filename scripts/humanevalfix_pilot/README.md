# HumanEvalFix-Rust pilot — small CPU harness

UNRUN pilot preparation for `bigcode/humanevalpack` **rust** config (164 tasks).
No LLM is invoked by anything in this directory.

## Files

| file | role |
|---|---|
| `fetch_freeze.py` | download the pinned Parquet, verify SHA-256, build the official `humanevalfixtests-rust` prompt, write frozen JSONL + manifest |
| `score.py` | local scorer: predictions JSONL -> per-task pass/fail JSON |
| `preflight.py` | CPU oracle check: canonical 164 + buggy 164 across all tasks |
| `diagnose.py` | explains Rust/137, Rust/145 (upstream helper cut) and Rust/32 (randomized test flake) |
| `prepare_deps.sh` | builds the three official Rust crate deps from the pinned `rust_deps/Cargo.lock` |
| `rust_deps/` | Cargo project pinning `rand 0.4`, `regex 1`, `md5 0.7.0` (resolved: rand 0.4.6, regex 1.13.2, md5 0.7.0; see lock) |

Frozen data lives one level up the repo at
`docs/soma-journal/humanevalfix_rust_2026-12-21/`; the manifest there pins
dataset revision, row count, prompt/test hashes and official-harness hashes.

## Quick start (from the repo root)

```bash
# 1. freeze (only pyarrow is needed; Python 3.12 has a pyarrow wheel here)
uv run --python 3.12 --with pyarrow==21.0.0 python scripts/humanevalfix_pilot/fetch_freeze.py

# 2. build Rust dependency rlibs into rust_deps/target/release/deps
bash scripts/humanevalfix_pilot/prepare_deps.sh

# 3. CPU oracle preflight (canonical should pass, buggy should fail)
python3 scripts/humanevalfix_pilot/preflight.py
python3 scripts/humanevalfix_pilot/diagnose.py

# 4. score candidate continuations (one JSON line per task)
python3 scripts/humanevalfix_pilot/score.py \
  --predictions predictions.jsonl --out results.json
```

Input format is JSONL:

```json
{"task_id": "Rust/0", "generation": "<literal text generated after the prompt>"}
```

`generation` is the continuation **after** the frozen prompt (not wrapped in
chat markup, not including the prompt). `score.py` refuses to run unless all
164 task_ids have exactly one prediction (use `--allow-partial` only for
smoke tests). A JSON object mapping task_id -> generation is also accepted.

## Scoring contract

* prompt: frozen official `humanevalfixtests-rust`, prompt=`instruct`,
  `with_docs=False` — see `docs/soma-journal/HUMANEVALFIX_RUST_PILOT_FREEZE_2026-12-21.md`.
* assembly default (`--assembly direct`): `prompt_base + generation.rstrip()`
  + the official Rust declaration backfill + `"\n\n" + test`.
  It deliberately does **not** apply the upstream
  `HumanEvalFixBase.postprocess_generation` `remove_last_block` cut, which
  truncates helper functions that follow the entry function (Rust/137,
  Rust/145 canonical). `--assembly upstream` is available only to reproduce
  that upstream behaviour (it is not the pre-registered default).
* command: `rustc --edition=2021 --test -O --color=never` with `-L dependency=<deps>`
  and `--extern rand/regex/md5 = <rlib>`. `--test` is required so
  `#[cfg(test)] mod tests` is compiled and the libtest runner executes the
  official test functions; the official Cargo.toml uses edition 2021.
* pass == compile exit 0 AND the test binary exit 0. Compile error, test
  failure, crash, timeout or missing prediction is a fail. No LLM judge.
* timeout default 300 s per task, with the extra +1 s outer deadline used by
  the official metric (`process.join(timeout+1)`).
* the runner is NOT a security sandbox. It executes untrusted code as the
  current user; only run candidates you are willing to execute locally.

Output includes `summary` (passed, failed, status_counts), `assembly`,
`rust_flags`, `timeout_s`, prediction hash and a `per_task` array with
`task_id`, `passed`, `status` (`passed` / `compile_error` / `test_failure` /
`timeout` / `missing`), return codes, timings and a truncated error excerpt.

## Known official-test caveats

* **Rust/32 is stochastic even on `canonical_solution`**: its official test uses
  `rand::thread_rng()` and a Newton iteration. In a 20-run probe the canonical
  binary passed 8 times and timed out 12 times; earlier probes also showed a
  `assertion failed: poly(&coeffs, solution).abs() < 1e-3` failure. Official
  timeout = fail, so this adds nondeterminism to all-164 scores. It is kept in
  all reported numbers (no post-hoc exclusion).
* Upstream assembly (with `remove_last_block`) fails canonical_solution on
  Rust/137 and Rust/145; direct assembly passes both. See
  `HUMANEVALFIX_RUST_PILOT_DIAGNOSTICS_2026-12-21.json`.
* This local rustc runner is an adaptation of the official cargo runner, not
  the upstream runner. It reuses the official tests verbatim, the official
  Cargo.toml dependency names and edition, and a pinned lockfile. Dependency
  versions are latest semver-compatible as of 2026-12-21 (see lock).
* Results are contaminated in the usual HumanEval sense: the benchmark is
  public since 2023 and derived from HumanEval; no contamination screen has
  been run. Do not read a score as capability evidence.

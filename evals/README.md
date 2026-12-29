# Soma coding evals

One fixed, deterministic eval suite that every track gates on: Fnords compression recipes, Soma's
nightly LoRA loop, EGM, and community `.craft` verification.

A model is asked to change Rust code. A compiler and hidden tests decide whether it did. There is no
judge model and no string matching anywhere.

```
evals/soma-eval validate                      # the suite checks itself (needs cargo)
evals/soma-eval run --endpoint http://127.0.0.1:8080/v1 --model my-model --out report.json
```

Needs Python 3.11+, a Rust toolchain, and `pip install blake3`. Nothing else. If the shared contract
library is installed (`pip install -e packages/soma-contract`), every report is checked against its
schema before it is written.

## What is in the suite

`tasks/public/` holds 48 tasks today.

| Source | Tasks | What they are |
| --- | --- | --- |
| Harvested from SexOS (`xirtus/Sex`) | 40 | Real fixes and small features from the commit history: an LZ4 end-of-block rule, a filesystem dangling-name bug, PCI BAR placement, a shader compiler displacement overflow, parser panics found by fuzzing, and more. The parent commit is the broken code, the commit's own tests are the hidden verifier. |
| `struct-layout` generator | 4 | Reverse engineering: given a C struct and a hexdump, work out alignment, padding, packing and byte order, and write the parser. |
| `frame` generator | 4 | Protocols: decode a length-prefixed, checksummed wire frame from a written spec and two captures. |

Each task is a directory:

```
task.toml     id, kind, editable files, verifier, where it came from, its licence
prompt.md     the report the model reads
workspace/    the crate as the model sees it (broken or unfinished, tests removed)
hidden/       tests the model never sees: overlay/ is copied in, append/ is added to a source file
solution/     a reference fix, used only by `validate`
```

`soma-eval validate` proves two things for every task: the workspace fails the verifier as shipped,
and the reference solution passes it. A task that cannot show both does not belong in the suite.

## How a run is scored

1. The runner sends one fixed prompt per task (`soma_evals/prompt.py`, version in the report) to an
   OpenAI-compatible `/chat/completions` endpoint: `mlx_lm.server`, llama.cpp, LM Studio, vLLM, Ollama.
2. The reply must hold whole files (` ```rust path=src/lib.rs `) or search/replace edits. Parsing is
   strict and mechanical (`soma_evals/patch.py`). Only files the task lists as editable can change, so a
   reply cannot touch `Cargo.toml`, add a build script or replace the tests.
3. The crate is rebuilt in a fresh temporary directory, the hidden tests are put in place, and
   `cargo test --offline` builds the test binaries under a time limit. Each expected test is then
   run by exact name and must print a real libtest passing summary; forged stdout lines and early
   `process::exit(0)` do not count.
4. Pass means: it compiled, every test in every test binary passed, and every test the task expects
   by name actually ran. The last rule stops a patch that compiles the tests away from scoring as a
   pass.

Task verifiers are `cargo_test` (build and run hidden tests), `cargo_check` (compile only) and
`qemu` (run `build_cmd` if given, boot a QEMU image and check guest serial stdout for expected and
forbidden markers). QEMU stderr is kept separate from guest serial. A QEMU run that times out after
printing the expected markers passes only when the task explicitly sets
`allow_timeout_after_expect = true` and `require_exit_zero = false`. A missing QEMU binary, missing
sandbox tooling or a sandbox that cannot start is classified `infra_error`.

Failures are classified: `no_patch`, `bad_path`, `apply_failed`, `compile_error`, `test_failed`,
`timeout`, `infra_error`. With `--samples N` a task passes only if all N answers pass. Flaky counts
as failing.

If the endpoint does not answer, or any task hits an infrastructure error, the run exits non-zero
and writes no report. A dead server or broken harness is not a 0% model.

Model-written code is executed by `cargo test`. By default (`--sandbox auto`) it runs with no network
and can write only inside its own verification directory (the copied crate, the cargo target
directory and a private `TMPDIR`):

- macOS: `sandbox-exec` with `soma_evals/confine.sb`. Host `$HOME` reads outside the Rust toolchain
  homes, reads of the task's hidden directory, Mach/SysV/POSIX IPC and signals are denied. The
  preset is probed first; inside a nested sandbox where `sandbox-exec` cannot start, `auto` falls
  back instead of misclassifying every task as a compile failure.
- Linux: PID, IPC, network and mount namespaces (`unshare`) plus Landlock
  (`soma_evals/confine_linux.py`) for writes, including `TRUNCATE` (Landlock ABI >= 3). An explicit
  `--sandbox linux` without Landlock ABI >= 3 fails closed. With `--sandbox auto` a kernel without
  Landlock only cuts the network, and the sandbox kind says so (`unshare-net`).

The report records the sandbox kind, `ext.soma_evals.sandbox_writes` (`workdir` or `anywhere`) and
`ext.soma_evals.runner_code_hash` (verifier, prompt, patch and runner code) so reports are
comparable only with the same scoring code. On Linux reads are not confined (the toolchain needs
them); on macOS reads outside the toolchain homes and hidden directory are denied. Do not keep
secrets readable by the user that runs the suite. `tests/test_sandbox.py` checks all of this on
both systems in CI with an answer that tries to write outside, tamper with existing files, use
symlinks/hardlinks, truncate and connect out. This stops exfiltration and damage by a careless or
hostile answer, not a determined attacker: a hub that scores strangers' weights should run the whole
runner inside a throwaway VM or container.

## Small machines and small models

`--smoke` keeps only tasks whose whole prompt is at most 12,000 characters (about 3,500 tokens): 21 of
the 48 today, the 8 generated tasks plus the smaller real fixes. It is meant for a 16 GB laptop running
a model of 4B parameters or less with an 8k context:

```
evals/soma-eval run --smoke --jobs 1 --max-tokens 2048 --endpoint http://127.0.0.1:8080/v1 --model my-model
```

Verification costs a few seconds of `cargo` per task; the time goes to the model. The smoke subset has
its own suite id (`soma-coding-smoke`) and hash, so its scores never get compared with full runs. The
larger tasks (up to about 80,000 characters of source) need a 32k context and are better run in the
cloud until bigger hardware arrives. `soma-eval list` shows every task's prompt size.

## The report

`run` writes one `soma.eval_report/0.1` document as defined in `CONTRACT.md`: suite id, version,
content hash and visibility; the model and sampling settings; the environment (toolchain, sandbox);
`metrics` (`pass_rate` and `pass_rate/<kind>`); and one row per task. The Soma harness builds a
receipt from a baseline report and a candidate report, so the runner knows nothing about crafts.

The command template the harness expects:

```
evals/soma-eval run --endpoint {endpoint} --model {model} --out {out} --seed {seed}
```

`suite.hash` is a BLAKE3 hash over every task's content (dotfiles and build caches are ignored and
paths are sorted by canonical UTF-8 bytes). Two reports are comparable only if their suite hashes
match; the runner code hash in `ext.soma_evals` records the verifier implementation too. Running a
subset (`--task`) changes the hash and the suite id, on purpose.

## Public and hidden splits

Anyone can train on what they can read. So:

**Public split** (`tasks/public/`, in this repo). For development and for your own local gate. Assume
every public task ends up in someone's training data. A public score is a claim, not proof.

**Hidden split** (held by the hub, never in this repo; commitments are in `HIDDEN_ROTATIONS.md`). Same
format, same runner:

```
SOMA_EVALS_HIDDEN_DIR=/secure/rot-2027-01 evals/soma-eval run --split hidden --rotation 2027-01 ...
```

A hidden report carries the aggregate metrics and the suite hash but no per-task rows, so a score
cannot be used to probe individual tasks. A custom `--suite-dir` requires an explicit `--split`
(or `--rotation`, which implies hidden); `--rotation` is rejected on the public split.

**Rotation.** A hidden set is used for one period, then retired and published:

1. Build the next set from material that did not exist, or was not public, when the submissions were
   trained: `harvest_git.py --since <last rotation>` over fresh commits and private repos, plus new
   generator instances with seeds derived from a hub secret
   (`soma-eval gen frame --secret-env HUB_SECRET --rotation 2027-01 --out ...`).
2. Publish its `suite.hash` before scoring anything. That is a commitment: the set cannot be changed
   afterwards to favour or sink a submission.
3. Score submissions with it during the period.
4. Afterwards, move the tasks into the public split and reveal the secret. Everyone can now check that
   the published hash matches, re-run old reports, and the public suite grows.

Limits worth knowing. Generator families can be learned as a skill even when instances are new; that
is generalisation, and it is why harvested real fixes carry more weight. And 48 tasks is a small suite:
one task is 2.1 points of pass rate, so a gate should ask for a clear margin, not one task's worth.

## Adding tasks

From a repository's history (see `data/README.md`):

```
python3 data/harvest_git.py --repo ~/src/Sex --name xirtus/Sex --out data/candidates/sex.jsonl
evals/soma-eval promote --repo ~/src/Sex --candidates data/candidates/sex.jsonl \
    --out /tmp/new-tasks --repo-name xirtus/Sex --license GPL-3.0-only
```

`promote` keeps only commits that fail before and pass after on your machine. Then read each kept task
and rewrite `prompt.md` by hand: say what is wrong as a user would observe it, give every fact the
hidden tests rely on, and do not give the fix. Commit messages alone are rarely a fair prompt. Of 49
SexOS candidates, 40 validated and all 40 are in the public split with hand-written prompts.

Check a new prompt with a blind solve: give someone (or a strong model) only `prompt.md` and the editable
files, and run their patch against the hidden tests. If a careful solver fails, the prompt is missing a
fact. Files the solver had to open to get it right belong in the task's `context` list. All 27 tasks
added in December 2026 passed this check.

Tasks from one crate are snapshots of the same code at different commits, so a later task's workspace
can contain an earlier task's fix. That is one more reason a public score is a claim, not proof.

From a generator: `evals/soma-eval gen struct-layout --seed 105 --out evals/tasks/public`.

After adding tasks, run `evals/soma-eval validate` and regenerate `data/eval_holdout.tsv`
(`evals/soma-eval holdout > data/eval_holdout.tsv`) so training data keeps away from them.

## Not built yet

- Tasks in crates with dependencies. The harvester only takes crates that build alone and offline.
- Agentic tasks (many turns, tool use). One prompt, one reply for now.

## Tests

```
cd evals && python3 -m unittest discover -s tests
```

The tests run real cargo builds against a mock endpoint, including a patch that tries to compile the
hidden tests away and one that loops forever.

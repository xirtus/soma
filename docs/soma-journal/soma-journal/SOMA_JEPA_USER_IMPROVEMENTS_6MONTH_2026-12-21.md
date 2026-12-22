# Soma — six-month user-facing improvements for a JEPA-curious audience

**Decision memo · 2026-12-21 · Proposal only: no code changed, no new experiment run, CPU-only analysis.**

Scope: what Soma should ship over the next six months so that an outside reader curious about
JEPA (Joint Embedding Predictive Architecture) can land, run a small JEPA-style experiment,
and read the result correctly. This memo proposes user-facing work, not a new capability
claim. Every figure below is quoted from a named repository artefact.

---

## Decision on a page

**Approve W1–W7 now as a 90-day, CPU-only “truthful front door + first runnable step” package.
Authorise the one six-month bet, W8, only at the day-90 gate.**

Soma does not have a JEPA user path today; it has a JEPA research history. A curious outsider
meets conflicting claim status, no CPU entry point, and JEPA experiments that exist only as
GPU-era research wave scripts. The highest-value work is therefore to make the existing record
legible and touchable — not to add another JEPA claim or another training wave.

**What every outward-facing surface must say today**

- **No capability claim is open.** The frozen claim ledger records capability measurement as
  closed; no claim passes its original pre-registered gate. SomaCleanroom v0.2 closed negative
  (descriptive 16-task sample, then a failed fresh replication) and the v0.3 H1 hygiene screen
  was a KILL. (`docs/soma-journal/SOMA_CLAIM_LEDGER_FROZEN_2026-12-21.md`,
  `docs/soma-journal/SOMA_CLAIM_LEDGER_ADDENDUM_2026-12-21.md`,
  `docs/soma-journal/SOMA_CLEANROOM_V0_3_HYGIENE_SCREEN_RESULT_2026-12-21.md`)
- **No credible public-benchmark 1:1 comparison exists.** That is the first line of the
  benchmark posture. Raw Succession v0.2 numbers are verifier-defined and NOT_PROMOTED;
  SomaFuzz-derived oracle-clean numbers are withdrawn; legacy HumanEval/MBPP wave results are
  not 1:1 and not credible. HumanEvalFix-Rust is a frozen pilot design only — baseline-only
  seed 0 was reported in progress at 21:01Z, there is no Soma arm, and no result is in the
  journal yet (`docs/soma-journal/SOMA_BENCHMARK_POSTURE_2026-12-21.md`,
  `docs/soma-journal/HUMANEVALFIX_RUST_PILOT_PREREGISTRATION_2026-12-21.md`,
  `docs/soma-journal/HUMANEVALFIX_RUST_BASELINE_SEED0_PREREG_2026-12-21.md`,
  `docs/soma-journal/SOMA_CONSOLIDATED_HANDOFF.md`).
- **The adjudicated JEPA training result is negative.** J0-01 is a KILL: “close the JEPA
  training line for this route.” DPO-only and visible-token transport tied at 56/80 pooled
  (3W/3L, one-sided McNemar p=0.656). The 360°-JEPA vision probe also failed its geometry
  gate. (`docs/soma-journal/J0_01_CONTROL_REPORT.md`,
  `soma-next/moonshot/j0_01_jepa_controls_summary.json`,
  `docs/soma-journal/COLAB_QUEUE_JEPA_LEAD_MOONSHOTS_NEXT.md`)
- **Internal JEPA evidence is not a capability.** The `t8` JSON records an internal
  active-LLM-JEPA run where held-out retrieval R@1 rose 41.67→91.67, while final held-out
  perplexity was not better (−0.11%). That run is not in the frozen claim ledger and nothing
  here promotes it to a claim. (`soma-next/t8_results.json`,
  `soma-next/t8_llm_jepa_imagination.py`)

---

## 1. What we inspected — the surface a newcomer actually meets

| Surface | What exists | What a JEPA-curious newcomer meets |
|---|---|---|
| Entry docs | Public checkout `soma-repo/README.md` is short and points to `CONTRACT.md`; the working root has **no** `README.md`; `docs/soma-journal/` has 164 Markdown files. | No single current “start here”. The starting document is a file-format contract, and it does not mention JEPA or a first run. |
| Product docs | `soma-repo/packages/soma-harness/README.md`, `soma-repo/packages/mlx-recover/README.md`, `colab-soma/README.md` | Useful narrow docs. The harness README itself says “no training loop, no live fast-weights, no hub client”, needs two OpenAI-compatible endpoints for a gate, and uses keyword/domain craft routing with no embedding triggers. |
| Contract / handbook | `soma-repo/CONTRACT.md`; `soma-repo/packages/mlx-recover/docs/distillery.md`; `soma-repo/packages/soma-harness/soma/handbook.py`; `The .soma Craft & Handbook Architecture.pdf` | Strong core ideas: `.craft` weight deltas vs `.handbook` exact facts; handbook facts have earned levels (`verified`, `consistent`, `unverified`). Those evidence-level ideas are not applied to the repository’s own public claims. |
| Architecture | `soma-next/SOMA_NEXT_ARCHITECTURE.md` | Calls its tables a “Master Empirical Scoreboard (Proven Laws & Boundaries)”, labels tracks “VERIFIED”, and describes a “Stratum-0 JEPA Verifier” — none reconciled to the frozen claim ledger. A newcomer’s first serious document contradicts the honest state. |
| Old web journal | `docs/soma-journal/index.html` | Its metadata still advertises “29 Verified KEEP Breakthroughs”. Clearly historical, clearly easy to misquote. |
| CLI | `soma-repo/packages/soma-harness/soma/cli.py`: `init`, `status`, `verify`, `promote`, `rollback`, `ask`, `log`; Fnords: `plan`, `run`, `status`, `compare`, `calib`, distillery | No eval command, no JEPA command, no experiment runner. `soma promote --verifier "python -m evals.run …"` names an `evals` package that is **absent from the checkout**; the `evals/`, `data/` and `egm/` entries in `soma-repo/README.md` are absent too. |
| Notebooks | `colab-soma/notebooks/00…04` | Server, 48-task eval runner, teacher/sleep, EGM GPU bench, agent bridge — Colab Ultra / A100-H100 workflows. Not a laptop first-run and not a JEPA tutorial. |
| JEPA artefacts | 11 `*jepa*.py` wave scripts / 20 `*jepa*` files under `soma-next/moonshot/`; `soma-next/t8_llm_jepa_imagination.py`; `soma-next/t1_zero_step_hypernet.py`; `docs/soma-journal/J0_01_CONTROL_REPORT.md` | No index, no status column, no CPU entry point, several meanings of “JEPA”. The best single artefact is a negative result, and you must already know its name to find it. |

**Consequences.** (a) A reader cannot tell which claims are current, so the honest record is
losing to the stale one. (b) Even a convinced reader cannot do anything in the first ten
minutes. (c) The material that would teach the most — the J0-01 controls — is the least
accessible item in the repository.

---

## 2. The JEPA-curious user path — today, blockers, after

| Step | Today | What blocks them now | Fixed by |
|---|---|---|---|
| **0. Land** | `soma-repo/README.md` → `CONTRACT.md`; the loudest JEPA sentences are in an architecture document and an old web journal. | No start page; current status is buried and contradicted by stale “VERIFIED” pages. | W1, W4 |
| **1. Locate the JEPA work** | `grep -ril jepa` returns ~14 experiment families. “JEPA” means 360°-JEPA visible-token transport (KILL), a 360°-JEPA vision probe (geometry gate failed), LLM-JEPA (`t8`, internal mixed), ProtoJepaHyperNet (`t1`, MLX), and a “Stratum-0 JEPA Verifier” in architecture prose. The 280–294 wave KEEPs are superseded by J0-01’s KILL but have no banner. | No register, no glossary, no status label; killed and live lines look alike. | W5 |
| **2. Run a first small JEPA-style experiment** | `soma` has no JEPA command. Wave scripts need GPU-era stacks, local Qwen checkpoints, teacher hidden states, or MLX. `t8` hard-codes `Qwen/Qwen2.5-Coder-0.5B` with `local_files_only=True` and prefers MPS; J0-01 needs 1.5B/3B state and trained adapters; `t1` is MLX. No requirements file, no CPU path. | No small, CPU, self-contained experiment; every door needs a GPU, a model download, or a paper. | W2 |
| **3. Understand a result** | A Markdown table in the J0 report, or a JSON dump. Nothing explains why a tie kills the transport claim, nor why retrieval R@1 and held-out PPL can move in opposite directions. Per-task booleans exist in the J0 result JSONs but no code recomputes them. | No reading guide; no CPU replay; representation metric is easy to mistake for capability. | W3, W5 |
| **4. Try the Soma harness itself** | `soma-harness` quickstart needs two OpenAI-compatible servers; the example verifier command points at a missing `evals` package; only end-to-end notebooks are Colab Ultra. | Broken reference paths; no CPU hello-world; no expectation of what a first gate looks like. | W6 |
| **5. Go further / contribute** | Reopen rules are prose inside a journal file; no experiment-card template; no active registry; killed lines are easy to re-run. | No lightweight pre-registration workflow; no machine-checkable controls. | W7 then W8 |

### The 20-minute path these improvements would buy

1. Land on a root `README.md` whose first block is the current status and a link to
   `docs/START_HERE.md`.
2. Choose “Run the CPU JEPA lab”, `pip install -e labs/jepa_lab` (NumPy only) and run the
   single documented command with a fixed seed. Under two minutes on a laptop CPU it writes
   `run.json` and prints a readout: representation-collapse check (per-dimension variance and
   effective rank), held-out linear-probe score, and an explicit “synthetic demo, not a
   capability claim” banner. The user can turn one knob (e.g. remove the stop-grad/EMA target)
   and watch the representation collapse — the point of the exercise.
3. Open the one-page reading guide. Learn the difference between a representation metric, a
   task score, and a capability claim, using the `t8` mixed result as the example.
4. Run `python scripts/jepa/replay_j0_01.py` on CPU and watch the published KILL be
   recomputed from the stored per-task booleans.
5. Optionally follow `examples/hello_soma/` to `soma init → ask → promote → rollback` with a
   bundled mock endpoint or a local OpenAI-compatible server.
6. If inspired: fill an experiment card and run `claim_lint` before claiming anything.

---

## 3. The eight improvements, in priority order

Each block gives who it helps, current → after journey, the concrete deliverable, effort/risk,
and the evidence it is based on.

### W1 — One truthful front door and a claim-status strip (S, low risk)

**Who:** every newcomer, especially the JEPA-curious; maintainers answering “what can Soma
claim?”; anyone who might quote a number.

**Today → after:** A visitor finds no root README, then a short package README that leads to a
format contract, then an architecture scoreboard marked “VERIFIED” and a web journal promoting
“29 Verified KEEP Breakthroughs”. The frozen ledger they do not see says capability
measurement is closed. After: a one-screen root `README.md` — what Soma is in three
sentences, three clickable paths (status / run the CPU JEPA lab / install the harness) and a
status box whose source is the frozen ledger. Every historical page that could be misquoted
starts with a dated `HISTORICAL — not a current claim` banner and a link to that status.

**Deliverable:** root `README.md`; `docs/START_HERE.md`; dated top-of-file banners on at least
`soma-next/SOMA_NEXT_ARCHITECTURE.md`, `docs/soma-journal/index.html` (or a warning block
above the old journal), and the old discovery reports that make JEPA claims; one link-check
test. One canonical block, reused everywhere: “capability measurement is closed; no capability
claim passes its original gate; no credible public-benchmark 1:1 comparison exists.”

**Effort/risk:** S — editorial, ~1–2 days — and low risk, provided every sentence points to
`SOMA_CLAIM_LEDGER_FROZEN_2026-12-21.md` rather than paraphrasing from memory. The only real
risk is drift; the fix is a single source of truth and a link check.

**Evidence:** no root README in the workspace listing; `soma-repo/README.md` (13 lines, points
to `CONTRACT.md`); `soma-next/SOMA_NEXT_ARCHITECTURE.md` lines 15, 55, 75, 182;
`docs/soma-journal/index.html` metadata line 7; ledger line 3; benchmark posture line 5.

**Acceptance:** five outside readers, given 60 seconds, correctly answer “is there an open
capability claim?” and can name one safe next step. (Proposed usability test, not a benchmark.)

### W2 — `jepa_lab`: a CPU-only JEPA-style experiment you can finish in 20 minutes (M, medium risk)

**Who:** JEPA-curious engineers, students and researchers without a GPU; meet-up or classroom
demonstrators; anyone who wants to understand what a joint-embedding predictive objective is
without first downloading a language model.

**Today → after:** There is no CPU JEPA path. `soma` has seven commands and none starts an
experiment. The closest demonstrations are `soma-next/t8_llm_jepa_imagination.py` (loads a
local Qwen weights cache, prefers MPS), `soma-next/moonshot/experiment_j0_01_jepa_controls.py`
(1.5B student + 3B teacher states) and `soma-next/t1_zero_step_hypernet.py` (MLX). After: a new,
separate `labs/jepa_lab/` — NumPy only — runs a deterministic synthetic two-view task: a tiny
context encoder and target encoder (EMA or stop-gradient), a predictor that maps context
embeddings to target embeddings, and an anti-collapse diagnostic. It compares against a
pixel-reconstruction baseline and writes a JSON result card. A short worksheet asks the user
to change one setting and observe collapse. The default banner, in both terminal and JSON, is
`SYNTHETIC DEMO — NOT A SOMA CAPABILITY CLAIM`.

**Deliverable:** `labs/jepa_lab/{README.md,run.py,requirements.txt,expected_run.json}`;
deterministic seed; one command under two minutes on a laptop CPU; a short reading guide
(W3/W5 overlap); a CI test that reproduces the expected numbers on a fixed environment. No
network, no model download, no GPU. Explicitly *not* a benchmark and not a leaderboard.

**Effort/risk:** M — ~5–8 engineer-days. Risk: medium — a pedagogical toy is easily quoted as
evidence, and a badly designed toy teaches the wrong thing. Mitigations: keep it synthetic and
small; put the “not a claim” banner in machine-readable output; forbid leaderboard entry; label
the probe score a *demo metric*; pre-register the toy’s evaluation settings so a lucky seed
cannot be presented as a finding.

**Evidence:** `soma-repo/packages/soma-harness/soma/cli.py` (only init/status/verify/promote/
rollback/ask/log); `soma-next/t8_llm_jepa_imagination.py` (`local_files_only=True`, MPS
preference); `soma-next/moonshot/experiment_j0_01_jepa_controls.py`;
`soma-next/t1_zero_step_hypernet.py`; `docs/soma-journal/J0_01_CONTROL_REPORT.md`.

### W3 — “Replay the kill”: recompute J0-01 from receipts on CPU (S, low risk)

**Who:** skeptics and newcomers who want to see what an honest Soma JEPA result looks like;
reviewers; anyone teaching experimental controls.

**Today → after:** You must trust a Markdown table. The per-task boolean arrays
(`{greedy, bo4}` per task, seed, arm, skill) are in
`soma-next/moonshot/j0_01_str_s101_results.json`, `j0_01_str_s202_results.json` and
`j0_01_other_skills_results.json`, and the summary is in
`j0_01_jepa_controls_summary.json`; nothing recomputes them. After:
`python scripts/jepa/replay_j0_01.py` (standard library only) recomputes per-skill totals,
pooled pair counts and the one-sided McNemar p-values from the booleans, compares them with
the published summary, and exits non-zero on any mismatch. `docs/jepa/J0_01_REPLAY.md` explains
the arms, the pre-registered kill gate, and why “DPO-only ties transport” ends the claim.

**Deliverable:** the replay script (~150 lines), a test that runs in under five seconds, a
short README and a link from `docs/START_HERE.md`. No model, no network.

**Effort/risk:** S — ~1–2 days — low. This is the best credibility-per-hour artefact in the
package: it turns a negative result into a reusable lesson.

**Evidence:** `docs/soma-journal/J0_01_CONTROL_REPORT.md` (verdict line 3, protocol, results
table); `soma-next/moonshot/j0_01_jepa_controls_summary.json` (`verdict: KILL`); the three
per-seed/per-skill result JSONs.

### W4 — A benchmark status board at the front door (S, low risk)

**Who:** outside evaluators, journalists, users deciding whether Soma is credible, and
maintainers who need one permitted sentence about performance.

**Today → after:** The benchmark state lives in a long journal memo; old headline numbers crop
up elsewhere; no public 1:1 comparison exists. After: a one-page root `BENCHMARKS.md` with a
single table — item, n, status, what may be said, what may not — plus the exact “safe
paragraph” copied from the benchmark posture §6. Rows: “public benchmark comparison — none”;
“Succession v0.2 — raw verifier-defined numbers only, NOT_PROMOTED”; “SomaCleanroom v0.2 —
closed negative after failed replication”; “SomaFuzz oracle-clean — withdrawn”; “HumanEvalFix-
Rust — frozen pilot, baseline only, no Soma arm, no result”. It also states what a fair run
would require, linking the posture’s ten-point protocol.

**Deliverable:** `BENCHMARKS.md` at the root; three reusable sentences; PR-template checklist
(“does this number have a ledger status?”); a link from W1. No new benchmark run is part of
this item.

**Effort/risk:** S — ~1–3 days of careful copying and sign-off — low. Copy the posture’s
wording rather than paraphrasing; paraphrases are how a “not a claim” becomes a claim.

**Evidence:** `docs/soma-journal/SOMA_BENCHMARK_POSTURE_2026-12-21.md` §1 (what exists),
§1.2 (withdrawn), §2 (legacy wave caveats), §3 (ten-point fair protocol), §6 (safe paragraph);
`SOMA_CLAIM_LEDGER_FROZEN_2026-12-21.md`; `HUMANEVALFIX_RUST_PILOT_PREREGISTRATION_2026-12-21.md`;
`HUMANEVALFIX_RUST_BASELINE_SEED0_PREREG_2026-12-21.md`.

### W5 — JEPA evidence register and glossary (S, low risk)

**Who:** external researchers and contributors deciding whether to engage; maintainers
answering “does Soma use JEPA?”; a writer who needs the line between design prose and result.

**Today → after:** JEPA is at least five different things in this repository, with no map.
After: `docs/jepa/README.md` with one row per line — idea, code path, hardware, evidence
artefact, status (`KILL`, `PILOT-ONLY`, `INTERNAL-NOT-A-CLAIM`, `UNRUN`, `CLAIM-CLOSED`), the
open question — and `docs/jepa/GLOSSARY.md` explaining joint-embedding prediction vs
reconstruction, stop-gradient/EMA targets, representation collapse, linear probing, and what
“the Stratum-0 JEPA Verifier” does (or does not) denote. A result-number rule: no number
appears without its status and evidence path.

Suggested register content: 360°-JEPA visible-token transport → J0-01 KILL; 360°-JEPA vision
probe → failed geometry gate; LLM-JEPA `t8` → internal mixed (retrieval up, held-out PPL not
better), not in claim ledger; ProtoJepaHyperNet `t1` → internal MLX; “Stratum-0 JEPA
Verifier” → architecture prose, not in the installable harness or claim ledger.

**Deliverable:** the two short pages (≤2 pages), status labels applied to the individual JEPA
reports, link check. Optional small improvement: borrow the handbook’s evidence-level idea
(`verified` / `consistent` / `unverified`, `distillery.md`) for the register’s status column.

**Effort/risk:** S — ~2 days — low. The risk is letting it become an advocacy page; each row
must link to its evidence and carry a status.

**Evidence:** `docs/soma-journal/J0_01_CONTROL_REPORT.md`;
`soma-next/moonshot/wave283_360jepa_probe_results.json` and the geometry-gate note in
`docs/soma-journal/COLAB_QUEUE_JEPA_LEAD_MOONSHOTS_NEXT.md` (and
`GEMINI_LEADS_TO_MOONSHOTS_ADDENDUM_DEC19.md`); `soma-next/t8_results.json`;
`soma-next/t1_results.json`; `soma-next/SOMA_NEXT_ARCHITECTURE.md` lines 74–75, 182.

### W6 — “Hello Soma” CPU quickstart, and repair the dead `evals/` reference (M, medium risk)

**Who:** anyone who wants to try the product Soma actually claims to be — the harness loop —
before the JEPA lab; contributors setting up a dev environment.

**Today → after:** `soma-repo/README.md` lists `evals/`, `data/` and `egm/` (not in the
checkout), and the documented verifier command `python -m evals.run --endpoint … --out …`
cannot run because that package does not exist. The harness README is candid: it has no
training loop, needs two servers for a gate, and routing is keyword/domain only. The only
end-to-end notebook route is Colab Ultra. After: `examples/hello_soma/` walks a CPU user
through `soma init` → `soma ask` → a bundled verifier → `soma promote` → `soma rollback` with
a deterministic mock OpenAI endpoint (clearly labelled “no LLM”) and an optional local
llama.cpp/Ollama variant. `docs/QUICKSTART_CPU.md` is the landing link.

**Deliverable:** `examples/hello_soma/{README.md,verifier.py,models.toml,expected/}`; a fixed
`soma-repo/README.md` that either ships the referenced pieces or says “not in this
repository”; a CI smoke test using only the standard library. A page that states the v0.1
limits plainly.

**Effort/risk:** M — ~5–8 engineer-days — medium, because it must actually run end to end and
must not imply a capability, training loop, or live adaptation the harness does not have.

**Evidence:** `soma-repo/README.md` lines 10–11; absence of `evals/` from the checkout
(`git ls-files` has no `evals/`, `data/`, `egm/`); `soma-repo/packages/soma-harness/README.md`
quickstart and “Limits in v0.1”; `soma-repo/packages/soma-harness/soma/cli.py`;
`colab-soma/README.md`.

### W7 — Experiment card + `claim_lint`, so the next JEPA experiment cannot repeat waves 280–294 (S, low risk)

**Who:** contributors proposing JEPA work, reviewers/maintainers, external collaborators, the
next lead who inherits the queue.

**Today → after:** The ledger’s reopen conditions are prose in one journal file; J0-01’s
controls (DPO-only, shuffled correspondence, uniform weights, masked target, two seeds) had to
be added after the wave runs had already produced “KEEP” labels. After: every new experiment
directory has a `card.yaml`: question, mechanism, baseline, required controls, dataset hash,
seeds, n, primary metric, kill threshold, hardware, expected cost, claim class
(`exploratory` / `diagnostic` / `claim-seeking`), evidence paths, pre-registration hash.
`python scripts/claim_lint.py <dir>` exits non-zero when a required field is missing; a
claim-seeking card without a frozen pre-registration hash is invalid; no card may print
“KEEP” without a baseline and a control.

**Deliverable:** template, JSON schema, a ~200-line standard-library linter, three worked
cards (J0-01 filled as KILL; `t8` as internal, not a claim; one unrun idea), CI test, and a
short `docs/jepa/EXPERIMENTS.md` with the reopen conditions quoted from the ledger.

**Effort/risk:** S — ~2–3 days — low. It does not change the science; it makes the existing
standard the default.

**Evidence:** `SOMA_CLAIM_LEDGER_FROZEN_2026-12-21.md` “Reopen conditions (all required)”;
`J0_01_CONTROL_REPORT.md` (the arms and caveats);
`docs/soma-journal/COLAB_QUEUE_JEPA_LEAD_MOONSHOTS_NEXT.md` (“every positive run also used
Null-Space DPO … no DPO-only arm … only one seed”); `SOMA_CONSOLIDATED_HANDOFF.md` (“do not
rerun killed lines”).

### W8 — Six-month bet: one CPU-first, pre-registered JEPA probe an outsider can reproduce (L, high risk)

**Who:** advanced JEPA-curious researchers and evaluators; Soma’s credibility with people who
will not accept a toy as evidence.

**Today → after:** There is no controlled, runnable, public JEPA experiment. After: one frozen
`jepa_probe_v0` protocol — one small open model, one declared JEPA-style auxiliary objective
toggled on/off, a CE-only baseline plus a matched auxiliary/DPO control, a pre-registered seed
list and task set, the same prompt and budget for both arms, per-task receipts, and a kill
threshold frozen before generation. One command reproduces the scoring from saved receipts.
The public result card is written before the result: if the gate fails it says **no claim**
and reports the negative; it never gets retuned into a win.

**Deliverable:** `labs/jepa_probe/` — `PREREG.md` with SHA, config, runner, per-task results,
result card and an independent reviewer’s sign-off. It is a representation/behaviour
diagnostic, not a capability claim; any promotion beyond that needs the frozen ledger’s
reopen conditions (independently authored spec/benchmark, blind adjudication, pre-registered
cheap kill, no SomaFuzz gate, one-shot stop/go). If CPU cannot run it within a declared
budget, that is a separate budget decision, not a silent GPU dependency.

**Effort/risk:** L — months 4–6 — high risk. Prior evidence points the wrong way: J0-01 KILL;
`t8` mixed; the 360°-JEPA probe failed its geometry gate. Do not start it before W1–W7 are
shipped, or without an independent reviewer.

**Evidence:** `J0_01_CONTROL_REPORT.md`; `soma-next/t8_results.json`;
`SOMA_CLAIM_LEDGER_FROZEN_2026-12-21.md` reopen conditions;
`SOMA_BENCHMARK_POSTURE_2026-12-21.md` §3 (fair-comparison protocol, budget matching, seeds,
per-task reporting, contamination screen).

---

## 4. Impact × effort scorecard

Impact is a judgement (1–5), not a measurement; effort and risk are S/M/L estimates.

| # | Improvement | Impact | Effort | Risk | Horizon | Call |
|---|---|---:|---|---|---|---|
| W1 | Truthful front door + claim-status strip | 5 | S | Low | 0–30 days | Do first |
| W2 | `jepa_lab` CPU-only experiment | 5 | M | Medium | 30–90 days | Commit |
| W3 | Replay J0-01 from receipts | 4 | S | Low | 0–30 days | Do now |
| W4 | Benchmark status board | 4 | S | Low | 0–30 days | Do now |
| W5 | JEPA register + glossary | 4 | S | Low | 0–45 days | Do now |
| W6 | Hello Soma CPU quickstart; fix `evals/` | 4 | M | Medium | 30–90 days | Commit |
| W7 | Experiment card + `claim_lint` | 3 | S | Low | 30–75 days | Commit |
| W8 | Pre-registered, CPU-first JEPA probe | 4 | L | High | 90–180 days | Conditional bet |

**Reading the matrix:** four high-impact / small-effort items (W1, W3, W4, W5) are this
quarter’s no-brainers. The two medium items (W2, W6) deliver the actual “I tried it” moment.
W7 is cheap insurance. W8 is the only item that produces new research evidence — and it is the
only one that must wait.

---

## 5. Quick wins (0–90 days) vs the six-month bet

### 0–45 days — “stop misleading, start orienting” (all CPU, no model runs)

- **W1** root README, `docs/START_HERE.md`, banners; link check.
- **W3** J0-01 replay script + one-page explanation + test.
- **W4** `BENCHMARKS.md` using the posture’s safe wording.
- **W5** JEPA register/glossary (can follow W1 by a week).
- **W7** template/linter can start now; complete by day 75.

Indicative effort: ~7–10 engineer-days for these, largely editorial and test writing. No new
capability claims are produced; nothing here needs a GPU.

### 30–90 days — “make the first step real”

- **W2** `jepa_lab`: NumPy-only, deterministic, CPU, <2 min run, machine-readable
  “demo, not a claim” banner.
- **W6** `examples/hello_soma`: CPU hello path and repaired README links, CI smoke test.
- **W7** close out: registry + three worked cards, all linked from the front door.

**Day-90 acceptance — the gate for W8**

1. W1–W7 shipped and link-checked; all old JEPA/claim-bearing pages carry status banners.
2. At least five outside users (not authors) complete the CPU lab using only the docs; at
   least one reproduces the JSON result; at least two independently run the J0 replay.
3. The quickstart is CI-tested on a clean CPU environment and `examples/hello_soma` completes
   init → ask → gate → rollback.
4. W8 has an independent reviewer, a written pre-registration with SHA, and a declared
   hardware/budget plan that fits CPU-first or an explicitly approved exception.
5. No new capability claim has been published in the 90 days.

**If any of 1–3 fails, do not start W8.** Fix adoption first. If the JEPA probe idea cannot
clear all five, publish the failure and stop; do not substitute a larger GPU run.

### 90–180 days — the single bet

**W8 only**, with a frozen protocol, a cheap pre-registered kill, and a public result card.
Outcomes may be KILL, null, or (only if the pre-registered gate passes and survives review) a
bounded diagnostic finding. Success for the programme is *credible replication*, not a
positive number. A negative W8 result is still a useful outcome and should stay published.
No second JEPA line starts before this one closes.

---

## 6. What not to do

- **Do not announce or imply a JEPA capability claim.** The ledger says capability
  measurement is closed; the only adjudicated JEPA training result is a KILL; the internal
  `t8` result is mixed and not claim-ledger-reviewed.
- **Do not rerun J0-01, waves 280–294, or another transport variant unchanged.** “Do not
  reopen without a new mechanism” is the recorded state; re-running a killed line with a new
  seed is not new evidence.
- **Do not quote withdrawn or superseded numbers.** SomaFuzz-gate oracle-clean numbers are
  withdrawn. Legacy HumanEval/MBPP cascade headlines are not 1:1. Never compare new scores
  with the superseded 427/448 run; the hardened verifier gives a different baseline and the
  capability programme is closed. Use the posture’s “do not say / say instead” table.
- **Do not ship a leaderboard, a “Soma beats X” page, or a public “JEPA results” table from a
  toy, a single seed, or an internal run.** Also do not present the old website’s “29
  Verified KEEP Breakthroughs” or the architecture scoreboard as current.
- **Do not spend money on a new JEPA platform, GPU fleet, or headline benchmark run before
  the front door and the CPU path exist.** The bottleneck is legibility and first-run
  friction, not compute.
- **Do not expose the “Stratum-0 JEPA Verifier” as a product feature** until there is a
  runnable artefact and evidence outside architecture prose; it is not in the claim ledger
  or the installable harness.
- **Do not let the toy stand in for evidence.** No “latent-prediction beats pixels on the
  synthetic set, therefore Soma works” posts. Label it a teaching demo in the terminal, the
  JSON, and the README.
- **Do not reopen the capability programme to get a launch.** The five frozen reopen
  conditions are all required; a stronger landing page is not one of them.

---

## 7. Honest limits and claim posture

- **This memo asserts no capability improvement.** It proposes how to present and let people
  try a JEPA-related research area. The adjudicated local training comparison, J0-01, is
  negative; the 360°-JEPA geometry probe failed; `t8`’s representation metrics moved but its
  held-out perplexity did not improve; none of these is a capability claim.
- **No credible public-benchmark 1:1 comparison exists.** Read
  `docs/soma-journal/SOMA_BENCHMARK_POSTURE_2026-12-21.md` §6 for the exact permitted
  paragraph, the withdrawn claims, and the “do not say” table. Quoting raw Succession v0.2
  harness numbers without their status is misleading; quoting SomaFuzz oracle-clean numbers
  is citing withdrawn work; legacy HumanEval/MBPP wave numbers are not 1:1 and are not
  credible. HumanEvalFix-Rust is a frozen baseline-only pilot, not a result.
- **State is dated.** The claim ledger is frozen 2026-12-21 12:52Z; the addendum (19:45Z)
  records the cleanroom closure, H1 KILL, and “no positive capability claim is open”. Re-read
  the ledger before repeating status in any future document. Cleanroom claims are closed.
- **No new measurements were run for this memo; no numbers were invented.** The figures
  quoted (J0-01 56/80, 3W/3L, p=0.656; `t8` 41.67→91.67 retrieval and −0.11% final PPL) come
  from the cited artefacts and keep their original status. Impact scores are judgements.
- **Limits of the proposals.** The effort estimates are one-engineer guesses; the acceptance
  checks are proposed, not measured; no outside-user study has been done. A CPU toy cannot
  validate a research direction — it can only teach the concept and make the repository
  honest about what it does and does not know. W8 is a bet that may fail; its purpose is a
  credible answer, not a positive one.
- **What this memo does not decide:** whether JEPA should be a larger part of Soma’s
  research. It decides the user-facing surface for the next six months given the record as
  of 2026-12-21. If the claim ledger reopens with a passing claim, this prioritisation
  should be revisited.

---

## Primary evidence index

- Claim state: `docs/soma-journal/SOMA_CLAIM_LEDGER_FROZEN_2026-12-21.md`,
  `docs/soma-journal/SOMA_CLAIM_LEDGER_ADDENDUM_2026-12-21.md`,
  `docs/soma-journal/SOMA_CLEANROOM_V0_3_HYGIENE_SCREEN_RESULT_2026-12-21.md`
- Benchmark posture and pilot: `docs/soma-journal/SOMA_BENCHMARK_POSTURE_2026-12-21.md`,
  `docs/soma-journal/HUMANEVALFIX_RUST_PILOT_PREREGISTRATION_2026-12-21.md`,
  `docs/soma-journal/HUMANEVALFIX_RUST_BASELINE_SEED0_PREREG_2026-12-21.md`
- JEPA negative result and controls: `docs/soma-journal/J0_01_CONTROL_REPORT.md`,
  `soma-next/moonshot/j0_01_*_results.json`, `j0_01_jepa_controls_summary.json`
- JEPA probe and audit context: `docs/soma-journal/COLAB_QUEUE_JEPA_LEAD_MOONSHOTS_NEXT.md`,
  `docs/soma-journal/GEMINI_LEADS_TO_MOONSHOTS_ADDENDUM_DEC19.md`,
  `docs/soma-journal/GEMINI_FINDINGS_AUDIT_AND_BUILD_PLAN_DEC19.md`
- Internal (not claim-ledger) JEPA results: `soma-next/t8_results.json`,
  `soma-next/t8_llm_jepa_imagination.py`, `soma-next/t1_zero_step_hypernet.py`,
  `soma-next/t1_results.json`
- Architecture and stale claims: `soma-next/SOMA_NEXT_ARCHITECTURE.md`,
  `docs/soma-journal/index.html`, `soma-next/SOMA_DEC12_DISCOVERIES_REPORT.md`
- Product surface: `soma-repo/README.md`, `soma-repo/CONTRACT.md`,
  `soma-repo/packages/soma-harness/README.md`, `soma-repo/packages/soma-harness/soma/cli.py`,
  `soma-repo/packages/soma-harness/soma/handbook.py`,
  `soma-repo/packages/mlx-recover/README.md`,
  `soma-repo/packages/mlx-recover/docs/distillery.md`, `colab-soma/README.md`,
  `colab-soma/notebooks/00_colab_soma_server.ipynb` … `04_colab_agent_bridge.ipynb`

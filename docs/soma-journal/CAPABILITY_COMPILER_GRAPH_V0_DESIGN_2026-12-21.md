# Capability Compiler Graph v0 — eval-first development probe (pre-registration)

**Date:** 2026-12-21. **Status:** design + CPU preflight only. **No model was
called, no GPU/Colab session was touched, no existing file was modified.**
**New files:** this design,
[experiment_capability_compiler_graph_v0.py](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/experiment_capability_compiler_graph_v0.py),
[capability_compiler_graph_v0_protocol.json](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/capability_compiler_graph_v0_protocol.json),
[capability_compiler_graph_v0_preflight.log](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/capability_compiler_graph_v0_preflight.log),
[capability_compiler_graph_v0_results.reference_check.json](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/capability_compiler_graph_v0_results.reference_check.json).

**Moonshot.** Capability Compiler from the Google Model Specializer note
([Model Specializer report](/Users/xmacbookm5/Projects/soma/.soma-colab-runtime/issue70_model_specializer_report_2026-12-21.md)):
one capability request → a ruled, receipted skill pack. Eval first; untuned
baseline; then only the cheapest winning intervention among prompt, memory,
tool policy, routing, verifier, or `.craft` delta. This is the first narrow
specialization probe in the new-mechanism list of
[NEXT_MOONSHOTS_POST_AUDIT_2026-12-21.md](/Users/xmacbookm5/Projects/soma/docs/soma-journal/NEXT_MOONSHOTS_POST_AUDIT_2026-12-21.md)
(section 3).

**Bottom line.** A frozen 40-task **graph_bfs_c99** dev panel (Succession v0.1 +
v0.2, **both consumed → exploratory only**) is evaluated for a frozen v4.12
**Stage-1 1.5B greedy** baseline and four comparators: a token-matched
**prompt-neutral control** and **three cheap interventions** (boundary checklist
prompt; pre-answer self-plan prompt; route to the adjacent `dsu_graph_c99`
cartridge). The primary endpoint is **oracle-clean solves**, using the SomaFuzz
v0.1 graph oracles. A pre-registered gate promotes one intervention only if it
strictly beats baseline in oracle-clean solves, has **zero losses** and **no new
false accepts** (and, for a prompt intervention, also beats the neutral control).
A PASS **only unlocks a required fresh replication** on newly minted graph
tasks. No capability claim before that. No training, no weights, no new data.

## 0. What is new here (and what this is not)

- **New mechanism:** eval-first capability specialization on a frozen panel:
  freeze the baseline and three cheap candidate interventions, grade by an
  independent oracle, and let a pre-registered gate decide whether the capability
  is worth a fresh panel at all. The v0 deliverable is the **protocol + receipts**;
  the eventual "skill pack" would be the one promoted prompt/route delta with its
  data card and gate receipts. Nothing is signed or promoted unless the dev gate
  passes and a fresh replication confirms it.
- **Not SomaCross:** no alternate-candidate fallback ordering, no "try arms until
  one harness-pass" acceptance, no reopening the SomaCross line. Each arm is a
  fixed, pre-declared policy. I3 is a one-cohort route override, not a fallback.
- **Not SomaJury/SomaFuzz:** no ensemble acceptance, no new verifier, no active
  fuzzing. SomaFuzz v0.1 graph code is reused read-only as the oracle.
- **Not training:** no weight updates, no SFT, no `.craft`/cart creation, no data
  generation. No training occurs before (or after) the eval in v0.

## 1. Why graph_bfs_c99 (the evidence)

| cohort | graph tasks | full v4.12 final pass (base rung) | Stage-1 greedy pass | SomaFuzz accepted-graph clean |
|---|---:|---:|---:|---:|
| Succession v0.1 | 20 (5 issues × 4 rungs) | 6/20 = 30% (base 1/5) | **1/20** | **6/6 CLEAN** (5 GCC-only, no Clang sanitizer) |
| Succession v0.2 | 20 | 6/20 = 30% (base 2/5) | **0/20** | **6/6 CLEAN** (3 GCC-only) |
| **combined** | **40** | **12/40** | **1/40** | **12/12** |

- The weakest family in both consumed sealed evaluations: graph_bfs_c99 base
  rung **1/5** in v0.1 and **2/5** in v0.2
  ([v0.1 result](/Users/xmacbookm5/Projects/soma/docs/soma-journal/SUCCESSION_V01_RESULT_2026-12-21.md),
  [v0.2 result](/Users/xmacbookm5/Projects/soma/docs/soma-journal/SUCCESSION_V02_RESULT_2026-12-21.md)).
- The v0.1 and v0.2 oracle audits show **6/6** accepted graph answers are
  oracle-clean in each cohort → the graph failures are **model weakness, not
  harness leniency**; there is no graph false-accept pool to fix
  ([v0.1 audit](/Users/xmacbookm5/Projects/soma/docs/soma-journal/SOMAFUZZ_V01_AUDIT_2026-12-21.md),
  [v0.2 audit](/Users/xmacbookm5/Projects/soma/docs/soma-journal/SOMAFUZZ_V02_AUDIT_2026-12-21.md),
  [v0.2 correction](/Users/xmacbookm5/Projects/soma/docs/soma-journal/SUCCESSION_V02_ORACLE_CORRECTION_2026-12-21.md)).
- The lead's numbers and the consumed ledgers agree: all 40 graph tasks had
  `routed_arm_stage1 == graph_bfs_c99`; v0.1 stage-1 greedy passed only
  `SX1-05/invariant`, v0.2 none. (Read-only check printed by the preflight when
  the ledgers are present.)
- Oracle caveat carried forward: the graph answers were CLEAN under GCC (and
  Clang where it compiled); several were **GCC-extension-only** (nested `dfs`,
  implicit declaration). This probe records `sanitizer_covered` and exact
  compiler versions rather than hiding that.

The policy under test is **frozen v4.12 Stage-1 greedy 1.5B state**, not the full
cascade: the panel has very few Stage-1 passes, so it is a strict screen of the
first decision point. The full cascade (Stage-1 greedy + 3-sample retry +
Stage-2 3B 4 turns) scored 12/40 graph accepts; that is **context only**, not the
baseline of this run (see §4).

## 2. Frozen dev panel (consumed → exploratory only)

`panel` = every Succession v0.1 or v0.2 task with `family == "graph_bfs_c99"`:
**40 tasks, 10 issues, 4 rungs each**. Rungs: `base`, `invariant`, `coverage`,
`silent_change` (10 each); versions v01 20 + v02 20.

| version | issue | oracle kind (SomaFuzz v0.1) |
|---|---|---|
| v0.1 | SX1-04, SX1-05, SX1-06, SX1-13, SX1-17 | has_cycle, count_reachable, flood_fill, bfs_farthest, count_components |
| v0.2 | SX2-08, SX2-11, SX2-28, SX2-31, SX2-34 | bfs_farthest, count_reachable, flood_fill, count_components, has_cycle |

- The rung selects the oracle variant: `base`/`invariant`/`coverage` use the
  **normal** prompt spec, `silent_change` uses the **silent** spec (e.g. acyclic
  instead of cycle, exclude `src`, largest-index tie, 8-connected, only
  components of size ≥ 2). Both the prompt text and the oracle follow the rung.
- **Panel is consumed**: v0.1 and v0.2 were used for evaluation and their
  accepted answers were audited. No unbiased claim can be made from it. Fresh
  replication is required before any claim.
- Frozen panel sha256: `fb11f41036a9b60562e5b6c243248da7e2c8afbb396b3c2f771a6c352470cb4c`
  (over task_id, version, issue_id, rung, oracle kind, variant, prompt sha).
  Inputs pinned by sha256: v0.1 tasks `1f88addc…`, v0.2 tasks `f671d389…`.
- 40 tasks = 10 issues × 4 rungs; the rungs are correlated copies. **n=40 is not
  40 independent issues** and the screen has low power.

## 3. Oracle-clean scoring (reused, not reinvented)

Oracle source: **SomaFuzz v0.1 graph oracle code** in
[experiment_somafuzz_v01_audit.py](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/experiment_somafuzz_v01_audit.py)
(read-only import; module sha `cd46a7ba…`; its `experiment_somafuzz_v0.py`
helper sha `eedc364f…`). All five graph kinds and generators are the ones used
in the v0.1/v0.2 graph audits. No harness text is consulted by the oracle.

- Seed / size: `DEFAULT_SEED = 20261221`, `n_random = 80` — the same formula
  `"%d:%s:%s" % (DEFAULT_SEED, issue_id, variant)` as the SomaFuzz audits →
  **same graph corpora**. 20 (issue, variant) corpora, **2,882 distinct cases**,
  **5,768 task-corpus cases per arm** (each issue: 3 normal-rung tasks + 1
  silent task).
- Oracle selftests: **218/218** pass in the preflight.
- Reference check (new CPU receipt, `--reference-check`): all **40/40**
  `reference_solution_c` pass the graph oracle CLEAN in the three audit modes
  (33.5 s on this Mac; actual compiler versions recorded).
- Modes (same shapes as SomaFuzz): `clang_O2 (-std=c99 -O2
  -Wno-implicit-function-declaration)`, `gcc15_O2` (or `gcc_O2` + actual
  path/version recorded when gcc-15 is absent, as on a T4), `clang_san
  (-O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all)`. Verdict order
  is SomaFuzz's: VALUE_WRONG > TIMEOUT > CRASH_OR_INCOMPLETE > SANITIZER_ONLY >
  CLEAN (and COMPILE_FAIL / token mismatch).

**Definitions used by the gate**

- **accepted** = the task's canonical `c99_fenced_harness` accepts the raw
  response through `soma_v2_engine.verify_c99_fenced(raw, harness_c)`.
- **oracle-clean solve** = accepted **and** SomaFuzz graph oracle verdict
  `CLEAN` (no value mismatch, timeout, crash, sanitizer report over the corpus).
- **false accept** = accepted **and** verdict is not `CLEAN`.
- **new false accept vs B0** = a task that is a false accept under an
  intervention and not under baseline.
- Only harness-accepted answers are oracle-audited by the gate (a
  `--audit-all` diagnostic is available but is not used for scoring).
- `CLEAN` is finite-corpus evidence, not a proof; when Clang cannot compile a
  GCC-extension answer the verdict rests on the GCC value build only (recorded
  as `sanitizer_covered=false`).

## 4. Baseline policy (frozen, no re-roll)

`policy_id = v412-stage1-greedy-graph`:

- Host `Qwen/Qwen2.5-Coder-1.5B-Instruct`; frozen v4.12 state reconstructed via
  `benchmark.prepare_cascade(recovery_dir, staging_dir)` exactly as in the v0.2
  evaluator: `quantize_spine_asym_4bit_inplace(64)`, `O1MaskWrapper(sink=4,
  win=128)` on every layer except `{0,4,8,12,16,20,24,n_layers-1}`, SVD-orthogonal
  DoRA cartridge (`graph_bfs_c99`; fp16 arm raw, `ALPHA_15_MAP` scale as frozen).
- **Route fixed at `graph_bfs_c99`** for B0/C0/I1/I2. The 44-arm router is
  **not refitted**; all 40 tasks had `routed_arm_stage1 == graph_bfs_c99` in
  both consumed ledgers (checked read-only in preflight). I3 overrides the cart
  to `dsu_graph_c99`, the adjacent graph skill arm used as the SomaJury partner.
- Greedy only: `do_sample=False`, `max_new_tokens=220`, chat template
  `apply_chat_template([system,user], add_generation_prompt=True)`, left padding.
  **No retry, no feedback, no Stage-2.** This is the frozen protocol's first
  decision stage; context, not the measured baseline, is the prior ledger
  stage-1 pass of 1/40.
- Batch composition: one arm at a time, all 40 task prompts in panel order.
  This is a new (single) pass; it is not a re-score of v0.1/v0.2.
- No sampling and no selection by outcome. One token stream per task per arm.

## 5. Arms: baseline, neutral control, three cheap interventions

All arms use the same 220-token greedy budget. Prompt arms append a suffix to
the **user** message (`prompt + "\n\n" + suffix`); the system prompt is unchanged.
Exact suffix texts are frozen in the script and recorded in the protocol
(sha256 + word count). Token means below are measured with the real Qwen2.5
tokenizer over the 40 task prompts on this host (chat wrapper included).

| arm | cart | prompt | suffix words | mean prompt tokens | role |
|---|---|---|---:|---:|---|
| `B0_baseline` | graph_bfs_c99 | original | 0 | 154.2 | baseline |
| `C0_prompt_neutral` | graph_bfs_c99 | + neutral note | 164 | 351.2 | prompt-neutral, token-matched control |
| `I1_boundary_checklist` | graph_bfs_c99 | + boundary checklist | 143 | 349.2 | intervention 1 |
| `I2_self_plan` | graph_bfs_c99 | + self-plan | 162 | 351.2 | intervention 2 |
| `I3_alt_arm` | **dsu_graph_c99** | original | 0 | 154.2 | intervention 3 (routing only) |

- **C0** is the same-token-budget control for the prompt interventions: identical
  wrapper and `max_new_tokens`, suffix token mean within **0.57%** of I1
  (351.2 vs 349.2; range 324–381 vs 322–379). It says only general
  answer-format guidance, **no graph-specific hint**. Word counts differ; token
  counts — the binding budget — match.
- **I1 boundary checklist** is derived from the graph prompts + oracle audits: exact
  function/parameter names; row-major `adj[u*n+v]` is `u→v` (not transposed;
  undirected only when stated); boundary list (`n==0`, self-loops, `src`
  included, unreachable ignored, flood-fill out-of-bounds/blocked → 0); obey the
  prompt when a default is deliberately changed (acyclic, exclude `src`, largest
  tie, 8-connected, components ≥ 2); arrays ≤32, initialize, return an int on
  every path; one fenced C99 block.
- **I2 self-plan** asks for at most three short lines of plan (function contract,
  boundary/tie rules, visited/queue invariant) before the code, within the same
  220-token output budget.
- **I3 route** changes only the cartridge (all 40 tasks → `dsu_graph_c99`), prompt
  unchanged; its matched reference is B0 (same prompt/budget), the C0 comparison
  is descriptive. No retry, no fallback list.
- **Not SomaCross**: no alternate-candidate fallback ordering, no second sample,
  no accepting a different arm's answer after a failure, no new verifier. Each
  arm is a fixed, pre-declared policy applied to every task.

## 6. Pre-registered gate

Frozen in the script as `GATE_CRITERIA` and in the protocol JSON.

**PASS** (`PASS_UNLOCKS_FRESH_REPLICATION_ONLY`) iff there exists **one**
pre-registered intervention I such that ALL hold:

1. `oracle_clean_solves(I) > oracle_clean_solves(B0_baseline)`;
2. **zero losses**: no task where B0 is an oracle-clean solve but I is not;
3. **no new false accepts** vs B0 (see §3);
4. for a prompt intervention (I1, I2): also
   `oracle_clean_solves(I) > oracle_clean_solves(C0_prompt_neutral)` (the
   token-matched neutral prompt control). For I3 the matched reference is B0
   (same prompt); the C0 comparison is descriptive.

If several qualify, promote the first in the frozen priority order
**I1 → I2 → I3**. Otherwise the verdict is `NO_GO_DEV`. Reported, not gate-binding:
Wilson 95% intervals; two-sided exact McNemar on oracle-clean-solve pairs; full
2×2 paired tables for every arm vs B0 and vs C0.

**A PASS is only a dev-screen gate.** It unlocks a required **fresh replication**
on newly minted graph_bfs tasks (new seed, not v0.1/v0.2 task or prompt copies,
pre-registered before tokens, same gate). It does **not** license a capability,
generalisation or deployment claim, training, or reuse of the consumed panel as
a test set. No training happens before the eval exists (or afterwards in v0).

## 7. Expected compute / time (no GPU run here)

- **GPU:** 5 arms × 40 tasks = **200 greedy sequences**, ≤220 new tokens each,
  1.5B model. Basis: frozen v0.2 evaluator Stage-1 (136 greedy + 207 retry
  sequences = 343) took **238 s** on T4, full 136-task cascade 894 s. Expected
  **~4–8 min wall** including model load + `prepare_cascade`; **~0.15–0.35 Colab
  compute units**; planning ceiling **<0.5 CU**.
- **CPU:** preflight (hash/schema/oracle selftests + 2,882-case corpus build)
  ~seconds; new reference check 33.5 s for 40 refs; the run-time oracle audit is
  **accepted-only** (baseline 1 accepted expected; hard ceiling 200 answers ×
  3 compiler modes × ≤225 cases) — expected ~1–3 min, ≤~10 min worst case.
  No GPU in this deliverable.
- **No training run, no Colab/GPU session touched.**

## 8. Limitations (read before interpreting anything)

- consumed panel; only 10 issues, rungs correlated → n=40 tasks, not 40
  independent issues; low power; exploratory screen.
- one greedy sample per task/arm, frozen Stage-1 state only (no retry/Stage-2).
- finite oracle corpora reused from the audits (not fresh, not a proof).
- oracle audit on harness-accepted answers only; CLEAN may be GCC-only.
- prompt suffixes add tokens; C0 is matched to I1 within 0.57% mean token count,
  not word-for-word; I2 is matched to the same budget.
- T4 compiler availability/versions can differ from the audit host (actual
  modes/versions recorded; gcc-15 → gcc fallback explicit).
- any PASS only authorises fresh replication; no capability claim before it.

## 9. Files, receipts, commands (T4 flat-sibling staging)

All new files here are additive; no existing file was modified.

| file | role |
|---|---|
| [experiment_capability_compiler_graph_v0.py](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/experiment_capability_compiler_graph_v0.py) | CPU preflight + single GPU pass |
| [capability_compiler_graph_v0_protocol.json](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/capability_compiler_graph_v0_protocol.json) | frozen protocol (panel, arms, oracle, gate, expected cost) |
| [capability_compiler_graph_v0_preflight.log](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/capability_compiler_graph_v0_preflight.log) | CPU preflight output (OK; no model loaded) |
| [capability_compiler_graph_v0_results.reference_check.json](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/capability_compiler_graph_v0_results.reference_check.json) | 40/40 reference_solution oracle-clean receipt |

T4 staging: put the script plus its flat siblings (both task JSONs,
`experiment_wave338_soma_v412_corrected_benchmark.py`, `soma_v2_engine.py`,
`soma_v47_ternary_44skill.soma_cascade`, `teacher_carts/`, the SomaFuzz v0 and
v0.1 audit modules and their local imports) in one directory.

```bash
# CPU, no torch, no model:
python3 experiment_capability_compiler_graph_v0.py --selftest
python3 experiment_capability_compiler_graph_v0.py --dry-run
python3 experiment_capability_compiler_graph_v0.py --dry-run --write-protocol capability_compiler_graph_v0_protocol.json
python3 experiment_capability_compiler_graph_v0.py --reference-check

# The one pre-registered pass (NOT run in this deliverable; refuses to overwrite):
python3 -u experiment_capability_compiler_graph_v0.py --yes-run-gpu \
  --flat-dir . --out /content/capability_compiler_graph_v0_results.json \
  --recovery-dir /content/cc_graph_v0_recovery --staging-dir /content/cc_graph_v0_staging
```

The GPU pass writes (before first token) `<out stem>.preregistration.json`;
then `<out>` and `<out stem>.ledger.jsonl` (one row per arm×task, with raw answer
and oracle verdict), plus `<out stem>.checkpoint.json` after each arm. Frozen gate
verdict is in `result["gate"]["verdict"]`; artifacts and limitations are in the
result.

## 10. Evidence read (read-only)

- [NEXT_MOONSHOTS_POST_AUDIT_2026-12-21.md](/Users/xmacbookm5/Projects/soma/docs/soma-journal/NEXT_MOONSHOTS_POST_AUDIT_2026-12-21.md) §3
- [Model Specializer report](/Users/xmacbookm5/Projects/soma/.soma-colab-runtime/issue70_model_specializer_report_2026-12-21.md)
- [SUCCESSION_V01_RESULT](/Users/xmacbookm5/Projects/soma/docs/soma-journal/SUCCESSION_V01_RESULT_2026-12-21.md),
  [SUCCESSION_V02_RESULT](/Users/xmacbookm5/Projects/soma/docs/soma-journal/SUCCESSION_V02_RESULT_2026-12-21.md),
  [SUCCESSION_V02_ORACLE_CORRECTION](/Users/xmacbookm5/Projects/soma/docs/soma-journal/SUCCESSION_V02_ORACLE_CORRECTION_2026-12-21.md)
- [SOMAFUZZ_V01_AUDIT](/Users/xmacbookm5/Projects/soma/docs/soma-journal/SOMAFUZZ_V01_AUDIT_2026-12-21.md),
  [SOMAFUZZ_V02_AUDIT](/Users/xmacbookm5/Projects/soma/docs/soma-journal/SOMAFUZZ_V02_AUDIT_2026-12-21.md)
- [experiment_succession_v02_eval.py](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/experiment_succession_v02_eval.py)
  (frozen v4.12 policy construction; Stage-1 model setup)
- [experiment_somafuzz_v01_audit.py](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/experiment_somafuzz_v01_audit.py),
  [experiment_somafuzz_v0.py](/Users/xmacbookm5/Projects/soma/soma-next/moonshot/experiment_somafuzz_v0.py)

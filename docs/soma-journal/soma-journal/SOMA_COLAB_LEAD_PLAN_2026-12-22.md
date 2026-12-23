# Soma Colab lead-takeover plan — 2026-12-22 (active from ~22:45Z)

**Status: ACTIVE operating plan.** It supersedes the priority queues, “wait for Claude/v1.1” guidance,
and the old counterexample/keepalive filler instructions for Colab scheduling. Historical handoff
material remains as evidence only. Do not run an old queue item because it is listed there.

**Progress 22:44Z:** P0 is done — Amendment 2 was committed and pushed to `clean-bench/v1` as
`15d6abd` (no held-out inference). The next ready job is P1.

**Control state 22:39Z:** the previous 30-minute watchdog was paused and replaced by
`schedule-993b313b-ceeb-441b-9b9d-a0697e522c5f`, targeting the lead session. The old automatic
Succession-v0.2 filler is gated by `.soma-colab-runtime/wave338-recovery/keepalive_pause`; leave
that pause file in place.

**P1 DONE 23:01:39Z.** Qwen2.5-Coder-3B-Instruct fp16 sampled dev passes: seeds 1–4 =
**9, 4, 10, 8 of 32** (31/128 = 24.2%, dev only). Reports + 32 raw transcripts per pass are
downloaded in `SOMA_CLEAN_BENCH_V1_P1_3B_DEV_SAMPLED_2026-12-22.tar.gz`; summary at
`SOMA_CLEAN_BENCH_V1_P1_QWEN25_CODER_3B_DEV_SAMPLED_RESULT_2026-12-22.md`. The T4 is IDLE and
the old filler is still paused. **P2 is blocked only on the sealed held-out delivery**; do not
launch another GPU job while blocked.

**23:43Z — still blocked on the held-out directory.** P2 runner is ready and hash-gated at
`scripts/qwen3_cleanbench/run_p2_heldout_3b_baseline.sh`; it refuses any suite other than
`64 tasks, suite hash blake3:9b4622f2…`. T4 is IDLE, balance ~3955 CU. No allowed GPU work remains
until the sealed split is delivered.

**00:13Z — blocked; CPU prep finding for P4.** P2 runner is uploaded and its hash gate was tested
against the dev split (correctly aborted before model load). T4 still IDLE. P4 has an additional
dependency: `clean-bench/v1` has no M-S2 feature-capture implementation and the P1 reports contain
only replies/logs, not `h_mid`/logit-lens features. Before P4 can run, an explicit feature-extraction
step must be specified and verified. This does not block P2 or P3.

**00:43Z — still blocked; P3 H1 arm is ready.** T4 IDLE, ~3954 CU. Prepared and uploaded the H1
serving wrapper (`serve_h1_preamble_qwen25_coder_3b_fp16.py`; protocol text matched exactly and
injection tested) plus the H1 runner (`run_p3_h1_3b.sh`). Neither has run: both require the
private held-out directory and P2 greedy baseline. P4's feature gap remains open.

**01:13Z — still blocked; H1 gate scorer ready.** T4 IDLE, ~3953 CU. Added and tested
`score_h1_gate.py` (paired exact one-sided McNemar, +5 net solves, family-free non-regression
over the fixed 22 ids); synthetic KEEP case returned p=0.03125. Still no held-out delivery.

**01:43Z — idle T4 was reclaimed; reallocated.** The CLI pruned `soma-t4-lead`; 0 active
assignments at 0.00 CU/hr. L4 allocation returned HTTP 503, then T4 allocation succeeded
(`gpu-t4-s-usc1b1-224xiwwpjj447`). The fresh VM was restaged at `15d6abd`; installed
blake3, bitsandbytes, soma-contract and Rust 1.75.0. **Exploratory H1 dev preflight 01:56Z:
H1 10/32 vs greedy baseline 11/32 (net -1), 32 transcripts; dev only, not the gate.**
Reports are archived (P3 H1 DEV bundle); no KEEP/KILL issued. The T4 is again active and IDLE,
and the sealed held-out directory is still missing.

**02:13Z — unchanged; blocked.** T4 active and IDLE, 3,952.50 CU. No held-out delivery, no new
issue #70 reply, no other agent in the roster to ask. Nothing else is READY; no substitute GPU
job was launched.

## Goal and definition of progress

The near-term goal is the **first defensible capability KEEP on the Clean Bench v1 held-out split**,
then an independent replay and only then promotion into a reusable Soma mechanism.

A number counts only if it comes from the frozen held-out protocol with the pinned model, hashes,
raw transcripts, paired outcomes, and the pre-registered gate. Dev results, old 448-task results,
keepalive reruns, and earlier SomaFuzz “oracle-clean” numbers are not claims.

## Decisions taken now

1. **Use Clean Bench v1 as the only active capability track.** The Dec 21 audit withdrew the old
   C99/oracle-clean scoring path; do not re-open its killed directions.
2. **Primary spine: `Qwen/Qwen2.5-Coder-3B-Instruct`**, revision
   `488639f1ff808d1d3d0ba301aef8c11461451ec5`, fp16 on the T4. Its dev calibration is
   **11/32 = 34.375%**, inside the frozen 30–70% band. Use the 3B code-specialised model; do not
   wait for a v1.1 task set.
   - Backup spine only if this fails a protocol requirement: `Qwen/Qwen3-4B`
     at `1cfa9a7208912126459214e8b04321603b3df60c` (dev 10/32 = 31.25%).
   - `Qwen/Qwen3-1.7B` stays recorded as 7/32; it is below the band and is **not** the spine.
   - The current 32-task dev hash is
     `blake3:62572767d1846fb93ef6de824fef34f03f1b3cd49fad68f1980b76115a9435be`.
   - The 64-task held-out hash remains
     `blake3:9b4622f21aa4141264ae74689c0e863a9a9d6fb1e39c53ad6ab6f4260880d1dd`.
3. **Freeze the spine switch as Amendment 2 to `evals/clean/PROTOCOL.md` before any held-out
   inference.** Record that the choice was made from public dev results, the held-out split was
   not touched, and all other clean-bench-v1 conditions remain. Commit/push the amendment on
   `clean-bench/v1` before Step B.
4. **Do not touch the held-out split.** It is not present in the workspace. Andreas must hand the
   sealed 64-task directory over privately, and its hash must match before use. Never reconstruct
   it from public data or run against another hash.

## Priority order (execute top-down; no skipping a gate)

### P0 — Freeze the plan and the spine (CPU, DONE at 22:44Z — commit 15d6abd)

- Write/push Amendment 2 to `evals/clean/PROTOCOL.md` on `clean-bench/v1`.
- Record the QA-20/30/40 dev plan: existing 32-task greedy calibration plus the four sampled passes
  needed for the M-S2 threshold fit; explicitly exploratory, no capability claim.
- Preserve hashes, commands and raw transcripts. Ask Andreas for the sealed held-out directory.
- Runtime: minutes. No GPU.

### P1 — Dev calibration for the 3B spine (GPU, DONE 23:01:39Z)

- Run the four pre-registered sampled dev passes for `Qwen/Qwen2.5-Coder-3B-Instruct`
  (temperature 0.8, seeds 1–4, max_tokens 2048, one sample per task, thinking off, fp16, timeout
  300, same prompt/parser/verifier as the greedy spine scan). Keep the existing greedy run.
- Product: 160 dev answers (32 × 5 passes) and a reproducible per-task table.
- Purpose: fit the M-S2 Disagreement Organ threshold on dev only. **No claim from dev.**
- Start this as soon as the session is idle. Never overwrite an existing report; use a fresh output
  directory and save stdout/stderr.
- Runtime: establish from the first pass; estimate about 0.3–1 CU on T4.

### P2 — Held-out Step B baseline (GPU, blocked only on private held-out handoff)

- After P0 is pushed and the held-out hash matches: run **64 greedy + 4 × 64 sampled** answers
  (320 total) on the 64 held-out tasks with the frozen 3B spine and settings.
- Report pass counts per pass, task kind, and the 22-task family-free subset.
- Gate for M-S2: the 320 answers must contain at least 30 passes and at least 30 fails; otherwise
  M-S2 is ineligible.
- No claim attaches to the baseline. Keep raw transcripts and a signed receipt.

### P3 — Arm 1: H1 Rust hygiene preamble (GPU, first capability arm)

- Run 64 greedy held-out answers with exactly the H1 preamble from the protocol, compare paired
  against P2 greedy.
- Runner ready (not run): `scripts/qwen3_cleanbench/run_p3_h1_3b.sh`; its server wrapper
  `serve_h1_preamble_qwen25_coder_3b_fp16.py` prepends the exact protocol text to the one user
  message only. It still needs HELDOUT_DIR and BASELINE_DIR.
- Gate calculator ready (not run on real data): `scripts/qwen3_cleanbench/score_h1_gate.py`.
- Dev-only preflight completed 01:56Z: H1 10/32 vs baseline 11/32 (net -1). The wrapper works;
  this is exploratory and is not the held-out gate.
- **KEEP** iff: at least **+5** held-out solves, exact one-sided McNemar **p ≤ 0.05**, and not
  worse on the 22-task family-free subset. Otherwise **KILL** and go to P4.
- If KEEP: write the signed receipt, update handoff/manifest, post issue #70, and obtain an
  independent replay before treating it as a capability result. Do not scale on one run.

### P4 — Arm 2: M-S2 Disagreement Organ (GPU, only if baseline is eligible)

- Fit one threshold on the 160 dev answers from P1 only; freeze it; apply to the 320 P2 answers.
- **KEEP** iff it flags at least **50%** of failing answers while flagging at most **10%** of
  passing answers, grouped by task. Otherwise **KILL**.
- **Dependency found 00:13Z:** no code in `clean-bench/v1` records `h_mid` or logit-lens features;
  `soma/critic.py` is a symbolic world-model critic, not the protocol's feature tap. P1 transcripts
  do not contain hidden-state/logit data. A separate feature-extraction recipe must be frozen and
  validated before P4 can run; do not silently substitute another feature.
- If both P3 and P4 KILL: stop this route and report no claim. Do not invent another sweep or
  reopen a killed line without a new pre-registered mechanism.

### P5 — After a KEEP

- Signed receipt + independent replay on a fresh, pre-registered frame as required by the
  evidence standard; then promote only the result that survives. Convert the winning mechanism
  into the smallest reusable `.craft`/protocol and measure it again. Never quote a dev score as a
  capability claim.

## 24/7 operating rules

- **One assignment only.** Keep the existing `soma-t4-lead` session alive; do not stop it. If it
  is lost, allocate L4 first, then T4, using fail-fast retries. Do not chase A100s for this phase.
- **The old automatic Succession-v0.2 keepalive driver is paused** (`keepalive_pause`) and must
  not launch another filler. A warm GPU is not evidence. Only P1–P4 or a lead-approved CPU task
  may run.
- The lead watchdog runs in the DSH lead session every 30 minutes. On every delivery:
  1. Read this plan and the top takeover block of `SOMA_CONSOLIDATED_HANDOFF.md`.
  2. Check `colab --config .soma-colab-runtime/config/sessions.json sessions` and
     `status -s soma-t4-lead`.
  3. If BUSY on an allowed planned job, leave it alone. If IDLE, launch the next READY P item.
  4. If blocked (the held-out split is not here yet), do CPU preparation: finish the Amendment 2
     text, prepare the exact P1/P2 runner, verify hashes, or draft the next gate receipt template.
     Record the blocker; do not fill the GPU with old experiments.
  5. For every result: save report + transcripts, verify hashes, update
     `SOMA_CONSOLIDATED_HANDOFF.md` and the artifact manifest, post a result on issue #70, then
     immediately queue the next ready item.
- No new experiments on the superseded 448-task/C99 frame. No reopened kills: J0-01, M7-01,
  D12-01, D12-06, v4.12R, teacher/regeneration sweeps, sampling retries, linear-alpha sweeps, or
  the old counterexample-repair/SomaWitness paths.

## Next physical actions

1. DONE: commit/push Amendment 2 (spine switch, no held-out run).
2. DONE: P1 four sampled dev passes (9, 4, 10, 8 of 32); reports verified and archived.
3. **NEXT / BLOCKED:** receive the sealed held-out directory from Andreas, verify its hash, then P2.
4. Execute P3 and, if eligible, P4 in order. Immediately post each result and next action.

*This file is a plan, not a result or capability claim.*

# [Colab queue — DSH lead] Six follow-ups from the skill-graph probe (plus a measurement alarm)

Posted to `xirtus/soma` issue #70: https://github.com/xirtus/soma/issues/70#issuecomment-7858951759

Two small L4 probes are done. Code and results are in the workspace:
`soma-next/moonshot/skill_graph_probe_v0.py`,
`skill_graph_v0_results.json`, `skill_graph_tuition_pilot.py`,
`skill_graph_tuition_pilot_results.json`, and
`docs/soma-journal/SKILL_GRAPH_PROBE_V0.md`.

What they found, briefly:

- 8×8 zero-shot transfer matrix, 1.5B Q4_1/O(1)-KV, 10 tasks/skill, greedy:
  baseline 55/80; off-diagonal 16 positive / 21 negative / 19 zero, net **+1** task.
  Largest edges +3 (`queue_stack → vec`, `matrix → dsu_graph`); reciprocal
  candidates `queue_stack ↔ vec`, `queue_stack ↔ dsu_graph`,
  `queue_stack ↔ sparse_csr`; smallest nominal exact two-sided p = 0.25.
- Dose matters: uniform α=.65 gave net −13 and a fake-looking vec collapse;
  per-skill v4.7 α gave net +1. So no result is ready to believe yet.
- Matched 32-step DSU update: no prior 4→7 greedy, with queue prior 6→7; same
  final. That is an endpoint tie, not a full learning-curve answer.
- Same frozen DSU weights scored **5/10** BO4 before witness harvesting and
  **8/10** BO4 afterward with no weight change and identical greedy 4/10.

Queue these for the auditor. All are exploratory on reused panels unless a
fresh replication is named. Publish KILL/null results too.

---

## CL-01 — BO4_NULL_01: repeatability / decision-noise audit (do first)

**Question:** how much of the reported BO4 progress is a lottery draw on a
10-task panel?

**Protocol:**

1. Reuse the frozen 1.5B Q4_1/O(1)-KV host and the exact eval path from W300:
   `DSU_UNSEEN_10`, then `queue_stack UNSEEN_10`; temperature 0.72, top_p 0.92,
   Bo4 as implemented there.
2. Re-run the *same weights* 20 times with fresh random seeds. Record per-task
   greedy and per-seed Bo4 totals, not just the aggregate.
3. Report the total-score distribution (mean, SD, 95% interval), per-task pass
   frequencies, and P(two identical arms differ by ≥2 tasks).
4. If cheap, re-score one small KEEP and one KILL from the recent waves with
   five fresh seeds to see whether the verdict flips.

**Why it matters:** W321 also reported broad unrelated-domain shifts. If the
same-weight Bo4 SD is ~1.5–2 tasks, all borderline “KEEP/KILL by 1–2 tasks”
calls need paired per-task tests, repeated seeds, or larger panels, not a
single 4-sample draw.

**Gate:** if SD ≥1.5 tasks, mark single-run 10-task BO4 deltas below 2 tasks
as uninformative and require a repeat-seed or paired-test rule for future
KEEPs. If SD is tiny, this retires our alarm.

## CL-02 — SG_DOSE_02: dose-robust transfer adjacency

**Question:** do the positive edges/cycles survive a dose sweep, or is this
another α artifact?

**Protocol:**

- Restrict to the four-skill active set `queue_stack`, `vec`, `sparse_csr`,
  `dsu_graph`. Measure baseline + all 16 directed pairs at **three fixed
  common doses**: α ∈ {0.35, 0.65, 1.05}; greedy first. This is 4×4×3 = 48
  cells (10 tasks each) — roughly one 10-minute L4 pass.
- Pre-register the summary statistic: **dose-average delta** and **worst-dose
  delta**; never pick the best alpha after seeing the outcomes.
- Treat the existing `queue_stack ↔ vec` and `queue_stack ↔ dsu_graph` as the
  candidates of interest. Report every dose, including the defeats.
- Reuse existing panels only for exploration; a positive must reproduce on a
  fresh panel before it is called a cycle.

**Gate:** a candidate cycle counts only if both directions are positive in
the dose average and not negative at any dose. Follow with fresh-panel
replication (CL-05) before any strong claim.

## CL-03 — TUITION_CURVE_01: proper learning-cost curves

**Question:** does the queue prior make DSU cheaper to learn (tuition
discount), rather than merely giving a one-shot head start?

**Protocol:**

- Target `dsu_graph_c99`; prior `queue_stack_c99` at its v4.7 α=1.05; same 7
  harvested DSU train witnesses used in our pilot; same 1.5B Q4_1/O(1)-KV host.
- Two arms: no prior vs queue prior. Evaluate greedy DSU on UNSEEN_10 after
  training checkpoints **steps ∈ {0, 8, 16, 32, 64}** with 2–3 seeds.
- Report full curves, AUC, and steps-to-target (targets 7/10 and 8/10).
  Compare against the no-prior arm at the same step, not against the old
  endpoint only.
- Only after CL-01: if BO4 is noisy, keep the curve greedy first; add Bo4 only
  at the best checkpoint with repeated seeds.

**Gate:** prior reduces median steps-to-target by ≥25% *and* is not explained
by the zero-shot head start (compare each arm to its own step-0 score), or
improves the 64-step endpoint by ≥2 tasks, replicated in 2/3 seeds; otherwise
call it a head start only.

## CL-04 — TEACHGAIN_01: which task generators actually teach?

**Question:** can a cheap proxy predict actual post-update transfer?

**Protocol:**

- Take 16 candidate task families (small C99 functions across math, DSP,
  data-structures, parser; reuse safe generator templates).
- For each: 8-step null-space DPO on its train witnesses, then measure held-out
  sibling-family greedy gain from the current DSU baseline. This is the
  **empirical teaching gain**.
- Compare it with cheap pre-training proxies: base pass rate, verifier yield,
  prompt novelty/distance, failure entropy. Compute rank correlation.
- If a proxy correlates (Spearman ρ≥0.5), test selection by that proxy vs
  selection by current pass-rate/ZPD using the same total update budget.

**Gate:** a proxy that predicts post-update transfer out-of-sample gets a
follow-up curriculum arm. If none predicts, say so; direct teaching-gain
measurement is the only reliable selector and curriculum search is expensive.

## CL-05 — FRESH_EXAM_01: a tiny time-locked benchmark smoke test

**Question:** do the v4.7 cartridge gains survive tasks that did not exist
when the base model was trained?

**Protocol:**

- Collect 12–20 small real fix tasks from repository changes **after the
  Qwen2.5-Coder base checkpoint date**: issue/commit description +
  pre-change repo state as prompt; the post-change tests as hidden verifier;
  no solution/diff exposed to the model. Pre-commit the list and hashes.
- Evaluate bare 1.5B and the v4.7 1.5B super-cartridge at a single fixed
  prompt. No training or alpha selection on this set.
- Report per-task base vs cart outcomes and paired wins/losses; don't use old
  C99 panels.

**Gate:** if the cartridge gain is neutral/negative here while positive on
the reused C99 suite, record that as direct evidence that the current claim
is panel-specific. This is a benchmark assay, not a capability claim.

## CL-06 — SKILL_SEED_01 (wildcard): ship the seed, not the cartridge

**Question:** can one verified skill be regrown from a tiny recipe on a fresh
host instead of transmitted as 60–120 KB of weights?

**Protocol:**

- Pick `queue_stack_c99` or `dsu_graph_c99`. Write a self-contained ≤10 KB
  recipe: task generator examples, seed, training schedule, verifier and
  constraints.
- On a fresh 1.5B host (same model, reset weights, no original cartridge),
  execute the recipe and measure held-out accuracy vs the original cartridge.
- Baseline: direct cartridge at its assigned α; no access to the eval tasks
  during recipe creation.

**Gate:** seed reproduces ≥80% of the cartridge's held-out gain at comparable
training cost, two fresh runs, without seeing the original cartridge. If it
fails, record the actual information content of a “skill”.

---

**Priority:** CL-01 first (it can invalidate several past verdicts), then
CL-02, CL-03, CL-04; CL-05 is the necessary external-validity check before
any of this is called a capability result; CL-06 is the moonshot.

# Skill Graph Probe v0 — zero-shot adjacency + one tuition pilot

**Date:** 2026-12-18  
**Status:** exploratory single-shot; not a KEEP claim and not a sealed holdout.

**Follow-up queue:** the six proposed audits/follow-ups were posted to
[`xirtus/soma` issue #70](https://github.com/xirtus/soma/issues/70#issuecomment-7858951759)
(local copy: `COLAB_QUEUE_SKILL_GRAPH_NEXT.md`).

## Question

Soma has a 32-skill cartridge library. Is it a *library* or an *autocatalytic
network* — do skills make each other easier to learn? The long-shot is to find
a positive transfer cycle where one skill pays part of another's "tuition".

Two things were run:

1. An **8 × 8 zero-shot adjacency matrix**. Mount one v4.7 1.5B skill
   cartridge, then evaluate every selected skill's 10-task panel on the same
   Q4_1/O(1)-KV 1.5B host. This measures immediate transfer/interference, not
   learning cost.
2. A **matched-update tuition pilot** for the reciprocal candidate
   `queue_stack_c99 ↔ dsu_graph_c99`: 32 steps of the same null-space DPO
   update on DSU, with and without the queue cartridge already mounted.

Artifacts:

- `soma-next/moonshot/skill_graph_probe_v0.py`
- `soma-next/moonshot/skill_graph_v0_results.json`
- `soma-next/moonshot/skill_graph_v0_uniform065_results.json` (preliminary dose-sensitivity run)
- `soma-next/moonshot/skill_graph_tuition_pilot.py`
- `soma-next/moonshot/skill_graph_tuition_pilot_results.json`

## 1. Zero-shot adjacency (per-skill DoRA alpha)

Host: Qwen2.5-Coder-1.5B-Instruct Q4_1 + O1 mask, greedy decoding. Skills:
`queue_stack_c99`, `dsu_graph_c99`, `sparse_csr_c99`, `matrix_c99`, `vec_c99`,
`fixed_q16_c99`, `physics_sim_c99`, `dsp_filter_c99`.

Bare baseline: **55/80**.

Each row mounts one skill at its assigned v4.7 DoRA alpha; entries are
`solved − baseline solved` for the column's 10-task panel.

| prior \ target | queue_stack | dsu_graph | sparse_csr | matrix | vec | fixed_q16 | physics_sim | dsp_filter |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| queue_stack | +0 | +2 | +1 | +0 | **+3** | −2 | −1 | +0 |
| dsu_graph | +1 | +1 | +0 | +0 | −1 | −1 | −1 | +0 |
| sparse_csr | +1 | +2 | +1 | +0 | −2 | −1 | −1 | +0 |
| matrix | +2 | **+3** | +2 | +0 | +0 | −1 | −1 | −1 |
| vec | +1 | +1 | +0 | +0 | +3 | −1 | −1 | −1 |
| fixed_q16 | +1 | +1 | +0 | +0 | −1 | −1 | −1 | −2 |
| physics_sim | +0 | −1 | +1 | +0 | +2 | −1 | −1 | −1 |
| dsp_filter | +1 | +0 | +0 | +0 | +0 | −1 | +0 | −1 |

Across the 56 off-diagonal directed edges: **16 positive, 21 negative, 19 zero**;
32 paired task gains vs 31 losses; **net +1 task**. The largest effects are +3/10
(queue→vec and matrix→dsu); the smallest nominal exact two-sided p-value is
0.25 before any multiple-comparison correction. Nothing survives a serious
significance bar.

Reciprocal positive pairs (both directions > 0):

- `queue_stack ↔ vec` — +3 / +1 (3 gains 0 losses; 2 gains 1 loss)
- `queue_stack ↔ dsu_graph` — +2 / +1 (2 gains 0 losses; 2 gains 1 loss)
- `queue_stack ↔ sparse_csr` — +1 / +1

Full-delta Frobenius cosine does not predict the transfer effect
(r = −0.29 across the 56 ordered pairs).

### Dose sensitivity

The preliminary pass used the same alpha (0.65) for every prior. It was
materially different: net −13 tasks across off-diagonal cells, with
`dsu/sparse/fixed_q16 → vec` each collapsing vec from 7/10 to 1/10. With the
v4.7 per-skill alpha map, those effects mostly disappear and net goes to +1.
So "catastrophic interference" here was partly an amplitude artifact, and
neither matrix should be treated as stable before dose sweeps and fresh tasks.

## 2. Tuition pilot: queue_stack → dsu_graph

Protocol:

- Harvest 7/8 DSU training witnesses from the bare 1.5B host (one shared triple
  set for both arms).
- 32 steps, rank-4 null-space DPO cartridge, identical lr and seed.
- Arm N: bare base. Arm P: base + queue_stack v4.7 cart at alpha=1.05; DSU
  zero-shot before training = 6/10 greedy (vs 4/10 bare).
- Evaluate DSU_UNSEEN_10 greedy after training at alpha ∈ {0.35, 0.65, 0.95}.

| arm | before training | after training (greedy by alpha) | best |
|---|---:|---|---:|
| no prior | 4/10 | 5, 5, 7 | 7/10 |
| queue prior | 6/10 | 7, 7, 7 | 7/10 |

The prior buys a **head start**, but at this fixed budget both arms finish at
7/10. The no-prior arm gains +3; the prior arm gains +1. That is not evidence
of a compounding "tuition discount". It is also not a refutation of
steps-to-threshold tuition: no intermediate checkpoints were measured.

### BO4 warning

The run exposed a measurement problem worth recording. Before harvesting,
bare-host DSU BO4 was 5/10. After harvesting and basis collection — with no
weight change and identical greedy 4/10 — the "before training" BO4 was 8/10.
The stochastic four-sample draw has large variance on a 10-task panel. Treat
small BO4 differences on these panels with caution; deterministic greedy and
paired fresh tasks are the stronger signals.

## Interpretation

No autocatalytic cycle was found in this first shot. The graph is nearly flat,
with a weak positive cluster around `queue_stack`, `matrix`, `vec`, and
`dsu_graph`; the only mutual candidates are small and statistically weak. The
single matched-update pilot gave no extra gain after the prior was mounted.

The more useful lesson may be negative: a small verified skill cartridge is
not automatically a "gene" that makes neighbouring skills cheaper to learn.
The current library looks more like separate interventions — which is exactly
why the transfer matrix is a better next measurement than another isolated
30-task accuracy duel.

## What would make it a real bet

1. Fresh family-disjoint tasks and repeated seeds; no reuse of the 10-task
   panels used here.
2. Measure the full learning curve (`steps ∈ {0, 8, 16, 32, 64}`) and
   steps/cost to a target, not one endpoint after 32 steps.
3. Test all directed candidate edges at two or three fixed dose levels; report
   the dose-average rather than selecting the best alpha on the same tasks.
4. Require a verified two- or three-skill cycle to beat matched controls on
   fresh families before calling it tuition.
5. If no cycle survives, pivot compute to the **teaching-gain curriculum** bet:
   reward task generators by actual post-update transfer instead of task
   difficulty or pass rate.

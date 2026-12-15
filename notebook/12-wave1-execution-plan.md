# Wave 1 execution plan — dethroning the frozen spine (revised)

*Saved 15 Dec 2026 for all agents working on Soma. Read
`10-mind-of-future-ai.md` (governance), `11-twelve-spine-moonshots.md`
(M-S1–M-S12), and `09-evidence-and-how-to-say-it.md` (evidence rules)
before starting. Every experiment emits a signed KEEP or KILL receipt:
run ID, spine version + hash, split manifest, seed, hardware,
bytes/compute cost. No receipt, it did not happen.*

## Precondition — the merge must be real

As of 15 Dec 2026, `integration/all-upgrades` is **not on GitHub**
(41 branches; `main` at the notebook commit). Wave 1 starts only after
that branch is pushed, merged into `main`, and Step 0 passes. Updating
ROADMAP.md/CONTRACT.md schemas comes *after* Wave 1, using actual
receipt formats — schema follows evidence, not the reverse.

## Step 0 — Lock the post-merge baseline

On merged `main`: `cargo test --release --workspace`, `pytest`,
`soma benchmark`. Record the Composite Soma RSI Index (97.03/100
pre-merge, internal grand benchmark — label it that way) and tag
`v1.0-merged`. Red suite = stop and report. No Wave 1 on a red baseline.

## Step 1 — M-S1 Spine Error Atlas

Frozen Qwen3-0.6B and Qwen3-1.7B bare (zero .lobe, zero .handbook
clamps) across `evals/tasks/public` (48 tasks) plus a frozen held-out
split never tuned on. Log (domain, layer, token_type, logit-lens
surprise, RealityVerifier verdict) to SpanArchive/soma-hub.
KEEP gate: atlas-flagged outputs fail at ≥3× base rate on held-out.
Publish the confusion matrix either way.

## Step 2 — M-S2 Disagreement Organ

Extend `packages/mlx-recover/src/mlx_recover/lejepa_distill.py` and
`packages/soma-harness/soma/critic.py`: failure-prediction head on the
h_mid residual tap + Jensen–Shannon surprise from Step 1. Wire trigger
into soma-solve / `packages/soma-harness/soma/server_v2.py`
(best_of="auto") to escalate to verifiers/cartridges.
KEEP gate: catches ≥50% of spine errors at ≤10% false-fire on held-out.
Escalations are deterministic policy outputs with rule IDs and declared
budgets — this changes runtime behaviour, so it is governed even though
`soma-core` invariants do not move.

## Step 3 — M-S3 No-God Ensemble

Qwen, Llama, DeepSeek-R1-Distill, Granite on shared evals prompts
(Colab lanes per `02-deepseek-on-colab.md`, local MLX refinery). Distil
consensus AND dissent map via
`packages/mlx-recover/src/mlx_recover/engram_distill.py` into a 16 KB
EGM .lobe. KEEP gate: beats best single-teacher cartridge on held-out
dissent cases. Pin model revisions in the receipt.

## Unified roadmap after Wave 1

| Phase | Focus | Primary targets | Exit gate |
|---|---|---|---|
| 0 Stabilize | Merge branches; baseline lock; then M-S1–M-S12 schemas into CONTRACT.md from real receipts | CONTRACT.md, soma-contract, soma-core | Suites green; v1 golden parity; RSI locked |
| 1 Wave 1 + Signal | M-S1 Atlas, M-S2 Disagreement, M-S3 Ensemble + Contrastive Trap Masking | lejepa_distill.py, engram_distill.py, critic.py, egm/ | ≥3× atlas isolation; ≥50% catch at ≤10% false-fire |
| 2 Wave 2 + Speed | M-S4 Spine-Swap, M-S5 Portability, M-S6 Spine as Organ + Pure-Rust Metal TTT | lineage.rs, egm_port.rs, soma-runtime, inplace_ttt.py | ≥95% retention across two spine families |
| 3 Wave 3 Generational | M-S7 Detach the System, M-S8 Correction Memory, M-S9 Adversarial Curriculum, M-S10 Spine Breeding | sleep_dream_cycle.py, bicameral_mdlm.py, soma-distill, soma-hub | New detached spine alone beats old spine alone, held-out |
| 4 Wave 4 + SexOS | M-S11 Anti-Collapse, M-S12 Constitutional Amendment + SexOS landing | policy.rs, SleepGate, soma-hub, SexOS | Diversity law halts autophagy 1 gen early; signed fork receipts verify |

## Rules across all waves

- **Trap masking:** correction trajectories go in a separate trap
  bitmask/anti-error .lobe, never subtracted inside the positive 16 KB
  HRR vector (preserve 97.67% recall).
- **Coarse spine routing (M-S6):** page spines at the soma-solve task
  boundary using the Error Atlas, not per-token; avoid unified-memory
  swap stalls on 16 GB Apple Silicon.
- **KILL receipts are mandatory** and immutable in soma-hub, so M-S9
  never re-explores falsified hypotheses. Forgetting applies to working
  memory, never to provenance.
- **Budgets declared up front** (bytes, compute, thermal); curiosity and
  sleep bind to SleepGate envelopes and byte-write quotas.
- **Refusals are closed-enum deterministic checks** in policy.rs, never
  model self-reports. Inheritance pull-only. Sovereign fork over
  overwrite. See `10-mind-of-future-ai.md` amendments.

## Deliverables per wave

Baseline tag + numbers; each moonshot's gate verdict with receipts
linked; notebook progress file updated; receipts posted to issue #70.

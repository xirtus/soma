# Wave 1 progress

## M-S1 Spine Error Atlas — run `MS1-20261215-01` — **KILL**

Completed on 15 Dec 2026. Full receipt and confusion matrix:
[docs/wave1/M-S1-20261215-01/](../docs/wave1/M-S1-20261215-01/); narrative:
[docs/wave1/M-S1-RESULTS.md](../docs/wave1/M-S1-RESULTS.md).

- Frozen bare Qwen3-0.6B and Qwen3-1.7B; no `.lobe`, no `.handbook` clamps,
  no adapters; greedy, thinking disabled, seed 0, declared 1024-token pilot
  cap.
- Ran 48 public tasks + 12 frozen held-out generated tasks per model (60 each).
  RealityVerifier was the real local Rust/cargo oracle under the eval sandbox.
- **Both models passed 0/60 tasks.** Held-out base failure rate = 1.0 for both.
  The pre-declared 75th-percentile atlas flag flagged 2/12 (0.6B) and 3/12
  (1.7B) held-out tasks, but every flagged task failed, so the flagged failure
  rate was 1.0 and the ratio was 1.0 (below the 3× gate). **KILL.**
- Artifacts: signed `receipt.json` (Ed25519), `confusion_matrix.json`,
  `split_manifest.json`, 19,880 `atlas_records.jsonl` lines, local
  `span_archive/` and `soma-hub-outbox/` under
  `/Users/xmacbookm5/Projects/soma/a100-forge/wave1/ms1/MS1-20261215-01/`.

The all-failure base rate means the atlas gate is mathematically unable to
exceed 1.0. This is a negative result about the weak spines/protocol, not a
positive atlas signal.

## M-S2 Disagreement Organ — stronger-spine pilot `MS2-20261215-01` — **KILL**

M-S2's KEEP gate requires catching ≥50% of spine errors at ≤10% false-fire on
held-out. M-S1's all-failure data made that unidentifiable, so the M-S2 pilot
used pinned Qwen2.5-Coder-14B-Instruct on the same 48 public + 12 held-out
tasks. Local cargo verification found **2/48 public** and **4/12 held-out**
passes. The public split has only 2 clean examples, so a 10% false-fire limit
allows zero false positives; no threshold with nonzero public catch met it.
The held-out policy therefore caught 0/8 errors at 0/4 false-fire — **KILL**
(underpowered data, not a claim that the organ cannot work).

Receipt and predictions: [docs/wave1/M-S2-20261215-01/](../docs/wave1/M-S2-20261215-01/);
narrative: [docs/wave1/M-S2-RESULTS.md](../docs/wave1/M-S2-RESULTS.md). The
governed `M-S2-TAP-1` policy and runtime hook are implemented and tested.

### Balanced 061 power rerun — `MS2-20261215-02` — **KILL**

Replayed the sealed 061 Qwen2.5-Coder-14B focus/repair panel (24 tasks × 2
arms = 48 outputs; 22 pass / 26 fail) and extracted the same
`h_mid`+logit-lens features. Trained on the 36 non-`stage` outputs (17 pass /
19 fail), held out the 12 `stage` outputs (5 pass / 7 fail). The head could
not find a nonzero-catch public threshold under the 10% false-fire limit, so
the held-out policy never escalated: **catch 0/7, false-fire 0/5 — KILL**.
An exploratory JSD-only task-grouped CV was 0.50 catch / 0.00 false-fire, but
that is not the predeclared stage gate and is not a KEEP.

Artifacts: [docs/wave1/MS2-20261215-02/](../docs/wave1/MS2-20261215-02/);
narrative: [docs/wave1/M-S2-POWER-061.md](../docs/wave1/M-S2-POWER-061.md).

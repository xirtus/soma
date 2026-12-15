# M-S1 Spine Error Atlas — result

**Run:** `MS1-20261215-01`  
**Verdict: KILL** (the atlas-flag gate cannot be met at base failure rate 1.0)  
**Protocol:** [M-S1-SPINE-ERROR-ATLAS.md](M-S1-SPINE-ERROR-ATLAS.md)

## What ran

Both frozen bare spines were run greedy with thinking disabled, seed 0, and a
declared 1024-token pilot cap:

| Spine | Revision | Model fingerprint prefix |
|---|---|---|
| Qwen3-0.6B | `c1899de289a04d12100db370d81485cdf75e47ca` | `f3b8c674c03d7411` |
| Qwen3-1.7B | `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` | `edc62456c8fab4ed` |

Each model ran all 48 public tasks and 12 frozen held-out tasks, 60 outputs per
model. Generation and logit-lens extraction ran on a **40 GB A100**; the real
Rust/cargo RealityVerifier ran locally on an Apple M5 under the eval sandbox.

## RealityVerifier result

| Model | Passes | Failures | Failure classes |
|---|---:|---:|---|
| Qwen3-0.6B | **0/60** | 60 | `no_patch` 18, `test_failed` 17, `apply_failed` 16, `compile_error` 9 |
| Qwen3-1.7B | **0/60** | 60 | `no_patch` 29, `compile_error` 18, `apply_failed` 9, `test_failed` 4 |

There were no positive task-level examples in the public or held-out splits;
the held-out base failure rate is 1.0 for both models. The pre-declared atlas
flag (public 75th-percentile task risk) flagged 2/12 held-out tasks for
Qwen3-0.6B and 3/12 for Qwen3-1.7B. Every flagged and unflagged task failed,
so the measured flagged failure rate was 1.0 and the ratio was 1.0, below the
required 3× gate. The gate is mathematically unable to exceed 1.0 when the
base failure rate is 1.0; this run therefore does not establish a useful
error-isolating atlas signal.

The 19,880 atlas records (one per model/split/task/layer/token-type selected
feature) are in `/Users/xmacbookm5/Projects/soma/a100-forge/wave1/ms1/MS1-20261215-01/atlas_records.jsonl`
(SHA-256 `7dc0e956...`), with a local `span_archive/` and
`soma-hub-outbox/` under `published/`. The outbox is verified locally; no
network soma-hub upload was attempted.

## Receipt and confusion matrix (checked into this branch)

- [receipt.json](M-S1-20261215-01/receipt.json) — Ed25519-signed KEEP/KILL
  receipt with run ID, spine revisions/fingerprints, split manifest, seed,
  hardware, compute, gate and confusion matrix.
- [confusion_matrix.json](M-S1-20261215-01/confusion_matrix.json)
- [split_manifest.json](M-S1-20261215-01/split_manifest.json)
- [receipt.pub](M-S1-20261215-01/receipt.pub)

Compute recorded in the receipt: 3,717.8 s generation+features, 26.95 s local
cargo verification, 71,027 output tokens, 236,133 output bytes. Model bytes:
1,519,209,243 (0.6B) and 4,079,450,110 (1.7B).

## Consequence for M-S2

M-S2's KEEP gate requires catching ≥50% of spine errors at ≤10% false-fire on
held-out. On this M-S1 dataset there is no clean (passing) held-out output, so
false-fire has no denominator and a failure head cannot be trained or evaluated
meaningfully. The follow-up stronger-spine M-S2 pilot (Qwen2.5-Coder-14B) is
recorded in [M-S2-RESULTS.md](M-S2-RESULTS.md); it also returned KILL because
the public split had only 2 clean examples, leaving no nonzero-catch threshold
under the 10% false-fire limit. No M-S2 KEEP is claimed.

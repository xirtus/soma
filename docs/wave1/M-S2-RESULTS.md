# M-S2 Disagreement Organ — result

**Run:** `MS2-20261215-01`  
**Verdict: KILL** (the public threshold selection has no nonzero-catch
threshold satisfying the declared false-fire limit; the held-out policy
degrades to never-escalate)  
**Protocol:** [M-S2-DISAGREEMENT-ORGAN.md](M-S2-DISAGREEMENT-ORGAN.md)

## What ran

M-S1's Qwen3-0.6B/1.7B spines had 0/120 passes, so M-S2 could not be trained or
evaluated against clean examples. The M-S2 pilot therefore used the pinned
stronger baseline **Qwen2.5-Coder-14B-Instruct** (`aedcc2d4...`) BF16 on the
same 48 public + 12 frozen held-out tasks, greedy, seed 0, `max_new_tokens=1024`.

The real local Rust/cargo verifier produced:

| Split | Pass | Fail | Base failure rate |
|---|---:|---:|---:|
| Public | 2/48 | 46 | 0.9583 |
| Held-out | 4/12 | 8 | 0.6667 |

The 6 passing tasks were `frame-000000cb`, `sex-hwdb-8156dc58`,
`frame-000003ec`, `frame-000003ee`, `struct-layout-000007d1`, and
`struct-layout-000007d3`. Failure classes across the 60 outputs:
`no_patch` 26, `apply_failed` 9, `test_failed` 9, `compile_error` 6,
`bad_path` 4, and 6 with no recorded failure class (all passes).

## Head and gate

Features were the 14B mid-layer residual tap at the last prompt token, the mean
same-layer tap over generated tokens, and the token-weighted M-S1 logit-lens
Jensen-Shannon surprise. `TapFailureHead` (PCA 12 + L2 logistic regression) was
fit on the 48 public tasks.

With only **2 clean public examples**, a 10% public false-fire limit allows
**zero** false positives. The head had no threshold with nonzero public catch
under that constraint, so the declared deterministic policy selected an
above-all-scores threshold (`1.000000001`, never escalate). On held-out it
therefore caught 0/8 errors with 0/4 false-fire: **KILL** on the pre-declared
`catch >= 0.50` / `false-fire <= 0.10` gate.

This is an **underpowered negative result**, not evidence that the organ
cannot work: with 46/48 public failures there are too few clean training
examples to select a useful threshold. A future M-S2 needs a spine/dataset with
more balanced public pass/fail examples (for example the 061 repair-panel
distribution) before the gate is meaningful.

The requested balanced follow-up is recorded in
[M-S2-POWER-061.md](M-S2-POWER-061.md) (`MS2-20261215-02`); it also returned
KILL on a held-out `stage` domain.

## Artifacts (checked into this branch)

- [receipt.json](M-S2-20261215-01/receipt.json) — Ed25519-signed receipt with
  head, threshold, confusion matrices, split manifest, policy rule
  `M-S2-TAP-1`, and gate
- [predictions.jsonl](M-S2-20261215-01/predictions.jsonl) — held-out decisions
  with rule IDs/budget
- [verdicts.jsonl](M-S2-20261215-01/verdicts.jsonl)
- [receipt.pub](M-S2-20261215-01/receipt.pub)

Full generation/head/outbox files remain under
`/Users/xmacbookm5/Projects/soma/a100-forge/wave1/ms2/MS2-20261215-01/`.
No network soma-hub upload was attempted; the local outbox manifest is
`published/soma-hub-outbox/outbox_manifest.json`.

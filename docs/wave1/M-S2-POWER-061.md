# M-S2 Disagreement Organ — balanced 061 power rerun

**Run:** `MS2-20261215-02`  
**Verdict: KILL**  
**Data:** sealed 061 Qwen2.5-Coder-14B-Instruct panel, 24 tasks × 2 matched
arms (`focus`, `repair`), 48 outputs. Labels are the sealed 061 local-scorer
labels; outputs were not regenerated.

The 061 panel has **22 passes / 26 failures** overall. I held out the entire
`stage` domain (12 outputs: 5 pass / 7 fail) and fit on the remaining 36
outputs (17 pass / 19 fail), a balanced training set that was not available
in the earlier 48-public split.

## Pipeline

- Replayed the exact 061 prompts and generated token ids through pinned
  Qwen2.5-Coder-14B-Instruct `aedcc2d4...` BF16; all 48 prompt token counts
  matched (`prompt_token_match=True`).
- Extracted the same M-S2 features: `h_mid_prompt`, `h_mid_output_mean`
  (layer 24 of 48, 5120 dims), and token-weighted logit-lens JS surprise.
- Fit `TapFailureHead` (PCA 12 + L2 logistic) on the 36 non-stage outputs and
  selected the threshold on those training outputs only, with the declared
  public false-fire limit 0.10.

## Result

On the training split the fitted scores saturated at 0/1: the only
nonzero-catch threshold flagged **6/17** clean examples (false-fire 0.353),
far above the 10% limit. The deterministic policy therefore selected an
above-all-scores threshold (`1.000000001`, never escalate). On the 12 held-out
stage outputs it caught **0/7 errors** with **0/5 false-fire** — **KILL**
under the declared `catch >= 0.50` / `false-fire <= 0.10` gate.

This is still a negative result, now with a balanced training split. The
stage-domain holdout has only 12 examples (5 clean), so it remains a small
held-out sample. The result does not establish that the failure organ cannot
work.

## Exploratory diagnostic (not the gate)

A separate 4-fold task-grouped CV on all 48 061 outputs, using a JSD-only
logistic head, reached **catch 0.50 (13/26)** at **false-fire 0.00 (0/22)**.
That is not the declared stage holdout, does not use the h_mid+JSD head, and
was not pre-registered; it is only a clue that logit-lens surprise may carry
in-distribution signal. It is not a KEEP claim.

## Artifacts

- [receipt.json](MS2-20261215-02/receipt.json) — signed receipt
- [predictions.jsonl](MS2-20261215-02/predictions.jsonl)
- [split_manifest.json](MS2-20261215-02/split_manifest.json)
- [verdicts.jsonl](MS2-20261215-02/verdicts.jsonl)
- Extractor and builder: `evals/ms2_extract_061.py`,
  `evals/ms2_prepare_power_061.py`
- Full generations/features and outbox:
  `/Users/xmacbookm5/Projects/soma/a100-forge/wave1/ms2/power_061/`

The earlier M-S2 run `MS2-20261215-01` remains immutable and unchanged.

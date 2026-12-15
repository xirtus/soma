# M-S1 Spine Error Atlas — protocol (run MS1-20261215-01)

Status: protocol fixed before results; execution complete as run
`MS1-20261215-01`. The signed KEEP/KILL receipt and confusion matrix are in
[M-S1-20261215-01/](M-S1-20261215-01/) and the result is in
[M-S1-RESULTS.md](M-S1-RESULTS.md).

## Models (frozen, bare)

- `Qwen/Qwen3-0.6B` at `c1899de289a04d12100db370d81485cdf75e47ca`, bf16,
  zero `.lobe`, zero `.handbook` clamps, no adapters.
- `Qwen/Qwen3-1.7B` at `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`, bf16,
  zero `.lobe`, zero `.handbook` clamps, no adapters.
- Greedy generation, seed 0, Qwen3 `enable_thinking=false` (the same
  no-think setting the eval reports use for Qwen3), `max_new_tokens=1024`.
  This is a declared pilot cap: a 4096-cap run was stopped after 14 public
  tasks because the weak spine spent the full budget on long failing
  completions; the 1024-cap run is the recorded atlas run, and no result from
  the abandoned cap is used in the receipt.
- Prompt format is exactly `evals/soma_evals/prompt.build_messages`; the local
  `ms1_spine_error_atlas.py prepare` writes the exact prompts and their hashes.

## Splits

- Public: all 48 tasks in `evals/tasks/public`; suite hash
  `blake3:cdb4766aaaa0f4149475d313be556c31ca60b2a24b4bec64e965b575ad0cd13e`.
- Frozen held-out: 12 locally generated tasks (6 `frame`, seeds 1001–1006;
  6 `struct-layout`, seeds 2001–2006), validated 12/12; suite hash
  `blake3:1af2e6685b113d37f441fa43aab8b9c529cce2c9ab260d34feb237d633fd8aae`.
  The hub's active `2026-12` hidden rotation is not available to this
  experiment, so this local split is the frozen held-out used here and is
  labelled as such.
- The held-out labels are never used to choose an atlas threshold.

## Logged features

For every generated token we classify a deterministic token type:
`keyword`, `identifier`, `number`, `string`, `punctuation`, `whitespace`,
`text`, `other`. From each task's output we select up to 8 tokens per token
type (evenly spaced, both endpoints) and run a second forward pass over the
prompt+completion. At every decoder layer we apply the final RMSNorm and
`lm_head` to those selected hidden states (the logit lens) and compute symmetric
Jensen–Shannon divergence in `[0,1]` against the final-layer logits.
Records are written per `(model, split, task, layer, token_type)` with token
count and mean/max/p90 JSD. This is a deterministic sample of tokens, not every
token; full per-token JSD is not retained.

## RealityVerifier

Local `cargo test --offline` in the repo's macOS sandbox via
`evals/soma_evals/verify.py`, using `evals/soma_evals/patch.py` for strict reply
parsing. One greedy answer per task; no hidden labels are visible to the model.

## Atlas flag and KEEP gate

For each model, task risk is the token-count-weighted mean of all selected
layer/token-type mean JSD values. The flag threshold is the 75th percentile of
the **public** task risks. A held-out task is atlas-flagged when its risk is
at or above that threshold.

KEEP requires, for each frozen model, that atlas-flagged held-out outputs fail
at at least 3× the held-out base failure rate. Otherwise the verdict is KILL.
The confusion matrix is published regardless of the verdict.

## Artifacts

Local artifacts (not hidden labels): `/Users/xmacbookm5/Projects/soma/a100-forge/wave1/ms1/`.
The final receipt is signed with Ed25519 using a run-local key from
`packages/soma-contract`.

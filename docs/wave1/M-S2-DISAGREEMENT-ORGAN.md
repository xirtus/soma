# M-S2 Disagreement Organ — protocol (run complete)

Status: runs `MS2-20261215-01` and the balanced 061 rerun
`MS2-20261215-02` both completed with **KILL**; see
[M-S2-RESULTS.md](M-S2-RESULTS.md) and the signed
[receipt](M-S2-20261215-01/receipt.json), plus
[M-S2-POWER-061.md](M-S2-POWER-061.md) and
[receipt](MS2-20261215-02/receipt.json).

## Why a stronger spine for the M-S2 pilot

M-S1 run `MS1-20261215-01` completed as **KILL** with the frozen Qwen3-0.6B
and Qwen3-1.7B spines: both passed 0/60, so the held-out base failure rate was
1.0 and there were no clean outputs. M-S2's gate requires catching spine errors
at ≤10% false-fire; with no clean held-out outputs, false-fire has no
denominator and no failure head can be trained or evaluated meaningfully.

The M-S2 pilot therefore uses the established pinned stronger baseline
`Qwen/Qwen2.5-Coder-14B-Instruct` at revision
`aedcc2d42b622764e023cf882b6652e646b95671` (BF16) to obtain both passing and
failing outputs on the same 48 public + 12 frozen held-out tasks. This is a
deliberate data-spine pivot for M-S2, not a change to the M-S1 result.

## Model / generation

- Qwen2.5-Coder-14B-Instruct, BF16, zero `.lobe`, zero `.handbook` clamps, no
  adapters.
- Greedy, seed 0, `max_new_tokens=1024`, exact prompt from
  `evals/soma_evals/prompt.build_messages`.
- 48 public tasks + 12 local frozen held-out tasks (same split manifest and
  hashes as M-S1). The held-out labels are not used to fit the head or choose
  its threshold.

## Features

For each output, from a forward pass with all hidden states:

- `h_mid_prompt`: mid-layer residual-stream vector at the last prompt token
  (layer index `len(hidden_states)//2`; 24 for the 48-layer spine).
- `h_mid_output_mean`: mean of the same mid-layer residual tap over all
  generated token positions.
- `jsd_token_mean`: token-weighted mean of the all-layer logit-lens symmetric
  Jensen–Shannon divergence from M-S1's extraction procedure.

The feature vector is `[h_mid_prompt, h_mid_output_mean, jsd_token_mean]`.

## M-S2 head and governed policy

`soma.critic.TapFailureHead` is a deterministic NumPy PCA(12)+L2 logistic
regression. It is fit on the 48 public tasks, with a public threshold chosen to
maximize public catch subject to public false-fire ≤0.10. Held-out is evaluated
once. The deterministic policy rule is `M-S2-TAP-1` with budget "one
verifier/cartridge escalation per flagged output."

**KEEP gate:** held-out catch ≥0.50 and held-out false-fire ≤0.10. Otherwise
KILL. If the held-out split lacks one class, the gate is unidentifiable and
the result is KILL with that reason (not a claim of KEEP).

The shared helper
`mlx_recover.lejepa_distill.build_tap_failure_features` builds the same feature
vector for future runtime integration.

## Artifacts

`/Users/xmacbookm5/Projects/soma/a100-forge/wave1/ms2/` will hold the signed
receipt, head, predictions, confusion table, and generation/verdict files.

# The world model (JEPA part) of `.soma`: first experiment

Design: `docs/soma-weights-v0.3-proposal.md`, section 4a. The question is narrow on purpose:
**can a small predictor, reading the frozen language model's own states, tell which of several
answers a real verifier will accept, better than the model's own log-probability does?** If
not, the world-model slot in `.soma` stays empty.

- `tasks.py`: struct-recovery tasks (one hidden field type of a `#[repr(C)]` struct, graded by a
  layout checker). Cheap, plentiful, and a 3B model gets some right and some wrong.
- `collect.py`: the model answers each task `k` times at a temperature; the verifier grades each
  answer (struct tasks, or the coding eval suite with cargo); Zebra's `/v1/embeddings` gives the
  states before the answer, of the answer, after the answer, and after the verifier's words.
- `fit.py`: on held-out tasks, pick one answer per task by the predicted outcome and compare
  with the pick by mean log-probability, a uniform pick and the best possible pick; paired sign
  test. Writes the predictor as an `.egm.safetensors` file (`soma.egm/0.3`): the predictor is
  one `pc_affine` factor from (before, action, after-answer) to the outcome latent.
- `macq/jepa-first.sh`: the run on the MacBook with Llama 3.2 3B.

What this version is and is not:

- The encoder is the frozen spine. Nothing is trained in it.
- The predictor and read-out are affine (PCA, then ridge regression in closed form, seconds on a
  laptop). `probe` in the results is the control: the same inputs regressed straight onto the
  verdict. The outcome latent earns its place only if `jepa` is not worse than `probe`.
- The verifier's words are a training target only. On a held-out task the predictor sees the
  prompt and the candidate answers.
- `ranks 16 and 256` are printed as a sensitivity check; the verdict is the one at rank 64,
  fixed before the first real run.

```
zebra serve MODEL.gguf --port 8080 -c 8192
python3 egm/jepa/collect.py struct --url http://127.0.0.1:8080 --n 300 --out runs/struct
python3 egm/jepa/fit.py runs/struct --out runs/struct/result.json
```

## First result (2026-12-06): no win

Llama 3.2 3B, 4 answers per task at temperature 0.8, verdict at rank 64. "Accepted" is the
share of tasks whose picked answer the verifier accepted.

| run | tasks (with mixed outcomes) | jepa | probe | logprob | random | best possible |
|---|---|---|---|---|---|---|
| struct, Mac, MLX 4-bit (`docs/macq/jepa-first`) | 53 (13) | 28.3% | 28.3% | 30.2% | 29.2% | 41.5% |
| struct, cloud CPU, Q4_K_M (stopped at 139 of 320 tasks, data not kept) | 139 (41) | 28.1% | 28.8% | 30.2% | 28.4% | 43.9% |
| coding evals, Mac (accepted = it compiles) | 8 (3) | 12.5% | 12.5% | 37.5% | 21.9% | 37.5% |

No sign test sees a difference (p from 0.5 to 1.0). On struct tasks nothing beats a uniform
pick, the log-probability included; the affine predictor explains little of the outcome latent
(held-out R2 0.16 in the cloud run, below zero on the Mac). So the world-model slot stays empty
for now. This was the smallest version, and it was small in data too:

- Embeddings are read on the CPU, at 29 tokens/s for the MLX 4-bit file on the M5, so the time
  budgets allowed 53 struct tasks and 8 of 21 eval tasks. A hidden-state output on the Metal
  path (or mlx-lm for the states) is the first thing to fix before a larger run.
- The whole-list task form gave no accepted answer at all (0 of 60), hence the one-field form.
- Not tried: a non-linear predictor, per-token states instead of pooled ones, states from a
  middle layer, more answers per task, a stronger spine.

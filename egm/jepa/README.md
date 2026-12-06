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

Results: see `docs/macq/jepa-first/RESULTS.md` once the Mac run has reported.

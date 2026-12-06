# F3: Fnords eval gate on Llama 3.2 3B Instruct (MLX 4-bit), 16 GB M5 MacBook

Recipe `packages/mlx-recover/recipes/eval-gate-llama3.2-3b-requant.yaml`, macq job
`macq/f3-eval-gate-llama32-3b.sh`, 25 min, peak job RSS 2.5 GiB, swap +0.34 GiB. Both suite gates
served the model with `mlx_lm.server` and ran `evals/soma-eval run --smoke` (suite
`soma-coding-smoke`, 21 tasks at this commit, hash `blake3:3d275e88…`).

| | gate_base (4-bit teacher) | gate_final (3-bit MLPs + DWQ) |
|---|---|---|
| bits/weight | 4.50 | 3.84 (1543 MB) |
| ppl (held-out) | 10.03 | 10.65 (ratio 1.062) |
| KL vs teacher / top-1 | 0 / 1.0 | 0.146 / 0.835 |
| smoke pass_rate | 0/21 | 0/21 |
| failures | 11 compile_error, 6 no_patch, 4 test_failed | 10 compile_error, 7 no_patch, 4 test_failed |

LoRA was discarded by its own safety rule (KL 0.159 → 0.201, rank 8, lr 1e-4); DWQ helped
(KL 0.256 → 0.159).

**What this shows.** The wiring works on real weights: two gates, two reports, their hashes in
state.json, one model process at a time, well inside 16 GB. It shows nothing about coding ability:
a 3B model solves none of these tasks, so both gates "passed" on 0 vs 0. Since this run the gate
records `suite_signal: false` in that case, logs a warning, and `package` writes no receipt from it.
A useful coding gate on this hardware needs a model that solves some tasks (a 7B+ coder, or easier
tasks), or finer metrics such as compile rate (in progress in the "first real eval numbers" thread).

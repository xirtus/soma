### evals (llama32-3b-mlx4, k=4, T=0.8)

32 answers on 8 tasks; the verifier accepted 21.9% of all answers; 3 tasks had both accepted and rejected answers (only there can a picker matter).

| pick by | accepted | on mixed tasks | mean level (0-3) | right order inside a task |
|---|---|---|---|---|
| jepa | 12.5% | 33.3% | 1.12 | 0.45 |
| probe | 12.5% | 33.3% | 1.12 | 0.45 |
| logprob | 37.5% | 100.0% | 1.50 | 0.91 |
| random | 21.9% | 58.3% | 1.28 |  |
| oracle | 37.5% | 100.0% | 1.50 |  |

- jepa vs logprob: 0 tasks better, 2 worse, two-sided sign test p = 0.500
- probe vs logprob: 0 tasks better, 2 worse, two-sided sign test p = 0.500
- jepa vs probe: 0 tasks better, 0 worse, two-sided sign test p = 1.000
- held-out R2 of the predicted outcome latent: -1.11
- verdict: **no difference the sign test can see**
- rank 16: jepa 25.0%, probe 37.5%, logprob 37.5% (no difference the sign test can see)
- rank 256: jepa 12.5%, probe 12.5%, logprob 37.5% (no difference the sign test can see)

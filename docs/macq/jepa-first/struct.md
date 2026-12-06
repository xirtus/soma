### struct (llama32-3b-mlx4, k=4, T=0.8)

212 answers on 53 tasks; the verifier accepted 29.2% of all answers; 13 tasks had both accepted and rejected answers (only there can a picker matter).

| pick by | accepted | on mixed tasks | mean level (0-3) | right order inside a task |
|---|---|---|---|---|
| jepa | 28.3% | 46.2% | 1.49 | 0.63 |
| probe | 28.3% | 46.2% | 1.49 | 0.63 |
| logprob | 30.2% | 53.8% | 1.57 | 0.59 |
| random | 29.2% | 50.0% | 1.51 |  |
| oracle | 41.5% | 100.0% | 1.79 |  |

- jepa vs logprob: 3 tasks better, 4 worse, two-sided sign test p = 1.000
- probe vs logprob: 3 tasks better, 4 worse, two-sided sign test p = 1.000
- jepa vs probe: 0 tasks better, 0 worse, two-sided sign test p = 1.000
- held-out R2 of the predicted outcome latent: -0.15
- verdict: **no difference the sign test can see**
- rank 16: jepa 30.2%, probe 30.2%, logprob 30.2% (no difference the sign test can see)
- rank 256: jepa 24.5%, probe 26.4%, logprob 30.2% (no difference the sign test can see)

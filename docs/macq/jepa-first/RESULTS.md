# First world-model experiment: Llama 3.2 3B on the MacBook

Commit: soma 4fc837c, Zebra 1ec284d. macOS 27.0.1, Apple M5, 16 GB.
Model: mlx-community/Llama-3.2-3B-Instruct-4bit as a Zebra GGUF. Encoder speed: 29 tokens/s (1321 tokens in 45.0 s), vector size 3072.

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
Collecting took 81 min.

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
Collecting took 116 min.


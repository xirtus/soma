# Whole-batch fallback on the known Python regression

The standard 40 GB A100 completed `037-mb058-r011` in 132.39 worker seconds. Both [preregistered regression and cost gates](PROTOCOL.md) passed. Raw cache reproduced the wrong choice H in both repeats. The guard reran all four requests in that batch, matched the complete plain logit vector and restored the correct choice G. Its other batches also matched plain decisions. Both repeats ended at 78/86 for guard and plain, compared with 77/86 for raw cache.

| Repeat | Plain warm s | Guard warm s | Full batch retries | Time in retries s |
|---|---:|---:|---:|---:|
| 1 | 5.049 | 3.121 | 3 | 0.809 |
| 2 | 5.078 | 3.124 | 3 | 0.815 |

Combined warm savings were 38.2% and 38.5%. Setup-inclusive time fell from 101.990 to 100.062 s and from 102.019 to 100.065 s using shared measured startup. The same 86 requests supplied the original failure. This measured correction establishes a regression test for that behavior and no independent quality or production approval. [Scored archive](../colab_20261214/037-mb058-r011/scored.json).

# Guarded routing on fresh SQL catalogs

Run `039-mb058-r012` finished in 124.36 worker seconds. All four model paths returned the same choices in both repeats and solved 51/64. The best CPU rule scored 42/64 using the ready cohort. An offline CPU control with future arrivals available scored 50/64. The guard made five charged retries per repeat. No raw cache decision differed from plain, so this fixture observed no corrected decisions.

| Repeat | Plain warm s | Guard warm s | Warm time saved | Faster sessions |
|---|---:|---:|---:|---:|
| 1 | 3.493 | 3.168 | 9.3% | 7/8 |
| 2 | 3.514 | 3.182 | 9.4% | 6/8 |

The preregistered warm gate required a 20% saving in each repeat. Neither crossed it. Two short sessions took the plain route in both arms, so their timing comparison provides no mechanism-specific speed evidence. All six eligible sessions were faster in each repeat. The exact-choice and quality conditions passed, and the combined decision is **KILL** for this measured path. [Scored archive](../colab_20261214/039-mb058-r012/scored.json).

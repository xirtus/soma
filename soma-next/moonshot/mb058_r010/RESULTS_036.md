# Guarded source routing on the standard A100

Run `036-mb058-r010` completed in 169.24 worker seconds. The [frozen panel gate](PROTOCOL.md) passed in both repetitions. Guard and plain agreed on all 150 routed requests per repeat, including 22 dependent sparse requests. Both main panels scored 62/64. The combined exact routing score was 146/150. Run setup and all scoring outputs are in the [verified archive](../colab_20261214/036-mb058-r010/scored.json).

| Repeat | Plain warm s | Guard warm s | Warm time saved | Plain setup-inclusive s | Guard setup-inclusive s |
|---|---:|---:|---:|---:|---:|
| 1 | 11.793 | 5.588 | 52.6% | 108.916 | 102.711 |
| 2 | 11.872 | 5.613 | 52.7% | 108.994 | 102.736 |

Guard synchronously reran three groups per repeat, charging about 0.90 seconds in each. Raw cache already matched all of the plain choices on this fixture. These measurements confirm the guard ran and retained parity here. They provide no observed correction of a raw cache error. The known erroneous near-tie in r009 remains the separate regression case. The threshold is empirical and no production policy is authorized.

# 2026-12-19T07-41-15Z_wave339_bigteacher_parse_lex_distill

- **Timestamp:** `2026-12-19T07:41:15Z`
- **Teacher:** `deepseek/deepseek-flash` (`cot_access=summary`, `effort=high`)
- **Domain:** `colab-eval`
- **Verifier:** `FAIL` via `wave339_bigteach_parse_lex_results.json: gen1_lex_bo4_10 >= 8/10 AND core_drift_pct <= +0.15%` (repaired=False)

## Task
Wave 339: 14B-teacher (NF4) to 1.5B parse_lex_c99 distillation. Compare against the v4.7 parse_lex_c99 1.5B cartridge at DoRA alpha 0.85, harvest LEX_TRAIN_8 with verify_c99_fenced, distill a rank-4 QERA null-space cartridge at 240 tokens, and sweep DoRA for the 8/10 and +0.15% drift gate.

## Context
Repo: /Users/xmacbookm5/Projects/soma; Colab deepseek-gpu-rsi L4 (freshly re-seeded). v4.7 parse_lex_c99 stage1 7/10, total 9/10; Wave 250 3B teacher got 9/10 but only harvested 4/8.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Continue the 14B-teacher sweep on parse_lex_c99, a remaining weak C99 arm. Use the verified rle teacher template, its v4.7 alpha 0.85, and the task's 240-token budget.
**Action:**
```
Generated experiment_wave339_bigteacher_parse_lex_distill.py with LEX constants, /tmp/rsi-lexc99-14bteacher-1p5b-gen1-r4.soma_cart, alpha 0.85; launched via soma_colab_runner.py.
```
**Observation:**
```
14B teacher LEX_UNSEEN_10 greedy=10/10 Bo4=10/10; harvested 7/8 LEX_TRAIN_8 winners. v4.7 parse_lex baseline greedy=1/10 Bo4=4/10 at alpha 0.85, drift=-0.0054%. Sweep: 0.35 5/7 (-0.0658%); 0.45 5/7 (-0.1035%); 0.65 5/7 (-0.1238%); 0.85 4/6 (-0.1124%); 1.25 4/6 (-0.2425%). Best new arm 7/10 Bo4 at alpha 0.65, still below the 8/10 gate: KILL. elapsed 275.45s; 94.42 KB, CRC32 0xC5C08D08.
```

## Verifier Notes
KILL: teacher was perfect at 10/10 greedy and Bo4, but the best student reached only 7/10 Bo4 at alpha 0.65 (drift -0.1238%). Improvement from 4/10 baseline but one task below gate. v4.12 remains the gate-qualified champion.

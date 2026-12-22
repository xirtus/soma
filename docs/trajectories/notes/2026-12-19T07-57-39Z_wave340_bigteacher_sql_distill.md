# 2026-12-19T07-57-39Z_wave340_bigteacher_sql_distill

- **Timestamp:** `2026-12-19T07:57:39Z`
- **Teacher:** `deepseek/deepseek-flash` (`cot_access=summary`, `effort=high`)
- **Domain:** `colab-eval`
- **Verifier:** `PASS` via `wave340_bigteach_sql_results.json: gen1_sql_bo4_10 >= 8/10 AND core_drift_pct <= +0.15%` (repaired=True)

## Task
Wave 340: 14B-teacher (NF4) to 1.5B sql distillation. Compare against the v4.7 sql 1.5B cartridge at default DoRA alpha 1.0; harvest SQL_TRAIN_8 through a fence-tolerant run_sql_test wrapper; distill rank-4 QERA cartridge at 160 tokens; sweep DoRA for the 8/10 and +0.15% drift gate.

## Context
Repo: /Users/xmacbookm5/Projects/soma; Colab deepseek-gpu-rsi L4. v4.12 is current champion 355/427. v4.7 sql stage1 7/10, total 8/10; Wave 57 1.5B SQL was 5->7, KEEP. v4.7 sql uses restored full cartridge /tmp/rsi-sql-3b-to-1p5b-r4.soma_cart.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** After v4.12 became champion, continue the 14B-teacher sweep on SQL, a weak arm (7/8) with a likely big-model advantage. Its run_sql_test rejects Markdown fences, so wrap it to strip fenced SQL first; baseline alpha defaults to 1.0.
**Action:**
```
Generated experiment_wave340_bigteacher_sql_distill.py with SQL constants, verify_sql_fenced wrapper, OLD_CART_OUT=/tmp/rsi-sql-3b-to-1p5b-r4.soma_cart, new path /tmp/rsi-sql-14bteacher-1p5b-gen1-r4.soma_cart, alpha 1.0 baseline and max_new_tokens=160. First launch failed due missing verifier arg in harvest; restored verify_sql_fenced and fence_lang=sql; relaunched.
```
**Observation:**
```
14B teacher SQL_UNSEEN_10 greedy=9/10 Bo4=9/10; harvested 8/8 SQL_TRAIN_8 winners. v4.7 sql baseline greedy=6/10 Bo4=7/10 at alpha1.0, drift=-0.3116%. Sweep: 0.35 6/8 (-0.1948%); 0.45 6/8 (-0.0365%); 0.65 7/9 (-0.2579%), early-stop. KEEP at alpha0.65: 9/10 Bo4, drift -0.2579%. Cart 94.42 KB CRC32=0x7DF52EF7; elapsed 109.63s.
```

## Verifier Notes
KEEP at DoRA 0.65: 9/10 Bo4 (baseline 7/10), drift -0.2579% (healing). 14B teacher 9/9 and harvest 8/8. New 14B-teacher KEEP; candidate to add to v4.12 champion.

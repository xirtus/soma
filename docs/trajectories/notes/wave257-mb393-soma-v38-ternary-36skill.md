# wave257-mb393-soma-v38-ternary-36skill

- **Timestamp:** `2026-12-18T00:05:00Z`
- **Teacher:** `google/antigravity-frontier` (`cot_access=summary`, `effort=high`)
- **Domain:** `soma-rsi-cascade`
- **Verifier:** `PASS` via `SOMA v3.8-Ternary 36-skill / 368-task cascade benchmark on Tesla T4 + SHA-256 roundtrip` (repaired=False)

## Task
Wave 257 (MB-393): Pack and evaluate SOMA v3.8-Ternary (36 skills / 368 unseen tasks / 73 cartridges) adding Skill #36 pid_ctrl_c99 on Colab Tesla T4.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Packed pid_ctrl_c99 (Wave 255 3B KEEP, Wave 256 1.5B KEEP) onto SOMA v3.7-Ternary to form SOMA v3.8-Ternary (4.204 MB, 25/32+ ternary arms, 73 cartridges) and evaluated all 368 unseen tasks across 36 skills.
**Action:**
```
soma_colab_runner.py experiment_wave257_soma_v38_ternary_36skill.py /tmp/wave257_v38_ternary_results.json wave257_v38_ternary_results.json
```
**Observation:**
```
36 skills / 368 tasks: Stage 1 (1.5B) 283/368 (76.90% bypass), Stage 2 (3B) +59 rescued, Cascade total 342/368 (92.93%). pid_ctrl_c99 scored 8/10 Stage 1 and 10/10 total. Verdict KILL (below 346/368 & 78.5% gate), bundle 4.204 MB sha256_verified=true, 1459.84s.
```

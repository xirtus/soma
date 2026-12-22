# 2026-12-19T12-17-05Z_wave350_headroom_extra_sampling

- **Timestamp:** `2026-12-19T12:17:05Z`
- **Teacher:** `deepseek/deepseek-flash` (`cot_access=summary`, `effort=high`)
- **Domain:** `soma-rsi-cascade`
- **Verifier:** `PASS` via `wave350_headroom_results.json: total_after_extra >=432 (v4.12 427 + 5); v4.12 bundle SHA verified` (repaired=True)

## Task
Wave 350: test-time headroom diagnostic on v4.12. Replay the baseline cascade, add 12 extra 1.5B samples to every Stage-1 failure (same feedback prompt, T=.55, top_p=.92), then add 12 extra 3B samples to final residuals (T=.88, top_p=.92), accepting on the deterministic verifier. Pre-registered gate: final total >= 432.

## Context
Repo: /Users/xmacbookm5/Projects/soma; Colab deepseek-gpu-rsi L4. v4.12 standard-budget champion: Stage1 355, total 427. Wave 349 oracle route: 358/424. Scout prediction: repeated sampling may add significant coverage with a real verifier (LLM Monkeys). This run's baseline Stage1 came in at 347 (run-to-run variance).

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Use the deterministic verifier to measure headroom from extra test-time sampling only on failures, without training. Implement 12 extra Stage1 samples and 12 extra Stage2 samples with per-task failure IDs and a pre-registered >=432 total gate.
**Action:**
```
Generated experiment_wave350_headroom_extra_sampling_v412.py from wave338. First attempt failed after Stage1 because in-place weight.copy_ ran outside torch.no_grad; wrapped the Stage1 extra block in torch.no_grad, added 4-prompt chunking for VRAM, fixed, and relaunched via soma_colab_runner.py.
```
**Observation:**
```
Baseline Stage1=347/448 (77.5%, 661.9s), 101 failures. Stage1 extra 12: +44 solved -> 391/448 (87.3%) and 57 failures. Stage2 baseline on those: 37 rescued, then Stage2 extra 12: +7 -> 44 Stage2 rescues. FINAL=435/448 (97.1%), 13 misses. bundle v4.12 5.479MB SHA=True. elapsed 1945.77s. verdict HEADROOM_PASS. Field baseline_total=384 computed as baseline_stage1+stage2_ok is not a fair no-extra baseline because Stage2 ran after extra sampling; fair v4.12 baseline is 355/427. final fail ids: [7,12,45,47,175,176,182,211,243,308,336,399,443].
```

## Verifier Notes
HEADROOM_PASS: 391/448 Stage1 and 435/448 total with same v4.12 weights at a larger test-time budget. +44 Stage1 solves and +7 Stage2 solves from extra sampling. This is the first large, clear effect beyond noise. Not a new bundle; needs a repeat to confirm and cost accounting. v4.12 at standard budget remains bundle champion; v4.15 remains best standard-budget Stage1.

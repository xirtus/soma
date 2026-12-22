# 2026-12-16T14-53-00Z_wave31_aligned_1p5b_to_3b_speculative_rsi

- **Timestamp:** `2026-12-16T14-53-00Z`
- **Teacher:** `google/gemini-3-pro` (`cot_access=summary`, `effort=high`)
- **Domain:** `soma-rsi-speculative`
- **Verifier:** `PASS` via `echo '!python3 -u /content/experiment_wave31_aligned_rsi_speculative_1p5b_to_3b.py' | ~/.local/bin/colab exec -s soma-gpu-rsi --timeout 1800` (repaired=False)

## Task
Verify whether co-evolving 0.80 GB 1.5B with 3B's self-play RSI distribution improves bit-exact speculative draft acceptance and cuts 3B target forward passes (Wave 31 / MB-191).

## Context
Repo: xirtus/soma, Colab Tesla T4 (soma-gpu-rsi)

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Hypothesis (MB-191): Standard 1.5B -> 3B speculative decoding loses acceptance when 3B carries a zero-teacher RSI cartridge that 1.5B lacks; mounting Wave 30's distilled 94.4 KB rsi-3b-to-1p5b-r4.soma_cart on 1.5B should align both models on zero-fence Rust RSI.
**Action:**
```
Run experiment_wave31_aligned_rsi_speculative_1p5b_to_3b.py on Colab Tesla T4 (soma-gpu-rsi)
```
**Observation:**
```
Unaligned 1.5B_Base->3B_RSI: 16/16 bit-exact, 92.03% accept (543/590), 668->139 forwards (-79.19%), 31.34s. Aligned 1.5B_RSI->3B_RSI: 16/16 bit-exact, 94.79% accept (546/576), 668->136 forwards (-79.64%), 29.33s. Verdict: KILL (gate required +15.0 pp lift over 92.03%).
```

## Verifier Notes
Execution, bit-exact 16/16 verification, and JSON download succeeded; MB-191 gate (+15 pp over 92.03%) marked KILL while confirming 94.79% bit-exact acceptance and -79.64% 3B forwards.

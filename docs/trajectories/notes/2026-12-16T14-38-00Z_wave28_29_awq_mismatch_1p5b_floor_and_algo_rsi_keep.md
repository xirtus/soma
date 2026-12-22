# 2026-12-16T14-38-00Z_wave28_29_awq_mismatch_1p5b_floor_and_algo_rsi_keep

- **Timestamp:** `2026-12-16T14:38:00Z`
- **Teacher:** `google/gemini-4-hydrogen-medium` (`cot_access=summary`, `effort=high`)
- **Domain:** `colab-t4-rsi-forge`
- **Verifier:** `PASS` via `rustc --edition 2021 --test + eval_gate Core PPL (wave28_synthesis_results.json & wave29_rsi_results.json)` (repaired=True)

## Task
Execute Wave 28_r002 (AWQ+Q4_1 + Monotone-Gen1 + CoT-Proxy) and Wave 29 (MB-187 0.80 GB 1.5B RSI + MB-188 1.55 GB 3B from-scratch Rust algorithm self-play) on Colab Tesla T4.

## Context
Repo: /Users/xmacbookm5/Projects/soma, Colab session: soma-gpu-rsi (Tesla T4 16GB).

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Fix Wave 28 cartridge path from rejected Gen-3 to kept Monotone-Gen1 (11/16) and re-run AWQ+Q4_1 + O(1)-KV + CoT-Proxy synthesis.
**Action:**
```
python3 -u /content/experiment_wave28_awq_rsi_hard_rust_and_ttca.py
```
**Observation:**
```
Wave 28_r002: Core PPL 1.7439 -> 1.7566, Rust 1x jumped 0/16 -> 10/16, TTCA 4/12 -> 5/12. Identified AWQ-Cartridge Basis Mismatch (13/16 on matched Q4_1 vs 10/16 when post-hoc AWQ rescales W).
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Test MB-187 (0.80 GB Q4_1 1.5B solo self-play RSI) and MB-188 (1.55 GB Q4_1 3B from-scratch Rust algorithm self-play + CoT-Proxy across 12 unseen rustc-verified algorithms).
**Action:**
```
python3 -u /content/experiment_wave29_hard_rust_algorithms_and_3b_to_1p5b_rsi.py
```
**Observation:**
```
MB-187 KILL: 0.80 GB 1.5B solo self-play stayed 0/16 -> 0/16 (-0.0176% drift), establishing the Self-Play Capacity Floor (1.5B needs 3B/14B teacher distillation). MB-188 KEEP: 1.55 GB 3B self-harvested 4/8 train algos (0 human labels) + CoT-Proxy -> jumped unseen from-scratch Rust algorithms 0/12 -> 6/12 (+50.0 pp!) at -0.8377% Core PPL healing.
```

## Verifier Notes
MB-188 KEEP (+50.0 pp from-scratch Rust algos at -0.8377% Core healing); extracted Self-Play Capacity Floor (MB-187) & AWQ-Cartridge Basis Mismatch (Wave 28_r002).

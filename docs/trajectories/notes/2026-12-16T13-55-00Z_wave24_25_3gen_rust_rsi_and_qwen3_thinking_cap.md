# 2026-12-16T13-55-00Z_wave24_25_3gen_rust_rsi_and_qwen3_thinking_cap

- **Timestamp:** `2026-12-16T13:55:00Z`
- **Teacher:** `google/gemini-4-hydrogen-medium` (`cot_access=summary`, `effort=high`)
- **Domain:** `colab-t4-rsi-forge`
- **Verifier:** `PASS` via `rustc --edition 2021 --test verification + eval_gate Core PPL (wave24_rsi_results.json & wave25_mb184_results.json)` (repaired=False)

## Task
Execute Wave 24 (MB-182 3-gen closed-loop Rust RSI + MB-183 lossless block-trie verify on 1.55 GB Q4_1 3B) and Wave 25 (MB-184 Qwen3-4B-Thinking-2507 thinking-cap repair) on Colab Tesla T4.

## Context
Repo: /Users/xmacbookm5/Projects/soma, Colab session: soma-gpu-rsi (Tesla T4 16GB, native float16), keeping local 16GB M5 Mac free for user Rust game project.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** A100/H100/L4/G4 returned HTTP 503 capacity unavailable, while Tesla T4 provisioned immediately. Switch Wave 24 and Wave 25 dtype selection dynamically to float16 on sm_<80 (Turing T4) to unlock native Tensor Cores while keeping bfloat16 on Ampere+.
**Action:**
```
edit_file(experiment_wave24_rsi_3gen_and_fast_m5_target.py) && edit_file(experiment_wave25_qwen3_thinking_cap_repair_and_32b_rsi.py)
```
**Observation:**
```
Both scripts compiled cleanly and executed on Tesla T4 with rustc 1.75.0 installed.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Run MB-182 (3-gen zero-teacher zero-human-label Rust RSI) and MB-183 (MB-115 lossless block-trie verify on Gen 3) on Qwen2.5-Coder-3B Q4_1 + O(1)-KV.
**Action:**
```
python3 -u /content/experiment_wave24_rsi_3gen_and_fast_m5_target.py
```
**Observation:**
```
MB-182 KEEP: Gen0 1x=0/16, Gen0 Bo4=0/16 -> Gen1=9/16 (+0.2396% drift) -> Gen2=0/16 (+0.1348% drift) -> Gen3=10/16 (62.5%, +62.5 pp, +0.0434% Core drift, E[TTCA]=4.01s, 124.4 KB CRC 0x6ECDD92C). MB-183 KEEP: 16/16 bit-exact match, forward passes 737 -> 438 (-40.57%, -13.1% wall).
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Test MB-184 (empty <think></think> CoT-Proxy prefill @ cap=256 vs unconstrained <think> @ cap=768) on Qwen/Qwen3-4B-Thinking-2507 across RSI_UNSEEN_16.
**Action:**
```
python3 -u /content/experiment_wave25_qwen3_thinking_cap_repair_and_32b_rsi.py
```
**Observation:**
```
MB-184 KILL: Both arms hit 16/16 truncations and 0/16 passes (tokens cut 66.7%, 768 -> 256), proving an RL-trained Thinking model still rambles/fences post-</think> without a Null-Space Zero-Fence/CoT-Proxy cartridge.
```

## Verifier Notes
MB-182 KEEP (+62.5 pp 0-human-label Rust RSI at +0.0434% drift) and MB-183 KEEP (16/16 bit-exact, -40.57% forwards); MB-184 KILL (empirical law on RL thinking models).

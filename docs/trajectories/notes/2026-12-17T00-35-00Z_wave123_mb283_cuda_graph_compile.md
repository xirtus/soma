# 2026-12-17T00-35-00Z_wave123_mb283_cuda_graph_compile

- **Timestamp:** `2026-12-17T00-35-00Z`
- **Teacher:** `google/gemini-antigravity` (`cot_access=summary`, `effort=high`)
- **Domain:** `inference_speedup`
- **Verifier:** `FAIL` via `python3 -u /content/experiment_wave123_cuda_graph_compile_1p5b.py` (repaired=False)

## Task
MB-283 (Wall #3 Moonshot #25): StaticCache + torch.compile(reduce-overhead) CUDA-Graph decode on 0.80 GB 1.5B batch=1.

## Context
Repo: xirtus/soma, dir: soma-next/moonshot, GPU: Colab Tesla T4 (soma-gpu-rsi)

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Compare 1.5B Eager batch=1 vs StaticCache + torch.compile(reduce-overhead) with cudagraph_trees_generation_cloning='user_visible' on 20 c99+dsc tasks.
**Action:**
```
python3 -u /content/experiment_wave123_cuda_graph_compile_1p5b.py
```
**Observation:**
```
KILL (0.37x): 1.5B Eager=27.18 tok/s (17/20), Static+Compile=10.09 tok/s (17/20) due to StaticCache cumulative_length mutation triggering CUDAGraph skips/recompiles, elapsed_s=326.8.
```

## Verifier Notes
Wave 123 KILL: torch.compile+StaticCache degraded batch=1 to 10.09 tok/s on HF Qwen2; Arm-Grouped batch=10 (Wave 113, 178.49 tok/s) remains our 4.33x winner.

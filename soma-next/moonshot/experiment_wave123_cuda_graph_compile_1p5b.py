#!/usr/bin/env python3
"""experiment_wave123_cuda_graph_compile_1p5b.py — Wave 123 Moonshot #25 (`MB-283`):

Tests **Wall #3 Moonshot #25 (CUDA-Graph Decode via `StaticCache` + `torch.compile(mode="reduce-overhead")`)**
on `0.80 GB Q4_1 1.5B` at `batch=1` across `20` tasks (`c99` 10 + `dsc` 10):
  - Baseline (Wave 112 `1.5B Eager batch=1`): `26.37 tok/s`.
  - Benchmarks:
      1. `1.5B Eager batch=1` (`20` tasks)
      2. `1.5B StaticCache + torch.compile(reduce-overhead)` (1 warmup + `20` timed tasks!)
  - Keep Gate: `speedup >= 1.40x` (`>= 37 tok/s` at `batch=1`) AND `0` accuracy regression!
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiment_mb079_r002_svd_guarded_10node_hive import apply_svd_guarded_hive  # noqa: E402
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import (  # noqa: E402
    O1MaskWrapper,
    quantize_spine_asym_4bit_inplace,
)
from experiment_wave68_c99_systems_rsi import C_SYS, C_UNSEEN_10, run_c_test  # noqa: E402
from experiment_wave106_embedded_ds_c99_rsi import DSC_SYS, DSC_UNSEEN_10  # noqa: E402


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"WAVE 123 `MB-283` CUDA-GRAPH STATIC-KV TORCH.COMPILE `batch=1` on {hw}")
    print("=" * 94, flush=True)

    HOST_1P5B = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
    tok = AutoTokenizer.from_pretrained(HOST_1P5B)
    m15 = AutoModelForCausalLM.from_pretrained(HOST_1P5B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    m15.eval()
    quantize_spine_asym_4bit_inplace(m15, 64)
    n15 = len(m15.model.layers)
    full15 = {0, 4, 8, 12, 16, 20, 24, n15 - 1}
    for i in range(n15):
        m15.model.layers[i] = O1MaskWrapper(m15.model.layers[i], sink=4, win=128, enabled=(i not in full15))

    # Merge c99+dsc avg (Wave 122 showed zero-swap works great!) so weight ptrs stay static
    c_c99 = load_soma_cart("/tmp/rsi-c99-3b-to-1p5b-r4.soma_cart", device)[0]
    c_dsc = load_soma_cart("/tmp/rsi-dsc-1p5b-gen1-r4.soma_cart", device)[0]
    keys = sorted(set(c_c99.keys()) | set(c_dsc.keys()))
    bw = {k: getattr(m15.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() for k in keys}
    apply_svd_guarded_hive(m15, bw, [c_c99, c_dsc], orthogonal=True)

    def fmt(sys_p: str, usr_p: str) -> str:
        return tok.apply_chat_template([{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}], tokenize=False, add_generation_prompt=True)

    tasks = [(C_SYS, p, h) for p, h in C_UNSEEN_10] + [(DSC_SYS, p, h) for p, h in DSC_UNSEEN_10]

    def run_eval(gen_fn, use_static: bool, tag: str) -> dict:
        ok, toks = 0, 0
        ts = time.time()
        with torch.no_grad():
            for sys_p, usr_p, h in tasks:
                ids = tok(fmt(sys_p, usr_p), return_tensors="pt").input_ids.to(device)
                kw = {"max_new_tokens": 160, "do_sample": False, "pad_token_id": tok.eos_token_id}
                if use_static:
                    kw["cache_implementation"] = "static"
                out = gen_fn(ids, **kw)
                toks += out.shape[1] - ids.shape[1]
                if run_c_test(tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True), h)[0]:
                    ok += 1
        dt = time.time() - ts
        res = {"ok": ok, "tokens": toks, "s": round(dt, 2), "tok_s": round(toks / dt, 2)}
        print(f"  [{tag}] ok={ok}/20 | {toks} toks | {dt:.2f}s ({res['tok_s']} tok/s)", flush=True)
        return res

    r_eager = run_eval(m15.generate, use_static=False, tag="1.5B Eager")

    import torch._inductor.config as icfg
    icfg.triton.cudagraph_trees_generation_cloning = "user_visible"
    m15.forward = torch.compile(m15.forward, mode="reduce-overhead", fullgraph=False)
    # Warmup 2 calls for CUDA graph capture
    with torch.no_grad():
        w_ids = tok(fmt(C_SYS, C_UNSEEN_10[0][0]), return_tensors="pt").input_ids.to(device)
        for _ in range(2):
            m15.generate(w_ids, max_new_tokens=32, do_sample=False, pad_token_id=tok.eos_token_id, cache_implementation="static")

    r_comp = run_eval(m15.generate, use_static=True, tag="1.5B Static+Compile")

    sp = round(r_eager["s"] / max(0.01, r_comp["s"]), 2)
    keep = (sp >= 1.40) and (r_comp["ok"] >= r_eager["ok"])
    out = {
        "wave": "wave123_cuda_graph_compile_1p5b",
        "hardware": hw,
        "eager": r_eager,
        "compiled_static": r_comp,
        "speedup": sp,
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave123_compile_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 123 VERDICT: {out['verdict']} | Speedup={sp}x ({r_eager['tok_s']} -> {r_comp['tok_s']} tok/s) | {out['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

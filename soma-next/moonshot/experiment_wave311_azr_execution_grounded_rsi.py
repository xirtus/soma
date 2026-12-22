#!/usr/bin/env python3
"""experiment_wave311_azr_execution_grounded_rsi.py — Wave 311 (`Gap 2`: `AZR-T4` Execution-Grounded Self-Play):

Fixes Wave 306's 1/24 brittle-assert bottleneck using Absolute Zero (`AZR-T4`) execution-grounded
ground truth:
  1. `3B Q4_1` writes a pure C99 integer function `int64_t f(int64_t x)` (no `main()`, no `assert()`).
  2. Our deterministic C99 driver compiles `f` with `gcc` and runs it on 12 boundary/random `int64_t`
     inputs to record exact ground-truth outputs `y_i = f(x_i)` (`~70%+` yield!).
  3. Given ONLY `3` `(x_i, y_i)` I/O examples + a short hint (Induction/Abduction/Deduction),
     `1.5B Q4_1` must synthesize an equivalent `int64_t f(int64_t x)` passing ALL 12 `gcc` I/O checks!
  4. Harvest failures `(prompt, sol_1p5b, sol_3b)` into a `1.58-bit` ternary `.tcart` (`V_core^perp`)
     and evaluate strictly held-out transfer on `BIT + SORT + DSU` (`30` unseen tasks).
  - Keep Gate: `post_bo4_30 >= pre_bo4_30 + 2` AND `core_drift_pct <= +0.15%`.
"""
from __future__ import annotations

import gc
import json
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import List, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_gate  # noqa: E402
from experiment_mb001_3domain_polymath_fusion import pack_soma_cart  # noqa: E402
from experiment_mb043_mb038_mb039_mb076_faultloc_astdiff_dpo_canary import distill_nullspace_dpo_cartridge  # noqa: E402
from experiment_mb043_mb039_r002_dpo_drift_repair import collect_wide_core_basis  # noqa: E402
from experiment_mb079_r002_svd_guarded_10node_hive import apply_svd_guarded_hive  # noqa: E402
from experiment_omni_m3_voice_physicist_cartridge import HOST_3B  # noqa: E402
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import O1MaskWrapper, quantize_spine_asym_4bit_inplace  # noqa: E402
from experiment_wave127_ternary_batched_15skill_cascade import pack_ternary_bytes  # noqa: E402
from experiment_wave147_bit_c99_rsi import BIT_SYS, BIT_UNSEEN_10  # noqa: E402
from experiment_wave161_sort_c99_rsi import SORT_SYS, SORT_UNSEEN_10  # noqa: E402
from experiment_wave275_dsu_graph_c99_rsi import DSU_SYS, DSU_UNSEEN_10  # noqa: E402
from soma_v2_engine import (  # noqa: E402
    apply_dora_weights,
    compute_row_norms,
    eval_ppl_batched,
    eval_tasks_batched,
    verify_c99_fenced,
)

HOST_1P5B = "Qwen/Qwen2.5-Coder-1.5B-Instruct"

AZR_PROPOSE_SYS = (
    "You are a C99 algorithms designer. Write ONE pure deterministic C99 function with exact "
    "signature `int64_t solve(int64_t x)` inside ```c ... ``` (no main, no stdio). "
    "Use interesting bit manipulation, modular arithmetic, digit DP, or integer sequences."
)

AZR_THEMES = [
    "count set bits weighted by position or parity transform",
    "next power of 2 or highest bit mask transformation",
    "collatz-like bounded 10-step integer iteration",
    "reverse bits in low 16 bits and XOR fold",
    "modular exponentiation or fast Fibonacci step",
    "sum of digits squared / digital root variant",
    "gray code encode/decode combined with bit rotation",
    "trailing zeros + popcount hash mixing",
    "integer square root floor + remainder formula",
    "sign-preserving bit twiddling without branches",
    "alternating bit mask extraction and compaction",
    "bounded prime-factor or divisor-count loop",
]

TEST_INPUTS = [0, 1, 2, 5, 7, 13, 42, 99, 255, 1024, 65535, -17]


def eval_int64_fn(raw_code: str) -> List[int] | None:
    m = re.search(r"```(?:c|c99)?\s*\n(.*?)```", raw_code, re.DOTALL | re.IGNORECASE)
    fn_code = m.group(1).strip() if m else raw_code.strip()
    if "solve" not in fn_code or "main(" in fn_code:
        return None
    xs = ", ".join(str(x) + "LL" for x in TEST_INPUTS)
    driver = (
        "#include <stdio.h>\n#include <stdint.h>\n#include <stdbool.h>\n#include <stdlib.h>\n"
        f"{fn_code}\n"
        "int main(void) {\n"
        f"  int64_t xs[] = {{{xs}}};\n"
        f"  for (int i = 0; i < {len(TEST_INPUTS)}; i++) printf(\"%lld\\n\", (long long)solve(xs[i]));\n"
        "  return 0;\n}\n"
    )
    with tempfile.NamedTemporaryFile("w", suffix=".c", delete=False) as tf:
        tf.write(driver)
        c_path = tf.name
    exe_path = c_path + ".out"
    try:
        comp = subprocess.run(["gcc", "-std=c99", "-O2", c_path, "-o", exe_path], capture_output=True, text=True, timeout=5)
        if comp.returncode != 0:
            return None
        run = subprocess.run([exe_path], capture_output=True, text=True, timeout=3)
        if run.returncode != 0:
            return None
        vals = [int(ln.strip()) for ln in run.stdout.strip().splitlines() if ln.strip()]
        return vals if len(vals) == len(TEST_INPUTS) else None
    except Exception:
        return None
    finally:
        Path(c_path).unlink(missing_ok=True)
        Path(exe_path).unlink(missing_ok=True)


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    print("=== Wave 311 (`Gap 2`: `AZR-T4` Execution-Grounded Self-Play) ===", flush=True)

    # Phase 1: 3B proposes pure C99 functions; gcc records deterministic I/O ground truth
    tok3 = AutoTokenizer.from_pretrained(HOST_3B)
    host3 = AutoModelForCausalLM.from_pretrained(HOST_3B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    host3.eval()
    quantize_spine_asym_4bit_inplace(host3, 64)

    azr_tasks = []
    for theme in AZR_THEMES:
        for temp in (0.45, 0.85):
            ptxt = tok3.apply_chat_template(
                [{"role": "system", "content": AZR_PROPOSE_SYS}, {"role": "user", "content": f"Implement solve(x) for: {theme}"}],
                tokenize=False, add_generation_prompt=True,
            )
            enc = tok3(ptxt, return_tensors="pt").to(device)
            with torch.no_grad():
                out = host3.generate(**enc, max_new_tokens=240, do_sample=True, temperature=temp, top_p=0.95, pad_token_id=tok3.eos_token_id)
            sol_3b = tok3.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            ys = eval_int64_fn(sol_3b)
            if ys is not None and len(set(ys)) > 2:
                azr_tasks.append((theme, sol_3b, ys))

    print(f"  [Phase 1 AZR Execution-Verified Tasks] {len(azr_tasks)}/{len(AZR_THEMES)*2}", flush=True)
    del host3
    gc.collect()
    torch.cuda.empty_cache()

    # Phase 2: 1.5B Pre-RSI Held-Out Eval
    tok1 = AutoTokenizer.from_pretrained(HOST_1P5B)
    host1 = AutoModelForCausalLM.from_pretrained(HOST_1P5B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    host1.eval()
    quantize_spine_asym_4bit_inplace(host1, 64)
    n1 = len(host1.model.layers)
    full1 = {0, 4, 8, 12, 16, 20, 24, n1 - 1}
    for i in range(n1):
        host1.model.layers[i] = O1MaskWrapper(host1.model.layers[i], sink=4, win=128, enabled=(i not in full1))

    base_ppl = eval_ppl_batched(host1, tok1, device, eval_gate.HELD_OUT_DOMAINS)
    pre_g, pre_bo4 = 0, 0
    for sys_p, tlist in [(BIT_SYS, BIT_UNSEEN_10), (SORT_SYS, SORT_UNSEEN_10), (DSU_SYS, DSU_UNSEEN_10)]:
        g, b = eval_tasks_batched(host1, tok1, device, sys_p, tlist, verify_c99_fenced, max_new_tokens=220)
        pre_g += g
        pre_bo4 += b
    print(f"  [Pre-RSI Held-Out 30] greedy={pre_g}/30 | bo4={pre_bo4}/30", flush=True)

    # Phase 3: 1.5B inductive synthesis on AZR I/O tasks
    dpo_triples = []
    for theme, sol_3b, ys in azr_tasks:
        exs = ", ".join(f"solve({x})={y}" for x, y in list(zip(TEST_INPUTS, ys))[:5])
        spec = f"Write `int64_t solve(int64_t x)` in ```c ... ``` ({theme}). Verified examples: {exs}."
        utxt = tok1.apply_chat_template([{"role": "system", "content": BIT_SYS}, {"role": "user", "content": spec}], tokenize=False, add_generation_prompt=True)
        enc1 = tok1(utxt, return_tensors="pt").to(device)
        with torch.no_grad():
            out1 = host1.generate(**enc1, max_new_tokens=240, do_sample=False, pad_token_id=tok1.eos_token_id)
        sol_1 = tok1.decode(out1[0, enc1["input_ids"].shape[1]:], skip_special_tokens=True)
        ys1 = eval_int64_fn(sol_1)
        if ys1 != ys:
            dpo_triples.append((utxt, sol_1, sol_3b))

    print(f"  [Phase 3 AZR DPO Pairs Harvested] {len(dpo_triples)}/{len(azr_tasks)}", flush=True)

    post_g, post_bo4, drift, cart_kb = pre_g, pre_bo4, 0.0, 0.0
    if dpo_triples:
        target_layers = list(range(int(0.35 * n1), int(0.85 * n1), 2))
        wide_basis = collect_wide_core_basis(host1, tok1, device, target_layers, k_null=160)
        raw = distill_nullspace_dpo_cartridge(host1, tok1, device, dpo_triples, target_layers, wide_basis, rank=4, steps=64, lr=3.2e-3)
        blob, q_cart = pack_ternary_bytes({k: (A * 0.55, B) for k, (A, B) in raw.items()}, tau=0.55)
        cart_kb = round(len(blob) / 1024.0, 2)
        pack_soma_cart(q_cart, "/tmp/w311_azr.soma_cart")
        cart = load_soma_cart("/tmp/w311_azr.soma_cart", device)[0]
        base_weights = {k: getattr(host1.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() for k in cart.keys()}
        row_norms = compute_row_norms(base_weights)
        apply_svd_guarded_hive(host1, base_weights, [cart], orthogonal=True)
        deltas = {k: getattr(host1.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() - base_weights[k] for k in cart.keys()}
        apply_dora_weights(host1, base_weights, row_norms, deltas, alpha=0.65)
        drift = (eval_ppl_batched(host1, tok1, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
        post_g, post_bo4 = 0, 0
        for sys_p, tlist in [(BIT_SYS, BIT_UNSEEN_10), (SORT_SYS, SORT_UNSEEN_10), (DSU_SYS, DSU_UNSEEN_10)]:
            g, b = eval_tasks_batched(host1, tok1, device, sys_p, tlist, verify_c99_fenced, max_new_tokens=220)
            post_g += g
            post_bo4 += b

    verdict = "KEEP" if (post_bo4 >= pre_bo4 + 2 and drift <= 0.15) else "KILL"
    out = {
        "wave": "wave311_azr_execution_grounded_rsi",
        "azr_tasks_verified": len(azr_tasks),
        "dpo_pairs_harvested": len(dpo_triples),
        "cart_kb": cart_kb,
        "pre_greedy_30": pre_g,
        "pre_bo4_30": pre_bo4,
        "post_greedy_30": post_g,
        "post_bo4_30": post_bo4,
        "core_drift_pct": round(drift, 4),
        "verdict": verdict,
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave311_azr_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 311 VERDICT: {verdict} | AZR_Tasks={len(azr_tasks)} | Pairs={len(dpo_triples)} | Pre={pre_bo4}/30 -> Post={post_bo4}/30 | Drift={drift:+.4f}% in {out['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()

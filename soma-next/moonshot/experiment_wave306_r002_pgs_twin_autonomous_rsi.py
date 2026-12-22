#!/usr/bin/env python3
"""experiment_wave306_r002_pgs_twin_autonomous_rsi.py — Wave 306_r002 (`Gap 2`: `PGS-Twin` + `AZR-T4`):

Repair of Wave 306:
  - In Wave 306, generating SPEC and HARNESS separately yielded 0/12 verified proposals due to
    function-signature mismatches.
  - Wave 306_r002 has `3B Q4_1` emit ONE complete, self-contained C99 file (comment spec +
    algorithmic function + `int main(void)` with `assert(...)` and `printf("ALL_PASS\\n")`),
    verifies it compiles & passes `gcc -std=c99 -O2`, then splits out `fn_code` (teacher solution)
    and `harness` (`int main(void) ...`) and extracts the exact function signature + comment as
    the prompt for `1.5B Q4_1`!
  - Distills `1.5B` failures vs `3B` verified solutions into a `1.58-bit` ternary `.tcart` (`V_core^perp`)
    and evaluates strictly held-out transfer on `BIT + SORT + DSU` (`30` unseen tasks).
  - Keep Gate: `post_bo4_30 >= pre_bo4_30 + 2` (`>= +6.7 pp`) AND `core_drift_pct <= +0.15%`.
"""
from __future__ import annotations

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
from experiment_wave306_pgs_twin_autonomous_rsi import SEED_TOPICS, run_c99_pair  # noqa: E402
from soma_v2_engine import (  # noqa: E402
    apply_dora_weights,
    compute_row_norms,
    eval_ppl_batched,
    eval_tasks_batched,
    verify_c99_fenced,
)

HOST_1P5B = "Qwen/Qwen2.5-Coder-1.5B-Instruct"

UNIFIED_SYS = (
    "You are an expert C99 systems engineer. Write ONE complete, self-contained C99 file inside "
    "```c ... ``` containing:\n"
    "1) A 2-line `/* TASK: ... */` comment describing the algorithmic problem,\n"
    "2) One pure helper function (no I/O inside the helper),\n"
    "3) `int main(void)` with 6+ `assert(...)` tests ending with `printf(\"ALL_PASS\\n\"); return 0;`."
)


def split_unified_c99(raw: str) -> Tuple[str, str, str] | None:
    m = re.search(r"```(?:c|c99)?\s*\n(.*?)```", raw, re.DOTALL | re.IGNORECASE)
    if not m:
        return None
    code = m.group(1).strip()
    idx = code.find("int main")
    if idx < 0:
        return None
    prefix = code[:idx].strip()
    harness = code[idx:].strip()
    # Check it compiles and prints ALL_PASS
    with tempfile.NamedTemporaryFile("w", suffix=".c", delete=False) as tf:
        tf.write(code)
        c_path = tf.name
    exe_path = c_path + ".out"
    try:
        comp = subprocess.run(["gcc", "-std=c99", "-O2", c_path, "-o", exe_path], capture_output=True, text=True, timeout=6)
        if comp.returncode != 0:
            return None
        run = subprocess.run([exe_path], capture_output=True, text=True, timeout=4)
        if run.returncode != 0 or "ALL_PASS" not in run.stdout:
            return None
    except Exception:
        return None
    finally:
        Path(c_path).unlink(missing_ok=True)
        Path(exe_path).unlink(missing_ok=True)

    # Extract comment + function signature as spec for 1.5B
    sig_m = re.search(r"([a-zA-Z_][\w\s\*]+\s+[a-zA-Z_]\w*\s*\([^)]*\))\s*\{", prefix)
    if not sig_m:
        return None
    sig = sig_m.group(1).strip()
    comm_m = re.search(r"/\*.*?\*/", prefix, re.DOTALL)
    comm = comm_m.group(0).strip() if comm_m else ""
    spec = f"{comm}\nImplement the C99 function `{sig}` inside a ```c ... ``` block (do NOT write main())."
    sol_fenced = f"```c\n{prefix}\n```"
    return spec, harness, sol_fenced


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    print("=== Wave 306_r002 (`Gap 2`: `PGS-Twin` Unified Self-Play) ===", flush=True)

    tok3 = AutoTokenizer.from_pretrained(HOST_3B)
    host3 = AutoModelForCausalLM.from_pretrained(HOST_3B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    host3.eval()
    quantize_spine_asym_4bit_inplace(host3, 64)

    self_play_tasks: List[Tuple[str, str, str]] = []
    for topic in SEED_TOPICS:
        for temp in (0.4, 0.8):
            p_txt = tok3.apply_chat_template(
                [{"role": "system", "content": UNIFIED_SYS}, {"role": "user", "content": f"Create a C99 problem + tests for: {topic}"}],
                tokenize=False, add_generation_prompt=True,
            )
            enc = tok3(p_txt, return_tensors="pt").to(device)
            with torch.no_grad():
                out = host3.generate(**enc, max_new_tokens=520, do_sample=True, temperature=temp, top_p=0.95, pad_token_id=tok3.eos_token_id)
            parsed = split_unified_c99(tok3.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True))
            if parsed:
                self_play_tasks.append(parsed)

    print(f"  [Phase 1 Unified Self-Proposed Verified Tasks] {len(self_play_tasks)}/{len(SEED_TOPICS)*2}", flush=True)
    del host3
    torch.cuda.empty_cache()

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

    dpo_triples = []
    for spec, harness, sol_3b in self_play_tasks:
        u_txt = tok1.apply_chat_template(
            [{"role": "system", "content": BIT_SYS}, {"role": "user", "content": spec}],
            tokenize=False, add_generation_prompt=True,
        )
        enc1 = tok1(u_txt, return_tensors="pt").to(device)
        with torch.no_grad():
            out1 = host1.generate(**enc1, max_new_tokens=260, do_sample=False, pad_token_id=tok1.eos_token_id)
        sol_1 = tok1.decode(out1[0, enc1["input_ids"].shape[1]:], skip_special_tokens=True)
        ok1, _ = run_c99_pair(sol_1, harness)
        if not ok1:
            dpo_triples.append((u_txt, sol_1, sol_3b))

    print(f"  [Phase 3 Harvested Failure->Teacher Pairs] {len(dpo_triples)}/{len(self_play_tasks)}", flush=True)

    post_g, post_bo4, drift, cart_kb = pre_g, pre_bo4, 0.0, 0.0
    if dpo_triples:
        target_layers = list(range(int(0.35 * n1), int(0.85 * n1), 2))
        wide_basis = collect_wide_core_basis(host1, tok1, device, target_layers, k_null=160)
        raw = distill_nullspace_dpo_cartridge(host1, tok1, device, dpo_triples, target_layers, wide_basis, rank=4, steps=64, lr=3.2e-3)
        blob, q_cart = pack_ternary_bytes({k: (A * 0.55, B) for k, (A, B) in raw.items()}, tau=0.55)
        cart_kb = round(len(blob) / 1024.0, 2)
        pack_soma_cart(q_cart, "/tmp/w306_r002_pgs_twin.soma_cart")
        cart = load_soma_cart("/tmp/w306_r002_pgs_twin.soma_cart", device)[0]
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
        "wave": "wave306_r002_pgs_twin_autonomous_rsi",
        "self_proposed_verified": len(self_play_tasks),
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
    Path("/tmp/wave306_r002_pgs_twin_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 306_r002 VERDICT: {verdict} | SelfTasks={len(self_play_tasks)} | Pairs={len(dpo_triples)} | Pre={pre_bo4}/30 -> Post={post_bo4}/30 | Drift={drift:+.4f}% in {out['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()

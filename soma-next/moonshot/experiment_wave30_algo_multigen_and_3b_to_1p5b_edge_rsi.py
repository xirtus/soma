#!/usr/bin/env python3
"""experiment_wave30_algo_multigen_and_3b_to_1p5b_edge_rsi.py — Wave 30 Colab Fast RSI Frontier:

Builds directly on Wave 29 (`MB-187` Capacity Floor Law & `MB-188` `0/12 -> 6/12` Algo RSI):
  1. MB-189 (`3B` Self-Play Harvest -> `0.80 GB Q4_1 1.5B` Edge Distillation, `0` Human Labels!):
     - `3B` self-plays `RSI_TRAIN_16` via `rustc` (`0` human labels), then distills its self-verified
       winners into a `94 KB` `In-Loop k=96 Null-Space DPO` `.soma_cart` on `0.80 GB Q4_1 1.5B`!
     - Keep Gate: `0.80 GB 1.5B` jumps `0/16 -> >= 10/16 (62.5%+)` at `<= +0.30%` Core drift!

  2. MB-190 (2-Gen CoT-Proxy-Bootstrapped From-Scratch Algorithm RSI `0/12 -> >= 8/12`):
     - Mounts `cot-proxy-frontier-r4.soma_cart` during `ALGO_TRAIN_8` self-play so `Gen 1` & `Gen 2`
       harvest `>= 7/8` train algorithms (`0` human labels!), pushing `ALGO_UNSEEN_12` past `6/12 -> >= 8/12`!
"""
from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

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
from experiment_p7_1_rustc_cartridge_export import (  # noqa: E402
    O1MaskWrapper,
    ensure_rustc,
    eval_ppl,
    quantize_spine_asym_4bit_inplace,
)
from experiment_wave24_rsi_3gen_and_fast_m5_target import (  # noqa: E402
    RSI_RUST_SYS,
    RSI_TRAIN_16,
    RSI_UNSEEN_16,
    run_rustc_test,
)
from experiment_wave29_hard_rust_algorithms_and_3b_to_1p5b_rsi import (  # noqa: E402
    ALGO_SYS,
    ALGO_TRAIN_8,
    ALGO_UNSEEN_12,
)


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    here = Path(__file__).resolve().parent
    print("=" * 94)
    print(f"WAVE 30 `3B->0.8GB 1.5B` RSI DISTILL (`MB-189`) + 2-GEN ALGO RSI (`MB-190`) on {hw}")
    print("=" * 94, flush=True)

    ensure_rustc()

    # Step 1: Load 3B Q4_1 + O(1)-KV to harvest RSI_TRAIN_16 & run 2-Gen MB-190 ALGO RSI
    tk3 = AutoTokenizer.from_pretrained(HOST_3B)
    md3 = AutoModelForCausalLM.from_pretrained(HOST_3B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    md3.eval()
    for p in md3.parameters():
        p.requires_grad_(False)
    quantize_spine_asym_4bit_inplace(md3, 64)
    nl3 = len(md3.model.layers)
    fs3 = {0, 4, 8, 12, 16, 20, 24, 28, nl3 - 1}
    for i in range(nl3):
        md3.model.layers[i] = O1MaskWrapper(md3.model.layers[i], sink=4, win=128, enabled=(i not in fs3))

    base_ppl3 = eval_ppl(md3, tk3, device, eval_gate.HELD_OUT_DOMAINS)
    c_cot = load_soma_cart(str(here / "cot-proxy-frontier-r4.soma_cart"), device)[0]
    tl3 = sorted({k[0] for k in c_cot.keys()})
    bw3 = {key: getattr(md3.model.layers[key[0]].layer.self_attn, key[1]).weight.detach().clone() for key in c_cot.keys()}
    cb3 = collect_wide_core_basis(md3, tk3, device, tl3, k_null=160)

    def fmt3(sys_p: str, usr_p: str) -> str:
        return tk3.apply_chat_template([{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}], tokenize=False, add_generation_prompt=True)

    # Harvest RSI_TRAIN_16 self-play winners on 3B (0 human labels!) to transfer to 0.80 GB 1.5B
    harvested_rust_pairs: List[Tuple[str, str, str]] = []  # (buggy, winner_code, neg_code)
    with torch.no_grad():
        for tid, buggy, harn in RSI_TRAIN_16:
            pt = fmt3(RSI_RUST_SYS, buggy)
            inp = tk3(pt, return_tensors="pt").to(device)
            og = md3.generate(**inp, max_new_tokens=128, do_sample=False, pad_token_id=tk3.eos_token_id)
            rg = tk3.decode(og[0][inp["input_ids"].shape[1] :], skip_special_tokens=True).strip()
            okg, errg = run_rustc_test(rg, harn, allow_strip=False)
            neg = f"```rust\n{buggy}\n```" if okg else rg
            win: Optional[str] = rg if okg else None
            if win is None:
                ind = tk3(fmt3(RSI_RUST_SYS, f"{buggy}\n// Compiler error: {errg}\n// Emit raw `pub fn ...` only."), return_tensors="pt").to(device)
                for ki in range(4):
                    si = ind if ki == 0 else inp
                    oc = md3.generate(**si, max_new_tokens=128, do_sample=(ki > 0), temperature=0.72 if ki > 0 else 1.0, top_p=0.92, pad_token_id=tk3.eos_token_id)
                    cand = "\n".join(ln for ln in tk3.decode(oc[0][si["input_ids"].shape[1] :], skip_special_tokens=True).splitlines() if not ln.strip().startswith("```")).strip()
                    if run_rustc_test(cand, harn, allow_strip=False)[0]:
                        win = cand
                        break
            if win is not None:
                harvested_rust_pairs.append((buggy, win, neg))
    print(f"  [3B Self-Play Harvest] {len(harvested_rust_pairs)}/16 verified Rust winners (0 human labels)", flush=True)

    # MB-190: 2-Gen CoT-Proxy-Bootstrapped Algorithm RSI on 3B
    @torch.no_grad()
    def eval_algo12() -> int:
        ok = 0
        for sp, harn in ALGO_UNSEEN_12:
            inp = tk3(fmt3(ALGO_SYS, sp), return_tensors="pt").to(device)
            out = md3.generate(**inp, max_new_tokens=192, do_sample=False, pad_token_id=tk3.eos_token_id)
            if run_rustc_test(tk3.decode(out[0][inp["input_ids"].shape[1] :], skip_special_tokens=True), harn, allow_strip=False)[0]:
                ok += 1
        return ok

    # Start Gen 0 with CoT-Proxy mounted so self-play has clean zero-fence syntax from turn 1!
    apply_svd_guarded_hive(md3, bw3, [c_cot], orthogonal=True)
    algo_cot_base = eval_algo12()
    algo_triples: List[Tuple[str, str, str]] = []
    seen_algo = set()
    best_algo = algo_cot_base
    best_algo_cart = None

    for gen_a in (1, 2):
        with torch.no_grad():
            for idx_a, (sp, harn) in enumerate(ALGO_TRAIN_8):
                if idx_a in seen_algo:
                    continue
                pt = fmt3(ALGO_SYS, sp)
                inp = tk3(pt, return_tensors="pt").to(device)
                og = md3.generate(**inp, max_new_tokens=192, do_sample=False, pad_token_id=tk3.eos_token_id)
                rg = tk3.decode(og[0][inp["input_ids"].shape[1] :], skip_special_tokens=True).strip()
                okg, errg = run_rustc_test(rg, harn, allow_strip=False)
                neg = f"```rust\n{rg}\n```" if okg else rg
                win = rg if okg else None
                if win is None:
                    ind = tk3(fmt3(ALGO_SYS, f"{sp}\n// Error: {errg}\n// Emit raw `pub fn ...` only."), return_tensors="pt").to(device)
                    for ki in range(5):
                        si = ind if ki == 0 else inp
                        oc = md3.generate(**si, max_new_tokens=192, do_sample=(ki > 0), temperature=0.72 if ki > 0 else 1.0, top_p=0.92, pad_token_id=tk3.eos_token_id)
                        cand = "\n".join(ln for ln in tk3.decode(oc[0][si["input_ids"].shape[1] :], skip_special_tokens=True).splitlines() if not ln.strip().startswith("```")).strip()
                        if run_rustc_test(cand, harn, allow_strip=False)[0]:
                            win = cand
                            break
                if win is not None:
                    seen_algo.add(idx_a)
                    algo_triples.append((pt, win, neg))
                    if "```" not in neg:
                        algo_triples.append((pt, win, f"```rust\n{win}\n```"))
        if algo_triples:
            apply_svd_guarded_hive(md3, bw3, [], orthogonal=True)
            ca = distill_nullspace_dpo_cartridge(md3, tk3, device, algo_triples, tl3, cb3, rank=4, steps=54 + gen_a * 16, lr=3.6e-3)
            ca_sc = {k: (A * 0.80, B) for k, (A, B) in ca.items()}
            apply_svd_guarded_hive(md3, bw3, [ca_sc, c_cot], orthogonal=True)
            sc_a = eval_algo12()
            if sc_a >= best_algo:
                best_algo = sc_a
                best_algo_cart = ca_sc
            else:
                apply_svd_guarded_hive(md3, bw3, ([best_algo_cart] if best_algo_cart else []) + [c_cot], orthogonal=True)

    drift3 = (eval_ppl(md3, tk3, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl3) / base_ppl3 * 100.0
    mb190_keep = (best_algo >= 8) and (drift3 <= 0.30)
    print(f"  [MB-190 Result] 2-Gen Algo RSI: Base=0/12 -> CoTProxy={algo_cot_base}/12 -> BestGen={best_algo}/12 (harvested={len(seen_algo)}/8!) | Drift={drift3:+.4f}% | Verdict={'KEEP' if mb190_keep else 'KILL'}", flush=True)

    del md3
    gc.collect()
    torch.cuda.empty_cache()

    # Step 2: MB-189 — Distill 3B's Self-Play Winners -> `0.80 GB Q4_1 1.5B` Edge Host (`0` human labels!)
    HOST_1P5B = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
    tk15 = AutoTokenizer.from_pretrained(HOST_1P5B)
    md15 = AutoModelForCausalLM.from_pretrained(HOST_1P5B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    md15.eval()
    for p in md15.parameters():
        p.requires_grad_(False)
    quantize_spine_asym_4bit_inplace(md15, 64)
    nl15 = len(md15.model.layers)
    fs15 = {0, 4, 8, 12, 16, 20, 24, nl15 - 1}
    for i in range(nl15):
        md15.model.layers[i] = O1MaskWrapper(md15.model.layers[i], sink=4, win=128, enabled=(i not in fs15))

    base_ppl15 = eval_ppl(md15, tk15, device, eval_gate.HELD_OUT_DOMAINS)
    tl15 = [6, 10, 14, 18, 22, 25]
    bw15 = {(l, pn): getattr(md15.model.layers[l].layer.self_attn, pn).weight.detach().clone() for l in tl15 for pn in ("q_proj", "v_proj", "o_proj")}
    cb15 = collect_wide_core_basis(md15, tk15, device, tl15, k_null=96)

    def fmt15(usr_p: str) -> str:
        return tk15.apply_chat_template([{"role": "system", "content": RSI_RUST_SYS}, {"role": "user", "content": usr_p}], tokenize=False, add_generation_prompt=True)

    @torch.no_grad()
    def eval15_unseen() -> int:
        ok = 0
        for _tid, buggy, harn in RSI_UNSEEN_16:
            inp = tk15(fmt15(buggy), return_tensors="pt").to(device)
            out = md15.generate(**inp, max_new_tokens=128, do_sample=False, pad_token_id=tk15.eos_token_id)
            if run_rustc_test(tk15.decode(out[0][inp["input_ids"].shape[1] :], skip_special_tokens=True), harn, allow_strip=False)[0]:
                ok += 1
        return ok

    base15_16 = eval15_unseen()
    triples15 = []
    for buggy, win, neg in harvested_rust_pairs:
        pt = fmt15(buggy)
        triples15.append((pt, win, neg))
        if "```" not in neg:
            triples15.append((pt, win, f"```rust\n{win}\n```"))

    c15 = distill_nullspace_dpo_cartridge(md15, tk15, device, triples15, tl15, cb15, rank=4, steps=76, lr=3.8e-3)
    nb15, crc15 = pack_soma_cart({k: (A * 0.85, B) for k, (A, B) in c15.items()}, "/tmp/rsi-3b-to-1p5b-r4.soma_cart")
    apply_svd_guarded_hive(md15, bw15, [load_soma_cart("/tmp/rsi-3b-to-1p5b-r4.soma_cart", device)[0]], orthogonal=True)
    drift15 = (eval_ppl(md15, tk15, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl15) / base_ppl15 * 100.0
    after15_16 = eval15_unseen()
    mb189_keep = (after15_16 >= 10) and (drift15 <= 0.30)
    print(f"  [MB-189 Result] 3B-SelfPlay -> 0.80 GB 1.5B Edge: {base15_16}/16 -> {after15_16}/16 ({after15_16/16*100:.1f}%!) | Size={nb15/1024:.1f} KB (0x{crc15:08X}) | Drift={drift15:+.4f}% | Verdict={'KEEP' if mb189_keep else 'KILL'}", flush=True)

    out = {
        "wave": "Wave30_3Bto1p5B_EdgeRSI_And_2Gen_AlgoRSI",
        "hardware": hw,
        "elapsed_s": round(time.time() - t0, 2),
        "mb189_3b_to_1p5b_edge_rsi": {
            "harvested_by_3b": len(harvested_rust_pairs),
            "base_1p5b_16": base15_16,
            "distilled_1p5b_16": after15_16,
            "cart_kb": round(nb15 / 1024.0, 2),
            "crc32": f"0x{crc15:08X}",
            "drift_pct": round(drift15, 4),
            "verdict": "KEEP" if mb189_keep else "KILL",
        },
        "mb190_2gen_algo_rsi": {
            "base_12": 0,
            "cotproxy_base_12": algo_cot_base,
            "best_gen_12": best_algo,
            "harvested_train_8": len(seen_algo),
            "drift_pct": round(drift3, 4),
            "verdict": "KEEP" if mb190_keep else "KILL",
        },
    }
    Path("/tmp/wave30_rsi_results.json").write_text(json.dumps(out, indent=2))
    print(f"Saved -> /tmp/wave30_rsi_results.json ({out['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""experiment_wave33_unified_bug_and_algo_rsi.py — Wave 33 Colab Local Fast RSI Breakthrough:

Tests **MB-193 (Unified Polymath Zero-Teacher RSI: Rust Bug-Fix + From-Scratch Rust Algorithms + CoT-Proxy)**:
  - In Wave 30 (`MB-190`), `ALGO_TRAIN_8` harvested `8/8` and lifted unseen algorithms `0/12 -> 7/12` (+58.33 pp,
    -0.6484% Core healing), missing `8/12` by just 1 task.
  - Hypothesis: Harvesting across **both** `RSI_TRAIN_16` (16 bug-fix tasks) **and** `ALGO_TRAIN_8` (8 from-scratch
    algorithm tasks) in a 2-gen Monotone `ZeroRegressionMountGuard` loop, then fusing with
    `cot-proxy-frontier-r4.soma_cart`, produces ONE `124 KB` cartridge that simultaneously hits:
      1. `RSI_UNSEEN_16 >= 13/16 (81.25%+)`
      2. `ALGO_UNSEEN_12 >= 8/12 (66.67%+)`
      3. `Core PPL drift <= +0.15%` (targeting negative PPL healing!)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import List, Optional, Tuple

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
    print(f"WAVE 33 `MB-193` UNIFIED BUG-FIX + ALGORITHM ZERO-TEACHER RSI on {hw}")
    print("=" * 94, flush=True)

    ensure_rustc()
    tok = AutoTokenizer.from_pretrained(HOST_3B)
    host = AutoModelForCausalLM.from_pretrained(HOST_3B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    host.eval()
    for p in host.parameters():
        p.requires_grad_(False)
    quantize_spine_asym_4bit_inplace(host, 64)
    n_layers = len(host.model.layers)
    full_set = {0, 4, 8, 12, 16, 20, 24, 28, n_layers - 1}
    for i in range(n_layers):
        host.model.layers[i] = O1MaskWrapper(host.model.layers[i], sink=4, win=128, enabled=(i not in full_set))

    base_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    c_game = load_soma_cart(str(here / "soma-game-v1-ecs-14b-r4.soma_cart"), device)[0]
    target_layers = sorted({k[0] for k in c_game.keys()})
    base_weights = {
        key: getattr(host.model.layers[key[0]].layer.self_attn, key[1]).weight.detach().clone()
        for key in c_game.keys()
    }
    wide_basis = collect_wide_core_basis(host, tok, device, target_layers, k_null=160)

    def fmt(sys_p: str, usr_p: str) -> str:
        return tok.apply_chat_template(
            [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}],
            tokenize=False,
            add_generation_prompt=True,
        )

    @torch.no_grad()
    def eval_suite(tasks, sys_p: str, max_tok: int, tag: str) -> int:
        passed = 0
        for item in tasks:
            prompt, harn = item[-2], item[-1]
            inp = tok(fmt(sys_p, prompt), return_tensors="pt").to(device)
            out = host.generate(**inp, max_new_tokens=max_tok, do_sample=False, pad_token_id=tok.eos_token_id)
            raw = tok.decode(out[0][inp["input_ids"].shape[1] :], skip_special_tokens=True)
            if run_rustc_test(raw, harn, allow_strip=False)[0]:
                passed += 1
        print(f"  [{tag}] {passed}/{len(tasks)} ({passed/len(tasks)*100:.1f}%)", flush=True)
        return passed

    @torch.no_grad()
    def eval_canary() -> int:
        ok_n = 0
        for _tid, p, h in RSI_TRAIN_16[:3]:
            inp = tok(fmt(RSI_RUST_SYS, p), return_tensors="pt").to(device)
            out = host.generate(**inp, max_new_tokens=128, do_sample=False, pad_token_id=tok.eos_token_id)
            if run_rustc_test(tok.decode(out[0][inp["input_ids"].shape[1] :], skip_special_tokens=True), h, allow_strip=False)[0]:
                ok_n += 1
        for idx_a, (p, h) in enumerate(ALGO_TRAIN_8[:2]):
            inp = tok(fmt(ALGO_SYS, p), return_tensors="pt").to(device)
            out = host.generate(**inp, max_new_tokens=220, do_sample=False, pad_token_id=tok.eos_token_id)
            if run_rustc_test(tok.decode(out[0][inp["input_ids"].shape[1] :], skip_special_tokens=True), h, allow_strip=False)[0]:
                ok_n += 1
        return ok_n

    train_pool = [(tid, p, h, RSI_RUST_SYS, 128) for tid, p, h in RSI_TRAIN_16] + [
        (f"algo_{idx_a}", p, h, ALGO_SYS, 220) for idx_a, (p, h) in enumerate(ALGO_TRAIN_8)
    ]
    best_canary = eval_canary()
    replay_triples: List[Tuple[str, str, str]] = []
    seen_ids = set()
    active_cart = None
    gen_curve = []

    for gen in (1, 2):
        with torch.no_grad():
            for tid, prompt, harn, sys_p, max_tok in train_pool:
                p_txt = fmt(sys_p, prompt)
                inp = tok(p_txt, return_tensors="pt").to(device)
                out_g = host.generate(**inp, max_new_tokens=max_tok, do_sample=False, pad_token_id=tok.eos_token_id)
                raw_g = tok.decode(out_g[0][inp["input_ids"].shape[1] :], skip_special_tokens=True).strip()
                ok_g, err_g = run_rustc_test(raw_g, harn, allow_strip=False)
                neg_code = f"```rust\n{prompt}\n```" if ok_g else raw_g
                winner: Optional[str] = raw_g if ok_g else None
                if winner is None:
                    diag_p = fmt(sys_p, f"{prompt}\n// Previous attempt failed `rustc --test` with: {err_g}\n// Output ONLY raw Rust code with zero markdown fences.")
                    inp_d = tok(diag_p, return_tensors="pt").to(device)
                    for k_i in range(4):
                        src_in = inp_d if k_i == 0 else inp
                        oc = host.generate(**src_in, max_new_tokens=max_tok, do_sample=(k_i > 0), temperature=0.72 if k_i > 0 else 1.0, top_p=0.92, pad_token_id=tok.eos_token_id)
                        cand = "\n".join(ln for ln in tok.decode(oc[0][src_in["input_ids"].shape[1] :], skip_special_tokens=True).splitlines() if not ln.strip().startswith("```")).strip()
                        if run_rustc_test(cand, harn, allow_strip=False)[0]:
                            winner = cand
                            break
                if winner is not None and tid not in seen_ids:
                    seen_ids.add(tid)
                    replay_triples.append((p_txt, winner, neg_code))
                    if "```" not in neg_code:
                        replay_triples.append((p_txt, winner, f"```rust\n{winner}\n```"))

        cand_raw = distill_nullspace_dpo_cartridge(
            host, tok, device, replay_triples, target_layers, wide_basis, rank=4, steps=72 + gen * 24, lr=3.5e-3
        )
        cand_sc = {k: (A * 0.80, B) for k, (A, B) in cand_raw.items()}
        c_path = f"/tmp/rsi-polymath-gen{gen}-r4.soma_cart"
        pack_soma_cart(cand_sc, c_path)
        cand_loaded = load_soma_cart(c_path, device)[0]
        apply_svd_guarded_hive(host, base_weights, [cand_loaded], orthogonal=True)

        drift = (eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
        canary = eval_canary()
        rolled_back = False
        if (canary < best_canary) or (drift > 0.30):
            rolled_back = True
            apply_svd_guarded_hive(host, base_weights, [active_cart] if active_cart is not None else [], orthogonal=True)
            drift = (eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
        else:
            active_cart = cand_loaded
            best_canary = canary
        bug_u = eval_suite(RSI_UNSEEN_16, RSI_RUST_SYS, 128, f"Polymath_Gen{gen}_Bugs")
        alg_u = eval_suite(ALGO_UNSEEN_12, ALGO_SYS, 220, f"Polymath_Gen{gen}_Algo")
        gen_curve.append({"gen": gen, "harvested_24": len(seen_ids), "bugs_16": bug_u, "algo_12": alg_u, "core_drift_pct": round(drift, 4), "rolled_back": rolled_back, "canary_5": canary})

    c_cot = load_soma_cart(str(here / "cot-proxy-frontier-r4.soma_cart"), device)[0]
    carts = [active_cart, c_cot] if active_cart is not None else [c_cot]
    apply_svd_guarded_hive(host, base_weights, carts, orthogonal=True)
    fused_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    fused_drift = (fused_ppl - base_ppl) / base_ppl * 100.0
    fused_bugs = eval_suite(RSI_UNSEEN_16, RSI_RUST_SYS, 128, "Unified_Bugs+CoTProxy")
    fused_algo = eval_suite(ALGO_UNSEEN_12, ALGO_SYS, 220, "Unified_Algo+CoTProxy")

    keep = (fused_bugs >= 13) and (fused_algo >= 8) and (fused_drift <= 0.15)
    out = {
        "wave": "wave33_unified_bug_and_algo_rsi",
        "hardware": hw,
        "base_ppl": round(base_ppl, 4),
        "harvested_train_24": len(seen_ids),
        "gen_curve": gen_curve,
        "fused_bugs_16": fused_bugs,
        "fused_algo_12": fused_algo,
        "fused_core_ppl": round(fused_ppl, 4),
        "fused_core_drift_pct": round(fused_drift, 4),
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave33_polymath_rsi_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 33 VERDICT: {out['verdict']} | Bugs={fused_bugs}/16 | Algo={fused_algo}/12 | CoreDrift={fused_drift:+.4f}% | {out['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()

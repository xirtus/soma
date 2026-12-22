#!/usr/bin/env python3
"""experiment_wave47_reset_base_3gen_rust_rsi.py — Wave 47 Colab Local Fast RSI Breakthrough:

Tests **MB-207 (3-Gen Reset-To-Base Monotone Rust RSI on `1.55 GB Q4_1 3B`, `0` Human Labels!)**:
  - Applies the Wave 46 (`MB-206`) **Reset-To-Base** fix (`apply_svd_guarded_hive(..., [], orthogonal=True)`
    right before distilling cumulative replay) to `RSI_TRAIN_16` -> `RSI_UNSEEN_16` across 3 generations!
  - In Wave 27 (`MB-182_r002`), without Reset-To-Base, `Gen 1` hit `11/16` and `Gen 2` & `Gen 3` rolled back.
  - Keep Gate: `best_unseen_16 >= 12/16 (75.0%+)` AND `rollbacks <= 1` AND `core_drift_pct <= +0.15%`!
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


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    here = Path(__file__).resolve().parent
    print("=" * 94)
    print(f"WAVE 47 `MB-207` 3-GEN RESET-TO-BASE MONOTONE RUST RSI on {hw}")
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

    def fmt(usr_p: str) -> str:
        return tok.apply_chat_template(
            [{"role": "system", "content": RSI_RUST_SYS}, {"role": "user", "content": usr_p}],
            tokenize=False,
            add_generation_prompt=True,
        )

    @torch.no_grad()
    def eval_canary_4() -> int:
        ok = 0
        for _tid, buggy, harn in RSI_TRAIN_16[:4]:
            inp = tok(fmt(buggy), return_tensors="pt").to(device)
            out = host.generate(**inp, max_new_tokens=128, do_sample=False, pad_token_id=tok.eos_token_id)
            if run_rustc_test(tok.decode(out[0][inp["input_ids"].shape[1] :], skip_special_tokens=True), harn, allow_strip=False)[0]:
                ok += 1
        return ok

    @torch.no_grad()
    def eval_unseen_16(tag: str) -> int:
        ok = 0
        for _tid, buggy, harn in RSI_UNSEEN_16:
            inp = tok(fmt(buggy), return_tensors="pt").to(device)
            out = host.generate(**inp, max_new_tokens=128, do_sample=False, pad_token_id=tok.eos_token_id)
            if run_rustc_test(tok.decode(out[0][inp["input_ids"].shape[1] :], skip_special_tokens=True), harn, allow_strip=False)[0]:
                ok += 1
        print(f"  [{tag}] Unseen 1x = {ok}/16 ({ok/16*100:.1f}%)", flush=True)
        return ok

    b_16 = eval_unseen_16("Gen0")
    best_canary = eval_canary_4()
    replay: List[Tuple[str, str, str]] = []
    seen = set()
    active_cart = None
    best_16, best_drift = b_16, 0.0
    rollbacks = 0
    gen_curve = []

    for gen in (1, 2, 3):
        with torch.no_grad():
            for tid, buggy, harn in RSI_TRAIN_16:
                p_txt = fmt(buggy)
                inp = tok(p_txt, return_tensors="pt").to(device)
                og = host.generate(**inp, max_new_tokens=128, do_sample=False, pad_token_id=tok.eos_token_id)
                rg = tok.decode(og[0][inp["input_ids"].shape[1] :], skip_special_tokens=True).strip()
                ok, err = run_rustc_test(rg, harn, allow_strip=False)
                neg = f"```rust\n{buggy}\n```" if ok else rg
                win: Optional[str] = rg if ok else None
                if win is None:
                    id_p = tok(fmt(f"{buggy}\n// Previous attempt failed `rustc --test` with: {err}\n// Fix cleanly with zero markdown fences."), return_tensors="pt").to(device)
                    for k_i in range(4):
                        si = id_p if k_i == 0 else inp
                        oc = host.generate(**si, max_new_tokens=128, do_sample=(k_i > 0), temperature=0.72 if k_i > 0 else 1.0, top_p=0.92, pad_token_id=tok.eos_token_id)
                        cand = "\n".join(ln for ln in tok.decode(oc[0][si["input_ids"].shape[1] :], skip_special_tokens=True).splitlines() if not ln.strip().startswith("```")).strip()
                        if run_rustc_test(cand, harn, allow_strip=False)[0]:
                            win = cand
                            break
                if win is not None and tid not in seen:
                    seen.add(tid)
                    replay.append((p_txt, win, neg))
                    if "```" not in neg:
                        replay.append((p_txt, win, f"```rust\n{win}\n```"))

        # Reset to base_weights before distilling cumulative replay!
        apply_svd_guarded_hive(host, base_weights, [], orthogonal=True)
        cand_raw = distill_nullspace_dpo_cartridge(host, tok, device, replay, target_layers, wide_basis, rank=4, steps=52 + gen * 16, lr=3.0e-3)
        c_path = f"/tmp/rsi-rust-reset-gen{gen}-r4.soma_cart"
        pack_soma_cart({k: (A * 0.72, B) for k, (A, B) in cand_raw.items()}, c_path)
        cand_loaded = load_soma_cart(c_path, device)[0]
        apply_svd_guarded_hive(host, base_weights, [cand_loaded], orthogonal=True)
        pre_drift = (eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
        canary = eval_canary_4()
        rolled_back = False
        if (canary < best_canary) or (pre_drift > 0.30):
            rolled_back = True
            rollbacks += 1
            apply_svd_guarded_hive(host, base_weights, [active_cart] if active_cart is not None else [], orthogonal=True)
            drift = (eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
        else:
            drift = pre_drift
            active_cart = cand_loaded
            best_canary = canary
            best_16 = eval_unseen_16(f"Reset_Gen{gen}")
            best_drift = drift
        print(f"  [Gen {gen}] Harvest={len(seen)}/16 | Canary={canary}/4 | PreDrift={pre_drift:+.4f}% | Drift={drift:+.4f}% | RolledBack={rolled_back}", flush=True)
        gen_curve.append({"gen": gen, "harvest_16": len(seen), "canary_4": canary, "pre_drift_pct": round(pre_drift, 4), "drift_pct": round(drift, 4), "rolled_back": rolled_back, "unseen_16": best_16})

    keep = (best_16 >= 12) and (rollbacks <= 1) and (best_drift <= 0.15)
    out = {
        "wave": "wave47_reset_base_3gen_rust_rsi",
        "hardware": hw,
        "harvested_16": len(seen),
        "gen_curve": gen_curve,
        "base_unseen_16": b_16,
        "best_unseen_16": best_16,
        "rollbacks": rollbacks,
        "core_drift_pct": round(best_drift, 4),
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave47_reset_base_rust_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 47 VERDICT: {out['verdict']} | Rust={b_16}->{best_16}/16 | Rollbacks={rollbacks} | Drift={best_drift:+.4f}% | {out['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()

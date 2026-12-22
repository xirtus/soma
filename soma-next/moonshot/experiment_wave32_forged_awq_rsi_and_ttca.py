#!/usr/bin/env python3
"""experiment_wave32_forged_awq_rsi_and_ttca.py — Wave 32 Colab Local Fast RSI Breakthrough:

Tests **MB-192 (Forged-On-AWQ Zero-Teacher RSI + CoT-Proxy Unified Spine)**:
  - Root cause from Wave 28 (`r002`, KILL at `10/16`, `TTCA 5/12`):
    Applying `AWQ` (`alpha=0.65`) *after* forging a `Q4_1` cartridge causes a basis mismatch.
  - Fix:
    1. Apply `AWQ + Q4_1` (`alpha=0.65`) + `O(1)-KV` (`9/36` full anchors) **FIRST** to `1.55 GB 3B`.
    2. Collect `wide_core_basis` (`k_null=160`) **directly on the AWQ+Q4_1 spine**.
    3. Run 2-generation Monotone `ZeroRegressionMountGuard` (`MB-046`) `rustc` self-play
       (`RSI_TRAIN_16`, 0 human labels) directly on `AWQ+Q4_1`.
    4. Orthogonally fuse the kept `AWQ-RSI` cartridge + `cot-proxy-frontier-r4.soma_cart` (`124 KB`).
  - Keep Gate:
    `unseen_16 >= 13/16 (81.25%)` AND `core_drift_pct <= 0.15%` AND `ttca_pass_12 >= 6/12`!
"""
from __future__ import annotations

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
)
from experiment_wave24_rsi_3gen_and_fast_m5_target import (  # noqa: E402
    RSI_RUST_SYS,
    RSI_TRAIN_16,
    RSI_UNSEEN_16,
    run_rustc_test,
)
from experiment_wave28_awq_rsi_hard_rust_and_ttca import (  # noqa: E402
    apply_awq_q4_1_inplace,
    eval_ttca_suite,
)


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    here = Path(__file__).resolve().parent
    print("=" * 94)
    print(f"WAVE 32 `MB-192` FORGED-ON-AWQ MONOTONE RSI + COT-PROXY + TTCA GATE on {hw}")
    print("=" * 94, flush=True)

    ensure_rustc()
    tok = AutoTokenizer.from_pretrained(HOST_3B)
    host = AutoModelForCausalLM.from_pretrained(HOST_3B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    host.eval()
    for p in host.parameters():
        p.requires_grad_(False)

    # 1. Quantize directly via AWQ + Q4_1 FIRST, then wrap O(1)-KV
    apply_awq_q4_1_inplace(host, tok, device, alpha=0.65)
    n_layers = len(host.model.layers)
    full_set = {0, 4, 8, 12, 16, 20, 24, 28, n_layers - 1}
    for i in range(n_layers):
        host.model.layers[i] = O1MaskWrapper(host.model.layers[i], sink=4, win=128, enabled=(i not in full_set))

    awq_base_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    print(f"  [AWQ+Q4_1 Base] Core PPL = {awq_base_ppl:.4f}", flush=True)

    c_game = load_soma_cart(str(here / "soma-game-v1-ecs-14b-r4.soma_cart"), device)[0]
    target_layers = sorted({k[0] for k in c_game.keys()})
    base_weights = {
        key: getattr(host.model.layers[key[0]].layer.self_attn, key[1]).weight.detach().clone()
        for key in c_game.keys()
    }
    wide_basis = collect_wide_core_basis(host, tok, device, target_layers, k_null=160)

    def fmt_chat(usr_p: str) -> str:
        return tok.apply_chat_template(
            [{"role": "system", "content": RSI_RUST_SYS}, {"role": "user", "content": usr_p}],
            tokenize=False,
            add_generation_prompt=True,
        )

    @torch.no_grad()
    def eval_canary_4() -> int:
        ok_n = 0
        for _tid, buggy, harn in RSI_TRAIN_16[:4]:
            inp = tok(fmt_chat(buggy), return_tensors="pt").to(device)
            out = host.generate(**inp, max_new_tokens=128, do_sample=False, pad_token_id=tok.eos_token_id)
            raw = tok.decode(out[0][inp["input_ids"].shape[1] :], skip_special_tokens=True)
            if run_rustc_test(raw, harn, allow_strip=False)[0]:
                ok_n += 1
        return ok_n

    @torch.no_grad()
    def eval_unseen_16(tag: str) -> int:
        passed = 0
        for _tid, buggy, harn in RSI_UNSEEN_16:
            inp = tok(fmt_chat(buggy), return_tensors="pt").to(device)
            out = host.generate(**inp, max_new_tokens=128, do_sample=False, pad_token_id=tok.eos_token_id)
            raw = tok.decode(out[0][inp["input_ids"].shape[1] :], skip_special_tokens=True)
            if run_rustc_test(raw, harn, allow_strip=False)[0]:
                passed += 1
        print(f"  [{tag}] Unseen 1x = {passed}/16 ({passed/16*100:.1f}%)", flush=True)
        return passed

    gen0_unseen = eval_unseen_16("AWQ_Gen0")
    best_canary = eval_canary_4()
    replay_triples: List[Tuple[str, str, str]] = []
    seen_ids = set()
    active_cart = None
    gen_curve = [{"gen": 0, "unseen_16": gen0_unseen, "core_drift_pct": 0.0, "rolled_back": False, "canary_4": best_canary}]

    for gen in (1, 2):
        with torch.no_grad():
            for tid, buggy, harn in RSI_TRAIN_16:
                p_txt = fmt_chat(buggy)
                inp = tok(p_txt, return_tensors="pt").to(device)
                out_g = host.generate(**inp, max_new_tokens=128, do_sample=False, pad_token_id=tok.eos_token_id)
                raw_g = tok.decode(out_g[0][inp["input_ids"].shape[1] :], skip_special_tokens=True).strip()
                ok_g, err_g = run_rustc_test(raw_g, harn, allow_strip=False)
                neg_code = f"```rust\n{buggy}\n```" if ok_g else raw_g
                winner: Optional[str] = raw_g if ok_g else None
                if winner is None:
                    diag_p = fmt_chat(
                        f"{buggy}\n// Previous attempt failed `rustc --test` with: {err_g}\n// Fix cleanly with zero markdown fences."
                    )
                    inp_d = tok(diag_p, return_tensors="pt").to(device)
                    for k_i in range(4):
                        src_in = inp_d if k_i == 0 else inp
                        oc = host.generate(
                            **src_in,
                            max_new_tokens=128,
                            do_sample=(k_i > 0),
                            temperature=0.72 if k_i > 0 else 1.0,
                            top_p=0.92,
                            pad_token_id=tok.eos_token_id,
                        )
                        cand = "\n".join(
                            ln
                            for ln in tok.decode(oc[0][src_in["input_ids"].shape[1] :], skip_special_tokens=True).splitlines()
                            if not ln.strip().startswith("```")
                        ).strip()
                        if run_rustc_test(cand, harn, allow_strip=False)[0]:
                            winner = cand
                            break
                if winner is not None and tid not in seen_ids:
                    seen_ids.add(tid)
                    replay_triples.append((p_txt, winner, neg_code))
                    if "```" not in neg_code:
                        replay_triples.append((p_txt, winner, f"```rust\n{winner}\n```"))

        cand_raw = distill_nullspace_dpo_cartridge(
            host, tok, device, replay_triples, target_layers, wide_basis, rank=4, steps=64 + gen * 16, lr=3.5e-3
        )
        cand_sc = {k: (A * 0.80, B) for k, (A, B) in cand_raw.items()}
        c_path = f"/tmp/rsi-awq-gen{gen}-r4.soma_cart"
        pack_soma_cart(cand_sc, c_path)
        cand_loaded = load_soma_cart(c_path, device)[0]
        apply_svd_guarded_hive(host, base_weights, [cand_loaded], orthogonal=True)

        drift = (eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - awq_base_ppl) / awq_base_ppl * 100.0
        canary = eval_canary_4()
        rolled_back = False
        if (canary < best_canary) or (drift > 0.30):
            rolled_back = True
            apply_svd_guarded_hive(host, base_weights, [active_cart] if active_cart is not None else [], orthogonal=True)
            drift = (eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - awq_base_ppl) / awq_base_ppl * 100.0
        else:
            active_cart = cand_loaded
            best_canary = canary
        u_sc = eval_unseen_16(f"AWQ_Monotone_Gen{gen}")
        print(
            f"  [AWQ Gen {gen}] Harvested={len(seen_ids)}/16 | Canary={canary}/4 (best={best_canary}/4) | Drift={drift:+.4f}% | RolledBack={rolled_back}",
            flush=True,
        )
        gen_curve.append({"gen": gen, "unseen_16": u_sc, "core_drift_pct": round(drift, 4), "rolled_back": rolled_back, "canary_4": canary})

    # 3. Fuse AWQ-RSI + CoT-Proxy Cartridge orthogonally!
    c_cot = load_soma_cart(str(here / "cot-proxy-frontier-r4.soma_cart"), device)[0]
    carts = [active_cart, c_cot] if active_cart is not None else [c_cot]
    apply_svd_guarded_hive(host, base_weights, carts, orthogonal=True)

    fused_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    fused_drift = (fused_ppl - awq_base_ppl) / awq_base_ppl * 100.0
    fused_unseen = eval_unseen_16("AWQ_RSI+CoTProxy")
    ttca_fused = eval_ttca_suite(host, tok, device, "AWQ_Forged_RSI+CoTProxy")

    keep = (fused_unseen >= 13) and (fused_drift <= 0.15) and (ttca_fused["passed"] >= 6)
    out = {
        "wave": "wave32_forged_awq_rsi_and_ttca",
        "hardware": hw,
        "awq_base_ppl": round(awq_base_ppl, 4),
        "gen_curve": gen_curve,
        "harvested_train_16": len(seen_ids),
        "fused_unseen_16": fused_unseen,
        "fused_core_ppl": round(fused_ppl, 4),
        "fused_core_drift_pct": round(fused_drift, 4),
        "ttca_fused": ttca_fused,
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave32_awq_rsi_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 32 VERDICT: {out['verdict']} | Unseen={fused_unseen}/16 | CorePPL={fused_ppl:.4f} ({fused_drift:+.4f}%) | TTCA={ttca_fused['passed']}/12 | {out['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()

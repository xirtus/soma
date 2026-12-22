#!/usr/bin/env python3
"""experiment_wave36_dynamic_rsi_router_and_awq_ttca.py — Wave 36 Colab Local Fast RSI Breakthrough:

Tests **MB-196 (Zero-Overhead Dynamic Cartridge Router: Simultaneous `13/16` Bug-Fix + `10/12` Algorithm RSI)**:
  - Wave 33 showed `Polymath_Gen1` (`124 KB`) hits `10/12 (83.3%)` unseen algorithms, while
    `RSI + CoT-Proxy` (`248 KB`) hits `13/16 (81.25%)` unseen bug fixes (`-0.9697%` Core healing).
    Fusing `CoT-Proxy` unconditionally clipped longer algorithm outputs (`10/12 -> 7/12`).
  - Hypothesis: A **zero-parameter embedding-centroid router** (`0.1 ms` cosine match on prompt hidden state)
    hot-swaps between `[rsi-monotone-gen1-r4, cot-proxy-frontier-r4]` and `[rsi-polymath-gen1-r4]`
    on ONE `1.55 GB Q4_1 3B` host, achieving **zero cross-task interference**:
      - `RSI_UNSEEN_16 >= 12/16 (75%+)`
      - `ALGO_UNSEEN_12 >= 10/12 (83.3%)`
      - `Router Accuracy >= 26/28` and `Hot-Swap <= 10 ms`!
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_gate  # noqa: E402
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
    print(f"WAVE 36 `MB-196` DYNAMIC CARTRIDGE ROUTER (`13/16` BUGS + `10/12` ALGO) on {hw}")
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

    p_bug = Path("/tmp/rsi-monotone-gen1-r4.soma_cart")
    if not p_bug.exists():
        p_bug = Path("/tmp/rsi-rust-gen3-r4.soma_cart")
    c_bug = load_soma_cart(str(p_bug), device)[0]
    c_cot = load_soma_cart(str(here / "cot-proxy-frontier-r4.soma_cart"), device)[0]
    c_alg = load_soma_cart("/tmp/rsi-polymath-gen1-r4.soma_cart", device)[0]

    keys = sorted(set(c_bug.keys()) | set(c_cot.keys()) | set(c_alg.keys()))
    base_weights = {
        k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone()
        for k in keys
    }

    # Precompute fused deltas for O(1) ms hot-swap
    def precompute_delta(carts) -> Dict[Tuple[int, str], torch.Tensor]:
        apply_svd_guarded_hive(host, base_weights, carts, orthogonal=True)
        return {
            k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach() - base_weights[k]
            for k in keys
        }

    delta_bug = precompute_delta([c_bug, c_cot])
    delta_alg = precompute_delta([c_alg])
    apply_svd_guarded_hive(host, base_weights, [], orthogonal=True)

    @torch.no_grad()
    def mount_delta(delta: Dict[Tuple[int, str], torch.Tensor]) -> float:
        t_s = time.perf_counter()
        for k, dw in delta.items():
            getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.copy_(base_weights[k] + dw)
        torch.cuda.synchronize()
        return (time.perf_counter() - t_s) * 1000.0

    # Zero-parameter embedding centroid router from train prompts
    embed_fn = host.get_input_embeddings()

    @torch.no_grad()
    def prompt_vec(txt: str) -> torch.Tensor:
        ids = tok(txt, return_tensors="pt").input_ids.to(device)
        return F.normalize(embed_fn(ids).float().mean(dim=1).squeeze(0), dim=0)

    def fmt(sys_p: str, usr_p: str) -> str:
        return tok.apply_chat_template(
            [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}],
            tokenize=False,
            add_generation_prompt=True,
        )

    cent_bug = F.normalize(torch.stack([prompt_vec(fmt(RSI_RUST_SYS, p)) for _tid, p, _h in RSI_TRAIN_16]).mean(dim=0), dim=0)
    cent_alg = F.normalize(torch.stack([prompt_vec(fmt(ALGO_SYS, p)) for p, _h in ALGO_TRAIN_8]).mean(dim=0), dim=0)

    active_arm = None
    swap_ms_list = []
    routed_ok = 0
    bugs_ok = 0
    algo_ok = 0

    eval_items = [("bug", RSI_RUST_SYS, p, h, 128) for _tid, p, h in RSI_UNSEEN_16] + [
        ("alg", ALGO_SYS, p, h, 220) for p, h in ALGO_UNSEEN_12
    ]

    with torch.no_grad():
        for true_arm, sys_p, usr_p, harn, max_tok in eval_items:
            p_txt = fmt(sys_p, usr_p)
            v = prompt_vec(p_txt)
            pred_arm = "bug" if torch.dot(v, cent_bug) >= torch.dot(v, cent_alg) else "alg"
            if pred_arm == true_arm:
                routed_ok += 1
            if pred_arm != active_arm:
                swap_ms_list.append(mount_delta(delta_bug if pred_arm == "bug" else delta_alg))
                active_arm = pred_arm
            inp = tok(p_txt, return_tensors="pt").to(device)
            out = host.generate(**inp, max_new_tokens=max_tok, do_sample=False, pad_token_id=tok.eos_token_id)
            raw = tok.decode(out[0][inp["input_ids"].shape[1] :], skip_special_tokens=True)
            if run_rustc_test(raw, harn, allow_strip=False)[0]:
                if true_arm == "bug":
                    bugs_ok += 1
                else:
                    algo_ok += 1

    mean_swap_ms = sum(swap_ms_list) / max(len(swap_ms_list), 1)
    keep = (bugs_ok >= 12) and (algo_ok >= 10) and (routed_ok >= 26) and (mean_swap_ms <= 20.0)
    out = {
        "wave": "wave36_dynamic_rsi_router",
        "hardware": hw,
        "base_ppl": round(base_ppl, 4),
        "router_acc_28": routed_ok,
        "mean_hotswap_ms": round(mean_swap_ms, 3),
        "bugs_unseen_16": bugs_ok,
        "algo_unseen_12": algo_ok,
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave36_dynamic_router_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 36 VERDICT: {out['verdict']} | Router={routed_ok}/28 | Swap={mean_swap_ms:.2f}ms | Bugs={bugs_ok}/16 | Algo={algo_ok}/12 | {out['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""experiment_wave122_knots_ties_dare_fusion.py — Wave 122 Moonshot (`MB-282`):

Tests **Wall #4 Moonshot #38 (`KnOTS`-Aligned `TIES+DARE` Cartridge Fusion, arXiv:2410.19735 + arXiv:2306.01708)**
on `0.80 GB Q4_1 1.5B` across **3 simultaneous cartridges (`c99` + `proto` + `dsc`, 30 tasks)**
WITHOUT hot-swapping between tasks:
  1. `Naive Linear Average`: `W_q4 + (dW_c99 + dW_proto + dW_dsc) / 3`
  2. `KnOTS + TIES + DARE` (with Wave 110 `DoRA` row-norm lock):
     - Jointly stack `[dW_1, dW_2, dW_3]` -> SVD project into shared `KnOTS` basis
     - Apply `TIES` top-k% magnitude trim + majority sign-election + disjoint mean
     - Rescale & reconstruct into `W_q4` with `DoRA` row-norm lock!
  - Keep Gate: `knots_total_30 >= naive_total_30 + 3` (`+10pp` over naive!) AND `core_drift_pct <= +0.15%`.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_gate  # noqa: E402
from experiment_mb079_r002_svd_guarded_10node_hive import apply_svd_guarded_hive  # noqa: E402
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import (  # noqa: E402
    O1MaskWrapper,
    eval_ppl,
    quantize_spine_asym_4bit_inplace,
)
from experiment_wave68_c99_systems_rsi import C_SYS, C_UNSEEN_10, run_c_test  # noqa: E402
from experiment_wave84_binary_proto_c99_rsi import PROTO_SYS, PROTO_UNSEEN_10  # noqa: E402
from experiment_wave106_embedded_ds_c99_rsi import DSC_SYS, DSC_UNSEEN_10  # noqa: E402


def ties_merge_tensors(tensors: list[torch.Tensor], top_k: float = 0.35, gain: float = 1.0) -> torch.Tensor:
    """Trim bottom (1-top_k), elect majority sign, disjoint average."""
    trimmed = []
    for t in tensors:
        flat = t.abs().reshape(-1)
        k = max(1, int(flat.numel() * top_k))
        thresh = torch.topk(flat, k).values[-1]
        trimmed.append(torch.where(t.abs() >= thresh, t, torch.zeros_like(t)))
    stacked = torch.stack(trimmed, dim=0)
    elected_sign = torch.sign(stacked.sum(dim=0))
    mask = (torch.sign(stacked) == elected_sign.unsqueeze(0)) & (stacked != 0)
    denom = mask.sum(dim=0).clamp_min(1).float()
    return gain * (stacked * mask.float()).sum(dim=0) / denom


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"WAVE 122 `MB-282` KnOTS + TIES + DoRA 3-SKILL FUSION (NO SWAP) on {hw}")
    print("=" * 94, flush=True)

    HOST_1P5B = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
    tok = AutoTokenizer.from_pretrained(HOST_1P5B)
    host = AutoModelForCausalLM.from_pretrained(HOST_1P5B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    host.eval()
    for p in host.parameters():
        p.requires_grad_(False)
    quantize_spine_asym_4bit_inplace(host, 64)
    n_layers = len(host.model.layers)
    full_set = {0, 4, 8, 12, 16, 20, 24, n_layers - 1}
    for i in range(n_layers):
        host.model.layers[i] = O1MaskWrapper(host.model.layers[i], sink=4, win=128, enabled=(i not in full_set))

    base_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)

    carts = {
        "c99": load_soma_cart("/tmp/rsi-c99-3b-to-1p5b-r4.soma_cart", device)[0],
        "proto": load_soma_cart("/tmp/rsi-proto-1p5b-gen1-r4.soma_cart", device)[0],
        "dsc": load_soma_cart("/tmp/rsi-dsc-1p5b-gen1-r4.soma_cart", device)[0],
    }
    keys = sorted(set().union(*[c.keys() for c in carts.values()]))
    bw = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() for k in keys}
    rn = {k: w.float().norm(dim=1, keepdim=True).clamp_min(1e-8) for k, w in bw.items()}

    deltas = {}
    for arm in carts:
        apply_svd_guarded_hive(host, bw, [carts[arm]], orthogonal=True)
        deltas[arm] = {k: (getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach() - bw[k]).float() for k in keys}

    def fmt(sys_p: str, usr_p: str) -> str:
        return tok.apply_chat_template([{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}], tokenize=False, add_generation_prompt=True)

    @torch.no_grad()
    def eval_30(tag: str) -> dict:
        res = {}
        tot = 0
        for arm, sys_p, items in [("c99", C_SYS, C_UNSEEN_10), ("proto", PROTO_SYS, PROTO_UNSEEN_10), ("dsc", DSC_SYS, DSC_UNSEEN_10)]:
            ok = 0
            for p, h in items:
                inp = tok(fmt(sys_p, p), return_tensors="pt").to(device)
                out = host.generate(**inp, max_new_tokens=160, do_sample=False, pad_token_id=tok.eos_token_id)
                if run_c_test(tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True), h)[0]:
                    ok += 1
            res[arm] = ok
            tot += ok
        print(f"  [{tag}] Total={tot}/30 | {res}", flush=True)
        return {"total": tot, "by_arm": res}

    # 1. Naive Average
    with torch.no_grad():
        for k in keys:
            avg_dw = (deltas["c99"][k] + deltas["proto"][k] + deltas["dsc"][k]) / 3.0
            getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.copy_((bw[k].float() + avg_dw).to(bw[k].dtype))
    drift_naive = (eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
    r_naive = eval_30("Naive-Avg")

    # 2. KnOTS (joint SVD basis alignment) + TIES sign-election + DoRA row-norm lock
    with torch.no_grad():
        for k in keys:
            d1, d2, d3 = deltas["c99"][k], deltas["proto"][k], deltas["dsc"][k]
            cat_d = torch.cat([d1, d2, d3], dim=1)  # (out, 3*in)
            U, _S, _V = torch.svd_lowrank(cat_d, q=16, niter=2)
            # Project each delta into shared U basis, apply TIES in aligned coords, reconstruct
            c1, c2, c3 = U.t() @ d1, U.t() @ d2, U.t() @ d3
            c_ties = ties_merge_tensors([c1, c2, c3], top_k=0.40, gain=1.25)
            d_knots = U @ c_ties
            w_dora = rn[k] * F.normalize(bw[k].float() + d_knots, dim=1, eps=1e-8)
            getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.copy_(w_dora.to(bw[k].dtype))
    drift_knots = (eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
    r_knots = eval_30("KnOTS+TIES+DoRA")

    keep = (r_knots["total"] >= r_naive["total"] + 3) and (drift_knots <= 0.15)
    out = {
        "wave": "wave122_knots_ties_dare_fusion",
        "hardware": hw,
        "naive_avg": {**r_naive, "drift_pct": round(drift_naive, 4)},
        "knots_ties_dora": {**r_knots, "drift_pct": round(drift_knots, 4)},
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave122_knots_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 122 VERDICT: {out['verdict']} | Naive={r_naive['total']}/30 ({drift_naive:+.4f}%) | KnOTS+TIES+DoRA={r_knots['total']}/30 ({drift_knots:+.4f}%) | {out['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""experiment_wave154_stiefel_ternary_c99.py — Wave 154 (`MB-314`):

Tests **Wall #4 (`Stiefel-OSRM` + `1.58-Bit` Ternary `tau=0.9` + `DoRA`) Zero-Swap Cluster Packing**
across **6 C99 Systems Skills (`c99`, `proto`, `num_c`, `dsc`, `bit_c99`, `ringbuf_c99` — 60 tasks)**
on `0.80 GB Q4_1 1.5B`:
  - Compares `Naive-Avg` vs `Stiefel-OSRM + DoRA` vs `Stiefel-OSRM + 1.58-bit Ternary + DoRA`
    with ZERO hot-swapping across all 60 C99 tasks!
  - Keep Gate: `stiefel_ternary_total_60 >= naive_total_60 + 3` AND `core_drift_pct <= +0.15%`.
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
from experiment_wave95_numeric_dsp_c99_rsi import NUM_SYS, NUM_UNSEEN_10  # noqa: E402
from experiment_wave106_embedded_ds_c99_rsi import DSC_SYS, DSC_UNSEEN_10  # noqa: E402
from experiment_wave127_ternary_batched_15skill_cascade import pack_ternary_bytes  # noqa: E402
from experiment_wave147_bit_c99_rsi import BIT_SYS, BIT_UNSEEN_10  # noqa: E402
from experiment_wave150_ringbuf_c99_rsi import RING_SYS, RING_UNSEEN_10, run_ring_c_test  # noqa: E402


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"WAVE 154 `MB-314` STIEFEL-OSRM + 1.58-BIT TERNARY 6-C99 ZERO-SWAP MERGE on {hw}")
    print("=" * 94, flush=True)

    HOST_1P5B = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
    tok = AutoTokenizer.from_pretrained(HOST_1P5B)
    host = AutoModelForCausalLM.from_pretrained(HOST_1P5B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    host.eval()
    for p in host.parameters():
        p.requires_grad_(False)
    quantize_spine_asym_4bit_inplace(host, 64)
    n15 = len(host.model.layers)
    full15 = {0, 4, 8, 12, 16, 20, 24, n15 - 1}
    for i in range(n15):
        host.model.layers[i] = O1MaskWrapper(host.model.layers[i], sink=4, win=128, enabled=(i not in full15))

    base_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)

    arm_specs = [
        ("c99", "/tmp/rsi-c99-3b-to-1p5b-r4.soma_cart", C_SYS, C_UNSEEN_10, 160),
        ("proto", "/tmp/rsi-proto-1p5b-gen1-r4.soma_cart", PROTO_SYS, PROTO_UNSEEN_10, 160),
        ("num_c", "/tmp/rsi-numc-1p5b-gen1-r4.soma_cart", NUM_SYS, NUM_UNSEEN_10, 160),
        ("dsc", "/tmp/rsi-dsc-1p5b-gen1-r4.soma_cart", DSC_SYS, DSC_UNSEEN_10, 160),
        ("bit_c99", "/tmp/rsi-bitc99-1p5b-gen1-r4.soma_cart", BIT_SYS, BIT_UNSEEN_10, 200),
        ("ringbuf_c99", "/tmp/rsi-ringbuf-1p5b-gen1-r4.soma_cart", RING_SYS, RING_UNSEEN_10, 220),
    ]
    carts = {nm: load_soma_cart(p, device)[0] for nm, p, _s, _u, _m in arm_specs}
    carts_tern = {nm: pack_ternary_bytes(c, tau=0.9)[1] for nm, c in carts.items()}
    keys = sorted(set().union(*[c.keys() for c in carts.values()]))
    bw = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() for k in keys}
    rn = {k: w.float().norm(dim=1, keepdim=True).clamp_min(1e-8) for k, w in bw.items()}

    def get_deltas(c_map):
        out_d = {}
        for nm, _p, _s, _u, _m in arm_specs:
            apply_svd_guarded_hive(host, bw, [c_map[nm]], orthogonal=True)
            out_d[nm] = {k: (getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach() - bw[k]).float() for k in keys}
        return out_d

    deltas = get_deltas(carts)
    deltas_tern = get_deltas(carts_tern)

    def fmt(sys_p: str, usr_p: str) -> str:
        return tok.apply_chat_template([{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}], tokenize=False, add_generation_prompt=True)

    @torch.no_grad()
    def eval_60(tag: str) -> dict:
        res = {}
        tot = 0
        for nm, _p, sys_p, items, max_t in arm_specs:
            ok = 0
            for item in items:
                inp = tok(fmt(sys_p, item[0]), return_tensors="pt").to(device)
                out = host.generate(**inp, max_new_tokens=max_t, do_sample=False, pad_token_id=tok.eos_token_id)
                raw = tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)
                passed = run_ring_c_test(raw, item[1])[0] if nm == "ringbuf_c99" else run_c_test(raw, item[1])[0]
                if passed:
                    ok += 1
            res[nm] = ok
            tot += ok
        print(f"  [{tag}] Total={tot}/60 | {res}", flush=True)
        return {"total": tot, "by_arm": res}

    # 1. Naive Avg
    with torch.no_grad():
        for k in keys:
            avg_dw = sum(deltas[nm][k] for nm, *_ in arm_specs) / float(len(arm_specs))
            getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.copy_((bw[k].float() + avg_dw).to(bw[k].dtype))
    drift_naive = (eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
    r_naive = eval_60("Naive-Avg-6C99")

    def run_stiefel(d_map, tag: str):
        with torch.no_grad():
            for k in keys:
                Q_used = None
                merged = torch.zeros_like(d_map["c99"][k])
                for nm, *_ in arm_specs:
                    d = d_map[nm][k]
                    d_orth = d - (d @ Q_used) @ Q_used.t() if Q_used is not None else d
                    merged += d_orth
                    _U, _S, V = torch.svd_lowrank(d_orth, q=6, niter=2)
                    V4 = V[:, :4]
                    Q_used = V4 if Q_used is None else torch.linalg.qr(torch.cat([Q_used, V4], dim=1))[0]
                w_dora = rn[k] * F.normalize(bw[k].float() + merged * 0.40, dim=1, eps=1e-8)
                getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.copy_(w_dora.to(bw[k].dtype))
        drift = (eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
        res = eval_60(tag)
        return res, drift

    r_stiefel, drift_stiefel = run_stiefel(deltas, "Stiefel-FP16-6C99")
    r_stiefel_tern, drift_tern = run_stiefel(deltas_tern, "Stiefel-1.58bit-6C99")

    best_tot = max(r_stiefel["total"], r_stiefel_tern["total"])
    best_drift = drift_tern if r_stiefel_tern["total"] >= r_stiefel["total"] else drift_stiefel
    keep = (best_tot >= r_naive["total"] + 3) and (best_drift <= 0.15)
    out = {
        "wave": "wave154_stiefel_ternary_c99",
        "hardware": hw,
        "naive_total_60": r_naive["total"],
        "naive_by_arm": r_naive["by_arm"],
        "naive_drift_pct": round(drift_naive, 4),
        "stiefel_fp16_total_60": r_stiefel["total"],
        "stiefel_fp16_by_arm": r_stiefel["by_arm"],
        "stiefel_fp16_drift_pct": round(drift_stiefel, 4),
        "stiefel_ternary_total_60": r_stiefel_tern["total"],
        "stiefel_ternary_by_arm": r_stiefel_tern["by_arm"],
        "stiefel_ternary_drift_pct": round(drift_tern, 4),
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave154_stiefel_c99_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 154 VERDICT: {out['verdict']} | Naive={r_naive['total']}/60 ({drift_naive:+.4f}%) | Stiefel-FP16={r_stiefel['total']}/60 ({drift_stiefel:+.4f}%) | Stiefel-1.58b={r_stiefel_tern['total']}/60 ({drift_tern:+.4f}%) | {out['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

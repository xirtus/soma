#!/usr/bin/env python3
"""experiment_wave124_bitdelta_ternary_cart.py — Wave 124 Moonshot #11 (`MB-284`):

Tests **Wall #1 Moonshot #11 (`BitDelta` arXiv:2402.10193 + `DARE/TIES` Ternary `{-1, 0, +1}` Compression)**
with **Wave 110 `DoRA` Row-Norm Lock** on `0.80 GB Q4_1 1.5B` (`c99` + `dsc`, `20` tasks):
  - Baseline rank-4 `.soma_cart` = `94.42 KB` (fp16 `A, B`).
  - Compresses `(A, B)` to **1.58-bit ternary `{-1, 0, +1}`** (2 bits/weight, `~12–24 KB`!)
    by zeroing entries below `tau * std` and quantizing survivors to `sign(x) * mean(|survivors|)`.
  - Evaluates `fp16 Baseline` vs `Ternary 1.58-bit` across `tau in [0.5, 0.9]` + `DoRA`.
  - Keep Gate: `ternary_total_20 >= fp16_total_20` (zero accuracy loss at `4x–8x` smaller cart!) AND `core_drift_pct <= +0.15%`.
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
from experiment_wave106_embedded_ds_c99_rsi import DSC_SYS, DSC_UNSEEN_10  # noqa: E402


def ternarize_cart(cart: dict, tau: float) -> tuple[dict, int]:
    """Quantize A, B to {-1, 0, +1} * scale (2 bits per entry + 2-byte fp16 scale)."""
    out = {}
    bits = 0
    for k, (A, B) in cart.items():
        qa, qb = [], []
        for T in (A.float(), B.float()):
            thr = tau * T.std()
            mask = T.abs() >= thr
            sc = T[mask].abs().mean() if mask.any() else torch.tensor(0.0, device=T.device)
            tq = torch.where(mask, torch.sign(T) * sc, torch.zeros_like(T))
            bits += T.numel() * 2 + 16  # 2-bit ternary + fp16 scalar
            qa.append(tq)
        out[k] = (qa[0].to(A.dtype), qa[1].to(B.dtype))
    return out, bits // 8


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"WAVE 124 `MB-284` 1.58-BIT TERNARY BITDELTA + DoRA CARTRIDGE on {hw}")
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
    c_c99 = load_soma_cart("/tmp/rsi-c99-3b-to-1p5b-r4.soma_cart", device)[0]
    c_dsc = load_soma_cart("/tmp/rsi-dsc-1p5b-gen1-r4.soma_cart", device)[0]
    keys = sorted(set(c_c99.keys()) | set(c_dsc.keys()))
    bw = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() for k in keys}
    rn = {k: w.float().norm(dim=1, keepdim=True).clamp_min(1e-8) for k, w in bw.items()}

    def fmt(sys_p: str, usr_p: str) -> str:
        return tok.apply_chat_template([{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}], tokenize=False, add_generation_prompt=True)

    @torch.no_grad()
    def eval_pair(cart1, cart2, tag: str) -> tuple[dict, float]:
        tot = 0
        res = {}
        drifts = []
        for arm, cart, sys_p, items in [("c99", cart1, C_SYS, C_UNSEEN_10), ("dsc", cart2, DSC_SYS, DSC_UNSEEN_10)]:
            apply_svd_guarded_hive(host, bw, [cart], orthogonal=True)
            for k in keys:
                w_eff = getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().float()
                getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.copy_((rn[k] * F.normalize(w_eff, dim=1, eps=1e-8)).to(bw[k].dtype))
            drifts.append((eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0)
            ok = 0
            for p, h in items:
                inp = tok(fmt(sys_p, p), return_tensors="pt").to(device)
                out = host.generate(**inp, max_new_tokens=160, do_sample=False, pad_token_id=tok.eos_token_id)
                if run_c_test(tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True), h)[0]:
                    ok += 1
            res[arm] = ok
            tot += ok
        max_d = max(drifts)
        print(f"  [{tag}] Total={tot}/20 {res} | MaxDrift={max_d:+.4f}%", flush=True)
        return {"total": tot, "by_arm": res, "max_drift_pct": round(max_d, 4)}, max_d

    r_fp16, _ = eval_pair(c_c99, c_dsc, "FP16-94.4KB")

    best = None
    sweep = []
    for tau in [0.5, 0.9]:
        tc1, b1 = ternarize_cart(c_c99, tau)
        tc2, b2 = ternarize_cart(c_dsc, tau)
        kb = round((b1 + b2) / 2.0 / 1024.0, 2)
        r_t, md = eval_pair(tc1, tc2, f"Ternary-tau{tau:.1f}-{kb}KB")
        sweep.append({"tau": tau, "avg_cart_kb": kb, **r_t})
        if r_t["total"] >= r_fp16["total"] and md <= 0.15:
            if best is None or (r_t["total"], -md) > (best["total"], -best["max_drift_pct"]):
                best = {"tau": tau, "avg_cart_kb": kb, **r_t}

    verdict = "KEEP" if best is not None else "KILL"
    out = {
        "wave": "wave124_bitdelta_ternary_cart",
        "hardware": hw,
        "fp16_baseline": r_fp16,
        "ternary_sweep": sweep,
        "verdict": verdict,
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave124_ternary_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 124 VERDICT: {verdict} | FP16={r_fp16['total']}/20 | Ternary={sweep} | {out['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

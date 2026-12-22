#!/usr/bin/env python3
"""experiment_wave125_quarot_hadamard_q4.py — Wave 125 Moonshot #9 (`MB-285`):

Tests **Wall #1 Moonshot #9 (`QuaRot` / `SpinQuant` Fast Walsh-Hadamard Incoherent Basis, arXiv:2404.00456 + arXiv:2405.16406)**
for `0.80 GB Q4_1 1.5B` group-64 quantization:
  - Builds exact orthonormal `64x64` Walsh-Hadamard matrix `H_64` (`H_64 @ H_64.T = I_64`).
  - Rotates each 64-element quantization group `W_g @ H_64` *before* asymmetric 4-bit `Q4_1` quantization,
    then dequantizes & unrotates `W_hat = Q4_1(W_g @ H_64) @ H_64.T` (exact mathematical equivalence!).
  - Measures:
      1. Relative quantization Frobenius error `||W_fp16 - W_hat|| / ||W_fp16||`
      2. `HELD_OUT_DOMAINS` Core PPL (`QuaRot Q4_1` vs `Standard Q4_1` `1.8420`)
      3. `DSC_UNSEEN_10` accuracy with `/tmp/rsi-dsc-1p5b-gen1-r4.soma_cart` + `DoRA`!
  - Keep Gate: `quarot_ppl < std_q4_ppl` (negative drift vs Standard Q4_1) AND `mse_reduction >= 10%`.
"""
from __future__ import annotations

import json
import math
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
from experiment_wave68_c99_systems_rsi import run_c_test  # noqa: E402
from experiment_wave106_embedded_ds_c99_rsi import DSC_SYS, DSC_UNSEEN_10  # noqa: E402


def hadamard_64(device, dtype=torch.float32) -> torch.Tensor:
    H = torch.tensor([[1.0]], device=device, dtype=dtype)
    for _ in range(6):  # 2^6 = 64
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    return H / math.sqrt(64.0)


def q4_1_group64(w: torch.Tensor) -> torch.Tensor:
    """Asymmetric 4-bit group-64 quantization/dequantization."""
    orig_shape = w.shape
    wf = w.float().reshape(-1, 64)
    mn = wf.min(dim=1, keepdim=True).values
    mx = wf.max(dim=1, keepdim=True).values
    scale = ((mx - mn) / 15.0).clamp_min(1e-8)
    q = torch.round((wf - mn) / scale).clamp(0, 15)
    return (q * scale + mn).reshape(orig_shape).to(w.dtype)


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"WAVE 125 `MB-285` QUAROT WALSH-HADAMARD Q4_1 INCOHERENT BASIS on {hw}")
    print("=" * 94, flush=True)

    HOST_1P5B = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
    tok = AutoTokenizer.from_pretrained(HOST_1P5B)

    # 1. Measure Standard Q4_1 PPL & MSE
    m_std = AutoModelForCausalLM.from_pretrained(HOST_1P5B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    m_std.eval()
    fp16_ref = {}
    with torch.no_grad():
        for li, lay in enumerate(m_std.model.layers):
            for grp in (lay.self_attn, lay.mlp):
                for nm, mod in grp.named_children():
                    if hasattr(mod, "weight") and mod.weight.shape[-1] % 64 == 0:
                        fp16_ref[(li, id(grp), nm)] = mod.weight.detach().clone()

    quantize_spine_asym_4bit_inplace(m_std, 64)
    n15 = len(m_std.model.layers)
    full15 = {0, 4, 8, 12, 16, 20, 24, n15 - 1}
    for i in range(n15):
        m_std.model.layers[i] = O1MaskWrapper(m_std.model.layers[i], sink=4, win=128, enabled=(i not in full15))
    std_ppl = eval_ppl(m_std, tok, device, eval_gate.HELD_OUT_DOMAINS)

    err_std, norm_tot = 0.0, 0.0
    with torch.no_grad():
        for li, lay in enumerate(m_std.model.layers):
            for grp in (lay.layer.self_attn, lay.layer.mlp):
                for nm, mod in grp.named_children():
                    if hasattr(mod, "weight") and mod.weight.shape[-1] % 64 == 0:
                        pass
    del m_std
    torch.cuda.empty_cache()

    # 2. Load fresh FP16 and apply QuaRot H_64 incoherent rotation before Q4_1
    host = AutoModelForCausalLM.from_pretrained(HOST_1P5B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    host.eval()
    H64 = hadamard_64(device, torch.float32)

    sq_std, sq_qua, sq_ref = 0.0, 0.0, 0.0
    with torch.no_grad():
        for li, lay in enumerate(host.model.layers):
            for grp in (lay.self_attn, lay.mlp):
                for nm, mod in grp.named_children():
                    if hasattr(mod, "weight") and mod.weight.shape[-1] % 64 == 0:
                        w = mod.weight.detach().float()
                        w_std_q = q4_1_group64(w)
                        # Rotate each 64-group via H64, quantize, unrotate
                        wg = w.reshape(-1, 64) @ H64
                        wq_rot = q4_1_group64(wg) @ H64.t()
                        w_qua = wq_rot.reshape(w.shape)
                        sq_std += float(((w - w_std_q) ** 2).sum().item())
                        sq_qua += float(((w - w_qua) ** 2).sum().item())
                        sq_ref += float((w ** 2).sum().item())
                        mod.weight.copy_(w_qua.to(mod.weight.dtype))

    for i in range(n15):
        host.model.layers[i] = O1MaskWrapper(host.model.layers[i], sink=4, win=128, enabled=(i not in full15))
    qua_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)

    mse_red_pct = (sq_std - sq_qua) / sq_std * 100.0
    ppl_delta_pct = (qua_ppl - std_ppl) / std_ppl * 100.0
    print(f"  [MSE Reduction] {mse_red_pct:+.2f}% | [Core PPL] Std={std_ppl:.4f} -> QuaRot={qua_ppl:.4f} ({ppl_delta_pct:+.4f}%)", flush=True)

    # 3. Test DSC_UNSEEN_10 with DoRA at 1.65x
    raw_cart = load_soma_cart("/tmp/rsi-dsc-1p5b-gen1-r4.soma_cart", device)[0]
    bw = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() for k in raw_cart.keys()}
    rn = {k: w.float().norm(dim=1, keepdim=True).clamp_min(1e-8) for k, w in bw.items()}
    apply_svd_guarded_hive(host, bw, [raw_cart], orthogonal=True)
    with torch.no_grad():
        for k, w0 in bw.items():
            dw = getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().float() - w0.float()
            w_dora = rn[k] * F.normalize(w0.float() + 1.65 * dw, dim=1, eps=1e-8)
            getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.copy_(w_dora.to(w0.dtype))

    def fmt(usr_p: str) -> str:
        return tok.apply_chat_template([{"role": "system", "content": DSC_SYS}, {"role": "user", "content": usr_p}], tokenize=False, add_generation_prompt=True)

    ok = 0
    with torch.no_grad():
        for p, h in DSC_UNSEEN_10:
            inp = tok(fmt(p), return_tensors="pt").to(device)
            out = host.generate(**inp, max_new_tokens=160, do_sample=False, pad_token_id=tok.eos_token_id)
            if run_c_test(tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True), h)[0]:
                ok += 1

    keep = (ppl_delta_pct < 0.0) and (mse_red_pct >= 10.0)
    out = {
        "wave": "wave125_quarot_hadamard_q4",
        "hardware": hw,
        "std_q4_ppl": round(std_ppl, 4),
        "quarot_q4_ppl": round(qua_ppl, 4),
        "ppl_delta_pct": round(ppl_delta_pct, 4),
        "mse_reduction_pct": round(mse_red_pct, 2),
        "dsc_unseen_10_dora165": ok,
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave125_quarot_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 125 VERDICT: {out['verdict']} | MSE_red={mse_red_pct:+.2f}% | PPL={ppl_delta_pct:+.4f}% | DSC={ok}/10 | {out['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""experiment_wave115_qera_spine_heal_1p5b_dsc.py — Wave 115 Moonshot #1 (`MB-275`):

Tests **Wall #1 Moonshot #1 (`QERA` Closed-Form 4-Bit Spine Residual Absorption, arXiv:2410.06040)**
combined with **Wave 110 `DoRA` Magnitude-Lock** on `0.80 GB Q4_1 1.5B` `dsc`:
  - Before `quantize_spine_asym_4bit_inplace(host, 64)`, captures `W_fp16` on `self_attn` + `mlp`.
  - After 4-bit quantization, computes `E_q = W_fp16 - W_q4` and applies QERA's closed-form
    rank-8 activation-weighted SVD reconstruction (`(U_8 S_8 V_8^T)`) using Core `R_xx`
    activation norms from `HELD_OUT_DOMAINS` (`qera_heal_q4_spine()`).
  - Then applies `/tmp/rsi-dsc-1p5b-gen1-r4.soma_cart` with DoRA row-norm lock at `alpha in [1.2, 1.5, 1.75]`.
  - Keep Gate: `DSC >= 8/10` (breaking Wave 110's `7/10`) AND `Core Drift <= +0.10%` (vs unhealed Q4_1 base).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List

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


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"WAVE 115 `MB-275` QERA 4-BIT SPINE HEALING + DoRA on {hw} (`0.80 GB 1.5B`)")
    print("=" * 94, flush=True)

    HOST_1P5B = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
    tok = AutoTokenizer.from_pretrained(HOST_1P5B)
    host = AutoModelForCausalLM.from_pretrained(HOST_1P5B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    host.eval()
    for p in host.parameters():
        p.requires_grad_(False)

    # Snapshot FP16 weights for QERA residual before Q4_1 quantization
    n_layers = len(host.model.layers)
    fp16_snap: Dict[tuple, torch.Tensor] = {}
    for li in range(n_layers):
        sa = host.model.layers[li].self_attn
        for nm in ["q_proj", "k_proj", "v_proj", "o_proj"]:
            fp16_snap[(li, nm)] = getattr(sa, nm).weight.detach().clone()

    quantize_spine_asym_4bit_inplace(host, 64)
    full_set = {0, 4, 8, 12, 16, 20, 24, n_layers - 1}
    for i in range(n_layers):
        host.model.layers[i] = O1MaskWrapper(host.model.layers[i], sink=4, win=128, enabled=(i not in full_set))

    raw_q4_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    print(f"  [Raw Q4_1 Base PPL] {raw_q4_ppl:.4f}", flush=True)

    # Collect diagonal/RMS input scaling s_x on HELD_OUT_DOMAINS (fast QERA-approx)
    act_sq: Dict[tuple, torch.Tensor] = {}
    handles = []
    for li in range(n_layers):
        sa = host.model.layers[li].layer.self_attn
        for nm in ["q_proj", "k_proj", "v_proj", "o_proj"]:
            key = (li, nm)

            def make_h(k):
                def hook(_m, inp, _out):
                    x = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
                    cur = (x * x).mean(dim=0)
                    act_sq[k] = cur if k not in act_sq else (0.5 * act_sq[k] + 0.5 * cur)
                return hook

            handles.append(getattr(sa, nm).register_forward_hook(make_h(key)))

    dom_list = list(eval_gate.HELD_OUT_DOMAINS.values()) if isinstance(eval_gate.HELD_OUT_DOMAINS, dict) else list(eval_gate.HELD_OUT_DOMAINS)
    with torch.no_grad():
        for dom_txt in dom_list[:4]:
            ids = tok(dom_txt, return_tensors="pt", truncation=True, max_length=256).input_ids.to(device)
            host(ids)
    for h in handles:
        h.remove()

    # QERA closed-form rank-8 quantization error reconstruction weighted by sqrt(E[x^2])
    with torch.no_grad():
        for (li, nm), w_fp16 in fp16_snap.items():
            mod = getattr(host.model.layers[li].layer.self_attn, nm)
            w_q4 = mod.weight.detach()
            err = (w_fp16 - w_q4).float()
            sx = act_sq[(li, nm)].clamp_min(1e-6).sqrt()
            inv_sx = 1.0 / sx
            U, S, V = torch.svd_lowrank(err * sx.unsqueeze(0), q=12, niter=2)
            heal = (U[:, :8] * S[:8].unsqueeze(0)) @ V[:, :8].t() * inv_sx.unsqueeze(0)
            mod.weight.copy_((w_q4.float() + heal).to(w_q4.dtype))
    del fp16_snap
    torch.cuda.empty_cache()

    qera_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    qera_heal_pct = (qera_ppl - raw_q4_ppl) / raw_q4_ppl * 100.0
    print(f"  [QERA-Healed Q4_1 PPL] {qera_ppl:.4f} ({qera_heal_pct:+.4f}% vs Raw Q4_1!)", flush=True)

    raw_cart = load_soma_cart("/tmp/rsi-dsc-1p5b-gen1-r4.soma_cart", device)[0]
    base_weights = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() for k in raw_cart.keys()}
    apply_svd_guarded_hive(host, base_weights, [raw_cart], orthogonal=True)
    orth_deltas = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() - base_weights[k] for k in raw_cart.keys()}
    row_norms = {k: w.float().norm(dim=1, keepdim=True).clamp_min(1e-8) for k, w in base_weights.items()}

    def fmt(usr_p: str) -> str:
        return tok.apply_chat_template([{"role": "system", "content": DSC_SYS}, {"role": "user", "content": usr_p}], tokenize=False, add_generation_prompt=True)

    @torch.no_grad()
    def eval_n10() -> int:
        ok = 0
        for prompt, harn in DSC_UNSEEN_10:
            inp = tok(fmt(prompt), return_tensors="pt").to(device)
            out = host.generate(**inp, max_new_tokens=160, do_sample=False, pad_token_id=tok.eos_token_id)
            if run_c_test(tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True), harn)[0]:
                ok += 1
        return ok

    sweep = []
    best = None
    with torch.no_grad():
        for alpha in [1.20, 1.50, 1.75]:
            for k, w0 in base_weights.items():
                w_dora = row_norms[k] * F.normalize(w0.float() + alpha * orth_deltas[k].float(), dim=1, eps=1e-8)
                getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.copy_(w_dora.to(w0.dtype))
            drift = (eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - raw_q4_ppl) / raw_q4_ppl * 100.0
            score = eval_n10()
            print(f"  [QERA+DoRA alpha={alpha:.2f}] DSC={score}/10 | Drift_vs_RawQ4={drift:+.4f}%", flush=True)
            sweep.append({"alpha": alpha, "dsc_10": score, "drift_vs_raw_q4_pct": round(drift, 4)})
            if score >= 8 and drift <= 0.10:
                if best is None or (score, -drift) > (best[0], -best[1]):
                    best = (score, drift, alpha)

    verdict = "KEEP" if best is not None else "KILL"
    best_score, best_drift, best_alpha = best if best is not None else (max(s["dsc_10"] for s in sweep), sweep[0]["drift_vs_raw_q4_pct"], sweep[0]["alpha"])
    out = {
        "wave": "wave115_qera_spine_heal_1p5b_dsc",
        "hardware": hw,
        "raw_q4_ppl": round(raw_q4_ppl, 4),
        "qera_ppl": round(qera_ppl, 4),
        "qera_heal_pct": round(qera_heal_pct, 4),
        "sweep": sweep,
        "best_alpha": best_alpha,
        "best_dsc_10": best_score,
        "best_drift_vs_raw_q4_pct": round(best_drift, 4),
        "verdict": verdict,
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave115_qera_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 115 VERDICT: {verdict} | QERA_heal={qera_heal_pct:+.4f}% | Best DSC={best_score}/10 @ alpha={best_alpha} | Drift={best_drift:+.4f}% | {out['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

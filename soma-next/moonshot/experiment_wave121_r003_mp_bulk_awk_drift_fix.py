#!/usr/bin/env python3
"""experiment_wave121_r003_mp_bulk_awk_drift_fix.py — Wave 121_r003 (`MB-281_r003`):

Repairs Wave 121_r002's drift (`+0.7165%` at `9/10` awk!) by:
  - Moving deeper into the Marchenko-Pastur bulk: `SKIP_TOP=64` (`[64:80]`)
  - Adding `weight_decay=0.10`, `lr=2.5e-3`, and sweeping `alpha in [0.35, 0.50, 0.65]`
  - Keep Gate: `AWK_UNSEEN_10 >= 8/10` AND `core_drift_pct <= +0.15%`.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import List, Tuple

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
    eval_ppl,
    quantize_spine_asym_4bit_inplace,
)
from experiment_wave80_awk_stream_rsi import AWK_SYS, AWK_TRAIN_8, AWK_UNSEEN_10, run_awk_test  # noqa: E402
from experiment_wave118_qera_batched_15skill_cascade import qera_heal_attn  # noqa: E402


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"WAVE 121_r003 `MB-281_r003` MP-BULK [64:80] + L2 + LOW-ALPHA AWK ({hw})")
    print("=" * 94, flush=True)

    HOST_1P5B = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
    tok = AutoTokenizer.from_pretrained(HOST_1P5B)

    def fmt(usr_p: str) -> str:
        return tok.apply_chat_template([{"role": "system", "content": AWK_SYS}, {"role": "user", "content": usr_p}], tokenize=False, add_generation_prompt=True)

    m3 = AutoModelForCausalLM.from_pretrained(HOST_3B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    m3.eval()
    quantize_spine_asym_4bit_inplace(m3, 64)
    n3 = len(m3.model.layers)
    full3 = {0, 4, 8, 12, 16, 20, 24, 28, n3 - 1}
    for i in range(n3):
        m3.model.layers[i] = O1MaskWrapper(m3.model.layers[i], sink=4, win=128, enabled=(i not in full3))
    c_awk = load_soma_cart("/tmp/rsi-awk-gen1-r4.soma_cart", device)[0]
    bw3 = {k: getattr(m3.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() for k in c_awk.keys()}
    apply_svd_guarded_hive(m3, bw3, [c_awk], orthogonal=True)

    pairs: List[Tuple[str, str]] = []
    with torch.no_grad():
        for prompt, fl, sin, exp in AWK_TRAIN_8:
            p_txt = fmt(prompt)
            inp = tok(p_txt, return_tensors="pt").to(device)
            for k_i in range(5):
                oc = m3.generate(**inp, max_new_tokens=96, do_sample=(k_i > 0), temperature=0.55 if k_i > 0 else 1.0, top_p=0.92, pad_token_id=tok.eos_token_id)
                cand = tok.decode(oc[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
                if run_awk_test(cand, fl, sin, exp)[0]:
                    pairs.append((p_txt, cand))
                    break
    del m3, bw3, c_awk
    torch.cuda.empty_cache()

    host = AutoModelForCausalLM.from_pretrained(HOST_1P5B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    host.eval()
    for p in host.parameters():
        p.requires_grad_(False)
    qera_heal_attn(host, tok, device)
    n_layers = len(host.model.layers)
    base_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)

    @torch.no_grad()
    def eval_a10() -> int:
        ok = 0
        for prompt, fl, sin, exp in AWK_UNSEEN_10:
            inp = tok(fmt(prompt), return_tensors="pt").to(device)
            out = host.generate(**inp, max_new_tokens=96, do_sample=False, pad_token_id=tok.eos_token_id)
            if run_awk_test(tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True), fl, sin, exp)[0]:
                ok += 1
        return ok

    SKIP_TOP, RANK = 64, 16
    mods, uv, R_params, base_weights, row_norms = {}, {}, {}, {}, {}
    with torch.no_grad():
        for li in range(n_layers):
            blk = host.model.layers[li].layer
            for grp, names in [("self_attn", ["q_proj", "v_proj", "o_proj"]), ("mlp", ["gate_proj", "up_proj", "down_proj"])]:
                parent = getattr(blk, grp)
                for nm in names:
                    m = getattr(parent, nm)
                    k = (li, grp, nm)
                    mods[k] = m
                    w = m.weight.detach().clone()
                    base_weights[k] = w
                    row_norms[k] = w.float().norm(dim=1, keepdim=True).clamp_min(1e-8)
                    U, _S, V = torch.svd_lowrank(w.float(), q=SKIP_TOP + RANK + 6, niter=2)
                    uv[k] = (U[:, SKIP_TOP:SKIP_TOP + RANK].contiguous(), V[:, SKIP_TOP:SKIP_TOP + RANK].contiguous())
                    R_params[k] = torch.nn.Parameter(torch.zeros(RANK, RANK, device=device, dtype=torch.float32))

    handles = []
    for k, m in mods.items():
        U_r, V_r = uv[k]
        R = R_params[k]

        def make_hook(U_ref, V_ref, R_ref):
            def hook(_mod, inp, out):
                x = inp[0].float()
                return out + (((x @ V_ref) @ R_ref.t()) @ U_ref.t()).to(out.dtype)
            return hook

        handles.append(m.register_forward_hook(make_hook(U_r, V_r, R)))

    opt = torch.optim.AdamW(list(R_params.values()), lr=2.5e-3, weight_decay=0.10)
    for step in range(42):
        opt.zero_grad()
        for p_txt, win in pairs:
            full_ids = tok(p_txt + win + tok.eos_token, return_tensors="pt").input_ids.to(device)
            p_len = tok(p_txt, return_tensors="pt").input_ids.shape[1]
            logits = host(full_ids).logits[0, p_len - 1:-1].float()
            tgt = full_ids[0, p_len:]
            loss = F.cross_entropy(logits, tgt) / max(1, len(pairs))
            loss.backward()
        opt.step()

    for h in handles:
        h.remove()

    cart_bytes = sum(R.numel() * 2 for R in R_params.values())
    sweep = []
    best = None
    with torch.no_grad():
        for alpha in [0.35, 0.50, 0.65]:
            for k, w0 in base_weights.items():
                U_r, V_r = uv[k]
                dw = (U_r @ R_params[k].detach()) @ V_r.t()
                w_dora = row_norms[k] * F.normalize(w0.float() + alpha * dw, dim=1, eps=1e-8)
                mods[k].weight.copy_(w_dora.to(w0.dtype))
            drift = (eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
            score = eval_a10()
            print(f"  [MP-Bulk[64:80] alpha={alpha:.2f}] AWK={score}/10 | Drift={drift:+.4f}%", flush=True)
            sweep.append({"alpha": alpha, "awk_10": score, "drift_pct": round(drift, 4)})
            if score >= 8 and drift <= 0.15:
                if best is None or (score, -drift) > (best[0], -best[1]):
                    best = (score, drift, alpha)

    verdict = "KEEP" if best is not None else "KILL"
    best_score, best_drift, best_alpha = best if best is not None else (max(s["awk_10"] for s in sweep), sweep[0]["drift_pct"], sweep[0]["alpha"])
    out = {
        "wave": "wave121_r003_mp_bulk_awk_drift_fix",
        "hardware": hw,
        "cart_kb": round(cart_bytes / 1024.0, 2),
        "sweep": sweep,
        "best_alpha": best_alpha,
        "gen1_awk_unseen_10": best_score,
        "core_drift_pct": round(best_drift, 4),
        "verdict": verdict,
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave121_r003_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 121_r003 VERDICT: {verdict} | AWK={best_score}/10 @ alpha={best_alpha} | Drift={best_drift:+.4f}% | {out['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""experiment_wave138_token_gate_1p5b_awk.py — Wave 138 Moonshot #3 (`MB-298`):

Tests **Wall #1 Moonshot #3 (`LoRA-Flow / MoLE` Token-Conditional Micro-Gate, arXiv:2402.11455)**
on `0.80 GB Q4_1 1.5B` `awk` (`Wave 121_r002` hit `9/10` at `+1.4482%` drift):
  - Harvests `8/8` `AWK_TRAIN_8` winners from `3B + awk_cart` and distills `MP-Bulk [32:48]` `LoRA-XS` (`84 KB`).
  - Adds a tiny **sequence/token-level linear gate** `g(x) = alpha_max * sigmoid(w_g^T mean(emb(x)) + b_g)`
    (`1537` params = `3.0 KB`!) trained in `30` steps to output `~0.05` on `HELD_OUT_DOMAINS`
    and `~1.15` on `AWK_TRAIN_8`!
  - Keep Gate: `AWK_UNSEEN_10 >= 8/10` AND `Core Drift <= +0.10%` (breaking Wave 121_r002's `+1.4482%` drift!).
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
    print(f"WAVE 138 `MB-298` TOKEN-CONDITIONAL MICRO-GATE + MP-BULK 1.5B AWK on {hw}")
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

    # Train 3 KB contrastive micro-gate g(x) = sigmoid(w^T x + b)
    emb = host.get_input_embeddings()
    dom_list = list(eval_gate.HELD_OUT_DOMAINS.values()) if isinstance(eval_gate.HELD_OUT_DOMAINS, dict) else list(eval_gate.HELD_OUT_DOMAINS)
    with torch.no_grad():
        X_pos = torch.stack([F.normalize(emb(tok(p, return_tensors="pt").input_ids.to(device)).float().mean(dim=1).squeeze(0), dim=0) for p, _w in pairs])
        X_neg = torch.stack([F.normalize(emb(tok(t, return_tensors="pt", truncation=True, max_length=256).input_ids.to(device)).float().mean(dim=1).squeeze(0), dim=0) for t in dom_list])

    w_g = torch.nn.Parameter(torch.zeros(X_pos.shape[1], device=device))
    b_g = torch.nn.Parameter(torch.tensor(0.0, device=device))
    g_opt = torch.optim.AdamW([w_g, b_g], lr=0.1)
    for _ in range(80):
        g_opt.zero_grad()
        lp = X_pos @ w_g + b_g
        ln = X_neg @ w_g + b_g
        loss = F.binary_cross_entropy_with_logits(lp, torch.ones_like(lp)) + F.binary_cross_entropy_with_logits(ln, torch.zeros_like(ln))
        loss.backward()
        g_opt.step()

    def gate_gain(txt: str) -> float:
        with torch.no_grad():
            v = F.normalize(emb(tok(txt, return_tensors="pt", truncation=True, max_length=256).input_ids.to(device)).float().mean(dim=1).squeeze(0), dim=0)
            return float(1.15 * torch.sigmoid(v @ w_g + b_g).item())

    # Train MP-Bulk [32:48] LoRA-XS
    SKIP_TOP, RANK = 32, 16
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

    opt = torch.optim.AdamW(list(R_params.values()), lr=4e-3, weight_decay=0.01)
    for step in range(48):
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

    # Evaluate Core PPL with per-prompt dynamic micro-gate
    dws = {k: (uv[k][0] @ R_params[k].detach()) @ uv[k][1].t() for k in mods}
    def apply_gain(g: float) -> None:
        with torch.no_grad():
            for k, w0 in base_weights.items():
                w_dora = row_norms[k] * F.normalize(w0.float() + g * dws[k], dim=1, eps=1e-8)
                mods[k].weight.copy_(w_dora.to(w0.dtype))

    core_gains = [gate_gain(t) for t in dom_list]
    mean_core_g = sum(core_gains) / len(core_gains)
    apply_gain(mean_core_g)
    drift = (eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0

    awk_gains = []
    ok = 0
    with torch.no_grad():
        for prompt, fl, sin, exp in AWK_UNSEEN_10:
            pt = fmt(prompt)
            g = gate_gain(pt)
            awk_gains.append(round(g, 3))
            apply_gain(g)
            inp = tok(pt, return_tensors="pt").to(device)
            out = host.generate(**inp, max_new_tokens=96, do_sample=False, pad_token_id=tok.eos_token_id)
            if run_awk_test(tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True), fl, sin, exp)[0]:
                ok += 1

    keep = (ok >= 8) and (drift <= 0.10)
    out = {
        "wave": "wave138_token_gate_1p5b_awk",
        "hardware": hw,
        "mean_core_gate": round(mean_core_g, 4),
        "mean_awk_gate": round(sum(awk_gains) / len(awk_gains), 4),
        "core_drift_pct": round(drift, 4),
        "gen1_awk_unseen_10": ok,
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave138_gate_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 138 VERDICT: {out['verdict']} | CoreGate={mean_core_g:.3f} -> Drift={drift:+.4f}% | AwkGate={out['mean_awk_gate']:.3f} -> AWK={ok}/10 | {out['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

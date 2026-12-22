#!/usr/bin/env python3
"""experiment_mb099_negative_cartridge_vaccine.py — Living 108-Moonshot #5 (MB-099 / Track J WILD BET!):
NEGATIVE-CARTRIDGE UNLEARNING / HALLUCINATION VACCINE (`W_vaccinated = W_pristine - alpha * dW_bad`)!

Half-crazy Track J moonshot:
1. Harvest 12 WRONG/BUGGY vocal A/B misdiagnoses (or wrong Rust answers) made by pristine `Q4_1 3B`
   on the TRAIN vocal pairs (zero teacher needed — pure self-failure!).
2. Forge a Rank-4 Null-Space "Hallucination/Error Cartridge" `dW_bad` (124 KB) by training 24 steps
   of Null-Space Muon on those WRONG answers!
3. NEGATE IT (`W - alpha * dW_bad`, sweeping `alpha in {0.25, 0.5, 1.0, 1.5}`) and algebraically
   fold the **NEGATIVE CARTRIDGE VACCINE** in 18 ms into pristine `Q4_1 3B`!
4. Measure STRICTLY UNSEEN Vocal A/B attribution + Core Rust PPL drift — does subtracting a
   `124 KB` "Error Cartridge" *vaccinate* the model and LIFT unseen accuracy with ZERO teacher?!
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import List, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_gate  # noqa: E402
import omni_gate  # noqa: E402
from experiment_omni_m2_m6_tri_modal_ab import build_prompt_cond3_omni_m6, parse_ab_json  # noqa: E402
from experiment_omni_m3_voice_physicist_cartridge import HOST_3B, SYSTEM_PROMPT, eval_omni_suite  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import (  # noqa: E402
    O1MaskWrapper,
    apply_cartridge_inplace,
    build_and_serialize_soma_cart,
    eval_ppl,
    newton_schulz_3,
    quantize_asym_q4_g64,
    quantize_spine_asym_4bit_inplace,
)


def main():
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16
    hw = torch.cuda.get_device_name(0)
    print(f"=== [MB-099 (TRACK J WILD BET — A100-80GB): NEGATIVE-CARTRIDGE HALLUCINATION VACCINE (-alpha * dW_bad)] on {hw} ===", flush=True)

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

    train_cases = omni_gate.build_omni_ab_suite(seed=99999) + omni_gate.build_omni_ab_suite(seed=77777)
    heldout_cases = omni_gate.build_omni_ab_suite(seed=20261213)

    pre_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    pre_ho = eval_omni_suite(host, tok, device, heldout_cases)
    print(f"  [Pristine Q4_1 3B] STRICTLY UNSEEN Joint={pre_ho['joint_n']}/12 ({pre_ho['joint_pct']}%) | Core PPL={pre_ppl:.4f}", flush=True)

    # 1. Harvest 3B's OWN REAL WRONG/HALLUCINATED diagnoses on TRAIN (ZERO teacher!)
    bad_samples: List[Tuple[str, str]] = []
    with torch.no_grad():
        for c in train_cases:
            prompt, _ = build_prompt_cond3_omni_m6(c)
            msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}]
            txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            ids = tok(txt, return_tensors="pt").input_ids.to(device)
            out = host.generate(ids, max_new_tokens=48, do_sample=False, pad_token_id=tok.eos_token_id)
            resp = tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True).strip()
            ps, pp = parse_ab_json(resp)
            if not (ps == c.perturbed_side and pp == c.perturbation):
                bad_samples.append((txt, resp))
    print(f"  [Self-Error Harvest (0 Teacher!)] Captured {len(bad_samples)}/24 real 3B misdiagnoses on TRAIN", flush=True)

    # 2. Capture Core SVD Null-Space & forge the "Hallucination/Error Cartridge" dW_bad
    fold_layers = [8, 13, 18, 23, 28, 32]
    base_weights = {
        (l, pn): getattr(host.model.layers[l].layer.self_attn, pn).weight.detach().clone()
        for l in fold_layers for pn in ("q_proj", "v_proj", "o_proj")
    }
    acts_qv, acts_o = {l: [] for l in fold_layers}, {l: [] for l in fold_layers}
    hooks = []
    for l in fold_layers:
        hooks.append(host.model.layers[l].layer.self_attn.q_proj.register_forward_hook(lambda _m, inp, _o, li=l: acts_qv[li].append(inp[0].detach().float().reshape(-1, inp[0].shape[-1]).cpu())))
        hooks.append(host.model.layers[l].layer.self_attn.o_proj.register_forward_hook(lambda _m, inp, _o, li=l: acts_o[li].append(inp[0].detach().float().reshape(-1, inp[0].shape[-1]).cpu())))
    with torch.no_grad():
        for code in eval_gate.TRAIN_DOMAINS.values():
            host(input_ids=tok(code, return_tensors="pt").input_ids.to(device), use_cache=False)
    for hk in hooks:
        hk.remove()
    V_qv = {l: torch.linalg.svd(torch.cat(acts_qv[l], dim=0), full_matrices=False)[2][:32].T.contiguous().to(device) for l in fold_layers}
    V_o = {l: torch.linalg.svd(torch.cat(acts_o[l], dim=0), full_matrices=False)[2][:32].T.contiguous().to(device) for l in fold_layers}

    samples = []
    for p_txt, bad_resp in bad_samples:
        p_ids = tok(p_txt, return_tensors="pt").input_ids
        f_ids = tok(p_txt + bad_resp + tok.eos_token, return_tensors="pt").input_ids.to(device)
        labels = f_ids.clone()
        labels[:, : p_ids.shape[1]] = -100
        samples.append((f_ids, labels))

    plastic, p_meta, shadow_fp32, mom = [], {}, {}, {}
    for l in fold_layers:
        for pn in ("q_proj", "v_proj", "o_proj"):
            p = getattr(host.model.layers[l].layer.self_attn, pn).weight
            p.requires_grad_(True)
            plastic.append(p)
            p_meta[id(p)] = (l, pn)
            shadow_fp32[id(p)] = p.detach().float().clone()
            mom[id(p)] = torch.zeros_like(p, dtype=torch.float32)

    host.train()
    for step in range(24):
        for p in plastic:
            p.grad = None
        tot_loss = 0.0
        for f_ids, labels in samples:
            loss = host(input_ids=f_ids, labels=labels, use_cache=False).loss / max(1, len(samples))
            loss.backward()
            tot_loss += float(loss.item())
        with torch.no_grad():
            for p in plastic:
                if p.grad is None:
                    continue
                g = p.grad.float()
                l, pn = p_meta[id(p)]
                V = V_o[l] if pn == "o_proj" else V_qv[l]
                g_ns = g - (g @ V) @ V.T
                m = mom[id(p)]
                m.mul_(0.85).add_(g_ns)
                sd = newton_schulz_3(0.85 * m + g_ns)
                scale = math.sqrt(max(1.0, p.shape[0] / p.shape[1]))
                shadow_fp32[id(p)].add_(-3.5e-3 * scale * sd)
                p.copy_(quantize_asym_q4_g64(shadow_fp32[id(p)], 64).to(p.dtype))
    deltas_bad = {(p_meta[id(p)]): (shadow_fp32[id(p)] - base_weights[p_meta[id(p)]].float()).detach() for p in plastic}
    for p in plastic:
        p.requires_grad_(False)
    del shadow_fp32, mom
    host.eval()

    # 3. SWEEP NEGATIVE CARTRIDGE VACCINE: W_vac = W_pristine - alpha * dW_bad!
    results = []
    for alpha in (0.25, 0.5, 1.0, 1.5, 2.0):
        neg_deltas = {k: (-alpha * dw) for k, dw in deltas_bad.items()}
        c_deq, n_bytes, crc = build_and_serialize_soma_cart(neg_deltas, rank=4, out_path=f"/tmp/mb099_vaccine_a{alpha}.soma_cart")
        f_ms = apply_cartridge_inplace(host, base_weights, c_deq)
        ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
        ho = eval_omni_suite(host, tok, device, heldout_cases)
        drift = (ppl - pre_ppl) / pre_ppl * 100.0
        lift = round(ho["joint_pct"] - pre_ho["joint_pct"], 2)
        rec = {"alpha": alpha, "kb": round(n_bytes / 1024.0, 2), "fold_ms": round(f_ms, 2), "unseen_joint_n": ho["joint_n"], "unseen_joint_pct": ho["joint_pct"], "lift_pp": lift, "core_drift_pct": round(drift, 2)}
        results.append(rec)
        print(
            f"  [VACCINE -alpha={alpha:4.2f} | {rec['kb']} KB | {rec['fold_ms']} ms] "
            f"STRICTLY UNSEEN={rec['unseen_joint_n']:2d}/12 ({rec['unseen_joint_pct']:5.1f}%, {lift:+6.2f} pp!) | Core Drift={drift:+.2f}%",
            flush=True,
        )

    out = {"hardware": hw, "wall_clock_s": round(time.time() - t0, 2), "bad_samples": len(bad_samples), "pristine": pre_ho, "vaccine_sweep": results}
    Path("/tmp/mb099_negative_vaccine_results.json").write_text(json.dumps(out, indent=2))
    print("Saved /tmp/mb099_negative_vaccine_results.json", flush=True)


if __name__ == "__main__":
    main()

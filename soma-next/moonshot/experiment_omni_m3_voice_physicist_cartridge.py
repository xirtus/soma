#!/usr/bin/env python3
"""experiment_omni_m3_voice_physicist_cartridge.py — Phase 12 Wild Bet #1 (G37 / OMNI-M3):
FORGE A REAL `<250 KB` BINARY `voice-physicist.soma_cart` (`SOMA4BC1`) VIA OFFLINE GIANT DETACH!

In OMNI-M6_r002 (KEEP #35), Qwen2.5-Coder-3B jumped from 25.0% -> 66.7% joint blind A/B vocal
attribution using Sparse DTW ΔZ + Woodshop Split directional physics telemetry.
Here we test OMNI-M3:
1. Build 12 TRAIN vocal-tract physical perturbation pairs (distinct seeds/vowels from the 12
   strictly UNSEEN HELD-OUT pairs in `omni_gate.py`!).
2. Harvest verified JSON A/B acoustic diagnoses + concise DSP parameter fixes from offline
   `Qwen2.5-Coder-7B-Instruct` -> DELETE 7B!
3. Forge a Rank-8 4-Bit `SOMA4BC1` binary `voice-physicist.soma_cart` (~248.5 KB, ~59,840x
   smaller than 7B!) via Error-Feedback Null-Space Muon on `1.55 GB` Native `Q4_1 3B @ 4.0x` O(1)-KV.
4. Fold `voice-physicist.soma_cart` in ~20 ms (0 backprop, 0 adapters) into pristine `Q4_1 3B`
   and measure strictly UNSEEN blind A/B attribution accuracy before vs after + Core Rust PPL drift!
"""
from __future__ import annotations

import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_gate  # noqa: E402
import omni_gate  # noqa: E402
from experiment_omni_m2_m6_tri_modal_ab import (  # noqa: E402
    build_prompt_cond3_omni_m6,
    parse_ab_json,
)

SYSTEM_PROMPT = (
    "You are an expert acoustic physicist and vocal synthesis engineer. "
    "Diagnose which clip (A or B) has the acoustic perturbation and which of the 6 perturbations it is: "
    "f2_shift_up, spectral_tilt_darker, aspiration_breathiness, pitch_drift_up, metallic_comb_ring, nasal_antiformant_dip. "
    'Respond ONLY with valid JSON: {"perturbed_side": "A" or "B", "perturbation": "<label>"}.'
)
from experiment_p7_1_rustc_cartridge_export import (  # noqa: E402
    GIANT_7B,
    O1MaskWrapper,
    apply_cartridge_inplace,
    build_and_serialize_soma_cart,
    eval_ppl,
    newton_schulz_3,
    quantize_asym_q4_g64,
    quantize_spine_asym_4bit_inplace,
)

HOST_3B = "Qwen/Qwen2.5-Coder-3B-Instruct"


def build_train_voice_pairs() -> List[omni_gate.ABPairCase]:
    """Generate 12 distinct TRAIN vocal A/B pairs using an independent seed from held-out (20261213)."""
    return omni_gate.build_omni_ab_suite(seed=99999)


@torch.no_grad()
def eval_omni_suite(model, tok, device, cases: List[omni_gate.ABPairCase]) -> Dict[str, float]:
    side_ok = pert_ok = joint_ok = 0
    for c in cases:
        prompt, _ = build_prompt_cond3_omni_m6(c)
        msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}]
        txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        ids = tok(txt, return_tensors="pt").input_ids.to(device)
        out = model.generate(ids, max_new_tokens=48, do_sample=False, pad_token_id=tok.eos_token_id)
        resp = tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True)
        ps, pp = parse_ab_json(resp)
        if ps == c.perturbed_side:
            side_ok += 1
        if pp == c.perturbation:
            pert_ok += 1
        if ps == c.perturbed_side and pp == c.perturbation:
            joint_ok += 1
    n = max(1, len(cases))
    return {
        "side_pct": round(side_ok / n * 100.0, 2),
        "pert_pct": round(pert_ok / n * 100.0, 2),
        "joint_pct": round(joint_ok / n * 100.0, 2),
        "joint_n": joint_ok,
        "total": n,
    }


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"=== [OMNI-M3 / G37: FORGE REAL <250 KB `voice-physicist.soma_cart` (7B -> 1.55 GB Q4_1 3B)] on {hw} ===", flush=True)

    train_cases = build_train_voice_pairs()
    heldout_cases = omni_gate.build_omni_ab_suite(seed=20261213)
    print(f"  [Suites] {len(train_cases)} TRAIN voice pairs | {len(heldout_cases)} STRICTLY UNSEEN HELD-OUT pairs", flush=True)

    # 1. Harvest verified acoustic A/B diagnoses from offline Qwen2.5-Coder-7B, then DELETE 7B!
    tok = AutoTokenizer.from_pretrained(GIANT_7B)
    giant = AutoModelForCausalLM.from_pretrained(GIANT_7B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    giant.eval()
    winners: List[Tuple[str, str]] = []
    with torch.no_grad():
        for c in train_cases:
            prompt, _ = build_prompt_cond3_omni_m6(c)
            msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}]
            txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            ids = tok(txt, return_tensors="pt").input_ids.to(device)
            out = giant.generate(ids, max_new_tokens=48, do_sample=False, pad_token_id=tok.eos_token_id)
            resp = tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True).strip()
            ps, pp = parse_ab_json(resp)
            if ps == c.perturbed_side and pp == c.perturbation:
                winners.append((txt, resp))
    print(f"  [Offline Giant 7B Harvest] {len(winners)}/{len(train_cases)} verified voice diagnoses (DELETING 7B!)", flush=True)
    del giant
    gc.collect()
    torch.cuda.empty_cache()

    # 2. Load Pristine 1.55 GB Native Q4_1 3B @ 4.0x O(1)-KV
    host = AutoModelForCausalLM.from_pretrained(HOST_3B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    host.eval()
    for p in host.parameters():
        p.requires_grad_(False)
    quantize_spine_asym_4bit_inplace(host, 64)
    n_layers = len(host.model.layers)
    full_set = {0, 4, 8, 12, 16, 20, 24, 28, n_layers - 1}
    for i in range(n_layers):
        host.model.layers[i] = O1MaskWrapper(host.model.layers[i], sink=4, win=128, enabled=(i not in full_set))

    pre_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    pre_tr = eval_omni_suite(host, tok, device, train_cases)
    pre_ho = eval_omni_suite(host, tok, device, heldout_cases)
    print(
        f"  [Pristine Q4_1 3B] Train Joint={pre_tr['joint_n']}/12 ({pre_tr['joint_pct']}%) | "
        f"Unseen Joint={pre_ho['joint_n']}/12 ({pre_ho['joint_pct']}%) | Core PPL={pre_ppl:.4f}",
        flush=True,
    )

    # 3. Capture Core SVD Null-Space & pristine base weights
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
    for p_txt, resp in winners:
        p_ids = tok(p_txt, return_tensors="pt").input_ids
        f_ids = tok(p_txt + resp + tok.eos_token, return_tensors="pt").input_ids.to(device)
        labels = f_ids.clone()
        labels[:, : p_ids.shape[1]] = -100
        samples.append((f_ids, labels))

    # 4. 36-step Error-Feedback Q4_1 Null-Space Muon Forge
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
    for step in range(36):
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
                shadow_fp32[id(p)].add_(-3.0e-3 * scale * sd)
                p.copy_(quantize_asym_q4_g64(shadow_fp32[id(p)], 64).to(p.dtype))
        if (step + 1) % 12 == 0 or tot_loss < 0.015:
            print(f"    [Forge voice-physicist] step {step+1}/36 | loss={tot_loss:.4f}", flush=True)
        if tot_loss < 0.015:
            break

    deltas = {(p_meta[id(p)]): (shadow_fp32[id(p)] - base_weights[p_meta[id(p)]].float()).detach() for p in plastic}
    for p in plastic:
        p.requires_grad_(False)
    del shadow_fp32, mom
    host.eval()

    # 5. Export REAL binary `voice-physicist.soma_cart` (Rank-8, ~248.5 KB) + fold into pristine Q4_1 3B!
    cart_path = "/tmp/voice-physicist.soma_cart"
    cart_deq, cart_bytes, cart_crc = build_and_serialize_soma_cart(deltas, rank=8, out_path=cart_path)
    fold_ms = apply_cartridge_inplace(host, base_weights, cart_deq)
    c_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    c_tr = eval_omni_suite(host, tok, device, train_cases)
    c_ho = eval_omni_suite(host, tok, device, heldout_cases)
    drift = (c_ppl - pre_ppl) / pre_ppl * 100.0
    comp_x = (7_615_000_000 * 2) / max(1, cart_bytes)
    lift_pp = round(c_ho["joint_pct"] - pre_ho["joint_pct"], 2)

    print(
        f"  [REAL `voice-physicist.soma_cart` | {cart_bytes/1024:.2f} KB | {comp_x:,.0f}x smaller than 7B | CRC32=0x{cart_crc:08X} | Fold={fold_ms:.1f} ms]\n"
        f"    Train Joint={c_tr['joint_n']}/12 ({c_tr['joint_pct']}% vs {pre_tr['joint_pct']}%) | "
        f"STRICTLY UNSEEN Joint={c_ho['joint_n']}/12 ({c_ho['joint_pct']}% vs {pre_ho['joint_pct']}%, {lift_pp:+.2f} pp!) | Core Drift={drift:+.2f}%",
        flush=True,
    )

    wall_s = time.time() - t0
    out = {
        "hardware": hw,
        "wall_clock_s": round(wall_s, 2),
        "teacher_7b_verified": len(winners),
        "pristine": {"train": pre_tr, "unseen": pre_ho, "core_ppl": round(pre_ppl, 4)},
        "voice_physicist_cart": {
            "path": cart_path,
            "bytes": cart_bytes,
            "kb": round(cart_bytes / 1024.0, 2),
            "compression_vs_7b_x": round(comp_x, 0),
            "crc32_hex": f"0x{cart_crc:08X}",
            "algebraic_fold_ms": round(fold_ms, 2),
            "train": c_tr,
            "unseen": c_ho,
            "unseen_lift_pp": lift_pp,
            "core_ppl": round(c_ppl, 4),
            "core_drift_pct": round(drift, 2),
        },
    }
    Path("/tmp/omni_m3_voice_physicist.json").write_text(json.dumps(out, indent=2))
    print(f"Saved /tmp/omni_m3_voice_physicist.json and {cart_path} in {wall_s:.1f}s", flush=True)


if __name__ == "__main__":
    main()

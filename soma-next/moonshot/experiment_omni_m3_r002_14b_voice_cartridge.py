#!/usr/bin/env python3
"""experiment_omni_m3_r002_14b_voice_cartridge.py — A100-80GB Exclusive (OMNI-M3_r002 / G39):
116,065x SMALLER SENSORY TRANSFER: `Qwen2.5-Coder-14B-Instruct` (29.5 GB) -> 248.55 KB
`voice-physicist-14b.soma_cart` (72-STEP CONVERGED NULL-SPACE MUON -> 1.55 GB Q4_1 3B)!

In OMNI-M3 r001, 36 steps from 7B stopped early at loss=1.25 and still lifted strictly unseen
vocal A/B attribution +8.34 pp (58.33% -> 66.67%) while self-healing Core Rust PPL (-0.30%).
Here on A100-80GB we upgrade to 14B teacher + 72 steps (lr=4e-3) to drive loss < 0.05 and push
strictly unseen vocal A/B attribution toward 83%-100% at near-zero Core drift!
"""
from __future__ import annotations

import gc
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
from experiment_omni_m3_voice_physicist_cartridge import (  # noqa: E402
    HOST_3B,
    SYSTEM_PROMPT,
    eval_omni_suite,
)
from experiment_p7_1_rustc_cartridge_export import (  # noqa: E402
    O1MaskWrapper,
    apply_cartridge_inplace,
    build_and_serialize_soma_cart,
    eval_ppl,
    newton_schulz_3,
    quantize_asym_q4_g64,
    quantize_spine_asym_4bit_inplace,
)

GIANT_14B = "Qwen/Qwen2.5-Coder-14B-Instruct"


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"=== [OMNI-M3_r002 / G39 (A100-80GB): 14B -> 248.55 KB `voice-physicist-14b.soma_cart` (72 steps)] on {hw} ===", flush=True)

    # 24 diverse TRAIN pairs (2 independent seeds) vs 12 STRICTLY UNSEEN HELD-OUT pairs (seed=20261213)
    train_cases = omni_gate.build_omni_ab_suite(seed=99999) + omni_gate.build_omni_ab_suite(seed=77777)
    heldout_cases = omni_gate.build_omni_ab_suite(seed=20261213)
    print(f"  [Suites] {len(train_cases)} TRAIN voice pairs | {len(heldout_cases)} STRICTLY UNSEEN HELD-OUT pairs", flush=True)

    # 1. Harvest verified acoustic A/B diagnoses from offline 14B (29.5 GB BF16) -> DELETE 14B!
    tok = AutoTokenizer.from_pretrained(GIANT_14B)
    giant = AutoModelForCausalLM.from_pretrained(GIANT_14B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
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
    print(f"  [Offline Giant 14B Harvest] {len(winners)}/{len(train_cases)} verified voice diagnoses (DELETING 14B!)", flush=True)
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
    pre_ho = eval_omni_suite(host, tok, device, heldout_cases)
    print(f"  [Pristine Q4_1 3B] STRICTLY UNSEEN Joint={pre_ho['joint_n']}/12 ({pre_ho['joint_pct']}%) | Core PPL={pre_ppl:.4f}", flush=True)

    # 3. Core SVD Null-Space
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

    # 4. 72-step Error-Feedback Q4_1 Null-Space Muon Forge (full convergence!)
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
    for step in range(72):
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
                shadow_fp32[id(p)].add_(-4.0e-3 * scale * sd)
                p.copy_(quantize_asym_q4_g64(shadow_fp32[id(p)], 64).to(p.dtype))
        if (step + 1) % 18 == 0 or tot_loss < 0.02:
            print(f"    [Forge 14B voice-physicist] step {step+1}/72 | loss={tot_loss:.4f}", flush=True)
        if tot_loss < 0.02:
            break

    deltas = {(p_meta[id(p)]): (shadow_fp32[id(p)] - base_weights[p_meta[id(p)]].float()).detach() for p in plastic}
    for p in plastic:
        p.requires_grad_(False)
    del shadow_fp32, mom
    host.eval()

    cart_path = "/tmp/voice-physicist-14b.soma_cart"
    cart_deq, cart_bytes, cart_crc = build_and_serialize_soma_cart(deltas, rank=8, out_path=cart_path)
    fold_ms = apply_cartridge_inplace(host, base_weights, cart_deq)
    c_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    c_ho = eval_omni_suite(host, tok, device, heldout_cases)
    drift = (c_ppl - pre_ppl) / pre_ppl * 100.0
    comp_x = (14_770_000_000 * 2) / max(1, cart_bytes)
    lift_pp = round(c_ho["joint_pct"] - pre_ho["joint_pct"], 2)

    print(
        f"  [REAL 14B `voice-physicist-14b.soma_cart` | {cart_bytes/1024:.2f} KB | {comp_x:,.0f}x smaller than 14B | CRC32=0x{cart_crc:08X} | Fold={fold_ms:.1f} ms]\n"
        f"    STRICTLY UNSEEN Joint={c_ho['joint_n']}/12 ({c_ho['joint_pct']}% vs {pre_ho['joint_pct']}%, {lift_pp:+.2f} pp!) | Core Drift={drift:+.2f}%",
        flush=True,
    )

    wall_s = time.time() - t0
    out = {
        "hardware": hw, "wall_clock_s": round(wall_s, 2),
        "teacher_14b_verified": len(winners), "train_total": len(train_cases),
        "pristine": {"unseen": pre_ho, "core_ppl": round(pre_ppl, 4)},
        "cart_14b": {
            "bytes": cart_bytes, "kb": round(cart_bytes / 1024.0, 2),
            "compression_vs_14b_x": round(comp_x, 0), "crc32_hex": f"0x{cart_crc:08X}",
            "fold_ms": round(fold_ms, 2), "unseen": c_ho, "unseen_lift_pp": lift_pp,
            "core_ppl": round(c_ppl, 4), "core_drift_pct": round(drift, 2),
        },
    }
    Path("/tmp/omni_m3_r002_14b_voice.json").write_text(json.dumps(out, indent=2))
    print(f"Saved /tmp/omni_m3_r002_14b_voice.json and {cart_path} in {wall_s:.1f}s", flush=True)


if __name__ == "__main__":
    main()

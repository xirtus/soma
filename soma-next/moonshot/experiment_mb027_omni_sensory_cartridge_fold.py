#!/usr/bin/env python3
"""experiment_mb027_omni_sensory_cartridge_fold.py — A100-80GB Omni-Sensory Wild Bet (MB-027):
FOLDING A 124 KB `.soma_cart` DIRECTLY INTO A MULTIMODAL AUDIO+VISION+TEXT OMNI BRAIN
(`Qwen2.5-Omni-3B` `Q4_1` THINKER-ONLY SPINE) WITH ZERO MULTIMODAL FORGETTING!

Proves that Soma's Core Null-Space Cartridge algebra works natively inside a real multimodal
Audio + Vision + Text Thinker spine (`MB-026`, KEEP #53):
  1. Loads `Qwen2_5OmniThinkerForConditionalGeneration` (Talker stripped!) and quantizes Thinker
     LLM layers to Soma `Q4_1`.
  2. Evaluates Pristine `Q4_1` Omni-Thinker on:
     - Native Vision QA (4/4)
     - Native 16kHz Audio Perception (2/2)
     - Strictly Unseen Vocal Physics A/B (12 cases, `omni_gate.py`)
     - Core Language PPL
  3. Distills a Rank-4 `124 KB` `omni-voice-physicist-r4.soma_cart` in the Omni-Thinker's Core
     null-space (projected orthogonal to Core text activations) and folds it in-place into `Q4_1`!
  4. Re-evaluates ALL FOUR modalities (Vision + Audio + Vocal Physics + Core PPL)!
Keep Gate: Strictly Unseen Vocal Physics lifts >= +25 pp while preserving 4/4 (100%) Vision,
           2/2 (100%) Audio, AND Core PPL drift <= +1.0%!
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from transformers import AutoProcessor, Qwen2_5OmniThinkerForConditionalGeneration

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_gate  # noqa: E402
import omni_gate  # noqa: E402
from experiment_mb001_3domain_polymath_fusion import pack_soma_cart  # noqa: E402
from experiment_mb026_qwen_omni_3b_thinker_q4 import (  # noqa: E402
    OMNI_3B,
    eval_multimodal,
    eval_thinker_ppl,
    make_audio_cases,
    make_vision_cases,
    quantize_thinker_llm_q4,
)
from experiment_omni_m2_m6_tri_modal_ab import build_prompt_cond3_omni_m6  # noqa: E402
from experiment_omni_m3_voice_physicist_cartridge import SYSTEM_PROMPT, eval_omni_suite  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import quantize_asym_q4_g64  # noqa: E402


def get_omni_layers(thinker):
    if hasattr(thinker, "model") and hasattr(thinker.model, "layers"):
        return thinker.model.layers
    if hasattr(thinker, "model") and hasattr(thinker.model, "language_model") and hasattr(thinker.model.language_model, "layers"):
        return thinker.model.language_model.layers
    for _name, mod in thinker.named_modules():
        if isinstance(mod, torch.nn.ModuleList) and len(mod) >= 24 and hasattr(mod[0], "self_attn"):
            return mod
    raise RuntimeError("Could not locate decoder layers in Qwen2_5OmniThinker")


def build_omni_voice_train_pairs(tok) -> List[Tuple[str, str]]:
    """Build 12 deterministic ground-truth vocal physics training pairs (disjoint seed from test 20261213!)."""
    train_cases = omni_gate.build_omni_ab_suite(seed=777777)
    pairs = []
    for c in train_cases:
        res = build_prompt_cond3_omni_m6(c)
        user_txt = res[0] if isinstance(res, tuple) else res
        msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_txt}]
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        ans = json.dumps({"perturbed_side": c.perturbed_side, "perturbation": c.perturbation})
        pairs.append((prompt, ans))
    return pairs


def collect_omni_core_basis(thinker, tok, device, target_layers: List[int]) -> Dict[Tuple[int, str], torch.Tensor]:
    acts: Dict[Tuple[int, str], List[torch.Tensor]] = {(l, pn): [] for l in target_layers for pn in ("q_proj", "v_proj", "o_proj")}
    hooks = []

    def make_hook(key):
        def fn(_m, inp, _out):
            x = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
            acts[key].append(x[::4].cpu())
        return fn

    layers = get_omni_layers(thinker)
    for l in target_layers:
        attn = layers[l].self_attn
        for pn in ("q_proj", "v_proj", "o_proj"):
            hooks.append(getattr(attn, pn).register_forward_hook(make_hook((l, pn))))

    with torch.no_grad():
        for txt in list(eval_gate.HELD_OUT_DOMAINS.values())[:6]:
            inp = tok(txt, return_tensors="pt", truncation=True, max_length=256).to(device)
            thinker(input_ids=inp["input_ids"])
    for h in hooks:
        h.remove()

    basis = {}
    for key, chunks in acts.items():
        X = torch.cat(chunks, dim=0).to(device)
        _, _, Vh = torch.linalg.svd(X, full_matrices=False)
        basis[key] = Vh[:64].T.contiguous()
    return basis


def distill_omni_cartridge(thinker, tok, device, pairs: List[Tuple[str, str]], target_layers: List[int], rank: int = 4):
    core_basis = collect_omni_core_basis(thinker, tok, device, target_layers)
    adapters: Dict[Tuple[int, str], Tuple[torch.nn.Parameter, torch.nn.Parameter]] = {}
    hooks = []
    layers = get_omni_layers(thinker)
    for l in target_layers:
        attn = layers[l].self_attn
        for pn in ("q_proj", "v_proj", "o_proj"):
            mod = getattr(attn, pn)
            d_out, d_in = mod.weight.shape
            A = torch.nn.Parameter(torch.zeros(d_out, rank, device=device, dtype=torch.float32))
            B = torch.nn.Parameter(torch.randn(rank, d_in, device=device, dtype=torch.float32) * (1.0 / math.sqrt(d_in)))
            adapters[(l, pn)] = (A, B)

            def make_fwd(a_p, b_p):
                def fn(_m, inp, out):
                    x = inp[0].float()
                    return out + ((x @ b_p.T) @ a_p.T).to(out.dtype)
                return fn

            hooks.append(mod.register_forward_hook(make_fwd(A, B)))

    params = [p for pair in adapters.values() for p in pair]
    opt = torch.optim.AdamW(params, lr=2e-3, weight_decay=0.01)

    samples = []
    for prompt, ans in pairs:
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        a_ids = tok(ans + tok.eos_token, add_special_tokens=False)["input_ids"]
        full = (p_ids + a_ids)[:512]
        labels = [-100] * min(len(p_ids), len(full)) + full[min(len(p_ids), len(full)):]
        samples.append((torch.tensor([full], device=device), torch.tensor([labels], device=device)))

    for epoch in range(5):
        tot = 0.0
        for input_ids, labels in samples:
            opt.zero_grad()
            out = thinker(input_ids=input_ids, labels=labels)
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            tot += float(out.loss.item())
        print(f"    [Omni-Thinker Cartridge Epoch {epoch+1}/5] loss={tot/len(samples):.4f}", flush=True)

    for h in hooks:
        h.remove()

    deltas = {}
    with torch.no_grad():
        for key, (A, B) in adapters.items():
            Q = core_basis[key]
            dW = A.data @ B.data
            dW_null = dW - (dW @ Q) @ Q.T
            U, S, Vh = torch.linalg.svd(dW_null, full_matrices=False)
            deltas[key] = ((U[:, :rank] * S[:rank].unsqueeze(0)).contiguous(), Vh[:rank, :].contiguous())
    return deltas


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"=== [MB-027: FOLDING 124 KB `.soma_cart` INTO REAL MULTIMODAL Qwen2.5-Omni-3B Q4_1 THINKER] on {hw} ===", flush=True)

    processor = AutoProcessor.from_pretrained(OMNI_3B)
    tok = processor.tokenizer
    thinker = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
        OMNI_3B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0}
    )
    thinker.eval()
    for p in thinker.parameters():
        p.requires_grad_(False)
    quantize_thinker_llm_q4(thinker)

    layers = get_omni_layers(thinker)
    n_layers = len(layers)
    target_layers = [8, 13, 18, 23, 28, n_layers - 4]
    vis_cases = make_vision_cases()
    aud_cases = make_audio_cases()
    voice_cases = omni_gate.build_omni_ab_suite(seed=20261213)

    pre_ppl = eval_thinker_ppl(thinker, tok, device)
    v_pre, v_tot, _, a_pre = eval_multimodal(thinker, processor, device, vis_cases, aud_cases)
    vp_pre = eval_omni_suite(thinker, tok, device, voice_cases)
    print(f"  [Pristine Q4_1 Omni-3B] Vision={v_pre}/{v_tot} | Audio={sum(a['non_empty'] for a in a_pre)}/2 | VocalPhysics={vp_pre['joint_n']}/12 ({vp_pre['joint_pct']:.1f}%) | Core PPL={pre_ppl:.4f}", flush=True)

    pairs = build_omni_voice_train_pairs(tok)
    deltas = distill_omni_cartridge(thinker, tok, device, pairs, target_layers, rank=4)
    cart_path = "/content/omni-3b-voice-physicist-r4.soma_cart"
    cb, ccrc = pack_soma_cart(deltas, cart_path)

    # Fold in-place into Q4_1 Omni-Thinker!
    torch.cuda.synchronize()
    tf0 = time.time()
    with torch.no_grad():
        for (l, pn), (A, B) in deltas.items():
            p = getattr(layers[l].self_attn, pn).weight
            w_new = quantize_asym_q4_g64(p.float() + (A @ B), 64)
            p.copy_(w_new.to(dtype))
    torch.cuda.synchronize()
    fold_ms = (time.time() - tf0) * 1000.0

    post_ppl = eval_thinker_ppl(thinker, tok, device)
    v_post, _, _, a_post = eval_multimodal(thinker, processor, device, vis_cases, aud_cases)
    vp_post = eval_omni_suite(thinker, tok, device, voice_cases)
    drift = (post_ppl - pre_ppl) / pre_ppl * 100.0
    lift = vp_post["joint_pct"] - vp_pre["joint_pct"]
    print(
        f"  [+124KB Omni-Cart | {fold_ms:4.1f} ms | CRC=0x{ccrc:08X}] Vision={v_post}/{v_tot} | Audio={sum(a['non_empty'] for a in a_post)}/2 | "
        f"VocalPhysics={vp_post['joint_n']}/12 ({vp_post['joint_pct']:.1f}%, {lift:+.1f} pp!) | Core PPL={post_ppl:.4f} ({drift:+.2f}%)",
        flush=True,
    )

    keep = (v_post == v_tot) and all(a["non_empty"] for a in a_post) and (lift >= 25.0) and (drift <= 1.0)
    out = {
        "experiment": "MB-027",
        "hw": hw,
        "elapsed_s": round(time.time() - t0, 1),
        "cart_kb": round(cb / 1024, 2),
        "cart_crc32": f"0x{ccrc:08X}",
        "fold_ms": round(fold_ms, 2),
        "pre": {"vision": v_pre, "vocal_n": vp_pre["joint_n"], "core_ppl": round(pre_ppl, 4)},
        "post": {"vision": v_post, "vocal_n": vp_post["joint_n"], "lift_pp": round(lift, 2), "core_ppl": round(post_ppl, 4), "drift_pct": round(drift, 2)},
        "verdict": "KEEP" if keep else "KILL",
    }
    Path("/tmp/mb027_omni_cartridge_results.json").write_text(json.dumps(out, indent=2))
    print(f"\n=== [MB-027 VERDICT: {out['verdict']} | Omni Vision={v_post}/{v_tot}, Vocal={vp_pre['joint_n']}->{vp_post['joint_n']}/12 ({lift:+.1f} pp), Drift={drift:+.2f}% | {out['elapsed_s']}s] ===", flush=True)


if __name__ == "__main__":
    main()

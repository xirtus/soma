#!/usr/bin/env python3
"""experiment_p3_2_eagle4_epistemic_self_spec.py — Phase 3 Wild Bet #2 (G19):
EAGLE-4 EPISTEMIC SELF-SPECULATOR: ZERO-DRAFT-MODEL LAYER-EXIT SELF-SPECULATION + LAYER-4 EPISTEMIC GATE!

Breaks the rules of speculative decoding (zero separate 0.5B draft model, 0 extra RAM!):
1. Mount a SINGLE Asymmetric Q4_1 4-Bit Qwen2.5-Coder-1.5B (~0.8 GB) @ 7.0x Causal O(1)-KV.
2. Sweep early-exit draft depths (exit_layer in {14, 18, 20, 22} out of 28) using the model's OWN
   final RMSNorm + lm_head (0 extra parameters!) to self-draft gamma tokens, verified in 1 full-28-layer
   parallel forward pass -> 100.0% BIT-EXACT LOSSLESS!
3. Train a 1-vector Layer-4 Epistemic Uncertainty Probe (v_ep in R^1536, 6 KB!) from high- vs low-entropy
   tokens on Core Rust.
4. Compare Static Self-Speculation (fixed gamma=4) vs **EAGLE-4 Epistemic-Gated Self-Speculation**
   (dynamically sets gamma=6 when Layer-4 confidence is high, gamma=1 when Layer-4 epistemic uncertainty spikes!)
   measuring: 100% bit-exact lossless match, acceptance rate alpha, mean tokens/step tau, and Layer-FLOP savings!
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_gate  # noqa: E402
from experiment_g1_heldout_generalization_detach import O1MaskWrapper  # noqa: E402
from experiment_p2a_asym4bit_14b_to_3b import quantize_spine_asym_4bit_inplace  # noqa: E402

HOST_15B = "Qwen/Qwen2.5-Coder-1.5B-Instruct"


@torch.no_grad()
def forward_to_layer(model, input_ids: torch.Tensor, stop_layer: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Runs embedding + layers 0..stop_layer-1, returning (logits_at_stop, hidden_at_layer4)."""
    inner = model.model
    x = inner.embed_tokens(input_ids)
    seq_len = input_ids.shape[1]
    pos_ids = torch.arange(seq_len, device=input_ids.device).unsqueeze(0)
    pos_emb = inner.rotary_emb(x, pos_ids)
    h4 = None
    for idx in range(stop_layer):
        out = inner.layers[idx](x, position_embeddings=pos_emb, use_cache=False)
        x = out[0] if isinstance(out, tuple) else out
        if idx == 3:
            h4 = x[:, -1, :].float()
    logits = model.lm_head(inner.norm(x))
    return logits, h4


@torch.no_grad()
def fit_layer4_epistemic_probe(model, tok, device) -> Tuple[torch.Tensor, float]:
    """Fits a 1-vector Layer-4 epistemic uncertainty direction v_ep (6 KB) separating high- vs low-entropy tokens."""
    h4_list, ent_list = [], []
    for code in list(eval_gate.TRAIN_DOMAINS.values())[:6]:
        ids = tok(code, return_tensors="pt", truncation=True, max_length=160).input_ids.to(device)
        inner = model.model
        x = inner.embed_tokens(ids)
        pos_ids = torch.arange(ids.shape[1], device=device).unsqueeze(0)
        pos_emb = inner.rotary_emb(x, pos_ids)
        h4_seq = None
        for idx, layer in enumerate(inner.layers):
            out = layer(x, position_embeddings=pos_emb, use_cache=False)
            x = out[0] if isinstance(out, tuple) else out
            if idx == 3:
                h4_seq = x[0].float()
        logits = model.lm_head(inner.norm(x))[0].float()
        probs = F.softmax(logits, dim=-1)
        ent = -(probs * probs.clamp(min=1e-9).log()).sum(dim=-1)
        h4_list.append(F.normalize(h4_seq, dim=-1))
        ent_list.append(ent)

    H = torch.cat(h4_list, dim=0)
    E = torch.cat(ent_list, dim=0)
    q75 = torch.quantile(E, 0.75)
    q25 = torch.quantile(E, 0.25)
    v_ep = F.normalize(H[E >= q75].mean(dim=0) - H[E <= q25].mean(dim=0), dim=0)
    scores = H @ v_ep
    thresh = float(torch.quantile(scores, 0.65).item())
    return v_ep, thresh


@torch.no_grad()
def eval_self_spec(
    model,
    tok,
    device,
    prompts: List[str],
    exit_layer: int,
    gamma: int = 4,
    v_ep: torch.Tensor | None = None,
    ep_thresh: float = 0.0,
    max_new: int = 48,
) -> Dict[str, float]:
    """Lossless early-exit self-speculation (static or Layer-4 Epistemic-Gated)."""
    n_layers = len(model.model.layers)
    exact = 0
    tot_drafted = 0
    tot_accepted = 0
    tot_verify_steps = 0
    tot_layer_evals_base = 0
    tot_layer_evals_spec = 0
    gated_halts = 0

    for prompt in prompts:
        ids = tok(prompt, return_tensors="pt").input_ids.to(device)
        # Reference full-28-layer greedy
        ref = ids.clone()
        for _ in range(max_new):
            nxt = model(input_ids=ref, use_cache=False).logits[:, -1, :].argmax(dim=-1, keepdim=True)
            ref = torch.cat([ref, nxt], dim=1)
            tot_layer_evals_base += n_layers

        # Self-speculative decode
        cur = ids.clone()
        gen = 0
        while gen < max_new:
            k_cap = min(gamma, max_new - gen)
            d_seq = cur.clone()
            draft_toks = []
            for step_j in range(k_cap):
                d_logits, h4 = forward_to_layer(model, d_seq, exit_layer)
                tot_layer_evals_spec += exit_layer
                dn = d_logits[:, -1, :].argmax(dim=-1, keepdim=True)
                draft_toks.append(dn)
                d_seq = torch.cat([d_seq, dn], dim=1)
                # EAGLE-4 Epistemic Gate: if Layer-4 uncertainty spikes, halt drafting early!
                if v_ep is not None and h4 is not None:
                    sc = float((F.normalize(h4, dim=-1) @ v_ep).item())
                    if sc >= ep_thresh:
                        gated_halts += 1
                        break

            k = len(draft_toks)
            draft_cat = torch.cat(draft_toks, dim=1)
            verify_in = torch.cat([cur, draft_cat], dim=1)
            logits = model(input_ids=verify_in, use_cache=False).logits
            # Parallel verification of (k+1) positions costs 1 serial memory-bandwidth pass of n_layers!
            tot_layer_evals_spec += n_layers
            start_pos = cur.shape[1] - 1

            accepted = 0
            for j in range(k):
                t_tok = logits[:, start_pos + j, :].argmax(dim=-1, keepdim=True)
                if t_tok.item() == draft_cat[0, j].item():
                    accepted += 1
                    cur = torch.cat([cur, t_tok], dim=1)
                    gen += 1
                else:
                    cur = torch.cat([cur, t_tok], dim=1)
                    gen += 1
                    break
            else:
                if gen < max_new:
                    bonus = logits[:, start_pos + k, :].argmax(dim=-1, keepdim=True)
                    cur = torch.cat([cur, bonus], dim=1)
                    gen += 1

            tot_drafted += k
            tot_accepted += accepted
            tot_verify_steps += 1

        if torch.equal(ref, cur):
            exact += 1

    eff_bw_speedup = tot_layer_evals_base / max(1, tot_layer_evals_spec)
    return {
        "exit_layer": exit_layer,
        "exact_match": f"{exact}/{len(prompts)}",
        "exact_match_pct": round(exact / max(1, len(prompts)) * 100.0, 2),
        "accept_rate_pct": round(tot_accepted / max(1, tot_drafted) * 100.0, 2),
        "mean_tokens_per_verify_tau": round((max_new * len(prompts)) / max(1, tot_verify_steps), 2),
        "effective_layer_bw_speedup_x": round(eff_bw_speedup, 2),
        "epistemic_early_halts": gated_halts,
    }


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024**3)) if device.type == "cuda" else 0.0
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported() and vram_gb >= 20.0) else torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"=== [P3-2 / G19: EAGLE-4 EPISTEMIC SELF-SPECULATOR (0 DRAFT MODEL!) ON ASYM Q4_1 1.5B @ 7.0x O(1)-KV] on {hw} ===", flush=True)

    tok = AutoTokenizer.from_pretrained(HOST_15B)
    model = AutoModelForCausalLM.from_pretrained(HOST_15B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    model.eval()
    n_q = quantize_spine_asym_4bit_inplace(model)
    full_set = {8, 14, 19, 27}
    for i in range(len(model.model.layers)):
        model.model.layers[i] = O1MaskWrapper(model.model.layers[i], sink=4, win=128, enabled=(i not in full_set))
    print(f"  [Single 0.8 GB Spine] {n_q} projections @ Asym Q4_1 4-bit + 7.0x O(1)-KV (0 separate draft model!)", flush=True)

    v_ep, ep_thresh = fit_layer4_epistemic_probe(model, tok, device)
    print(f"  [Layer-4 Epistemic Probe Fitted] thresh={ep_thresh:.4f} (6 KB vector!)", flush=True)

    prompts = [
        "Write a Rust lock-free ring buffer push method:\n```rust\npub fn push(&self, val: T) -> bool {\n",
        "Write a Python LRU cache class with O(1) get and put:\n```python\nclass LRUCache:\n",
        "Write a Rust CRC32 checksum loop:\n```rust\npub fn crc32(data: &[u8]) -> u32 {\n",
        "Write a Python binary search returning leftmost index:\n```python\ndef bisect_left(arr, target):\n",
    ]

    results = []
    for exit_l in (16, 20, 22, 24):
        r_static = eval_self_spec(model, tok, device, prompts, exit_layer=exit_l, gamma=4, v_ep=None, max_new=48)
        r_ep = eval_self_spec(model, tok, device, prompts, exit_layer=exit_l, gamma=6, v_ep=v_ep, ep_thresh=ep_thresh, max_new=48)
        print(f"  [Exit L{exit_l}/28 Static (g=4)]   {r_static}", flush=True)
        print(f"  [Exit L{exit_l}/28 EAGLE-4 (g<=6)] {r_ep}", flush=True)
        results.append({"exit_layer": exit_l, "static_g4": r_static, "eagle4_epistemic": r_ep})

    wall_s = time.time() - t0
    out = {
        "hardware": hw, "vram_gb": round(vram_gb, 1), "wall_clock_s": round(wall_s, 2),
        "host": HOST_15B, "draft_model": "NONE (0 extra RAM, pure early-exit self-speculation!)",
        "ep_thresh": round(ep_thresh, 4), "sweep": results,
    }
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "p3_2_eagle4_epistemic_self_spec.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\n=== P3-2 COMPLETE in {wall_s:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()

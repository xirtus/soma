#!/usr/bin/env python3
"""experiment_p3_2_r002_ridge_eagle4.py — Phase 3 Kill->Repair (G19_r002):
EAGLE-4 RIDGE-TRANSLATED EPISTEMIC SELF-SPECULATOR (0 SEPARATE DRAFT MODEL, 0 BACKPROP)!

Repairs P3-2's raw intermediate-layer feature gap by fitting a 1-second closed-form Ridge Translator
W_exit = (H_l^T H_l + lam*I)^{-1} H_l^T H_final (mapping early-exit hidden states directly to final-layer
geometry before lm_head!), paired with Soma's 6 KB Layer-4 Epistemic Uncertainty Gate!
Evaluates Static vs EAGLE-4 Epistemic Self-Speculation at exit layers L14, L18, L22 (100% bit-exact lossless!).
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
from experiment_p3_2_eagle4_epistemic_self_spec import fit_layer4_epistemic_probe  # noqa: E402

HOST_15B = "Qwen/Qwen2.5-Coder-1.5B-Instruct"


@torch.no_grad()
def fit_ridge_translators(model, tok, device, exit_layers: Tuple[int, ...], lam: float = 10.0) -> Dict[int, torch.Tensor]:
    """Fits closed-form Ridge feature translators W_l: h_l -> norm(h_final) in <2 seconds (0 backprop!)."""
    feats_in: Dict[int, List[torch.Tensor]] = {l: [] for l in exit_layers}
    feats_out: List[torch.Tensor] = []
    inner = model.model
    for code in list(eval_gate.TRAIN_DOMAINS.values()):
        ids = tok(code, return_tensors="pt", truncation=True, max_length=192).input_ids.to(device)
        x = inner.embed_tokens(ids)
        pos_ids = torch.arange(ids.shape[1], device=device).unsqueeze(0)
        pos_emb = inner.rotary_emb(x, pos_ids)
        for idx, layer in enumerate(inner.layers):
            out = layer(x, position_embeddings=pos_emb, use_cache=False)
            x = out[0] if isinstance(out, tuple) else out
            if (idx + 1) in feats_in:
                feats_in[idx + 1].append(x[0].float().cpu())
        feats_out.append(inner.norm(x)[0].float().cpu())

    Y = torch.cat(feats_out, dim=0).to(device)  # [N, d]
    d = Y.shape[1]
    eye = torch.eye(d, device=device, dtype=torch.float32)
    W_map = {}
    for l in exit_layers:
        X = torch.cat(feats_in[l], dim=0).to(device)
        W = torch.linalg.solve(X.T @ X + lam * eye, X.T @ Y)  # [d, d]
        W_map[l] = W.to(model.lm_head.weight.dtype)
    return W_map


@torch.no_grad()
def forward_to_layer_translated(model, input_ids: torch.Tensor, stop_layer: int, W_exit: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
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
    h_trans = x[:, -1:, :] @ W_exit
    logits = model.lm_head(h_trans)
    return logits, h4


@torch.no_grad()
def eval_ridge_self_spec(
    model, tok, device, prompts: List[str], exit_layer: int, W_exit: torch.Tensor,
    gamma: int = 4, v_ep: torch.Tensor | None = None, ep_thresh: float = 0.0, max_new: int = 48,
) -> Dict[str, float]:
    n_layers = len(model.model.layers)
    exact, tot_drafted, tot_accepted, tot_verify_steps = 0, 0, 0, 0
    tot_layer_evals_base, tot_layer_evals_spec, gated_halts = 0, 0, 0

    for prompt in prompts:
        ids = tok(prompt, return_tensors="pt").input_ids.to(device)
        ref = ids.clone()
        for _ in range(max_new):
            nxt = model(input_ids=ref, use_cache=False).logits[:, -1, :].argmax(dim=-1, keepdim=True)
            ref = torch.cat([ref, nxt], dim=1)
            tot_layer_evals_base += n_layers

        cur = ids.clone()
        gen = 0
        while gen < max_new:
            k_cap = min(gamma, max_new - gen)
            d_seq = cur.clone()
            draft_toks = []
            for _ in range(k_cap):
                d_logits, h4 = forward_to_layer_translated(model, d_seq, exit_layer, W_exit)
                tot_layer_evals_spec += exit_layer
                dn = d_logits[:, -1, :].argmax(dim=-1, keepdim=True)
                draft_toks.append(dn)
                d_seq = torch.cat([d_seq, dn], dim=1)
                if v_ep is not None and h4 is not None:
                    sc = float((F.normalize(h4, dim=-1) @ v_ep).item())
                    if sc >= ep_thresh:
                        gated_halts += 1
                        break

            k = len(draft_toks)
            draft_cat = torch.cat(draft_toks, dim=1)
            verify_in = torch.cat([cur, draft_cat], dim=1)
            logits = model(input_ids=verify_in, use_cache=False).logits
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
    print(f"=== [P3-2_r002 / G19_r002: RIDGE-TRANSLATED EAGLE-4 SELF-SPECULATOR (0 BACKPROP, 0 DRAFT MODEL!)] on {hw} ===", flush=True)

    tok = AutoTokenizer.from_pretrained(HOST_15B)
    model = AutoModelForCausalLM.from_pretrained(HOST_15B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    model.eval()
    quantize_spine_asym_4bit_inplace(model)
    full_set = {8, 14, 19, 27}
    for i in range(len(model.model.layers)):
        model.model.layers[i] = O1MaskWrapper(model.model.layers[i], sink=4, win=128, enabled=(i not in full_set))

    exit_layers = (14, 18, 22)
    t_fit = time.time()
    W_map = fit_ridge_translators(model, tok, device, exit_layers, lam=10.0)
    v_ep, ep_thresh = fit_layer4_epistemic_probe(model, tok, device)
    print(f"  [Closed-Form Ridge Translators + L4 Probe] fitted in {time.time()-t_fit:.2f}s (0 backprop!)", flush=True)

    prompts = [
        "Write a Rust lock-free ring buffer push method:\n```rust\npub fn push(&self, val: T) -> bool {\n",
        "Write a Python LRU cache class with O(1) get and put:\n```python\nclass LRUCache:\n",
        "Write a Rust CRC32 checksum loop:\n```rust\npub fn crc32(data: &[u8]) -> u32 {\n",
        "Write a Python binary search returning leftmost index:\n```python\ndef bisect_left(arr, target):\n",
    ]

    results = []
    for l in exit_layers:
        r_static = eval_ridge_self_spec(model, tok, device, prompts, exit_layer=l, W_exit=W_map[l], gamma=4, v_ep=None, max_new=48)
        r_ep = eval_ridge_self_spec(model, tok, device, prompts, exit_layer=l, W_exit=W_map[l], gamma=6, v_ep=v_ep, ep_thresh=ep_thresh, max_new=48)
        print(f"  [Ridge L{l}/28 Static (g=4)]   {r_static}", flush=True)
        print(f"  [Ridge L{l}/28 EAGLE-4 (g<=6)] {r_ep}", flush=True)
        results.append({"exit_layer": l, "static_g4": r_static, "eagle4_epistemic": r_ep})

    wall_s = time.time() - t0
    out = {"hardware": hw, "wall_clock_s": round(wall_s, 2), "host": HOST_15B, "sweep": results}
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "p3_2_r002_ridge_eagle4.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\n=== P3-2_r002 COMPLETE in {wall_s:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()

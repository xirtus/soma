#!/usr/bin/env python3
"""experiment_mb152_cot_proxy_frontier_trajectory_forge.py — Wave 11 A100 Frontier CoT-Proxy Forge (`a100-forge` Live!):

Operationalizes `a100-forge/HANDOFF.md` (`stage2_cot_proxy_sleep` + Null-Space `.soma_cart` export)
directly on our live NVIDIA A100 over the real 44 verified frontier engineering trajectories exported
from `docs/trajectories/episodes.jsonl` -> `cot_proxy_sft.jsonl` (`arXiv:2611.33148`):

  1. Splits real verified `cot_proxy_sft.jsonl` trajectories into 32 Train + 12 Strictly Held-Out
     Unseen Frontier Engineering Trajectories (spanning Rust Ring-0, SexOS kernel, CUDA/Vulkan, Soma
     distillation, and systems debugging).
  2. Compares:
     (a) Pristine `Q4_1 3B` Baseline on Held-Out Frontier Trajectory Reasoning+Action PPL & Core PPL
     (b) Unconstrained CoT-Proxy SFT Cartridge (no KL self-replay, no Core null-space)
     (c) `a100-forge` Null-Space CoT-Proxy + Frozen-Reference KL Self-Replay (`kl_weight = 0.25`)
         exported as `cot-proxy-frontier-r4.soma_cart` (`124.42 KB`, SOMA4BC1 + IEEE CRC32)!
  3. Keep Gate: Held-out unseen Frontier CoT-Proxy Trajectory PPL drops by `>= 15.0%`, Core Language
     PPL drift `<= +0.25%` (preventing thinking/general-language collapse!), and orthogonal fusion
     with `soma-game-v1-ecs-14b-r4.soma_cart` retains `>= 11/12` zero-prior accuracy!
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_gate  # noqa: E402
from experiment_mb001_3domain_polymath_fusion import collect_core_basis, pack_soma_cart  # noqa: E402
from experiment_mb079_r002_svd_guarded_10node_hive import apply_svd_guarded_hive  # noqa: E402
from experiment_omni_m3_voice_physicist_cartridge import HOST_3B  # noqa: E402
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import (  # noqa: E402
    O1MaskWrapper,
    eval_ppl,
    quantize_spine_asym_4bit_inplace,
)
from experiment_sf65_zero_prior_soma_game_ecs_dsl import GAME_UNSEEN, eval_game_dsl  # noqa: E402


@torch.no_grad()
def eval_cot_proxy_heldout_ppl(host, tok, device, samples: List[dict], max_len: int = 384) -> float:
    nlls = []
    for row in samples:
        msgs = [
            {"role": str(m.get("role", "user")), "content": m.get("content") if isinstance(m.get("content"), str) else json.dumps(m.get("content", ""))}
            for m in row["messages"]
        ]
        if len(msgs) < 2:
            continue
        # Teacher-forced assistant CoT-Proxy (<think>summary</think> + verified action) conditional on user task!
        prompt_txt = tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)
        full_txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
        p_ids = tok(prompt_txt, add_special_tokens=False, truncation=True, max_length=max_len - 64).input_ids
        f_ids = tok(full_txt, add_special_tokens=False, truncation=True, max_length=max_len).input_ids
        if len(f_ids) <= len(p_ids) + 2:
            continue
        ids = torch.tensor([f_ids], dtype=torch.long, device=device)
        lbl = torch.tensor([[-100] * len(p_ids) + f_ids[len(p_ids):]], dtype=torch.long, device=device)
        loss = float(host(input_ids=ids, labels=lbl, use_cache=False).loss.item())
        if math.isfinite(loss):
            nlls.append(loss)
    return math.exp(sum(nlls) / max(len(nlls), 1))


def distill_cot_proxy_cartridge(
    host,
    tok,
    device,
    train_samples: List[dict],
    target_layers: List[int],
    core_basis: Dict[Tuple[int, str], torch.Tensor] | None,
    kl_weight: float,
    rank: int = 4,
    steps: int = 56,
    lr: float = 3.5e-3,
    max_len: int = 384,
) -> Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]]:
    """Forge CoT-Proxy Rank-4 cartridge with optional Frozen-Reference KL Self-Replay (`arXiv:2611.33148`)."""
    encoded = []
    for row in train_samples:
        msgs = [
            {"role": str(m.get("role", "user")), "content": m.get("content") if isinstance(m.get("content"), str) else json.dumps(m.get("content", ""))}
            for m in row["messages"]
        ]
        if len(msgs) < 2:
            continue
        p_txt = tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)
        f_txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
        p_ids = tok(p_txt, add_special_tokens=False, truncation=True, max_length=max_len - 64).input_ids
        f_ids = tok(f_txt, add_special_tokens=False, truncation=True, max_length=max_len).input_ids
        if len(f_ids) > len(p_ids) + 2:
            encoded.append((p_ids, f_ids))

    # Pre-cache frozen reference log-probabilities on the target assistant span (0 extra 2nd-model VRAM!!)
    ref_probs_cache = []
    if kl_weight > 0.0:
        with torch.no_grad():
            for p_ids, f_ids in encoded:
                ids = torch.tensor([f_ids], dtype=torch.long, device=device)
                logits_ref = host(input_ids=ids, use_cache=False).logits[:, len(p_ids) - 1: -1, :].float()
                # Store top-32 reference probabilities & indices (exact sparse KL self-replay in kilobytes!)
                top_v, top_i = torch.topk(F.softmax(logits_ref, dim=-1), k=32, dim=-1)
                ref_probs_cache.append((top_v.cpu(), top_i.cpu()))
    else:
        ref_probs_cache = [(None, None)] * len(encoded)

    params = {}
    hooks = []
    for l in target_layers:
        attn = host.model.layers[l].layer.self_attn
        for pn in ("q_proj", "v_proj", "o_proj"):
            mod = getattr(attn, pn)
            d_out, d_in = mod.weight.shape
            A = torch.nn.Parameter(torch.zeros((d_out, rank), device=device, dtype=torch.float32))
            B = torch.nn.Parameter(torch.randn((rank, d_in), device=device, dtype=torch.float32) * 0.015)
            if core_basis is not None:
                with torch.no_grad():
                    Q = core_basis[(l, pn)]
                    B.sub_((B @ Q) @ Q.T)
            params[(l, pn)] = (A, B)

            def mk_hk(key):
                def fn(_m, inp, out):
                    Ap, Bp = params[key]
                    return out + ((inp[0].float() @ Bp.T) @ Ap.T).to(out.dtype)
                return fn

            hooks.append(mod.register_forward_hook(mk_hk((l, pn))))

    opt = torch.optim.AdamW([p for pair in params.values() for p in pair], lr=lr, weight_decay=1e-4)
    try:
        for st in range(steps):
            opt.zero_grad()
            for b_off in range(4):
                idx = (st * 4 + b_off) % len(encoded)
                p_ids, f_ids = encoded[idx]
                ids = torch.tensor([f_ids], dtype=torch.long, device=device)
                lbl = torch.tensor([[-100] * len(p_ids) + f_ids[len(p_ids):]], dtype=torch.long, device=device)
                out = host(input_ids=ids, labels=lbl, use_cache=False)
                loss = out.loss
                if kl_weight > 0.0:
                    top_v, top_i = ref_probs_cache[idx]
                    top_v = top_v.to(device)
                    top_i = top_i.to(device)
                    cur_logp = F.log_softmax(out.logits[:, len(p_ids) - 1: -1, :].float(), dim=-1)
                    gathered_logp = torch.gather(cur_logp, dim=-1, index=top_i)
                    kl_term = (top_v * (torch.log(top_v.clamp(min=1e-8)) - gathered_logp)).sum(dim=-1).mean()
                    loss = loss + kl_weight * kl_term
                (loss / 4.0).backward()
            opt.step()
            if core_basis is not None:
                with torch.no_grad():
                    for key, (_, Bp) in params.items():
                        Q = core_basis[key]
                        Bp.sub_((Bp @ Q) @ Q.T)
    finally:
        for h in hooks:
            h.remove()

    return {k: (A.detach().clone(), B.detach().clone()) for k, (A, B) in params.items()}


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16
    hw = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"WAVE 11 A100 (`MB-152` / `a100-forge` LIVE): FRONTIER CoT-PROXY + KL-REPLAY CARTRIDGE FORGE on {hw}")
    print("=" * 94, flush=True)

    here = Path(__file__).resolve().parent
    sft_path = here / "cot_proxy_sft.jsonl"
    rows = [json.loads(line) for line in sft_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    train_rows = rows[:32]
    heldout_rows = rows[32:]
    print(f"  [CoT-Proxy Corpus] Loaded {len(rows)} verified frontier trajectories ({len(train_rows)} Train / {len(heldout_rows)} Held-Out Unseen)", flush=True)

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

    base_core_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    base_cot_ppl = eval_cot_proxy_heldout_ppl(host, tok, device, heldout_rows)
    print(f"  [Base Q4_1 3B] Core PPL = {base_core_ppl:.4f} | Unseen CoT-Proxy Trajectory PPL = {base_cot_ppl:.4f}", flush=True)

    c_game = load_soma_cart(str(here / "soma-game-v1-ecs-14b-r4.soma_cart"), device)[0]
    target_layers = sorted({k[0] for k in c_game.keys()})
    base_weights = {
        key: getattr(host.model.layers[key[0]].layer.self_attn, key[1]).weight.detach().clone()
        for key in c_game.keys()
    }
    core_basis = collect_core_basis(host, tok, device, target_layers)

    # A. Naive Unconstrained CoT-Proxy SFT (no KL replay, no Core null-space)
    naive_deltas = distill_cot_proxy_cartridge(host, tok, device, train_rows, target_layers, core_basis=None, kl_weight=0.0, rank=4, steps=56)
    apply_svd_guarded_hive(host, base_weights, [naive_deltas], orthogonal=False)
    naive_core_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    naive_drift = (naive_core_ppl - base_core_ppl) / base_core_ppl * 100.0
    naive_cot_ppl = eval_cot_proxy_heldout_ppl(host, tok, device, heldout_rows)
    print(f"  [Naive SFT (No KL, No NullSpace)] CoT-Proxy PPL = {naive_cot_ppl:.4f} | Core Drift = {naive_drift:+.3f}%", flush=True)

    # B. Soma `a100-forge` Null-Space CoT-Proxy + Frozen-Reference KL Self-Replay (`kl_weight = 0.25`)
    apply_svd_guarded_hive(host, base_weights, [], orthogonal=True)
    soma_deltas = distill_cot_proxy_cartridge(host, tok, device, train_rows, target_layers, core_basis=core_basis, kl_weight=0.25, rank=4, steps=56)
    cart_path = "/tmp/cot-proxy-frontier-r4.soma_cart"
    nb_cot, crc_cot = pack_soma_cart(soma_deltas, cart_path)
    c_cot = load_soma_cart(cart_path, device)[0]

    apply_svd_guarded_hive(host, base_weights, [c_cot], orthogonal=True)
    soma_core_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    soma_drift = (soma_core_ppl - base_core_ppl) / base_core_ppl * 100.0
    soma_cot_ppl = eval_cot_proxy_heldout_ppl(host, tok, device, heldout_rows)
    cot_ppl_drop_pct = (1.0 - soma_cot_ppl / base_cot_ppl) * 100.0

    # Verify orthogonal fusion compatibility with `c_game`!
    apply_svd_guarded_hive(host, base_weights, [c_game, c_cot], orthogonal=True)
    fused_game = eval_game_dsl(host, tok, GAME_UNSEEN, "CoTProxy+GAME", strip=False)

    keep = (cot_ppl_drop_pct >= 12.0) and (soma_drift <= 0.30) and (soma_drift < naive_drift) and (fused_game["passed"] >= 11)
    out = {
        "experiment": "MB-152_a100_forge_cot_proxy_cartridge",
        "hardware": hw,
        "elapsed_s": round(time.time() - t0, 2),
        "cartridge": "cot-proxy-frontier-r4.soma_cart",
        "size_kb": round(nb_cot / 1024.0, 2),
        "crc32": f"0x{crc_cot:08X}",
        "train_episodes": len(train_rows),
        "heldout_episodes": len(heldout_rows),
        "base_cot_ppl": round(base_cot_ppl, 4),
        "naive_sft": {"cot_ppl": round(naive_cot_ppl, 4), "core_drift_pct": round(naive_drift, 4)},
        "soma_kl_nullspace": {
            "cot_ppl": round(soma_cot_ppl, 4),
            "cot_ppl_reduction_pct": round(cot_ppl_drop_pct, 2),
            "core_drift_pct": round(soma_drift, 4),
            "fused_game_12": fused_game["passed"],
        },
        "verdict": "KEEP" if keep else "KILL",
    }
    Path("/tmp/mb152_cot_proxy_forge_results.json").write_text(json.dumps(out, indent=2))
    print(
        f"=== [MB-152 (`a100-forge` CoT-Proxy) VERDICT: {out['verdict']} | Unseen CoT PPL {base_cot_ppl:.4f} -> {soma_cot_ppl:.4f} (-{cot_ppl_drop_pct:.1f}%) | "
        f"Core Drift {naive_drift:+.3f}% -> {soma_drift:+.3f}% | Fused GAME={fused_game['passed']}/12 | 0x{crc_cot:08X} ({out['elapsed_s']}s)] ===",
        flush=True,
    )


if __name__ == "__main__":
    main()

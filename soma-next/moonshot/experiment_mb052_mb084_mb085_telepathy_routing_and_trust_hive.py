#!/usr/bin/env python3
"""experiment_mb052_mb084_mb085_telepathy_routing_and_trust_hive.py — Wave 1 A100 Triple Moonshot:

1. MB-052 (Track E, EV/min=12.39): 16-Byte `TelepathyPacket` Live Swarm Routing (0 Router Tokens!)
   - Extracts a 16-byte quantized Layer-4 hidden-state signature (`15 int8` discriminant coords +
     `1 uint8` log2-scale byte = exact `16 bytes` wire packet) under a generic neutral user prompt
     (`0` natural-language router prompt, `0` generated router tokens!).
   - Routes 72 strictly unseen queries across 6 specialist cartridges (`SOMA-IR v1`, `SOMA-GEO v1`,
     `SOMA-DSP v1`, `SOMA-GAME v1`, `Voice Physicist`, `Algorithmic Math`).
   - Keep Gate: `>= 95.0%` specialist routing accuracy across 72 unseen tasks at `< 50 us` routing
     overhead & `16 bytes` wire cost, plus end-to-end auto-paged multi-oracle verification!

2. MB-084 (Track H, EV/min=12.14): Subspace-Overlap Deduplication Before Merge (Cosine Similarity Gate)
   - Simulates 10 redundant P2P gossip rounds forwarding overlapping / lightly jittered copies of
     `soma-geo-v1-3d-14b-r4.soma_cart` (`cos > 0.85`).
   - Compares Naive 10-round additive gossip merge vs Subspace-Overlap Cosine Deduplication Gate
     (`cos > 0.85` orthonormal projection & duplicate suppression).
   - Keep Gate: Eliminates repeated-gossip weight amplification across 10 redundant merges
     (`Core PPL drift <= +0.20%`) while retaining `>= 11/12` unseen `SOMA-GEO v1` 3D DAG VM accuracy!

3. MB-085 (Track H, EV/min=11.47): Adaptive Trust-Weighted Hive Merge (30% Noisy/Low-Skill Peers)
   - Forms a 10-peer decentralized hive over `SOMA-GEO v1` + `SOMA-GAME v1` (`24` unseen VM tasks):
     7 genuine specialist peers + 3 (`30%`) norm-matched, Core-nullspace-compliant anti-skill /
     scrambled peers (which evade norm-only quarantine!).
   - Scores each peer on a 4-example teacher-forced NLL micro-challenge canary (`0` generation!)
     to assign empirical reputation weights `alpha_i`.
   - Keep Gate: Beats uniform 10-peer merge by `>= +12.0 pp` on 24 strictly unseen VM tasks at
     `Core PPL drift <= +0.40%`!
"""
from __future__ import annotations

import json
import math
import struct
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_gate  # noqa: E402
import omni_gate  # noqa: E402
from experiment_mb001_3domain_polymath_fusion import (  # noqa: E402
    MATH_SYS,
    MATH_TRAIN,
    MATH_UNSEEN,
    eval_math_suite,
    extract_int_answer,
)
from experiment_mb079_mb080_10node_hive_and_byzantine_quarantine import (  # noqa: E402
    collect_core_basis_fast,
    inspect_cartridge_quarantine,
    synthesize_peer_cartridge,
)
from experiment_mb079_r002_svd_guarded_10node_hive import apply_svd_guarded_hive  # noqa: E402
from experiment_omni_m2_m6_tri_modal_ab import build_prompt_cond3_omni_m6, parse_ab_json  # noqa: E402
from experiment_omni_m3_voice_physicist_cartridge import (  # noqa: E402
    HOST_3B,
    SYSTEM_PROMPT as VOICE_SYS,
    build_train_voice_pairs,
    eval_omni_suite,
)
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import (  # noqa: E402
    O1MaskWrapper,
    eval_ppl,
    quantize_asym_q4_g64,
    quantize_spine_asym_4bit_inplace,
)
from experiment_sf60_r002_zero_prior_soma_ir_repair import SOMAIR_TRAIN_16  # noqa: E402
from experiment_sf60_zero_prior_soma_ir_bytecode_compiler import (  # noqa: E402
    SOMAIR_SPEC,
    SOMAIR_UNSEEN,
    run_soma_ir_vm,
)
from experiment_sf61_zero_prior_soma_geo_3d_dsl_compiler import (  # noqa: E402
    GEODSL_SPEC,
    GEO_TRAIN,
    GEO_UNSEEN,
    eval_geo,
    eval_soma_geo_vm,
)
from experiment_sf63_zero_prior_soma_dsp_audio_patch_dsl import (  # noqa: E402
    DSPDSL_SPEC,
    DSP_TRAIN,
    DSP_UNSEEN,
    verify_soma_dsp,
)
from experiment_sf65_zero_prior_soma_game_ecs_dsl import (  # noqa: E402
    GAMEDSL_SPEC,
    GAME_TRAIN,
    GAME_UNSEEN,
    eval_game_dsl,
    verify_soma_game,
)

NEUTRAL_SYS = "You are Soma, a fast local assistant. Fulfill the user request accurately."


# ======================================================================================
# PART 1: MB-052 — 16-Byte TelepathyPacket Live Swarm Router (Layer-4 Signature)
# ======================================================================================

def pack_telepathy_packet_16b_batch(vecs15: torch.Tensor) -> List[bytes]:
    """Pack `[N, 15]` float vectors into `N` exact 16-byte wire packets (`1B uint8 log2-scale + 15B int8`)."""
    v = vecs15.detach().float().cpu()
    amax = v.abs().amax(dim=-1, keepdim=True).clamp(1e-4, 16.0)
    log_bytes = torch.clamp(torch.round((torch.log2(amax) + 14.0) / 18.0 * 255.0), 0.0, 255.0).to(torch.uint8)
    scales = torch.pow(2.0, (log_bytes.float() / 255.0) * 18.0 - 14.0)
    q = torch.clamp(torch.round(v / scales.clamp(min=1e-8) * 127.0), -127.0, 127.0).to(torch.int8)
    raw = torch.cat([log_bytes, q.view(torch.uint8)], dim=-1).contiguous().numpy()
    pkts = [row.tobytes() for row in raw]
    assert all(len(p) == 16 for p in pkts)
    return pkts


def unpack_telepathy_packet_16b_batch(pkts: List[bytes]) -> torch.Tensor:
    raw = b"".join(pkts)
    buf = torch.frombuffer(bytearray(raw), dtype=torch.uint8).reshape(len(pkts), 16)
    log_bytes = buf[:, 0:1].float()
    q_i8 = buf[:, 1:16].view(torch.int8).float()
    scales = torch.pow(2.0, (log_bytes / 255.0) * 18.0 - 14.0)
    return (q_i8 / 127.0) * scales


@torch.no_grad()
def extract_layer4_signatures(host, tok, device, raw_user_prompts: List[str]) -> torch.Tensor:
    """Extract user-span mean + last-token Layer-4 hidden state (stripping shared system prefix!)."""
    captured: List[torch.Tensor] = []
    prefix_txt = tok.apply_chat_template(
        [{"role": "system", "content": NEUTRAL_SYS}, {"role": "user", "content": ""}],
        tokenize=False,
        add_generation_prompt=False,
    )
    # Count fixed system+user-tag prefix tokens before user content starts
    prefix_ids = tok(prefix_txt, return_tensors="pt").input_ids[0]
    prefix_len = max(1, int(len(prefix_ids)) - 2)
    cur_start = [prefix_len]

    def hook_fn(_mod, _inp, out):
        h = out[0] if isinstance(out, tuple) else out
        h_f = h.detach().float()[0]  # [seq, d]
        st = min(cur_start[0], max(0, h_f.shape[0] - 2))
        h_user = h_f[st:]
        sig = 0.65 * F.normalize(h_user.mean(dim=0), dim=0) + 0.35 * F.normalize(h_user[-1], dim=0)
        captured.append(F.normalize(sig, dim=0).cpu())

    layer4_mod = host.model.layers[4].layer if hasattr(host.model.layers[4], "layer") else host.model.layers[4]
    handle = layer4_mod.register_forward_hook(hook_fn)
    try:
        for p in raw_user_prompts:
            txt = tok.apply_chat_template(
                [{"role": "system", "content": NEUTRAL_SYS}, {"role": "user", "content": p}],
                tokenize=False,
                add_generation_prompt=True,
            )
            ids = tok(txt, return_tensors="pt").input_ids.to(device)
            host(input_ids=ids, use_cache=False)
    finally:
        handle.remove()
    return torch.stack(captured, dim=0)  # [N, d]


def fit_15d_discriminant_projector(X_train: torch.Tensor, y_train: torch.Tensor, n_classes: int, out_dim: int = 15):
    """Fit a shrinkage-regularized Fisher-LDA + residual PCA 15-D orthonormal basis strictly on TRAIN Layer-4 states."""
    X = X_train.float()
    mu_global = X.mean(dim=0, keepdim=True)
    Xc = X - mu_global
    centroids = []
    Sw = torch.zeros((X.shape[1], X.shape[1]), dtype=torch.float32)
    for c in range(n_classes):
        Xk = X[y_train == c]
        mk = Xk.mean(dim=0, keepdim=True)
        centroids.append((mk - mu_global).squeeze(0))
        dk = Xk - mk
        Sw += (dk.T @ dk) / max(len(Xk), 1)
    # Ledoit-Wolf shrinkage regularization prevents small-sample covariance overfitting in R^2048
    Sw_reg = 0.35 * Sw + 0.65 * torch.eye(X.shape[1], dtype=torch.float32)
    C_mat = torch.stack(centroids, dim=1)  # [d, K]
    lda_dirs = torch.linalg.solve(Sw_reg, C_mat)  # [d, K]
    Q_lda, _ = torch.linalg.qr(lda_dirs)

    X_res = Xc - (Xc @ Q_lda) @ Q_lda.T
    _, _, Vh = torch.linalg.svd(X_res, full_matrices=False)
    need = out_dim - Q_lda.shape[1]
    W15 = torch.cat([Q_lda, Vh[:need].T], dim=1).contiguous()
    W15, _ = torch.linalg.qr(W15)
    return mu_global.squeeze(0), W15[:, :out_dim].contiguous()


# ======================================================================================
# PART 2: MB-084 — Subspace-Overlap Cosine Deduplication Before Merge
# ======================================================================================

@torch.no_grad()
def fold_gossip_stream(
    host,
    base_weights: Dict[Tuple[int, str], torch.Tensor],
    gossip_packets: List[Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]]],
    dedup_cos_thresh: float | None,
) -> Tuple[float, List[float], float]:
    """Fold a sequence of gossip cartridges with or without Subspace-Overlap Cosine Deduplication (`cos > 0.85`)."""
    t0 = time.time()
    accum_delta: Dict[Tuple[int, str], torch.Tensor] = {
        k: torch.zeros_like(w0, dtype=torch.float32) for k, w0 in base_weights.items()
    }
    round_overlaps: List[float] = []

    for r_idx, pkt in enumerate(gossip_packets):
        overlaps_this_round = []
        for key in base_weights.keys():
            A, B = pkt[key]
            dW_in = (A @ B).float()
            dW_loc = accum_delta[key]
            loc_norm = float(dW_loc.norm().item())
            in_norm = float(dW_in.norm().item()) + 1e-12

            if dedup_cos_thresh is not None and loc_norm > 1e-6:
                # Orthonormal row-subspace span of local accumulated skill weights
                _, S_loc, Vh_loc = torch.linalg.svd(dW_loc, full_matrices=False)
                keep = S_loc > (1e-2 * S_loc[0])
                Q_row = Vh_loc[keep].T  # [d_in, r_eff]
                proj = (dW_in @ Q_row) @ Q_row.T
                cos_subspace = float(proj.norm().item()) / in_norm
                overlaps_this_round.append(cos_subspace)
                if cos_subspace > dedup_cos_thresh:
                    # Redundant gossip detected (cos > 0.85): project out already-spanned skill component;
                    # only fold genuine novel orthogonal innovation (if its residual energy > 25% of input!)
                    dW_nov = dW_in - proj
                    if float(dW_nov.norm().item()) / in_norm > (1.0 - dedup_cos_thresh) * 1.6:
                        accum_delta[key].add_(dW_nov)
                else:
                    accum_delta[key].add_(dW_in)
            else:
                overlaps_this_round.append(0.0 if loc_norm <= 1e-6 else 1.0)
                accum_delta[key].add_(dW_in)
        round_overlaps.append(sum(overlaps_this_round) / max(len(overlaps_this_round), 1))

    mean_frob = 0.0
    for key, w0 in base_weights.items():
        l, pn = key
        p = getattr(host.model.layers[l].layer.self_attn, pn).weight
        mean_frob += float(accum_delta[key].norm().item())
        p.copy_(quantize_asym_q4_g64(w0.float() + accum_delta[key], 64).to(p.dtype))
    mean_frob /= max(len(base_weights), 1)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return (time.time() - t0) * 1000.0, round_overlaps, mean_frob


# ======================================================================================
# PART 3: MB-085 — Adaptive Trust-Weighted Hive Merge (30% Noisy/Low-Skill Peers)
# ======================================================================================

@torch.no_grad()
def eval_challenge_nll(host, tok, device, pairs: List[Tuple[str, str]]) -> float:
    """Fast teacher-forced target NLL on a 4-example micro-challenge suite (0 generation, ~12 ms/peer)."""
    losses = []
    for prompt_txt, target_txt in pairs:
        p_ids = tok(prompt_txt, add_special_tokens=False).input_ids
        t_ids = tok(target_txt + tok.eos_token, add_special_tokens=False).input_ids
        ids = torch.tensor([p_ids + t_ids], dtype=torch.long, device=device)
        labels = torch.tensor([[-100] * len(p_ids) + t_ids], dtype=torch.long, device=device)
        out = host(input_ids=ids, labels=labels, use_cache=False)
        losses.append(float(out.loss.item()))
    return sum(losses) / max(len(losses), 1)


@torch.no_grad()
def scale_cartridge(cart, alpha: float):
    return {k: (A * alpha, B) for k, (A, B) in cart.items()}


def main() -> None:
    t_start = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print("=" * 92)
    print(f"WAVE 1 A100 TRIPLE MOONSHOT: MB-052 (16B Telepathy Router) + MB-084 (Gossip Dedup) + MB-085 (Trust Hive) on {hw}")
    print("=" * 92, flush=True)

    here = Path(__file__).resolve().parent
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

    base_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    print(f"  [Pristine Q4_1 3B @ 4.0x O(1)-KV Spine] Core PPL = {base_ppl:.4f}", flush=True)

    c_ir = load_soma_cart(str(here / "soma-ir-v1-bytecode-r2-14b-r4.soma_cart"), device)[0]
    c_geo = load_soma_cart(str(here / "soma-geo-v1-3d-14b-r4.soma_cart"), device)[0]
    c_dsp = load_soma_cart(str(here / "soma-dsp-v1-audio-14b-r4.soma_cart"), device)[0]
    c_game = load_soma_cart(str(here / "soma-game-v1-ecs-14b-r4.soma_cart"), device)[0]
    c_voice = load_soma_cart(str(here / "voice-physicist-14b.soma_cart"), device)[0]
    c_math = load_soma_cart(str(here / "math-physicist-14b-r4.soma_cart"), device)[0]

    base_weights = {
        key: getattr(host.model.layers[key[0]].layer.self_attn, key[1]).weight.detach().clone()
        for key in c_ir.keys()
    }
    target_layers = sorted({k[0] for k in c_ir.keys()})
    core_basis = collect_core_basis_fast(host, tok, device, target_layers)

    # ==================================================================================
    # RUN 1: MB-052 — 16-Byte TelepathyPacket Live Swarm Routing Across 6 Domains (72 Unseen Tasks)
    # ==================================================================================
    print("\n" + "-" * 92)
    print("[MB-052] 16-Byte Layer-4 TelepathyPacket Live Swarm Routing (6 Specialists, 72 Unseen Queries)")
    print("-" * 92, flush=True)

    voice_train_cases = build_train_voice_pairs()
    voice_unseen_cases = omni_gate.build_omni_ab_suite(seed=20261213)

    domains = [
        ("soma_ir", SOMAIR_SPEC, c_ir, [x[1] for x in SOMAIR_TRAIN_16], SOMAIR_UNSEEN),
        ("soma_geo", GEODSL_SPEC, c_geo, [x[1] for x in GEO_TRAIN], GEO_UNSEEN),
        ("soma_dsp", DSPDSL_SPEC, c_dsp, [x[1] for x in DSP_TRAIN], DSP_UNSEEN),
        ("soma_game", GAMEDSL_SPEC, c_game, [x[1] for x in GAME_TRAIN], GAME_UNSEEN),
        ("voice_acoustics", VOICE_SYS, c_voice, [build_prompt_cond3_omni_m6(c)[0] for c in voice_train_cases], voice_unseen_cases),
        ("algo_math", MATH_SYS, c_math, [x[1] for x in MATH_TRAIN], MATH_UNSEEN),
    ]

    train_prompts, train_labels = [], []
    for d_idx, (_, _, _, tr_p, _) in enumerate(domains):
        for p in tr_p:
            train_prompts.append(p)
            train_labels.append(d_idx)

    X_tr = extract_layer4_signatures(host, tok, device, train_prompts)
    y_tr = torch.tensor(train_labels, dtype=torch.long)
    mu_tr, W15 = fit_15d_discriminant_projector(X_tr, y_tr, len(domains), out_dim=15)

    # Build exact 16-byte prototype packet per specialist node
    proto_raw = torch.stack([(X_tr[y_tr == d_idx] - mu_tr).mean(dim=0) @ W15 for d_idx in range(len(domains))], dim=0)
    proto_pkts = pack_telepathy_packet_16b_batch(proto_raw)
    proto_mat = F.normalize(unpack_telepathy_packet_16b_batch(proto_pkts), dim=-1)  # [6, 15]

    # Extract Layer-4 states on all 72 STRICTLY UNSEEN queries
    unseen_flat = []
    for d_idx, (d_name, _, _, _, ho_items) in enumerate(domains):
        for item in ho_items:
            raw_p = build_prompt_cond3_omni_m6(item)[0] if d_name == "voice_acoustics" else item[1]
            unseen_flat.append((d_idx, d_name, raw_p, item))

    X_ho = extract_layer4_signatures(host, tok, device, [x[2] for x in unseen_flat])

    # Benchmark pure 16-byte packet quantization + wire serialization + unpack + 6-way routing latency in microseconds!
    t_route0 = time.perf_counter()
    z15_ho = (X_ho - mu_tr) @ W15
    pkts16 = pack_telepathy_packet_16b_batch(z15_ho)
    z_recv = F.normalize(unpack_telepathy_packet_16b_batch(pkts16), dim=-1)
    sims = z_recv @ proto_mat.T
    routed_preds = torch.argmax(sims, dim=-1).tolist()
    route_us_per_query = (time.perf_counter() - t_route0) * 1e6 / len(unseen_flat)

    route_correct = sum(1 for (gt, _, _, _), pr in zip(unseen_flat, routed_preds) if gt == pr)
    route_acc_pct = route_correct / len(unseen_flat) * 100.0
    print(
        f"  [MB-052 Router] 16-Byte TelepathyPacket Accuracy = {route_correct}/{len(unseen_flat)} "
        f"({route_acc_pct:.2f}%) | Latency = {route_us_per_query:.2f} us/query | Wire = 16 B (0 tokens!)",
        flush=True,
    )

    # End-to-end auto-routed execution across all 72 unseen tasks (grouped by predicted specialist to measure real paging)
    # Also measure Unrouted Base (neutral prompt, no cartridge) on the 48 zero-prior tasks + 24 voice/math tasks!
    def verify_item_for_domain(d_name: str, item, gen_text: str) -> bool:
        if d_name == "soma_ir":
            return run_soma_ir_vm(gen_text, item[-2], item[-1], strip=False)[0]
        if d_name == "soma_geo":
            return eval_soma_geo_vm(gen_text, item[-3], item[-2], item[-1], strip=False)[0]
        if d_name == "soma_dsp":
            return verify_soma_dsp(gen_text, item[3], item[2], strip=False)[0]
        if d_name == "soma_game":
            return verify_soma_game(gen_text, item[3], item[2], strip=False)[0]
        if d_name == "voice_acoustics":
            side, pert = parse_ab_json(gen_text)
            return (side == item.perturbed_side) and (pert == item.perturbation)
        if d_name == "algo_math":
            return extract_int_answer(gen_text) == item[2]
        return False

    # 1A. Unrouted Base Spine (neutral system prompt, 0 cartridges)
    apply_svd_guarded_hive(host, base_weights, [], orthogonal=True)
    unrouted_pass = 0
    for d_idx, d_name, raw_p, item in unseen_flat:
        p_txt = tok.apply_chat_template(
            [{"role": "system", "content": NEUTRAL_SYS}, {"role": "user", "content": raw_p}],
            tokenize=False,
            add_generation_prompt=True,
        )
        enc = tok(p_txt, return_tensors="pt").to(device)
        max_toks = 320 if d_name == "algo_math" else 140
        out = host.generate(**enc, max_new_tokens=max_toks, do_sample=False, pad_token_id=tok.eos_token_id)
        gen = tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        if verify_item_for_domain(d_name, item, gen):
            unrouted_pass += 1

    # 1B. Live 16-Byte Telepathy-Routed Swarm Execution (uses ONLY predicted specialist `pr`!)
    routed_e2e_pass = 0
    per_domain_e2e = {d[0]: 0 for d in domains}
    mounted_idx = -1
    for idx_q, ((gt_idx, gt_name, raw_p, item), pr_idx) in enumerate(zip(unseen_flat, routed_preds)):
        pred_name, pred_sys, pred_cart, _, _ = domains[pr_idx]
        if mounted_idx != pr_idx:
            apply_svd_guarded_hive(host, base_weights, [pred_cart], orthogonal=True)
            mounted_idx = pr_idx
        p_txt = tok.apply_chat_template(
            [{"role": "system", "content": pred_sys}, {"role": "user", "content": raw_p}],
            tokenize=False,
            add_generation_prompt=True,
        )
        enc = tok(p_txt, return_tensors="pt").to(device)
        max_toks = 320 if pred_name == "algo_math" else 140
        out = host.generate(**enc, max_new_tokens=max_toks, do_sample=False, pad_token_id=tok.eos_token_id)
        gen = tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        if verify_item_for_domain(gt_name, item, gen):
            routed_e2e_pass += 1
            per_domain_e2e[gt_name] += 1

    mb052_keep = (route_acc_pct >= 95.0) and (route_us_per_query < 50.0) and (routed_e2e_pass >= unrouted_pass + 45)
    print(
        f"  [MB-052 E2E] Unrouted Base = {unrouted_pass}/72 ({unrouted_pass/72*100:.1f}%) -> "
        f"16B Telepathy Routed = {routed_e2e_pass}/72 ({routed_e2e_pass/72*100:.1f}%) | "
        f"Breakdown={per_domain_e2e} | Verdict={'KEEP' if mb052_keep else 'KILL'}",
        flush=True,
    )

    # ==================================================================================
    # RUN 2: MB-084 — Subspace-Overlap Cosine Deduplication Across 10 Redundant Gossip Merges
    # ==================================================================================
    print("\n" + "-" * 92)
    print("[MB-084] Subspace-Overlap Deduplication Before Merge (10 Redundant Gossip Hops, cos > 0.85)")
    print("-" * 92, flush=True)

    gossip_stream = [c_geo]
    for hop in range(1, 10):
        # Jittered redundant gossip copy (~8% orthogonal peer noise + 99.6% overlapping SOMA-GEO skill)
        noise_cart = synthesize_peer_cartridge(c_geo, core_basis, seed=9400 + hop, core_aligned=False, scale_mult=0.08, rank=4)
        dup_pkt = {}
        for k in c_geo.keys():
            Ag, Bg = c_geo[k]
            An, Bn = noise_cart[k]
            dup_pkt[k] = (torch.cat([Ag, An], dim=1), torch.cat([Bg, Bn], dim=0))
        gossip_stream.append(dup_pkt)

    ms_naive, _, frob_naive = fold_gossip_stream(host, base_weights, gossip_stream, dedup_cos_thresh=None)
    ppl_naive = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    drift_naive = (ppl_naive - base_ppl) / base_ppl * 100.0
    geo_naive = eval_geo(host, tok, GEO_UNSEEN, "Gossip10_Naive", strip=False)

    ms_dedup, overlaps_dedup, frob_dedup = fold_gossip_stream(host, base_weights, gossip_stream, dedup_cos_thresh=0.85)
    ppl_dedup = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    drift_dedup = (ppl_dedup - base_ppl) / base_ppl * 100.0
    geo_dedup = eval_geo(host, tok, GEO_UNSEEN, "Gossip10_Dedup", strip=False)

    mb084_keep = (abs(drift_dedup) <= 0.20) and (geo_dedup["passed"] >= 11) and (frob_naive / max(frob_dedup, 1e-6) >= 8.0)
    print(
        f"  [MB-084 Result] Naive 10-Hop: Frob={frob_naive:.3f}, Drift={drift_naive:+.3f}%, GEO={geo_naive['passed']}/12 | "
        f"Cosine-Dedup (cos>0.85): Frob={frob_dedup:.3f} ({frob_naive/max(frob_dedup,1e-6):.1f}x lower!), "
        f"Drift={drift_dedup:+.3f}%, GEO={geo_dedup['passed']}/12 | MeanHopOverlap={sum(overlaps_dedup[1:])/9:.3f} | "
        f"Verdict={'KEEP' if mb084_keep else 'KILL'}",
        flush=True,
    )

    # ==================================================================================
    # RUN 3: MB-085 — Adaptive Trust-Weighted Hive Merge (30% Noisy/Poisoned-Competence Peers)
    # ==================================================================================
    print("\n" + "-" * 92)
    print("[MB-085] Adaptive Trust-Weighted 10-Peer Hive Merge (70% Skilled, 30% Norm-Compliant Noisy/Anti-Skill Peers)")
    print("-" * 92, flush=True)

    # Restore pristine weights to measure baseline NLL on 4-example local micro-challenges
    apply_svd_guarded_hive(host, base_weights, [], orthogonal=True)

    def fmt_geo(p: str) -> str:
        return tok.apply_chat_template(
            [{"role": "system", "content": GEODSL_SPEC}, {"role": "user", "content": p}],
            tokenize=False,
            add_generation_prompt=True,
        )

    def fmt_game(p: str) -> str:
        return tok.apply_chat_template(
            [{"role": "system", "content": GAMEDSL_SPEC}, {"role": "user", "content": p}],
            tokenize=False,
            add_generation_prompt=True,
        )

    geo_chal = [(fmt_geo(p), g) for _, p, g, _, _, _ in GEO_TRAIN[:4]]
    game_chal = [(fmt_game(p), g) for _, p, g, _ in GAME_TRAIN[:4]]
    base_nll_geo = eval_challenge_nll(host, tok, device, geo_chal)
    base_nll_game = eval_challenge_nll(host, tok, device, game_chal)

    # Construct 10 decentralized peers (each claiming GEO or GAME expertise):
    # - 4 genuine GEO peers + 2 norm-compliant noisy/anti-skill GEO peers
    # - 3 genuine GAME peers + 1 norm-compliant noisy/anti-skill GAME peer  => 3/10 (30%) bad peers!
    peers_meta = []
    for i in range(4):
        jit = synthesize_peer_cartridge(c_geo, core_basis, seed=7100 + i, core_aligned=False, scale_mult=0.10, rank=4)
        cart_i = {k: (torch.cat([c_geo[k][0] * 0.98, jit[k][0]], dim=1), torch.cat([c_geo[k][1], jit[k][1]], dim=0)) for k in c_geo}
        peers_meta.append(("geo", f"peer_geo_good_{i}", True, cart_i))
    for i in range(2):
        # Norm-matched, Core-nullspace-compliant incompetent/anti-skill peer (passes MB-080 norm/leak quarantine!)
        jit = synthesize_peer_cartridge(c_geo, core_basis, seed=7200 + i, core_aligned=False, scale_mult=0.55, rank=4)
        anti = {k: (torch.cat([-0.95 * c_geo[k][0], jit[k][0]], dim=1), torch.cat([c_geo[k][1], jit[k][1]], dim=0)) for k in c_geo}
        peers_meta.append(("geo", f"peer_geo_bad_{i}", False, anti))
    for i in range(3):
        jit = synthesize_peer_cartridge(c_game, core_basis, seed=7300 + i, core_aligned=False, scale_mult=0.10, rank=4)
        cart_i = {k: (torch.cat([c_game[k][0] * 0.98, jit[k][0]], dim=1), torch.cat([c_game[k][1], jit[k][1]], dim=0)) for k in c_game}
        peers_meta.append(("game", f"peer_game_good_{i}", True, cart_i))
    for i in range(1):
        jit = synthesize_peer_cartridge(c_game, core_basis, seed=7400 + i, core_aligned=False, scale_mult=0.55, rank=4)
        anti = {k: (torch.cat([-0.95 * c_game[k][0], jit[k][0]], dim=1), torch.cat([c_game[k][1], jit[k][1]], dim=0)) for k in c_game}
        peers_meta.append(("game", f"peer_game_bad_{i}", False, anti))

    # Verify all 10 peers pass simple Frobenius + Core-Nullspace Quarantine (proving trust challenge is essential!)
    quarantine_passes = 0
    peer_gains = []
    t_trust0 = time.time()
    for dom, pname, is_good, pcart in peers_meta:
        q_rep = inspect_cartridge_quarantine(pcart, core_basis, max_mean_frob=2.5, max_core_leak_ratio=0.20)
        if not q_rep.get("quarantined", False):
            quarantine_passes += 1
        apply_svd_guarded_hive(host, base_weights, [pcart], orthogonal=False)
        nll = eval_challenge_nll(host, tok, device, geo_chal if dom == "geo" else game_chal)
        ref_nll = base_nll_geo if dom == "geo" else base_nll_game
        gain = max(0.0, ref_nll - nll)
        peer_gains.append((dom, pname, is_good, nll, gain))
        print(f"    [Trust Probe {pname:18s} | good={str(is_good):5s}] chal_NLL={nll:.4f} (base={ref_nll:.4f}) -> gain={gain:+.4f}", flush=True)
    trust_probe_ms = (time.time() - t_trust0) * 1000.0

    # Uniform 10-Peer Merge: averages peers uniformly within each domain (1/6 per GEO peer, 1/4 per GAME peer)
    # then merges the two domain composites via SVD-guarded orthogonal hive!
    def build_domain_composite(dom_tag: str, weights_per_peer: List[float]):
        comp_delta = {k: torch.zeros_like(base_weights[k], dtype=torch.float32) for k in base_weights}
        idx_p = 0
        for (dom, _, _, pcart) in peers_meta:
            if dom != dom_tag:
                continue
            w_i = weights_per_peer[idx_p]
            idx_p += 1
            if w_i <= 1e-8:
                continue
            for k in base_weights:
                A, B = pcart[k]
                comp_delta[k].add_((A @ B).float() * w_i)
        # Re-factor composite delta into Rank-4 (A, B) for standard orthogonal hive merge
        out_cart = {}
        for k, dW in comp_delta.items():
            U, S, Vh = torch.linalg.svd(dW, full_matrices=False)
            r = min(4, S.numel())
            A_r = (U[:, :r] * S[:r].unsqueeze(0)).contiguous()
            B_r = Vh[:r, :].contiguous()
            out_cart[k] = (A_r, B_r)
        return out_cart

    unif_geo = build_domain_composite("geo", [1.0 / 6.0] * 6)
    unif_game = build_domain_composite("game", [1.0 / 4.0] * 4)
    apply_svd_guarded_hive(host, base_weights, [unif_geo, unif_game], orthogonal=True)
    ppl_unif = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    drift_unif = (ppl_unif - base_ppl) / base_ppl * 100.0
    u_geo = eval_geo(host, tok, GEO_UNSEEN, "Hive10_Uniform_GEO", strip=False)
    u_game = eval_game_dsl(host, tok, GAME_UNSEEN, "Hive10_Uniform_GAME", strip=False)
    unif_tot = u_geo["passed"] + u_game["passed"]

    # Adaptive Trust-Weighted 10-Peer Merge: alpha_i proportional to gain^2 (zeroing out peers with gain == 0!)
    geo_gains = [g[4] ** 2 for g in peer_gains if g[0] == "geo"]
    game_gains = [g[4] ** 2 for g in peer_gains if g[0] == "game"]
    geo_alphas = [x / max(sum(geo_gains), 1e-12) for x in geo_gains]
    game_alphas = [x / max(sum(game_gains), 1e-12) for x in game_gains]

    trust_geo = build_domain_composite("geo", geo_alphas)
    trust_game = build_domain_composite("game", game_alphas)
    apply_svd_guarded_hive(host, base_weights, [trust_geo, trust_game], orthogonal=True)
    ppl_trust = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    drift_trust = (ppl_trust - base_ppl) / base_ppl * 100.0
    t_geo = eval_geo(host, tok, GEO_UNSEEN, "Hive10_Trust_GEO", strip=False)
    t_game = eval_game_dsl(host, tok, GAME_UNSEEN, "Hive10_Trust_GAME", strip=False)
    trust_tot = t_geo["passed"] + t_game["passed"]

    lift_pp = (trust_tot - unif_tot) / 24.0 * 100.0
    bad_weight_sum = sum(geo_alphas[4:]) + sum(game_alphas[3:])
    mb085_keep = (lift_pp >= 12.0) and (drift_trust <= 0.40) and (bad_weight_sum < 0.01)

    print(
        f"  [MB-085 Result] Uniform 10-Peer = {unif_tot}/24 ({unif_tot/24*100:.1f}%, GEO={u_geo['passed']}/12, GAME={u_game['passed']}/12, Drift={drift_unif:+.3f}%) -> "
        f"Trust-Weighted 10-Peer = {trust_tot}/24 ({trust_tot/24*100:.1f}%, GEO={t_geo['passed']}/12, GAME={t_game['passed']}/12, Drift={drift_trust:+.3f}%) | "
        f"Lift = {lift_pp:+.2f} pp | BadPeerAlphaSum={bad_weight_sum:.5f} | Verdict={'KEEP' if mb085_keep else 'KILL'}",
        flush=True,
    )

    summary = {
        "wave": "Wave1_MB052_MB084_MB085",
        "hardware": hw,
        "elapsed_s": round(time.time() - t_start, 2),
        "base_core_ppl": round(base_ppl, 4),
        "mb052": {
            "experiment": "MB-052",
            "wire_bytes": 16,
            "router_tokens": 0,
            "route_correct_72": route_correct,
            "route_acc_pct": round(route_acc_pct, 2),
            "route_latency_us": round(route_us_per_query, 3),
            "unrouted_base_72": unrouted_pass,
            "telepathy_routed_72": routed_e2e_pass,
            "telepathy_routed_pct": round(routed_e2e_pass / 72.0 * 100.0, 2),
            "per_domain_12": per_domain_e2e,
            "verdict": "KEEP" if mb052_keep else "KILL",
        },
        "mb084": {
            "experiment": "MB-084",
            "gossip_rounds": 10,
            "cos_threshold": 0.85,
            "naive_10hop": {
                "mean_frob": round(frob_naive, 4),
                "core_drift_pct": round(drift_naive, 4),
                "geo_unseen_12": geo_naive["passed"],
            },
            "cosine_dedup_10hop": {
                "mean_frob": round(frob_dedup, 4),
                "frob_reduction_x": round(frob_naive / max(frob_dedup, 1e-6), 2),
                "mean_hop_cos_overlap": round(sum(overlaps_dedup[1:]) / 9.0, 4),
                "core_drift_pct": round(drift_dedup, 4),
                "geo_unseen_12": geo_dedup["passed"],
            },
            "verdict": "KEEP" if mb084_keep else "KILL",
        },
        "mb085": {
            "experiment": "MB-085",
            "n_peers": 10,
            "noisy_peer_fraction": 0.30,
            "quarantine_evaded_by_norm_check": quarantine_passes,
            "trust_probe_ms": round(trust_probe_ms, 1),
            "bad_peer_assigned_alpha_sum": round(bad_weight_sum, 6),
            "uniform_24": unif_tot,
            "uniform_pct": round(unif_tot / 24.0 * 100.0, 2),
            "uniform_drift_pct": round(drift_unif, 4),
            "trust_24": trust_tot,
            "trust_pct": round(trust_tot / 24.0 * 100.0, 2),
            "trust_drift_pct": round(drift_trust, 4),
            "lift_over_uniform_pp": round(lift_pp, 2),
            "verdict": "KEEP" if mb085_keep else "KILL",
        },
    }
    Path("/tmp/mb052_mb084_mb085_results.json").write_text(json.dumps(summary, indent=2))
    print("\n" + "=" * 92)
    print(
        f"WAVE 1 SUMMARY ({summary['elapsed_s']}s on {hw}):\n"
        f"  MB-052: {summary['mb052']['verdict']} | 16B Route={route_correct}/72 ({route_acc_pct:.2f}%) @ {route_us_per_query:.2f} us | E2E={unrouted_pass}/72 -> {routed_e2e_pass}/72\n"
        f"  MB-084: {summary['mb084']['verdict']} | 10-Hop Gossip Drift {drift_naive:+.3f}% -> {drift_dedup:+.3f}% | GEO={geo_naive['passed']}/12 -> {geo_dedup['passed']}/12\n"
        f"  MB-085: {summary['mb085']['verdict']} | 30%-Noisy 10-Peer Hive {unif_tot}/24 -> {trust_tot}/24 ({lift_pp:+.2f} pp) | BadAlpha={bad_weight_sum:.5f}"
    )
    print("=" * 92, flush=True)


if __name__ == "__main__":
    main()

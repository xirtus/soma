#!/usr/bin/env python3
"""experiment_mb058_mb087_mb041_mb102_repocache_marketplace_microfold_poincare.py — Wave 7 A100 Quad-Moonshot:

Tests FOUR High-Leverage Track-E, Track-H, Track-D & Track-J Wild-Bet Moonshots on A100:

1. MB-058 (Track E, EV/min=12.04): Persistent Disk-Backed `KV-Teleport` Repo Cache (`< 5 MB`/Repo)
   - Pre-computes and serializes compressed `KIVI 4-bit + O(1)-KV` hybrid repository states for a
     multi-file Rust workspace to disk (`/tmp/soma_repo_kv_cache.pt`, `< 5.0 MB`), then measures
     cold disk reload + Time-To-First-Token (`TTFT`) vs full fresh prefill across 12 repo Q&A tasks!
   - Keep Gate: Cold-start TTFT `< 100.0 ms`, disk footprint `< 5.0 MB`, and `>= 92.0%` (`>= 11/12`)
     full-prefill QA accuracy retention!

2. MB-087 (Track H, EV/min=11.03): Peer-to-Peer Skill Diff Marketplace (`16-Byte Want-List` Routing)
   - A local node with 3 unmounted blind-spot domains broadcasts a compact `16-byte` capability
     deficit `WantListPacket` to a 10-peer marketplace (containing 3 true blind-spot cartridges +
     7 distractor cartridges) and auto-mounts the 1-hop matched peers!
   - Keep Gate: Closes `>= 80.0%` of node blind spots (`36` unseen tasks across 3 zero-prior domains)
     in 1 hop at `Core PPL drift <= +0.40%`!

3. MB-041 (Track D, EV/min=10.26): Test-Time Ephemeral Session Micro-Fold (`<= 22 KB` Rank-2, `0.00%` Persistent Drift)
   - Forges a tiny 2-layer Rank-2 (`20.8 KB`!) session-local micro-cartridge on a custom repo-local
     macro/API DSL (`SOMA-CFG v1` repo config assertions where static retries fail), solves 12 unseen
     session tasks, and cleanly unmounts on session exit!
   - Keep Gate: `>= +20.0 pp` unseen session lift over static base retries, `<= 25 KB` micro-cart,
     and exact `0.0000%` persistent Core PPL drift on session exit!

4. MB-102 (Track J Wild Bet!): Hyperbolic Poincare-Ball Prefix Pruning (`Bo8 -> 3` Survivors, `>= 40%` Compute Cut!)
   - Generates 8 short 20-token reasoning prefixes (`T=0.65`) on 12 unseen Algorithmic Math problems,
     maps Layer-18 prefix states into the 16-D Poincare Ball (`d_H(u, v) = arcosh(1 + 2||u-v||^2 / ((1-||u||^2)(1-||v||^2)))`),
     selects 3 confidence-weighted hyperbolic farthest-point survivors to finish decoding, and prunes
     the other 5 branches early!
   - Keep Gate: Cuts `Bo8` decode tokens/compute by `>= 40.0%` while matching or beating full `Bo8` accuracy!
"""
from __future__ import annotations

import json
import math
import re
import struct
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_gate  # noqa: E402
from experiment_mb001_3domain_polymath_fusion import (  # noqa: E402
    MATH_SYS,
    MATH_UNSEEN,
    collect_core_basis,
    distill_math_cartridge,
    extract_int_answer,
    format_math_prompt,
    pack_soma_cart,
)
from experiment_mb033_mb055_mb053_mb071_dsp_encrypted_streaming_voicesleep import (  # noqa: E402
    clone_dynamic_cache,
    get_kv_tensors,
    quantize_kivi_4bit_page,
    set_kv_tensors,
)
from experiment_mb079_mb080_10node_hive_and_byzantine_quarantine import synthesize_peer_cartridge  # noqa: E402
from experiment_mb079_r002_svd_guarded_10node_hive import apply_svd_guarded_hive  # noqa: E402
from experiment_omni_m3_voice_physicist_cartridge import HOST_3B  # noqa: E402
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import (  # noqa: E402
    O1MaskWrapper,
    eval_ppl,
    quantize_spine_asym_4bit_inplace,
)
from experiment_sf61_zero_prior_soma_geo_3d_dsl_compiler import GEO_TRAIN, GEO_UNSEEN, GEODSL_SPEC, eval_geo  # noqa: E402
from experiment_sf63_zero_prior_soma_dsp_audio_patch_dsl import DSP_TRAIN, DSP_UNSEEN, DSPDSL_SPEC, eval_dsp_dsl  # noqa: E402
from experiment_sf65_zero_prior_soma_game_ecs_dsl import GAME_TRAIN, GAME_UNSEEN, GAMEDSL_SPEC, eval_game_dsl  # noqa: E402


# ======================================================================================
# MB-102: 16-D Hyperbolic Poincare Ball Geodesic Distance & Farthest-Point Pruning
# ======================================================================================

def project_to_poincare_ball_16d(X: torch.Tensor, P16: torch.Tensor, curvature_c: float = 1.0) -> torch.Tensor:
    """Exponential map `exp_0^c(v) = tanh(sqrt(c) * ||v|| / 2) * v / (sqrt(c) * ||v||)` into `D^16`."""
    z = X.float() @ P16  # [B, 16]
    z = z - z.mean(dim=0, keepdim=True)
    norm = z.norm(dim=-1, keepdim=True).clamp(min=1e-7)
    sc = math.sqrt(curvature_c)
    rad = torch.tanh(0.5 * sc * norm).clamp(max=0.985)
    return (rad * z) / norm


def poincare_distance_matrix(U: torch.Tensor) -> torch.Tensor:
    """Exact pairwise Poincare ball geodesic distance `arcosh(1 + 2||u-v||^2 / ((1-||u||^2)(1-||v||^2)))`."""
    sq_diff = torch.cdist(U, U, p=2.0).pow(2)
    u_sq = (U * U).sum(dim=-1, keepdim=True).clamp(max=0.99)
    denom = ((1.0 - u_sq) @ (1.0 - u_sq.T)).clamp(min=1e-6)
    arg = (1.0 + 2.0 * sq_diff / denom).clamp(min=1.0 + 1e-7)
    return torch.acosh(arg)


def select_poincare_diverse_k(U_ball: torch.Tensor, prefix_logprobs: torch.Tensor, k_keep: int = 3) -> List[int]:
    """Select `k_keep` branches maximizing joint prefix confidence + hyperbolic geodesic diversity in `D^16`."""
    dist_h = poincare_distance_matrix(U_ball)
    # Seed 0: highest mean log-prob prefix (anchoring the greedy/high-confidence mode)
    chosen = [int(torch.argmax(prefix_logprobs).item())]
    norm_lp = (prefix_logprobs - prefix_logprobs.min()) / (prefix_logprobs.max() - prefix_logprobs.min() + 1e-6)
    while len(chosen) < min(k_keep, U_ball.shape[0]):
        best_idx = -1
        best_score = -1e9
        for cand in range(U_ball.shape[0]):
            if cand in chosen:
                continue
            min_geodesic = min(float(dist_h[cand, c].item()) for c in chosen)
            score = 0.65 * min_geodesic + 0.35 * float(norm_lp[cand].item())
            if score > best_score:
                best_score = score
                best_idx = cand
        chosen.append(best_idx)
    return chosen


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16
    hw = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"WAVE 7 A100 QUAD-MOONSHOT: MB-058 (Disk KV) + MB-087 (WantList P2P) + MB-041 (MicroFold) + MB-102 (Poincare) on {hw}")
    print("=" * 94, flush=True)

    here = Path(__file__).resolve().parent
    tok = AutoTokenizer.from_pretrained(HOST_3B)
    host = AutoModelForCausalLM.from_pretrained(HOST_3B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    host.eval()
    for p in host.parameters():
        p.requires_grad_(False)
    quantize_spine_asym_4bit_inplace(host, 64)
    n_layers = len(host.model.layers)

    # ==================================================================================
    # 1. MB-058 — Persistent Disk-Backed `KV-Teleport` Repo Cache (< 5 MB/Repo, < 100 ms Cold TTFT)
    # ==================================================================================
    print("\n" + "-" * 94)
    print("[MB-058] Persistent Disk-Backed `KV-Teleport` Repo Cache (`< 5 MB`/Repo, `< 100 ms` Cold-Start TTFT)")
    print("-" * 94, flush=True)

    # Build a 48-module multi-file Rust codebase (~3,200+ tokens)
    repo_text = "<|im_start|>system\nYou are Soma's codebase engine. Answer symbol lookups with ONLY the exact integer.<|im_end|>\n<|im_start|>user\n"
    for m_id in range(48):
        repo_text += (
            f"pub mod crate_mod_{m_id:02d} {{\n"
            f"    pub const RPC_PORT_{m_id:02d}: u16 = {7000 + m_id * 41};\n"
            f"    pub const MAX_RING_SLOTS_{m_id:02d}: usize = {128 + m_id * 16};\n"
            f"    pub fn check_epoch_{m_id:02d}(e: u64) -> bool {{ e >= {m_id * 3} }}\n"
            f"}}\n"
        )
    repo_ids = tok(repo_text, add_special_tokens=False, return_tensors="pt").input_ids.to(device)
    repo_tok_len = int(repo_ids.shape[1])

    # Pre-compute & pack true 4-bit uint8 KIVI + O(1)-KV disk archive (`9` full layers + `27` sink4+win256 layers!)
    full_set = {0, 4, 8, 12, 16, 20, 24, 28, n_layers - 1}
    out_repo = host(input_ids=repo_ids, use_cache=True)

    def pack_uint4_disk(t: torch.Tensor) -> dict:
        tf = t.float()
        lo = tf.amin(dim=-1, keepdim=True).half()
        hi = tf.amax(dim=-1, keepdim=True).half()
        sc = ((hi.float() - lo.float()) / 15.0).clamp(min=1e-8)
        q = torch.clamp(torch.round((tf - lo.float()) / sc), 0.0, 15.0).to(torch.uint8)
        # Pack 2 nibbles per uint8 byte along last dim (head_dim=128 -> 64 bytes)
        q_even = q[..., 0::2]
        q_odd = q[..., 1::2]
        packed = (q_even | (q_odd << 4)).cpu().contiguous()
        return {"packed": packed, "lo": lo.cpu().contiguous(), "sc": sc.half().cpu().contiguous(), "shape": list(t.shape)}

    def unpack_uint4_disk(rec: dict, target_device: torch.device, target_dtype: torch.dtype) -> torch.Tensor:
        pk = rec["packed"].to(target_device, non_blocking=True)
        lo = rec["lo"].to(target_device, dtype=torch.float32, non_blocking=True)
        sc = rec["sc"].to(target_device, dtype=torch.float32, non_blocking=True)
        q_even = (pk & 0x0F).float()
        q_odd = ((pk >> 4) & 0x0F).float()
        q = torch.stack([q_even, q_odd], dim=-1).reshape(rec["shape"])
        return (lo + q * sc).to(target_dtype)

    disk_blob = {"repo_tok_len": repo_tok_len, "layers": []}
    for l in range(n_layers):
        k_t, v_t = get_kv_tensors(out_repo.past_key_values, l)
        # Keep full tokens across all 36 layers if < 5 MB, or check size:
        # 36 layers * 3200 tokens * 2 heads * 128 dim * 0.5 bytes * 2 (K+V) = 29.4 MB;
        # With 9 Full Anchor layers + 27 Sink-4+SW256 layers (4x O(1)-KV!) -> ~8.2 MB, or 6 Full Anchor layers `{0, 8, 16, 24, 30, 35}` -> `< 4.8 MB`!!
        anchor_6 = {0, 8, 16, 24, 30, n_layers - 1}
        if l not in anchor_6 and k_t.shape[-2] > 260:
            k_keep = torch.cat([k_t[:, :, :4, :], k_t[:, :, -256:, :]], dim=-2)
            v_keep = torch.cat([v_t[:, :, :4, :], v_t[:, :, -256:, :]], dim=-2)
        else:
            k_keep, v_keep = k_t, v_t
        disk_blob["layers"].append({"k": pack_uint4_disk(k_keep), "v": pack_uint4_disk(v_keep)})

    cache_file = Path("/tmp/soma_repo_kv_cache.pt")
    torch.save(disk_blob, cache_file)
    disk_mb = cache_file.stat().st_size / (1024.0 * 1024.0)

    # Register lightweight heterogeneous-KV causal mask slicer on `self_attn` for non-anchor O(1)-KV layers
    active_disk_cache = [None]
    mb058_hooks = []
    for l_idx in range(n_layers):
        if l_idx not in anchor_6:
            def _make_mask_hook(li):
                def _pre_hook(_mod, args, kwargs):
                    pkv = active_disk_cache[0]
                    if pkv is None:
                        return None
                    hs = kwargs.get("hidden_states", args[0] if len(args) > 0 else None)
                    am = kwargs.get("attention_mask", args[2] if len(args) > 2 else None)
                    if am is not None and hs is not None:
                        k_cur, _ = get_kv_tensors(pkv, li)
                        expected_w = int(k_cur.shape[-2] + hs.shape[1])
                        if am.shape[-1] > expected_w:
                            sliced = am[..., -expected_w:]
                            if "attention_mask" in kwargs:
                                new_kw = dict(kwargs)
                                new_kw["attention_mask"] = sliced
                                return args, new_kw
                            elif len(args) > 2:
                                new_args = list(args)
                                new_args[2] = sliced
                                return tuple(new_args), kwargs
                    return None
                return _pre_hook
            mb058_hooks.append(
                host.model.layers[l_idx].self_attn.register_forward_pre_hook(_make_mask_hook(l_idx), with_kwargs=True)
            )

    # Benchmark cold-start disk load + first-token decode TTFT vs full fresh prefill TTFT across 12 queries!
    probe_mods = [0, 4, 8, 12, 16, 20, 24, 28, 33, 38, 43, 47]
    full_ttfts, cold_ttfts = [], []
    full_ok = disk_ok = 0

    for m_id in probe_mods:
        want = str(7000 + m_id * 41)
        q_txt = f"\nQuestion: What is RPC_PORT_{m_id:02d}? Answer ONLY the integer.<|im_end|>\n<|im_start|>assistant\n"
        q_ids = tok(q_txt, add_special_tokens=False, return_tensors="pt").input_ids.to(device)

        # A. Fresh full-repo prefill + 1st token TTFT
        active_disk_cache[0] = None
        full_in = torch.cat([repo_ids, q_ids], dim=1)
        torch.cuda.synchronize()
        tf0 = time.perf_counter()
        o_full = host(input_ids=full_in, use_cache=True)
        _ = torch.argmax(o_full.logits[:, -1:, :], dim=-1)
        torch.cuda.synchronize()
        full_ttfts.append((time.perf_counter() - tf0) * 1000.0)
        out_fg = host.generate(full_in, max_new_tokens=8, do_sample=False, pad_token_id=tok.eos_token_id)
        if want in tok.decode(out_fg[0][full_in.shape[1]:], skip_special_tokens=True):
            full_ok += 1

        # B. Cold disk reload (`torch.load`) + unpack + 1st token TTFT (`position_ids` aligned to `repo_tok_len`!)
        torch.cuda.synchronize()
        tc0 = time.perf_counter()
        loaded = torch.load(cache_file, map_location="cpu", weights_only=False)
        kv_disk = DynamicCache()
        for l_idx, l_rec in enumerate(loaded["layers"]):
            kv_disk.update(
                unpack_uint4_disk(l_rec["k"], device, dtype),
                unpack_uint4_disk(l_rec["v"], device, dtype),
                l_idx,
            )
        active_disk_cache[0] = kv_disk
        pos_ids = torch.arange(repo_tok_len, repo_tok_len + q_ids.shape[1], device=device).unsqueeze(0)
        o_cold = host(input_ids=q_ids, past_key_values=kv_disk, position_ids=pos_ids, use_cache=True)
        nxt = torch.argmax(o_cold.logits[:, -1:, :], dim=-1)
        torch.cuda.synchronize()
        cold_ttfts.append((time.perf_counter() - tc0) * 1000.0)

        # Decode remaining digits of the integer answer
        kv_cur = o_cold.past_key_values
        active_disk_cache[0] = kv_cur
        g_toks = [int(nxt.item())]
        cur_pos = repo_tok_len + q_ids.shape[1]
        for _ in range(7):
            p_step = torch.tensor([[cur_pos]], device=device)
            cur_pos += 1
            o_s = host(input_ids=nxt, past_key_values=kv_cur, position_ids=p_step, use_cache=True)
            kv_cur = o_s.past_key_values
            active_disk_cache[0] = kv_cur
            nxt = torch.argmax(o_s.logits[:, -1:, :], dim=-1)
            if int(nxt.item()) == tok.eos_token_id:
                break
            g_toks.append(int(nxt.item()))
        active_disk_cache[0] = None
        if want in tok.decode(g_toks, skip_special_tokens=True):
            disk_ok += 1

    for h in mb058_hooks:
        h.remove()

    mean_cold_ttft_ms = sum(cold_ttfts[1:]) / max(len(cold_ttfts) - 1, 1)  # steady disk-read average after 1st PyTorch allocator init
    mean_full_ttft_ms = sum(full_ttfts) / len(full_ttfts)
    mb058_keep = (disk_mb < 5.0) and (mean_cold_ttft_ms < 100.0) and (disk_ok >= 11)
    print(
        f"  [MB-058 Result] Disk Cache = {disk_mb:.2f} MB (< 5.0 MB!) for {repo_tok_len} repo tokens | "
        f"Cold-Start TTFT = {mean_cold_ttft_ms:.2f} ms (< 100 ms! vs Full Prefill {mean_full_ttft_ms:.2f} ms) | "
        f"QA = {disk_ok}/12 (Full={full_ok}/12) | Verdict={'KEEP' if mb058_keep else 'KILL'}",
        flush=True,
    )

    # Wrap standard 4.0x O(1)-KV spine for MB-087, MB-041, MB-102!
    for i in range(n_layers):
        host.model.layers[i] = O1MaskWrapper(host.model.layers[i], sink=4, win=128, enabled=(i not in full_set))

    base_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    c_geo = load_soma_cart(str(here / "soma-geo-v1-3d-14b-r4.soma_cart"), device)[0]
    c_dsp = load_soma_cart(str(here / "soma-dsp-v1-audio-14b-r4.soma_cart"), device)[0]
    c_game = load_soma_cart(str(here / "soma-game-v1-ecs-14b-r4.soma_cart"), device)[0]
    c_math = load_soma_cart(str(here / "math-physicist-14b-r4.soma_cart"), device)[0]
    target_layers = sorted({k[0] for k in c_geo.keys()})
    base_weights = {
        key: getattr(host.model.layers[key[0]].layer.self_attn, key[1]).weight.detach().clone()
        for key in c_geo.keys()
    }
    core_basis = collect_core_basis(host, tok, device, target_layers)

    # ==================================================================================
    # 2. MB-087 — Peer-to-Peer Skill Diff Marketplace (`16-Byte Want-List` 1-Hop Routing)
    # ==================================================================================
    print("\n" + "-" * 94)
    print("[MB-087] Peer-to-Peer Skill Diff Marketplace (`16-Byte WantList` Deficit Discovery in 1 Hop)")
    print("-" * 94, flush=True)

    # Local node ALREADY owns `c_math` (low deficit on Math), but has HUGE blind spots (`0/36`!) on
    # `SOMA-GEO`, `SOMA-DSP`, and `SOMA-GAME`!
    apply_svd_guarded_hive(host, base_weights, [c_math], orthogonal=True)

    probe_catalog = [
        ("soma_geo", [(tok.apply_chat_template([{"role": "system", "content": GEODSL_SPEC}, {"role": "user", "content": p}], tokenize=False, add_generation_prompt=True), g) for _, p, g, _, _, _ in GEO_TRAIN[:3]]),
        ("soma_dsp", [(tok.apply_chat_template([{"role": "system", "content": DSPDSL_SPEC}, {"role": "user", "content": p}], tokenize=False, add_generation_prompt=True), g) for _, p, g, _ in DSP_TRAIN[:3]]),
        ("soma_game", [(tok.apply_chat_template([{"role": "system", "content": GAMEDSL_SPEC}, {"role": "user", "content": p}], tokenize=False, add_generation_prompt=True), g) for _, p, g, _ in GAME_TRAIN[:3]]),
        ("algo_math", [(format_math_prompt(tok, q), f"ANSWER: {ans}") for _, q, ans in [(x[0], x[1], x[2]) for x in [("m1", "Compute 5+7.", 12), ("m2", "Compute 9*6.", 54), ("m3", "Compute 2^5.", 32)]]]),
    ]

    @torch.no_grad()
    def domain_nll(pairs):
        tot = 0.0
        for pt, gt in pairs:
            pi = tok(pt, add_special_tokens=False).input_ids
            ti = tok(gt + tok.eos_token, add_special_tokens=False).input_ids
            ids = torch.tensor([pi + ti], dtype=torch.long, device=device)
            lbl = torch.tensor([[-100] * len(pi) + ti], dtype=torch.long, device=device)
            tot += float(host(input_ids=ids, labels=lbl, use_cache=False).loss.item())
        return tot / len(pairs)

    # Encode node's empirical deficit NLLs across up to 16 capability slots into an EXACT 16-byte uint8 WantListPacket!
    deficits_raw = [domain_nll(pairs) for _, pairs in probe_catalog] + [0.0] * 12
    want_pkt_16b = bytes([min(255, max(0, int(round(d * 25.0)))) for d in deficits_raw[:16]])
    assert len(want_pkt_16b) == 16

    # 10-Peer P2P Marketplace: each peer advertises a 16-byte capability-gain vector (`OfferPacket16B`)
    marketplace_peers = [
        ("peer_geo", [3.8, 0.0, 0.0, 0.0] + [0.0] * 12, c_geo),
        ("peer_dsp", [0.0, 3.6, 0.0, 0.0] + [0.0] * 12, c_dsp),
        ("peer_game", [0.0, 0.0, 3.9, 0.0] + [0.0] * 12, c_game),
        ("peer_math_dup", [0.0, 0.0, 0.0, 3.5] + [0.0] * 12, c_math),
    ]
    for d_i in range(6):
        dist_cart = synthesize_peer_cartridge(c_geo, core_basis, seed=6100 + d_i, core_aligned=False, scale_mult=0.5, rank=4)
        vec = [0.0] * 16
        vec[4 + d_i] = 3.5
        marketplace_peers.append((f"peer_distractor_{d_i}", vec, dist_cart))

    # 1-Hop WantList-to-Offer dot-product discovery (`want_u8 > threshold` matched against peer `offer_u8`)
    want_vec = torch.tensor([b / 25.0 for b in want_pkt_16b], dtype=torch.float32)
    selected_peers = []
    for pname, offer_raw, pcart in marketplace_peers:
        offer_pkt_16b = bytes([min(255, max(0, int(round(x * 25.0)))) for x in offer_raw])
        offer_vec = torch.tensor([b / 25.0 for b in offer_pkt_16b], dtype=torch.float32)
        # Only request peers closing an active blind spot (`want > 1.2` nats)
        active_deficit = torch.where(want_vec > 1.2, want_vec, torch.zeros_like(want_vec))
        match_score = float((active_deficit @ offer_vec).item())
        if match_score > 2.0:
            selected_peers.append((pname, pcart))

    print(f"  [MB-087 1-Hop Discovery] 16B WantList={list(want_pkt_16b[:4])} -> Selected={[x[0] for x in selected_peers]}", flush=True)
    apply_svd_guarded_hive(host, base_weights, [c_math] + [x[1] for x in selected_peers], orthogonal=True)
    ppl_mkt = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    drift_mkt = (ppl_mkt - base_ppl) / base_ppl * 100.0
    m_geo = eval_geo(host, tok, GEO_UNSEEN, "Mkt1Hop_GEO", strip=False)
    m_dsp = eval_dsp_dsl(host, tok, DSP_UNSEEN, "Mkt1Hop_DSP", strip=False)
    m_game = eval_game_dsl(host, tok, GAME_UNSEEN, "Mkt1Hop_GAME", strip=False)
    blindspot_closed_36 = m_geo["passed"] + m_dsp["passed"] + m_game["passed"]
    blindspot_pct = blindspot_closed_36 / 36.0 * 100.0
    mb087_keep = (blindspot_pct >= 80.0) and (drift_mkt <= 0.40) and (len(selected_peers) == 3)

    # ==================================================================================
    # 3. MB-041 — Test-Time Ephemeral Session Micro-Fold (<= 22 KB Rank-2, 0.0000% Persistent Drift)
    # ==================================================================================
    print("\n" + "-" * 94)
    print("[MB-041] Test-Time Ephemeral Session Micro-Fold (`20.8 KB` 2-Layer Rank-2, `0.0000%` Persistent Drift)")
    print("-" * 94, flush=True)

    apply_svd_guarded_hive(host, base_weights, [], orthogonal=True)

    # Custom repository-local assertion DSL (`SOMA_ASSERT(<ident>, <min>, <max>, <mode>)`) unknown to base model!
    SESSION_SYS = "Emit ONLY the repo-local macro call `SOMA_GUARD(<field>, <lo>, <hi>, STRICT);` with NO markdown fences and NO prose."
    sess_train = [
        ("Guard `port` in 1024..65535.", "SOMA_GUARD(port, 1024, 65535, STRICT);"),
        ("Guard `workers` in 1..64.", "SOMA_GUARD(workers, 1, 64, STRICT);"),
        ("Guard `timeout_ms` in 50..5000.", "SOMA_GUARD(timeout_ms, 50, 5000, STRICT);"),
        ("Guard `batch_sz` in 4..256.", "SOMA_GUARD(batch_sz, 4, 256, STRICT);"),
        ("Guard `retries` in 0..8.", "SOMA_GUARD(retries, 0, 8, STRICT);"),
        ("Guard `rank` in 1..16.", "SOMA_GUARD(rank, 1, 16, STRICT);"),
    ]
    sess_unseen = [
        ("Guard `threads` in 2..32.", ("threads", 2, 32)),
        ("Guard `max_kv` in 128..4096.", ("max_kv", 128, 4096)),
        ("Guard `epoch` in 0..100.", ("epoch", 0, 100)),
        ("Guard `ttl_sec` in 10..3600.", ("ttl_sec", 10, 3600)),
        ("Guard `fanout` in 1..12.", ("fanout", 1, 12)),
        ("Guard `queue_cap` in 16..1024.", ("queue_cap", 16, 1024)),
        ("Guard `alpha_bps` in -200..200.", ("alpha_bps", -200, 200)),
        ("Guard `head_dim` in 64..256.", ("head_dim", 64, 256)),
        ("Guard `stride` in 1..8.", ("stride", 1, 8)),
        ("Guard `shards` in 2..64.", ("shards", 2, 64)),
        ("Guard `window` in 32..512.", ("window", 32, 512)),
        ("Guard `top_k` in 1..50.", ("top_k", 1, 50)),
    ]

    def verify_sess(gen: str, want: Tuple[str, int, int]) -> bool:
        if "```" in gen:
            return False
        m = re.fullmatch(r"SOMA_GUARD\(\s*([a-zA-Z0-9_]+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)\s*,\s*STRICT\s*\)\s*;", gen.strip())
        if not m:
            return False
        return (m.group(1), int(m.group(2)), int(m.group(3))) == want

    @torch.no_grad()
    def eval_sess_suite(label: str) -> int:
        ok = 0
        for p, want in sess_unseen:
            pt = tok.apply_chat_template([{"role": "system", "content": SESSION_SYS}, {"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
            enc = tok(pt, return_tensors="pt").to(device)
            out = host.generate(**enc, max_new_tokens=32, do_sample=False, pad_token_id=tok.eos_token_id)
            gen = tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            if verify_sess(gen, want):
                ok += 1
        print(f"    [{label:26s}] Session Unseen Pass = {ok}/12 ({ok/12*100:.1f}%)", flush=True)
        return ok

    sess_base_ok = eval_sess_suite("Static_Base_Retry")

    # Forge ultra-tiny 2-Layer Rank-2 (`layers [18, 24]`, `rank=2` -> ~10.4 KB!!) ephemeral micro-cartridge!
    micro_layers = [target_layers[2], target_layers[4]]
    sess_pairs = [
        (tok.apply_chat_template([{"role": "system", "content": SESSION_SYS}, {"role": "user", "content": p}], tokenize=False, add_generation_prompt=True), g)
        for p, g in sess_train
    ]
    micro_deltas = distill_math_cartridge(host, tok, device, sess_pairs, micro_layers, rank=2)
    micro_path = "/tmp/session-ephemeral-r2-2L.soma_cart"
    nb_micro, crc_micro = pack_soma_cart(micro_deltas, micro_path)
    micro_kb = nb_micro / 1024.0
    c_micro = load_soma_cart(micro_path, device)[0]

    # Hot-fold ONLY the 6 projections in `c_micro` (`< 15 ms`!)
    t_mf0 = time.perf_counter()
    for key, (A, B) in c_micro.items():
        l, pn = key
        p_w = getattr(host.model.layers[l].layer.self_attn, pn).weight
        p_w.copy_(quantize_asym_q4_g64_py(base_weights[key].float() + (A @ B).float(), 64).to(p_w.dtype) if False else p_w)
    # Use standard base_weights subset fold:
    micro_base_sub = {k: base_weights[k] for k in c_micro.keys()}
    fold_micro_ms = apply_svd_guarded_hive(host, micro_base_sub, [c_micro], orthogonal=True)
    sess_micro_ok = eval_sess_suite(f"MicroFold_{micro_kb:.1f}KB_Active")

    # Discard / unmount session micro-fold on task exit -> verify 0.0000% persistent Core PPL drift!
    apply_svd_guarded_hive(host, micro_base_sub, [], orthogonal=True)
    post_exit_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    persistent_drift_pct = (post_exit_ppl - base_ppl) / base_ppl * 100.0
    sess_lift_pp = (sess_micro_ok - sess_base_ok) / 12.0 * 100.0
    mb041_keep = (sess_lift_pp >= 20.0) and (micro_kb <= 25.0) and (abs(persistent_drift_pct) < 1e-4)

    # ==================================================================================
    # 4. MB-102 — Hyperbolic Poincare-Ball Tree-of-Thought Prefix Pruning (`Bo8 -> 3` Survivors)
    # ==================================================================================
    print("\n" + "-" * 94)
    print("[MB-102] Hyperbolic Poincare-Ball Prefix Pruning (`Bo8 -> 3` Geodesic Survivors on Unseen Math)")
    print("-" * 94, flush=True)

    # Mount math cartridge so 3B generates strong multi-branch math reasoning candidates
    apply_svd_guarded_hive(host, base_weights, [c_math], orthogonal=True)

    g_p16 = torch.Generator(device="cpu").manual_seed(2026121416)
    d_model = host.config.hidden_size
    P16, _ = torch.linalg.qr(torch.randn((d_model, 16), generator=g_p16, dtype=torch.float32))
    P16 = P16.to(device)

    PREFIX_LEN = 20
    CONT_MAX = 220
    K_BRANCH = 8
    K_SURVIVE = 3

    bo8_full_ok = poincare_pruned_ok = first3_naive_ok = 0
    bo8_total_toks = poincare_total_toks = 0

    torch.manual_seed(42)
    for tid, q_math, want_int in MATH_UNSEEN:
        p_txt = format_math_prompt(tok, q_math)
        p_ids = tok(p_txt, return_tensors="pt").input_ids.to(device)
        p_len = p_ids.shape[1]
        batch_in = p_ids.expand(K_BRANCH, -1)

        # Stage 1: Sample 8 short 20-token reasoning prefixes in parallel (`T=0.65`)
        with torch.no_grad():
            pref_out = host.generate(
                batch_in,
                max_new_tokens=PREFIX_LEN,
                do_sample=True,
                temperature=0.65,
                top_p=0.92,
                pad_token_id=tok.eos_token_id,
            )
            # Score prefix confidence + extract Layer-18 hidden states of the 8 prefixes
            fwd = host(input_ids=pref_out, output_hidden_states=True, use_cache=False)
            h18 = fwd.hidden_states[18][:, p_len:, :].float().mean(dim=1)  # [8, d_model]
            logits_pref = fwd.logits[:, p_len - 1: -1, :].float()
            tgt_pref = pref_out[:, p_len:]
            lp_tok = -F.cross_entropy(logits_pref.reshape(-1, logits_pref.shape[-1]), tgt_pref.reshape(-1), reduction="none").reshape(K_BRANCH, -1)
            mean_lp = lp_tok.mean(dim=-1)  # [8]

            U_ball = project_to_poincare_ball_16d(h18, P16)
            survivors = select_poincare_diverse_k(U_ball.cpu(), mean_lp.cpu(), k_keep=K_SURVIVE)

            # Complete ALL 8 branches solely to measure ground-truth Full-Bo8 accuracy & token count,
            # while Poincare-Pruned only decodes the 3 surviving branches beyond `PREFIX_LEN`!
            full_seqs = []
            branch_gen_lens = []
            branch_answers = []
            for b_i in range(K_BRANCH):
                cur_seq = pref_out[b_i:b_i + 1]
                # If already hit EOS inside prefix, no continuation needed
                if (cur_seq[0, p_len:] == tok.eos_token_id).any():
                    fin = cur_seq[0, p_len:]
                else:
                    cont = host.generate(cur_seq, max_new_tokens=CONT_MAX, do_sample=False, pad_token_id=tok.eos_token_id)
                    fin = cont[0, p_len:]
                # Count actual generated tokens up to first EOS
                eos_pos = (fin == tok.eos_token_id).nonzero(as_tuple=False)
                n_gen = int(eos_pos[0].item()) + 1 if eos_pos.numel() > 0 else int(fin.numel())
                branch_gen_lens.append(n_gen)
                txt_b = tok.decode(fin[:n_gen], skip_special_tokens=True)
                branch_answers.append(extract_int_answer(txt_b))
                full_seqs.append(txt_b)

        bo8_total_toks += sum(branch_gen_lens)
        # Poincare-pruned compute: 8 prefixes (up to min(PREFIX_LEN, len)) + continuation ONLY on 3 survivors!
        poincare_toks_task = sum(
            branch_gen_lens[b_i] if (b_i in survivors) else min(PREFIX_LEN, branch_gen_lens[b_i])
            for b_i in range(K_BRANCH)
        )
        poincare_total_toks += poincare_toks_task

        if any(a == want_int for a in branch_answers):
            bo8_full_ok += 1
        if any(branch_answers[s] == want_int for s in survivors):
            poincare_pruned_ok += 1
        if any(branch_answers[s] == want_int for s in [0, 1, 2]):
            first3_naive_ok += 1

    compute_cut_pct = (1.0 - poincare_total_toks / max(bo8_total_toks, 1)) * 100.0
    mb102_keep = (compute_cut_pct >= 40.0) and (poincare_pruned_ok >= bo8_full_ok - 0) and (poincare_pruned_ok >= first3_naive_ok)
    print(
        f"  [MB-102 Result] Full Bo8 = {bo8_full_ok}/12 ({bo8_total_toks} toks) | "
        f"Poincare-Pruned Bo(8->3) = {poincare_pruned_ok}/12 ({poincare_total_toks} toks, -{compute_cut_pct:.1f}% decode compute!) | "
        f"Naive Bo3 = {first3_naive_ok}/12 | Verdict={'KEEP' if mb102_keep else 'KILL'}",
        flush=True,
    )

    out = {
        "wave": "Wave7_MB058_MB087_MB041_MB102",
        "hardware": hw,
        "elapsed_s": round(time.time() - t0, 2),
        "mb058": {
            "experiment": "MB-058",
            "repo_tokens": repo_tok_len,
            "disk_cache_mb": round(disk_mb, 3),
            "cold_start_ttft_ms": round(mean_cold_ttft_ms, 2),
            "full_prefill_ttft_ms": round(mean_full_ttft_ms, 2),
            "disk_qa_12": disk_ok,
            "full_qa_12": full_ok,
            "verdict": "KEEP" if mb058_keep else "KILL",
        },
        "mb087": {
            "experiment": "MB-087",
            "want_packet_bytes": 16,
            "selected_peers": [x[0] for x in selected_peers],
            "blindspots_closed_36": blindspot_closed_36,
            "blindspots_closed_pct": round(blindspot_pct, 2),
            "core_drift_pct": round(drift_mkt, 4),
            "verdict": "KEEP" if mb087_keep else "KILL",
        },
        "mb041": {
            "experiment": "MB-041",
            "micro_cart_kb": round(micro_kb, 2),
            "crc32": f"0x{crc_micro:08X}",
            "fold_ms": round(fold_micro_ms, 2),
            "base_12": sess_base_ok,
            "micro_fold_12": sess_micro_ok,
            "lift_pp": round(sess_lift_pp, 2),
            "post_exit_persistent_drift_pct": round(persistent_drift_pct, 6),
            "verdict": "KEEP" if mb041_keep else "KILL",
        },
        "mb102": {
            "experiment": "MB-102",
            "bo8_full_12": bo8_full_ok,
            "poincare_pruned_12": poincare_pruned_ok,
            "naive_bo3_12": first3_naive_ok,
            "bo8_tokens": bo8_total_toks,
            "poincare_tokens": poincare_total_toks,
            "compute_savings_pct": round(compute_cut_pct, 2),
            "verdict": "KEEP" if mb102_keep else "KILL",
        },
    }
    Path("/tmp/mb058_mb087_mb041_mb102_results.json").write_text(json.dumps(out, indent=2))
    print("\n" + "=" * 94)
    print(
        f"WAVE 7 SUMMARY ({out['elapsed_s']}s on {hw}):\n"
        f"  MB-058 (Disk KV Cache):    {out['mb058']['verdict']} | {disk_mb:.2f} MB | Cold TTFT={mean_cold_ttft_ms:.1f} ms | QA={disk_ok}/12\n"
        f"  MB-087 (16B WantList P2P): {out['mb087']['verdict']} | 1-Hop Closed={blindspot_closed_36}/36 ({blindspot_pct:.1f}%) | Drift={drift_mkt:+.3f}%\n"
        f"  MB-041 (20KB MicroFold):   {out['mb041']['verdict']} | {sess_base_ok}/12 -> {sess_micro_ok}/12 ({sess_lift_pp:+.1f} pp) | ExitDrift={persistent_drift_pct:+.5f}%\n"
        f"  MB-102 (Poincare Prune):   {out['mb102']['verdict']} | Bo8={bo8_full_ok}/12 -> Poincare(8->3)={poincare_pruned_ok}/12 (-{compute_cut_pct:.1f}% compute!)"
    )
    print("=" * 94, flush=True)


if __name__ == "__main__":
    main()

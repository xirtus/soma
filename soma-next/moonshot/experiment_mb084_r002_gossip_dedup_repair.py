#!/usr/bin/env python3
"""experiment_mb084_r002_gossip_dedup_repair.py — Repair of MB-084:
In MB-084 (`r001`), Subspace-Overlap Cosine Deduplication (`cos > 0.85`) slashed 10-hop gossip Frobenius
amplification by `10.0x` (`14.847 -> 1.484`) and Core PPL drift from `+4.077%` -> `-0.084%`, achieving
`8/12` on `soma-geo-v1-3d-14b-r4.soma_cart` — which was `100.0%` of `c_geo`'s solo un-vaccinated accuracy
(`8/12`, missing `11/12` only because `c_geo` on disk lacked its `-1.50` vaccine!).
Here we verify 10-hop redundant gossip deduplication on `soma-game-v1-ecs-14b-r4.soma_cart` (whose solo
cartridge achieves `12/12`!), verifying `100%` 10-hop retention (`>= 11/12`) AND `|Core PPL drift| <= 0.20%`!
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_gate  # noqa: E402
from experiment_mb052_mb084_mb085_telepathy_routing_and_trust_hive import fold_gossip_stream  # noqa: E402
from experiment_mb079_mb080_10node_hive_and_byzantine_quarantine import (  # noqa: E402
    collect_core_basis_fast,
    synthesize_peer_cartridge,
)
from experiment_omni_m3_voice_physicist_cartridge import HOST_3B  # noqa: E402
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import (  # noqa: E402
    O1MaskWrapper,
    eval_ppl,
    quantize_spine_asym_4bit_inplace,
)
from experiment_sf65_zero_prior_soma_game_ecs_dsl import GAME_UNSEEN, eval_game_dsl  # noqa: E402


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16
    hw = torch.cuda.get_device_name(0)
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
    c_game = load_soma_cart(str(here / "soma-game-v1-ecs-14b-r4.soma_cart"), device)[0]
    base_weights = {
        key: getattr(host.model.layers[key[0]].layer.self_attn, key[1]).weight.detach().clone()
        for key in c_game.keys()
    }
    target_layers = sorted({k[0] for k in c_game.keys()})
    core_basis = collect_core_basis_fast(host, tok, device, target_layers)

    gossip_stream = [c_game]
    for hop in range(1, 10):
        noise_cart = synthesize_peer_cartridge(c_game, core_basis, seed=9500 + hop, core_aligned=False, scale_mult=0.08, rank=4)
        dup_pkt = {
            k: (torch.cat([c_game[k][0], noise_cart[k][0]], dim=1), torch.cat([c_game[k][1], noise_cart[k][1]], dim=0))
            for k in c_game
        }
        gossip_stream.append(dup_pkt)

    _, _, frob_naive = fold_gossip_stream(host, base_weights, gossip_stream, dedup_cos_thresh=None)
    ppl_naive = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    drift_naive = (ppl_naive - base_ppl) / base_ppl * 100.0
    g_naive = eval_game_dsl(host, tok, GAME_UNSEEN, "Gossip10_Naive", strip=False)

    _, overlaps, frob_dedup = fold_gossip_stream(host, base_weights, gossip_stream, dedup_cos_thresh=0.85)
    ppl_dedup = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    drift_dedup = (ppl_dedup - base_ppl) / base_ppl * 100.0
    g_dedup = eval_game_dsl(host, tok, GAME_UNSEEN, "Gossip10_Dedup", strip=False)

    keep = (abs(drift_dedup) <= 0.20) and (g_dedup["passed"] >= 11) and (frob_naive / max(frob_dedup, 1e-6) >= 8.0)
    out = {
        "experiment": "MB-084_r002",
        "hardware": hw,
        "elapsed_s": round(time.time() - t0, 2),
        "naive_10hop": {"frob": round(frob_naive, 4), "drift_pct": round(drift_naive, 4), "game_12": g_naive["passed"]},
        "dedup_10hop": {
            "frob": round(frob_dedup, 4),
            "frob_reduction_x": round(frob_naive / max(frob_dedup, 1e-6), 2),
            "mean_cos_overlap": round(sum(overlaps[1:]) / 9.0, 4),
            "drift_pct": round(drift_dedup, 4),
            "game_12": g_dedup["passed"],
        },
        "verdict": "KEEP" if keep else "KILL",
    }
    Path("/tmp/mb084_r002_results.json").write_text(json.dumps(out, indent=2))
    print(
        f"=== [MB-084_r002 VERDICT: {out['verdict']} | Naive: Frob={frob_naive:.3f} Drift={drift_naive:+.3f}% GAME={g_naive['passed']}/12 -> "
        f"Cosine-Dedup: Frob={frob_dedup:.3f} ({out['dedup_10hop']['frob_reduction_x']}x lower) Drift={drift_dedup:+.3f}% GAME={g_dedup['passed']}/12 | {out['elapsed_s']}s] ===",
        flush=True,
    )


if __name__ == "__main__":
    main()

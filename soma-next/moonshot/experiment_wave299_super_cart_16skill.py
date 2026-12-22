#!/usr/bin/env python3
"""experiment_wave299_super_cart_16skill.py — Wave 299 (`MB_SUPER_CART_16SKILL`):

Push our Super-Cartridge breakthrough to **16 Skills / 160 Unseen Tasks** fused into
**ONE SINGLE `1.58-bit` ternary Super-Cartridge** (`rank=4` ~`62 KB` AND `rank=8` ~`124 KB`
sweep) with zero cartridge swapping!
  - 16 Skills: `pid_ctrl`, `dsp_filter`, `queue_stack`, `sparse_csr`, `physics_sim`,
    `color_pixel`, `dsu_graph`, `img_conv`, `rle_hist`, `vec_c99`, `crypto_c99`,
    `matrix_c99`, `stats_prob_c99`, `fixed_q16_c99`, `endian_pack_c99`, `arena_alloc_c99`.
  - Keep Gate: `total_bo4_160 >= 128/160 (80%+)` AND `core_drift_pct <= +0.15%`.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import List, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_gate  # noqa: E402
from experiment_mb079_r002_svd_guarded_10node_hive import apply_svd_guarded_hive  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import O1MaskWrapper, quantize_spine_asym_4bit_inplace  # noqa: E402
from experiment_wave127_ternary_batched_15skill_cascade import pack_ternary_bytes  # noqa: E402
from experiment_wave155_vec_c99_rsi import VEC_SYS, VEC_UNSEEN_10  # noqa: E402
from experiment_wave173_crypto_c99_rsi import CRYPTO_SYS, CRYPTO_UNSEEN_10  # noqa: E402
from experiment_wave176_matrix_c99_rsi import MAT_SYS, MAT_UNSEEN_10  # noqa: E402
from experiment_wave181_stats_prob_c99_rsi import STATS_SYS, STATS_UNSEEN_10  # noqa: E402
from experiment_wave196_fixed_q16_c99_rsi import Q16_SYS, Q16_UNSEEN_10  # noqa: E402
from experiment_wave199_endian_pack_c99_rsi import END_SYS, END_UNSEEN_10  # noqa: E402
from experiment_wave207_arena_alloc_c99_rsi import ARENA_SYS, ARENA_UNSEEN_10  # noqa: E402
from experiment_wave255_pid_ctrl_c99_rsi import PID_SYS, PID_UNSEEN_10  # noqa: E402
from experiment_wave260_dsp_filter_c99_rsi import DSP_SYS, DSP_UNSEEN_10  # noqa: E402
from experiment_wave265_physics_sim_c99_rsi import PHYS_SYS, PHYS_UNSEEN_10  # noqa: E402
from experiment_wave269_queue_stack_c99_rsi import QS_SYS, QS_UNSEEN_10  # noqa: E402
from experiment_wave272_color_pixel_c99_rsi import PIX_SYS, PIX_UNSEEN_10  # noqa: E402
from experiment_wave275_dsu_graph_c99_rsi import DSU_SYS, DSU_UNSEEN_10  # noqa: E402
from experiment_wave286_rle_hist_c99_rsi import RLE_SYS, RLE_UNSEEN_10  # noqa: E402
from experiment_wave289_sparse_csr_c99_rsi import CSR_SYS, CSR_UNSEEN_10  # noqa: E402
from experiment_wave293_img_conv_c99_rsi import CONV_SYS, CONV_UNSEEN_10  # noqa: E402
from experiment_wave297_super_cart_merge import resolve_cart_from_v47, svd_rank_k_factorize  # noqa: E402
from soma_v2_engine import apply_dora_weights, compute_row_norms, eval_ppl_batched, eval_tasks_batched, verify_c99_fenced  # noqa: E402

ARMS_16: List[Tuple[str, str, str, list]] = [
    ("pid_ctrl_c99", "/tmp/rsi-pidc99-1p5b-gen1-r4.soma_cart", PID_SYS, PID_UNSEEN_10),
    ("dsp_filter_c99", "/tmp/rsi-dspc99-1p5b-gen1-r4.soma_cart", DSP_SYS, DSP_UNSEEN_10),
    ("queue_stack_c99", "/tmp/rsi-qsc99-1p5b-gen1-r4.soma_cart", QS_SYS, QS_UNSEEN_10),
    ("sparse_csr_c99", "/tmp/rsi-csrc99-1p5b-gen1-r4.soma_cart", CSR_SYS, CSR_UNSEEN_10),
    ("physics_sim_c99", "/tmp/rsi-physc99-1p5b-gen1-r4.soma_cart", PHYS_SYS, PHYS_UNSEEN_10),
    ("color_pixel_c99", "/tmp/rsi-pixc99-1p5b-gen1-r4.soma_cart", PIX_SYS, PIX_UNSEEN_10),
    ("dsu_graph_c99", "/tmp/rsi-dsuc99-1p5b-gen1-r4.soma_cart", DSU_SYS, DSU_UNSEEN_10),
    ("img_conv_c99", "/tmp/rsi-convc99-1p5b-gen1-r4.soma_cart", CONV_SYS, CONV_UNSEEN_10),
    ("rle_hist_c99", "/tmp/rsi-rlec99-1p5b-gen1-r4.soma_cart", RLE_SYS, RLE_UNSEEN_10),
    ("vec_c99", "/tmp/rsi-vecc99-1p5b-gen1-r4.soma_cart", VEC_SYS, VEC_UNSEEN_10),
    ("crypto_c99", "/tmp/rsi-cryptoc99-1p5b-gen1-r4.soma_cart", CRYPTO_SYS, CRYPTO_UNSEEN_10),
    ("matrix_c99", "/tmp/rsi-matc99-1p5b-gen1-r4.soma_cart", MAT_SYS, MAT_UNSEEN_10),
    ("stats_prob_c99", "/tmp/rsi-statsc99-1p5b-gen1-r4.soma_cart", STATS_SYS, STATS_UNSEEN_10),
    ("fixed_q16_c99", "/tmp/rsi-q16c99-1p5b-gen1-r4.soma_cart", Q16_SYS, Q16_UNSEEN_10),
    ("endian_pack_c99", "/tmp/rsi-endc99-1p5b-gen1-r4.soma_cart", END_SYS, END_UNSEEN_10),
    ("arena_alloc_c99", "/tmp/rsi-arenac99-1p5b-gen1-r4.soma_cart", ARENA_SYS, ARENA_UNSEEN_10),
]


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"WAVE 299 `MB_SUPER_CART_16SKILL`: 16-SKILL SVD-ORTHOGONAL 1.58-BIT SUPER-CARTRIDGE on {hw}")
    print("=" * 94, flush=True)

    HOST_1P5B = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
    tok = AutoTokenizer.from_pretrained(HOST_1P5B)
    host = AutoModelForCausalLM.from_pretrained(HOST_1P5B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    host.eval()
    for p in host.parameters():
        p.requires_grad_(False)
    quantize_spine_asym_4bit_inplace(host, 64)
    n15 = len(host.model.layers)
    full15 = {0, 4, 8, 12, 16, 20, 24, n15 - 1}
    for i in range(n15):
        host.model.layers[i] = O1MaskWrapper(host.model.layers[i], sink=4, win=128, enabled=(i not in full15))

    base_ppl = eval_ppl_batched(host, tok, device, eval_gate.HELD_OUT_DOMAINS)

    carts = [resolve_cart_from_v47(sk, fb, device) for sk, fb, _s, _u in ARMS_16]
    keys = sorted(set().union(*[c.keys() for c in carts]))
    bw = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() for k in keys}
    rn = compute_row_norms(bw)

    apply_svd_guarded_hive(host, bw, carts, orthogonal=True)
    merged_dw = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() - bw[k] for k in keys}

    best = None
    for rank in (4, 8):
        super_fp16 = svd_rank_k_factorize(merged_dw, rank=rank)
        tern_bytes, tern_super = pack_ternary_bytes(super_fp16, tau=0.55)
        super_kb = round(len(tern_bytes) / 1024.0, 2)
        apply_svd_guarded_hive(host, bw, [tern_super], orthogonal=True)
        orth = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() - bw[k] for k in keys}
        for alpha in (0.65, 0.95):
            apply_dora_weights(host, bw, rn, orth, alpha=alpha)
            drift = (eval_ppl_batched(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
            tot_g = 0
            tot_bo4 = 0
            per_arm = {}
            for sk, _fb, sys_p, unseen in ARMS_16:
                gg, gb = eval_tasks_batched(host, tok, device, sys_p, unseen, verify_c99_fenced, max_new_tokens=220)
                tot_g += gg
                tot_bo4 += gb
                per_arm[sk] = {"greedy_10": gg, "bo4_10": gb}
            print(f"  [16-Skill r={rank} ({super_kb:.1f}KB) @ DoRA={alpha:.2f}] Total={tot_g}/160 greedy | {tot_bo4}/160 Bo4 | Drift={drift:+.4f}%", flush=True)
            passed = (tot_bo4 >= 128) and (drift <= 0.15)
            cand = (passed, tot_bo4, tot_g, -drift, rank, super_kb, alpha, drift, per_arm)
            if best is None or (cand[0], cand[1], cand[2], cand[3]) > (best[0], best[1], best[2], best[3]):
                best = cand
            if passed:
                break
        if best[0]:
            break

    passed, tot_bo4, tot_g, _nd, best_rank, super_kb, best_alpha, drift, per_arm = best
    out = {
        "wave": "wave299_super_cart_16skill",
        "hardware": hw,
        "best_rank": best_rank,
        "super_cart_kb": super_kb,
        "kb_per_skill": round(super_kb / 16.0, 2),
        "best_dora_alpha": best_alpha,
        "core_drift_pct": round(drift, 4),
        "total_greedy_160": tot_g,
        "total_bo4_160": tot_bo4,
        "per_arm": per_arm,
        "verdict": "KEEP" if passed else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave299_super_16_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 299 VERDICT: {out['verdict']} | r={best_rank} {super_kb:.1f}KB (16 skills!) | {tot_g}/160 greedy | {tot_bo4}/160 Bo4 @ DoRA={best_alpha} | Drift={drift:+.4f}% | {out['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

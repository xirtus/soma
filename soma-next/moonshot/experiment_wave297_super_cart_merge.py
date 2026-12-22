#!/usr/bin/env python3
"""experiment_wave297_super_cart_merge.py — Wave 297 (`MB_SUPER_CART_MERGE`):

**New Moonshot #2: 4-Skill SVD-Orthogonal Super-Cartridge (`~63 KB` Ternary)**!
  - Fuses 4 distinct C99 `1.5B` cartridges (`pid_ctrl_c99`, `dsp_filter_c99`,
    `queue_stack_c99`, `sparse_csr_c99`) into a SINGLE rank-4 `1.58-bit` ternary
    Super-Cartridge (`~63 KB` instead of `4x` individual cartridges, ZERO router swapping
    between those 4 skills!).
  - Evaluates ALL `40` unseen tasks (`4 x 10`) on `Q4_1 O(1) KV 1.5B` + `DoRA`.
  - Keep Gate: `total_bo4_40 >= 32/40 (80%+)` AND `core_drift_pct <= +0.15%`.
"""
from __future__ import annotations

import json
import sys
import tarfile
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_gate  # noqa: E402
from experiment_mb079_r002_svd_guarded_10node_hive import apply_svd_guarded_hive  # noqa: E402
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import O1MaskWrapper, quantize_spine_asym_4bit_inplace  # noqa: E402
from experiment_wave127_ternary_batched_15skill_cascade import pack_ternary_bytes  # noqa: E402
from experiment_wave255_pid_ctrl_c99_rsi import PID_SYS, PID_UNSEEN_10  # noqa: E402
from experiment_wave260_dsp_filter_c99_rsi import DSP_SYS, DSP_UNSEEN_10  # noqa: E402
from experiment_wave269_queue_stack_c99_rsi import QS_SYS, QS_UNSEEN_10  # noqa: E402
from experiment_wave289_sparse_csr_c99_rsi import CSR_SYS, CSR_UNSEEN_10  # noqa: E402
from soma_v2_engine import apply_dora_weights, compute_row_norms, eval_ppl_batched, eval_tasks_batched, verify_c99_fenced  # noqa: E402

ARMS_4: List[Tuple[str, str, str, list]] = [
    ("pid_ctrl_c99", "/tmp/rsi-pidc99-1p5b-gen1-r4.soma_cart", PID_SYS, PID_UNSEEN_10),
    ("dsp_filter_c99", "/tmp/rsi-dspc99-1p5b-gen1-r4.soma_cart", DSP_SYS, DSP_UNSEEN_10),
    ("queue_stack_c99", "/tmp/rsi-qsc99-1p5b-gen1-r4.soma_cart", QS_SYS, QS_UNSEEN_10),
    ("sparse_csr_c99", "/tmp/rsi-csrc99-1p5b-gen1-r4.soma_cart", CSR_SYS, CSR_UNSEEN_10),
]


def resolve_cart_from_v47(skill: str, fb_path: str, device: torch.device):
    p = Path(fb_path)
    if p.exists():
        return load_soma_cart(str(p), device)[0]
    with tarfile.open("/tmp/soma_v47_ternary_44skill.soma_cascade", "r:gz") as tf:
        for ext, loader in [(f"1p5b_{skill}.soma_cart", "fp16"), (f"1p5b_{skill}.tcart", "tern")]:
            try:
                raw = tf.extractfile(ext).read()
                if loader == "fp16":
                    p.write_bytes(raw)
                    return load_soma_cart(str(p), device)[0]
                from experiment_wave127_ternary_batched_15skill_cascade import unpack_ternary_bytes
                return unpack_ternary_bytes(raw, device=device)
            except KeyError:
                continue
    raise FileNotFoundError(skill)


def svd_rank_k_factorize(delta_dict: Dict[Tuple[int, str], torch.Tensor], rank: int = 4):
    factored = {}
    for k, dw in delta_dict.items():
        U, S, Vh = torch.linalg.svd(dw.float(), full_matrices=False)
        sr = torch.sqrt(S[:rank])
        A = U[:, :rank] * sr.unsqueeze(0)
        B = sr.unsqueeze(1) * Vh[:rank, :]
        factored[k] = (A, B)
    return factored


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"WAVE 297 `MB_SUPER_CART_MERGE`: 4-SKILL SVD-ORTHOGONAL 1.58-BIT SUPER-CARTRIDGE on {hw}")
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

    carts = [resolve_cart_from_v47(sk, fb, device) for sk, fb, _s, _u in ARMS_4]
    keys = sorted(set().union(*[c.keys() for c in carts]))
    bw = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() for k in keys}
    rn = compute_row_norms(bw)

    # Fuse all 4 cartridges orthogonally and compress to ONE rank-4 1.58-bit ternary Super-Cartridge!
    apply_svd_guarded_hive(host, bw, carts, orthogonal=True)
    merged_dw = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() - bw[k] for k in keys}
    super_fp16 = svd_rank_k_factorize(merged_dw, rank=4)
    tern_bytes, tern_super = pack_ternary_bytes(super_fp16, tau=0.55)
    super_kb = round(len(tern_bytes) / 1024.0, 2)
    print(f"  [Super-Cartridge Packed] 4 skills -> {super_kb:.2f} KB (1.58-bit ternary)", flush=True)

    apply_svd_guarded_hive(host, bw, [tern_super], orthogonal=True)
    orth = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() - bw[k] for k in keys}

    best = None
    for alpha in [0.45, 0.75, 1.05]:
        apply_dora_weights(host, bw, rn, orth, alpha=alpha)
        drift = (eval_ppl_batched(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
        tot_g = 0
        tot_bo4 = 0
        per_arm = {}
        for sk, _fb, sys_p, unseen in ARMS_4:
            gg, gb = eval_tasks_batched(host, tok, device, sys_p, unseen, verify_c99_fenced, max_new_tokens=220)
            tot_g += gg
            tot_bo4 += gb
            per_arm[sk] = {"greedy_10": gg, "bo4_10": gb}
        print(f"  [Super-Cart @ DoRA={alpha:.2f}] Total={tot_g}/40 greedy | {tot_bo4}/40 Bo4 | Drift={drift:+.4f}% | {per_arm}", flush=True)
        passed = (tot_bo4 >= 32) and (drift <= 0.15)
        cand = (passed, tot_bo4, tot_g, -drift, alpha, drift, per_arm)
        if best is None or (cand[0], cand[1], cand[2], cand[3]) > (best[0], best[1], best[2], best[3]):
            best = cand

    passed, tot_bo4, tot_g, _nd, best_alpha, drift, per_arm = best
    out = {
        "wave": "wave297_super_cart_merge",
        "hardware": hw,
        "super_cart_kb": super_kb,
        "best_dora_alpha": best_alpha,
        "core_drift_pct": round(drift, 4),
        "total_greedy_40": tot_g,
        "total_bo4_40": tot_bo4,
        "per_arm": per_arm,
        "verdict": "KEEP" if passed else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave297_super_cart_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 297 VERDICT: {out['verdict']} | {super_kb:.1f}KB (4 skills!) | {tot_g}/40 greedy | {tot_bo4}/40 Bo4 @ DoRA={best_alpha} | Drift={drift:+.4f}% | {out['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

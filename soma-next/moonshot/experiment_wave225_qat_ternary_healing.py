#!/usr/bin/env python3
"""experiment_wave225_qat_ternary_healing.py — Wave 225 (`Moonshot #5`):
Unified `1.58-Bit` Ternary Compression of Newer `fp16` `1.5B` Skills.

Tests compressing 4 newer `fp16` `1.5B` cartridges (`stats_prob_c99`,
`hash_bloom_c99`, `arena_alloc_c99`, `simd_swar_c99`) into `1.58-bit` ternary
via `pack_ternary_bytes(..., tau=0.9)` + `DoRA` alpha sweep
`[0.35, 0.45, 0.65, 0.85, 1.05]`:
  1. Unpacks each skill's `1.5B` `fp16` cartridge from `/tmp/soma_v31_31skill.soma_cascade`,
     `/tmp/soma_v32_32skill.soma_cascade`, or `/tmp/rsi-*-1p5b-gen1-r4.soma_cart`.
  2. Quantizes each to `1.58-bit` ternary via `pack_ternary_bytes(..., tau=0.9)`,
     measures `fp16_kb` vs `ternary_kb` compression ratio, and sweeps `DoRA`
     alpha `[0.35, 0.45, 0.65, 0.85, 1.05]` on `UNSEEN_10` (`Bo4`) and
     `eval_gate.HELD_OUT_DOMAINS` (`core_drift_pct`).
  3. Writes `/tmp/wave225_ternary_results.json`.
"""
from __future__ import annotations

import json
import sys
import tarfile
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_gate  # noqa: E402
from experiment_mb079_r002_svd_guarded_10node_hive import apply_svd_guarded_hive  # noqa: E402
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import (  # noqa: E402
    O1MaskWrapper,
    quantize_spine_asym_4bit_inplace,
)
from experiment_wave127_ternary_batched_15skill_cascade import pack_ternary_bytes  # noqa: E402
from experiment_wave181_stats_prob_c99_rsi import STATS_SYS, STATS_UNSEEN_10  # noqa: E402
from experiment_wave187_hash_bloom_c99_rsi import HASH_SYS, HASH_UNSEEN_10  # noqa: E402
from experiment_wave207_arena_alloc_c99_rsi import ARENA_SYS, ARENA_UNSEEN_10  # noqa: E402
from experiment_wave217_simd_swar_c99_rsi import SWAR_SYS, SWAR_UNSEEN_10  # noqa: E402
from soma_v2_engine import (  # noqa: E402
    apply_dora_weights,
    compute_row_norms,
    eval_ppl_batched,
    eval_tasks_batched,
    verify_c99_fenced,
)

HOST_1P5B = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
ALPHA_SWEEP: List[float] = [0.35, 0.45, 0.65, 0.85, 1.05]
TAU = 0.9
CASCADE_CANDIDATES: Tuple[Path, ...] = (
    Path("/tmp/soma_v32_32skill.soma_cascade"),
    Path("/tmp/soma_v31_31skill.soma_cascade"),
)

TARGET_SKILLS: List[Tuple[str, str, str, Sequence[Tuple[str, str]]]] = [
    ("stats_prob_c99", "/tmp/rsi-statsc99-1p5b-gen1-r4.soma_cart", STATS_SYS, STATS_UNSEEN_10),
    ("hash_bloom_c99", "/tmp/rsi-hashc99-1p5b-gen1-r4.soma_cart", HASH_SYS, HASH_UNSEEN_10),
    ("arena_alloc_c99", "/tmp/rsi-arenac99-1p5b-gen1-r4.soma_cart", ARENA_SYS, ARENA_UNSEEN_10),
    ("simd_swar_c99", "/tmp/rsi-swarc99-1p5b-gen1-r4.soma_cart", SWAR_SYS, SWAR_UNSEEN_10),
]


def resolve_fp16_cartridge(skill_id: str, direct_path: str) -> Tuple[Path, str]:
    """Locate or extract a `1.5B` `fp16` cartridge from disk or `.soma_cascade`."""
    member_name = f"1p5b_{skill_id}.soma_cart"
    for cascade_path in CASCADE_CANDIDATES:
        if not cascade_path.exists():
            continue
        with tarfile.open(cascade_path, "r:gz") as tf:
            names = set(tf.getnames())
            if member_name in names:
                out_path = Path(f"/tmp/wave225_{member_name}")
                out_path.write_bytes(tf.extractfile(member_name).read())
                return out_path, f"cascade:{cascade_path.name}"

    direct = Path(direct_path)
    if direct.exists():
        return direct, "direct_cart"

    raise FileNotFoundError(
        f"Missing 1.5B fp16 cartridge for {skill_id}: checked {CASCADE_CANDIDATES} ({member_name}) and {direct_path}"
    )


def restore_base_weights(model, base_weights: Dict[tuple, torch.Tensor]) -> None:
    """Restore attention weights back to the clean `bw15` snapshot."""
    with torch.no_grad():
        for k, w0 in base_weights.items():
            getattr(model.model.layers[k[0]].layer.self_attn, k[1]).weight.copy_(w0)


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)

    print("=" * 94)
    print(f"WAVE 225 `Moonshot #5`: 1.58-Bit Ternary Compression of Newer fp16 1.5B Skills on {hw}")
    print("=" * 94, flush=True)

    # 1. Resolve and ternarize all 4 target 1.5B fp16 cartridges
    prepared: List[Dict[str, object]] = []
    all_keys = set()
    for skill_id, direct_path, sys_prompt, unseen_10 in TARGET_SKILLS:
        cart_path, source_kind = resolve_fp16_cartridge(skill_id, direct_path)
        fp16_bytes = cart_path.stat().st_size
        raw_cart = load_soma_cart(str(cart_path), device)[0]
        ternary_bytes, ternary_cart = pack_ternary_bytes(raw_cart, tau=TAU)
        ternary_len = len(ternary_bytes)
        fp16_kb = round(fp16_bytes / 1024.0, 2)
        ternary_kb = round(ternary_len / 1024.0, 2)
        ratio = round(fp16_bytes / max(ternary_len, 1), 2)
        all_keys.update(ternary_cart.keys())
        print(
            f"  [Pack {skill_id}] src={source_kind} | fp16={fp16_kb:.2f} KB -> ternary={ternary_kb:.2f} KB ({ratio:.2f}x)",
            flush=True,
        )
        prepared.append(
            {
                "skill_id": skill_id,
                "source": source_kind,
                "cart_path": str(cart_path),
                "sys_prompt": sys_prompt,
                "unseen_10": unseen_10,
                "fp16_kb": fp16_kb,
                "ternary_kb": ternary_kb,
                "compression_ratio": ratio,
                "ternary_cart": ternary_cart,
            }
        )

    keys15 = sorted(all_keys)

    # 2. Load 0.80 GB 1.5B 4-bit O(1) host spine
    tok = AutoTokenizer.from_pretrained(HOST_1P5B)
    m15 = AutoModelForCausalLM.from_pretrained(HOST_1P5B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    m15.eval()
    quantize_spine_asym_4bit_inplace(m15, 64)
    n15 = len(m15.model.layers)
    full15 = {0, 4, 8, 12, 16, 20, 24, n15 - 1}
    for i in range(n15):
        m15.model.layers[i] = O1MaskWrapper(m15.model.layers[i], sink=4, win=128, enabled=(i not in full15))

    bw15 = {k: getattr(m15.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() for k in keys15}
    rn15 = compute_row_norms(bw15)

    base_ppl = eval_ppl_batched(m15, tok, device, eval_gate.HELD_OUT_DOMAINS)
    print(f"  [Base 1.5B Spine] held_out_ppl={base_ppl:.4f}", flush=True)

    # 3. Sweep DoRA alpha per ternarized skill
    skill_results: Dict[str, dict] = {}
    for item in prepared:
        skill_id = str(item["skill_id"])
        sys_prompt = str(item["sys_prompt"])
        unseen_10 = item["unseen_10"]
        ternary_cart = item["ternary_cart"]

        restore_base_weights(m15, bw15)
        apply_svd_guarded_hive(m15, bw15, [ternary_cart], orthogonal=True)
        with torch.no_grad():
            orth_deltas = {
                k: getattr(m15.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().float() - bw15[k].float()
                for k in keys15
            }

        sweep_rows = []
        for alpha in ALPHA_SWEEP:
            with torch.no_grad():
                apply_dora_weights(m15, bw15, rn15, orth_deltas, alpha=alpha)
            greedy_10, bo4_10 = eval_tasks_batched(
                m15, tok, device, sys_prompt, unseen_10, verify_c99_fenced, max_new_tokens=220
            )
            cur_ppl = eval_ppl_batched(m15, tok, device, eval_gate.HELD_OUT_DOMAINS)
            drift_pct = round((cur_ppl - base_ppl) / base_ppl * 100.0, 4)
            row = {
                "alpha": alpha,
                "greedy_10": greedy_10,
                "bo4_10": bo4_10,
                "core_drift_pct": drift_pct,
            }
            sweep_rows.append(row)
            print(
                f"    [{skill_id} alpha={alpha:.2f}] greedy={greedy_10}/10 | bo4={bo4_10}/10 | drift={drift_pct:+.3f}%",
                flush=True,
            )

        best = max(sweep_rows, key=lambda r: (r["bo4_10"], r["greedy_10"], -abs(r["core_drift_pct"])))
        skill_results[skill_id] = {
            "source": item["source"],
            "fp16_kb": item["fp16_kb"],
            "ternary_kb": item["ternary_kb"],
            "compression_ratio": item["compression_ratio"],
            "bo4_10": best["bo4_10"],
            "greedy_10": best["greedy_10"],
            "best_alpha": best["alpha"],
            "core_drift_pct": best["core_drift_pct"],
            "alpha_sweep": sweep_rows,
        }

    total_fp16_kb = round(sum(r["fp16_kb"] for r in skill_results.values()), 2)
    total_ternary_kb = round(sum(r["ternary_kb"] for r in skill_results.values()), 2)
    total_ratio = round(total_fp16_kb / max(total_ternary_kb, 1e-6), 2)

    all_pass_9 = all(r["bo4_10"] >= 9 and r["core_drift_pct"] <= 0.50 for r in skill_results.values())
    all_pass_10 = all(r["bo4_10"] == 10 and r["core_drift_pct"] <= 0.25 for r in skill_results.values())
    if all_pass_10:
        verdict = "PASS_ALL_10_OF_10"
    elif all_pass_9:
        verdict = "PASS_WITH_HIGH_FIDELITY"
    else:
        verdict = "PARTIAL_NEEDS_QAT_OR_FP16"

    out = {
        "wave": "wave225_qat_ternary_healing",
        "hardware": hw,
        "tau": TAU,
        "alpha_sweep": ALPHA_SWEEP,
        "base_held_out_ppl": round(base_ppl, 4),
        "total_fp16_kb": total_fp16_kb,
        "total_ternary_kb": total_ternary_kb,
        "total_compression_ratio": total_ratio,
        "skills": skill_results,
        "verdict": verdict,
        "elapsed_s": round(time.time() - t0, 1),
    }

    out_path = Path("/tmp/wave225_ternary_results.json")
    out_path.write_text(json.dumps(out, indent=2))
    print("-" * 94)
    print(
        f"  [SUMMARY] total={total_fp16_kb:.2f} KB -> {total_ternary_kb:.2f} KB ({total_ratio:.2f}x) | "
        f"verdict={verdict} | saved={out_path}"
    )


if __name__ == "__main__":
    main()

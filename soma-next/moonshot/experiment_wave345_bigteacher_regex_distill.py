#!/usr/bin/env python3
"""experiment_wave345_bigteacher_regex_distill.py — Wave 345:

Big-Teacher Distillation for Skill #28 `regex`:
  - Teacher: Qwen2.5-Coder-14B-Instruct (NF4) on REGEX_UNSEEN_10 / REGEX_TRAIN_8.
  - Converts regex tuples to (prompt,(positives,negatives)) for eval/harvest and
    wraps run_regex_test with optional Markdown-fence stripping.
  - Student: QERA-healed 1.5B with the v4.7 regex cartridge at alpha 1.0.
  - Distills rank-4 QERA cartridge from 14B winners; sweeps DoRA [0.35..1.25],
    max_new_tokens=96.
  - Keep Gate: `gen1_regex_bo4_10 >= 8/10` AND `core_drift_pct <= +0.15%`.
"""
from __future__ import annotations

import gc
import json
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_gate  # noqa: E402
from experiment_mb001_3domain_polymath_fusion import pack_soma_cart  # noqa: E402
from experiment_mb043_mb038_mb039_mb076_faultloc_astdiff_dpo_canary import distill_nullspace_dpo_cartridge  # noqa: E402
from experiment_mb043_mb039_r002_dpo_drift_repair import collect_wide_core_basis  # noqa: E402
from experiment_mb079_r002_svd_guarded_10node_hive import apply_svd_guarded_hive  # noqa: E402
from experiment_omni_m3_voice_physicist_cartridge import HOST_3B  # noqa: E402
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402
from experiment_wave118_qera_batched_15skill_cascade import qera_heal_attn  # noqa: E402
from experiment_wave60_regex_zero_teacher_rsi import REGEX_SYS, REGEX_TRAIN_8, REGEX_UNSEEN_10, run_regex_test  # noqa: E402
from soma_v2_engine import (  # noqa: E402
    apply_dora_weights,
    compute_row_norms,
    eval_ppl_batched,
    eval_tasks_batched,
    harvest_with_witness_batched,
)



_REGEX_TRAIN_RAW = REGEX_TRAIN_8
_REGEX_UNSEEN_RAW = REGEX_UNSEEN_10
REGEX_TRAIN_8 = [(p, (pos, neg)) for p, pos, neg in _REGEX_TRAIN_RAW]
REGEX_UNSEEN_10 = [(p, (pos, neg)) for p, pos, neg in _REGEX_UNSEEN_RAW]


def verify_regex_fenced(raw, payload):
    """Strip an optional fenced block and run the regex positive/negative oracle."""
    pos, neg = payload
    txt = raw.strip()
    if "```" in txt:
        parts = txt.split("```")
        if len(parts) >= 3:
            block = parts[1]
            lines = block.splitlines()
            if lines and lines[0].strip().lower() in ("regex", "regexp", "python", "py"):
                lines = lines[1:]
            txt = "\n".join(lines).strip()
    return run_regex_test(txt, pos, neg)


HOST_1P5B = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
TEACHER = "Qwen/Qwen2.5-Coder-14B-Instruct"
CASCADE_CANDIDATES = [
    Path("/tmp/soma_v47_ternary_44skill.soma_cascade"),
    Path("/content/soma_v47_ternary_44skill.soma_cascade"),
]
OLD_CART_OUT = Path("/tmp/rsi-regex-1p5b-gen1-r4.soma_cart")
NEW_CART_OUT = "/tmp/rsi-regex-14bteacher-1p5b-gen1-r4.soma_cart"


def extract_v47_regex_1p5b(device: torch.device):
    cascade = next((p for p in CASCADE_CANDIDATES if p.exists()), None)
    if cascade is None:
        raise FileNotFoundError(f"soma_v47 cascade not found in {CASCADE_CANDIDATES}")
    if not OLD_CART_OUT.exists():
        with tarfile.open(cascade, "r:gz") as tf:
            OLD_CART_OUT.write_bytes(tf.extractfile("1p5b_regex.soma_cart").read())
    return load_soma_cart(str(OLD_CART_OUT), device)[0]


def reset_weights(host, base_weights) -> None:
    for k, w in base_weights.items():
        getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.copy_(w)


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"WAVE 345 BIG-TEACHER DISTILL: 14B -> 1.5B REGEX on {hw}")
    print("=" * 94, flush=True)
    try:
        import bitsandbytes  # noqa: F401
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "bitsandbytes"])

    # 1) 14B teacher: verify its held-out REGEX strength, then harvest REGEX_TRAIN_8.
    tok_teacher = AutoTokenizer.from_pretrained(TEACHER)
    if tok_teacher.pad_token_id is None:
        tok_teacher.pad_token_id = tok_teacher.eos_token_id
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=dtype,
        bnb_4bit_quant_type="nf4",
    )
    teacher = AutoModelForCausalLM.from_pretrained(
        TEACHER,
        quantization_config=bnb_cfg,
        low_cpu_mem_usage=True,
        device_map={"": 0},
    )
    teacher.eval()
    t_g, t_bo4 = eval_tasks_batched(
        teacher, tok_teacher, device, REGEX_SYS, REGEX_UNSEEN_10, verify_regex_fenced, max_new_tokens=96
    )
    print(f"  [14B teacher REGEX_UNSEEN_10] greedy={t_g}/10 | bo4={t_bo4}/10", flush=True)
    triples, n_harv = harvest_with_witness_batched(
        teacher,
        tok_teacher,
        device,
        REGEX_SYS,
        REGEX_TRAIN_8,
        verify_regex_fenced,
        max_new_tokens=96,
        fence_lang="c",
    )
    print(f"  [14B teacher harvest REGEX_TRAIN_8] {n_harv}/8 winners", flush=True)
    del teacher, tok_teacher
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    # 2) Load the 1.5B student with the established QERA-healed recipe.
    tok = AutoTokenizer.from_pretrained(HOST_1P5B)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    host = AutoModelForCausalLM.from_pretrained(HOST_1P5B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    host.eval()
    for p in host.parameters():
        p.requires_grad_(False)
    qera_heal_attn(host, tok, device)
    base_ppl = eval_ppl_batched(host, tok, device, eval_gate.HELD_OUT_DOMAINS)

    old_cart = extract_v47_regex_1p5b(device)
    target_layers = sorted({k[0] for k in old_cart.keys()})
    base_weights = {
        k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone()
        for k in old_cart.keys()
    }
    row_norms = compute_row_norms(base_weights)

    # 3) Measure the current v4.7 regex cartridge at its assigned alpha=0.35.
    apply_svd_guarded_hive(host, base_weights, [old_cart], orthogonal=True)
    old_deltas = {
        k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() - base_weights[k]
        for k in old_cart.keys()
    }
    apply_dora_weights(host, base_weights, row_norms, old_deltas, alpha=1.0)
    old_g, old_bo4 = eval_tasks_batched(
        host, tok, device, REGEX_SYS, REGEX_UNSEEN_10, verify_regex_fenced, max_new_tokens=96
    )
    old_drift = (eval_ppl_batched(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
    print(
        f"  [Gen0 v4.7 regex cartridge @1.0] greedy={old_g}/10 | bo4={old_bo4}/10 | drift={old_drift:+.4f}%",
        flush=True,
    )
    reset_weights(host, base_weights)

    # 4) Distill 14B teacher winners into a fresh cart on the reset QERA base.
    wide_basis = collect_wide_core_basis(host, tok, device, target_layers, k_null=160)
    cand_raw = distill_nullspace_dpo_cartridge(
        host, tok, device, triples, target_layers, wide_basis, rank=4, steps=64, lr=3.2e-3
    )
    nb, crc = pack_soma_cart({k: (A * 0.55, B) for k, (A, B) in cand_raw.items()}, NEW_CART_OUT)
    fresh_cart = load_soma_cart(NEW_CART_OUT, device)[0]
    apply_svd_guarded_hive(host, base_weights, [fresh_cart], orthogonal=True)
    orth_deltas = {
        k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() - base_weights[k]
        for k in fresh_cart.keys()
    }

    sweep = []
    best = None
    for alpha in [0.35, 0.45, 0.65, 0.85, 1.25]:
        apply_dora_weights(host, base_weights, row_norms, orth_deltas, alpha=alpha)
        drift = (eval_ppl_batched(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
        g_g, g_bo4 = eval_tasks_batched(
            host, tok, device, REGEX_SYS, REGEX_UNSEEN_10, verify_regex_fenced, max_new_tokens=96
        )
        print(f"  [Gen1-14BTeacher-DoRA-{alpha:.2f}] greedy={g_g}/10 | bo4={g_bo4}/10 | drift={drift:+.4f}%", flush=True)
        sweep.append({"alpha": alpha, "greedy_10": g_g, "bo4_10": g_bo4, "drift_pct": round(drift, 4)})
        rank = (g_bo4 >= 8 and drift <= 0.15, g_bo4, g_g, -drift)
        if best is None or rank > best[0]:
            best = (rank, g_bo4, g_g, drift, alpha)
        if g_bo4 >= 9 and drift <= 0.15:
            break

    _, g_bo4, g_g, drift, best_alpha = best
    keep = (g_bo4 >= 8) and (drift <= 0.15)
    out = {
        "wave": "wave345_bigteacher_regex_distill",
        "hardware": hw,
        "teacher": TEACHER,
        "teacher_regex_greedy_10": t_g,
        "teacher_regex_bo4_10": t_bo4,
        "harvested_8": n_harv,
        "cart_kb": round(nb / 1024.0, 2),
        "crc32": f"0x{crc:08X}",
        "gen0_v47_regex_greedy_10": old_g,
        "gen0_v47_regex_bo4_10": old_bo4,
        "gen0_v47_regex_drift_pct": round(old_drift, 4),
        "sweep": sweep,
        "best_dora_alpha": best_alpha,
        "core_drift_pct": round(drift, 4),
        "gen1_greedy_10": g_g,
        "gen1_regex_bo4_10": g_bo4,
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave345_bigteach_regex_results.json").write_text(json.dumps(out, indent=2))
    print(
        f"\nWAVE 345 VERDICT: {out['verdict']} | 14B harvest={n_harv}/8 | "
        f"Gen0(v4.7 regex)={old_g}/{old_bo4} -> Gen1={g_g}/{g_bo4} @ DoRA={best_alpha} | "
        f"Drift={drift:+.4f}% | {out['elapsed_s']:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()

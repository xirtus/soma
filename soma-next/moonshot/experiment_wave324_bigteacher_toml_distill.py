#!/usr/bin/env python3
"""experiment_wave324_bigteacher_toml_distill.py — Wave 324:

Big-Teacher Escalation for Skill #22 `toml_py`: 32B -> 1.5B:
  - Teacher: Qwen2.5-Coder-32B-Instruct (NF4 4-bit), batch-1 eval and sequential
    witness harvest to fit the 22 GB L4.
  - Student: QERA-healed 1.5B + existing v4.7 TOML cartridge baseline at alpha 0.85.
  - Harvests CFG_TRAIN_8 winners; distills a fresh rank-4 cartridge (64 steps,
    lr=3.2e-3); sweeps DoRA alpha [0.35, 0.45, 0.65, 0.85, 1.25].
  - Keep Gate: `gen1_toml_bo4_10 >= 8/10` AND `core_drift_pct <= +0.15%`.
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
from experiment_wave146_toml_parser_rsi import CFG_SYS, CFG_TRAIN_8, CFG_UNSEEN_10  # noqa: E402
from experiment_wave166_toml_fenced_rlef import run_py_fenced_test  # noqa: E402
from soma_v2_engine import (  # noqa: E402
    apply_dora_weights,
    compute_row_norms,
    eval_ppl_batched,
    eval_tasks_batched,
    harvest_with_witness_batched,
)

HOST_1P5B = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
TEACHER = "Qwen/Qwen2.5-Coder-32B-Instruct"
CASCADE_CANDIDATES = [
    Path("/tmp/soma_v47_ternary_44skill.soma_cascade"),
    Path("/content/soma_v47_ternary_44skill.soma_cascade"),
]
OLD_CART_OUT = Path("/tmp/rsi-toml-1p5b-v47.soma_cart")
NEW_CART_OUT = "/tmp/rsi-toml-32bteacher-1p5b-gen1-r4.soma_cart"


def extract_v47_toml_1p5b(device: torch.device):
    cascade = next((p for p in CASCADE_CANDIDATES if p.exists()), None)
    if cascade is None:
        raise FileNotFoundError(f"soma_v47 cascade not found in {CASCADE_CANDIDATES}")
    if not OLD_CART_OUT.exists():
        with tarfile.open(cascade, "r:gz") as tf:
            OLD_CART_OUT.write_bytes(tf.extractfile("1p5b_toml_py.soma_cart").read())
    return load_soma_cart(str(OLD_CART_OUT), device)[0]


def reset_weights(host, base_weights) -> None:
    for k, w in base_weights.items():
        getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.copy_(w)


def eval_tasks_chunked(model, tok, device, sys_prompt, tasks, verifier, max_new_tokens=220, chunk_size=1):
    """Evaluate a task list one small chunk at a time for a 32B NF4 teacher on L4."""
    greedy = 0
    bo4 = 0
    for start in range(0, len(tasks), chunk_size):
        g, b = eval_tasks_batched(
            model, tok, device, sys_prompt, tasks[start:start + chunk_size], verifier,
            max_new_tokens=max_new_tokens,
        )
        greedy += g
        bo4 += b
    return greedy, bo4


@torch.no_grad()
def harvest_teacher_sequential(model, tok, device, sys_prompt, train_tasks, verifier, max_new_tokens=280, fence_lang="python"):
    """Memory-safe WITNESS harvest: greedy -> repaired greedy -> 4 one-at-a-time samples."""
    old_side = tok.padding_side
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    triples = []
    seen = set()
    for idx, (prompt, tcode) in enumerate(train_tasks):
        p_txt = tok.apply_chat_template(
            [{"role": "system", "content": sys_prompt}, {"role": "user", "content": prompt}],
            tokenize=False, add_generation_prompt=True,
        )
        inp = tok(p_txt, return_tensors="pt").to(device)
        in_len = inp["input_ids"].shape[1]
        out_g = model.generate(
            **inp, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.eos_token_id
        )
        cand0 = tok.decode(out_g[0, in_len:], skip_special_tokens=True)
        ok, err = verifier(cand0, tcode)
        if ok:
            seen.add(idx)
            triples.append((p_txt, cand0, f"```{fence_lang}\n{cand0}\n```"))
            print(f"  [teacher {idx+1}/8] greedy PASS", flush=True)
            continue
        fix_p = tok.apply_chat_template(
            [{"role": "system", "content": sys_prompt}, {"role": "user", "content": f"{prompt}\n\nFix failure:\n{err[:220]}"}],
            tokenize=False, add_generation_prompt=True,
        )
        inp_f = tok(fix_p, return_tensors="pt").to(device)
        in_f = inp_f["input_ids"].shape[1]
        out_f = model.generate(
            **inp_f, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.eos_token_id
        )
        cand_f = tok.decode(out_f[0, in_f:], skip_special_tokens=True)
        ok_f, _err_f = verifier(cand_f, tcode)
        if ok_f:
            seen.add(idx)
            triples.append((fix_p, cand_f, cand0))
            print(f"  [teacher {idx+1}/8] witness repair PASS", flush=True)
            continue
        passed = False
        for k in range(4):
            out_s = model.generate(
                **inp, max_new_tokens=max_new_tokens, do_sample=True, temperature=0.58,
                top_p=0.92, pad_token_id=tok.eos_token_id,
            )
            cand_s = tok.decode(out_s[0, in_len:], skip_special_tokens=True)
            ok_s, _err_s = verifier(cand_s, tcode)
            if ok_s:
                seen.add(idx)
                triples.append((p_txt, cand_s, cand0))
                passed = True
                print(f"  [teacher {idx+1}/8] sampled PASS (attempt {k+1})", flush=True)
                break
        if not passed:
            print(f"  [teacher {idx+1}/8] MISS", flush=True)
    tok.padding_side = old_side
    return triples, len(seen)


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"WAVE 324 BIG-TEACHER DISTILL: 32B -> 1.5B TOML_PY on {hw}")
    print("=" * 94, flush=True)
    try:
        import bitsandbytes  # noqa: F401
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "bitsandbytes"])

    # 1) 32B teacher: verify its held-out TOML strength, then harvest CFG_TRAIN_8.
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
    t_g, t_bo4 = eval_tasks_chunked(
        teacher, tok_teacher, device, CFG_SYS, CFG_UNSEEN_10, run_py_fenced_test,
        max_new_tokens=220, chunk_size=1,
    )
    print(f"  [32B teacher CFG_UNSEEN_10] greedy={t_g}/10 | bo4={t_bo4}/10", flush=True)
    triples, n_harv = harvest_teacher_sequential(
        teacher, tok_teacher, device, CFG_SYS, CFG_TRAIN_8, run_py_fenced_test,
        max_new_tokens=280, fence_lang="python",
    )
    print(f"  [32B teacher harvest CFG_TRAIN_8] {n_harv}/8 winners", flush=True)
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

    old_cart = extract_v47_toml_1p5b(device)
    target_layers = sorted({k[0] for k in old_cart.keys()})
    base_weights = {
        k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone()
        for k in old_cart.keys()
    }
    row_norms = compute_row_norms(base_weights)

    # 3) Measure the current v4.7 TOML cartridge at its assigned alpha=0.85.
    apply_svd_guarded_hive(host, base_weights, [old_cart], orthogonal=True)
    old_deltas = {
        k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() - base_weights[k]
        for k in old_cart.keys()
    }
    apply_dora_weights(host, base_weights, row_norms, old_deltas, alpha=0.85)
    old_g, old_bo4 = eval_tasks_batched(
        host, tok, device, CFG_SYS, CFG_UNSEEN_10, run_py_fenced_test, max_new_tokens=220
    )
    old_drift = (eval_ppl_batched(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
    print(
        f"  [Gen0 v4.7 TOML cartridge @0.85] greedy={old_g}/10 | bo4={old_bo4}/10 | drift={old_drift:+.4f}%",
        flush=True,
    )
    reset_weights(host, base_weights)

    # 4) Distill 32B teacher winners into a fresh cart on the reset QERA base.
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
            host, tok, device, CFG_SYS, CFG_UNSEEN_10, run_py_fenced_test, max_new_tokens=220
        )
        print(f"  [Gen1-32BTeacher-DoRA-{alpha:.2f}] greedy={g_g}/10 | bo4={g_bo4}/10 | drift={drift:+.4f}%", flush=True)
        sweep.append({"alpha": alpha, "greedy_10": g_g, "bo4_10": g_bo4, "drift_pct": round(drift, 4)})
        rank = (g_bo4 >= 8 and drift <= 0.15, g_bo4, g_g, -drift)
        if best is None or rank > best[0]:
            best = (rank, g_bo4, g_g, drift, alpha)
        if g_bo4 >= 9 and drift <= 0.15:
            break

    _, g_bo4, g_g, drift, best_alpha = best
    keep = (g_bo4 >= 8) and (drift <= 0.15)
    out = {
        "wave": "wave324_bigteacher_toml32b_distill",
        "hardware": hw,
        "teacher": TEACHER,
        "teacher_toml_greedy_10": t_g,
        "teacher_toml_bo4_10": t_bo4,
        "harvested_8": n_harv,
        "cart_kb": round(nb / 1024.0, 2),
        "crc32": f"0x{crc:08X}",
        "gen0_v47_toml_greedy_10": old_g,
        "gen0_v47_toml_bo4_10": old_bo4,
        "gen0_v47_toml_drift_pct": round(old_drift, 4),
        "sweep": sweep,
        "best_dora_alpha": best_alpha,
        "core_drift_pct": round(drift, 4),
        "gen1_greedy_10": g_g,
        "gen1_toml_bo4_10": g_bo4,
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave324_bigteach_toml32b_results.json").write_text(json.dumps(out, indent=2))
    print(
        f"\nWAVE 324 VERDICT: {out['verdict']} | 32B harvest={n_harv}/8 | "
        f"Gen0(v4.7 TOML)={old_g}/{old_bo4} -> Gen1={g_g}/{g_bo4} @ DoRA={best_alpha} | "
        f"Drift={drift:+.4f}% | {out['elapsed_s']:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()

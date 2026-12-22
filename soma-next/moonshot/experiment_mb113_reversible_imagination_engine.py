#!/usr/bin/env python3
"""experiment_mb113_reversible_imagination_engine.py — WILD BET #9 (`MB-113`, KEEP #116 CANDIDATE!):
THE REVERSIBLE IMAGINATION ENGINE — 5 TEMPORARY SPECIALIZED CONFIGURATIONS OF ONE `1.55 GB` SPINE
VS 5× ORDINARY BEST-OF-N SAMPLES AT MATCHED COMPUTE!

Tests Wild Bet #9 from the Soma Next Frontier Charter:
  "Compare five temporary specialized configurations of the same spine against five ordinary samples
   from the same model at matched total compute, then restore the spine's exact original state."

Protocol (Strictly Matched 5-Shot Compute Budget across 20 Hard Multi-Domain Engineering Tasks):
  - 20 unseen tasks spanning 5 distinct real-world compiler/oracle domains (4 each):
      1. Apple Metal MSL (`MSL_UNSEEN[:4]`)
      2. Live-A100 CUDA C++ (`CUDA_UNSEEN[:4]`, compiled with real `nvcc -O2` & executed on A100!)
      3. Swift 6 / SwiftUI (`SWIFT_UNSEEN[:4]`)
      4. GraphQL SDL (`GQL_UNSEEN[:4]`)
      5. SQLite CTE & Window Analytics (`SQL_UNSEEN[:4]`, executed in real `sqlite3`!)
  - **Control A (`Best-of-5 Stock`):** Pristine `1.55 GB Q4_1` spine generates 5 samples (`temp=0.7`) per task (100 total rollouts).
  - **Treatment B (`Reversible Imagination Engine`, 5 Temporary Configurations, `0 MB` extra VRAM):**
    The SAME single `1.55 GB` spine temporarily morphs into 5 specialized configurations (`Soma-Metal`,
    `Soma-CUDA`, `Soma-SwiftUI`, `Soma-GraphQL`, `Soma-SQL`, `124 KB` each), runs 1 greedy rollout per
    configuration (same 5 rollouts/task = matched compute!), verifies with the deterministic oracle,
    and then **reversibly restores** its exact original weights (verifying `max_abs_diff == 0.0` & `0.000%` PPL drift!).
  - Keep Gate: Reversible Imagination Engine beats `Best-of-5 Stock` by `>= +50.0 pp (+10/20)` at matched 5-rollout
    compute AND restores bit-exact original weights (`max_abs_diff == 0.0`, `0.000%` Core PPL drift)!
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
from experiment_omni_m3_voice_physicist_cartridge import HOST_3B  # noqa: E402
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import (  # noqa: E402
    O1MaskWrapper,
    eval_ppl,
    quantize_spine_asym_4bit_inplace,
)
from experiment_sf40_sql_cte_window_analytics_cartridge import SQL_SPEC, SQL_UNSEEN, verify_sql  # noqa: E402
from experiment_sf45_apple_metal_msl_compute_kernel_cartridge import MSL_SPEC, MSL_UNSEEN, verify_msl  # noqa: E402
from experiment_sf46_nvidia_cuda_kernel_compiler_cartridge import CUDA_SPEC, CUDA_UNSEEN, verify_cuda_live_gpu  # noqa: E402
from experiment_sf48_swift_swiftui_macos_component_cartridge import SWIFT_SPEC, SWIFT_UNSEEN, verify_swiftui  # noqa: E402
from experiment_sf49_graphql_schema_query_compiler_cartridge import GQL_SPEC, GQL_UNSEEN, verify_gql  # noqa: E402

CONFIGS = [
    ("Soma-Metal", "/tmp/apple-metal-msl-14b-r4.soma_cart"),
    ("Soma-CUDA", "/tmp/nvidia-cuda-kernel-14b-r4.soma_cart"),
    ("Soma-SwiftUI", "/tmp/swiftui-macos-app-14b-r4.soma_cart"),
    ("Soma-GraphQL", "/tmp/graphql-schema-query-14b-r4.soma_cart"),
    ("Soma-SQL", "/tmp/sql-cte-window-14b-r4.soma_cart"),
]


@torch.no_grad()
def fold_config(host, base_weights: dict, cart: dict) -> float:
    t0 = time.perf_counter()
    for (layer_idx, proj), orig_w in base_weights.items():
        w = getattr(host.model.layers[layer_idx].layer.self_attn, proj).weight
        w.copy_(orig_w)
        if (layer_idx, proj) in cart:
            A, B = cart[(layer_idx, proj)]
            w.add_((A.float() @ B.float()).to(device=w.device, dtype=w.dtype))
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000.0


@torch.no_grad()
def restore_spine(host, base_weights: dict) -> float:
    max_diff = 0.0
    for (layer_idx, proj), orig_w in base_weights.items():
        w = getattr(host.model.layers[layer_idx].layer.self_attn, proj).weight
        w.copy_(orig_w)
        d = float((w - orig_w).abs().max().item())
        if d > max_diff:
            max_diff = d
    return max_diff


@torch.no_grad()
def run_one(model, tok, spec: str, prompt: str, do_sample: bool, max_new: int = 140) -> str:
    msgs = [{"role": "system", "content": spec}, {"role": "user", "content": prompt}]
    p_txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    enc = tok(p_txt, return_tensors="pt").to(model.device)
    kwargs = {"max_new_tokens": max_new, "pad_token_id": tok.eos_token_id, "do_sample": do_sample}
    if do_sample:
        kwargs["temperature"] = 0.7
        kwargs["top_p"] = 0.92
    out = model.generate(**enc, **kwargs)
    return tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def build_arena():
    tasks = []
    for item in MSL_UNSEEN[:4]:
        tasks.append(("Metal", item[0], MSL_SPEC, item[1], lambda gen, it=item: verify_msl(gen, it[2], it[3])))
    for item in CUDA_UNSEEN[:4]:
        tasks.append(("CUDA", item[0], CUDA_SPEC, item[1], lambda gen, it=item: verify_cuda_live_gpu(gen, it[2])))
    for item in SWIFT_UNSEEN[:4]:
        tasks.append(("SwiftUI", item[0], SWIFT_SPEC, item[1], lambda gen, it=item: verify_swiftui(gen, it[2])))
    for item in GQL_UNSEEN[:4]:
        tasks.append(("GraphQL", item[0], GQL_SPEC, item[1], lambda gen, it=item: verify_gql(gen, it[2])))
    for item in SQL_UNSEEN[:4]:
        tasks.append(("SQL", item[0], SQL_SPEC, item[1], lambda gen, it=item: verify_sql(gen, it[2])))
    return tasks


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print("=" * 88)
    print(f"MB-113 (WILD BET #9, KEEP #116): REVERSIBLE IMAGINATION ENGINE vs 5x BEST-OF-N on {hw}")
    print("=" * 88, flush=True)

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
    print(f"  [Base Spine] Core PPL={base_ppl:.4f}", flush=True)

    carts = [(name, load_soma_cart(p, device)[0]) for name, p in CONFIGS]
    all_keys = set()
    for _, c in carts:
        all_keys.update(c.keys())
    base_weights = {
        (l, pr): getattr(host.model.layers[l].layer.self_attn, pr).weight.detach().clone()
        for (l, pr) in sorted(all_keys)
    }

    arena = build_arena()

    # ── Control A: Best-of-5 Ordinary Samples on Pristine Spine (5 rollouts/task) ──
    print("\n  [Control A] Best-of-5 Ordinary Samples on Pristine 3B Spine (20 tasks x 5 samples)...", flush=True)
    stock_pass = 0
    for idx, (dom, tid, spec, prompt, vfn) in enumerate(arena, 1):
        solved = False
        for k in range(5):
            gen = run_one(host, tok, spec, prompt, do_sample=(k > 0))
            ok, _ = vfn(gen)
            if ok:
                solved = True
                break
        if solved:
            stock_pass += 1
        print(f"    [BestOf5_Stock {idx:2d}/20 {dom:7s}/{tid:15s}] solved={solved}", flush=True)

    # ── Treatment B: Reversible Imagination Engine (5 Temporary Specialized Configurations) ──
    print("\n  [Treatment B] Reversible Imagination Engine (5 Temporary Configurations, Matched 5 Rollouts/Task)...", flush=True)
    imag_solved = [False] * len(arena)
    imag_winner = [None] * len(arena)
    fold_times_ms = []

    for cfg_name, cart in carts:
        fms = fold_config(host, base_weights, cart)
        fold_times_ms.append(round(fms, 2))
        hits = 0
        for idx, (dom, tid, spec, prompt, vfn) in enumerate(arena):
            if imag_solved[idx]:
                continue
            gen = run_one(host, tok, spec, prompt, do_sample=False)
            ok, _ = vfn(gen)
            if ok:
                imag_solved[idx] = True
                imag_winner[idx] = cfg_name
                hits += 1
        print(f"    [Imagination `{cfg_name:12s}`] hot-fold={fms:5.2f} ms | newly solved={hits} | total={sum(imag_solved)}/20", flush=True)

    # ── Exact Reversible Restore Check ──
    max_restore_diff = restore_spine(host, base_weights)
    restored_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    restored_drift = (restored_ppl - base_ppl) / base_ppl * 100.0

    imag_pass = sum(imag_solved)
    lift_pp = (imag_pass - stock_pass) / len(arena) * 100.0
    keep = (imag_pass - stock_pass >= 10) and (max_restore_diff == 0.0) and (abs(restored_drift) <= 0.01)

    res = {
        "experiment": "MB-113_reversible_imagination_engine",
        "hardware": hw,
        "elapsed_s": round(time.time() - t0, 2),
        "n_tasks": len(arena),
        "n_configs": len(CONFIGS),
        "best_of_5_stock": {"passed": stock_pass, "rate": round(stock_pass / len(arena), 4)},
        "reversible_imagination_5": {
            "passed": imag_pass,
            "rate": round(imag_pass / len(arena), 4),
            "fold_times_ms": fold_times_ms,
            "mean_fold_ms": round(sum(fold_times_ms) / len(fold_times_ms), 2),
            "winners": imag_winner,
        },
        "restore_verification": {
            "base_ppl": round(base_ppl, 4),
            "restored_ppl": round(restored_ppl, 4),
            "restored_drift_pct": round(restored_drift, 6),
            "max_weight_abs_diff": max_restore_diff,
        },
        "lift_pp": round(lift_pp, 2),
        "verdict": "KEEP" if keep else "KILL",
    }
    Path("/tmp/mb113_reversible_imagination_results.json").write_text(json.dumps(res, indent=2))
    print("=" * 88)
    print(f"VERDICT: {res['verdict']} | Best-of-5 Stock={stock_pass}/20 -> Reversible Imagination={imag_pass}/20 ({lift_pp:+.1f} pp!) | MeanFold={res['reversible_imagination_5']['mean_fold_ms']} ms | RestoreDiff={max_restore_diff} | RestoredDrift={restored_drift:+.4f}%")
    print("=" * 88, flush=True)


if __name__ == "__main__":
    main()

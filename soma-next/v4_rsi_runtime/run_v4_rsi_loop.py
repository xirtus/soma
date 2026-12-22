#!/usr/bin/env python3
"""Closed-Loop Soma-Core v4 RSI Benchmark Runner (Real `rustc --test` Execution).

Benchmarks:
  1. Static Baseline Spine (Gen 0, naive Bo8 rustc, no .handbook clamp, no Imagination, no Silent-DOF fold)
  2. Closed-Loop Soma-Core v4 RSI Engine across 6 sequential generations (Gen 1 -> Gen 6):
     - <1 ms ProtoJepaHyperNet + Forward-Only Sylvester Hadamard-8 ZO
     - Zero-KV .handbook Eidetic Symbol Clamp
     - <1 ms Latent Imagination Patch Rehearsal (early-stop-on-pass rustc)
     - Real `rustc --test` Verifier Gate
     - Silent-DOF Nesterov Muon + Active LLM-JEPA 4-bit Living-Spine Fold (0 runtime adapters!)
  3. Post-Evolution Verification:
     - Re-tests all 6 evolved generation tasks (proving permanent Living-Spine retention!)
     - Tests all 4 strictly held-out transfer tasks (Gen 0 vs Gen 6 Spine + online-trained organs!)
     - Measures exact Core Regression PPL & real `rustc` pass rate on the 2 Core tasks!
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from soma_v4_engine import SomaV4RSIEngine  # noqa: E402
from tasks_rustc import ALL_TASKS, RustTask, _extract_fn_body, verify_rust_candidate  # noqa: E402


def eval_split_static(engine: SomaV4RSIEngine, tasks: List[RustTask], n_bo: int = 8) -> Dict:
    """Evaluate tasks with static unadapted Spine & naive sequential rustc (no early-stop imagination)."""
    greedy_pass = 0
    bo_pass = 0
    total_rustc_calls = 0
    total_rustc_ms = 0.0
    rows = []
    for t in tasks:
        cands, _ = engine.sample_candidates(t.prompt, n_candidates=n_bo, use_handbook_clamp=False, coords=None)
        g_ok = False
        any_ok = False
        calls_used = 0
        for idx, c in enumerate(cands):
            ok_c, ok_t, ms = verify_rust_candidate(t.prompt, c, t.tests)
            calls_used += 1
            total_rustc_calls += 1
            total_rustc_ms += ms
            if idx == 0 and ok_c and ok_t:
                g_ok = True
            if ok_c and ok_t:
                any_ok = True
                break  # fair early-stop-on-pass for naive order too!
        if g_ok:
            greedy_pass += 1
        if any_ok:
            bo_pass += 1
        rows.append({
            "task_id": t.task_id,
            "greedy_pass": g_ok,
            "bo_pass": any_ok,
            "naive_rustc_calls": calls_used,
            "ref_ppl": round(engine.eval_ppl(t.prompt + t.reference), 4),
        })
    return {
        "greedy_pass": greedy_pass,
        "bo_pass": bo_pass,
        "total_tasks": len(tasks),
        "greedy_pass_pct": round(greedy_pass / len(tasks) * 100.0, 1),
        "bo_pass_pct": round(bo_pass / len(tasks) * 100.0, 1),
        "total_rustc_calls": total_rustc_calls,
        "mean_rustc_calls": round(total_rustc_calls / len(tasks), 2),
        "total_rustc_ms": round(total_rustc_ms, 1),
        "mean_ref_ppl": round(float(np.mean([r["ref_ppl"] for r in rows])), 4),
        "rows": rows,
    }


def run_closed_loop_v4():
    t_start = time.time()
    model_id = os.environ.get("V4_MODEL", "Qwen/Qwen2.5-Coder-0.5B")
    n_bo = int(os.environ.get("V4_BO_N", "8"))
    print(f"[Soma-v4-RSI] Initializing engine: model={model_id} BoN={n_bo}", flush=True)

    engine = SomaV4RSIEngine(model_id=model_id)
    gen_tasks = [t for t in ALL_TASKS if t.split == "gen"]
    held_tasks = [t for t in ALL_TASKS if t.split == "held_out"]
    core_tasks = [t for t in ALL_TASKS if t.split == "core"]

    # Anchor Silent-DOF Core Subspace on Core Regression prompts + references
    core_texts = [t.prompt + t.reference for t in core_tasks]
    engine.anchor_core_silent_dof(core_texts, protect_rank=16)
    base_core_ppl = float(np.mean([engine.eval_ppl(txt) for txt in core_texts]))
    print(f"[Soma-v4-RSI] Device={engine.device} | Base Core PPL={base_core_ppl:.4f}", flush=True)

    # 1. Static Baseline Evaluation (Gen 0) on Gen + Held-Out
    print("[Soma-v4-RSI] Phase 1: Evaluating Static Gen-0 Baseline (Naive Bo8 rustc)...", flush=True)
    base_gen = eval_split_static(engine, gen_tasks, n_bo=n_bo)
    base_held = eval_split_static(engine, held_tasks, n_bo=n_bo)
    print(
        f"  [Gen-0 Static] Gen Tasks: Greedy={base_gen['greedy_pass']}/{len(gen_tasks)} Bo8={base_gen['bo_pass']}/{len(gen_tasks)} "
        f"(mean {base_gen['mean_rustc_calls']} rustc/task, PPL={base_gen['mean_ref_ppl']}) | "
        f"Held-Out: Greedy={base_held['greedy_pass']}/{len(held_tasks)} Bo8={base_held['bo_pass']}/{len(held_tasks)} "
        f"(mean {base_held['mean_rustc_calls']} rustc/task, PPL={base_held['mean_ref_ppl']})",
        flush=True,
    )

    # 2. Closed-Loop 6-Generation Autonomous RSI Evolution!
    print("[Soma-v4-RSI] Phase 2: Running 6-Generation Closed-Loop Soma-Core v4 RSI...", flush=True)
    gen_logs = []
    v4_gen_bo_pass = 0
    v4_gen_imag_calls = 0
    v4_gen_naive_calls = 0

    for g_idx, task in enumerate(gen_tasks, 1):
        # Step A: <1 ms Zero-Step Hypernet + Forward-Only Sylvester Hadamard-8 ZO
        coords, hyper_ms, zo_ms = engine.adapt_zero_backprop(task.prompt, zo_rounds=1)

        # Step B: Sample Bo8 candidates with 16B coords + .handbook Eidetic Symbol Clamp
        cands, nlls = engine.sample_candidates(task.prompt, n_candidates=n_bo, use_handbook_clamp=True, coords=coords)

        # Step C: <1 ms Latent Imagination Rehearsal ranking all 8 patches
        ranked_idxs, z_cands, z_p, s_feats, imag_ms = engine.imagine_and_rank(task.prompt, cands, nlls)

        # Step D: Real `rustc --test` Verifier Gate (check Imagination-ranked order & also collect labels for online critic)
        imag_calls = 0
        winning_body = None
        winning_idx = None
        cand_results = {}
        for rank_pos, cid in enumerate(ranked_idxs):
            ok_c, ok_t, ms = verify_rust_candidate(task.prompt, cands[cid], task.tests)
            passed = ok_c and ok_t
            cand_results[cid] = passed
            if winning_body is None:
                imag_calls += 1
                if passed:
                    winning_body = _extract_fn_body(cands[cid])
                    winning_idx = cid
            # Collect at least 1 negative + 1 positive (up to 3 total checks) to train online Imagination Critic
            if winning_body is not None and len(cand_results) >= 3 and any(not v for v in cand_results.values()):
                break

        # Compute what naive unranked order (0..7) would have needed on the exact same candidates
        naive_calls = n_bo
        for cid in range(n_bo):
            if cid not in cand_results:
                ok_c, ok_t, _ = verify_rust_candidate(task.prompt, cands[cid], task.tests)
                cand_results[cid] = ok_c and ok_t
            if cand_results[cid]:
                naive_calls = cid + 1
                break

        v4_gen_imag_calls += imag_calls
        v4_gen_naive_calls += naive_calls

        # Step E: Permanent Silent-DOF Muon + Active LLM-JEPA 4-bit Living-Spine Fold on verified win!
        fold_ms = 0.0
        greedy_locked = False
        fold_steps = 0
        if winning_body is not None:
            v4_gen_bo_pass += 1
            fold_ms, greedy_locked, fold_steps = engine.fold_verified_win_silent_dof(
                task.prompt, winning_body, tests=task.tests, max_steps=24
            )

        # Step F: Online Self-Upgrade of ProtoJepaHyperNet & LatentImaginationCritic
        online_records = [(z_cands[cid], s_feats[cid], 1.0 if p else 0.0) for cid, p in cand_results.items()]
        engine.update_online_organs(z_p, coords, online_records)

        cur_core_ppl = float(np.mean([engine.eval_ppl(txt) for txt in core_texts]))
        core_drift_pct = (cur_core_ppl - base_core_ppl) / base_core_ppl * 100.0

        log_row = {
            "gen": g_idx,
            "task_id": task.task_id,
            "passed_rustc": winning_body is not None,
            "imag_rustc_calls": imag_calls,
            "naive_rustc_calls": naive_calls,
            "hypernet_ms": round(hyper_ms, 4),
            "zo_ms": round(zo_ms, 1),
            "imagination_ms": round(imag_ms, 4),
            "silent_dof_fold_ms": round(fold_ms, 1),
            "core_ppl": round(cur_core_ppl, 4),
            "core_drift_pct": round(core_drift_pct, 2),
        }
        gen_logs.append(log_row)
        print(
            f"  [Gen {g_idx}] {task.task_id:18s} | PASS={log_row['passed_rustc']!s:5s} | "
            f"Imag={imag_calls} vs Naive={naive_calls} rustc | Hyper={hyper_ms:.3f}ms Imag={imag_ms:.3f}ms Fold={fold_ms:.0f}ms | "
            f"CoreDrift={core_drift_pct:+.2f}%",
            flush=True,
        )

    # 3. Post-Evolution Verification (Gen 6 Living Spine, ZERO Runtime Adapters!)
    print("[Soma-v4-RSI] Phase 3: Post-Evolution Retention & Strictly Held-Out Transfer (0 Adapters!)...", flush=True)
    post_gen_greedy = 0
    post_gen_ppls = []
    for t in gen_tasks:
        cands, _ = engine.sample_candidates(t.prompt, n_candidates=1, use_handbook_clamp=True, coords=None)
        ok_c, ok_t, _ = verify_rust_candidate(t.prompt, cands[0], t.tests)
        if ok_c and ok_t:
            post_gen_greedy += 1
        post_gen_ppls.append(engine.eval_ppl(t.prompt + t.reference))

    # Held-Out Transfer with Gen-6 Evolved Spine + Online-Trained Hypernet & Imagination Critic!
    post_held_greedy = 0
    post_held_bo = 0
    post_held_imag_calls = 0
    post_held_naive_calls = 0
    post_held_ppls = []
    held_rows = []
    for t in held_tasks:
        coords, hyper_ms, zo_ms = engine.adapt_zero_backprop(t.prompt, zo_rounds=1)
        cands, nlls = engine.sample_candidates(t.prompt, n_candidates=n_bo, use_handbook_clamp=True, coords=coords)
        ranked_idxs, _, _, _, imag_ms = engine.imagine_and_rank(t.prompt, cands, nlls)

        # Greedy pass check
        ok_cg, ok_tg, _ = verify_rust_candidate(t.prompt, cands[0], t.tests)
        g_ok = ok_cg and ok_tg
        if g_ok:
            post_held_greedy += 1

        # Imagination-ranked early-stop pass check
        imag_calls = 0
        bo_ok = False
        tested = {0: g_ok}
        for cid in ranked_idxs:
            imag_calls += 1
            if cid not in tested:
                oc, ot, _ = verify_rust_candidate(t.prompt, cands[cid], t.tests)
                tested[cid] = oc and ot
            if tested[cid]:
                bo_ok = True
                break
        if bo_ok:
            post_held_bo += 1

        naive_calls = n_bo
        for cid in range(n_bo):
            if cid not in tested:
                oc, ot, _ = verify_rust_candidate(t.prompt, cands[cid], t.tests)
                tested[cid] = oc and ot
            if tested[cid]:
                naive_calls = cid + 1
                break

        post_held_imag_calls += imag_calls
        post_held_naive_calls += naive_calls
        ppl_after = engine.eval_ppl(t.prompt + t.reference)
        post_held_ppls.append(ppl_after)
        held_rows.append({
            "task_id": t.task_id,
            "greedy_pass": g_ok,
            "bo_pass": bo_ok,
            "imag_rustc_calls": imag_calls,
            "naive_rustc_calls": naive_calls,
            "hypernet_ms": round(hyper_ms, 4),
            "imagination_ms": round(imag_ms, 4),
            "ref_ppl": round(ppl_after, 4),
        })

    # Core Regression rustc check
    core_pass = 0
    for t in core_tasks:
        cands, _ = engine.sample_candidates(t.prompt, n_candidates=1, use_handbook_clamp=True, coords=None)
        oc, ot, _ = verify_rust_candidate(t.prompt, cands[0], t.tests)
        if oc and ot:
            core_pass += 1
    final_core_ppl = float(np.mean([engine.eval_ppl(txt) for txt in core_texts]))
    final_core_drift_pct = (final_core_ppl - base_core_ppl) / base_core_ppl * 100.0

    total_imag_calls = v4_gen_imag_calls + post_held_imag_calls
    total_naive_calls = v4_gen_naive_calls + post_held_naive_calls
    rustc_saved_pct = (total_naive_calls - total_imag_calls) / max(total_naive_calls, 1) * 100.0
    wall_s = time.time() - t_start

    summary = {
        "model": model_id,
        "device": str(engine.device),
        "bo_n": n_bo,
        "total_wall_s": round(wall_s, 1),
        "gen0_static_baseline": {
            "gen_greedy_pass": f"{base_gen['greedy_pass']}/{len(gen_tasks)}",
            "gen_bo_pass": f"{base_gen['bo_pass']}/{len(gen_tasks)}",
            "gen_mean_ref_ppl": base_gen["mean_ref_ppl"],
            "held_greedy_pass": f"{base_held['greedy_pass']}/{len(held_tasks)}",
            "held_bo_pass": f"{base_held['bo_pass']}/{len(held_tasks)}",
            "held_mean_ref_ppl": base_held["mean_ref_ppl"],
            "held_mean_rustc_calls": base_held["mean_rustc_calls"],
        },
        "gen6_soma_v4_rsi": {
            "gen_online_bo_pass": f"{v4_gen_bo_pass}/{len(gen_tasks)}",
            "gen_post_fold_greedy_pass_0adapters": f"{post_gen_greedy}/{len(gen_tasks)}",
            "gen_post_fold_mean_ref_ppl": round(float(np.mean(post_gen_ppls)), 4),
            "held_greedy_pass": f"{post_held_greedy}/{len(held_tasks)}",
            "held_bo_pass": f"{post_held_bo}/{len(held_tasks)}",
            "held_mean_ref_ppl": round(float(np.mean(post_held_ppls)), 4),
            "held_mean_imag_rustc_calls": round(post_held_imag_calls / len(held_tasks), 2),
            "core_greedy_pass": f"{core_pass}/{len(core_tasks)}",
            "base_core_ppl": round(base_core_ppl, 4),
            "final_core_ppl": round(final_core_ppl, 4),
            "final_core_drift_pct": round(final_core_drift_pct, 2),
            "mean_hypernet_ms": round(float(np.mean([r["hypernet_ms"] for r in gen_logs])), 4),
            "mean_imagination_ms": round(float(np.mean([r["imagination_ms"] for r in gen_logs])), 4),
            "total_imag_rustc_calls": total_imag_calls,
            "total_naive_rustc_calls": total_naive_calls,
            "rustc_calls_saved_vs_naive_pct": round(rustc_saved_pct, 1),
        },
        "gen_logs": gen_logs,
        "held_rows": held_rows,
        "base_gen_detail": base_gen,
        "base_held_detail": base_held,
    }

    out_name = os.environ.get("V4_OUT_JSON", "v4_rsi_results.json")
    out_path = Path(__file__).resolve().parent / out_name
    out_path.write_text(json.dumps(summary, indent=2))
    print("\n================ SOMA-CORE v4 CLOSED-LOOP RSI SUMMARY ================", flush=True)
    print(json.dumps(summary["gen0_static_baseline"], indent=2), flush=True)
    print(json.dumps(summary["gen6_soma_v4_rsi"], indent=2), flush=True)
    print(f"Saved -> {out_path} in {wall_s:.1f}s", flush=True)


if __name__ == "__main__":
    run_closed_loop_v4()

#!/usr/bin/env python3
"""experiment_wave319_big_model_scaling.py — Wave 319:

Big-Model Scaling Bridge (L4 -> A100-80GB): Qwen2.5-Coder 7B, 14B, and 32B
(NF4) on the same 30 unseen C99 tasks as the Wave 317 SOMA-v4.7 duel.

Measures accuracy (greedy + Bo4), peak VRAM, wall time, and Joules via
nvidia-smi.  This fills the 14B/32B branch promised by Wave 307's
detect_gpu_tier() / load_or_build_scaled_cache() scaling study.

On an A100-80GB all three models run.  On L4, 7B/14B run and 32B is attempted
with per-task batching.  Keep Gate: planned models complete without OOM and
larger models are not worse than the 7B baseline on Bo4.
"""
from __future__ import annotations

import gc
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiment_wave155_vec_c99_rsi import VEC_SYS, VEC_UNSEEN_10  # noqa: E402
from experiment_wave207_arena_alloc_c99_rsi import ARENA_SYS, ARENA_UNSEEN_10  # noqa: E402
from experiment_wave275_dsu_graph_c99_rsi import DSU_SYS, DSU_UNSEEN_10  # noqa: E402
from experiment_wave307_100joule_scaling_pareto import EnergyMeter  # noqa: E402
from soma_v2_engine import detect_gpu_tier, eval_tasks_batched, verify_c99_fenced  # noqa: E402

ARMS_30_NAMED = [
    ("vec_c99", VEC_SYS, VEC_UNSEEN_10),
    ("dsu_graph_c99", DSU_SYS, DSU_UNSEEN_10),
    ("arena_alloc_c99", ARENA_SYS, ARENA_UNSEEN_10),
]

ALL_MODELS = [
    ("Qwen2.5-Coder-7B-Instruct", "Qwen/Qwen2.5-Coder-7B-Instruct"),
    ("Qwen2.5-Coder-14B-Instruct", "Qwen/Qwen2.5-Coder-14B-Instruct"),
    ("Qwen2.5-Coder-32B-Instruct", "Qwen/Qwen2.5-Coder-32B-Instruct"),
]


def eval_arm_chunked(model, tok, device, sys_prompt, tasks, chunk_size: int):
    """Evaluate a 10-task arm in bounded batches to fit the active GPU."""
    greedy = 0
    bo4 = 0
    for start in range(0, len(tasks), chunk_size):
        g, b = eval_tasks_batched(
            model,
            tok,
            device,
            sys_prompt,
            tasks[start:start + chunk_size],
            verify_c99_fenced,
            max_new_tokens=220,
        )
        greedy += g
        bo4 += b
    return greedy, bo4


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    tier = detect_gpu_tier()
    hw = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"WAVE 319 `Big-Model Scaling Bridge` on {hw} | tier={tier}")
    print("=" * 94, flush=True)
    if tier["vram_gb"] < 14.0:
        raise RuntimeError(f"Wave 319 requires a GPU with at least 14GB; got {tier}")
    if tier["vram_gb"] >= 70.0:
        planned = ALL_MODELS
        chunk_map = {ALL_MODELS[0][0]: 10, ALL_MODELS[1][0]: 10, ALL_MODELS[2][0]: 5}
        shape = "A100-80GB-class: 7B + 14B + 32B"
    elif tier["vram_gb"] >= 20.0:
        planned = ALL_MODELS
        chunk_map = {ALL_MODELS[0][0]: 10, ALL_MODELS[1][0]: 5, ALL_MODELS[2][0]: 1}
        shape = "L4-24GB-class: 7B + 14B + 32B attempt (32B chunk=1)"
    else:
        planned = ALL_MODELS[:1]
        chunk_map = {ALL_MODELS[0][0]: 10}
        shape = "16GB-class fallback: 7B only"
    try:
        import bitsandbytes  # noqa: F401
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "bitsandbytes"])

    out: Dict[str, object] = {
        "wave": "wave319_big_model_scaling",
        "hardware": hw,
        "gpu_tier": tier,
        "quantization": "bitsandbytes NF4 4-bit, compute dtype=" + str(dtype),
        "shape": shape,
        "planned_models": [key for key, _ in planned],
        "tasks_30": ["vec_c99", "dsu_graph_c99", "arena_alloc_c99"],
        "models": {},
    }
    result_path = Path("/tmp/wave319_bigmodel_results.json")

    for key, model_name in planned:
        print(f"\n--- Loading {key} ({model_name}) ---", flush=True)
        model = None
        tok = None
        torch.cuda.reset_peak_memory_stats()
        t_load = time.time()
        try:
            tok = AutoTokenizer.from_pretrained(model_name)
            if tok.pad_token_id is None:
                tok.pad_token_id = tok.eos_token_id
            bnb_cfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=dtype,
                bnb_4bit_quant_type="nf4",
            )
            model = AutoModelForCausalLM.from_pretrained(
                model_name,
                quantization_config=bnb_cfg,
                low_cpu_mem_usage=True,
                device_map={"": 0},
            )
            model.eval()
            load_s = round(time.time() - t_load, 2)
            load_vram = round(torch.cuda.max_memory_allocated() / 1024**3, 2)
            print(f"  loaded in {load_s}s | load_peak_vram={load_vram} GB", flush=True)

            torch.cuda.reset_peak_memory_stats()
            totals = {"greedy_30": 0, "bo4_30": 0}
            per_arm: Dict[str, Dict[str, int]] = {}
            chunk_size = chunk_map[key]
            with EnergyMeter() as em:
                for arm_name, sys_prompt, tasks in ARMS_30_NAMED:
                    g, b = eval_arm_chunked(
                        model, tok, device, sys_prompt, tasks, chunk_size
                    )
                    per_arm[arm_name] = {"greedy_10": g, "bo4_10": b}
                    totals["greedy_30"] += g
                    totals["bo4_30"] += b
                    print(f"  [{key}/{arm_name}] greedy={g}/10 | bo4={b}/10", flush=True)
            eval_vram = round(torch.cuda.max_memory_allocated() / 1024**3, 2)
            pass_per_100j = totals["bo4_30"] / max(1e-3, em.joules) * 100.0
            entry = {
                **totals,
                "per_arm": per_arm,
                "load_s": load_s,
                "load_peak_vram_gb": load_vram,
                "eval_peak_vram_gb": eval_vram,
                "chunk_size": chunk_size,
                "eval_s": round(em.dt, 2),
                "joules": round(em.joules, 1),
                "avg_w": round(em.avg_watts, 1),
                "pass_per_100j": round(pass_per_100j, 3),
            }
            out["models"][key] = entry
            print(
                f"  [{key} TOTAL] greedy={totals['greedy_30']}/30 bo4={totals['bo4_30']}/30 "
                f"| E={entry['joules']} J | pass/100J={entry['pass_per_100j']}",
                flush=True,
            )
        except Exception as exc:  # keep the remaining model measurements running
            msg = f"{type(exc).__name__}: {exc}"
            out["models"][key] = {"error": msg}
            print(f"  [{key}] FAILED: {msg}", flush=True)
        finally:
            out["elapsed_s"] = round(time.time() - t0, 2)
            result_path.write_text(json.dumps(out, indent=2))
            if model is not None:
                del model
            if tok is not None:
                del tok
            gc.collect()
            torch.cuda.empty_cache()

    ok = all("error" not in v for v in out["models"].values()) and len(out["models"]) == len(planned)
    base = out["models"].get("Qwen2.5-Coder-7B-Instruct", {})
    b14 = out["models"].get("Qwen2.5-Coder-14B-Instruct", {})
    b32 = out["models"].get("Qwen2.5-Coder-32B-Instruct", {})
    improved = ok
    if "Qwen2.5-Coder-14B-Instruct" in out["models"]:
        improved = improved and base.get("bo4_30", 0) <= b14.get("bo4_30", -1)
    if "Qwen2.5-Coder-32B-Instruct" in out["models"]:
        improved = improved and base.get("bo4_30", 0) <= b32.get("bo4_30", -1)
    out["verdict"] = "KEEP" if improved else "KILL"
    out["elapsed_s"] = round(time.time() - t0, 2)
    result_path.write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 319 VERDICT: {out['verdict']} | shape={shape} | {out['elapsed_s']}s", flush=True)
    for key, _ in planned:
        print(f"  {key}: {out['models'].get(key)}", flush=True)


if __name__ == "__main__":
    main()

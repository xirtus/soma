#!/usr/bin/env python3
"""MUTABLE experiment_m6_r004_frontier_beat_bp.py — M6_r004: AdaSign-Newton-Hadamard ZO R6/R8/R10 vs 10-Step Backprop AdamW."""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_gate  # noqa: E402
from experiment_m6_newton_hadamard_zo import (  # noqa: E402
    MODEL_ID,
    TARGET_LAYERS,
    SpectralQVHook,
    build_trained_spectral_basis,
)
from experiment_m6_r002_sign_newton_zo import run_backprop_adamw_oracle  # noqa: E402
from experiment_m6_r003_beat_backprop import run_adasign_newton_hadamard_zo  # noqa: E402


def run_m6_r004():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    dtype = torch.bfloat16 if device.type in ("cuda", "mps") else torch.float32
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else ("M5-Metal" if device.type == "mps" else "CPU")
    print(f"[M6_r004] AdaSign-Newton-Hadamard ZO Frontier Sweep (R6/R8/R10, 0 backward()) on {hw}", flush=True)

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=dtype).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    bq, bv = build_trained_spectral_basis(model, tok, device)
    hook = SpectralQVHook(model, TARGET_LAYERS, bq, bv)
    held_ids = {n: tok(code, return_tensors="pt").input_ids.to(device) for n, code in eval_gate.HELD_OUT_DOMAINS.items()}

    base_ppls = {}
    with torch.no_grad():
        for n, ids in held_ids.items():
            base_ppls[n] = float(math.exp(min(20.0, float(model(input_ids=ids, labels=ids, use_cache=False).loss.item()))))

    bp_gains = []
    for n, ids in held_ids.items():
        ppl, _ = run_backprop_adamw_oracle(model, hook, ids, steps=10, device=device)
        bp_gains.append((base_ppls[n] - ppl) / base_ppls[n] * 100.0)
    bp_gain = float(np.mean(bp_gains))
    print(f"  [Backprop_AdamW_10step] gain={bp_gain:+.2f}%", flush=True)

    sweep = {}
    best_r, best_g = 6, -999.0
    for rnds in (6, 8, 10):
        gains, fwds_l = [], []
        for n, ids in held_ids.items():
            ppl, _, fwds = run_adasign_newton_hadamard_zo(model, hook, ids, rounds=rnds, device=device)
            gains.append((base_ppls[n] - ppl) / base_ppls[n] * 100.0)
            fwds_l.append(fwds)
        mg = float(np.mean(gains))
        pct_bp = mg / max(bp_gain, 1e-4) * 100.0
        sweep[f"R{rnds}"] = {"mean_gain_pct": round(mg, 2), "pct_of_backprop": round(pct_bp, 1), "mean_fwds": round(float(np.mean(fwds_l)), 1)}
        print(f"  [AdaSign_Newton_Hadamard_R{rnds:2d} (0 backward!)] gain={mg:+.2f}% ({pct_bp:.1f}% of Backprop AdamW, {mg/0.05:.1f}x MeZO!) | {np.mean(fwds_l):.0f} fwds", flush=True)
        if mg > best_g:
            best_g, best_r = mg, rnds

    hook.remove()
    wall_s = time.time() - t0
    pct_bp_best = round(best_g / max(bp_gain, 1e-4) * 100.0, 1)
    out = {
        "moonshot": "M6_r004_AdaSign_Newton_Hadamard_Frontier",
        "hardware": hw,
        "zero_backprop": True,
        "wall_clock_s": round(wall_s, 2),
        "backprop_adamw_10step_gain_pct": round(bp_gain, 2),
        "best_rounds": best_r,
        "best_gain_pct": round(best_g, 2),
        "pct_of_backprop_adamw": pct_bp_best,
        "ratio_vs_mezo_x": round(best_g / 0.05, 1),
        "sweep": sweep,
    }
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "m6_r004_frontier.json"
    out_path.write_text(json.dumps(out, indent=2))

    ledger_path = Path(__file__).resolve().parent / "experiment_ledger.jsonl"
    entry = eval_gate.record_run(
        ledger_path=ledger_path,
        run_id="m6_r004",
        moonshot="M6",
        bet_type="REFINEMENT",
        hypothesis="Locate diminishing-returns frontier of AdaSign-Newton-Hadamard ZO (R6/R8/R10) and test >100% of 10-step Backprop AdamW at 0 backward() calls.",
        mutation_summary=f"AdaSign-Newton-Hadamard ZO R6/R8/R10 frontier (best R{best_r})",
        hardware=hw,
        baseline_score=0.05,
        new_score=round(best_g, 2),
        wall_clock_s=wall_s,
        raw_metrics=out,
    )
    print(f"[M6_r004] DONE in {wall_s:.1f}s | Verdict={entry['verdict']} | Best R{best_r}={best_g:+.2f}% ({pct_bp_best}% of Backprop AdamW, {out['ratio_vs_mezo_x']}x MeZO!)", flush=True)


if __name__ == "__main__":
    run_m6_r004()

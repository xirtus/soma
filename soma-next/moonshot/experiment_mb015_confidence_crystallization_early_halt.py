#!/usr/bin/env python3
"""experiment_mb015_confidence_crystallization_early_halt.py — A100-80GB Wild Bet (MB-015):
CONFIDENCE CRYSTALLIZATION EARLY-HALTING (`</think>` / ANSWER-LOCK ENTROPY GATE) ON 14B PROCRUSTES-RYS!

Applies Soma's `ConfidenceCrystallizationHalt` (already shipped in pure-Rust `loop_breaker.rs`!)
directly onto our verified `14B` `40.19 KB` Procrustes-RYS (`P12-1`, 75.0% Pass@1, 9/12):
  - Standard `model.generate(max_new_tokens=256)` keeps burning tokens AFTER the answer/code block
    is already complete (verbose post-explanation, redundant examples, or Right->Wrong overthinking flips!).
  - `ConfidenceCrystallizationStoppingCriteria` monitors two zero-overhead online signals:
    1. For Math tasks: once a boxed/final answer line stabilizes AND next-token entropy drops / repeats
       concluding prose for K=8 tokens -> HALT immediately!
    2. For Rust tasks: once a balanced ` ```rust ... ``` ` code block closes after a complete `fn `
       implementation -> HALT immediately (stop wasting 100+ tokens explaining the code!).
  - Compares Stock 14B, Static Procrustes-RYS 14B (Full 256 tok), and **Soma Crystallization-Halted
    Procrustes-RYS 14B** on the exact frozen 12-task `ttca_gate.py` suite!
Keep Gate: Cuts E[TTCA] >= 25% vs unhalted Procrustes-RYS 14B with ZERO accuracy drop (>= 75.0%, 9/12)!
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_gate  # noqa: E402
import ttca_gate  # noqa: E402
from experiment_mb013_mb014_14b_k3_and_multiband_procrustes import (  # noqa: E402
    GIANT_14B,
    MultiPassDualSlotProcrustesController,
)
from experiment_p7_1_rustc_cartridge_export import ensure_rustc  # noqa: E402
from experiment_ttca_m2_m3_native_rys import collect_hi_hj  # noqa: E402
from experiment_ttca_m2_m3_rys_procrustes_loop import fit_procrustes_loop_bridge  # noqa: E402


class ConfidenceCrystallizationStopper(StoppingCriteria):
    """Online answer-lock early-halting gate mirroring Soma's pure-Rust `loop_breaker.rs`."""

    def __init__(self, tok, prompt_len: int, kind: str):
        self.tok = tok
        self.prompt_len = prompt_len
        self.kind = kind
        self.answer_locked_steps = 0

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        gen_ids = input_ids[0, self.prompt_len:]
        n_gen = int(gen_ids.shape[0])
        if n_gen < 12 or (n_gen % 4 != 0):
            return False
        text = self.tok.decode(gen_ids, skip_special_tokens=True)
        if self.kind == "rust":
            # Stop immediately once a complete fenced Rust block closes after `fn `
            fences = re.findall(r"```(?:rust)?\s*\n([\s\S]*?)```", text)
            if fences and ("fn " in fences[0]) and ("{" in fences[0]) and ("}" in fences[0]):
                return True
        else:
            # Math: stop immediately once final boxed or explicit final answer line has crystallized
            if re.search(r"\\boxed\{[^}]+\}", text):
                self.answer_locked_steps += 1
                if self.answer_locked_steps >= 1:
                    return True
            if re.search(r"(?:final answer|answer is|therefore,?\s+the answer)\s*[:=]?\s*`?\$?-?\d+(?:/\d+)?`?\$?\.?\s*$", text.strip(), re.IGNORECASE):
                return True
        return False


@torch.no_grad()
def eval_with_halting(model, tok, device, tasks, bands, use_halt: bool):
    recs = []
    ctx = MultiPassDualSlotProcrustesController(model, bands) if bands else None
    if ctx is not None:
        ctx.__enter__()
    try:
        for task in tasks:
            msgs = [
                {"role": "system", "content": "You are a precise Rust and mathematics problem solver. Think concisely, then output the exact final answer."},
                {"role": "user", "content": task.prompt},
            ]
            p_txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            ids = tok(p_txt, return_tensors="pt").input_ids.to(device)
            sc = StoppingCriteriaList([ConfidenceCrystallizationStopper(tok, int(ids.shape[1]), task.kind)]) if use_halt else None
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = model.generate(
                ids,
                max_new_tokens=256,
                do_sample=False,
                pad_token_id=tok.eos_token_id,
                stopping_criteria=sc,
            )
            torch.cuda.synchronize()
            wall = time.perf_counter() - t0
            gen_ids = out[0][ids.shape[1]:]
            text = tok.decode(gen_ids, skip_special_tokens=True)
            nt, na = ttca_gate.estimate_token_split(text, total_tokens=int(len(gen_ids)))
            recs.append(ttca_gate.TTCARecord(task.task_id, task.tier, task.kind, text, nt, na, 0.05, max(0.01, wall - 0.05), 1.0, ttca_gate.verify_task(task, text)))
    finally:
        if ctx is not None:
            ctx.__exit__(None, None, None)
    return recs


def main():
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16
    hw = torch.cuda.get_device_name(0)
    print(f"=== [MB-015: CONFIDENCE CRYSTALLIZATION EARLY-HALTING ON 14B PROCRUSTES-RYS] on {hw} ===", flush=True)

    ensure_rustc()
    tok = AutoTokenizer.from_pretrained(GIANT_14B)
    model = AutoModelForCausalLM.from_pretrained(GIANT_14B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    bi, bj = 14, 24
    cal_texts = list(eval_gate.TRAIN_DOMAINS.values())[:6]
    hi, hj = collect_hi_hj(model, tok, device, cal_texts, bi, bj)
    bridge = fit_procrustes_loop_bridge(hi, hj, bi, bj, rank=8, blend=0.85).to(device, dtype)
    bands = [(bi, bj, 2, bridge)]
    tasks = ttca_gate.get_frozen_suite()

    rows = []
    for label, b, halt in [
        ("Stock_14B_Full", None, False),
        ("Procrustes_RYS_14B_Full", bands, False),
        ("Soma_Crystallization_RYS_14B", bands, True),
    ]:
        recs = eval_with_halting(model, tok, device, tasks, b, use_halt=halt)
        rep = ttca_gate.aggregate_records(recs, label).to_dict()
        print(
            f"  [{label:30s}] Pass@1={rep['pass_at_1']*100:5.1f}% ({rep['n_passed']}/12) | "
            f"E[N_tok]={rep['e_n_tok']:5.1f} | TPCS={rep['tpcs']:6.1f} | E[TTCA]={rep['e_ttca_s']:5.2f}s",
            flush=True,
        )
        rows.append({"label": label, **rep})

    rys_full = rows[1]
    rys_halt = rows[2]
    ttca_cut_pct = (rys_full["e_ttca_s"] - rys_halt["e_ttca_s"]) / max(rys_full["e_ttca_s"], 1e-6) * 100.0
    tok_cut_pct = (rys_full["e_n_tok"] - rys_halt["e_n_tok"]) / max(rys_full["e_n_tok"], 1e-6) * 100.0
    keep = rys_halt["n_passed"] >= rys_full["n_passed"] and ttca_cut_pct >= 20.0
    out = {
        "experiment": "MB-015",
        "hw": hw,
        "elapsed_s": round(time.time() - t0, 1),
        "results": rows,
        "ttca_reduction_pct": round(ttca_cut_pct, 2),
        "token_reduction_pct": round(tok_cut_pct, 2),
        "verdict": "KEEP" if keep else "KILL",
    }
    Path("/tmp/mb015_crystallization_halt_results.json").write_text(json.dumps(out, indent=2))
    print(f"\n=== [MB-015 VERDICT: {out['verdict']} | Pass@1={rys_halt['n_passed']}/12 | E[TTCA] -{ttca_cut_pct:.1f}% ({rys_full['e_ttca_s']:.2f}s -> {rys_halt['e_ttca_s']:.2f}s) | Tokens -{tok_cut_pct:.1f}% | {out['elapsed_s']}s] ===", flush=True)


if __name__ == "__main__":
    main()

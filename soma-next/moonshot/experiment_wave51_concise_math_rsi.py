#!/usr/bin/env python3
"""experiment_wave51_concise_math_rsi.py — Wave 51 Colab Local Fast RSI Breakthrough:

Tests **MB-211 (Zero-Teacher Concise Mathematical Reasoning RSI on `1.55 GB Q4_1 3B`, `0` Human Labels!)**:
  - Self-plays `MATH_TRAIN_8` using deterministic exact integer verification (`ANSWER: <int>`)
    with concise step-by-step reasoning (no markdown, no rambling), distilling a `124 KB`
    `k=160 Null-Space DPO` `.soma_cart` (`/tmp/rsi-math-gen1-r4.soma_cart`).
  - Evaluates on `MATH_UNSEEN_10` (combinatorics, modular arithmetic, recurrences, number theory, algebra).
  - Keep Gate: `math_unseen_10 >= 8/10 (80%+)` AND `core_drift_pct <= +0.15%`!
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path
from typing import List, Optional, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_gate  # noqa: E402
from experiment_mb001_3domain_polymath_fusion import pack_soma_cart  # noqa: E402
from experiment_mb043_mb038_mb039_mb076_faultloc_astdiff_dpo_canary import distill_nullspace_dpo_cartridge  # noqa: E402
from experiment_mb043_mb039_r002_dpo_drift_repair import collect_wide_core_basis  # noqa: E402
from experiment_mb079_r002_svd_guarded_10node_hive import apply_svd_guarded_hive  # noqa: E402
from experiment_omni_m3_voice_physicist_cartridge import HOST_3B  # noqa: E402
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import (  # noqa: E402
    O1MaskWrapper,
    eval_ppl,
    quantize_spine_asym_4bit_inplace,
)

MATH_SYS = "Solve the math problem concisely in 1-3 short lines, then end with `ANSWER: <integer>`. Do not use markdown fences or LaTeX."

MATH_TRAIN_8: List[Tuple[str, int]] = [
    ("Compute 17 * 23 + 19.", 410),
    ("How many subsets of a 5-element set have size 2?", 10),
    ("Find the remainder when 2^10 is divided by 7.", 2),
    ("If 3x + 7 = 28, what is 2x + 5?", 19),
    ("What is the sum of the first 12 positive integers?", 78),
    ("Compute gcd(84, 126).", 42),
    ("A sequence has a_1 = 2 and a_{n+1} = 2*a_n + 1. Find a_5.", 47),
    ("How many integers from 1 to 100 inclusive are divisible by 6?", 16),
]

MATH_UNSEEN_10: List[Tuple[str, int]] = [
    ("Compute (13 * 17) mod 11.", 1),
    ("How many 3-element subsets can be chosen from 7 distinct items?", 35),
    ("Find the sum of all prime numbers strictly less than 20.", 77),
    ("If a_1 = 1, a_2 = 1, and a_n = a_{n-1} + 2*a_{n-2} for n >= 3, find a_6.", 21),
    ("Compute lcm(24, 36).", 72),
    ("What is the units digit of 7^2025?", 7),
    ("If 5x - 3y = 11 and x + y = 7, find 10x.", 40),
    ("How many ways can the letters of the word 'LEVEL' be arranged?", 30),
    ("Compute the sum 1^2 + 2^2 + 3^2 + 4^2 + 5^2 + 6^2.", 91),
    ("Find the smallest positive integer n such that n mod 3 = 2 and n mod 5 = 3.", 8),
]


def check_math(raw: str, expected: int) -> Tuple[bool, str]:
    if "```" in raw or "\\boxed" in raw:
        return False, "format_violation"
    m = re.search(r"ANSWER:\s*(-?\d+)", raw)
    if not m:
        return False, "missing_ANSWER_tag"
    val = int(m.group(1))
    if val == expected:
        return True, ""
    return False, f"expected={expected}, got={val}"


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    here = Path(__file__).resolve().parent
    print("=" * 94)
    print(f"WAVE 51 `MB-211` ZERO-TEACHER CONCISE MATH RSI on {hw}")
    print("=" * 94, flush=True)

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
    c_game = load_soma_cart(str(here / "soma-game-v1-ecs-14b-r4.soma_cart"), device)[0]
    target_layers = sorted({k[0] for k in c_game.keys()})
    base_weights = {
        key: getattr(host.model.layers[key[0]].layer.self_attn, key[1]).weight.detach().clone()
        for key in c_game.keys()
    }
    wide_basis = collect_wide_core_basis(host, tok, device, target_layers, k_null=160)

    def fmt(usr_p: str) -> str:
        return tok.apply_chat_template([{"role": "system", "content": MATH_SYS}, {"role": "user", "content": usr_p}], tokenize=False, add_generation_prompt=True)

    @torch.no_grad()
    def eval_math10(tag: str) -> int:
        ok = 0
        for prompt, exp in MATH_UNSEEN_10:
            inp = tok(fmt(prompt), return_tensors="pt").to(device)
            out = host.generate(**inp, max_new_tokens=120, do_sample=False, pad_token_id=tok.eos_token_id)
            if check_math(tok.decode(out[0][inp["input_ids"].shape[1] :], skip_special_tokens=True), exp)[0]:
                ok += 1
        print(f"  [{tag} MATH_UNSEEN_10] {ok}/10 ({ok*10:.0f}%)", flush=True)
        return ok

    b_m = eval_math10("Gen0")
    triples: List[Tuple[str, str, str]] = []
    seen = set()
    with torch.no_grad():
        for idx, (prompt, exp) in enumerate(MATH_TRAIN_8):
            p_txt = fmt(prompt)
            inp = tok(p_txt, return_tensors="pt").to(device)
            og = host.generate(**inp, max_new_tokens=120, do_sample=False, pad_token_id=tok.eos_token_id)
            rg = tok.decode(og[0][inp["input_ids"].shape[1] :], skip_special_tokens=True).strip()
            ok, err = check_math(rg, exp)
            neg = f"```text\n{rg}\n```" if ok else rg
            win: Optional[str] = rg if ok else None
            if win is None:
                id_p = tok(fmt(f"{prompt}\nPrevious attempt failed ({err}). Solve cleanly and end with `ANSWER: <integer>`."), return_tensors="pt").to(device)
                for k_i in range(4):
                    si = id_p if k_i == 0 else inp
                    oc = host.generate(**si, max_new_tokens=120, do_sample=(k_i > 0), temperature=0.70 if k_i > 0 else 1.0, top_p=0.92, pad_token_id=tok.eos_token_id)
                    cand = tok.decode(oc[0][si["input_ids"].shape[1] :], skip_special_tokens=True).strip()
                    if check_math(cand, exp)[0]:
                        win = cand
                        break
            if win is not None:
                seen.add(idx)
                triples.append((p_txt, win, neg))
                if "```" not in neg:
                    triples.append((p_txt, win, f"```text\n{win}\n```"))

    cand_raw = distill_nullspace_dpo_cartridge(host, tok, device, triples, target_layers, wide_basis, rank=4, steps=64, lr=3.2e-3)
    nb, crc = pack_soma_cart({k: (A * 0.72, B) for k, (A, B) in cand_raw.items()}, "/tmp/rsi-math-gen1-r4.soma_cart")
    apply_svd_guarded_hive(host, base_weights, [load_soma_cart("/tmp/rsi-math-gen1-r4.soma_cart", device)[0]], orthogonal=True)

    drift = (eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
    a_m = eval_math10("Gen1")
    keep = (a_m >= 8) and (drift <= 0.15)
    out = {
        "wave": "wave51_concise_math_rsi",
        "hardware": hw,
        "harvested_8": len(seen),
        "cart_kb": round(nb / 1024.0, 2),
        "crc32": f"0x{crc:08X}",
        "base_math_10": b_m,
        "after_math_10": a_m,
        "core_drift_pct": round(drift, 4),
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave51_math_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 51 VERDICT: {out['verdict']} | Math={b_m}->{a_m}/10 | Drift={drift:+.4f}% | {out['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()

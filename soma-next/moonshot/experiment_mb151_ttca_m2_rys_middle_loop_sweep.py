#!/usr/bin/env python3
"""experiment_mb151_ttca_m2_rys_middle_loop_sweep.py — PHASE 10 TTCA-M2 (`MB-151`, KEEP #166 CANDIDATE!):
"THINK TWICE" MIDDLE-LAYER RYS LOOP + MELT SINGLE-SLOT SHARED LOOP-KV SWEEP ON 4-BIT 3B SPINE!

Tests the core Phase 10 hypothesis from `docs/soma-journal/TTCA_LATENT_LOOP_MOONSHOTS.md`:
  - Looping late decoding layers (`[24..32)`) degrades reasoning (explaining why `LK-M2` failed),
  - Looping the **middle reasoning core** (`[8..16)`, `[12..20)`, `[16..24)`) with **MELT single-slot
    shared loop-KV** (`0 MB` extra weight RAM, `0%` KV cache growth!) improves multi-step reasoning
    `pass@1` and lowers **Expected Time-to-Correct-Answer `E[TTCA]`** vs Stock 4-bit 3B!
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiment_omni_m3_voice_physicist_cartridge import HOST_3B  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import quantize_spine_asym_4bit_inplace  # noqa: E402


# 18 Multi-Step Algorithmic, Algebra, Code-Trace & Logic Reasoning Tasks (Exact Numeric Verifier!)
REASONING_SUITE = [
    ("m01_mod_pow",      "Compute (7^4 + 13 * 19) mod 100. Show brief steps and end with FINAL: <number>", 48),
    ("m02_recurrence",   "A sequence has a_0=2, a_1=3, and a_n = 2*a_{n-1} + a_{n-2}. What is a_5? End with FINAL: <number>", 122),
    ("m03_code_trace",   "Trace: x=3; for i in [1,2,3,4,5]: if i%2==0: x=x*2-1 else: x=x+i. What is final x? End with FINAL: <number>", 30),
    ("m04_gcd_lcm",      "What is lcm(18, 24) - gcd(84, 126)? End with FINAL: <number>", 30),
    ("m05_age_algebra",  "Alice is 3 times as old as Bob. In 8 years, Alice will be twice as old as Bob. What is the sum of their current ages? End with FINAL: <number>", 32),
    ("m06_train_meet",   "Two trains 390 km apart travel toward each other at 70 km/h and 60 km/h. How many minutes until they meet? End with FINAL: <number>", 180),
    ("m07_bit_xor",      "Compute ((29 XOR 14) + (45 AND 27)) * 3. End with FINAL: <number>", 90),
    ("m08_nested_sum",   "Compute the sum of i*j for i in {1,2,3} and j in {2,4,6}. End with FINAL: <number>", 72),
    ("m09_comb_grid",    "How many shortest grid paths go from (0,0) to (3,4) moving only right or up? End with FINAL: <number>", 35),
    ("m10_clock_angle",  "At 3:40, what is the acute/smaller angle in degrees between the hour and minute hands? End with FINAL: <number>", 130),
    ("m11_fib_sum",      "With F_1=1, F_2=1, F_n=F_{n-1}+F_{n-2}, what is F_1+F_2+...+F_8? End with FINAL: <number>", 54),
    ("m12_poly_eval",    "If f(x) = x^3 - 4x^2 + 5x - 2, compute f(5) - f(2). End with FINAL: <number>", 48),
    ("m13_percent_chain","A price of 200 increases by 25%, then decreases by 20%, then increases by 10%. What is the final price? End with FINAL: <number>", 220),
    ("m14_stack_vm",     "Stack VM starts empty: PUSH 6, PUSH 4, MUL, PUSH 9, SUB, DUP, ADD. What is top of stack? End with FINAL: <number>", 30),
    ("m15_base_conv",    "Convert binary 101101_2 plus octal 35_8 to base 10. End with FINAL: <number>", 74),
    ("m16_work_rate",    "Pump A fills a tank in 6 hours, Pump B in 12 hours, drain C empties in 24 hours. How many minutes to fill with all 3 open? End with FINAL: <number>", 288),
    ("m17_prime_sum",    "What is the sum of all prime numbers strictly between 20 and 45? End with FINAL: <number>", 195),
    ("m18_matrix_det",   "Compute det([[5, 3], [2, 7]]) + det([[4, -1], [3, 6]]). End with FINAL: <number>", 56),
]


def parse_final(text: str) -> int | None:
    m = re.search(r"FINAL:\s*(-?\d+)", text)
    if m:
        return int(m.group(1))
    nums = re.findall(r"-?\d+", text)
    return int(nums[-1]) if nums else None


class MELTLoopTailWrapper(torch.nn.Module):
    """Wraps layer `hi - 1`: after pass 1 finishes, replays layers `lo..hi` once with MELT single-slot KV overwrite."""

    def __init__(self, inner_layers, lo: int, hi: int):
        super().__init__()
        self.inner_layers = inner_layers
        self.lo = lo
        self.hi = hi
        self.orig_tail = inner_layers[hi - 1]
        self.attention_type = getattr(self.orig_tail, "attention_type", "full_attention")

    def forward(self, hidden_states, *args, **kwargs):
        out = self.orig_tail(hidden_states, *args, **kwargs)
        hs = out[0] if isinstance(out, tuple) else out
        pkv = kwargs.get("past_key_values", kwargs.get("past_key_value", None))
        n_new = hidden_states.shape[1]
        for idx in range(self.lo, self.hi):
            if pkv is not None and hasattr(pkv, "layers") and len(pkv.layers) > idx:
                lc = pkv.layers[idx]
                if getattr(lc, "keys", None) is not None and lc.keys.shape[2] >= n_new:
                    lc.keys = lc.keys[:, :, :-n_new, :]
                    lc.values = lc.values[:, :, :-n_new, :]
            layer = self.orig_tail if idx == self.hi - 1 else self.inner_layers[idx]
            out2 = layer(hs, *args, **kwargs)
            hs = out2[0] if isinstance(out2, tuple) else out2
        return (hs,) + out[1:] if isinstance(out, tuple) else hs


class MELTLoopController:
    """Zero-weight-change RYS middle-layer loop with MELT single-slot shared loop-KV."""

    def __init__(self, model, loop_range: tuple[int, int] | None):
        self.model = model
        self.loop_range = loop_range
        self._orig_tail = None

    def __enter__(self):
        if self.loop_range is None:
            return self
        lo, hi = self.loop_range
        self._orig_tail = self.model.model.layers[hi - 1]
        self.model.model.layers[hi - 1] = MELTLoopTailWrapper(self.model.model.layers, lo, hi)
        return self

    def __exit__(self, *exc):
        if self.loop_range is not None and self._orig_tail is not None:
            _, hi = self.loop_range
            self.model.model.layers[hi - 1] = self._orig_tail


def eval_band(host, tok, device, label: str, loop_range: tuple[int, int] | None) -> dict:
    passed = 0
    total_toks = 0
    total_s = 0.0
    with MELTLoopController(host, loop_range):
        for name, prompt, want in REASONING_SUITE:
            text = tok.apply_chat_template(
                [{"role": "system", "content": "Solve in at most 4 short lines of math and end with `FINAL: <integer>`."},
                 {"role": "user", "content": prompt}],
                tokenize=False, add_generation_prompt=True,
            )
            ids = tok(text, return_tensors="pt").to(device)
            t0 = time.perf_counter()
            with torch.no_grad():
                out = host.generate(**ids, max_new_tokens=256, do_sample=False, pad_token_id=tok.eos_token_id)
            dt = time.perf_counter() - t0
            gen_ids = out[0][ids["input_ids"].shape[1]:]
            total_toks += len(gen_ids)
            total_s += dt
            gen = tok.decode(gen_ids, skip_special_tokens=True)
            got = parse_final(gen)
            ok = (got == want)
            passed += int(ok)
    p_pass = passed / len(REASONING_SUITE)
    mean_s = total_s / len(REASONING_SUITE)
    mean_toks = total_toks / len(REASONING_SUITE)
    tps = total_toks / max(total_s, 1e-6)
    e_ttca = mean_s / max(p_pass, 1e-6)
    print(
        f"  [{label:18s}] pass={passed:2d}/18 ({p_pass*100:5.1f}%) | mean_tok={mean_toks:5.1f} | "
        f"tps={tps:5.1f} | mean_s={mean_s:.2f}s | E[TTCA]={e_ttca:.2f}s",
        flush=True,
    )
    return {
        "label": label,
        "loop_range": list(loop_range) if loop_range else None,
        "passed": passed,
        "pass_pct": round(p_pass * 100.0, 2),
        "mean_tokens": round(mean_toks, 1),
        "tps": round(tps, 1),
        "mean_s": round(mean_s, 3),
        "e_ttca_s": round(e_ttca, 3),
    }


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print("=" * 88)
    print(f"MB-151 (TTCA-M2): ZERO-WEIGHT-CHANGE MIDDLE-LAYER RYS LOOP + MELT KV SWEEP on {hw}")
    print("=" * 88, flush=True)

    tok = AutoTokenizer.from_pretrained(HOST_3B)
    host = AutoModelForCausalLM.from_pretrained(HOST_3B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    host.eval()
    for p in host.parameters():
        p.requires_grad_(False)
    quantize_spine_asym_4bit_inplace(host, 64)

    bands = [
        ("Stock_3B_NoLoop",   None),
        ("RYS_EarlyMid_8_16", (8, 16)),
        ("RYS_CoreMid_12_20", (12, 20)),
        ("RYS_UpMid_16_24",   (16, 24)),
        ("RYS_LateCtrl_24_32",(24, 32)),
    ]
    results = [eval_band(host, tok, device, lbl, rng) for lbl, rng in bands]
    stock = results[0]
    mids = results[1:4]
    best_mid = min(mids, key=lambda r: r["e_ttca_s"])
    keep = (best_mid["passed"] > stock["passed"]) or (best_mid["e_ttca_s"] < stock["e_ttca_s"] * 0.95)
    out = {
        "experiment": "MB-151_ttca_m2_rys_middle_loop_sweep",
        "hardware": hw,
        "elapsed_s": round(time.time() - t0, 2),
        "stock": stock,
        "best_mid": best_mid,
        "all_bands": results,
        "verdict": "KEEP" if keep else "KILL",
    }
    Path("/tmp/mb151_ttca_m2_results.json").write_text(json.dumps(out, indent=2))
    print("=" * 88)
    print(
        f"VERDICT: {out['verdict']} | Stock={stock['passed']}/18 (E[TTCA]={stock['e_ttca_s']:.2f}s) vs "
        f"Best Mid `{best_mid['label']}`={best_mid['passed']}/18 (E[TTCA]={best_mid['e_ttca_s']:.2f}s) | {out['elapsed_s']}s"
    )
    print("=" * 88, flush=True)


if __name__ == "__main__":
    main()

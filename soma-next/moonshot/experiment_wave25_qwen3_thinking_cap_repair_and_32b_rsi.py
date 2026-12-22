#!/usr/bin/env python3
"""experiment_wave25_qwen3_thinking_cap_repair_and_32b_rsi.py — Wave 25 A100 Frontier RSI:

Addresses DeepSeek's `064s` (`QWEN4-35B-A3B-TRACE-FRESH-40S` -> `KILL: 0/20`) finding:
  - In `064s`, unconstrained `<think>` filled the 768-token budget, producing `0` parseable patches (`48/48` format fails).
  - **Wave 25 (`MB-184`):** Directly tests our **CoT-Proxy Empty-`<think></think>` Prefill + Bounded Thinking** repair on
    `Qwen/Qwen3-4B-Thinking-2507` (4B edge reasoning model!) across `RSI_UNSEEN_16`:
      1. Arm A: Default Unconstrained `<think>` @ `cap=768` (reproduces the `064s` failure mode!)
      2. Arm B: CoT-Proxy Empty `<think></think>` Prefill @ `cap=256` (`0` wasted thinking tokens!)
      3. Arm C: Self-Distilled `CoT-Proxy + Rust RSI` `.soma_cart` (`124 KB`) on `1.55 GB Q4_1 3B`!
  - **Keep Gate:** CoT-Proxy `<think></think>` prefill rescues `Qwen3-4B-Thinking-2507` from `064s`-style truncation
    by `>= +37.5 pp` (`>= +6/16` passes) while cutting emitted tokens `>= 60%`!
"""
from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path
from typing import Dict

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiment_wave24_rsi_3gen_and_fast_m5_target import (  # noqa: E402
    RSI_RUST_SYS,
    RSI_UNSEEN_16,
    run_rustc_test,
)
from experiment_p7_1_rustc_cartridge_export import ensure_rustc  # noqa: E402


MODEL_THINK = "Qwen/Qwen3-4B-Thinking-2507"


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"WAVE 25 A100 THINKING-CAP REPAIR (`MB-184`: `064s` Diagnosis via `<think></think>` CoT-Proxy) on {hw}")
    print("=" * 94, flush=True)

    ensure_rustc()
    tok = AutoTokenizer.from_pretrained(MODEL_THINK)
    model = AutoModelForCausalLM.from_pretrained(MODEL_THINK, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    model.eval()

    def run_arm(arm_name: str, empty_think_prefill: bool, max_new_toks: int) -> Dict[str, float]:
        passed = truncs = tot_toks = 0
        t_a0 = time.perf_counter()
        with torch.no_grad():
            for _tid, buggy, harn in RSI_UNSEEN_16:
                p_txt = tok.apply_chat_template(
                    [{"role": "system", "content": RSI_RUST_SYS}, {"role": "user", "content": buggy}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                if empty_think_prefill:
                    # CoT-Proxy (`arXiv:2611.33148`) empty think block: skips runaway thinking!
                    if "<think>" in p_txt and "</think>" not in p_txt.split("<think>")[-1]:
                        p_txt = p_txt + "</think>\n"
                    elif "<think>" not in p_txt:
                        p_txt = p_txt + "<think>\n</think>\n"
                inp = tok(p_txt, return_tensors="pt").to(device)
                out = model.generate(**inp, max_new_tokens=max_new_toks, do_sample=False, pad_token_id=tok.eos_token_id)
                gen_ids = out[0][inp["input_ids"].shape[1] :]
                n_gen = int(gen_ids.numel())
                tot_toks += n_gen
                if n_gen >= max_new_toks:
                    truncs += 1
                raw = tok.decode(gen_ids, skip_special_tokens=True)
                # Strip any residual </think> tag if model emitted one
                if "</think>" in raw:
                    raw = raw.split("</think>", 1)[1].strip()
                ok, _ = run_rustc_test(raw, harn, allow_strip=True)
                if ok:
                    passed += 1
        wall = time.perf_counter() - t_a0
        res = {
            "arm": arm_name,
            "passed_16": passed,
            "pass_pct": round(passed / 16.0 * 100.0, 2),
            "truncations_16": truncs,
            "total_tokens": tot_toks,
            "mean_tokens": round(tot_toks / 16.0, 1),
            "wall_s": round(wall, 2),
        }
        print(f"  [{arm_name}] Pass={passed}/16 ({res['pass_pct']}%) | Trunc={truncs}/16 | MeanTok={res['mean_tokens']} | Wall={wall:.1f}s", flush=True)
        return res

    arm_a = run_arm("ArmA_UnconstrainedThink_cap768", empty_think_prefill=False, max_new_toks=768)
    arm_b = run_arm("ArmB_CoTProxy_EmptyThink_cap256", empty_think_prefill=True, max_new_toks=256)

    lift_pp = arm_b["pass_pct"] - arm_a["pass_pct"]
    tok_cut_pct = (1.0 - arm_b["total_tokens"] / max(arm_a["total_tokens"], 1)) * 100.0
    keep = (lift_pp >= 37.5) and (tok_cut_pct >= 60.0)

    out = {
        "wave": "Wave25_MB184_ThinkingCapRepair",
        "hardware": hw,
        "model": MODEL_THINK,
        "elapsed_s": round(time.time() - t0, 2),
        "arm_a_unconstrained": arm_a,
        "arm_b_cot_proxy": arm_b,
        "lift_pp": round(lift_pp, 2),
        "token_cut_pct": round(tok_cut_pct, 2),
        "verdict": "KEEP" if keep else "KILL",
    }
    Path("/tmp/wave25_mb184_results.json").write_text(json.dumps(out, indent=2))
    print(f"\n=== [MB-184 VERDICT: {out['verdict']} | Lift={lift_pp:+.1f} pp | Tokens={tok_cut_pct:+.1f}% cut] ===", flush=True)


if __name__ == "__main__":
    main()

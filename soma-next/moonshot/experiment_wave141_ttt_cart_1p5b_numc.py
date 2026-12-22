#!/usr/bin/env python3
"""experiment_wave141_ttt_cart_1p5b_numc.py — Wave 141 Moonshot #12 (`MB-301`):

Tests **Wall #1 Moonshot #12 (`TTT-Cart`: Test-Time Gain & Compiler-Feedback Calibration, arXiv:2407.04620)**
on `0.80 GB Q4_1 1.5B` `num_c` (`NUM_UNSEEN_10`, baseline `6/10`):
  - Turn 1 runs at `DoRA alpha=1.00` (zero extra Core drift).
  - On any `gcc` compile/test failure, sweeps **per-problem test-time `DoRA` scales `[1.35, 0.70, 1.65]`**
    with the `gcc` error trace in a 3-attempt TTT loop!
  - Keep Gate: `numc_ttt_10 >= 8/10` (shattering `6/10`!) AND `static_core_drift_pct <= +0.15%`.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_gate  # noqa: E402
from experiment_mb079_r002_svd_guarded_10node_hive import apply_svd_guarded_hive  # noqa: E402
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import (  # noqa: E402
    O1MaskWrapper,
    eval_ppl,
    quantize_spine_asym_4bit_inplace,
)
from experiment_wave95_numeric_dsp_c99_rsi import NUM_SYS, NUM_UNSEEN_10, run_num_c_test  # noqa: E402


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"WAVE 141 `MB-301` TTT-CART TEST-TIME CALIBRATION on 1.5B NUM_C ({hw})")
    print("=" * 94, flush=True)

    HOST_1P5B = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
    tok = AutoTokenizer.from_pretrained(HOST_1P5B)
    host = AutoModelForCausalLM.from_pretrained(HOST_1P5B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    host.eval()
    quantize_spine_asym_4bit_inplace(host, 64)
    n15 = len(host.model.layers)
    full15 = {0, 4, 8, 12, 16, 20, 24, n15 - 1}
    for i in range(n15):
        host.model.layers[i] = O1MaskWrapper(host.model.layers[i], sink=4, win=128, enabled=(i not in full15))

    base_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    raw_cart = load_soma_cart("/tmp/rsi-numc-1p5b-gen1-r4.soma_cart", device)[0]
    bw = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() for k in raw_cart.keys()}
    rn = {k: w.float().norm(dim=1, keepdim=True).clamp_min(1e-8) for k, w in bw.items()}
    apply_svd_guarded_hive(host, bw, [raw_cart], orthogonal=True)
    od = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() - bw[k] for k in raw_cart.keys()}

    def set_alpha(a: float) -> None:
        with torch.no_grad():
            for k, w0 in bw.items():
                w_d = rn[k] * F.normalize(w0.float() + a * od[k].float(), dim=1, eps=1e-8)
                getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.copy_(w_d.to(w0.dtype))

    set_alpha(1.0)
    drift = (eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0

    def fmt(usr_p: str) -> str:
        return tok.apply_chat_template([{"role": "system", "content": NUM_SYS}, {"role": "user", "content": usr_p}], tokenize=False, add_generation_prompt=True)

    t1_ok, ttt_ok = 0, 0
    with torch.no_grad():
        for prompt, harn in NUM_UNSEEN_10:
            set_alpha(1.0)
            inp = tok(fmt(prompt), return_tensors="pt").to(device)
            out = host.generate(**inp, max_new_tokens=160, do_sample=False, pad_token_id=tok.eos_token_id)
            ok, err = run_num_c_test(tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True), harn)
            if ok:
                t1_ok += 1
                ttt_ok += 1
                continue

            # Test-Time Gain + Compiler-Feedback Calibration
            cur_err = err
            for a_ttt, temp in [(1.35, 0.45), (0.70, 0.55), (1.65, 0.65)]:
                set_alpha(a_ttt)
                inp_f = tok(fmt(f"{prompt}\n// gcc error: {cur_err}\n// Fix it. Output ONLY raw C99 code."), return_tensors="pt").to(device)
                out_f = host.generate(**inp_f, max_new_tokens=160, do_sample=True, temperature=temp, top_p=0.92, pad_token_id=tok.eos_token_id)
                ok_f, cur_err = run_num_c_test(tok.decode(out_f[0][inp_f["input_ids"].shape[1]:], skip_special_tokens=True), harn)
                if ok_f:
                    ttt_ok += 1
                    break

    keep = (ttt_ok >= 8) and (drift <= 0.15)
    out = {
        "wave": "wave141_ttt_cart_1p5b_numc",
        "hardware": hw,
        "static_core_drift_pct": round(drift, 4),
        "turn1_numc_10": t1_ok,
        "ttt_numc_10": ttt_ok,
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave141_ttt_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 141 VERDICT: {out['verdict']} | Turn1={t1_ok}/10 -> TTT={ttt_ok}/10 | StaticDrift={drift:+.4f}% | {out['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

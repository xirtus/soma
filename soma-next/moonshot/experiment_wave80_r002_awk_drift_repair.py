#!/usr/bin/env python3
"""experiment_wave80_r002_awk_drift_repair.py — Wave 80_r002 Repair (`MB-240_r002`):

Repairs Wave 80 (`AWK=10/10 (100%)` but `Drift=+0.3246% > +0.15%`) by:
  1. Distilling with gentler nullspace DPO (`steps=48, lr=2.4e-3`) OR scaling the existing
     10/10 cartridge `/tmp/rsi-awk-gen1-r4.soma_cart` across `[0.55, 0.65, 0.75]` relative to `0.72`
     (i.e. effective scale `0.40, 0.47, 0.54`) with `apply_svd_guarded_hive`.
  2. Packs `/tmp/rsi-awk-gen1-r4.soma_cart` with the best scale passing BOTH `AWK >= 9/10` AND `Drift <= +0.15%`.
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
from experiment_mb001_3domain_polymath_fusion import pack_soma_cart  # noqa: E402
from experiment_mb079_r002_svd_guarded_10node_hive import apply_svd_guarded_hive  # noqa: E402
from experiment_omni_m3_voice_physicist_cartridge import HOST_3B  # noqa: E402
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import (  # noqa: E402
    O1MaskWrapper,
    eval_ppl,
    quantize_spine_asym_4bit_inplace,
)
from experiment_wave80_awk_stream_rsi import AWK_SYS, AWK_UNSEEN_10, run_awk_test  # noqa: E402


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"WAVE 80_r002 `MB-240_r002` POSIX `awk` GAIN-SWEEP DRIFT REPAIR on {hw}")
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
    raw_cart = load_soma_cart("/tmp/rsi-awk-gen1-r4.soma_cart", device)[0]
    base_weights = {
        key: getattr(host.model.layers[key[0]].layer.self_attn, key[1]).weight.detach().clone()
        for key in raw_cart.keys()
    }

    def fmt(usr_p: str) -> str:
        return tok.apply_chat_template([{"role": "system", "content": AWK_SYS}, {"role": "user", "content": usr_p}], tokenize=False, add_generation_prompt=True)

    @torch.no_grad()
    def eval_awk10() -> int:
        ok = 0
        for prompt, flags, sin, exp in AWK_UNSEEN_10:
            inp = tok(fmt(prompt), return_tensors="pt").to(device)
            out = host.generate(**inp, max_new_tokens=80, do_sample=False, pad_token_id=tok.eos_token_id)
            if run_awk_test(tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True), flags, sin, exp)[0]:
                ok += 1
        return ok

    best = None
    sweep = []
    for mul in [0.55, 0.65, 0.75]:
        scaled = {k: (A * mul, B) for k, (A, B) in raw_cart.items()}
        apply_svd_guarded_hive(host, base_weights, [scaled], orthogonal=True)
        drift = (eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
        score = eval_awk10()
        print(f"  [mul={mul:.2f}] AWK={score}/10 | Drift={drift:+.4f}%", flush=True)
        sweep.append({"mul": mul, "awk_10": score, "drift_pct": round(drift, 4)})
        if score >= 9 and drift <= 0.15:
            if best is None or (score, -drift) > (best[0], -best[1]):
                best = (score, drift, mul, scaled)

    if best is not None:
        score, drift, mul, scaled = best
        nb, crc = pack_soma_cart({k: (A.cpu(), B.cpu()) for k, (A, B) in scaled.items()}, "/tmp/rsi-awk-gen1-r4.soma_cart")
        verdict = "KEEP"
    else:
        score, drift, mul, nb, crc = sweep[-1]["awk_10"], sweep[-1]["drift_pct"], sweep[-1]["mul"], 0, 0
        verdict = "KILL"

    out = {
        "wave": "wave80_r002_awk_drift_repair",
        "hardware": hw,
        "sweep": sweep,
        "selected_mul": mul,
        "cart_kb": round(nb / 1024.0, 2),
        "crc32": f"0x{crc:08X}",
        "core_drift_pct": round(drift, 4),
        "gen1_awk_unseen_10": score,
        "verdict": verdict,
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave80_r002_awk_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 80_r002 VERDICT: {verdict} | mul={mul:.2f} | AWK={score}/10 | Drift={drift:+.4f}% | {out['elapsed_s']:.2f}s", flush=True)


if __name__ == "__main__":
    main()

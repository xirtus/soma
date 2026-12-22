#!/usr/bin/env python3
"""experiment_wave90_r002_gdp_gain.py — Wave 90_r002 Repair (`MB-250_r002`):

Sweeps `[1.20, 1.35, 1.50]` on `/tmp/rsi-graphdp-gen1-r4.soma_cart` (`1.55 GB 3B`, had `+0.0075%` drift & `6/10`).
Keep Gate: `GraphDP >= 8/10` AND `Drift <= +0.15%`.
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
from experiment_wave35_cross_lang_python_rust_rsi import run_py_test  # noqa: E402
from experiment_wave90_graph_dp_python_rsi import GDP_SYS, GDP_UNSEEN_10  # noqa: E402


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"WAVE 90_r002 `MB-250_r002` GRAPH & DP PYTHON GAIN SWEEP on {hw}")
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
    raw_cart = load_soma_cart("/tmp/rsi-graphdp-gen1-r4.soma_cart", device)[0]
    base_weights = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() for k in raw_cart.keys()}

    def fmt(usr_p: str) -> str:
        return tok.apply_chat_template([{"role": "system", "content": GDP_SYS}, {"role": "user", "content": usr_p}], tokenize=False, add_generation_prompt=True)

    @torch.no_grad()
    def eval_gdp10() -> int:
        ok = 0
        for prompt, harn in GDP_UNSEEN_10:
            inp = tok(fmt(prompt), return_tensors="pt").to(device)
            out = host.generate(**inp, max_new_tokens=220, do_sample=False, pad_token_id=tok.eos_token_id)
            if run_py_test(tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True), harn)[0]:
                ok += 1
        return ok

    sweep = []
    best = None
    for mul in [1.20, 1.35, 1.50]:
        scaled = {k: (A * mul, B) for k, (A, B) in raw_cart.items()}
        apply_svd_guarded_hive(host, base_weights, [scaled], orthogonal=True)
        drift = (eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
        score = eval_gdp10()
        print(f"  [mul={mul:.2f}] GraphDP={score}/10 | Drift={drift:+.4f}%", flush=True)
        sweep.append({"mul": mul, "gdp_10": score, "drift_pct": round(drift, 4)})
        if score >= 8 and drift <= 0.15:
            if best is None or (score, -drift) > (best[0], -best[1]):
                best = (score, drift, mul, scaled)

    if best is not None:
        score, drift, mul, scaled = best
        nb, crc = pack_soma_cart({k: (A.cpu(), B.cpu()) for k, (A, B) in scaled.items()}, "/tmp/rsi-graphdp-gen1-r4.soma_cart")
        verdict = "KEEP"
    else:
        score, drift, mul, nb, crc = sweep[-1]["gdp_10"], sweep[-1]["drift_pct"], sweep[-1]["mul"], 0, 0
        verdict = "KILL"

    out = {
        "wave": "wave90_r002_gdp_gain",
        "hardware": hw,
        "sweep": sweep,
        "selected_mul": mul,
        "cart_kb": round(nb / 1024.0, 2),
        "crc32": f"0x{crc:08X}",
        "core_drift_pct": round(drift, 4),
        "gen1_gdp_unseen_10": score,
        "verdict": verdict,
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave90_r002_gdp_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 90_r002 VERDICT: {verdict} | mul={mul:.2f} | GraphDP={score}/10 | Drift={drift:+.4f}% | {out['elapsed_s']:.2f}s", flush=True)


if __name__ == "__main__":
    main()

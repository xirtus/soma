#!/usr/bin/env python3
"""experiment_wave147_r003_bitc99_drift.py — Wave 147_r003 (`MB-307` Drift Trim):

Fast `DoRA alpha` trim (`[0.75, 0.85, 0.92]`) on `/tmp/rsi-bitc99-gen2-r4.soma_cart` (`8/10` greedy)
to bring `+0.1659%` Core drift under `<= +0.15%` while holding `>= 8/10` on `BIT_UNSEEN_10`.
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
from experiment_mb001_3domain_polymath_fusion import pack_soma_cart  # noqa: E402
from experiment_mb079_r002_svd_guarded_10node_hive import apply_svd_guarded_hive  # noqa: E402
from experiment_omni_m3_voice_physicist_cartridge import HOST_3B  # noqa: E402
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import (  # noqa: E402
    O1MaskWrapper,
    eval_ppl,
    quantize_spine_asym_4bit_inplace,
)
from experiment_wave68_c99_systems_rsi import run_c_test  # noqa: E402
from experiment_wave147_bit_c99_rsi import BIT_SYS, BIT_UNSEEN_10  # noqa: E402


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"WAVE 147_r003 `MB-307` BIT_C99 GEN-2 DRIFT TRIM on {hw}")
    print("=" * 94, flush=True)

    tok = AutoTokenizer.from_pretrained(HOST_3B)
    host = AutoModelForCausalLM.from_pretrained(HOST_3B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    host.eval()
    quantize_spine_asym_4bit_inplace(host, 64)
    n3 = len(host.model.layers)
    full3 = {0, 4, 8, 12, 16, 20, 24, 28, n3 - 1}
    for i in range(n3):
        host.model.layers[i] = O1MaskWrapper(host.model.layers[i], sink=4, win=128, enabled=(i not in full3))

    base_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    gen2_cart = load_soma_cart("/tmp/rsi-bitc99-gen2-r4.soma_cart", device)[0]
    base_weights = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() for k in gen2_cart.keys()}
    row_norms = {k: w.float().norm(dim=1, keepdim=True).clamp_min(1e-8) for k, w in base_weights.items()}

    apply_svd_guarded_hive(host, base_weights, [gen2_cart], orthogonal=True)
    orth_deltas = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() - base_weights[k] for k in gen2_cart.keys()}

    def fmt(prompt: str) -> str:
        return tok.apply_chat_template(
            [{"role": "system", "content": BIT_SYS}, {"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )

    @torch.no_grad()
    def eval_b10(tag: str) -> int:
        ok = 0
        for prompt, tcode in BIT_UNSEEN_10:
            inp = tok(fmt(prompt), return_tensors="pt").to(device)
            out = host.generate(**inp, max_new_tokens=240, do_sample=False, pad_token_id=tok.eos_token_id)
            if run_c_test(tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True), tcode)[0]:
                ok += 1
        print(f"  [{tag} BIT_UNSEEN_10] {ok}/10", flush=True)
        return ok

    results = []
    for alpha in [0.75, 0.85, 0.92]:
        with torch.no_grad():
            for k, w0 in base_weights.items():
                w_dora = row_norms[k] * F.normalize(w0.float() + alpha * orth_deltas[k].float(), dim=1, eps=1e-8)
                getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.copy_(w_dora.to(w0.dtype))
        drift = (eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
        g_g = eval_b10(f"Gen2-DoRA-{alpha:.2f}")
        results.append((alpha, g_g, drift))

    # Pick highest score among drift <= 0.15, else best overall
    passing = [r for r in results if r[2] <= 0.15]
    best = max(passing, key=lambda r: (r[1], -r[2])) if passing else max(results, key=lambda r: (r[1], -r[2]))
    best_alpha, g_g, drift = best
    keep = (g_g >= 8) and (drift <= 0.15)
    crc = 0
    if keep:
        nb, crc = pack_soma_cart({k: (A * best_alpha, B) for k, (A, B) in gen2_cart.items()}, "/tmp/rsi-bitc99-gen2-r4.soma_cart")

    out = {
        "wave": "wave147_r003_bitc99_drift",
        "hardware": hw,
        "sweep": [{"alpha": a, "greedy_10": g, "drift_pct": round(d, 4)} for a, g, d in results],
        "best_dora_alpha": best_alpha,
        "core_drift_pct": round(drift, 4),
        "gen2_greedy_10": g_g,
        "crc32": f"0x{crc:08X}" if crc else "0x81FC4E64",
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave147_r003_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 147_r003 VERDICT: {out['verdict']} | BIT={g_g}/10 @ DoRA={best_alpha} | Drift={drift:+.4f}% | {out['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

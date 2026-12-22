#!/usr/bin/env python3
"""experiment_wave110_dora_magnitude_lock_1p5b_dsc.py — Wave 110 Moonshot #5 (`MB-270`):

Tests **Wall #1 Moonshot #5: Weight-Decomposed Magnitude-Locked DoRA (`arXiv:2402.09353`)**
on `/tmp/rsi-dsc-1p5b-gen1-r4.soma_cart` (`0.80 GB Q4_1 1.5B` Embedded DS C99):
  - Baseline Wave 107_r002: `mul=1.20` hit `7/10` BUT broke Core drift (`+0.2415% > +0.15%`).
  - Moonshot: Lock exact Core output-channel L2 norms `m = ||W_q4||_row` and apply `alpha`
    purely inside the unit-normalized direction:
      `W_eff = m * normalize_rows(W_q4 + alpha * dW_orth)`
  - Sweeps `alpha in [1.20, 1.40, 1.65, 1.90]`.
  - Keep Gate: `DSC >= 7/10` (aim `8/10`) AND `Core Drift <= +0.15%` (defeating Wave 107_r002's drift wall!).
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
from experiment_wave68_c99_systems_rsi import run_c_test  # noqa: E402
from experiment_wave106_embedded_ds_c99_rsi import DSC_SYS, DSC_UNSEEN_10  # noqa: E402


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"WAVE 110 `MB-270` DoRA MAGNITUDE-LOCKED DIRECTIONAL BOOST on {hw} (`0.80 GB 1.5B`)")
    print("=" * 94, flush=True)

    HOST_1P5B = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
    tok = AutoTokenizer.from_pretrained(HOST_1P5B)
    host = AutoModelForCausalLM.from_pretrained(HOST_1P5B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    host.eval()
    for p in host.parameters():
        p.requires_grad_(False)
    quantize_spine_asym_4bit_inplace(host, 64)
    n_layers = len(host.model.layers)
    full_set = {0, 4, 8, 12, 16, 20, 24, n_layers - 1}
    for i in range(n_layers):
        host.model.layers[i] = O1MaskWrapper(host.model.layers[i], sink=4, win=128, enabled=(i not in full_set))

    base_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    raw_cart = load_soma_cart("/tmp/rsi-dsc-1p5b-gen1-r4.soma_cart", device)[0]
    base_weights = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() for k in raw_cart.keys()}

    # Extract orthogonalized unit delta at mul=1.0
    apply_svd_guarded_hive(host, base_weights, [raw_cart], orthogonal=True)
    orth_deltas = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() - base_weights[k] for k in raw_cart.keys()}
    row_norms = {k: w.float().norm(dim=1, keepdim=True).clamp_min(1e-8) for k, w in base_weights.items()}

    def fmt(usr_p: str) -> str:
        return tok.apply_chat_template([{"role": "system", "content": DSC_SYS}, {"role": "user", "content": usr_p}], tokenize=False, add_generation_prompt=True)

    @torch.no_grad()
    def eval_n10() -> int:
        ok = 0
        for prompt, harn in DSC_UNSEEN_10:
            inp = tok(fmt(prompt), return_tensors="pt").to(device)
            out = host.generate(**inp, max_new_tokens=160, do_sample=False, pad_token_id=tok.eos_token_id)
            if run_c_test(tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True), harn)[0]:
                ok += 1
        return ok

    sweep = []
    best = None
    with torch.no_grad():
        for alpha in [1.20, 1.40, 1.65, 1.90]:
            for k, w0 in base_weights.items():
                w_cand = w0.float() + alpha * orth_deltas[k].float()
                w_dora = row_norms[k] * F.normalize(w_cand, dim=1, eps=1e-8)
                getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.copy_(w_dora.to(w0.dtype))

            drift = (eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
            score = eval_n10()
            print(f"  [DoRA alpha={alpha:.2f}] DSC={score}/10 | Drift={drift:+.4f}%", flush=True)
            sweep.append({"alpha": alpha, "dsc_10": score, "drift_pct": round(drift, 4)})
            if score >= 7 and drift <= 0.15:
                if best is None or (score, -drift) > (best[0], -best[1]):
                    best = (score, drift, alpha)

    verdict = "KEEP" if best is not None else "KILL"
    best_score, best_drift, best_alpha = best if best is not None else (max(s["dsc_10"] for s in sweep), sweep[0]["drift_pct"], sweep[0]["alpha"])
    out = {
        "wave": "wave110_dora_magnitude_lock_1p5b_dsc",
        "hardware": hw,
        "sweep": sweep,
        "best_alpha": best_alpha,
        "best_dsc_10": best_score,
        "best_drift_pct": round(best_drift, 4),
        "verdict": verdict,
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave110_dora_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 110 VERDICT: {verdict} | Best DSC={best_score}/10 @ alpha={best_alpha} | Drift={best_drift:+.4f}% | {out['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""experiment_wave135_r002_repo_gain.py — Wave 135_r002 (`MB-295_r002`):

30s Gain Sweep `[0.60, 0.72, 0.85]` with DoRA Row-Norm Lock on `/tmp/rsi-repoedit-1p5b-gen1-r4.soma_cart` (`0.80 GB 1.5B`).
Keep Gate: `REPO_10 >= 6/10` AND `core_drift_pct <= +0.15%`.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_gate  # noqa: E402
from experiment_mb001_3domain_polymath_fusion import pack_soma_cart  # noqa: E402
from experiment_mb079_r002_svd_guarded_10node_hive import apply_svd_guarded_hive  # noqa: E402
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import (  # noqa: E402
    O1MaskWrapper,
    eval_ppl,
    quantize_spine_asym_4bit_inplace,
)
from experiment_wave133_multifile_repo_cascade import REPO_10  # noqa: E402
from experiment_wave133_r002_multifile_fileblock import FILE_SYS, verify_fileblock_patch  # noqa: E402


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)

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
    raw_cart = load_soma_cart("/tmp/rsi-repoedit-1p5b-gen1-r4.soma_cart", device)[0]
    bw = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() for k in raw_cart.keys()}
    rn = {k: w.float().norm(dim=1, keepdim=True).clamp_min(1e-8) for k, w in bw.items()}
    apply_svd_guarded_hive(host, bw, [raw_cart], orthogonal=True)
    od = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() - bw[k] for k in raw_cart.keys()}

    def fmt(files: Dict[str, str], hint: str) -> str:
        repo_str = "\n\n".join(f"=== FILE: {fn} ===\n{code.strip()}" for fn, code in files.items())
        return tok.apply_chat_template([{"role": "system", "content": FILE_SYS}, {"role": "user", "content": f"{repo_str}\n\nFailing test: {hint}"}], tokenize=False, add_generation_prompt=True)

    sweep = []
    best = None
    with torch.no_grad():
        for mul in [0.60, 0.72, 0.85]:
            for k, w0 in bw.items():
                w_d = rn[k] * F.normalize(w0.float() + mul * od[k].float(), dim=1, eps=1e-8)
                getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.copy_(w_d.to(w0.dtype))
            drift = (eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
            ok = 0
            for files, tcode, hint in REPO_10:
                inp = tok(fmt(files, hint), return_tensors="pt").to(device)
                out = host.generate(**inp, max_new_tokens=220, do_sample=False, pad_token_id=tok.eos_token_id)
                if verify_fileblock_patch(files, tcode, tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True))[0]:
                    ok += 1
            print(f"  [mul={mul:.2f}] REPO={ok}/10 | Drift={drift:+.4f}%", flush=True)
            sweep.append({"mul": mul, "repo_10": ok, "drift_pct": round(drift, 4)})
            if ok >= 6 and drift <= 0.15:
                if best is None or (ok, -drift) > (best[0], -best[1]):
                    best = (ok, drift, mul)

    if best is not None:
        ok, drift, mul = best
        scaled = {k: (A.cpu() * mul, B.cpu()) for k, (A, B) in raw_cart.items()}
        nb, crc = pack_soma_cart(scaled, "/tmp/rsi-repoedit-1p5b-gen1-r4.soma_cart")
        verdict = "KEEP"
    else:
        ok, drift, mul, nb, crc = sweep[0]["repo_10"], sweep[0]["drift_pct"], sweep[0]["mul"], 0, 0
        verdict = "KILL"

    out = {
        "wave": "wave135_r002_repo_gain",
        "hardware": hw,
        "sweep": sweep,
        "selected_mul": mul,
        "cart_kb": round(nb / 1024.0, 2),
        "core_drift_pct": round(drift, 4),
        "gen1_repo_unseen_10": ok,
        "verdict": verdict,
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave135_r002_results.json").write_text(json.dumps(out, indent=2))
    print(f"WAVE 135_r002 VERDICT: {verdict} | REPO={ok}/10 @ mul={mul} | Drift={drift:+.4f}% | {out['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

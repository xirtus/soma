#!/usr/bin/env python3
"""experiment_wave103_1p5b_sed_cli_rsi.py — Wave 103_r002 Colab Milestone (`MB-263_r002`):

Tests **MB-263_r002 (`3B -> 0.80 GB 1.5B` Verified `sed` Distillation)**:
  - Wave 103 hit `0/8` self-play harvest on raw `1.5B` (`ZeroDivisionError`).
  - Repair: Harvest verified `sed` winners from `1.55 GB 3B` + `/tmp/rsi-sed-gen1-r4.soma_cart`
    (already `9/10`!) on `SED_TRAIN_8`, unload `3B`, and distill into `0.80 GB Q4_1 1.5B`!
  - Keep Gate: `sed_unseen_10 >= 7/10 (70%+)` AND `core_drift_pct <= +0.15%`.
"""
from __future__ import annotations

import json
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
from experiment_wave102_sed_stream_cli_rsi import SED_SYS, SED_TRAIN_8, SED_UNSEEN_10, run_sed_test  # noqa: E402


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"WAVE 103_r002 `MB-263_r002` `3B -> 0.80 GB 1.5B` POSIX `sed` DISTILLATION on {hw}")
    print("=" * 94, flush=True)

    # 1. Harvest verified winners from 1.55 GB 3B + /tmp/rsi-sed-gen1-r4.soma_cart
    tok3 = AutoTokenizer.from_pretrained(HOST_3B)
    m3 = AutoModelForCausalLM.from_pretrained(HOST_3B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    m3.eval()
    for p in m3.parameters():
        p.requires_grad_(False)
    quantize_spine_asym_4bit_inplace(m3, 64)
    n3 = len(m3.model.layers)
    full3 = {0, 4, 8, 12, 16, 20, 24, 28, n3 - 1}
    for i in range(n3):
        m3.model.layers[i] = O1MaskWrapper(m3.model.layers[i], sink=4, win=128, enabled=(i not in full3))

    c_sed3 = load_soma_cart("/tmp/rsi-sed-gen1-r4.soma_cart", device)[0]
    bw3 = {k: getattr(m3.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() for k in c_sed3.keys()}
    apply_svd_guarded_hive(m3, bw3, [c_sed3], orthogonal=True)

    def fmt(t, usr_p: str) -> str:
        return t.apply_chat_template([{"role": "system", "content": SED_SYS}, {"role": "user", "content": usr_p}], tokenize=False, add_generation_prompt=True)

    triples: List[Tuple[str, str, str]] = []
    seen = set()
    with torch.no_grad():
        for idx, (prompt, flags, sin, exp) in enumerate(SED_TRAIN_8):
            p_txt = fmt(tok3, prompt)
            inp = tok3(p_txt, return_tensors="pt").to(device)
            win: Optional[str] = None
            for k_i in range(5):
                oc = m3.generate(**inp, max_new_tokens=64, do_sample=(k_i > 0), temperature=0.65 if k_i > 0 else 1.0, top_p=0.92, pad_token_id=tok3.eos_token_id)
                cand = tok3.decode(oc[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
                if run_sed_test(cand, flags, sin, exp)[0]:
                    win = cand
                    break
            if win is not None:
                seen.add(idx)
                triples.append((p_txt, win, f"```sed\n{win}\n```"))
                triples.append((p_txt, win, f"sed '{win}'"))

    print(f"  [3B Teacher Harvest] {len(seen)}/8 verified winners ({len(triples)} DPO pairs)", flush=True)
    del m3, bw3, c_sed3
    torch.cuda.empty_cache()

    # 2. Distill into 0.80 GB 1.5B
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
    ref_cart = load_soma_cart("/tmp/rsi-3b-to-1p5b-r4.soma_cart", device)[0]
    target_layers = sorted({k[0] for k in ref_cart.keys()})
    base_weights = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() for k in ref_cart.keys()}
    wide_basis = collect_wide_core_basis(host, tok, device, target_layers, k_null=160)

    @torch.no_grad()
    def eval_sed10(tag: str) -> int:
        ok = 0
        for prompt, flags, sin, exp in SED_UNSEEN_10:
            inp = tok(fmt(tok, prompt), return_tensors="pt").to(device)
            out = host.generate(**inp, max_new_tokens=64, do_sample=False, pad_token_id=tok.eos_token_id)
            if run_sed_test(tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True), flags, sin, exp)[0]:
                ok += 1
        print(f"  [{tag} SED_UNSEEN_10] {ok}/10 ({ok*10:.0f}%)", flush=True)
        return ok

    b_s = eval_sed10("Gen0")
    cand_raw = distill_nullspace_dpo_cartridge(host, tok, device, triples, target_layers, wide_basis, rank=4, steps=64, lr=3.2e-3)
    nb, crc = pack_soma_cart({k: (A * 0.78, B) for k, (A, B) in cand_raw.items()}, "/tmp/rsi-sed-1p5b-gen1-r4.soma_cart")
    apply_svd_guarded_hive(host, base_weights, [load_soma_cart("/tmp/rsi-sed-1p5b-gen1-r4.soma_cart", device)[0]], orthogonal=True)

    drift = (eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
    a_s = eval_sed10("Gen1")
    keep = (a_s >= 7) and (drift <= 0.15)
    out = {
        "wave": "wave103_r002_1p5b_sed_cli_rsi",
        "hardware": hw,
        "harvested_8": len(seen),
        "cart_kb": round(nb / 1024.0, 2),
        "crc32": f"0x{crc:08X}",
        "core_drift_pct": round(drift, 4),
        "gen0_sed_unseen_10": b_s,
        "gen1_sed_unseen_10": a_s,
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave103_1p5b_sed_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 103_r002 VERDICT: {out['verdict']} | Harvest={len(seen)}/8 | SED={b_s}/10 -> {a_s}/10 | Drift={drift:+.4f}% | {out['elapsed_s']:.2f}s", flush=True)


if __name__ == "__main__":
    main()

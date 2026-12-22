#!/usr/bin/env python3
"""experiment_wave62_regex_3b_to_0p8gb_1p5b.py — Wave 62 Colab Local Fast RSI Breakthrough:

Tests **MB-222 (`3B` Regex Self-Play -> `0.80 GB Q4_1 1.5B` Edge Host, `0` Human Labels!)**:
  - `0.80 GB 1.5B` already hits `12/16` Rust bugs + `10/10` JSON + `7/10` SQL (`MB-218`/`MB-219`).
  - Now we distill `3B`'s self-verified `REGEX_TRAIN_8` winners (`0` human labels!) into a `94.4 KB`
    cartridge (`/tmp/rsi-regex-3b-to-1p5b-r4.soma_cart`) on **`0.80 GB Q4_1 1.5B`**.
  - Keep Gate: `regex_unseen_10 >= 6/10 (60%+)` AND `core_drift_pct <= +0.30%`!
"""
from __future__ import annotations

import gc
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
from experiment_wave60_regex_zero_teacher_rsi import (  # noqa: E402
    REGEX_SYS,
    REGEX_TRAIN_8,
    REGEX_UNSEEN_10,
    run_regex_test,
)


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"WAVE 62 `MB-222` `3B` REGEX SELF-PLAY -> `0.80 GB Q4_1 1.5B` EDGE TRANSFER on {hw}")
    print("=" * 94, flush=True)

    tk3 = AutoTokenizer.from_pretrained(HOST_3B)
    md3 = AutoModelForCausalLM.from_pretrained(HOST_3B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    md3.eval()
    for p in md3.parameters():
        p.requires_grad_(False)
    quantize_spine_asym_4bit_inplace(md3, 64)
    nl3 = len(md3.model.layers)
    fs3 = {0, 4, 8, 12, 16, 20, 24, 28, nl3 - 1}
    for i in range(nl3):
        md3.model.layers[i] = O1MaskWrapper(md3.model.layers[i], sink=4, win=128, enabled=(i not in fs3))

    def fmt(tk, usr_p: str) -> str:
        return tk.apply_chat_template([{"role": "system", "content": REGEX_SYS}, {"role": "user", "content": usr_p}], tokenize=False, add_generation_prompt=True)

    harvested: List[Tuple[str, str, str]] = []
    with torch.no_grad():
        for usr_p, pos, neg_list in REGEX_TRAIN_8:
            inp = tk3(fmt(tk3, usr_p), return_tensors="pt").to(device)
            og = md3.generate(**inp, max_new_tokens=96, do_sample=False, pad_token_id=tk3.eos_token_id)
            rg = tk3.decode(og[0][inp["input_ids"].shape[1] :], skip_special_tokens=True).strip()
            ok, err = run_regex_test(rg, pos, neg_list)
            neg = f"```regex\n{rg}\n```" if ok else rg
            win: Optional[str] = rg if ok else None
            if win is None:
                id_p = tk3(fmt(tk3, f"{usr_p}\nError: {err}. Output ONLY the raw regex pattern."), return_tensors="pt").to(device)
                for k_i in range(4):
                    si = id_p if k_i == 0 else inp
                    oc = md3.generate(**si, max_new_tokens=96, do_sample=(k_i > 0), temperature=0.72 if k_i > 0 else 1.0, top_p=0.92, pad_token_id=tk3.eos_token_id)
                    cand = "\n".join(ln for ln in tk3.decode(oc[0][si["input_ids"].shape[1] :], skip_special_tokens=True).splitlines() if not ln.strip().startswith("```")).strip()
                    if run_regex_test(cand, pos, neg_list)[0]:
                        win = cand
                        break
            if win is not None:
                harvested.append((usr_p, win, neg))
    print(f"  [3B Regex Harvest] {len(harvested)}/8 verified winners", flush=True)

    del md3
    gc.collect()
    torch.cuda.empty_cache()

    HOST_1P5B = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
    tk15 = AutoTokenizer.from_pretrained(HOST_1P5B)
    md15 = AutoModelForCausalLM.from_pretrained(HOST_1P5B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    md15.eval()
    for p in md15.parameters():
        p.requires_grad_(False)
    quantize_spine_asym_4bit_inplace(md15, 64)
    nl15 = len(md15.model.layers)
    fs15 = {0, 4, 8, 12, 16, 20, 24, nl15 - 1}
    for i in range(nl15):
        md15.model.layers[i] = O1MaskWrapper(md15.model.layers[i], sink=4, win=128, enabled=(i not in fs15))

    base_ppl15 = eval_ppl(md15, tk15, device, eval_gate.HELD_OUT_DOMAINS)
    tl15 = [6, 10, 14, 18, 22, 25]
    bw15 = {(l, pn): getattr(md15.model.layers[l].layer.self_attn, pn).weight.detach().clone() for l in tl15 for pn in ("q_proj", "v_proj", "o_proj")}
    cb15 = collect_wide_core_basis(md15, tk15, device, tl15, k_null=96)

    @torch.no_grad()
    def eval15_rx() -> int:
        ok = 0
        for p, pos, neg in REGEX_UNSEEN_10:
            inp = tk15(fmt(tk15, p), return_tensors="pt").to(device)
            out = md15.generate(**inp, max_new_tokens=96, do_sample=False, pad_token_id=tk15.eos_token_id)
            if run_regex_test(tk15.decode(out[0][inp["input_ids"].shape[1] :], skip_special_tokens=True), pos, neg)[0]:
                ok += 1
        return ok

    b_rx = eval15_rx()
    triples15 = []
    for usr_p, win, neg in harvested:
        pt = fmt(tk15, usr_p)
        triples15.append((pt, win, neg))
        if "```" not in neg:
            triples15.append((pt, win, f"```regex\n{win}\n```"))

    c15 = distill_nullspace_dpo_cartridge(md15, tk15, device, triples15, tl15, cb15, rank=4, steps=64, lr=3.6e-3)
    nb15, crc15 = pack_soma_cart({k: (A * 0.78, B) for k, (A, B) in c15.items()}, "/tmp/rsi-regex-3b-to-1p5b-r4.soma_cart")
    apply_svd_guarded_hive(md15, bw15, [load_soma_cart("/tmp/rsi-regex-3b-to-1p5b-r4.soma_cart", device)[0]], orthogonal=True)

    drift15 = (eval_ppl(md15, tk15, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl15) / base_ppl15 * 100.0
    a_rx = eval15_rx()
    keep = (a_rx >= 6) and (drift15 <= 0.30)
    out = {
        "wave": "wave62_regex_3b_to_0p8gb_1p5b",
        "hardware": hw,
        "harvested_8": len(harvested),
        "cart_kb": round(nb15 / 1024.0, 2),
        "crc32": f"0x{crc15:08X}",
        "base_regex_10": b_rx,
        "after_regex_10": a_rx,
        "core_drift_pct": round(drift15, 4),
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave62_regex_1p5b_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 62 VERDICT: {out['verdict']} | 0.80GB 1.5B Regex={b_rx}->{a_rx}/10 | Drift={drift15:+.4f}% | {out['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()

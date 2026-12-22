#!/usr/bin/env python3
"""experiment_wave34_polymath_3b_to_0p8gb_1p5b_edge.py — Wave 34 Colab Local Fast RSI Breakthrough:

Tests **MB-194 (`3B` CoT-Proxy Self-Play Polymath Transfer -> `0.80 GB Q4_1 1.5B` Edge Host, `0` Human Labels!)**:
  - In Wave 29 (`MB-187`), `0.80 GB Q4_1 1.5B` hit a solo self-play floor (`0/16 -> 0/16`).
  - In Wave 30 (`MB-189`), `3B`'s self-play bug-fix cartridge (`94.4 KB`) lifted `0.80 GB 1.5B` `0/16 -> 11/16`
    at `-0.6912%` Core healing.
  - Now we test whether `3B + CoT-Proxy` self-play across **BOTH** `RSI_TRAIN_16` (bug fixes) **AND**
    `ALGO_TRAIN_8` (from-scratch algorithms) can be distilled into ONE `94.4 KB` `.soma_cart` on
    **`0.80 GB Q4_1 1.5B`** (`< 1 GB` RAM!) to unlock **both** skills simultaneously!
  - Keep Gate: `0.80 GB 1.5B` achieves `bugs_16 >= 10/16 (62.5%+)` AND `algo_12 >= 5/12 (41.7%+)`
    AND `core_drift_pct <= +0.30%`!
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
    ensure_rustc,
    eval_ppl,
    quantize_spine_asym_4bit_inplace,
)
from experiment_wave24_rsi_3gen_and_fast_m5_target import (  # noqa: E402
    RSI_RUST_SYS,
    RSI_TRAIN_16,
    RSI_UNSEEN_16,
    run_rustc_test,
)
from experiment_wave29_hard_rust_algorithms_and_3b_to_1p5b_rsi import (  # noqa: E402
    ALGO_SYS,
    ALGO_TRAIN_8,
    ALGO_UNSEEN_12,
)


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    here = Path(__file__).resolve().parent
    print("=" * 94)
    print(f"WAVE 34 `MB-194` `3B` POLYMATH SELF-PLAY -> `0.80 GB Q4_1 1.5B` EDGE TRANSFER on {hw}")
    print("=" * 94, flush=True)

    ensure_rustc()

    # 1. Harvest 3B + CoT-Proxy self-play across RSI_TRAIN_16 + ALGO_TRAIN_8 (0 human labels!)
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

    c_cot = load_soma_cart(str(here / "cot-proxy-frontier-r4.soma_cart"), device)[0]
    bw3 = {k: getattr(md3.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() for k in c_cot.keys()}
    apply_svd_guarded_hive(md3, bw3, [c_cot], orthogonal=True)

    def fmt(tk, sys_p: str, usr_p: str) -> str:
        return tk.apply_chat_template([{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}], tokenize=False, add_generation_prompt=True)

    harvested: List[Tuple[str, str, str, str]] = []  # (sys_p, usr_p, winner, neg)
    pool = [(tid, p, h, RSI_RUST_SYS, 128) for tid, p, h in RSI_TRAIN_16] + [
        (f"algo_{idx_a}", p, h, ALGO_SYS, 220) for idx_a, (p, h) in enumerate(ALGO_TRAIN_8)
    ]
    with torch.no_grad():
        for tid, usr_p, harn, sys_p, max_tok in pool:
            inp = tk3(fmt(tk3, sys_p, usr_p), return_tensors="pt").to(device)
            og = md3.generate(**inp, max_new_tokens=max_tok, do_sample=False, pad_token_id=tk3.eos_token_id)
            rg = tk3.decode(og[0][inp["input_ids"].shape[1] :], skip_special_tokens=True).strip()
            ok, err = run_rustc_test(rg, harn, allow_strip=False)
            neg = f"```rust\n{usr_p}\n```" if ok else rg
            win: Optional[str] = rg if ok else None
            if win is None:
                id_p = tk3(fmt(tk3, sys_p, f"{usr_p}\n// Previous attempt failed `rustc --test` with: {err}\n// Output ONLY raw Rust code with zero markdown fences."), return_tensors="pt").to(device)
                for k_i in range(4):
                    si = id_p if k_i == 0 else inp
                    oc = md3.generate(**si, max_new_tokens=max_tok, do_sample=(k_i > 0), temperature=0.72 if k_i > 0 else 1.0, top_p=0.92, pad_token_id=tk3.eos_token_id)
                    cand = "\n".join(ln for ln in tk3.decode(oc[0][si["input_ids"].shape[1] :], skip_special_tokens=True).splitlines() if not ln.strip().startswith("```")).strip()
                    if run_rustc_test(cand, harn, allow_strip=False)[0]:
                        win = cand
                        break
            if win is not None:
                harvested.append((sys_p, usr_p, win, neg))
    print(f"  [3B+CoTProxy Harvest] {len(harvested)}/24 self-verified tasks!", flush=True)

    del md3
    gc.collect()
    torch.cuda.empty_cache()

    # 2. Distill into `0.80 GB Q4_1 1.5B` Edge Host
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
    def eval15(tasks, sys_p: str, max_tok: int, tag: str) -> int:
        ok = 0
        for item in tasks:
            usr_p, harn = item[-2], item[-1]
            inp = tk15(fmt(tk15, sys_p, usr_p), return_tensors="pt").to(device)
            out = md15.generate(**inp, max_new_tokens=max_tok, do_sample=False, pad_token_id=tk15.eos_token_id)
            if run_rustc_test(tk15.decode(out[0][inp["input_ids"].shape[1] :], skip_special_tokens=True), harn, allow_strip=False)[0]:
                ok += 1
        print(f"  [1.5B {tag}] {ok}/{len(tasks)} ({ok/len(tasks)*100:.1f}%)", flush=True)
        return ok

    b_bugs = eval15(RSI_UNSEEN_16, RSI_RUST_SYS, 128, "Base_Bugs")
    b_algo = eval15(ALGO_UNSEEN_12, ALGO_SYS, 220, "Base_Algo")

    triples15 = []
    for sys_p, usr_p, win, neg in harvested:
        pt = fmt(tk15, sys_p, usr_p)
        triples15.append((pt, win, neg))
        if "```" not in neg:
            triples15.append((pt, win, f"```rust\n{win}\n```"))

    c15 = distill_nullspace_dpo_cartridge(md15, tk15, device, triples15, tl15, cb15, rank=4, steps=88, lr=3.8e-3)
    nb15, crc15 = pack_soma_cart({k: (A * 0.85, B) for k, (A, B) in c15.items()}, "/tmp/rsi-polymath-3b-to-1p5b-r4.soma_cart")
    apply_svd_guarded_hive(md15, bw15, [load_soma_cart("/tmp/rsi-polymath-3b-to-1p5b-r4.soma_cart", device)[0]], orthogonal=True)

    drift15 = (eval_ppl(md15, tk15, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl15) / base_ppl15 * 100.0
    a_bugs = eval15(RSI_UNSEEN_16, RSI_RUST_SYS, 128, "Polymath_Bugs")
    a_algo = eval15(ALGO_UNSEEN_12, ALGO_SYS, 220, "Polymath_Algo")

    keep = (a_bugs >= 10) and (a_algo >= 5) and (drift15 <= 0.30)
    out = {
        "wave": "wave34_polymath_3b_to_0p8gb_1p5b_edge",
        "hardware": hw,
        "harvested_24": len(harvested),
        "cart_kb": round(nb15 / 1024.0, 2),
        "crc32": f"0x{crc15:08X}",
        "base_bugs_16": b_bugs,
        "base_algo_12": b_algo,
        "after_bugs_16": a_bugs,
        "after_algo_12": a_algo,
        "core_drift_pct": round(drift15, 4),
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave34_polymath_1p5b_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 34 VERDICT: {out['verdict']} | 0.80GB 1.5B Bugs={b_bugs}->{a_bugs}/16 | Algo={b_algo}->{a_algo}/12 | Drift={drift15:+.4f}% | {out['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()

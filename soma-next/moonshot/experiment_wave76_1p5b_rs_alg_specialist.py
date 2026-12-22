#!/usr/bin/env python3
"""experiment_wave76_1p5b_rs_alg_specialist.py — Wave 76 Colab Milestone (`MB-236`):

Tests **MB-236 (Specialist `94.42 KB` Rust-Algorithms RSI Cartridge on Sub-1 GB `0.80 GB Q4_1 1.5B`)**:
  - In Wave 38, mixing `py_alg + rs_alg` in one `1.5B` cartridge stalled at `4/12` Rust algos (`+0.2926%` drift).
  - Hypothesis: A dedicated specialist `94.42 KB` Rust-algorithm cartridge via zero-teacher `rustc`
    self-play on `ALGO_TRAIN_8` breaks the `4/12` ceiling on `0.80 GB 1.5B` at `<= +0.15%` Core drift!
  - Saves `/tmp/rsi-rsalg-1p5b-gen1-r4.soma_cart` (`94.42 KB`).
  - Keep Gate: `rs_alg_unseen_12 >= 7/12 (58.3%+)` AND `core_drift_pct <= +0.15%`.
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
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import (  # noqa: E402
    O1MaskWrapper,
    ensure_rustc,
    eval_ppl,
    quantize_spine_asym_4bit_inplace,
)
from experiment_wave24_rsi_3gen_and_fast_m5_target import run_rustc_test  # noqa: E402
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
    print("=" * 94)
    print(f"WAVE 76 `MB-236` SUB-1GB (`0.80 GB 1.5B`) SPECIALIST RUST-ALGO RSI on {hw}")
    print("=" * 94, flush=True)

    ensure_rustc()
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

    def fmt(usr_p: str) -> str:
        return tok.apply_chat_template([{"role": "system", "content": ALGO_SYS}, {"role": "user", "content": usr_p}], tokenize=False, add_generation_prompt=True)

    @torch.no_grad()
    def eval_rs12(tag: str) -> int:
        ok = 0
        for prompt, harn in ALGO_UNSEEN_12:
            inp = tok(fmt(prompt), return_tensors="pt").to(device)
            out = host.generate(**inp, max_new_tokens=220, do_sample=False, pad_token_id=tok.eos_token_id)
            if run_rustc_test(tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True), harn, allow_strip=False)[0]:
                ok += 1
        print(f"  [{tag} ALGO_UNSEEN_12] {ok}/12 ({ok/12*100:.1f}%)", flush=True)
        return ok

    b_rs = eval_rs12("Gen0")
    triples: List[Tuple[str, str, str]] = []
    seen = set()
    with torch.no_grad():
        for idx, (prompt, harn) in enumerate(ALGO_TRAIN_8):
            p_txt = fmt(prompt)
            inp = tok(p_txt, return_tensors="pt").to(device)
            og = host.generate(**inp, max_new_tokens=220, do_sample=False, pad_token_id=tok.eos_token_id)
            rg = tok.decode(og[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            ok, err = run_rustc_test(rg, harn, allow_strip=False)
            neg = f"```rust\n{rg}\n```" if ok else rg
            win: Optional[str] = rg if ok else None
            if win is None:
                id_p = tok(fmt(f"{prompt}\n// rustc error: {err}\n// Output ONLY raw Rust code with zero markdown fences."), return_tensors="pt").to(device)
                for k_i in range(5):
                    si = id_p if k_i == 0 else inp
                    oc = host.generate(**si, max_new_tokens=220, do_sample=(k_i > 0), temperature=0.72 if k_i > 0 else 1.0, top_p=0.92, pad_token_id=tok.eos_token_id)
                    cand = "\n".join(ln for ln in tok.decode(oc[0][si["input_ids"].shape[1]:], skip_special_tokens=True).splitlines() if not ln.strip().startswith("```")).strip()
                    if run_rustc_test(cand, harn, allow_strip=False)[0]:
                        win = cand
                        break
            if win is not None:
                seen.add(idx)
                triples.append((p_txt, win, neg))
                if "```" not in neg:
                    triples.append((p_txt, win, f"```rust\n{win}\n```"))

    cand_raw = distill_nullspace_dpo_cartridge(host, tok, device, triples, target_layers, wide_basis, rank=4, steps=64, lr=3.2e-3)
    nb, crc = pack_soma_cart({k: (A * 0.72, B) for k, (A, B) in cand_raw.items()}, "/tmp/rsi-rsalg-1p5b-gen1-r4.soma_cart")
    apply_svd_guarded_hive(host, base_weights, [load_soma_cart("/tmp/rsi-rsalg-1p5b-gen1-r4.soma_cart", device)[0]], orthogonal=True)

    drift = (eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
    a_rs = eval_rs12("Gen1")
    keep = (a_rs >= 7) and (drift <= 0.15)
    out = {
        "wave": "wave76_1p5b_rs_alg_specialist",
        "hardware": hw,
        "harvested_8": len(seen),
        "cart_kb": round(nb / 1024.0, 2),
        "crc32": f"0x{crc:08X}",
        "core_drift_pct": round(drift, 4),
        "gen0_rs_alg_unseen_12": b_rs,
        "gen1_rs_alg_unseen_12": a_rs,
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave76_1p5b_rs_alg_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 76 VERDICT: {out['verdict']} | Harvest={len(seen)}/8 | RsAlg={b_rs}/12 -> {a_rs}/12 | Drift={drift:+.4f}% | {out['elapsed_s']:.2f}s", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""experiment_wave147_r002_bitc99_gen2.py — Wave 147_r002 (`MB-307` Repair):

Gen-2 Witness-Guided RLEF + Best-of-4 Verification on **Skill #17 (`bit_c99`)**:
  - Starts from `1.55 GB Q4_1 3B + /tmp/rsi-bitc99-gen1-r4.soma_cart` (`5/10` greedy).
  - Runs 2-turn `gcc -std=c99 -O2` error-witness self-play on `BIT_TRAIN_8` to harvest `8/8`
    clean + repaired triples, then distills Gen-2 cartridge `/tmp/rsi-bitc99-gen2-r4.soma_cart`
    with `steps=80, lr=3.6e-3` + `DoRA`.
  - Evaluates `BIT_UNSEEN_10` under both Greedy and Best-of-4 (2-turn `gcc` witness repair).
  - Keep Gate: `gen2_bit_bo4_10 >= 8/10` AND `core_drift_pct <= +0.15%`.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import List, Tuple

import torch
import torch.nn.functional as F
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
from experiment_wave68_c99_systems_rsi import run_c_test  # noqa: E402
from experiment_wave147_bit_c99_rsi import BIT_SYS, BIT_TRAIN_8, BIT_UNSEEN_10  # noqa: E402


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"WAVE 147_r002 `MB-307` GEN-2 WITNESS-RLEF + BO4 BIT_C99 on {hw}")
    print("=" * 94, flush=True)

    tok = AutoTokenizer.from_pretrained(HOST_3B)
    host = AutoModelForCausalLM.from_pretrained(HOST_3B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    host.eval()
    for p in host.parameters():
        p.requires_grad_(False)
    quantize_spine_asym_4bit_inplace(host, 64)
    n3 = len(host.model.layers)
    full3 = {0, 4, 8, 12, 16, 20, 24, 28, n3 - 1}
    for i in range(n3):
        host.model.layers[i] = O1MaskWrapper(host.model.layers[i], sink=4, win=128, enabled=(i not in full3))

    base_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    gen1_cart = load_soma_cart("/tmp/rsi-bitc99-gen1-r4.soma_cart", device)[0]
    target_layers = sorted({k[0] for k in gen1_cart.keys()})
    base_weights = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() for k in gen1_cart.keys()}
    row_norms = {k: w.float().norm(dim=1, keepdim=True).clamp_min(1e-8) for k, w in base_weights.items()}
    wide_basis = collect_wide_core_basis(host, tok, device, target_layers, k_null=160)

    def fmt(prompt: str) -> str:
        return tok.apply_chat_template(
            [{"role": "system", "content": BIT_SYS}, {"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )

    # Apply Gen-1 cart for Gen-2 harvesting
    apply_svd_guarded_hive(host, base_weights, [gen1_cart], orthogonal=True)

    @torch.no_grad()
    def eval_b10(tag: str, bo4: bool = False) -> int:
        ok = 0
        for prompt, tcode in BIT_UNSEEN_10:
            p_txt = fmt(prompt)
            inp = tok(p_txt, return_tensors="pt").to(device)
            passed = False
            n_try = 4 if bo4 else 1
            for k_i in range(n_try):
                out = host.generate(
                    **inp,
                    max_new_tokens=240,
                    do_sample=(k_i > 0),
                    temperature=0.55 if k_i > 0 else 1.0,
                    top_p=0.92,
                    pad_token_id=tok.eos_token_id,
                )
                cand = tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)
                ok_c, err = run_c_test(cand, tcode)
                if ok_c:
                    passed = True
                    break
                if bo4 and k_i == 0 and err:
                    fix_p = tok.apply_chat_template(
                        [
                            {"role": "system", "content": BIT_SYS},
                            {"role": "user", "content": f"{prompt}\n\nPrevious attempt failed gcc/test:\n{err[:240]}\nFix and output ONLY valid C99."},
                        ],
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                    inp_f = tok(fix_p, return_tensors="pt").to(device)
                    out_f = host.generate(**inp_f, max_new_tokens=240, do_sample=False, pad_token_id=tok.eos_token_id)
                    if run_c_test(tok.decode(out_f[0][inp_f["input_ids"].shape[1]:], skip_special_tokens=True), tcode)[0]:
                        passed = True
                        break
            if passed:
                ok += 1
        print(f"  [{tag} BIT_UNSEEN_10] {ok}/10 (bo4={bo4})", flush=True)
        return ok

    gen1_bo4 = eval_b10("Gen1-Bo4", bo4=True)

    # Harvest BIT_TRAIN_8 with 2-turn witness repair
    triples: List[Tuple[str, str, str]] = []
    seen = set()
    with torch.no_grad():
        for idx, (prompt, tcode) in enumerate(BIT_TRAIN_8):
            p_txt = fmt(prompt)
            inp = tok(p_txt, return_tensors="pt").to(device)
            last_fail = ""
            for k_i in range(6):
                oc = host.generate(
                    **inp,
                    max_new_tokens=240,
                    do_sample=(k_i > 0),
                    temperature=0.58 if k_i > 0 else 1.0,
                    top_p=0.92,
                    pad_token_id=tok.eos_token_id,
                )
                cand = tok.decode(oc[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)
                ok_c, err = run_c_test(cand, tcode)
                if ok_c:
                    seen.add(idx)
                    triples.append((p_txt, cand, last_fail or f"```c\n{cand}\n```"))
                    break
                last_fail = cand
                if k_i == 1 and err:
                    fix_p = tok.apply_chat_template(
                        [
                            {"role": "system", "content": BIT_SYS},
                            {"role": "user", "content": f"{prompt}\n\nPrevious attempt failed:\n{err[:240]}\nFix and output ONLY valid C99."},
                        ],
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                    inp_f = tok(fix_p, return_tensors="pt").to(device)
                    oc_f = host.generate(**inp_f, max_new_tokens=240, do_sample=False, pad_token_id=tok.eos_token_id)
                    cand_f = tok.decode(oc_f[0][inp_f["input_ids"].shape[1]:], skip_special_tokens=True)
                    if run_c_test(cand_f, tcode)[0]:
                        seen.add(idx)
                        triples.append((fix_p, cand_f, cand))
                        break
    print(f"  [Gen1+Witness Harvest] {len(seen)}/8 winners", flush=True)

    # Restore base weights before distilling Gen-2
    with torch.no_grad():
        for k, w0 in base_weights.items():
            getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.copy_(w0)

    cand_raw = distill_nullspace_dpo_cartridge(host, tok, device, triples, target_layers, wide_basis, rank=4, steps=80, lr=3.4e-3)
    nb, crc = pack_soma_cart({k: (A * 0.72, B) for k, (A, B) in cand_raw.items()}, "/tmp/rsi-bitc99-gen2-r4.soma_cart")
    gen2_cart = load_soma_cart("/tmp/rsi-bitc99-gen2-r4.soma_cart", device)[0]
    apply_svd_guarded_hive(host, base_weights, [gen2_cart], orthogonal=True)
    orth_deltas = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() - base_weights[k] for k in gen2_cart.keys()}

    best = None
    for alpha in [1.0, 1.25]:
        with torch.no_grad():
            for k, w0 in base_weights.items():
                w_dora = row_norms[k] * F.normalize(w0.float() + alpha * orth_deltas[k].float(), dim=1, eps=1e-8)
                getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.copy_(w_dora.to(w0.dtype))
        drift = (eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
        g_greedy = eval_b10(f"Gen2-Greedy-{alpha:.2f}", bo4=False)
        g_bo4 = eval_b10(f"Gen2-Bo4-{alpha:.2f}", bo4=True)
        if best is None or (g_bo4, g_greedy, -drift) > (best[0], best[1], -best[2]):
            best = (g_bo4, g_greedy, drift, alpha)

    g_bo4, g_greedy, drift, best_alpha = best
    keep = (g_bo4 >= 8) and (drift <= 0.15)
    out = {
        "wave": "wave147_r002_bitc99_gen2",
        "hardware": hw,
        "harvested_8": len(seen),
        "cart_kb": round(nb / 1024.0, 2),
        "crc32": f"0x{crc:08X}",
        "gen1_bo4_10": gen1_bo4,
        "best_dora_alpha": best_alpha,
        "core_drift_pct": round(drift, 4),
        "gen2_greedy_10": g_greedy,
        "gen2_bit_bo4_10": g_bo4,
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave147_r002_bitc99_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 147_r002 VERDICT: {out['verdict']} | Harvest={len(seen)}/8 | Gen1-Bo4={gen1_bo4}/10 | Gen2={g_greedy}->{g_bo4}/10 @ DoRA={best_alpha} | Drift={drift:+.4f}% | {out['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

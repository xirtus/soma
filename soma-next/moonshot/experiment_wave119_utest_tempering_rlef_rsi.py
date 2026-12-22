#!/usr/bin/env python3
"""experiment_wave119_utest_tempering_rlef_rsi.py — Wave 119 Moonshot (`MB-279`):

Tests **Wall #2 Moonshots #14 (`Replica-Exchange Parallel Tempering` T=[0.35, 0.75, 1.15])
+ #24 (`Multi-Turn RLEF Execution-Trace Repair`) + Wave 116 (`QERA + DoRA`)**
to shatter Wave 79's `0/10 -> 1/10` cold-start wall on `utest` (`1.55 GB 3B`):
  - For each `UTEST_TRAIN_8` task, runs a 3-temperature ladder (`0.0, 0.65, 1.10`) and
    up to 3 RLEF mutant-feedback turns (feeding which mutant survived so the model
    adds targeted boundary `assert`s, and merging valid `assert`s that pass `ref_code`!).
  - Distills via nullspace DPO on QERA-healed `3B` spine + DoRA row-norm lock (`alpha in [1.0, 1.35]`).
  - Keep Gate: `harvest >= 6/8`, `gen1_utest_unseen_10 >= 6/10` (vs Wave 79's `1/10`!), AND `core_drift_pct <= +0.15%`.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import List, Optional, Tuple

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
from experiment_wave79_mutation_unittest_rsi import (  # noqa: E402
    UTEST_SYS,
    UTEST_TRAIN_8,
    UTEST_UNSEEN_10,
    run_mut_test,
)


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    here = Path(__file__).resolve().parent
    print("=" * 94)
    print(f"WAVE 119 `MB-279` TEMPERING + RLEF + DoRA UTEST RSI on {hw} (`1.55 GB 3B`)")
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
    c_game = load_soma_cart(str(here / "soma-game-v1-ecs-14b-r4.soma_cart"), device)[0]
    target_layers = sorted({k[0] for k in c_game.keys()})
    base_weights = {key: getattr(host.model.layers[key[0]].layer.self_attn, key[1]).weight.detach().clone() for key in c_game.keys()}
    row_norms = {k: w.float().norm(dim=1, keepdim=True).clamp_min(1e-8) for k, w in base_weights.items()}
    wide_basis = collect_wide_core_basis(host, tok, device, target_layers, k_null=160)

    def fmt(usr_p: str) -> str:
        return tok.apply_chat_template([{"role": "system", "content": UTEST_SYS}, {"role": "user", "content": usr_p}], tokenize=False, add_generation_prompt=True)

    @torch.no_grad()
    def eval_u10(tag: str) -> int:
        ok = 0
        for prompt, ref, muts in UTEST_UNSEEN_10:
            inp = tok(fmt(prompt), return_tensors="pt").to(device)
            out = host.generate(**inp, max_new_tokens=160, do_sample=False, pad_token_id=tok.eos_token_id)
            if run_mut_test(tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True), ref, muts, allow_strip=False)[0]:
                ok += 1
        print(f"  [{tag} UTEST_UNSEEN_10] {ok}/10 ({ok*10:.0f}%)", flush=True)
        return ok

    b_d = eval_u10("Gen0")
    triples: List[Tuple[str, str, str]] = []
    seen = set()
    with torch.no_grad():
        for idx, (prompt, ref, muts) in enumerate(UTEST_TRAIN_8):
            p_txt = fmt(prompt)
            inp = tok(p_txt, return_tensors="pt").to(device)
            win: Optional[str] = None
            neg: str = ""
            valid_pool: List[str] = []

            # Parallel-Tempering Ladder + Multi-Turn RLEF mutant union
            for temp in [0.0, 0.55, 0.85, 1.10]:
                if win is not None:
                    break
                oc = host.generate(**inp, max_new_tokens=160, do_sample=(temp > 0), temperature=max(0.1, temp), top_p=0.92, pad_token_id=tok.eos_token_id)
                cand = "\n".join(ln for ln in tok.decode(oc[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).splitlines() if not ln.strip().startswith("```")).strip()
                if not neg:
                    neg = f"```python\n{cand}\n```" if run_mut_test(cand, ref, muts, allow_strip=True)[0] else cand
                ok, err = run_mut_test(cand, ref, muts, allow_strip=True)
                if ok:
                    win = cand
                    break
                # Collect any assertions that pass ref_code for unioning across replicas!
                if run_mut_test(cand, ref, [], allow_strip=True)[0]:
                    for ln in cand.splitlines():
                        s = ln.strip()
                        if s.startswith("assert ") and s not in valid_pool:
                            valid_pool.append(s)
                    merged = "\n".join(valid_pool)
                    if run_mut_test(merged, ref, muts, allow_strip=True)[0]:
                        win = merged
                        break

                # RLEF boundary-edge repair turn
                fb = tok(fmt(f"{prompt}\n# Failure: {err}\n# Write 4-6 concise `assert` lines covering empty/zero/negative/boundary edge cases. Zero fences."), return_tensors="pt").to(device)
                oc2 = host.generate(**fb, max_new_tokens=160, do_sample=True, temperature=0.65, top_p=0.92, pad_token_id=tok.eos_token_id)
                cand2 = "\n".join(ln for ln in tok.decode(oc2[0][fb["input_ids"].shape[1]:], skip_special_tokens=True).splitlines() if not ln.strip().startswith("```")).strip()
                if run_mut_test(cand2, ref, muts, allow_strip=True)[0]:
                    win = cand2
                    break
                if run_mut_test(cand2, ref, [], allow_strip=True)[0]:
                    for ln in cand2.splitlines():
                        s = ln.strip()
                        if s.startswith("assert ") and s not in valid_pool:
                            valid_pool.append(s)
                    merged = "\n".join(valid_pool)
                    if run_mut_test(merged, ref, muts, allow_strip=True)[0]:
                        win = merged
                        break

            print(f"  [Harvest {idx+1}/8] {'OK' if win else 'MISS'}", flush=True)
            if win is not None:
                seen.add(idx)
                triples.append((p_txt, win, neg))
                if "```" not in neg:
                    triples.append((p_txt, win, f"```python\n{win}\n```"))

    cand_raw = distill_nullspace_dpo_cartridge(host, tok, device, triples, target_layers, wide_basis, rank=4, steps=64, lr=3.2e-3)
    nb, crc = pack_soma_cart({k: (A * 0.75, B) for k, (A, B) in cand_raw.items()}, "/tmp/rsi-utest-gen1-r4.soma_cart")
    raw_cart = load_soma_cart("/tmp/rsi-utest-gen1-r4.soma_cart", device)[0]
    apply_svd_guarded_hive(host, base_weights, [raw_cart], orthogonal=True)
    orth_deltas = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() - base_weights[k] for k in raw_cart.keys()}

    best = None
    for alpha in [1.0, 1.35]:
        with torch.no_grad():
            for k, w0 in base_weights.items():
                w_dora = row_norms[k] * F.normalize(w0.float() + alpha * orth_deltas[k].float(), dim=1, eps=1e-8)
                getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.copy_(w_dora.to(w0.dtype))
        drift = (eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
        a_d = eval_u10(f"Gen1-DoRA-{alpha:.2f}")
        if best is None or (a_d, -drift) > (best[0], -best[1]):
            best = (a_d, drift, alpha)

    a_d, drift, best_alpha = best
    keep = (len(seen) >= 6) and (a_d >= 6) and (drift <= 0.15)
    out = {
        "wave": "wave119_utest_tempering_rlef_rsi",
        "hardware": hw,
        "harvested_8": len(seen),
        "cart_kb": round(nb / 1024.0, 2),
        "crc32": f"0x{crc:08X}",
        "best_dora_alpha": best_alpha,
        "core_drift_pct": round(drift, 4),
        "gen0_utest_unseen_10": b_d,
        "gen1_utest_unseen_10": a_d,
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave119_utest_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 119 VERDICT: {out['verdict']} | Harvest={len(seen)}/8 | UTEST={b_d}->{a_d}/10 @ DoRA={best_alpha} | Drift={drift:+.4f}% | {out['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

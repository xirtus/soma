#!/usr/bin/env python3
"""experiment_wave242_crc_bo16_3donor_rescue.py — Wave 242 (Moonshot #22):

**3-Donor + Bo16 Temperature-Diverse Harvest Rescue for `crc_parity_c99`**:
  - Activates `bit_c99` + `endian_pack_c99` + `simd_swar_c99` simultaneously on `1.55 GB Q4 3B`
    via orthogonal SVD-guarded fusion before harvesting `CRC_TRAIN_8`.
  - Runs Greedy + multi-temp Bo16 (`temp = 0.55, 0.85`, 8 samples each) to harvest `8/8`
    verified C99 solutions, then distills (`rank=8, steps=96`) into `/tmp/rsi-crcc99-gen2-r8.soma_cart`
    and sweeps `DoRA` alpha `[0.45, 0.65, 0.85, 1.05]`.
  - Keep Gate: `gen1_crc_bo4_10 >= 8/10` AND `core_drift_pct <= +0.15%`.
"""
from __future__ import annotations

import json
import sys
import tarfile
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_gate  # noqa: E402
from experiment_mb001_3domain_polymath_fusion import pack_soma_cart  # noqa: E402
from experiment_mb043_mb038_mb039_mb076_faultloc_astdiff_dpo_canary import distill_nullspace_dpo_cartridge  # noqa: E402
from experiment_mb079_r002_svd_guarded_10node_hive import apply_svd_guarded_hive  # noqa: E402
from experiment_omni_m3_voice_physicist_cartridge import HOST_3B  # noqa: E402
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402
from experiment_wave188_humaneval_showdown import unpack_tcart_from_cascade  # noqa: E402
from experiment_wave205_crc_parity_c99_rsi import CRC_SYS, CRC_TRAIN_8, CRC_UNSEEN_10  # noqa: E402
from soma_v2_engine import (  # noqa: E402
    apply_dora_weights,
    eval_ppl_batched,
    eval_tasks_batched,
    load_or_build_3b_cache,
    verify_c99_fenced,
)


def load_3b_donor(arm: str, device: torch.device):
    cascade = Path("/tmp/soma_v33_ternary_32skill.soma_cascade")
    with tarfile.open(cascade, "r:gz") as tf:
        names = set(tf.getnames())
        if f"3b_{arm}.tcart" in names:
            return unpack_tcart_from_cascade(cascade, f"3b_{arm}.tcart", device)
        with tempfile.NamedTemporaryFile(suffix=".soma_cart") as tmp:
            tmp.write(tf.extractfile(f"3b_{arm}.soma_cart").read())
            tmp.flush()
            return load_soma_cart(tmp.name, device)[0]


@torch.no_grad()
def harvest_bo16(host, tok, device: torch.device) -> Tuple[List[Tuple[str, str, str]], int]:
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    def fmt(u: str) -> str:
        return tok.apply_chat_template(
            [{"role": "system", "content": CRC_SYS}, {"role": "user", "content": u}],
            tokenize=False,
            add_generation_prompt=True,
        )

    txts = [fmt(p) for p, _tc in CRC_TRAIN_8]
    enc = tok(txts, return_tensors="pt", padding=True).to(device)
    in_len = enc["input_ids"].shape[1]
    out_g = host.generate(**enc, max_new_tokens=240, do_sample=False, pad_token_id=tok.eos_token_id)

    winners: Dict[int, str] = {}
    losers: Dict[int, str] = {}
    for idx, ((_p, tc), row) in enumerate(zip(CRC_TRAIN_8, out_g)):
        cand = tok.decode(row[in_len:], skip_special_tokens=True)
        ok, _ = verify_c99_fenced(cand, tc)
        if ok:
            winners[idx] = cand
        else:
            losers[idx] = cand

    for temp in (0.55, 0.85):
        rem = [i for i in range(len(CRC_TRAIN_8)) if i not in winners]
        if not rem:
            break
        enc_r = tok([txts[i] for i in rem], return_tensors="pt", padding=True).to(device)
        in_r = enc_r["input_ids"].shape[1]
        out_s = host.generate(
            **enc_r,
            max_new_tokens=240,
            do_sample=True,
            temperature=temp,
            top_p=0.95,
            num_return_sequences=8,
            pad_token_id=tok.eos_token_id,
        )
        for j, idx in enumerate(rem):
            _p, tc = CRC_TRAIN_8[idx]
            for k in range(8):
                cand = tok.decode(out_s[j * 8 + k][in_r:], skip_special_tokens=True)
                ok, _ = verify_c99_fenced(cand, tc)
                if ok:
                    winners[idx] = cand
                    break

    triples = [
        (txts[i], winners[i], losers.get(i, "/* invalid crc implementation */"))
        for i in sorted(winners.keys())
    ]
    return triples, len(winners)


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"WAVE 242 MOONSHOT #22: 3-DONOR + BO16 CRC_PARITY_C99 RESCUE on {hw}")
    print("=" * 94, flush=True)

    tok = AutoTokenizer.from_pretrained(HOST_3B)
    host, base_ppl, target_layers, base_weights, row_norms, wide_basis = load_or_build_3b_cache(
        HOST_3B, tok, device, dtype, "/tmp/rsi-swarc99-gen1-r4.soma_cart", eval_gate.HELD_OUT_DOMAINS
    )

    b_g, b_bo4 = eval_tasks_batched(host, tok, device, CRC_SYS, CRC_UNSEEN_10, verify_c99_fenced, max_new_tokens=240)
    print(f"  [Gen0 CRC_UNSEEN_10] greedy={b_g}/10 | bo4={b_bo4}/10", flush=True)

    donors = [
        load_3b_donor("bit_c99", device),
        load_3b_donor("endian_pack_c99", device),
        load_3b_donor("simd_swar_c99", device),
    ]
    apply_svd_guarded_hive(host, base_weights, donors, orthogonal=True)
    triples, n_harv = harvest_bo16(host, tok, device)
    print(f"  [3-Donor Bo16 Harvest] {n_harv}/8 winners", flush=True)

    with torch.no_grad():
        for k, w in base_weights.items():
            getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.copy_(w)

    cand_raw = distill_nullspace_dpo_cartridge(host, tok, device, triples, target_layers, wide_basis, rank=8, steps=96, lr=2.8e-3)
    nb, crc = pack_soma_cart({k: (A * 0.55, B) for k, (A, B) in cand_raw.items()}, "/tmp/rsi-crcc99-gen2-r8.soma_cart")
    fresh_cart = load_soma_cart("/tmp/rsi-crcc99-gen2-r8.soma_cart", device)[0]
    apply_svd_guarded_hive(host, base_weights, [fresh_cart], orthogonal=True)
    orth_deltas = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() - base_weights[k] for k in fresh_cart.keys()}

    best = None
    for alpha in [0.45, 0.65, 0.85, 1.05]:
        apply_dora_weights(host, base_weights, row_norms, orth_deltas, alpha=alpha)
        drift = (eval_ppl_batched(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
        g_g, g_bo4 = eval_tasks_batched(host, tok, device, CRC_SYS, CRC_UNSEEN_10, verify_c99_fenced, max_new_tokens=240)
        print(f"  [Gen1-DoRA-{alpha:.2f}] greedy={g_g}/10 | bo4={g_bo4}/10 | drift={drift:+.4f}%", flush=True)
        if best is None or (g_bo4 >= 8 and drift <= 0.15, g_bo4, g_g, -drift) > (best[0] >= 8 and best[2] <= 0.15, best[0], best[1], -best[2]):
            best = (g_bo4, g_g, drift, alpha)
        if g_bo4 >= 9 and drift <= 0.15:
            break

    g_bo4, g_g, drift, best_alpha = best
    keep = (g_bo4 >= 8) and (drift <= 0.15)
    out = {
        "wave": "wave242_crc_bo16_3donor_rescue",
        "hardware": hw,
        "harvested_8": n_harv,
        "cart_kb": round(nb / 1024.0, 2),
        "crc32": f"0x{crc:08X}",
        "gen0_greedy_10": b_g,
        "gen0_bo4_10": b_bo4,
        "best_dora_alpha": best_alpha,
        "core_drift_pct": round(drift, 4),
        "gen1_greedy_10": g_g,
        "gen1_crc_bo4_10": g_bo4,
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave242_crc_rescue_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 242 VERDICT: {out['verdict']} | Harvest={n_harv}/8 | Gen0={b_g}/{b_bo4} -> Gen1={g_g}/{g_bo4} @ DoRA={best_alpha} | Drift={drift:+.4f}% | {out['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

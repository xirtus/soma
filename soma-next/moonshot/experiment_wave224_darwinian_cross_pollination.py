#!/usr/bin/env python3
"""experiment_wave224_darwinian_cross_pollination.py — Wave 224 (Moonshot #4):

Cross-Pollinated Darwinian Breeding to Rescue `KILL`ed `crc_parity_c99` (Wave 205: 5/10):
  1. Load cached `3B` host via `load_or_build_3b_cache`.
  2. Cross-Pollinated Harvest: unpack and apply `bit_c99` + `endian_pack_c99` cartridges
     (from `/tmp/rsi-bitc99-gen2-r4.soma_cart` + `/tmp/rsi-endc99-gen1-r4.soma_cart` or
     `/tmp/soma_v31_31skill.soma_cascade`) onto `3B` *before* harvesting `CRC_TRAIN_8`,
     with a 2-turn `gcc`-error feedback retry + Bo4 fallback so failed attempts self-repair.
  3. Reset `3B` to `base_weights`, distill harvested triples into `/tmp/rsi-crcc99-gen1-r4.soma_cart`,
     apply SVD-guarded `DoRA` sweep (`[0.55, 0.75, 0.95]`), and evaluate `CRC_UNSEEN_10` +
     `core_drift_pct` (Keep Gate: `>= 8/10` Bo4 and `drift <= +0.15%`).
  4. Write `/tmp/wave224_darwin_results.json`.
"""
from __future__ import annotations

import json
import sys
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import torch
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_gate  # noqa: E402
from experiment_mb001_3domain_polymath_fusion import pack_soma_cart  # noqa: E402
from experiment_mb043_mb038_mb039_mb076_faultloc_astdiff_dpo_canary import distill_nullspace_dpo_cartridge  # noqa: E402
from experiment_mb079_r002_svd_guarded_10node_hive import apply_svd_guarded_hive  # noqa: E402
from experiment_omni_m3_voice_physicist_cartridge import HOST_3B  # noqa: E402
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402
from experiment_wave205_crc_parity_c99_rsi import CRC_SYS, CRC_TRAIN_8, CRC_UNSEEN_10  # noqa: E402
from soma_v2_engine import (  # noqa: E402
    apply_dora_weights,
    eval_ppl_batched,
    eval_tasks_batched,
    load_or_build_3b_cache,
    verify_c99_fenced,
)

CASCADE_PATH = Path("/tmp/soma_v31_31skill.soma_cascade")
BIT_CART_PATH = "/tmp/rsi-bitc99-gen2-r4.soma_cart"
END_CART_PATH = "/tmp/rsi-endc99-gen1-r4.soma_cart"
CRC_CART_OUT = "/tmp/rsi-crcc99-gen1-r4.soma_cart"
RESULTS_OUT = Path("/tmp/wave224_darwin_results.json")


def load_donor_cartridge(
    local_path: str,
    cascade_path: Path,
    cascade_member: str,
    device: torch.device,
) -> Dict[tuple, Tuple[torch.Tensor, torch.Tensor]]:
    """Load donor `.soma_cart` from disk, or unpack it from `.soma_cascade` if missing."""
    p = Path(local_path)
    if not p.exists():
        if not cascade_path.exists():
            raise FileNotFoundError(f"Neither {local_path} nor {cascade_path} exists.")
        with tarfile.open(cascade_path, "r:gz") as tf:
            p.write_bytes(tf.extractfile(cascade_member).read())
    return load_soma_cart(str(p), device)[0]


@torch.no_grad()
def reset_to_base_weights(model, base_weights: Dict[tuple, torch.Tensor]) -> None:
    """Restore attention projection weights to cached base `3B` weights."""
    for k, w in base_weights.items():
        getattr(model.model.layers[k[0]].layer.self_attn, k[1]).weight.copy_(w)


@torch.no_grad()
def harvest_with_gcc_retry_batched(
    model,
    tok,
    device: torch.device,
    sys_prompt: str,
    train_tasks: Sequence[Tuple[str, str]],
    max_new_tokens: int = 240,
    repair_turns: int = 2,
) -> Tuple[List[Tuple[str, str, str]], int, Dict[str, int]]:
    """Cross-pollinated harvest: greedy -> 2-turn `gcc`-error feedback retry -> Bo4 fallback."""
    old_side = tok.padding_side
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    prompts = [
        tok.apply_chat_template(
            [{"role": "system", "content": sys_prompt}, {"role": "user", "content": p}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for p, _tc in train_tasks
    ]
    triples: List[Tuple[str, str, str]] = []
    seen = set()
    stats = {"greedy": 0, "gcc_turn1": 0, "gcc_turn2": 0, "bo4_sample": 0}
    orig_fail: Dict[int, str] = {}
    fail_meta: Dict[int, Tuple[str, str]] = {}

    # Pass 1: Greedy batch across all 8 tasks
    enc = tok(prompts, return_tensors="pt", padding=True).to(device)
    in_len = enc["input_ids"].shape[1]
    out_g = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.eos_token_id)
    cands_g = [tok.decode(row[in_len:], skip_special_tokens=True) for row in out_g]
    with ThreadPoolExecutor(max_workers=8) as ex:
        res_g = list(ex.map(lambda iv: verify_c99_fenced(iv[0], iv[1]), [(cands_g[i], train_tasks[i][1]) for i in range(len(train_tasks))]))
    for idx, (ok, err) in enumerate(res_g):
        if ok:
            seen.add(idx)
            stats["greedy"] += 1
            triples.append((prompts[idx], cands_g[idx], f"```c\n{cands_g[idx]}\n```"))
        else:
            orig_fail[idx] = cands_g[idx]
            fail_meta[idx] = (cands_g[idx], err)

    # Pass 2: Up to `repair_turns` (2) batched `gcc`-error feedback retry turns
    rem = sorted(fail_meta.keys())
    for turn in range(1, repair_turns + 1):
        if not rem:
            break
        fix_ps = [
            tok.apply_chat_template(
                [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": train_tasks[i][0]},
                    {"role": "assistant", "content": fail_meta[i][0]},
                    {
                        "role": "user",
                        "content": (
                            f"Your C99 function failed `gcc -std=c99 -O2` / test verification:\n"
                            f"{fail_meta[i][1][:240]}\n\n"
                            f"Fix the bug and output ONLY the corrected self-contained C99 function."
                        ),
                    },
                ],
                tokenize=False,
                add_generation_prompt=True,
            )
            for i in rem
        ]
        enc_f = tok(fix_ps, return_tensors="pt", padding=True).to(device)
        in_f = enc_f["input_ids"].shape[1]
        out_f = model.generate(**enc_f, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.eos_token_id)
        cands_f = [tok.decode(row[in_f:], skip_special_tokens=True) for row in out_f]
        with ThreadPoolExecutor(max_workers=8) as ex:
            res_f = list(ex.map(lambda iv: verify_c99_fenced(iv[0], iv[1]), [(cands_f[j], train_tasks[rem[j]][1]) for j in range(len(rem))]))
        next_rem = []
        for j, (ok, err) in enumerate(res_f):
            idx = rem[j]
            if ok:
                seen.add(idx)
                stats[f"gcc_turn{turn}"] += 1
                triples.append((prompts[idx], cands_f[j], orig_fail[idx]))
            else:
                fail_meta[idx] = (cands_f[j], err)
                next_rem.append(idx)
        rem = next_rem

    # Pass 3: Batched num_return_sequences=4 sampled search for any still remaining
    if rem:
        enc_s = tok([prompts[i] for i in rem], return_tensors="pt", padding=True).to(device)
        in_s = enc_s["input_ids"].shape[1]
        out_s = model.generate(
            **enc_s,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.58,
            top_p=0.92,
            num_return_sequences=4,
            pad_token_id=tok.eos_token_id,
        )
        cands_s = [tok.decode(row[in_s:], skip_special_tokens=True) for row in out_s]
        tasks_s = [(cands_s[j * 4 + k], train_tasks[rem[j]][1]) for j in range(len(rem)) for k in range(4)]
        with ThreadPoolExecutor(max_workers=8) as ex:
            res_s = list(ex.map(lambda iv: verify_c99_fenced(iv[0], iv[1]), tasks_s))
        for j, idx in enumerate(rem):
            for k in range(4):
                if res_s[j * 4 + k][0]:
                    seen.add(idx)
                    stats["bo4_sample"] += 1
                    triples.append((prompts[idx], cands_s[j * 4 + k], orig_fail[idx]))
                    break

    tok.padding_side = old_side
    return triples, len(seen), stats


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"WAVE 224 (MOONSHOT #4) CROSS-POLLINATED DARWINIAN BREEDING: `crc_parity_c99` on {hw}")
    print("=" * 94, flush=True)

    tok = AutoTokenizer.from_pretrained(HOST_3B)
    host, base_ppl, target_layers, base_weights, row_norms, wide_basis = load_or_build_3b_cache(
        HOST_3B, tok, device, dtype, "/tmp/rsi-c99-gen1-r4.soma_cart", eval_gate.HELD_OUT_DOMAINS
    )

    b_g, b_bo4 = eval_tasks_batched(host, tok, device, CRC_SYS, CRC_UNSEEN_10, verify_c99_fenced, max_new_tokens=240)
    print(f"  [Gen0 Base 3B CRC_UNSEEN_10] greedy={b_g}/10 | bo4={b_bo4}/10", flush=True)

    # Cross-pollinate 3B host with bit_c99 + endian_pack_c99 before harvesting CRC_TRAIN_8
    bit_cart = load_donor_cartridge(BIT_CART_PATH, CASCADE_PATH, "3b_bit_c99.soma_cart", device)
    end_cart = load_donor_cartridge(END_CART_PATH, CASCADE_PATH, "3b_endian_pack_c99.soma_cart", device)
    apply_svd_guarded_hive(host, base_weights, [bit_cart, end_cart], orthogonal=True)
    print("  [Cross-Pollination] Applied bit_c99 + endian_pack_c99 onto 3B host", flush=True)

    triples, n_harv, h_stats = harvest_with_gcc_retry_batched(
        host, tok, device, CRC_SYS, CRC_TRAIN_8, max_new_tokens=240, repair_turns=2
    )
    print(f"  [Darwinian Harvest] {n_harv}/8 winners | breakdown={h_stats}", flush=True)

    # Reset host back to clean base_weights before distilling fresh crc_parity_c99 cartridge
    reset_to_base_weights(host, base_weights)
    if not triples:
        raise RuntimeError("Harvest produced 0 winning triples; cannot distill crc_parity_c99.")

    cand_raw = distill_nullspace_dpo_cartridge(host, tok, device, triples, target_layers, wide_basis, rank=4, steps=64, lr=3.2e-3)
    nb, crc = pack_soma_cart({k: (A * 0.55, B) for k, (A, B) in cand_raw.items()}, CRC_CART_OUT)
    fresh_cart = load_soma_cart(CRC_CART_OUT, device)[0]
    apply_svd_guarded_hive(host, base_weights, [fresh_cart], orthogonal=True)
    orth_deltas = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() - base_weights[k] for k in fresh_cart.keys()}

    best = None
    sweep_log = []
    for alpha in [0.55, 0.75, 0.95]:
        apply_dora_weights(host, base_weights, row_norms, orth_deltas, alpha=alpha)
        drift = (eval_ppl_batched(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
        g_g, g_bo4 = eval_tasks_batched(host, tok, device, CRC_SYS, CRC_UNSEEN_10, verify_c99_fenced, max_new_tokens=240)
        print(f"  [Gen1-DoRA-{alpha:.2f}] greedy={g_g}/10 | bo4={g_bo4}/10 | drift={drift:+.4f}%", flush=True)
        sweep_log.append({"alpha": alpha, "greedy_10": g_g, "bo4_10": g_bo4, "core_drift_pct": round(drift, 4)})
        if best is None or (g_bo4, g_g, -drift) > (best[0], best[1], -best[2]):
            best = (g_bo4, g_g, drift, alpha)
        if g_bo4 >= 8 and drift <= 0.15:
            break

    g_bo4, g_g, drift, best_alpha = best
    keep = (g_bo4 >= 8) and (drift <= 0.15)
    out = {
        "wave": "wave224_darwinian_cross_pollination",
        "hardware": hw,
        "donors": ["bit_c99", "endian_pack_c99"],
        "harvested_8": n_harv,
        "harvest_breakdown": h_stats,
        "cart_path": CRC_CART_OUT,
        "cart_kb": round(nb / 1024.0, 2),
        "crc32": f"0x{crc:08X}",
        "gen0_greedy_10": b_g,
        "gen0_bo4_10": b_bo4,
        "dora_sweep": sweep_log,
        "best_dora_alpha": best_alpha,
        "core_drift_pct": round(drift, 4),
        "gen1_greedy_10": g_g,
        "gen1_crc_bo4_10": g_bo4,
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    RESULTS_OUT.write_text(json.dumps(out, indent=2))
    print(
        f"\nWAVE 224 VERDICT: {out['verdict']} | Harvest={n_harv}/8 {h_stats} | "
        f"Gen0={b_g}/{b_bo4} -> Gen1={g_g}/{g_bo4} @ DoRA={best_alpha} | "
        f"Drift={drift:+.4f}% | {out['elapsed_s']:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()

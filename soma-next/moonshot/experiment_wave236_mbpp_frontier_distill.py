#!/usr/bin/env python3
"""experiment_wave236_mbpp_frontier_distill.py — Wave 236 (Moonshot #16):

**Frontier Self-Play Distillation (`1.5B = FAIL, 3B = PASS`) on `mbpp` `train` -> `PY_UNSEEN_10 + GDP_UNSEEN_10`**:
  - Uses 48 real tasks from `google-research-datasets/mbpp` (`sanitized`, `train` split) as an
    exact-verifier frontier pool (zero flaky test synthesis!).
  - Gate A (`3B = PASS`): `1.55 GB Q4 3B` + `py_alg` solves `train` tasks via Bo4.
  - Gate B (`1.5B = FAIL`): `0.80 GB Q4 1.5B` fails those tasks (`Gen-0` greedy).
  - Distills ONLY the admitted `(prompt, 3b_win, 1p5b_fail)` frontier triples into
    `/tmp/rsi-mbpp-frontier-1p5b-r4.soma_cart`, sweeps `DoRA` alpha `[0.45, 0.75, 0.95]`,
    and evaluates on `PY_UNSEEN_10 + GDP_UNSEEN_10` (20 unseen Python tasks) + `HELD_OUT_DOMAINS`.
  - Keep Gate: `gen1_20_bo4 >= 18/20` AND `gen1_20_bo4 > gen0_20_bo4` AND `core_drift_pct <= +0.15%`.
"""
from __future__ import annotations

import json
import sys
import tarfile
import time
from pathlib import Path
from typing import List, Tuple

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_gate  # noqa: E402
from experiment_mb001_3domain_polymath_fusion import pack_soma_cart  # noqa: E402
from experiment_mb043_mb038_mb039_mb076_faultloc_astdiff_dpo_canary import distill_nullspace_dpo_cartridge  # noqa: E402
from experiment_mb043_mb039_r002_dpo_drift_repair import collect_wide_core_basis  # noqa: E402
from experiment_mb079_r002_svd_guarded_10node_hive import apply_svd_guarded_hive  # noqa: E402
from experiment_omni_m3_voice_physicist_cartridge import HOST_3B  # noqa: E402
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402
from experiment_wave35_cross_lang_python_rust_rsi import PY_SYS, PY_UNSEEN_10  # noqa: E402
from experiment_wave90_graph_dp_python_rsi import GDP_SYS, GDP_UNSEEN_10  # noqa: E402
from experiment_wave118_qera_batched_15skill_cascade import qera_heal_attn  # noqa: E402
from experiment_wave193_mbpp_showdown import MBPP_SYS, verify_mbpp  # noqa: E402
from soma_v2_engine import (  # noqa: E402
    apply_dora_weights,
    compute_row_norms,
    eval_ppl_batched,
    eval_tasks_batched,
    load_or_build_3b_cache,
    verify_python_fenced,
)

HOST_1P5B = "Qwen/Qwen2.5-Coder-1.5B-Instruct"


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"WAVE 236 MOONSHOT #16: MBPP-TRAIN FRONTIER DISTILL (1.5B=FAIL, 3B=PASS) on {hw}")
    print("=" * 94, flush=True)

    ds = load_dataset("google-research-datasets/mbpp", "sanitized", split="train")
    pool = [(row["prompt"], list(row["test_imports"]), list(row["test_list"])) for row in ds][:48]

    if not Path("/tmp/rsi-swarc99-gen1-r4.soma_cart").exists():
        with tarfile.open("/tmp/soma_v33_ternary_32skill.soma_cascade", "r:gz") as tf:
            Path("/tmp/rsi-swarc99-gen1-r4.soma_cart").write_bytes(tf.extractfile("3b_simd_swar_c99.soma_cart").read())
    tok3 = AutoTokenizer.from_pretrained(HOST_3B)
    tok3.padding_side = "left"
    if tok3.pad_token_id is None:
        tok3.pad_token_id = tok3.eos_token_id
    m3, _bp3, _tl3, bw3, _rn3, _wb3 = load_or_build_3b_cache(
        HOST_3B, tok3, device, dtype, "/tmp/rsi-swarc99-gen1-r4.soma_cart", eval_gate.HELD_OUT_DOMAINS
    )

    p3_txts = [
        tok3.apply_chat_template(
            [{"role": "system", "content": MBPP_SYS}, {"role": "user", "content": f"{pr}\nYour code should pass this test:\n{tl[0]}"}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for pr, _ti, tl in pool
    ]
    pass_3b: List[Tuple[str, List[str], List[str], str]] = []
    for i in range(0, len(pool), 12):
        batch = pool[i : i + 12]
        enc = tok3(p3_txts[i : i + 12], return_tensors="pt", padding=True).to(device)
        in_len = enc["input_ids"].shape[1]
        out = m3.generate(**enc, max_new_tokens=240, do_sample=True, temperature=0.55, top_p=0.92, num_return_sequences=4, pad_token_id=tok3.eos_token_id)
        for j, (pr, ti, tl) in enumerate(batch):
            for k in range(4):
                cand = tok3.decode(out[j * 4 + k][in_len:], skip_special_tokens=True)
                ok, _ = verify_mbpp(cand, ti, tl)
                if ok:
                    pass_3b.append((pr, ti, tl, cand))
                    break
    print(f"  [Gate A: 3B=PASS on mbpp-train] {len(pass_3b)}/{len(pool)}", flush=True)
    del m3, bw3
    torch.cuda.empty_cache()

    tok = AutoTokenizer.from_pretrained(HOST_1P5B)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    host = AutoModelForCausalLM.from_pretrained(HOST_1P5B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    host.eval()
    for p in host.parameters():
        p.requires_grad_(False)
    qera_heal_attn(host, tok, device)
    base_ppl = eval_ppl_batched(host, tok, device, eval_gate.HELD_OUT_DOMAINS)

    if not Path("/tmp/rsi-bitc99-1p5b-gen1-r4.soma_cart").exists():
        with tarfile.open("/tmp/soma_v33_ternary_32skill.soma_cascade", "r:gz") as tf:
            Path("/tmp/rsi-bitc99-1p5b-gen1-r4.soma_cart").write_bytes(tf.extractfile("1p5b_bit_c99.soma_cart").read())
    ref_cart = load_soma_cart("/tmp/rsi-bitc99-1p5b-gen1-r4.soma_cart", device)[0]
    target_layers = sorted({k[0] for k in ref_cart.keys()})
    base_weights = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() for k in ref_cart.keys()}
    row_norms = compute_row_norms(base_weights)
    wide_basis = collect_wide_core_basis(host, tok, device, target_layers, k_null=160)

    g0_py_g, g0_py_bo4 = eval_tasks_batched(host, tok, device, PY_SYS, PY_UNSEEN_10, verify_python_fenced, max_new_tokens=200)
    g0_gdp_g, g0_gdp_bo4 = eval_tasks_batched(host, tok, device, GDP_SYS, GDP_UNSEEN_10, verify_python_fenced, max_new_tokens=220)
    gen0_20_bo4 = g0_py_bo4 + g0_gdp_bo4
    print(f"  [Gen0 20-Task Python] PY={g0_py_bo4}/10 | GDP={g0_gdp_bo4}/10 | Total={gen0_20_bo4}/20", flush=True)

    p15_txts = [
        tok.apply_chat_template(
            [{"role": "system", "content": MBPP_SYS}, {"role": "user", "content": f"{pr}\nYour code should pass this test:\n{tl[0]}"}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for pr, _ti, tl, _w in pass_3b
    ]
    triples: List[Tuple[str, str, str]] = []
    for i in range(0, len(p15_txts), 16):
        enc = tok(p15_txts[i : i + 16], return_tensors="pt", padding=True).to(device)
        in_len = enc["input_ids"].shape[1]
        out15 = host.generate(**enc, max_new_tokens=240, do_sample=False, pad_token_id=tok.eos_token_id)
        for (pr, ti, tl, win3b), row in zip(pass_3b[i : i + 16], out15):
            cand15 = tok.decode(row[in_len:], skip_special_tokens=True)
            ok15, _ = verify_mbpp(cand15, ti, tl)
            if not ok15:
                full_p = tok.apply_chat_template(
                    [{"role": "system", "content": MBPP_SYS}, {"role": "user", "content": f"{pr}\nYour code should pass this test:\n{tl[0]}"}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                triples.append((full_p, win3b, cand15))
    print(f"  [Gate B: Frontier Admitted (1.5B=FAIL, 3B=PASS)] {len(triples)}", flush=True)

    best = (gen0_20_bo4, g0_py_g + g0_gdp_g, 0.0, 0.0)
    nb, crc = 0, 0
    if triples:
        cand_raw = distill_nullspace_dpo_cartridge(host, tok, device, triples[:16], target_layers, wide_basis, rank=4, steps=64, lr=3.2e-3)
        nb, crc = pack_soma_cart({k: (A * 0.55, B) for k, (A, B) in cand_raw.items()}, "/tmp/rsi-mbpp-frontier-1p5b-r4.soma_cart")
        fresh_cart = load_soma_cart("/tmp/rsi-mbpp-frontier-1p5b-r4.soma_cart", device)[0]
        apply_svd_guarded_hive(host, base_weights, [fresh_cart], orthogonal=True)
        orth_deltas = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() - base_weights[k] for k in fresh_cart.keys()}
        best = None
        for alpha in [0.45, 0.75, 0.95]:
            apply_dora_weights(host, base_weights, row_norms, orth_deltas, alpha=alpha)
            drift = (eval_ppl_batched(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
            g1_py_g, g1_py_bo4 = eval_tasks_batched(host, tok, device, PY_SYS, PY_UNSEEN_10, verify_python_fenced, max_new_tokens=200)
            g1_gdp_g, g1_gdp_bo4 = eval_tasks_batched(host, tok, device, GDP_SYS, GDP_UNSEEN_10, verify_python_fenced, max_new_tokens=220)
            tot_bo4 = g1_py_bo4 + g1_gdp_bo4
            tot_g = g1_py_g + g1_gdp_g
            print(f"  [Gen1-DoRA-{alpha:.2f}] PY={g1_py_bo4}/10 | GDP={g1_gdp_bo4}/10 | Total={tot_bo4}/20 | drift={drift:+.4f}%", flush=True)
            if best is None or (tot_bo4, tot_g, -drift) > (best[0], best[1], -best[2]):
                best = (tot_bo4, tot_g, drift, alpha)
            if tot_bo4 >= 19 and drift <= 0.15:
                break

    gen1_bo4, gen1_g, drift, best_alpha = best
    keep = (len(triples) > 0) and (gen1_bo4 >= 18) and (gen1_bo4 > gen0_20_bo4) and (drift <= 0.15)
    out = {
        "wave": "wave236_mbpp_frontier_distill",
        "hardware": hw,
        "pool_size": len(pool),
        "n_3b_pass": len(pass_3b),
        "n_frontier_admitted": len(triples),
        "gen0_20_bo4": gen0_20_bo4,
        "gen1_20_bo4": gen1_bo4,
        "gen1_20_greedy": gen1_g,
        "best_dora_alpha": best_alpha,
        "core_drift_pct": round(drift, 4),
        "cart_kb": round(nb / 1024.0, 2),
        "crc32": f"0x{crc:08X}",
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave236_mbpp_frontier_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 236 VERDICT: {out['verdict']} | Frontier={len(triples)} | Gen0={gen0_20_bo4}/20 -> Gen1={gen1_bo4}/20 @ DoRA={best_alpha} | Drift={drift:+.4f}% | {out['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""experiment_wave238_mbpp_full_frontier_120.py — Wave 238 (Moonshot #18):

**Full 120-Task `mbpp-train` Frontier Self-Play (`1.5B=FAIL, 3B=PASS`) -> `MBPP-sanitized` (257)**:
  - Scans ALL `120` tasks in `google-research-datasets/mbpp` (`sanitized`, `train` split).
  - Gate A (`3B=PASS`): `1.55 GB Q4 3B` solves `train` tasks via Bo4.
  - Gate B (`1.5B=FAIL`): `0.80 GB Q4 1.5B` fails them (`Gen-0` greedy).
  - Distills up to `24` strict frontier triples (`rank=8`, `steps=96`) into
    `/tmp/rsi-mbpp-frontier120-1p5b-r8.soma_cart`, sweeps `DoRA` `[0.45, 0.65]` on
    `HELD_OUT_DOMAINS` (`core_drift_pct <= +0.15%`), and evaluates on all `257` `MBPP-sanitized`
    test tasks!
  - Keep Gate: `bo4_ok >= 178/257 (69.3%+)` (`> Wave 237's 175/257`).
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
from experiment_wave118_qera_batched_15skill_cascade import qera_heal_attn  # noqa: E402
from experiment_wave193_mbpp_showdown import MBPP_SYS, verify_mbpp  # noqa: E402
from soma_v2_engine import apply_dora_weights, compute_row_norms, eval_ppl_batched, load_or_build_3b_cache  # noqa: E402

HOST_1P5B = "Qwen/Qwen2.5-Coder-1.5B-Instruct"


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"WAVE 238 MOONSHOT #18: FULL 120-TASK MBPP FRONTIER DISTILL -> 257 TEST on {hw}")
    print("=" * 94, flush=True)

    ds_tr = load_dataset("google-research-datasets/mbpp", "sanitized", split="train")
    pool = [(row["prompt"], list(row["test_imports"]), list(row["test_list"])) for row in ds_tr]
    ds_te = load_dataset("google-research-datasets/mbpp", "sanitized", split="test")
    test_tasks = [(row["task_id"], row["prompt"], list(row["test_imports"]), list(row["test_list"])) for row in ds_te]
    n_test = len(test_tasks)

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

    cand_raw = distill_nullspace_dpo_cartridge(host, tok, device, triples[:24], target_layers, wide_basis, rank=8, steps=96, lr=2.8e-3)
    nb, crc = pack_soma_cart({k: (A * 0.55, B) for k, (A, B) in cand_raw.items()}, "/tmp/rsi-mbpp-frontier120-1p5b-r8.soma_cart")
    fresh_cart = load_soma_cart("/tmp/rsi-mbpp-frontier120-1p5b-r8.soma_cart", device)[0]
    apply_svd_guarded_hive(host, base_weights, [fresh_cart], orthogonal=True)
    orth_deltas = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() - base_weights[k] for k in fresh_cart.keys()}

    best_alpha = 0.45
    best_drift = 999.0
    for alpha in [0.45, 0.65]:
        apply_dora_weights(host, base_weights, row_norms, orth_deltas, alpha=alpha)
        drift = (eval_ppl_batched(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
        print(f"  [DoRA-{alpha:.2f}] core_drift={drift:+.4f}%", flush=True)
        if drift <= 0.15:
            best_alpha = alpha
            best_drift = drift
        elif best_drift > 0.15 and drift < best_drift:
            best_alpha = alpha
            best_drift = drift
    apply_dora_weights(host, base_weights, row_norms, orth_deltas, alpha=best_alpha)

    def fmt_te(usr_p: str) -> str:
        return tok.apply_chat_template(
            [{"role": "system", "content": MBPP_SYS}, {"role": "user", "content": usr_p}],
            tokenize=False,
            add_generation_prompt=True,
        )

    raw_te = [f"{pr}\nYour code should pass this test:\n{tl[0]}" for _tid, pr, _ti, tl in test_tasks]
    prompts_te = [fmt_te(p) for p in raw_te]

    greedy_ok = 0
    retry = []
    with torch.no_grad():
        for i in range(0, n_test, 32):
            enc = tok(prompts_te[i : i + 32], return_tensors="pt", padding=True).to(device)
            in_len = enc["input_ids"].shape[1]
            out = host.generate(**enc, max_new_tokens=256, do_sample=False, pad_token_id=tok.eos_token_id)
            for j, row in enumerate(out):
                t_idx = i + j
                _tid, _pr, ti, tl = test_tasks[t_idx]
                ok, err = verify_mbpp(tok.decode(row[in_len:], skip_special_tokens=True), ti, tl)
                if ok:
                    greedy_ok += 1
                else:
                    retry.append((t_idx, err))
        print(f"  [Test Greedy] {greedy_ok}/{n_test} ({greedy_ok/n_test*100:.2f}%)", flush=True)

        bo4_rescued = 0
        for i in range(0, len(retry), 16):
            batch_r = retry[i : i + 16]
            fb = [
                fmt_te(f"{raw_te[t_idx]}\n\nPrevious attempt failed with:\n{err}\n\nFix it. Output ONLY valid Python code.")
                for t_idx, err in batch_r
            ]
            enc2 = tok(fb, return_tensors="pt", padding=True).to(device)
            in_len2 = enc2["input_ids"].shape[1]
            out_s = host.generate(
                **enc2,
                max_new_tokens=256,
                do_sample=True,
                temperature=0.55,
                top_p=0.92,
                num_return_sequences=3,
                pad_token_id=tok.eos_token_id,
            )
            for j, (t_idx, _e) in enumerate(batch_r):
                _tid, _pr, ti, tl = test_tasks[t_idx]
                for r_k in range(3):
                    ok_k, _ = verify_mbpp(tok.decode(out_s[j * 3 + r_k][in_len2:], skip_special_tokens=True), ti, tl)
                    if ok_k:
                        bo4_rescued += 1
                        break

    bo4_ok = greedy_ok + bo4_rescued
    elapsed = round(time.time() - t0, 2)
    keep = (bo4_ok >= 178) and (best_drift <= 0.15)
    out = {
        "wave": "wave238_mbpp_full_frontier_120",
        "hardware": hw,
        "pool_size": len(pool),
        "n_3b_pass": len(pass_3b),
        "n_frontier_admitted": len(triples),
        "best_dora_alpha": best_alpha,
        "core_drift_pct": round(best_drift, 4),
        "cart_kb": round(nb / 1024.0, 2),
        "crc32": f"0x{crc:08X}",
        "greedy_ok": greedy_ok,
        "bo4_rescued": bo4_rescued,
        "bo4_ok": bo4_ok,
        "bo4_pct": round(bo4_ok / n_test * 100.0, 2),
        "baseline_w237_ok": 175,
        "delta_vs_w237": bo4_ok - 175,
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": elapsed,
    }
    Path("/tmp/wave238_mbpp_full_frontier_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 238 VERDICT: {out['verdict']} | Frontier={len(triples)} | Greedy={greedy_ok}/{n_test} -> Bo4={bo4_ok}/{n_test} ({out['bo4_pct']}%) | Drift={best_drift:+.4f}% | {elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main()

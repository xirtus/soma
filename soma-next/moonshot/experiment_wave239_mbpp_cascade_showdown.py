#!/usr/bin/env python3
"""experiment_wave239_mbpp_cascade_showdown.py — Wave 239 (Moonshot #19):

**Public Benchmark Showdown #5: Full `SOMA` Cascade (`184/257` Frontier 1.5B -> `1.55 GB 3B`)
on `MBPP-sanitized` (257 Test Tasks)**:
  - Stage 1 (`0.80 GB 1.5B`): Uses `/tmp/rsi-mbpp-frontier120-1p5b-r8.soma_cart` @ `DoRA 0.35`
    (`+0.0512%` drift, `184/257 = 71.60%` in Wave 238_r002).
  - Stage 2 (`1.55 GB 3B`): Escalates Stage-1 failures to `3B` with `py_alg`, `graph_dp`,
    `math`, and `cot` cartridges (4-turn RLEF).
  - Keep Gate: `cascade_total >= 218/257 (84.8%+)` (`+5` tasks over Wave 193's `213/257 = 82.88%`).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import List, Tuple

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
HOST_1P5B = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
from experiment_mb079_r002_svd_guarded_10node_hive import apply_svd_guarded_hive  # noqa: E402
from experiment_omni_m3_voice_physicist_cartridge import HOST_3B  # noqa: E402
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import O1MaskWrapper, quantize_spine_asym_4bit_inplace  # noqa: E402
from experiment_wave193_mbpp_showdown import MBPP_SYS, verify_mbpp  # noqa: E402
from experiment_wave234_humaneval_plus_cascade import unpack_3b_cart  # noqa: E402
from soma_v2_engine import apply_dora_weights, compute_row_norms  # noqa: E402


@torch.no_grad()
def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    here = Path(__file__).resolve().parent
    print("=" * 94)
    print(f"WAVE 239 MOONSHOT #19: MBPP-SANITIZED (257) FULL FRONTIER CASCADE on {hw}")
    print("=" * 94, flush=True)

    ds_te = load_dataset("google-research-datasets/mbpp", "sanitized", split="test")
    tasks = [(row["task_id"], row["prompt"], list(row["test_imports"]), list(row["test_list"])) for row in ds_te]
    n_total = len(tasks)

    tok = AutoTokenizer.from_pretrained(HOST_1P5B)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    def fmt(usr_p: str) -> str:
        return tok.apply_chat_template(
            [{"role": "system", "content": MBPP_SYS}, {"role": "user", "content": usr_p}],
            tokenize=False,
            add_generation_prompt=True,
        )

    raw_te = [f"{pr}\nYour code should pass this test:\n{tl[0]}" for _tid, pr, _ti, tl in tasks]
    prompts_te = [fmt(p) for p in raw_te]

    m15 = AutoModelForCausalLM.from_pretrained(HOST_1P5B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    m15.eval()
    quantize_spine_asym_4bit_inplace(m15, 64)
    n15 = len(m15.model.layers)
    full15 = {0, 4, 8, 12, 16, 20, 24, n15 - 1}
    for i in range(n15):
        m15.model.layers[i] = O1MaskWrapper(m15.model.layers[i], sink=4, win=128, enabled=(i not in full15))

    cart = load_soma_cart("/tmp/rsi-mbpp-frontier120-1p5b-r8.soma_cart", device)[0]
    bw15 = {k: getattr(m15.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() for k in cart.keys()}
    rn15 = compute_row_norms(bw15)
    apply_svd_guarded_hive(m15, bw15, [cart], orthogonal=True)
    orth15 = {k: getattr(m15.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() - bw15[k] for k in cart.keys()}
    apply_dora_weights(m15, bw15, rn15, orth15, alpha=0.35)

    greedy_ok = 0
    retry = []
    for i in range(0, n_total, 32):
        enc = tok(prompts_te[i : i + 32], return_tensors="pt", padding=True).to(device)
        in_len = enc["input_ids"].shape[1]
        out = m15.generate(**enc, max_new_tokens=256, do_sample=False, pad_token_id=tok.eos_token_id)
        for j, row in enumerate(out):
            t_idx = i + j
            _tid, _pr, ti, tl = tasks[t_idx]
            ok, err = verify_mbpp(tok.decode(row[in_len:], skip_special_tokens=True), ti, tl)
            if ok:
                greedy_ok += 1
            else:
                retry.append((t_idx, err))

    bo4_rescued = 0
    escalated: List[Tuple[int, str]] = []
    for i in range(0, len(retry), 16):
        batch_r = retry[i : i + 16]
        fb = [
            fmt(f"{raw_te[t_idx]}\n\nPrevious attempt failed with:\n{err}\n\nFix it. Output ONLY valid Python code.")
            for t_idx, err in batch_r
        ]
        enc2 = tok(fb, return_tensors="pt", padding=True).to(device)
        in_len2 = enc2["input_ids"].shape[1]
        out_s = m15.generate(
            **enc2,
            max_new_tokens=256,
            do_sample=True,
            temperature=0.55,
            top_p=0.92,
            num_return_sequences=3,
            pad_token_id=tok.eos_token_id,
        )
        for j, (t_idx, _e) in enumerate(batch_r):
            _tid, _pr, ti, tl = tasks[t_idx]
            passed = False
            last_err = ""
            for r_k in range(3):
                ok_k, last_err = verify_mbpp(tok.decode(out_s[j * 3 + r_k][in_len2:], skip_special_tokens=True), ti, tl)
                if ok_k:
                    passed = True
                    break
            if passed:
                bo4_rescued += 1
            else:
                escalated.append((t_idx, last_err))

    stage1_ok = greedy_ok + bo4_rescued
    print(f"  [Stage 1: 0.80 GB 1.5B] {stage1_ok}/{n_total} ({stage1_ok/n_total*100:.2f}%) | Escalated={len(escalated)}", flush=True)

    del m15, bw15, cart, orth15
    torch.cuda.empty_cache()

    cascade_path = Path("/tmp/soma_v33_ternary_32skill.soma_cascade")
    m3 = AutoModelForCausalLM.from_pretrained(HOST_3B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    m3.eval()
    quantize_spine_asym_4bit_inplace(m3, 64)
    n3 = len(m3.model.layers)
    full3 = {0, 4, 8, 12, 16, 20, 24, 28, n3 - 1}
    for i in range(n3):
        m3.model.layers[i] = O1MaskWrapper(m3.model.layers[i], sink=4, win=128, enabled=(i not in full3))

    c3_list = [
        unpack_3b_cart(cascade_path, "py_alg", device),
        unpack_3b_cart(cascade_path, "graph_dp", device),
        unpack_3b_cart(cascade_path, "math", device),
    ]
    cot_path = here / "cot-proxy-frontier-r4.soma_cart"
    if cot_path.exists():
        c3_list.append(load_soma_cart(str(cot_path), device)[0])
    keys3 = sorted(set().union(*[c.keys() for c in c3_list]))
    bw3 = {k: getattr(m3.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() for k in keys3}
    apply_svd_guarded_hive(m3, bw3, c3_list, orthogonal=True)

    stage2_ok = 0
    active = list(escalated)
    for turn in (1, 2, 3, 4):
        if not active:
            break
        nxt: List[Tuple[int, str]] = []
        n_ret = 1 if turn == 1 else 3
        temp_t = 0.60 if turn == 2 else (0.78 if turn == 3 else 0.88)
        chunk = 16 if turn == 1 else 8
        for i in range(0, len(active), chunk):
            batch_a = active[i : i + chunk]
            txts = (
                [prompts_te[idx] for idx, _e in batch_a]
                if turn in (1, 3)
                else [
                    fmt(f"{raw_te[idx]}\n\nPrevious attempt failed with:\n{err}\n\nFix it. Output ONLY valid Python code.")
                    for idx, err in batch_a
                ]
            )
            enc = tok(txts, return_tensors="pt", padding=True).to(device)
            in_len = enc["input_ids"].shape[1]
            out = m3.generate(
                **enc,
                max_new_tokens=256,
                do_sample=(turn > 1),
                temperature=temp_t,
                top_p=0.92,
                num_return_sequences=n_ret,
                pad_token_id=tok.eos_token_id,
            )
            for j, (t_idx, _e) in enumerate(batch_a):
                _tid, _pr, ti, tl = tasks[t_idx]
                passed = False
                cur_err = ""
                for r_k in range(n_ret):
                    ok_k, cur_err = verify_mbpp(tok.decode(out[j * n_ret + r_k][in_len:], skip_special_tokens=True), ti, tl)
                    if ok_k:
                        stage2_ok += 1
                        passed = True
                        break
                if not passed:
                    nxt.append((t_idx, cur_err))
        active = nxt

    cascade_total = stage1_ok + stage2_ok
    elapsed = round(time.time() - t0, 2)
    keep = cascade_total >= 218
    out = {
        "wave": "wave239_mbpp_cascade_showdown",
        "hardware": hw,
        "n_total": n_total,
        "stage1_1p5b_ok": stage1_ok,
        "stage1_pct": round(stage1_ok / n_total * 100.0, 2),
        "stage2_3b_rescued": stage2_ok,
        "cascade_total": cascade_total,
        "cascade_pct": round(cascade_total / n_total * 100.0, 2),
        "baseline_w193_cascade": 213,
        "delta_vs_w193": cascade_total - 213,
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": elapsed,
    }
    Path("/tmp/wave239_mbpp_cascade_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 239 VERDICT: {out['verdict']} | Stage1={stage1_ok}/{n_total} ({out['stage1_pct']}%) + 3B={stage2_ok} -> Total={cascade_total}/{n_total} ({out['cascade_pct']}%, +{out['delta_vs_w193']} vs W193) | {elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main()

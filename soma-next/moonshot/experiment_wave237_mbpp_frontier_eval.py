#!/usr/bin/env python3
"""experiment_wave237_mbpp_frontier_eval.py — Wave 237 (Moonshot #17):

**In-Distribution Frontier Eval on `MBPP-sanitized` (257 Test Tasks)**:
  - Evaluates `/tmp/rsi-mbpp-frontier-1p5b-r4.soma_cart` (distilled in Wave 236 from 7
    `1.5B=FAIL, 3B=PASS` `mbpp-train` tasks) at `DoRA 0.45` directly on all 257
    `MBPP-sanitized` test tasks (`Greedy` + `Bo4`)!
  - Compares against Wave 193 `SOMA 1.5B` (`171/257`) and Wave 228 `Chord-Hybrid` (`174/257`).
  - Keep Gate: `bo4_ok >= 176/257` (`> 174/257` Wave 228).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
HOST_1P5B = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
from experiment_mb079_r002_svd_guarded_10node_hive import apply_svd_guarded_hive  # noqa: E402
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import O1MaskWrapper, quantize_spine_asym_4bit_inplace  # noqa: E402
from experiment_wave193_mbpp_showdown import MBPP_SYS, verify_mbpp  # noqa: E402
from soma_v2_engine import apply_dora_weights, compute_row_norms  # noqa: E402


@torch.no_grad()
def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"WAVE 237 MOONSHOT #17: MBPP-FRONTIER CARTRIDGE ON MBPP-SANITIZED (257) on {hw}")
    print("=" * 94, flush=True)

    ds = load_dataset("google-research-datasets/mbpp", "sanitized", split="test")
    tasks = [(row["task_id"], row["prompt"], list(row["test_imports"]), list(row["test_list"])) for row in ds]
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

    raw_prompts = [f"{pr}\nYour code should pass this test:\n{tl[0]}" for _tid, pr, _ti, tl in tasks]
    prompts = [fmt(p) for p in raw_prompts]

    m15 = AutoModelForCausalLM.from_pretrained(HOST_1P5B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    m15.eval()
    quantize_spine_asym_4bit_inplace(m15, 64)
    n15 = len(m15.model.layers)
    full15 = {0, 4, 8, 12, 16, 20, 24, n15 - 1}
    for i in range(n15):
        m15.model.layers[i] = O1MaskWrapper(m15.model.layers[i], sink=4, win=128, enabled=(i not in full15))

    cart = load_soma_cart("/tmp/rsi-mbpp-frontier-1p5b-r4.soma_cart", device)[0]
    bw = {k: getattr(m15.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() for k in cart.keys()}
    rn = compute_row_norms(bw)
    apply_svd_guarded_hive(m15, bw, [cart], orthogonal=True)
    orth = {k: getattr(m15.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() - bw[k] for k in cart.keys()}
    apply_dora_weights(m15, bw, rn, orth, alpha=0.45)

    greedy_ok = 0
    retry = []
    bs = 32
    for i in range(0, n_total, bs):
        enc = tok(prompts[i : i + bs], return_tensors="pt", padding=True).to(device)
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
    print(f"  [Greedy] {greedy_ok}/{n_total} ({greedy_ok/n_total*100:.2f}%)", flush=True)

    bo4_rescued = 0
    for i in range(0, len(retry), 16):
        batch_r = retry[i : i + 16]
        fb = [
            fmt(f"{raw_prompts[t_idx]}\n\nPrevious attempt failed with:\n{err}\n\nFix it. Output ONLY valid Python code.")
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
            for r_k in range(3):
                ok_k, _ = verify_mbpp(tok.decode(out_s[j * 3 + r_k][in_len2:], skip_special_tokens=True), ti, tl)
                if ok_k:
                    bo4_rescued += 1
                    break

    bo4_ok = greedy_ok + bo4_rescued
    elapsed = round(time.time() - t0, 2)
    keep = bo4_ok >= 176
    out = {
        "wave": "wave237_mbpp_frontier_eval",
        "hardware": hw,
        "n_total": n_total,
        "greedy_ok": greedy_ok,
        "bo4_rescued": bo4_rescued,
        "bo4_ok": bo4_ok,
        "bo4_pct": round(bo4_ok / n_total * 100.0, 2),
        "baseline_w228_ok": 174,
        "delta_vs_w228": bo4_ok - 174,
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": elapsed,
    }
    Path("/tmp/wave237_mbpp_frontier_eval_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 237 VERDICT: {out['verdict']} | Greedy={greedy_ok}/{n_total} -> Bo4={bo4_ok}/{n_total} ({out['bo4_pct']}%) | delta_vs_w228={out['delta_vs_w228']:+d} | {elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main()

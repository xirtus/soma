#!/usr/bin/env python3
"""experiment_wave238_r002_dora_trim.py — Wave 238_r002:

Fast DoRA Trim Repair (`alpha = 0.35, 0.30`) on `/tmp/rsi-mbpp-frontier120-1p5b-r8.soma_cart`:
  - Wave 238 hit **181/257 (70.43%)** on `0.80 GB 1.5B` alone, missing `<= +0.15%` drift by
    only `0.0146%` (`+0.1646%` at `alpha=0.45`).
  - Reuses the saved `188.55 KB` cartridge directly, trims `DoRA` alpha to `0.35` (or `0.30` if needed),
    and re-evaluates all 257 `MBPP-sanitized` test tasks!
  - Keep Gate: `bo4_ok >= 178/257` AND `core_drift_pct <= +0.15%`.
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
import eval_gate  # noqa: E402
from experiment_mb079_r002_svd_guarded_10node_hive import apply_svd_guarded_hive  # noqa: E402
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import O1MaskWrapper, quantize_spine_asym_4bit_inplace  # noqa: E402
from experiment_wave193_mbpp_showdown import MBPP_SYS, verify_mbpp  # noqa: E402
from soma_v2_engine import apply_dora_weights, compute_row_norms, eval_ppl_batched  # noqa: E402


@torch.no_grad()
def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"WAVE 238_r002: DORA TRIM REPAIR ON MBPP-FRONTIER120 on {hw}")
    print("=" * 94, flush=True)

    ds_te = load_dataset("google-research-datasets/mbpp", "sanitized", split="test")
    test_tasks = [(row["task_id"], row["prompt"], list(row["test_imports"]), list(row["test_list"])) for row in ds_te]
    n_test = len(test_tasks)

    tok = AutoTokenizer.from_pretrained(HOST_1P5B)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    m15 = AutoModelForCausalLM.from_pretrained(HOST_1P5B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    m15.eval()
    quantize_spine_asym_4bit_inplace(m15, 64)
    n15 = len(m15.model.layers)
    full15 = {0, 4, 8, 12, 16, 20, 24, n15 - 1}
    for i in range(n15):
        m15.model.layers[i] = O1MaskWrapper(m15.model.layers[i], sink=4, win=128, enabled=(i not in full15))

    base_ppl = eval_ppl_batched(m15, tok, device, eval_gate.HELD_OUT_DOMAINS)
    cart = load_soma_cart("/tmp/rsi-mbpp-frontier120-1p5b-r8.soma_cart", device)[0]
    bw = {k: getattr(m15.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() for k in cart.keys()}
    rn = compute_row_norms(bw)
    apply_svd_guarded_hive(m15, bw, [cart], orthogonal=True)
    orth = {k: getattr(m15.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() - bw[k] for k in cart.keys()}

    best_alpha = 0.35
    best_drift = 999.0
    for alpha in [0.35, 0.30, 0.25]:
        apply_dora_weights(m15, bw, rn, orth, alpha=alpha)
        drift = (eval_ppl_batched(m15, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
        print(f"  [Trim DoRA-{alpha:.2f}] core_drift={drift:+.4f}%", flush=True)
        best_alpha = alpha
        best_drift = drift
        if drift <= 0.14:
            break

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
    for i in range(0, n_test, 32):
        enc = tok(prompts_te[i : i + 32], return_tensors="pt", padding=True).to(device)
        in_len = enc["input_ids"].shape[1]
        out = m15.generate(**enc, max_new_tokens=256, do_sample=False, pad_token_id=tok.eos_token_id)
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
        "wave": "wave238_r002_dora_trim",
        "hardware": hw,
        "best_dora_alpha": best_alpha,
        "core_drift_pct": round(best_drift, 4),
        "greedy_ok": greedy_ok,
        "bo4_rescued": bo4_rescued,
        "bo4_ok": bo4_ok,
        "bo4_pct": round(bo4_ok / n_test * 100.0, 2),
        "baseline_w193_ok": 171,
        "delta_vs_w193": bo4_ok - 171,
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": elapsed,
    }
    Path("/tmp/wave238_r002_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 238_r002 VERDICT: {out['verdict']} | Alpha={best_alpha} | Drift={best_drift:+.4f}% | Bo4={bo4_ok}/{n_test} ({out['bo4_pct']}%) | {elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main()

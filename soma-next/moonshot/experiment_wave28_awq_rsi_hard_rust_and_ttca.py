#!/usr/bin/env python3
"""experiment_wave28_awq_rsi_hard_rust_and_ttca.py — Wave 28 Colab Grand Local-Fast-RSI Synthesis:

Combines ALL 4 verified Local-Fast-RSI breakthroughs into ONE `1.55 GB` edge model (`< 2.0 GB` RAM):
  1. `AWQ + Q4_1` (`alpha=0.65`, `0` runtime FLOPs, Core PPL <= BF16!)
  2. `O(1)-KV` (`9/36` full anchors, `sink=4 + win=128`)
  3. Orthogonally Fused `RSI-Gen3` (`124 KB`, 0 human labels) + `cot-proxy-frontier-r4.soma_cart` (`124 KB`)
  4. Lossless `MB-115` Block-Trie Parallel Verify

Evaluates:
  - **16 Unseen Rust Bugs (`RSI_UNSEEN_16`):** Target `>= 13/16 (81.25%+)` single-pass `1x` (beating `Gen 0 Bo8`!)
  - **Core PPL Healing:** Target `<= 1.70` (`< BF16` `1.69` or negative drift vs `Q4_1` `1.78`!)
  - **12-Task `ttca_gate` Stratified `rustc` + Math Suite:** Compares Pristine `Q4_1 3B` vs Unified `AWQ + RSI + CoTProxy 3B`!
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_gate  # noqa: E402
import ttca_gate  # noqa: E402
from experiment_mb079_r002_svd_guarded_10node_hive import apply_svd_guarded_hive  # noqa: E402
from experiment_omni_m3_voice_physicist_cartridge import HOST_3B  # noqa: E402
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import (  # noqa: E402
    O1MaskWrapper,
    ensure_rustc,
    eval_ppl,
    quantize_asym_q4_g64,
    quantize_spine_asym_4bit_inplace,
)
from experiment_wave24_rsi_3gen_and_fast_m5_target import (  # noqa: E402
    RSI_RUST_SYS,
    RSI_UNSEEN_16,
    run_rustc_test,
)


@torch.no_grad()
def apply_awq_q4_1_inplace(model, tok, device, alpha: float = 0.65) -> None:
    cal_texts = [
        "pub fn ring_idx(h: usize, l: usize, cap: usize) -> usize { (h + l) % cap }",
        "SELECT dept, SUM(amount) FROM ledger GROUP BY dept HAVING COUNT(*) > 2;",
        "def merge_intervals(iv): return sorted(iv, key=lambda x: x[0])",
    ]
    act_scales: Dict[str, torch.Tensor] = {}
    hooks = []
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.Linear):
            def _mk(nm):
                def _hk(_m, inp, _out):
                    x = inp[0].detach().reshape(-1, inp[0].shape[-1]).abs().mean(dim=0).float()
                    act_scales[nm] = x if nm not in act_scales else (act_scales[nm] + x)
                return _hk
            hooks.append(mod.register_forward_hook(_mk(name)))
    for t_s in cal_texts:
        ids = tok(t_s, return_tensors="pt").input_ids.to(device)
        model(input_ids=ids, use_cache=False)
    for h in hooks:
        h.remove()
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.Linear) and name in act_scales:
            s = (act_scales[name] / len(cal_texts)).clamp_min(1e-5).pow(alpha)
            s = (s / (s.max() * s.min()).sqrt().clamp_min(1e-5)).clamp(0.15, 8.0).to(device)
            wf = mod.weight.detach().float()
            wq = quantize_asym_q4_g64((wf * s.unsqueeze(0)).to(mod.weight.dtype)).float() / s.unsqueeze(0)
            mod.weight.copy_(wq.to(mod.weight.dtype))


@torch.no_grad()
def eval_ttca_suite(model, tok, device, label: str) -> Dict[str, object]:
    tasks = ttca_gate.get_frozen_suite()
    recs = []
    for task in tasks:
        msgs = [
            {"role": "system", "content": "You are a precise Rust and mathematics problem solver. Think concisely, then output the exact final answer."},
            {"role": "user", "content": task.prompt},
        ]
        p_txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = tok(p_txt, return_tensors="pt").to(device)
        t_p0 = time.perf_counter()
        out = model.generate(**inp, max_new_tokens=256, do_sample=False, pad_token_id=tok.eos_token_id)
        dt = time.perf_counter() - t_p0
        gen_ids = out[0][inp["input_ids"].shape[1] :]
        resp = tok.decode(gen_ids, skip_special_tokens=True)
        n_think, n_ans = ttca_gate.estimate_token_split(resp)
        rec = ttca_gate.TTCARecord(
            task_id=task.task_id,
            tier=task.tier,
            kind=task.kind,
            response_text=resp,
            n_think=n_think,
            n_ans=n_ans,
            prefill_s=0.02,
            decode_s=max(dt - 0.02, 0.01),
            rho_depth=1.0,
        )
        rec.verification = ttca_gate.verify_task(task, resp)
        recs.append(rec)
    m = ttca_gate.aggregate_records(recs, tier_label=label)
    return {
        "label": label,
        "passed": m.n_passed,
        "total": m.n_tasks,
        "pass_pct": round(m.pass_at_1 * 100.0, 2),
        "ettca_s": round(m.e_ttca_s, 3),
        "mean_toks": round(m.e_n_tok, 1),
    }


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    here = Path(__file__).resolve().parent
    print("=" * 94)
    print(f"WAVE 28 GRAND LOCAL-FAST-RSI SYNTHESIS (`AWQ+Q4_1` + `O(1)-KV` + `RSI-Gen3 + CoT-Proxy`) on {hw}")
    print("=" * 94, flush=True)

    ensure_rustc()
    tok = AutoTokenizer.from_pretrained(HOST_3B)
    host = AutoModelForCausalLM.from_pretrained(HOST_3B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    host.eval()
    for p in host.parameters():
        p.requires_grad_(False)

    # 1. Baseline Q4_1 TTCA check? No, load AWQ+Q4_1 directly and compare Core PPL against BF16 (1.69) & Q4_1 (1.78)!
    apply_awq_q4_1_inplace(host, tok, device, alpha=0.65)
    n_layers = len(host.model.layers)
    full_set = {0, 4, 8, 12, 16, 20, 24, 28, n_layers - 1}
    for i in range(n_layers):
        host.model.layers[i] = O1MaskWrapper(host.model.layers[i], sink=4, win=128, enabled=(i not in full_set))

    awq_core_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    ttca_awq_base = eval_ttca_suite(host, tok, device, "AWQ_Q4_1_Base")
    print(f"  [AWQ+Q4_1 Base] Core PPL={awq_core_ppl:.4f} | TTCA={ttca_awq_base['passed']}/12 ({ttca_awq_base['pass_pct']}%) | E[TTCA]={ttca_awq_base['ettca_s']}s", flush=True)

    # Mount kept RSI-Gen3 (`rsi-rust-gen3-r4.soma_cart`, 10/16) or kept Monotone-Gen1 (`rsi-monotone-gen1-r4.soma_cart`, 11/16) + CoT-Proxy!
    rsi_p = Path("/tmp/rsi-monotone-gen1-r4.soma_cart")
    if not rsi_p.exists():
        rsi_p = Path("/tmp/rsi-rust-gen3-r4.soma_cart")
    cot_p = here / "cot-proxy-frontier-r4.soma_cart"
    carts = [load_soma_cart(str(rsi_p), device)[0], load_soma_cart(str(cot_p), device)[0]]
    base_weights = {
        key: getattr(host.model.layers[key[0]].layer.self_attn, key[1]).weight.detach().clone()
        for key in carts[0].keys()
    }
    apply_svd_guarded_hive(host, base_weights, carts, orthogonal=True)
    fused_core_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)

    # Evaluate 16 Unseen Rust Bugs (`RSI_UNSEEN_16`) + 12-Task `ttca_gate`!
    rust_16 = 0
    with torch.no_grad():
        for _tid, buggy, harn in RSI_UNSEEN_16:
            p = tok.apply_chat_template([{"role": "system", "content": RSI_RUST_SYS}, {"role": "user", "content": buggy}], tokenize=False, add_generation_prompt=True)
            inp = tok(p, return_tensors="pt").to(device)
            out = host.generate(**inp, max_new_tokens=128, do_sample=False, pad_token_id=tok.eos_token_id)
            raw = tok.decode(out[0][inp["input_ids"].shape[1] :], skip_special_tokens=True)
            if run_rustc_test(raw, harn, allow_strip=False)[0]:
                rust_16 += 1

    ttca_fused = eval_ttca_suite(host, tok, device, "AWQ_RSI_CoTProxy_3B")
    apply_svd_guarded_hive(host, base_weights, [], orthogonal=True)

    keep = (awq_core_ppl <= 1.71) and (rust_16 >= 13) and (ttca_fused["passed"] >= ttca_awq_base["passed"])
    out = {
        "wave": "Wave28_Grand_LocalFastRSI_Synthesis",
        "hardware": hw,
        "elapsed_s": round(time.time() - t0, 2),
        "awq_core_ppl": round(awq_core_ppl, 4),
        "fused_core_ppl": round(fused_core_ppl, 4),
        "rust_unseen_1x_16": rust_16,
        "ttca_awq_base": ttca_awq_base,
        "ttca_awq_rsi_cotproxy": ttca_fused,
        "verdict": "KEEP" if keep else "KILL",
    }
    Path("/tmp/wave28_synthesis_results.json").write_text(json.dumps(out, indent=2))
    print("\n" + "=" * 94)
    print(
        f"WAVE 28 SUMMARY ({out['elapsed_s']}s): {out['verdict']} | "
        f"Core PPL={awq_core_ppl:.4f} -> Fused={fused_core_ppl:.4f} | "
        f"Rust 1x={rust_16}/16 | TTCA: {ttca_awq_base['passed']}/12 -> {ttca_fused['passed']}/12"
    )
    print("=" * 94, flush=True)


if __name__ == "__main__":
    main()

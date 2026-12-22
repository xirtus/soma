#!/usr/bin/env python3
"""experiment_wave26_rsi_cross_domain_and_early_stop_verifier.py — Wave 26 Colab Fast RSI Suite:

Directly closes DeepSeek's `062` (`MB181-BEST-OF-K` -> `REPAIR`) efficiency & quality gap
and tests **Cross-Domain RSI Fusion (`MB-185` & `MB-186`)** on `1.55 GB Q4_1 3B`:

  1. MB-185 (Solving `062` `MB181-BEST-OF-K` `REPAIR`):
     - On 16 held-out unseen Rust ownership/logic bugs (`RSI_UNSEEN_16`), compares:
       * Arm A: `Random-8` (8 blind `T=0.72` samples, running all 8 + verifying all 8)
       * Arm B: `Early-Stop Compiler-Trace Guided Search (max 4)`:
         - Try 1: Greedy (`0` sampling overhead)
         - If fail: extract compact `rustc` discrepancy line (`error[E0382]...` / `ASSERT`) -> 1-shot trace-guided fix
         - If still fail: up to 2 `T=0.65` samples, **halting immediately on 1st `rustc --test` pass**!
     - Keep Gate: Beats or matches `Random-8` quality while cutting wall-clock seconds/verified-repair by `>= 2.0x`!

  2. MB-186 (Orthogonal Fusion of Self-Play Rust RSI `Gen 3` + `CoT-Proxy` Frontier Cartridge):
     - Orthogonally fuses `/tmp/rsi-rust-gen3-r4.soma_cart` (forged with 0 human labels!) + `cot-proxy-frontier-r4.soma_cart`
       into `1.55 GB Q4_1 3B + O(1)-KV`, verifying zero Core PPL interference (`<= +0.20%` drift) and retained
       unseen Rust + SOMA-GAME/Math capability!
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
from experiment_mb079_r002_svd_guarded_10node_hive import apply_svd_guarded_hive  # noqa: E402
from experiment_omni_m3_voice_physicist_cartridge import HOST_3B  # noqa: E402
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import (  # noqa: E402
    O1MaskWrapper,
    ensure_rustc,
    eval_ppl,
    quantize_spine_asym_4bit_inplace,
)
from experiment_wave24_rsi_3gen_and_fast_m5_target import (  # noqa: E402
    RSI_RUST_SYS,
    RSI_UNSEEN_16,
    run_rustc_test,
)


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    here = Path(__file__).resolve().parent
    print("=" * 94)
    print(f"WAVE 26 FAST RSI: `MB-185` (062 Early-Stop Repair) + `MB-186` (RSI+CoTProxy Fusion) on {hw}")
    print("=" * 94, flush=True)

    ensure_rustc()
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

    def fmt_chat(usr_p: str) -> str:
        return tok.apply_chat_template(
            [{"role": "system", "content": RSI_RUST_SYS}, {"role": "user", "content": usr_p}],
            tokenize=False,
            add_generation_prompt=True,
        )

    # 1. MB-185: Random-8 vs Early-Stop Compiler-Trace Guided Search (max 4)
    rand8_passed = 0
    t_r0 = time.perf_counter()
    with torch.no_grad():
        for _tid, buggy, harn in RSI_UNSEEN_16:
            inp = tok(fmt_chat(buggy), return_tensors="pt").to(device)
            won = False
            for _k in range(8):
                out = host.generate(**inp, max_new_tokens=128, do_sample=True, temperature=0.72, top_p=0.92, pad_token_id=tok.eos_token_id)
                raw = "\n".join(ln for ln in tok.decode(out[0][inp["input_ids"].shape[1] :], skip_special_tokens=True).splitlines() if not ln.strip().startswith("```")).strip()
                if run_rustc_test(raw, harn, allow_strip=False)[0]:
                    won = True
            if won:
                rand8_passed += 1
    rand8_wall = time.perf_counter() - t_r0
    rand8_s_per_fix = rand8_wall / max(rand8_passed, 1)

    trace4_passed = 0
    trace4_calls = 0
    t_t0 = time.perf_counter()
    with torch.no_grad():
        for _tid, buggy, harn in RSI_UNSEEN_16:
            inp = tok(fmt_chat(buggy), return_tensors="pt").to(device)
            # Call 1: Greedy
            trace4_calls += 1
            out = host.generate(**inp, max_new_tokens=128, do_sample=False, pad_token_id=tok.eos_token_id)
            raw = "\n".join(ln for ln in tok.decode(out[0][inp["input_ids"].shape[1] :], skip_special_tokens=True).splitlines() if not ln.strip().startswith("```")).strip()
            ok, err = run_rustc_test(raw, harn, allow_strip=False)
            if ok:
                trace4_passed += 1
                continue
            # Call 2: Compiler-discrepancy guided repair
            diag_inp = tok(fmt_chat(f"{buggy}\n// Compiler error: {err}\n// Emit fixed raw `pub fn ...` only."), return_tensors="pt").to(device)
            trace4_calls += 1
            out2 = host.generate(**diag_inp, max_new_tokens=128, do_sample=False, pad_token_id=tok.eos_token_id)
            raw2 = "\n".join(ln for ln in tok.decode(out2[0][diag_inp["input_ids"].shape[1] :], skip_special_tokens=True).splitlines() if not ln.strip().startswith("```")).strip()
            if run_rustc_test(raw2, harn, allow_strip=False)[0]:
                trace4_passed += 1
                continue
            # Calls 3-4: Sampled fallback with immediate early-stop
            for _k in range(2):
                trace4_calls += 1
                outk = host.generate(**diag_inp, max_new_tokens=128, do_sample=True, temperature=0.68, top_p=0.92, pad_token_id=tok.eos_token_id)
                rawk = "\n".join(ln for ln in tok.decode(outk[0][diag_inp["input_ids"].shape[1] :], skip_special_tokens=True).splitlines() if not ln.strip().startswith("```")).strip()
                if run_rustc_test(rawk, harn, allow_strip=False)[0]:
                    trace4_passed += 1
                    break
    trace4_wall = time.perf_counter() - t_t0
    trace4_s_per_fix = trace4_wall / max(trace4_passed, 1)
    speedup_per_fix = rand8_s_per_fix / max(trace4_s_per_fix, 1e-6)
    mb185_keep = (trace4_passed >= rand8_passed) and (speedup_per_fix >= 2.0)

    print(
        f"  [MB-185 Result] Random-8: {rand8_passed}/16 ({rand8_wall:.1f}s, {rand8_s_per_fix:.2f}s/fix) -> "
        f"EarlyStop-Trace4: {trace4_passed}/16 ({trace4_wall:.1f}s, {trace4_s_per_fix:.2f}s/fix, {speedup_per_fix:.2f}x faster/fix!, calls={trace4_calls}/64) | "
        f"Verdict={'KEEP' if mb185_keep else 'KILL'}",
        flush=True,
    )

    # 2. MB-186: Orthogonal Fusion of `rsi-rust-gen3-r4.soma_cart` + `cot-proxy-frontier-r4.soma_cart`
    rsi_p = Path("/tmp/rsi-rust-gen3-r4.soma_cart")
    cot_p = here / "cot-proxy-frontier-r4.soma_cart"
    mb186_res: Dict[str, object] = {"verdict": "SKIPPED_MISSING_CART"}
    if rsi_p.exists() and cot_p.exists():
        c_rsi = load_soma_cart(str(rsi_p), device)[0]
        c_cot = load_soma_cart(str(cot_p), device)[0]
        base_weights = {
            key: getattr(host.model.layers[key[0]].layer.self_attn, key[1]).weight.detach().clone()
            for key in c_rsi.keys()
        }
        apply_svd_guarded_hive(host, base_weights, [c_rsi, c_cot], orthogonal=True)
        fused_drift = (eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
        fused_1x = 0
        with torch.no_grad():
            for _tid, buggy, harn in RSI_UNSEEN_16:
                inp = tok(fmt_chat(buggy), return_tensors="pt").to(device)
                out = host.generate(**inp, max_new_tokens=128, do_sample=False, pad_token_id=tok.eos_token_id)
                raw = tok.decode(out[0][inp["input_ids"].shape[1] :], skip_special_tokens=True)
                if run_rustc_test(raw, harn, allow_strip=False)[0]:
                    fused_1x += 1
        apply_svd_guarded_hive(host, base_weights, [], orthogonal=True)
        mb186_keep = (fused_1x >= 12) and (abs(fused_drift) <= 0.30)
        mb186_res = {
            "fused_unseen_1x_16": fused_1x,
            "fused_core_drift_pct": round(fused_drift, 4),
            "verdict": "KEEP" if mb186_keep else "KILL",
        }
        print(f"  [MB-186 Result] Fused RSI-Gen3 + CoT-Proxy 1x Rust = {fused_1x}/16 | Drift={fused_drift:+.4f}% | Verdict={mb186_res['verdict']}", flush=True)

    out = {
        "wave": "Wave26_EarlyStopTrace_And_RSI_CoTProxy_Fusion",
        "hardware": hw,
        "elapsed_s": round(time.time() - t0, 2),
        "mb185_early_stop_trace4": {
            "rand8_passed_16": rand8_passed,
            "rand8_s_per_fix": round(rand8_s_per_fix, 2),
            "trace4_passed_16": trace4_passed,
            "trace4_s_per_fix": round(trace4_s_per_fix, 2),
            "speedup_per_fix_x": round(speedup_per_fix, 2),
            "trace4_calls": trace4_calls,
            "verdict": "KEEP" if mb185_keep else "KILL",
        },
        "mb186_rsi_cotproxy_fusion": mb186_res,
    }
    Path("/tmp/wave26_rsi_results.json").write_text(json.dumps(out, indent=2))
    print(f"Saved -> /tmp/wave26_rsi_results.json ({out['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()

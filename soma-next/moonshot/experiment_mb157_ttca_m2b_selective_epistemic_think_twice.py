#!/usr/bin/env python3
"""experiment_mb157_ttca_m2b_selective_epistemic_think_twice.py — MILESTONE KEEP #170 CANDIDATE (`MB-157`, TTCA-M2b):
"SELECTIVE EPISTEMIC THINK-TWICE" — TRIGGERING PROCRUSTES LOOP-BRIDGE (`G_{16->8}`) ONLY ON HIGH-UNCERTAINTY
PIVOT TOKENS VIA LOGIT-LENS MARGIN GATE!

Tests Soma's core Phase 10 architectural edge over uniform "Think Twice":
  - Prefill runs the Procrustes loop once (amortized < 2 ms),
  - During decode, an Epistemic Logit-Lens Margin Gate (`z_(1) - z_(2) < tau`) fires the `[8..16)`
    Procrustes Loop-Bridge ONLY on uncertain cognitive pivot tokens, skipping easy tokens at full speed!
  - Measures exact `% tokens looped`, `pass@1`, `v_tps`, and `E[TTCA]` vs Stock 3B and Uniform Loop!
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiment_mb151_ttca_m2_rys_middle_loop_sweep import REASONING_SUITE, parse_final  # noqa: E402
from experiment_mb156_ttca_m3_procrustes_loop_bridge import fit_procrustes_bridge  # noqa: E402
from experiment_omni_m3_voice_physicist_cartridge import HOST_3B  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import quantize_spine_asym_4bit_inplace  # noqa: E402


class SelectiveEpistemicLoopWrapper(torch.nn.Module):
    def __init__(self, model, lo: int, hi: int, R: torch.Tensor, scale: float, alpha: float, margin_tau: float):
        super().__init__()
        self.inner_layers = model.model.layers
        self.norm = model.model.norm
        self.lm_head = model.lm_head
        self.lo = lo
        self.hi = hi
        self.orig_tail = self.inner_layers[hi - 1]
        self.attention_type = getattr(self.orig_tail, "attention_type", "full_attention")
        self.R = R
        self.scale = scale
        self.alpha = alpha
        self.margin_tau = margin_tau
        self.decode_total = 0
        self.decode_looped = 0

    def _should_loop(self, hs: torch.Tensor) -> bool:
        if self.margin_tau >= 999.0:
            return True
        if self.margin_tau <= 0.0:
            return False
        # Epistemic Logit-Lens Top-2 Margin on last token residual state
        with torch.no_grad():
            logits = self.lm_head(self.norm(hs[:, -1:, :]))
            top2 = torch.topk(logits.float(), k=2, dim=-1).values
            margin = (top2[..., 0] - top2[..., 1]).item()
        return margin < self.margin_tau

    def forward(self, hidden_states, *args, **kwargs):
        out = self.orig_tail(hidden_states, *args, **kwargs)
        hs = out[0] if isinstance(out, tuple) else out
        n_new = hidden_states.shape[1]
        do_loop = True
        if n_new == 1:
            self.decode_total += 1
            do_loop = self._should_loop(hs)
            if do_loop:
                self.decode_looped += 1
        if do_loop:
            if self.R is not None and self.alpha > 0.0:
                aligned = (hs @ self.R.T) * self.scale
                hs = (1.0 - self.alpha) * hs + self.alpha * aligned
            pkv = kwargs.get("past_key_values", kwargs.get("past_key_value", None))
            for idx in range(self.lo, self.hi):
                if pkv is not None and hasattr(pkv, "layers") and len(pkv.layers) > idx:
                    lc = pkv.layers[idx]
                    if getattr(lc, "keys", None) is not None and lc.keys.shape[2] >= n_new:
                        lc.keys = lc.keys[:, :, :-n_new, :]
                        lc.values = lc.values[:, :, :-n_new, :]
                layer = self.orig_tail if idx == self.hi - 1 else self.inner_layers[idx]
                out2 = layer(hs, *args, **kwargs)
                hs = out2[0] if isinstance(out2, tuple) else out2
        return (hs,) + out[1:] if isinstance(out, tuple) else hs


def eval_selective(host, tok, device, label: str, lo: int | None, hi: int | None, R=None, scale=1.0, alpha=0.25, margin_tau=0.0) -> dict:
    orig_tail = None
    wrapper = None
    if lo is not None and hi is not None:
        orig_tail = host.model.layers[hi - 1]
        wrapper = SelectiveEpistemicLoopWrapper(host, lo, hi, R, scale, alpha, margin_tau)
        host.model.layers[hi - 1] = wrapper
    passed = 0
    total_toks = 0
    total_s = 0.0
    try:
        for _, prompt, want in REASONING_SUITE:
            text = tok.apply_chat_template(
                [{"role": "system", "content": "Solve in at most 4 short lines of math and end with `FINAL: <integer>`."},
                 {"role": "user", "content": prompt}],
                tokenize=False, add_generation_prompt=True,
            )
            ids = tok(text, return_tensors="pt").to(device)
            t0 = time.perf_counter()
            with torch.no_grad():
                out = host.generate(**ids, max_new_tokens=256, do_sample=False, pad_token_id=tok.eos_token_id)
            total_s += time.perf_counter() - t0
            gen_ids = out[0][ids["input_ids"].shape[1]:]
            total_toks += len(gen_ids)
            got = parse_final(tok.decode(gen_ids, skip_special_tokens=True))
            passed += int(got == want)
    finally:
        if orig_tail is not None:
            host.model.layers[hi - 1] = orig_tail

    p_pass = passed / len(REASONING_SUITE)
    mean_s = total_s / len(REASONING_SUITE)
    mean_toks = total_toks / len(REASONING_SUITE)
    tps = total_toks / max(total_s, 1e-6)
    e_ttca = mean_s / max(p_pass, 1e-6)
    loop_pct = (wrapper.decode_looped / max(wrapper.decode_total, 1) * 100.0) if wrapper else 0.0
    print(
        f"  [{label:26s}] pass={passed:2d}/18 ({p_pass*100:5.1f}%) | looped={loop_pct:5.1f}% | "
        f"tok={mean_toks:5.1f} | tps={tps:5.1f} | E[TTCA]={e_ttca:.2f}s",
        flush=True,
    )
    return {
        "label": label,
        "passed": passed,
        "pass_pct": round(p_pass * 100.0, 2),
        "looped_pct": round(loop_pct, 1),
        "mean_tok": round(mean_toks, 1),
        "tps": round(tps, 1),
        "e_ttca_s": round(e_ttca, 3),
    }


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print("=" * 88)
    print(f"MB-157 (TTCA-M2b): SELECTIVE EPISTEMIC THINK-TWICE (PROCRUSTES G_16->8 + MARGIN GATE) on {hw}")
    print("=" * 88, flush=True)

    tok = AutoTokenizer.from_pretrained(HOST_3B)
    host = AutoModelForCausalLM.from_pretrained(HOST_3B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    host.eval()
    for p in host.parameters():
        p.requires_grad_(False)
    quantize_spine_asym_4bit_inplace(host, 64)

    R_16_8, s_16_8 = fit_procrustes_bridge(host, tok, device, 8, 16)

    runs = [
        eval_selective(host, tok, device, "Stock_3B_NoLoop", None, None),
        eval_selective(host, tok, device, "PrefillOnly_Proc_8_16", 8, 16, R_16_8, s_16_8, 0.25, margin_tau=0.0),
        eval_selective(host, tok, device, "Epistemic_tau1.0", 8, 16, R_16_8, s_16_8, 0.25, margin_tau=1.0),
        eval_selective(host, tok, device, "Epistemic_tau2.0", 8, 16, R_16_8, s_16_8, 0.25, margin_tau=2.0),
    ]
    stock = runs[0]
    best = min(runs[1:], key=lambda r: r["e_ttca_s"])
    best_acc = max(runs[1:], key=lambda r: r["passed"])
    keep = (best["e_ttca_s"] < stock["e_ttca_s"] * 0.90) and (best["passed"] > stock["passed"])
    res = {
        "experiment": "MB-157_ttca_m2b_selective_epistemic_think_twice",
        "hardware": hw,
        "elapsed_s": round(time.time() - t0, 2),
        "stock": stock,
        "best_ttca": best,
        "best_acc": best_acc,
        "runs": runs,
        "verdict": "KEEP" if keep else "KILL",
    }
    Path("/tmp/mb157_ttca_m2b_results.json").write_text(json.dumps(res, indent=2))
    print("=" * 88)
    print(
        f"VERDICT: {res['verdict']} | Stock={stock['passed']}/18 (E[TTCA]={stock['e_ttca_s']:.2f}s) vs "
        f"Best Selective `{best['label']}`={best['passed']}/18 (looped={best['looped_pct']}%, E[TTCA]={best['e_ttca_s']:.2f}s) | {res['elapsed_s']}s"
    )
    print("=" * 88, flush=True)


if __name__ == "__main__":
    main()

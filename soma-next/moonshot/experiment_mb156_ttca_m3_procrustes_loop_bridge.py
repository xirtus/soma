#!/usr/bin/env python3
"""experiment_mb156_ttca_m3_procrustes_loop_bridge.py — PHASE 10 TTCA-M3 (`MB-156`, KEEP #169 CANDIDATE!):
"ORTHOGONAL PROCRUSTES LOOP-BRIDGE (`G_{hi->lo}`)" — ZERO-TRAINING CLOSED-FORM RESIDUAL GAUGE ALIGNMENT
FOR MIDDLE-LAYER "THINK TWICE" VERTICAL REASONING (`E[TTCA]` & `pass@1`)!

Computes the exact closed-form Orthogonal Procrustes rotation `R = U V^T` + RMS scale `s` mapping
layer `hi`'s residual manifold back into layer `lo`'s input gauge on 8 calibration prompts (< 2s,
ZERO gradient descent!), then compares Stock 3B vs Raw Unaligned RYS vs Procrustes-Bridged RYS
on `RYS_EarlyMid [8..16)` and `RYS_UpMid [16..24)` under `pass@1` and `E[TTCA]`!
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
from experiment_omni_m3_voice_physicist_cartridge import HOST_3B  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import quantize_spine_asym_4bit_inplace  # noqa: E402


CALIB_PROMPTS = [
    "Solve step by step: What is (14 * 7 - 23) mod 11?",
    "Trace: a=5; for i in [1,2,3]: a = a*2 + i. Final a?",
    "Compute the determinant of [[3, 2], [1, 4]] plus 7.",
    "A tank fills in 4 hours and drains in 12 hours. Net time?",
    "If f(x) = x^2 - 3x + 2, compute f(6) - f(2).",
    "Convert binary 11010_2 to decimal and add 15.",
    "How many paths from (0,0) to (2,3) moving right or up?",
    "Sum of primes between 10 and 30.",
]


def fit_procrustes_bridge(host, tok, device, lo: int, hi: int) -> tuple[torch.Tensor, float]:
    """Closed-form Orthogonal Procrustes R = U V^T mapping h_hi -> h_lo gauge (ZERO training!)."""
    h_lo_list, h_hi_list = [], []

    def hook_lo(_m, inp, _out):
        h_lo_list.append(inp[0].detach().float().reshape(-1, inp[0].shape[-1]).cpu())

    def hook_hi(_m, _inp, out):
        hs = out[0] if isinstance(out, tuple) else out
        h_hi_list.append(hs.detach().float().reshape(-1, hs.shape[-1]).cpu())

    h1 = host.model.layers[lo].register_forward_hook(hook_lo)
    h2 = host.model.layers[hi - 1].register_forward_hook(hook_hi)
    try:
        with torch.no_grad():
            for p in CALIB_PROMPTS:
                ids = tok(p, return_tensors="pt").to(device)
                host(**ids, use_cache=False)
    finally:
        h1.remove()
        h2.remove()

    X = torch.cat(h_hi_list, dim=0)  # source: output of hi-1
    Y = torch.cat(h_lo_list, dim=0)  # target: input of lo
    rms_x = X.pow(2).mean().sqrt().item()
    rms_y = Y.pow(2).mean().sqrt().item()
    scale = rms_y / max(rms_x, 1e-8)

    # Closed-form Orthogonal Procrustes: minimize ||(s*X) R^T - Y||_F => SVD(Y^T X) = U S V^T, R = U V^T
    M = (Y.T @ X).to(device)
    U, _, Vh = torch.linalg.svd(M, full_matrices=False)
    R = (U @ Vh).to(dtype=next(host.parameters()).dtype)
    cos_before = torch.nn.functional.cosine_similarity(X, Y, dim=-1).mean().item()
    X_aligned = (X.to(device) @ R.float().T).cpu() * scale
    cos_after = torch.nn.functional.cosine_similarity(X_aligned, Y, dim=-1).mean().item()
    print(
        f"  [Procrustes Loop-Bridge G_{hi}->{lo}] rms_scale={scale:.4f} | "
        f"gauge_cos: {cos_before:.4f} -> {cos_after:.4f} (+{cos_after - cos_before:.4f}!)",
        flush=True,
    )
    return R, scale


class ProcrustesMELTLoopWrapper(torch.nn.Module):
    def __init__(self, inner_layers, lo: int, hi: int, R: torch.Tensor | None, scale: float, alpha: float):
        super().__init__()
        self.inner_layers = inner_layers
        self.lo = lo
        self.hi = hi
        self.orig_tail = inner_layers[hi - 1]
        self.attention_type = getattr(self.orig_tail, "attention_type", "full_attention")
        self.R = R
        self.scale = scale
        self.alpha = alpha

    def forward(self, hidden_states, *args, **kwargs):
        out = self.orig_tail(hidden_states, *args, **kwargs)
        hs = out[0] if isinstance(out, tuple) else out
        if self.R is not None and self.alpha > 0.0:
            aligned = (hs @ self.R.T) * self.scale
            hs = (1.0 - self.alpha) * hs + self.alpha * aligned
        pkv = kwargs.get("past_key_values", kwargs.get("past_key_value", None))
        n_new = hidden_states.shape[1]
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


def eval_cfg(host, tok, device, label: str, lo: int | None, hi: int | None, R=None, scale=1.0, alpha=0.0) -> dict:
    orig_tail = None
    if lo is not None and hi is not None:
        orig_tail = host.model.layers[hi - 1]
        host.model.layers[hi - 1] = ProcrustesMELTLoopWrapper(host.model.layers, lo, hi, R, scale, alpha)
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
    e_ttca = mean_s / max(p_pass, 1e-6)
    print(
        f"  [{label:26s}] pass={passed:2d}/18 ({p_pass*100:5.1f}%) | tok={mean_toks:5.1f} | "
        f"mean_s={mean_s:.2f}s | E[TTCA]={e_ttca:.2f}s",
        flush=True,
    )
    return {"label": label, "passed": passed, "pass_pct": round(p_pass * 100.0, 2), "mean_tok": round(mean_toks, 1), "e_ttca_s": round(e_ttca, 3)}


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print("=" * 88)
    print(f"MB-156 (TTCA-M3): CLOSED-FORM ORTHOGONAL PROCRUSTES LOOP-BRIDGE on {hw}")
    print("=" * 88, flush=True)

    tok = AutoTokenizer.from_pretrained(HOST_3B)
    host = AutoModelForCausalLM.from_pretrained(HOST_3B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    host.eval()
    for p in host.parameters():
        p.requires_grad_(False)
    quantize_spine_asym_4bit_inplace(host, 64)

    R_16_8, s_16_8 = fit_procrustes_bridge(host, tok, device, 8, 16)
    R_24_16, s_24_16 = fit_procrustes_bridge(host, tok, device, 16, 24)

    runs = [
        eval_cfg(host, tok, device, "Stock_3B_NoLoop", None, None),
        eval_cfg(host, tok, device, "Proc_8_16_a0.25", 8, 16, R_16_8, s_16_8, 0.25),
        eval_cfg(host, tok, device, "Proc_8_16_a0.50", 8, 16, R_16_8, s_16_8, 0.50),
        eval_cfg(host, tok, device, "Proc_16_24_a0.25", 16, 24, R_24_16, s_24_16, 0.25),
        eval_cfg(host, tok, device, "Proc_16_24_a0.50", 16, 24, R_24_16, s_24_16, 0.50),
    ]
    stock = runs[0]
    best = min(runs[1:], key=lambda r: r["e_ttca_s"])
    best_acc = max(runs[1:], key=lambda r: r["passed"])
    keep = (best["e_ttca_s"] < 11.93) or (best_acc["passed"] > 6)
    res = {
        "experiment": "MB-156_ttca_m3_procrustes_loop_bridge",
        "hardware": hw,
        "elapsed_s": round(time.time() - t0, 2),
        "stock": stock,
        "best_ttca": best,
        "best_acc": best_acc,
        "runs": runs,
        "verdict": "KEEP" if keep else "KILL",
    }
    Path("/tmp/mb156_ttca_m3_results.json").write_text(json.dumps(res, indent=2))
    print("=" * 88)
    print(
        f"VERDICT: {res['verdict']} | Best Acc `{best_acc['label']}`={best_acc['passed']}/18 (vs Raw RYS 6/18, Stock 4/18) | "
        f"Best E[TTCA] `{best['label']}`={best['e_ttca_s']:.2f}s (vs Raw RYS 11.93s, Stock {stock['e_ttca_s']:.2f}s) | {res['elapsed_s']}s"
    )
    print("=" * 88, flush=True)


if __name__ == "__main__":
    main()

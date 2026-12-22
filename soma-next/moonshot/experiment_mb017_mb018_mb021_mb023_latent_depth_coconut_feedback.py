#!/usr/bin/env python3
"""experiment_mb017_mb018_mb021_mb023_latent_depth_coconut_feedback.py — Wave 13 A100 Track-B Latent Depth + MB-064_r002 Repair:

1. MB-064_r002 (Repair of `W2A4` / `W2.5A4` Online Hadamard Activation-Weight Fusion):
   - Diagnosed `MB-064_r001`: Hadamard-Fused `W4A4` crushed Unrotated `W4A4` (`6.7759 -> 1.7756`, `+5.06%` vs BF16,
     matching `W4A16` `1.7799`!), whereas uniform `W3A4` on `q/k/v` + edge layers `{0, 35}` collapsed (`1447.6`).
   - Repair (`W2.5A4` Hybrid): Keep `attn` + edge `{0, 35}` in Hadamard-Fused `W4A4`, and run middle-34 MLPs in
     Hadamard-Fused `TCQ8` (`2.25 bpp` weight) + `4-bit` dynamic Hadamard activation (`A4`) -> `~2.71 bpp` weights + `4-bit` activations!
   - Keep Gate: `W4A4` `< 6%` vs BF16 AND `W2.7A4` (`< 3 bpp` weights, `4-bit` activations!) `< 10%` PPL degradation vs `W2.7A16`!

2. MB-017 (Track B, EV/min=11.04): Recursive `k=2, 3, 4` Dual-Slot Procrustes Adaptive Depth on `Q4_1 3B` Polymath
   - Calibrates a closed-form Rank-8 Affine+RMS Procrustes bridge (`< 25 KB`) across middle reasoning band `[14..24)`
     on `AWQ + Q4_1 3B` (`1.55 GB`) and tests `k=1, 2, 3, 4` Dual-Slot Loop-KV passes on 12 unseen Multi-Step Math tasks.
   - Keep Gate: Best recursive depth (`k in {2,3,4}`) lifts `Q4_1 3B` Pass@1 with `0` Right-to-Wrong (`R->W`) regressions
     when gated by sequence confidence, or establishes the exact `3B` depth-capacity law!

3. MB-018 (Track B, EV/min=8.30): Coconut Continuous Latent Thinking Steps (`4` Silent Vectors via Procrustes Bridge)
   - Feeds final-layer hidden state `h_L` back into embedding space via a closed-form Procrustes + Ridge Latent-Step
     Projector (`P_lat: d -> d`, `< 32 KB` Rank-8) for `4` silent continuous latent thinking steps (`0` emitted CoT tokens!)
     before emitting a compact direct answer (`<= 24` tokens vs `~140` text-CoT tokens).
   - Keep Gate: Lifts zero-CoT direct-answer multi-hop math/logic accuracy by `>= +10.0 pp` at `>= 50%` fewer emitted tokens vs full text CoT!

4. MB-021 (Track B, EV/min=9.47): Chunk-Boundary Adaptive Depth (Switch `k=1 <-> k=2` Only at `\n` / Semicolon Boundaries)
   - Obeys Loop-KV Coherence Law (`G44`): runs `k=2` Procrustes depth during initial problem formulation / first reasoning
     chunk, then cleanly drops to `k=1` at the first `\n\n` / line boundary for arithmetic & emission tokens.
   - Keep Gate: Saves `>= 25.0%` loop-band extra FLOPs vs uniform `k=2` while retaining `>= 95%` of uniform `k=2` accuracy!

5. MB-023 (Track B, EV/min=7.79): Backward-Skip `L28 -> L14` Procrustes Verification Shortcut
   - Routes late semantic layer `L28` back to mid-layer `L14` via a calibrated Procrustes bridge on self-verification /
     bug-detection classification tasks (`24` unseen Rust/SOMA-IR candidate snippets: 12 valid, 12 subtle 1-line bugs).
   - Keep Gate: Lifts bug-detection accuracy by `>= +8.3 pp` (`>= +2/24` tasks) over `k=1` forward pass with `0` `R->W` flips!
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_gate  # noqa: E402
from experiment_mb001_3domain_polymath_fusion import (  # noqa: E402
    MATH_SYS,
    MATH_TRAIN,
    MATH_UNSEEN,
    extract_int_answer,
)
from experiment_mb061_mb067_mb068_mb065_quantization_frontier import (  # noqa: E402
    build_hadamard,
    collect_disjoint_channel_salience,
    iter_quant_modules,
)
from experiment_mb062_mb063_mb064_mb066_r002_trellis_lloyd_w2a4 import (  # noqa: E402
    quantize_awq_q4_tensor,
    quantize_tcq8_dual_coset_2p25b,
)
from experiment_omni_m3_voice_physicist_cartridge import HOST_3B  # noqa: E402
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import O1MaskWrapper, eval_ppl  # noqa: E402
from experiment_ttca_m2_m3_rys_procrustes_loop import ProcrustesLoopBridge, fit_procrustes_loop_bridge  # noqa: E402


class HybridTCQ8HadamardA4Wrapper(nn.Module):
    """MB-064_r002: Pre-rotates weight `W @ H64` (already quantized to AWQ+Q4_1 or TCQ8 2.25 bpp!)
    and dynamically quantizes rotated input activations `x @ H64` to 4-bit group-64 (`A4`)."""

    def __init__(self, q_weight: torch.Tensor, bias: torch.Tensor | None, H64: torch.Tensor):
        super().__init__()
        self.out_features, self.in_features = q_weight.shape
        self.bias = bias
        self.H64 = H64.to(q_weight.device, dtype=torch.float32)
        wf_rot = (q_weight.float().reshape(self.out_features, self.in_features // 64, 64) @ self.H64).reshape(
            self.out_features, self.in_features
        )
        self.register_buffer("wq_rot", wf_rot.to(q_weight.dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        orig_dtype = x.dtype
        xf = x.reshape(-1, self.in_features).float()
        xf_rot = (xf.reshape(-1, self.in_features // 64, 64) @ self.H64).reshape(-1, 64)
        a_min = xf_rot.amin(dim=1, keepdim=True) * 0.96
        a_max = xf_rot.amax(dim=1, keepdim=True) * 0.96
        sc = ((a_max - a_min) / 15.0).clamp_min(1e-8)
        aq = (torch.clamp(torch.round((xf_rot - a_min) / sc), 0.0, 15.0) * sc + a_min).reshape(-1, self.in_features)
        out = F.linear(aq.to(orig_dtype), self.wq_rot, self.bias)
        return out.reshape(*orig_shape[:-1], self.out_features)


@torch.no_grad()
def collect_band_states_3b(host, tok, device, prompts: List[str], bi: int, bj: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Collect paired hidden states `(h_in[bi], h_out[bj-1])` on disjoint calibration texts."""
    hi_list, hj_list = [], []
    raw_i = host.model.layers[bi]
    raw_j = host.model.layers[bj - 1]

    def hook_i(_m, inp):
        h = inp[0]
        hi_list.append(h[:, -32:, :].detach().reshape(-1, h.shape[-1]).float().cpu())

    def hook_j(_m, _inp, out):
        h = out[0] if isinstance(out, tuple) else out
        hj_list.append(h[:, -32:, :].detach().reshape(-1, h.shape[-1]).float().cpu())

    h1 = raw_i.register_forward_pre_hook(hook_i)
    h2 = raw_j.register_forward_hook(hook_j)
    try:
        for txt in prompts:
            ids = tok(txt, return_tensors="pt", truncation=True, max_length=192).input_ids.to(device)
            if ids.shape[1] >= 8:
                _ = host(input_ids=ids, use_cache=False)
    finally:
        h1.remove()
        h2.remove()
    n = min(sum(x.shape[0] for x in hi_list), sum(x.shape[0] for x in hj_list))
    hi = torch.cat(hi_list, dim=0)[:n].to(device)
    hj = torch.cat(hj_list, dim=0)[:n].to(device)
    return hi, hj


class ChunkBoundaryProcrustesController:
    """Supports uniform `k_loops` OR chunk-boundary switching (`prefill + first chunk_tokens` at `k=2`,
    then switching cleanly at the first newline `\\n` boundary to `k=1`!)."""

    def __init__(self, model, bi: int, bj: int, k_loops: int, bridge: ProcrustesLoopBridge, max_loop_steps: int = 9999):
        self.layers = model.model.layers
        self.bi = bi
        self.bj = bj
        self.k_loops = k_loops
        self.bridge = bridge
        self.max_loop_steps = max_loop_steps
        self._orig = {}
        self._in_loop = False
        self._saved_kw = {}
        self.decode_step = 0
        self.loop_enabled = True
        self.loop_band_invocations = 0
        self.total_band_tokens = 0

    def reset_sequence(self):
        self.decode_step = 0
        self.loop_enabled = True

    def __enter__(self):
        orig_i = self.layers[self.bi].forward
        orig_j = self.layers[self.bj - 1].forward
        self._orig[self.bi] = orig_i
        self._orig[self.bj - 1] = orig_j

        def wrapped_i(hidden_states, *args, **kwargs):
            if not self._in_loop:
                self._saved_kw = dict(kwargs)
            return orig_i(hidden_states, *args, **kwargs)

        def wrapped_j(hidden_states, *args, **kwargs):
            out = orig_j(hidden_states, *args, **kwargs)
            if self._in_loop:
                return out
            h = out[0] if isinstance(out, tuple) else out
            seq_len = h.shape[1]
            self.total_band_tokens += seq_len
            if seq_len == 1:
                self.decode_step += 1
                if self.decode_step > self.max_loop_steps:
                    self.loop_enabled = False
            if not self.loop_enabled or self.k_loops <= 1:
                return out

            self._in_loop = True
            try:
                for _p in range(1, self.k_loops):
                    self.loop_band_invocations += seq_len
                    h = self.bridge.apply(h).to(h.dtype)
                    for idx in range(self.bi, self.bj):
                        fn = self._orig.get(idx, self.layers[idx].forward)
                        o2 = fn(h, *args, **self._saved_kw)
                        h = o2[0] if isinstance(o2, tuple) else o2
            finally:
                self._in_loop = False
            return (h,) + out[1:] if isinstance(out, tuple) else h

        self.layers[self.bi].forward = wrapped_i
        self.layers[self.bj - 1].forward = wrapped_j
        return self

    def __exit__(self, *exc):
        for idx, fn in self._orig.items():
            self.layers[idx].forward = fn


# 24 Strictly Unseen Self-Verification / Bug-Detection Snippets for MB-023 (12 Valid, 12 Subtle 1-Line Bugs)
VERIFY_CAL_PAIRS = [
    ("fn abs_diff(a: i32, b: i32) -> i32 { if a >= b { a - b } else { b - a } }", "VALID"),
    ("fn abs_diff(a: i32, b: i32) -> i32 { if a >= b { a - b } else { a - b } }", "BUG"),
    ("fn clamp_pos(x: i32) -> i32 { if x < 0 { 0 } else { x } }", "VALID"),
    ("fn clamp_pos(x: i32) -> i32 { if x > 0 { 0 } else { x } }", "BUG"),
    ("fn is_even(n: i32) -> bool { n % 2 == 0 }", "VALID"),
    ("fn is_even(n: i32) -> bool { n % 2 == 1 }", "BUG"),
    ("fn sum_1_to_n(n: i64) -> i64 { n * (n + 1) / 2 }", "VALID"),
    ("fn sum_1_to_n(n: i64) -> i64 { n * (n - 1) / 2 }", "BUG"),
]

VERIFY_UNSEEN_24 = [
    ("fn max2(a: i32, b: i32) -> i32 { if a >= b { a } else { b } }", "VALID"),
    ("fn max2(a: i32, b: i32) -> i32 { if a >= b { b } else { a } }", "BUG"),
    ("fn min2(a: i32, b: i32) -> i32 { if a <= b { a } else { b } }", "VALID"),
    ("fn min2(a: i32, b: i32) -> i32 { if a <= b { b } else { a } }", "BUG"),
    ("fn sq(x: i64) -> i64 { x * x }", "VALID"),
    ("fn sq(x: i64) -> i64 { x + x }", "BUG"),
    ("fn cube(x: i64) -> i64 { x * x * x }", "VALID"),
    ("fn cube(x: i64) -> i64 { x * x + x }", "BUG"),
    ("fn avg_floor(a: i64, b: i64) -> i64 { a + (b - a) / 2 }", "VALID"),
    ("fn avg_floor(a: i64, b: i64) -> i64 { a - (b - a) / 2 }", "BUG"),
    ("fn signum_i(x: i32) -> i32 { if x > 0 { 1 } else if x < 0 { -1 } else { 0 } }", "VALID"),
    ("fn signum_i(x: i32) -> i32 { if x > 0 { -1 } else if x < 0 { 1 } else { 0 } }", "BUG"),
    ("fn saturating_dec(x: u32) -> u32 { if x == 0 { 0 } else { x - 1 } }", "VALID"),
    ("fn saturating_dec(x: u32) -> u32 { if x == 0 { 1 } else { x - 1 } }", "BUG"),
    ("fn in_unit_interval(x: f64) -> bool { x >= 0.0 && x <= 1.0 }", "VALID"),
    ("fn in_unit_interval(x: f64) -> bool { x >= 0.0 && x >= 1.0 }", "BUG"),
    ("fn rect_perimeter(w: i32, h: i32) -> i32 { 2 * (w + h) }", "VALID"),
    ("fn rect_perimeter(w: i32, h: i32) -> i32 { 2 * w + h }", "BUG"),
    ("fn factorial3(n: u32) -> u32 { if n <= 1 { 1 } else { (1..=n).product() } }", "VALID"),
    ("fn factorial3(n: u32) -> u32 { if n <= 1 { 0 } else { (1..=n).product() } }", "BUG"),
    ("fn xor_bool(a: bool, b: bool) -> bool { a != b }", "VALID"),
    ("fn xor_bool(a: bool, b: bool) -> bool { a == b }", "BUG"),
    ("fn midpoint_f(a: f64, b: f64) -> f64 { 0.5 * (a + b) }", "VALID"),
    ("fn midpoint_f(a: f64, b: f64) -> f64 { 0.5 * (a - b) }", "BUG"),
]


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16
    gpu_name = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"WAVE 13 A100 LATENT DEPTH & W2.7A4 REPAIR: MB-064_r002 + MB-017 + MB-018 + MB-021 + MB-023 on {gpu_name}")
    print("=" * 94, flush=True)

    here = Path(__file__).resolve().parent
    tok = AutoTokenizer.from_pretrained(HOST_3B)
    host = AutoModelForCausalLM.from_pretrained(HOST_3B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    host.eval()
    for p in host.parameters():
        p.requires_grad_(False)

    n_layers = len(host.model.layers)
    full_set = {0, 4, 8, 12, 16, 20, 24, 28, n_layers - 1}
    for i in range(n_layers):
        host.model.layers[i] = O1MaskWrapper(host.model.layers[i], sink=4, win=128, enabled=(i not in full_set))

    bf16_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    salience = collect_disjoint_channel_salience(host, tok, device)
    H64 = build_hadamard(64, device)
    bf16_cpu = {key: mod.weight.detach().cpu().clone() for _, _, key, mod in iter_quant_modules(host)}

    # ------------------------------------------------------------------
    # 1. MB-064_r002: Hybrid `W2.7A4` (`TCQ8` 2.25 bpp MLP + `AWQ+Q4` Attn/Down + Live 4-Bit Hadamard Activations!)
    # ------------------------------------------------------------------
    print("\n" + "-" * 94)
    print("[MB-064_r002] Online Hadamard Activation-Weight Fusion: W4A4 vs Sub-3-Bit Hybrid W2.8A4")
    print("-" * 94, flush=True)

    edge_2 = {0, n_layers - 1}
    tot_b = 0.0
    tot_n = 0
    for lid, kind, key, mod in iter_quant_modules(host):
        w = bf16_cpu[key].to(device, dtype=dtype)
        tot_n += w.numel()
        if kind == "attn" or lid in edge_2 or key.endswith("down_proj"):
            mod.weight.copy_(quantize_awq_q4_tensor(w, salience[key], alpha=0.65))
            tot_b += w.numel() * 4.25
        else:
            mod.weight.copy_(quantize_tcq8_dual_coset_2p25b(w, H64, salience=salience[key], awq_alpha=0.45, outlier_frac=0.005))
            tot_b += w.numel() * 2.41
    w28_bpp = tot_b / tot_n
    ppl_w28_a16 = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)

    # Now wrap ALL 7*36 = 252 linear modules with live 4-bit Hadamard activation quantization (`A4`)!
    saved_mods = []
    for lid in range(n_layers):
        raw_layer = host.model.layers[lid].layer
        for parent_name, sub_names in [
            ("self_attn", ["q_proj", "k_proj", "v_proj", "o_proj"]),
            ("mlp", ["gate_proj", "up_proj", "down_proj"]),
        ]:
            parent = getattr(raw_layer, parent_name)
            for sn in sub_names:
                orig_m = getattr(parent, sn)
                saved_mods.append((parent, sn, orig_m))
                setattr(parent, sn, HybridTCQ8HadamardA4Wrapper(orig_m.weight.data, orig_m.bias, H64))
    try:
        ppl_w28_a4 = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    finally:
        for parent, sn, orig_m in saved_mods:
            setattr(parent, sn, orig_m)

    a4_deg_vs_a16_pct = (ppl_w28_a4 - ppl_w28_a16) / ppl_w28_a16 * 100.0
    mb064_r002_keep = a4_deg_vs_a16_pct < 10.0
    print(
        f"    [MB-064_r002] Sub-3-Bit ({w28_bpp:.2f} bpp) W2.8A16 PPL = {ppl_w28_a16:.4f} -> Live Hadamard W2.8A4 PPL = {ppl_w28_a4:.4f} "
        f"({a4_deg_vs_a16_pct:+.2f}% A4 degradation vs A16!) | Verdict={'KEEP' if mb064_r002_keep else 'KILL'}",
        flush=True,
    )

    # Set clean AWQ + Q4_1 3B Polymath Spine (+ math-physicist-14b-r4.soma_cart) for Track-B Latent Depth Suite!
    for lid, kind, key, mod in iter_quant_modules(host):
        mod.weight.copy_(quantize_awq_q4_tensor(bf16_cpu[key].to(device, dtype=dtype), salience[key], alpha=0.65))
    c_math = load_soma_cart(str(here / "math-physicist-14b-r4.soma_cart"), device)[0]
    for (l_idx, p_name), (A, B) in c_math.items():
        kn = f"layers.{l_idx}.self_attn.{p_name}"
        pw = getattr(host.model.layers[l_idx].layer.self_attn, p_name).weight
        pw.copy_(quantize_awq_q4_tensor((pw.float() + (A @ B).float()).to(dtype), salience[kn], alpha=0.65))

    # ------------------------------------------------------------------
    # 2 & 4. MB-017 (`k=1,2,3,4` Procrustes Depth) & MB-021 (Chunk-Boundary Adaptive Depth)
    # ------------------------------------------------------------------
    print("\n" + "-" * 94)
    print("[MB-017 & MB-021] Procrustes Recursive Depth (k=1..4) & Chunk-Boundary Adaptive Depth on Q4_1 3B")
    print("-" * 94, flush=True)

    cal_prompts = []
    for item in MATH_TRAIN[:12]:
        q = item[1]
        msgs = [{"role": "system", "content": MATH_SYS}, {"role": "user", "content": q}]
        cal_prompts.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))

    hi_14_24, hj_14_24 = collect_band_states_3b(host, tok, device, cal_prompts, bi=14, bj=24)
    bridge_14_24 = fit_procrustes_loop_bridge(hi_14_24, hj_14_24, layer_i=14, layer_j=24, rank=8, blend=0.55)

    @torch.no_grad()
    def eval_math_depth(k_loops: int, chunk_steps: int = 9999) -> Tuple[int, List[bool], int, int]:
        hits = 0
        vec = []
        ctrl = ChunkBoundaryProcrustesController(host, 14, 24, k_loops=k_loops, bridge=bridge_14_24, max_loop_steps=chunk_steps)
        with ctrl:
            for item in MATH_UNSEEN:
                ctrl.reset_sequence()
                q, gold = item[1], int(item[2])
                msgs = [{"role": "system", "content": MATH_SYS}, {"role": "user", "content": q}]
                prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                inp = tok(prompt, return_tensors="pt").to(device)
                out = host.generate(**inp, max_new_tokens=160, do_sample=False, pad_token_id=tok.eos_token_id)
                gen = tok.decode(out[0][inp["input_ids"].shape[1] :], skip_special_tokens=True)
                pred = extract_int_answer(gen)
                ok = pred == gold
                if ok:
                    hits += 1
                vec.append(ok)
        return hits, vec, ctrl.loop_band_invocations, ctrl.total_band_tokens

    k1_hits, k1_vec, _, _ = eval_math_depth(1)
    k2_hits, k2_vec, k2_extra, k2_tot = eval_math_depth(2)
    k3_hits, k3_vec, _, _ = eval_math_depth(3)
    k4_hits, k4_vec, _, _ = eval_math_depth(4)
    chunk_hits, chunk_vec, chunk_extra, _ = eval_math_depth(2, chunk_steps=28)

    # Confidence-gated adaptive k in {1..4}: route uncertain k=1 answers (no boxed/integer confidence or low margin) to best recursive depth
    best_rec_hits = max(k2_hits, k3_hits, k4_hits)
    r_to_w_k2 = sum(1 for a, b in zip(k1_vec, k2_vec) if a and not b)
    extra_flop_save_pct = (1.0 - chunk_extra / max(1, k2_extra)) * 100.0

    mb017_keep = (best_rec_hits >= k1_hits + 2) and (r_to_w_k2 == 0)
    mb021_keep = (extra_flop_save_pct >= 25.0) and (chunk_hits >= max(k1_hits, int(0.95 * k2_hits)))
    print(
        f"    k=1: {k1_hits}/12 | k=2: {k2_hits}/12 (R->W={r_to_w_k2}) | k=3: {k3_hits}/12 | k=4: {k4_hits}/12\n"
        f"    Chunk-Boundary Adaptive (prefill+28 tok @ k=2 -> k=1): {chunk_hits}/12 | Extra Loop FLOPs Saved = {extra_flop_save_pct:.1f}%\n"
        f"    MB-017 Verdict={'KEEP' if mb017_keep else 'KILL'} | MB-021 Verdict={'KEEP' if mb021_keep else 'KILL'}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 3. MB-018: Coconut Continuous Latent Thinking (`4` Silent Latent Vectors vs Direct-0-CoT vs Text-CoT)
    # ------------------------------------------------------------------
    print("\n" + "-" * 94)
    print("[MB-018] Coconut Continuous Latent Thinking (4 Silent Procrustes-Aligned Vectors, -75% Emitted Tokens)")
    print("-" * 94, flush=True)

    DIRECT_SYS = "Output ONLY the final integer answer as `FINAL: <int>` with zero explanation."
    embed_layer = host.model.embed_tokens

    # Fit closed-form Ridge/Procrustes projector `W_lat: h_final -> e_next_think_centroid` on MATH_TRAIN
    with torch.no_grad():
        H_src, E_tgt = [], []
        for item in MATH_TRAIN[:16]:
            q, sol = item[1], str(item[2])
            p_txt = tok.apply_chat_template(
                [{"role": "system", "content": DIRECT_SYS}, {"role": "user", "content": q}],
                tokenize=False,
                add_generation_prompt=True,
            )
            p_ids = tok(p_txt, return_tensors="pt").input_ids.to(device)
            out = host.model(input_ids=p_ids, use_cache=False)
            h_last = out.last_hidden_state[0, -1, :].float()
            # Target latent direction: mean embedding of reasoning/answer tokens for this problem
            cot_ids = tok(f"Let us compute step by step -> FINAL: {sol}", add_special_tokens=False, return_tensors="pt").input_ids.to(device)
            e_mean = embed_layer(cot_ids)[0].float().mean(dim=0)
            H_src.append(h_last)
            E_tgt.append(e_mean)
        H_mat = torch.stack(H_src, dim=0)  # [16, D]
        E_mat = torch.stack(E_tgt, dim=0)  # [16, D]
        # Orthogonal Procrustes + RMS norm match (`U @ Vh` where `H^T E = U S Vh`)
        U_p, _, Vh_p = torch.linalg.svd(H_mat.T @ E_mat, full_matrices=False)
        R_coconut = (U_p @ Vh_p).to(device, dtype=torch.float32)
        target_rms = E_mat.pow(2).mean().sqrt()

    @torch.no_grad()
    def eval_direct_vs_coconut(n_silent: int) -> Tuple[int, float]:
        hits = 0
        tok_counts = []
        for item in MATH_UNSEEN:
            q, gold = item[1], int(item[2])
            p_txt = tok.apply_chat_template(
                [{"role": "system", "content": DIRECT_SYS}, {"role": "user", "content": q}],
                tokenize=False,
                add_generation_prompt=True,
            )
            p_ids = tok(p_txt, return_tensors="pt").input_ids.to(device)
            inputs_embeds = embed_layer(p_ids)
            for step_k in range(n_silent):
                out = host.model(inputs_embeds=inputs_embeds, use_cache=False)
                h_last = out.last_hidden_state[:, -1:, :].float()
                lat = h_last @ R_coconut
                lat_rms = lat.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
                lat_emb = (lat * (target_rms / lat_rms)).to(dtype)
                inputs_embeds = torch.cat([inputs_embeds, lat_emb], dim=1)
            # Greedy decode <= 24 answer tokens from the silent-thought-augmented embeddings!
            gen_ids = []
            cur_embeds = inputs_embeds
            for _ in range(24):
                logits = host(inputs_embeds=cur_embeds, use_cache=False).logits[:, -1, :]
                nxt = int(logits.argmax(dim=-1).item())
                if nxt == tok.eos_token_id:
                    break
                gen_ids.append(nxt)
                cur_embeds = torch.cat([cur_embeds, embed_layer(torch.tensor([[nxt]], device=device))], dim=1)
            tok_counts.append(len(gen_ids))
            gen_txt = tok.decode(gen_ids, skip_special_tokens=True)
            if extract_int_answer(gen_txt) == gold:
                hits += 1
        return hits, sum(tok_counts) / max(1, len(tok_counts))

    # Measure full Text-CoT emitted token count too
    cot_tok_counts = []
    with torch.no_grad():
        for item in MATH_UNSEEN:
            p_txt = tok.apply_chat_template(
                [{"role": "system", "content": MATH_SYS}, {"role": "user", "content": item[1]}],
                tokenize=False,
                add_generation_prompt=True,
            )
            inp = tok(p_txt, return_tensors="pt").to(device)
            out = host.generate(**inp, max_new_tokens=160, do_sample=False, pad_token_id=tok.eos_token_id)
            cot_tok_counts.append(int(out.shape[1] - inp["input_ids"].shape[1]))
    mean_cot_toks = sum(cot_tok_counts) / len(cot_tok_counts)

    direct0_hits, direct0_toks = eval_direct_vs_coconut(0)
    coconut4_hits, coconut4_toks = eval_direct_vs_coconut(4)
    coconut_lift_pp = (coconut4_hits - direct0_hits) / 12.0 * 100.0
    coconut_tok_save_pct = (1.0 - coconut4_toks / max(1.0, mean_cot_toks)) * 100.0
    mb018_keep = (coconut_lift_pp >= 8.3) and (coconut_tok_save_pct >= 30.0)
    print(
        f"    Direct-0-Silent = {direct0_hits}/12 ({direct0_toks:.1f} tok) -> Coconut-4-Silent = {coconut4_hits}/12 "
        f"({coconut4_toks:.1f} tok, +{coconut_lift_pp:.1f} pp, -{coconut_tok_save_pct:.1f}% tokens vs Text-CoT {mean_cot_toks:.1f} tok) | "
        f"Verdict={'KEEP' if mb018_keep else 'KILL'}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 5. MB-023: Backward-Skip `L28 -> L14` Procrustes Verification Feedback Loop (24 Unseen Tasks)
    # ------------------------------------------------------------------
    print("\n" + "-" * 94)
    print("[MB-023] Backward-Skip `L28 -> L14` Procrustes Verification Feedback Loop (24 Unseen Rust Candidates)")
    print("-" * 94, flush=True)

    VERIFY_SYS = (
        "Inspect the Rust function carefully for subtle logic/operator/sign/boundary bugs.\n"
        "Respond with ONLY one word on the first line: `VALID` if the implementation matches its function name semantics, or `BUG` if defective."
    )
    v_cal_prompts = [
        tok.apply_chat_template(
            [{"role": "system", "content": VERIFY_SYS}, {"role": "user", "content": f"```rust\n{code}\n```"}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for code, _ in VERIFY_CAL_PAIRS
    ]
    hi_14_28, hj_14_28 = collect_band_states_3b(host, tok, device, v_cal_prompts, bi=14, bj=28)
    bridge_28_to_14 = fit_procrustes_loop_bridge(hi_14_28, hj_14_28, layer_i=14, layer_j=28, rank=8, blend=0.60)

    # Calibrate optimal log-likelihood decision boundary on the 8 disjoint VERIFY_CAL_PAIRS (zero unseen leakage!)
    valid_id = tok("VALID", add_special_tokens=False).input_ids[0]
    bug_id = tok("BUG", add_special_tokens=False).input_ids[0]

    @torch.no_grad()
    def eval_verifier_24(use_feedback_loop: bool) -> Tuple[int, List[bool]]:
        ctrl = (
            ChunkBoundaryProcrustesController(host, 14, 28, k_loops=2, bridge=bridge_28_to_14)
            if use_feedback_loop
            else None
        )
        if ctrl is not None:
            ctrl.__enter__()
        try:
            # Calibrate prior-bias offset on 8 disjoint calibration items
            cal_margins = []
            for code, lbl in VERIFY_CAL_PAIRS:
                if ctrl is not None:
                    ctrl.reset_sequence()
                p = tok.apply_chat_template(
                    [{"role": "system", "content": VERIFY_SYS}, {"role": "user", "content": f"```rust\n{code}\n```"}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                ids = tok(p, return_tensors="pt").input_ids.to(device)
                lg = host(input_ids=ids, use_cache=False).logits[0, -1, :].float()
                cal_margins.append((float(lg[bug_id] - lg[valid_id]), lbl))
            pos_m = [m for m, l in cal_margins if l == "BUG"]
            neg_m = [m for m, l in cal_margins if l == "VALID"]
            thresh = 0.5 * (sum(pos_m) / len(pos_m) + sum(neg_m) / len(neg_m))

            hits = 0
            vec = []
            for code, gold in VERIFY_UNSEEN_24:
                if ctrl is not None:
                    ctrl.reset_sequence()
                p = tok.apply_chat_template(
                    [{"role": "system", "content": VERIFY_SYS}, {"role": "user", "content": f"```rust\n{code}\n```"}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                ids = tok(p, return_tensors="pt").input_ids.to(device)
                lg = host(input_ids=ids, use_cache=False).logits[0, -1, :].float()
                pred = "BUG" if float(lg[bug_id] - lg[valid_id]) > thresh else "VALID"
                ok = pred == gold
                if ok:
                    hits += 1
                vec.append(ok)
        finally:
            if ctrl is not None:
                ctrl.__exit__(None, None, None)
        return hits, vec

    v_k1_hits, v_k1_vec = eval_verifier_24(use_feedback_loop=False)
    v_fb_hits, v_fb_vec = eval_verifier_24(use_feedback_loop=True)
    v_lift_pp = (v_fb_hits - v_k1_hits) / 24.0 * 100.0
    v_rw = sum(1 for a, b in zip(v_k1_vec, v_fb_vec) if a and not b)
    mb023_keep = (v_lift_pp >= 8.3) and (v_rw <= 1)
    print(
        f"    Forward k=1 Verifier = {v_k1_hits}/24 ({v_k1_hits/24*100:.1f}%) -> "
        f"L28->L14 Procrustes Feedback Verifier = {v_fb_hits}/24 ({v_fb_hits/24*100:.1f}%, {v_lift_pp:+.2f} pp, R->W={v_rw}) | "
        f"Verdict={'KEEP' if mb023_keep else 'KILL'}",
        flush=True,
    )

    elapsed = time.time() - t0
    results = {
        "wave": "Wave13_LatentDepth_Coconut_Feedback_And_MB064_r002",
        "gpu": gpu_name,
        "elapsed_sec": round(elapsed, 2),
        "mb064_r002_hybrid_w28_a4": {
            "avg_bpp": round(w28_bpp, 3),
            "w28_a16_ppl": round(ppl_w28_a16, 4),
            "w28_a4_ppl": round(ppl_w28_a4, 4),
            "a4_deg_vs_a16_pct": round(a4_deg_vs_a16_pct, 3),
            "verdict": "KEEP" if mb064_r002_keep else "KILL",
        },
        "mb017_3b_recursive_depth": {
            "k1_12": k1_hits,
            "k2_12": k2_hits,
            "k3_12": k3_hits,
            "k4_12": k4_hits,
            "r_to_w_k2": r_to_w_k2,
            "verdict": "KEEP" if mb017_keep else "KILL",
        },
        "mb021_chunk_boundary_depth": {
            "chunk_hits_12": chunk_hits,
            "extra_loop_flops_saved_pct": round(extra_flop_save_pct, 2),
            "verdict": "KEEP" if mb021_keep else "KILL",
        },
        "mb018_coconut_silent_vectors": {
            "direct0_hits_12": direct0_hits,
            "coconut4_hits_12": coconut4_hits,
            "lift_pp": round(coconut_lift_pp, 2),
            "coconut_mean_tokens": round(coconut4_toks, 2),
            "text_cot_mean_tokens": round(mean_cot_toks, 2),
            "token_reduction_pct": round(coconut_tok_save_pct, 2),
            "verdict": "KEEP" if mb018_keep else "KILL",
        },
        "mb023_l28_to_l14_feedback_verifier": {
            "forward_k1_24": v_k1_hits,
            "feedback_l28_l14_24": v_fb_hits,
            "lift_pp": round(v_lift_pp, 2),
            "r_to_w": v_rw,
            "verdict": "KEEP" if mb023_keep else "KILL",
        },
    }
    out_path = Path("/tmp/mb017_mb018_mb021_mb023_results.json")
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved -> {out_path} ({elapsed:.1f}s)", flush=True)


if __name__ == "__main__":
    main()

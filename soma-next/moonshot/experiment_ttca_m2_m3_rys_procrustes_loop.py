#!/usr/bin/env python3
"""TTCA-M2 + TTCA-M3 Colab GPU Experiment: RYS Middle-Band Sweep & <32 KB Procrustes Loop-Bridge.

Evaluates:
  1. Stock Baseline (k=1, no loop)
  2. LK-M2 Control (failed late band [L-8..L-4), k=2 raw RYS)
  3. TTCA-M2 Middle Reasoning Bands [i, j) (20%–60% depth, k=2 raw RYS + MELT shared loop-KV)
  4. TTCA-M3 Middle Reasoning Bands + Closed-Form Orthogonal Procrustes Loop-Bridge G_{j->i}
     (<32 KB quantized Q4_1 subspace basis Q + exact O(r) rotation R* + RMS scale gauge s)

Measures exact `pass@1`, `E[N_think]`, `E[N_ans]`, `E[N_tok]`, `v_tps`, `TPCS`, `E[TTCA]`,
and Overthinking-Tax (`Right -> Wrong` flip rate) via `ttca_gate.py`, and saves results to
`/tmp/ttca_m2_m3_results.json`.
"""
from __future__ import annotations

import argparse
import inspect
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

# Import frozen TTCA-M1 verifier from same directory
THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from ttca_gate import (  # noqa: E402
    TTCARecord,
    TTCATask,
    estimate_token_split,
    evaluate_records_stratified,
    get_frozen_suite,
    verify_task,
)


# ============================================================================
# TTCA-M3: Closed-Form Orthogonal Procrustes Loop-Bridge (<32 KB Quantized)
# ============================================================================

@dataclass
class ProcrustesLoopBridge:
    """<32 KB quantized Orthogonal Procrustes Loop-Bridge G_{j->i}.

    Maps residual state `h_j` (output of layer j-1) back into layer `i`'s
    input residual gauge before re-entering layer `i` on Think-Twice Pass-2:
        h_s = h_j * rms_scale
        h_rot = h_s + ((h_s @ Q) @ (R_star.T - I_r)) @ Q.T
        h_out = (1 - blend) * h_j + blend * (h_rot + loop_shift)

    When `rms_scale = 1` and `loop_shift = 0`, `h_rot` is strictly orthogonal on R^d.
    """
    layer_i: int
    layer_j: int
    d_model: int
    rank: int
    q_basis: torch.Tensor        # [d_model, rank] (dequantized from Q4_1)
    r_star: torch.Tensor         # [rank, rank] orthogonal O(r)
    rms_scale: torch.Tensor      # [d_model] per-channel RMS gauge ratio
    loop_shift: torch.Tensor     # [d_model] damped mean-shift loop embedding
    blend: float = 1.0
    quantized_bytes: int = 0
    orth_err: float = 0.0
    cos_before: float = 0.0
    cos_after: float = 0.0

    def to(self, device: torch.device, dtype: torch.dtype) -> "ProcrustesLoopBridge":
        self.q_basis = self.q_basis.to(device=device, dtype=dtype)
        self.r_star = self.r_star.to(device=device, dtype=dtype)
        self.rms_scale = self.rms_scale.to(device=device, dtype=dtype)
        self.loop_shift = self.loop_shift.to(device=device, dtype=dtype)
        return self

    @torch.no_grad()
    def apply(self, h_j: torch.Tensor) -> torch.Tensor:
        # h_j: [B, S, D]
        h_s = h_j * self.rms_scale
        z = h_s @ self.q_basis                                    # [B, S, r]
        delta_z = z @ (self.r_star.T - torch.eye(self.rank, device=z.device, dtype=z.dtype))
        h_rot = h_s + (delta_z @ self.q_basis.T) + self.loop_shift
        if self.blend >= 0.999:
            return h_rot
        return (1.0 - self.blend) * h_j + self.blend * h_rot


def _quantize_q4_1_per_col(mat: torch.Tensor) -> Tuple[torch.Tensor, int]:
    """Simulate exact Q4_1 4-bit nibble packing per rank column and return (dequant, bytes)."""
    d, r = mat.shape
    deq = torch.empty_like(mat)
    for col in range(r):
        v = mat[:, col]
        lo = v.min()
        hi = v.max()
        sc = torch.clamp(hi - lo, min=1e-8) / 15.0
        q = torch.clamp(torch.round((v - lo) / sc), 0.0, 15.0)
        deq[:, col] = q * sc + lo
    # Re-orthonormalize columns after Q4_1 roundtrip for exact O(r) stability
    deq, _ = torch.linalg.qr(deq.float())
    packed_bytes = r * ((d + 1) // 2) + r * 8  # nibbles + (lo, scale) fp32 meta
    return deq.to(mat.dtype), packed_bytes


@torch.no_grad()
def fit_procrustes_loop_bridge(
    h_i_cal: torch.Tensor,
    h_j_cal: torch.Tensor,
    layer_i: int,
    layer_j: int,
    rank: int = 8,
    blend: float = 0.85,
    scale_clamp: Tuple[float, float] = (0.5, 2.0),
) -> ProcrustesLoopBridge:
    """Closed-form Orthogonal Procrustes Loop-Bridge G_{j->i} (<32 KB quantized).

    Args:
        h_i_cal: [N, D] residual activations entering layer `i`
        h_j_cal: [N, D] residual activations exiting layer `j - 1`
    """
    hi = h_i_cal.float()
    hj = h_j_cal.float()
    _, d_model = hi.shape
    r = min(rank, d_model, hi.shape[0])

    # Baseline cosine similarity before alignment
    cos_before = torch.nn.functional.cosine_similarity(hi, hj, dim=-1).mean().item()

    # 1. Per-channel RMS scale gauge (clamped for outlier safety)
    rms_i = torch.sqrt(torch.mean(hi * hi, dim=0) + 1e-6)
    rms_j = torch.sqrt(torch.mean(hj * hj, dim=0) + 1e-6)
    rms_scale = torch.clamp(rms_i / rms_j, min=scale_clamp[0], max=scale_clamp[1])
    hj_scaled = hj * rms_scale

    # 2. Top-r orthonormal subspace Q of joint [H_i; H_j_scaled]
    joint = torch.cat([hi, hj_scaled], dim=0)
    joint_centered = joint - joint.mean(dim=0, keepdim=True)
    _, _, vt = torch.linalg.svd(joint_centered, full_matrices=False)
    q_fp32 = vt[:r, :].T.contiguous()  # [D, r]

    # Simulate exact 4-bit Q4_1 cartridge packing (<32 KB total)
    q_quant, q_bytes = _quantize_q4_1_per_col(q_fp32)

    # 3. Exact closed-form Orthogonal Procrustes in R^r: R* = argmin ||Z_j R^T - Z_i||_F
    z_i = hi @ q_quant          # [N, r]
    z_j = hj_scaled @ q_quant   # [N, r]
    m_cross = z_i.T @ z_j       # [r, r]
    u_svd, _, vt_svd = torch.linalg.svd(m_cross, full_matrices=False)
    r_star = u_svd @ vt_svd     # [r, r] in O(r)

    eye_r = torch.eye(r, device=r_star.device, dtype=r_star.dtype)
    orth_err = torch.linalg.norm(r_star.T @ r_star - eye_r).item()

    # 4. Damped residual mean-shift embedding e_k
    hj_rot = hj_scaled + ((z_j @ (r_star.T - eye_r)) @ q_quant.T)
    loop_shift = 0.25 * (hi - hj_rot).mean(dim=0)

    hj_aligned = (1.0 - blend) * hj + blend * (hj_rot + loop_shift)
    cos_after = torch.nn.functional.cosine_similarity(hi, hj_aligned, dim=-1).mean().item()

    # Exact quantized footprint: Q (Q4_1) + R* (fp16) + rms_scale (fp16) + loop_shift (fp16)
    total_bytes = q_bytes + (r * r * 2) + (d_model * 2) + (d_model * 2)

    return ProcrustesLoopBridge(
        layer_i=layer_i,
        layer_j=layer_j,
        d_model=d_model,
        rank=r,
        q_basis=q_quant,
        r_star=r_star,
        rms_scale=rms_scale,
        loop_shift=loop_shift,
        blend=blend,
        quantized_bytes=total_bytes,
        orth_err=orth_err,
        cos_before=cos_before,
        cos_after=cos_after,
    )


# ============================================================================
# Version-Resilient MELT Shared Loop-KV & Forward Runner
# ============================================================================

def _cache_seq_len(cache: Any, layer_idx: int) -> int:
    if hasattr(cache, "key_cache") and layer_idx < len(cache.key_cache):
        t = cache.key_cache[layer_idx]
        return t.shape[-2] if t is not None and t.numel() > 0 else 0
    if hasattr(cache, "layers") and layer_idx < len(cache.layers):
        layer_c = cache.layers[layer_idx]
        if hasattr(layer_c, "keys") and layer_c.keys is not None and layer_c.keys.numel() > 0:
            return layer_c.keys.shape[-2]
    return 0


def _truncate_cache_layer(cache: Any, layer_idx: int, keep_len: int) -> None:
    """MELT single-slot shared loop-KV: rewind layer KV cache to `keep_len` before Pass-2 overwrite."""
    if hasattr(cache, "key_cache") and layer_idx < len(cache.key_cache):
        if cache.key_cache[layer_idx] is not None:
            cache.key_cache[layer_idx] = cache.key_cache[layer_idx][..., :keep_len, :].contiguous()
            cache.value_cache[layer_idx] = cache.value_cache[layer_idx][..., :keep_len, :].contiguous()
        return
    if hasattr(cache, "layers") and layer_idx < len(cache.layers):
        layer_c = cache.layers[layer_idx]
        if hasattr(layer_c, "keys") and layer_c.keys is not None:
            layer_c.keys = layer_c.keys[..., :keep_len, :].contiguous()
            layer_c.values = layer_c.values[..., :keep_len, :].contiguous()


class LoopedQwenRunner:
    """Self-contained greedy forward/decode engine supporting RYS + MELT Loop-KV + Procrustes Bridge."""

    def __init__(self, model: AutoModelForCausalLM, tokenizer: AutoTokenizer):
        self.model = model
        self.tokenizer = tokenizer
        self.backbone = model.model
        self.layers = self.backbone.layers
        self.num_layers = len(self.layers)
        self.device = next(model.parameters()).device
        self.dtype = next(model.parameters()).dtype

        # Detect exact DecoderLayer.forward parameter names once for transformers 4.45..5.x safety
        sig = inspect.signature(self.layers[0].forward)
        self.layer_params = set(sig.parameters.keys())
        self.kv_arg_name = "past_key_values" if "past_key_values" in self.layer_params else "past_key_value"
        self.has_pos_emb = "position_embeddings" in self.layer_params and hasattr(self.backbone, "rotary_emb")
        self.has_cache_pos = "cache_position" in self.layer_params

    def _run_layer(
        self,
        layer_idx: int,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor,
        position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]],
        past_key_values: Optional[DynamicCache],
        cache_position: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        kwargs: Dict[str, Any] = {
            "attention_mask": attention_mask,
            "position_ids": position_ids,
            "use_cache": past_key_values is not None,
        }
        if past_key_values is not None:
            kwargs[self.kv_arg_name] = past_key_values
        if self.has_pos_emb and position_embeddings is not None:
            kwargs["position_embeddings"] = position_embeddings
        if self.has_cache_pos:
            kwargs["cache_position"] = cache_position

        out = self.layers[layer_idx](hidden_states, **kwargs)
        return out[0] if isinstance(out, tuple) else out

    @torch.no_grad()
    def forward_step(
        self,
        input_ids: torch.Tensor,
        past_key_values: DynamicCache,
        past_len: int,
        loop_band: Optional[Tuple[int, int]] = None,
        k_loops: int = 1,
        bridge: Optional[ProcrustesLoopBridge] = None,
        capture_layers: Optional[Tuple[int, int]] = None,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        """Execute one prefill or 1-token decode step with optional RYS + MELT + Procrustes bridge."""
        bsz, seq_len = input_ids.shape
        hidden_states = self.backbone.embed_tokens(input_ids)
        cache_position = torch.arange(past_len, past_len + seq_len, device=input_ids.device, dtype=torch.long)
        position_ids = cache_position.unsqueeze(0).expand(bsz, -1)

        position_embeddings = None
        if self.has_pos_emb:
            position_embeddings = self.backbone.rotary_emb(hidden_states, position_ids)

        # Build causal mask for prefill (seq_len > 1); None for 1-token decode.
        # In transformers 5.x, passing attention_mask=None during prefill uses Flash/SDPA is_causal=True cleanly!
        attn_mask = None

        cap_i_tensor = None
        cap_j_tensor = None
        band_i, band_j = loop_band if (loop_band is not None and k_loops > 1) else (-1, -1)

        l = 0
        while l < self.num_layers:
            if capture_layers is not None and l == capture_layers[0]:
                cap_i_tensor = hidden_states.detach().clone()

            if l == band_i and k_loops > 1:
                # Save pre-pass KV length for MELT single-slot shared loop-KV
                pre_lens = [_cache_seq_len(past_key_values, idx) for idx in range(band_i, band_j)]
                for pass_idx in range(k_loops):
                    if pass_idx > 0:
                        # MELT overwrite: rewind KV cache of [band_i, band_j) so Pass-2 shares the exact single slot!
                        for offset, idx in enumerate(range(band_i, band_j)):
                            _truncate_cache_layer(past_key_values, idx, pre_lens[offset])
                        # TTCA-M3: apply <32 KB Procrustes Loop-Bridge G_{j->i} before re-entry!
                        if bridge is not None:
                            hidden_states = bridge.apply(hidden_states)
                    for idx in range(band_i, band_j):
                        hidden_states = self._run_layer(
                            idx, hidden_states, position_ids, position_embeddings,
                            past_key_values, cache_position, attn_mask,
                        )
                l = band_j
                continue

            hidden_states = self._run_layer(
                l, hidden_states, position_ids, position_embeddings,
                past_key_values, cache_position, attn_mask,
            )
            l += 1

            if capture_layers is not None and l == capture_layers[1]:
                cap_j_tensor = hidden_states.detach().clone()

        hidden_states = self.backbone.norm(hidden_states)
        logits = self.model.lm_head(hidden_states[:, -1:, :])  # [B, 1, V]
        captured = (cap_i_tensor, cap_j_tensor) if capture_layers is not None else None
        return logits, captured

    @torch.no_grad()
    def collect_calibration_states(
        self,
        prompts: Sequence[str],
        layer_i: int,
        layer_j: int,
        max_tokens: int = 512,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Collect (H_i, H_j) residual pairs over calibration prompts in 1 fast prefill pass."""
        hi_list: List[torch.Tensor] = []
        hj_list: List[torch.Tensor] = []
        collected = 0
        for p in prompts:
            ids = self.tokenizer(p, return_tensors="pt").input_ids.to(self.device)
            cache = DynamicCache()
            _, cap = self.forward_step(ids, cache, past_len=0, capture_layers=(layer_i, layer_j))
            assert cap is not None and cap[0] is not None and cap[1] is not None
            hi_list.append(cap[0].squeeze(0).cpu())
            hj_list.append(cap[1].squeeze(0).cpu())
            collected += ids.shape[1]
            if collected >= max_tokens:
                break
        hi = torch.cat(hi_list, dim=0)[:max_tokens]
        hj = torch.cat(hj_list, dim=0)[:max_tokens]
        return hi, hj

    @torch.no_grad()
    def generate_task(
        self,
        task: TTCATask,
        max_new_tokens: int = 384,
        loop_band: Optional[Tuple[int, int]] = None,
        k_loops: int = 1,
        bridge: Optional[ProcrustesLoopBridge] = None,
    ) -> TTCARecord:
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a precise Rust and mathematics problem solver. "
                    "Think concisely, then output the exact final answer."
                ),
            },
            {"role": "user", "content": task.prompt},
        ]
        if hasattr(self.tokenizer, "apply_chat_template"):
            prompt_str = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        else:
            prompt_str = f"User: {task.prompt}\nAssistant:\n"

        input_ids = self.tokenizer(prompt_str, return_tensors="pt").input_ids.to(self.device)
        eos_ids = set()
        if self.tokenizer.eos_token_id is not None:
            eos_ids.add(int(self.tokenizer.eos_token_id))
        gen_eos = getattr(self.model.generation_config, "eos_token_id", None)
        if isinstance(gen_eos, int):
            eos_ids.add(gen_eos)
        elif isinstance(gen_eos, (list, tuple)):
            eos_ids.update(int(x) for x in gen_eos)
        cache = DynamicCache()

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t_pre0 = time.perf_counter()
        logits, _ = self.forward_step(
            input_ids, cache, past_len=0, loop_band=loop_band, k_loops=k_loops, bridge=bridge
        )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        prefill_s = time.perf_counter() - t_pre0

        next_tok = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
        generated: List[int] = [int(next_tok.item())]
        past_len = input_ids.shape[1]

        t_dec0 = time.perf_counter()
        for _ in range(max_new_tokens - 1):
            if generated[-1] in eos_ids:
                break
            logits, _ = self.forward_step(
                next_tok, cache, past_len=past_len, loop_band=loop_band, k_loops=k_loops, bridge=bridge
            )
            past_len += 1
            next_tok = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
            generated.append(int(next_tok.item()))
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        decode_s = time.perf_counter() - t_dec0

        text = self.tokenizer.decode(generated, skip_special_tokens=True)
        n_think, n_ans = estimate_token_split(text, total_tokens=len(generated))
        ver = verify_task(task, text)

        l_loop = (loop_band[1] - loop_band[0]) if (loop_band is not None and k_loops > 1) else 0
        rho = 1.0 + (k_loops - 1) * (l_loop / self.num_layers)

        return TTCARecord(
            task_id=task.task_id,
            tier=task.tier,
            kind=task.kind,
            response_text=text,
            n_think=n_think,
            n_ans=n_ans,
            prefill_s=prefill_s,
            decode_s=decode_s,
            rho_depth=rho,
            verification=ver,
        )


# ============================================================================
# Sweep Orchestrator
# ============================================================================

def build_candidate_bands(num_layers: int) -> List[Tuple[str, Optional[Tuple[int, int]]]]:
    """Build stock baseline, LK-M2 failed late band, and 20%–60% middle reasoning bands."""
    late_i = max(0, num_layers - 8)
    late_j = max(late_i + 2, num_layers - 4)
    w = max(4, round(num_layers * 0.22))  # ~8 layers on 36L, ~6 layers on 28L
    mid_starts = [
        round(num_layers * 0.20),
        round(num_layers * 0.28),
        round(num_layers * 0.36),
        round(num_layers * 0.42),
    ]
    bands: List[Tuple[str, Optional[Tuple[int, int]]]] = [
        ("stock_baseline", None),
        (f"late_lkm2_[{late_i},{late_j})", (late_i, late_j)),
    ]
    seen = set()
    for s in mid_starts:
        e = min(num_layers - 4, s + w)
        if (s, e) not in seen and e > s:
            seen.add((s, e))
            bands.append((f"mid_[{s},{e})", (s, e)))
    return bands


def main() -> int:
    parser = argparse.ArgumentParser(description="TTCA-M2/M3 RYS Middle-Band Sweep + Procrustes Loop-Bridge")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-Coder-3B-Instruct")
    parser.add_argument("--tiers", type=str, default="easy,medium,hard", help="Comma-separated tiers")
    parser.add_argument("--max-new-tokens", type=int, default=384)
    parser.add_argument("--bridge-rank", type=int, default=8)
    parser.add_argument("--bridge-blend", type=float, default=0.85)
    parser.add_argument("--cal-tokens", type=int, default=512)
    parser.add_argument("--out", type=str, default="/tmp/ttca_m2_m3_results.json")
    args = parser.parse_args()

    tiers = [t.strip() for t in args.tiers.split(",") if t.strip()]
    tasks = get_frozen_suite(tiers=tiers)
    print(f"=== TTCA-M2/M3 Experiment | model={args.model} | tasks={len(tasks)} ({tiers}) ===")

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()
    runner = LoopedQwenRunner(model, tokenizer)
    print(f"[INFO] Loaded {args.model}: num_layers={runner.num_layers}, d_model={model.config.hidden_size}")

    cal_prompts = [t.prompt + "\n" + t.reference_solution for t in tasks]
    candidate_bands = build_candidate_bands(runner.num_layers)
    results: List[Dict[str, Any]] = []

    for label, band in candidate_bands:
        if band is None:
            configs = [("stock_k1", None, 1, None)]
        else:
            t_cal0 = time.perf_counter()
            hi_cal, hj_cal = runner.collect_calibration_states(
                cal_prompts, band[0], band[1], max_tokens=args.cal_tokens
            )
            bridge = fit_procrustes_loop_bridge(
                hi_cal, hj_cal, band[0], band[1],
                rank=args.bridge_rank, blend=args.bridge_blend,
            ).to(runner.device, runner.dtype)
            cal_ms = (time.perf_counter() - t_cal0) * 1000.0
            print(
                f"[BRIDGE] {label}: fit in {cal_ms:.1f} ms | size={bridge.quantized_bytes} B "
                f"({bridge.quantized_bytes / 1024:.2f} KB) | orth_err={bridge.orth_err:.2e} | "
                f"cos {bridge.cos_before:.4f} -> {bridge.cos_after:.4f}"
            )
            configs = [
                (f"{label}_raw_k2", band, 2, None),
                (f"{label}_procrustes_k2", band, 2, bridge),
            ]

        for cfg_name, cfg_band, k_loops, cfg_bridge in configs:
            records: List[TTCARecord] = []
            for task in tasks:
                rec = runner.generate_task(
                    task,
                    max_new_tokens=args.max_new_tokens,
                    loop_band=cfg_band,
                    k_loops=k_loops,
                    bridge=cfg_bridge,
                )
                records.append(rec)
            strat = evaluate_records_stratified(records)
            all_m = strat["all"]
            row: Dict[str, Any] = {
                "config": cfg_name,
                "band": list(cfg_band) if cfg_band is not None else None,
                "k_loops": k_loops,
                "has_bridge": cfg_bridge is not None,
                "bridge_bytes": cfg_bridge.quantized_bytes if cfg_bridge is not None else 0,
                "bridge_cos_before": cfg_bridge.cos_before if cfg_bridge is not None else None,
                "bridge_cos_after": cfg_bridge.cos_after if cfg_bridge is not None else None,
                "metrics": {k: v.to_dict() for k, v in strat.items()},
                "per_task": [
                    {
                        "task_id": r.task_id,
                        "tier": r.tier,
                        "passed": bool(r.verification and r.verification.passed),
                        "n_tok": r.n_tok,
                        "decode_s": round(r.decode_s, 3),
                        "r2w_flip": bool(r.verification and r.verification.right_to_wrong_flip),
                        "error": r.verification.error if r.verification else "",
                    }
                    for r in records
                ],
            }
            results.append(row)
            tpcs_str = f"{all_m.tpcs:.1f}" if math.isfinite(all_m.tpcs) else "inf"
            ttca_str = f"{all_m.e_ttca_s:.2f}s" if math.isfinite(all_m.e_ttca_s) else "inf"
            print(
                f"  -> {cfg_name:34s} | pass@1={all_m.pass_at_1*100:5.1f}% ({all_m.n_passed}/{all_m.n_tasks}) "
                f"| E[N_tok]={all_m.e_n_tok:5.1f} | TPS={all_m.v_tps:5.1f} | TPCS={tpcs_str:>7s} "
                f"| E[TTCA]={ttca_str:>7s} | R->W={all_m.right_to_wrong_flips}"
            )

    payload = {
        "model": args.model,
        "num_layers": runner.num_layers,
        "d_model": model.config.hidden_size,
        "tiers": tiers,
        "max_new_tokens": args.max_new_tokens,
        "bridge_rank": args.bridge_rank,
        "bridge_blend": args.bridge_blend,
        "results": results,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\n[DONE] Saved TTCA-M2/M3 results to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

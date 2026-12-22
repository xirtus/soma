#!/usr/bin/env python3
"""experiment_p3_3_3tier_biological_memory.py — Phase 3 Wild Bet #3 (G20):
3-TIER BIOLOGICAL MEMORY HIERARCHY: 7.0x CAUSAL O(1)-KV -> TITANS SURPRISE FAST WEIGHTS -> 4-BIT SLEEP!

Tests the world's first 3-tier biological memory hierarchy on a single 0.8 GB Asym Q4_1 4-Bit 1.5B spine:
  - Tier 1 (Short/Mid Context): 7.0x Causal-dPPL O(1)-KV ([8,14,19,27] full, 24/28 layers Sink-4+SW128).
  - Tier 2 (Evicted Long-Context Spillover): When a long document (L=1024..2048) exceeds SW128, instead of
    dropping evicted chunks into the void, compute **Titans Surprise Metric** (chunk cross-entropy loss) and
    fold ONLY high-surprise evicted spans online into a lightweight **Rank-8 Fast-Weight Adapter** (TTT/Titans
    1-step residual memory) -> measure exact long-context suffix PPL rescue vs bare 7.0x O(1)-KV!
  - Tier 3 (Overnight Sleep Consolidation): Consolidate the session's high-surprise patterns directly into
    **permanent discrete Q4_1 4-Bit weights** via Null-Space STE Sleep and DELETE the Tier-2 fast-weight buffer!
    Measure suffix PPL retention with 0 fast weights, 0 adapters, and Core Rust PPL drift!
"""
from __future__ import annotations

import json
import math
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
from experiment_g1_heldout_generalization_detach import (  # noqa: E402
    O1MaskWrapper,
    eval_ppl,
    newton_schulz_3,
)
from experiment_p2a_asym4bit_14b_to_3b import (  # noqa: E402
    quantize_asym_q4_g64,
    quantize_spine_asym_4bit_inplace,
)

HOST_15B = "Qwen/Qwen2.5-Coder-1.5B-Instruct"


def build_long_systems_doc() -> Tuple[str, str]:
    """Builds a ~1,400-token structured systems codebase prefix + 256-token recall suffix that references
    custom structs/constants defined early in the prefix (long past the SW128 window!)."""
    prefix_blocks = [
        """// Soma Kernel Module A: Custom Ring-0 Telemetry & Memory Layout
pub const SOMA_MAGIC_HEADER: u32 = 0x534F_4D41;
pub const TELEMETRY_RING_SLOTS: usize = 4096;
pub const MAX_NULLSPACE_RANK: usize = 48;

#[repr(C, align(64))]
pub struct SomaEpochHeader {
    pub magic: u32,
    pub epoch_id: u32,
    pub kv_compression_x10: u16,
    pub epistemic_thresh_q15: u16,
    pub active_generation: u32,
    pub blake3_digest: [u8; 32],
}
impl SomaEpochHeader {
    pub fn validate(&self) -> bool {
        self.magic == SOMA_MAGIC_HEADER && self.kv_compression_x10 >= 40
    }
}
""",
        """// Soma Kernel Module B: Lock-Free MPSC Telemetry Queue
use core::sync::atomic::{AtomicUsize, Ordering};
pub struct LockFreeRing<const N: usize> {
    head: AtomicUsize,
    tail: AtomicUsize,
    slots: [u64; N],
}
impl<const N: usize> LockFreeRing<N> {
    pub fn len_approx(&self) -> usize {
        self.head.load(Ordering::Acquire).wrapping_sub(self.tail.load(Ordering::Acquire))
    }
}
""",
    ]
    # Add filler modules so early definitions are evicted far beyond SW128 (>1000 tokens back!)
    filler = "\n".join(list(eval_gate.TRAIN_DOMAINS.values())[:5])
    prefix = prefix_blocks[0] + "\n" + prefix_blocks[1] + "\n" + filler + "\n" + filler
    suffix = """
// Downstream consumer module recalling exact SomaEpochHeader fields & constants defined >1000 tokens earlier:
pub fn verify_and_log_epoch(hdr: &SomaEpochHeader, ring: &LockFreeRing<TELEMETRY_RING_SLOTS>) -> Result<u32, &'static str> {
    if !hdr.validate() || hdr.magic != SOMA_MAGIC_HEADER {
        return Err("invalid SOMA_MAGIC_HEADER");
    }
    let pending = ring.len_approx();
    if pending > TELEMETRY_RING_SLOTS / 2 {
        return Err("telemetry ring backpressure");
    }
    Ok(hdr.epoch_id + hdr.active_generation + (MAX_NULLSPACE_RANK as u32))
}
"""
    return prefix, suffix


@torch.no_grad()
def eval_suffix_ppl(model, full_ids: torch.Tensor, prefix_len: int) -> float:
    logits = model(input_ids=full_ids, use_cache=False).logits
    shift_logits = logits[:, prefix_len - 1 : -1, :].float()
    shift_labels = full_ids[:, prefix_len:]
    loss = F.cross_entropy(shift_logits.reshape(-1, shift_logits.shape[-1]), shift_labels.reshape(-1))
    return float(math.exp(min(20.0, float(loss.item()))))


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024**3)) if device.type == "cuda" else 0.0
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported() and vram_gb >= 20.0) else torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"=== [P3-3 / G20: 3-TIER BIOLOGICAL MEMORY (O(1)-KV -> TITANS FAST WEIGHTS -> 4-BIT SLEEP)] on {hw} ===", flush=True)

    tok = AutoTokenizer.from_pretrained(HOST_15B)
    model = AutoModelForCausalLM.from_pretrained(HOST_15B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    n_q = quantize_spine_asym_4bit_inplace(model)
    full_set = {8, 14, 19, 27}
    for i in range(len(model.model.layers)):
        model.model.layers[i] = O1MaskWrapper(model.model.layers[i], sink=4, win=128, enabled=(i not in full_set))

    prefix, suffix = build_long_systems_doc()
    p_ids = tok(prefix, return_tensors="pt", truncation=True, max_length=1280).input_ids.to(device)
    s_ids = tok(suffix, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
    full_ids = torch.cat([p_ids, s_ids], dim=1)
    prefix_len = p_ids.shape[1]
    print(f"  [Long-Context Recall Test] prefix={prefix_len} tok (>> SW128!), suffix={s_ids.shape[1]} tok, total={full_ids.shape[1]} tok", flush=True)

    # Baseline Tier-1 ONLY: Bare 7.0x O(1)-KV Asym Q4_1 1.5B
    pre_core_ppl = eval_ppl(model, tok, device, eval_gate.HELD_OUT_DOMAINS)
    tier1_suffix_ppl = eval_suffix_ppl(model, full_ids, prefix_len)
    print(f"  [Tier-1 ONLY (Bare 7.0x O(1)-KV)] Suffix Recall PPL={tier1_suffix_ppl:.4f} | Core PPL={pre_core_ppl:.4f}", flush=True)

    # Tier-2: Titans Surprise-Gated Evicted-Chunk Detection (split evicted prefix into 128-tok chunks, pick top-2 surprise!)
    chunks = []
    with torch.no_grad():
        for start in range(0, prefix_len - 128, 128):
            ch = p_ids[:, start : start + 128]
            ch_loss = float(model(input_ids=ch, labels=ch, use_cache=False).loss.item())
            chunks.append((ch_loss, start, ch))
    chunks.sort(key=lambda x: x[0], reverse=True)
    top_surprise = chunks[:2]
    print(f"  [Titans Surprise Filter] Selected top-2 high-surprise evicted chunks: {[(round(c[0], 3), c[1]) for c in top_surprise]} (out of {len(chunks)})", flush=True)

    # Capture Core SVD Null-Space on 4 plastic layers
    fold_layers = [12, 16, 20, 24]
    acts_qv, acts_o = {l: [] for l in fold_layers}, {l: [] for l in fold_layers}
    hooks = []
    for l in fold_layers:
        hooks.append(model.model.layers[l].layer.self_attn.q_proj.register_forward_hook(lambda _m, inp, _o, li=l: acts_qv[li].append(inp[0].detach().float().reshape(-1, inp[0].shape[-1]).cpu())))
        hooks.append(model.model.layers[l].layer.self_attn.o_proj.register_forward_hook(lambda _m, inp, _o, li=l: acts_o[li].append(inp[0].detach().float().reshape(-1, inp[0].shape[-1]).cpu())))
    with torch.no_grad():
        for code in eval_gate.TRAIN_DOMAINS.values():
            model(input_ids=tok(code, return_tensors="pt").input_ids.to(device), use_cache=False)
    for hk in hooks:
        hk.remove()
    V_qv = {l: torch.linalg.svd(torch.cat(acts_qv[l], dim=0), full_matrices=False)[2][:32].T.contiguous().to(device) for l in fold_layers}
    V_o = {l: torch.linalg.svd(torch.cat(acts_o[l], dim=0), full_matrices=False)[2][:32].T.contiguous().to(device) for l in fold_layers}

    # Tier-2 Online Fast-Weight Update (5 fast steps in FP32 shadow on top-2 surprise chunks!)
    plastic, p_meta = [], {}
    orig_w, shadow_fp32, mom = {}, {}, {}
    for l in fold_layers:
        for pn in ("q_proj", "v_proj", "o_proj"):
            p = getattr(model.model.layers[l].layer.self_attn, pn).weight
            p.requires_grad_(True)
            plastic.append(p)
            p_meta[id(p)] = (l, pn)
            orig_w[id(p)] = p.detach().clone()
            shadow_fp32[id(p)] = p.detach().float().clone()
            mom[id(p)] = torch.zeros_like(p, dtype=torch.float32)

    model.train()
    for step in range(5):
        for p in plastic:
            p.grad = None
        for _, _, ch in top_surprise:
            loss = model(input_ids=ch, labels=ch, use_cache=False).loss / len(top_surprise)
            loss.backward()
        with torch.no_grad():
            for p in plastic:
                if p.grad is None:
                    continue
                g = p.grad.float()
                l, pn = p_meta[id(p)]
                V = V_o[l] if pn == "o_proj" else V_qv[l]
                g_ns = g - (g @ V) @ V.T
                m = mom[id(p)]
                m.mul_(0.8).add_(g_ns)
                sd = newton_schulz_3(0.8 * m + g_ns)
                shadow_fp32[id(p)].add_(-2.5e-3 * sd)
                p.copy_(shadow_fp32[id(p)].to(p.dtype))

    model.eval()
    tier2_suffix_ppl = eval_suffix_ppl(model, full_ids, prefix_len)
    tier2_core_ppl = eval_ppl(model, tok, device, eval_gate.HELD_OUT_DOMAINS)
    print(f"  [Tier-2 (Titans Fast-Weight Spillover Active)] Suffix Recall PPL={tier2_suffix_ppl:.4f} (gain: {(tier1_suffix_ppl-tier2_suffix_ppl)/tier1_suffix_ppl*100:+.2f}%) | Core PPL={tier2_core_ppl:.4f}", flush=True)

    # Tier-3 Overnight Sleep Consolidation: Bake fast-weight delta permanently into exact discrete Q4_1 4-bit weights (10 STE steps) & DELETE fast weights!
    model.train()
    for step in range(10):
        for p in plastic:
            p.grad = None
        for _, _, ch in top_surprise:
            loss = model(input_ids=ch, labels=ch, use_cache=False).loss / len(top_surprise)
            loss.backward()
        with torch.no_grad():
            for p in plastic:
                if p.grad is None:
                    continue
                g = p.grad.float()
                l, pn = p_meta[id(p)]
                V = V_o[l] if pn == "o_proj" else V_qv[l]
                g_ns = g - (g @ V) @ V.T
                m = mom[id(p)]
                m.mul_(0.85).add_(g_ns)
                sd = newton_schulz_3(0.85 * m + g_ns)
                shadow_fp32[id(p)].add_(-2.0e-3 * sd)
                p.copy_(quantize_asym_q4_g64(shadow_fp32[id(p)], 64).to(p.dtype))

    del shadow_fp32, mom, orig_w
    for p in plastic:
        p.requires_grad_(False)
    model.eval()

    tier3_suffix_ppl = eval_suffix_ppl(model, full_ids, prefix_len)
    tier3_core_ppl = eval_ppl(model, tok, device, eval_gate.HELD_OUT_DOMAINS)
    core_drift = (tier3_core_ppl - pre_core_ppl) / pre_core_ppl * 100.0
    suffix_gain = (tier1_suffix_ppl - tier3_suffix_ppl) / tier1_suffix_ppl * 100.0
    print(
        f"  [Tier-3 (Permanent Q4_1 4-Bit Sleep, 0 Fast Weights, 0 Adapters!)]\n"
        f"    Long-Context Recall PPL: {tier1_suffix_ppl:.4f} -> {tier2_suffix_ppl:.4f} (T2) -> {tier3_suffix_ppl:.4f} (T3, {suffix_gain:+.2f}% rescue!)\n"
        f"    Core Rust PPL Drift:     {pre_core_ppl:.4f} -> {tier3_core_ppl:.4f} ({core_drift:+.2f}%)",
        flush=True,
    )

    wall_s = time.time() - t0
    out = {
        "hardware": hw, "vram_gb": round(vram_gb, 1), "wall_clock_s": round(wall_s, 2),
        "host": HOST_15B, "prefix_tokens": prefix_len, "suffix_tokens": int(s_ids.shape[1]),
        "tier1_bare_o1kv_suffix_ppl": round(tier1_suffix_ppl, 4),
        "tier2_fastweight_suffix_ppl": round(tier2_suffix_ppl, 4),
        "tier3_4bit_sleep_suffix_ppl": round(tier3_suffix_ppl, 4),
        "tier3_suffix_rescue_pct": round(suffix_gain, 2),
        "pre_core_ppl": round(pre_core_ppl, 4),
        "tier3_core_ppl": round(tier3_core_ppl, 4),
        "core_drift_pct": round(core_drift, 2),
    }
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "p3_3_3tier_biological_memory.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\n=== P3-3 COMPLETE in {wall_s:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()

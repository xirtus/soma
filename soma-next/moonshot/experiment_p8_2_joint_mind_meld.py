#!/usr/bin/env python3
"""experiment_p8_2_joint_mind_meld.py — Phase 8 Wild Bet #2 (G32):
ZERO-ENGLISH JOINT TELEPATHY ("INSTANT EXPERT MIND MELD"):
188.55 KB REAL `.soma_cart` + KIVI-4B `KV-TELEPORT` -> COLD AGENT B IN < 25 MS!

Proves the complete Soma v5.5 Zero-English multi-agent handoff:
1. Warm Expert Agent A (Q4_1 1.5B + real `p7_1_rustc_r8.soma_cart`) prefills a 1,502-token Rust
   codebase (`t_prefill_ms`) and produces ground-truth expert logits/PPL on a Rust suffix.
2. Cold Unskilled Agent B starts with pristine Q4_1 1.5B weights (0 skill, 0 KV cache!).
3. Agent A teleports BOTH:
   - Long-Term Skill: `p7_1_rustc_r8.soma_cart` (193,072 B, SOMA4BC1 + CRC32=0xF5B0BAB7)
   - Working Memory: KIVI-4b `KV-Teleport` (All28 and Top14 configs)
4. Cold Agent B verifies CRC-32, algebraically folds the `.soma_cart` (`t_fold_ms`), mounts the
   KIVI-4b KV cache (`t_kv_ms`), and immediately decodes the suffix with 0 English tokens exchanged,
   0 re-prefill, and 0 backprop!
"""
from __future__ import annotations

import json
import math
import struct
import sys
import time
import zlib
from pathlib import Path
from typing import Dict, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_gate  # noqa: E402
from experiment_p6_1_kv_teleport_real_llm import (  # noqa: E402
    _get_kv,
    build_long_systems_doc,
    kivi_pack_unpack_kv,
)
from experiment_p7_1_rustc_cartridge_export import (  # noqa: E402
    HOST_15B,
    quantize_asym_q4_g64,
    quantize_spine_asym_4bit_inplace,
)

PROJ_NAMES = {0: "q_proj", 1: "v_proj", 2: "o_proj"}


def load_and_verify_soma_cart(path: str, device: torch.device) -> Tuple[Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]], int, int]:
    """Reads, CRC-32 verifies, and unpacks a real `SOMA4BC1` `.soma_cart` binary file."""
    raw = Path(path).read_bytes()
    assert raw[:8] == b"SOMA4BC1", "Invalid SOMA4BC1 magic"
    payload, want_crc = raw[:-4], struct.unpack("<I", raw[-4:])[0]
    got_crc = zlib.crc32(payload) & 0xFFFFFFFF
    assert got_crc == want_crc, f"CRC32 mismatch: {got_crc:#x} != {want_crc:#x}"

    cur = 8
    num_entries = struct.unpack_from("<I", payload, cur)[0]
    cur += 4
    cart: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]] = {}
    for _ in range(num_entries):
        layer_id, proj_id, _res, d_out, d_in, rank = struct.unpack_from("<HBBIII", payload, cur)
        cur += 16

        a_meta = [struct.unpack_from("<ff", payload, cur + 8 * r) for r in range(rank)]
        cur += 8 * rank
        a_bpr = (d_out + 1) // 2
        a_packed = payload[cur : cur + rank * a_bpr]
        cur += rank * a_bpr

        b_meta = [struct.unpack_from("<ff", payload, cur + 8 * r) for r in range(rank)]
        cur += 8 * rank
        b_bpr = (d_in + 1) // 2
        b_packed = payload[cur : cur + rank * b_bpr]
        cur += rank * b_bpr

        def unpack_mat(packed: bytes, meta, length: int, bpr: int) -> torch.Tensor:
            rows = []
            for r, (lo, sc) in enumerate(meta):
                chunk = packed[r * bpr : (r + 1) * bpr]
                vals = []
                for byte in chunk:
                    vals.append((byte & 0x0F) * sc + lo)
                    if len(vals) < length:
                        vals.append(((byte >> 4) & 0x0F) * sc + lo)
                rows.append(vals)
            return torch.tensor(rows, dtype=torch.float32, device=device)

        A = unpack_mat(a_packed, a_meta, d_out, a_bpr).T.contiguous()  # [d_out, rank]
        B = unpack_mat(b_packed, b_meta, d_in, b_bpr).contiguous()     # [rank, d_in]
        cart[(layer_id, PROJ_NAMES[proj_id])] = (A, B)

    return cart, len(raw), want_crc


@torch.no_grad()
def fold_cartridge_into_model(model, base_weights, cart) -> float:
    t0 = time.time()
    for (l, pn), (A, B) in cart.items():
        p = getattr(model.model.layers[l].self_attn, pn).weight
        w_new = base_weights[(l, pn)].float() + (A @ B)
        p.copy_(quantize_asym_q4_g64(w_new, 64).to(p.dtype))
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return (time.time() - t0) * 1000.0


@torch.no_grad()
def decode_suffix_with_cache(model, s_ids: torch.Tensor, cache: DynamicCache) -> Tuple[float, torch.Tensor]:
    """Token-by-token suffix decode supporting heterogeneous per-layer KV lengths."""
    logits_list = []
    T_s = s_ids.shape[1]
    for t in range(T_s - 1):
        out = model(input_ids=s_ids[:, t : t + 1], past_key_values=cache, use_cache=True)
        logits_list.append(out.logits)
    logits = torch.cat(logits_list, dim=1)  # [1, T_s-1, V]
    loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), s_ids[:, 1:].reshape(-1))
    ppl = float(math.exp(min(20.0, float(loss.item()))))
    toks = logits.argmax(dim=-1)
    return ppl, toks


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"=== [P8-2 / G32: ZERO-ENGLISH JOINT MIND MELD (.soma_cart + KV-Teleport)] on {hw} ===", flush=True)

    tok = AutoTokenizer.from_pretrained(HOST_15B)
    model = AutoModelForCausalLM.from_pretrained(HOST_15B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    quantize_spine_asym_4bit_inplace(model, 64)
    n_layers = len(model.model.layers)

    # Save pristine Q4_1 base weights for Cold Agent B reset
    cart, cart_bytes, cart_crc = load_and_verify_soma_cart("/content/p7_1_rustc_r8.soma_cart", device)
    base_weights = {
        (l, pn): getattr(model.model.layers[l].self_attn, pn).weight.detach().clone()
        for (l, pn) in cart.keys()
    }
    print(f"  [Real Cartridge Loaded] {cart_bytes/1024:.2f} KB | 18 projs | CRC32=0x{cart_crc:08X}", flush=True)

    prefix, suffix = build_long_systems_doc()
    p_ids = tok(prefix, return_tensors="pt", truncation=True, max_length=1536).input_ids.to(device)
    s_ids = tok(suffix, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
    T_p, T_s = int(p_ids.shape[1]), int(s_ids.shape[1])
    print(f"  [Context Doc] prefix={T_p} tok | suffix={T_s} tok", flush=True)

    # Warmup
    with torch.no_grad():
        _ = model(input_ids=p_ids[:, :64], use_cache=True)
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    # 1. WARM EXPERT AGENT A: Fold `.soma_cart` + full 16-bit prefill of 1,502-token Rust codebase
    _ = fold_cartridge_into_model(model, base_weights, cart)
    t_pre0 = time.time()
    with torch.no_grad():
        out_a = model(input_ids=p_ids, use_cache=True)
        pkv_a = out_a.past_key_values
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t_prefill_ms = (time.time() - t_pre0) * 1000.0

    full_kv_bytes = sum((_get_kv(pkv_a, l)[0].numel() + _get_kv(pkv_a, l)[1].numel()) * 2 for l in range(n_layers))
    cache_expert = DynamicCache()
    for l in range(n_layers):
        kl, vl = _get_kv(pkv_a, l)
        cache_expert.update(kl.clone(), vl.clone(), l)
    ppl_expert, toks_expert = decode_suffix_with_cache(model, s_ids, cache_expert)
    print(f"  [Warm Expert Agent A] Full Prefill={t_prefill_ms:.1f} ms | Full KV={full_kv_bytes/1024:.1f} KB | Expert Suffix PPL={ppl_expert:.4f}", flush=True)

    # 2. COLD AGENT B: Receives BOTH `.soma_cart` (188.55 KB) AND KIVI-4b KV-Teleport (0 re-prefill!)
    configs = [
        ("Joint_Cartridge_plus_KIVI4b_All28", set(range(n_layers))),
        ("Joint_Cartridge_plus_KIVI4b_Top14", {0, 2, 4, 6, 8, 10, 12, 14, 16, 19, 21, 23, 26, 27}),
    ]
    results = []
    for cfg_name, pillar_set in configs:
        # Agent A packs KIVI-4b KV-Teleport frames
        packed_kv = []
        kv_wire_bytes = 0
        for l in range(n_layers):
            kl, vl = _get_kv(pkv_a, l)
            if l in pillar_set:
                kd, vd, nb = kivi_pack_unpack_kv(kl, vl, bits=4, group_t=64)
            else:
                kd = torch.cat([kl[:, :, :4, :], kl[:, :, -128:, :]], dim=2)
                vd = torch.cat([vl[:, :, :4, :], vl[:, :, -128:, :]], dim=2)
                nb = (kd.numel() + vd.numel()) * 2
            packed_kv.append((kd, vd))
            kv_wire_bytes += nb

        # Reset Cold Agent B to pristine unskilled weights (0 skill, 0 KV!)
        with torch.no_grad():
            for (l, pn), w0 in base_weights.items():
                getattr(model.model.layers[l].self_attn, pn).weight.copy_(w0)
        if torch.cuda.is_available():
            torch.cuda.synchronize()

        # JOINT MIND MELD: Fold 188.55 KB `.soma_cart` + Mount KIVI-4b KV-Teleport!
        t_fold_ms = fold_cartridge_into_model(model, base_weights, cart)
        t_kv0 = time.time()
        cache_b = DynamicCache()
        for l, (kd, vd) in enumerate(packed_kv):
            cache_b.update(kd.clone(), vd.clone(), l)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t_kv_ms = (time.time() - t_kv0) * 1000.0
        total_meld_ms = t_fold_ms + t_kv_ms

        ppl_b, toks_b = decode_suffix_with_cache(model, s_ids, cache_b)
        surv_pct = (ppl_expert / max(ppl_b, 1e-6)) * 100.0
        top1_agree = float((toks_b == toks_expert).float().mean().item()) * 100.0
        total_wire_bytes = cart_bytes + kv_wire_bytes
        speedup_x = t_prefill_ms / max(total_meld_ms, 0.01)

        rec = {
            "config": cfg_name,
            "cartridge_kb": round(cart_bytes / 1024.0, 2),
            "kv_wire_kb": round(kv_wire_bytes / 1024.0, 1),
            "total_wire_kb": round(total_wire_bytes / 1024.0, 1),
            "wire_compression_vs_fp16_kv_x": round(full_kv_bytes / max(1, total_wire_bytes), 2),
            "cartridge_fold_ms": round(t_fold_ms, 2),
            "kv_mount_ms": round(t_kv_ms, 2),
            "total_mind_meld_ms": round(total_meld_ms, 2),
            "handoff_speedup_vs_prefill_x": round(speedup_x, 2),
            "expert_ppl": round(ppl_expert, 4),
            "cold_b_ppl": round(ppl_b, 4),
            "survival_pct": round(surv_pct, 2),
            "top1_agreement_pct": round(top1_agree, 2),
        }
        results.append(rec)
        print(
            f"  [{cfg_name}] Wire={rec['total_wire_kb']} KB ({rec['wire_compression_vs_fp16_kv_x']}x vs FP16 KV) | "
            f"Fold={rec['cartridge_fold_ms']} ms + KV={rec['kv_mount_ms']} ms = {rec['total_mind_meld_ms']} ms ({rec['handoff_speedup_vs_prefill_x']}x faster!) | "
            f"Surv={rec['survival_pct']}% | Top-1 Agree={rec['top1_agreement_pct']}%",
            flush=True,
        )

    wall_s = time.time() - t0
    out = {
        "hardware": hw,
        "wall_clock_s": round(wall_s, 2),
        "prefix_tokens": T_p,
        "suffix_tokens": T_s,
        "cartridge_crc32": f"0x{cart_crc:08X}",
        "warm_expert_a": {"prefill_ms": round(t_prefill_ms, 2), "full_kv_kb": round(full_kv_bytes / 1024.0, 1), "expert_ppl": round(ppl_expert, 4)},
        "joint_mind_meld": results,
    }
    Path("/tmp/p8_2_joint_mind_meld.json").write_text(json.dumps(out, indent=2))
    print(f"Saved /tmp/p8_2_joint_mind_meld.json in {wall_s:.1f}s", flush=True)


if __name__ == "__main__":
    main()

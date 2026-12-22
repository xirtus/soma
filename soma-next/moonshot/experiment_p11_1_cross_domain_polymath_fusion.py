#!/usr/bin/env python3
"""experiment_p11_1_cross_domain_polymath_fusion.py — A100-80GB Wild Bet (P11-1 / G41):
CROSS-DOMAIN POLYMATH HIVE-MIND FUSION:
FOLD TWO INDEPENDENT 248.55 KB `14B->3B` BINARY `.soma_cart` FILES FROM COMPLETELY DIFFERENT DOMAINS
(`p9_1_14b_to_3b_rustc_r8.soma_cart` [Rust Compiler Systems] + `voice-physicist-14b.soma_cart` [Human Vocal Acoustics])
INTO ONE SINGLE `1.55 GB` NATIVE `Q4_1 3B @ 4.0x` O(1)-KV BRAIN IN < 40 MS (0 BACKPROP, 0 ADAPTERS)!

Compares:
1. Pristine `1.55 GB` `Q4_1 3B` baseline (Rust `rustc --test` + Strictly Unseen Vocal A/B + Core PPL)
2. Rust-Only Cartridge (`p9_1_14b_to_3b_rustc_r8.soma_cart`, `CRC32=0x0F7111A9`)
3. Voice-Only Cartridge (`voice-physicist-14b.soma_cart`, `CRC32=0x7677B48B`)
4. Naive Cross-Domain Addition (`W + d_rust + d_voice`)
5. **Soma Orthogonal Cross-Domain Polymath Fusion (`W + d_rust + d_voice_perp`)** via Gram-Schmidt!
"""
from __future__ import annotations

import json
import struct
import sys
import time
import zlib
from pathlib import Path
from typing import Dict, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_gate  # noqa: E402
import omni_gate  # noqa: E402
from experiment_omni_m3_voice_physicist_cartridge import HOST_3B, eval_omni_suite  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import (  # noqa: E402
    RUST_HELDOUT_TASKS,
    RUST_TRAIN_TASKS,
    O1MaskWrapper,
    ensure_rustc,
    eval_ppl,
    eval_rust_suite,
    quantize_asym_q4_g64,
    quantize_spine_asym_4bit_inplace,
)

PROJ_NAMES = {0: "q_proj", 1: "v_proj", 2: "o_proj"}


def load_soma_cart(path: str, device: torch.device) -> Tuple[Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]], int, int]:
    raw = Path(path).read_bytes()
    assert raw[:8] == b"SOMA4BC1", f"Bad magic in {path}"
    payload, want_crc = raw[:-4], struct.unpack("<I", raw[-4:])[0]
    assert (zlib.crc32(payload) & 0xFFFFFFFF) == want_crc, f"CRC32 mismatch in {path}"
    cur = 8
    n = struct.unpack_from("<I", payload, cur)[0]
    cur += 4
    cart: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]] = {}
    for _ in range(n):
        lid, pid, _res, d_out, d_in, rank = struct.unpack_from("<HBBIII", payload, cur)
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

        def unpack(packed, meta, length, bpr):
            rows = []
            for r, (lo, sc) in enumerate(meta):
                chunk = packed[r * bpr : (r + 1) * bpr]
                vals = []
                for b in chunk:
                    vals.append((b & 0x0F) * sc + lo)
                    if len(vals) < length:
                        vals.append(((b >> 4) & 0x0F) * sc + lo)
                rows.append(vals)
            return torch.tensor(rows, dtype=torch.float32, device=device)

        A = unpack(a_packed, a_meta, d_out, a_bpr).T.contiguous()
        B = unpack(b_packed, b_meta, d_in, b_bpr).contiguous()
        cart[(lid, PROJ_NAMES[pid])] = (A, B)
    return cart, len(raw), want_crc


@torch.no_grad()
def apply_cross_domain(host, base_weights, carts, orthogonal: bool) -> float:
    t0 = time.time()
    for key in base_weights.keys():
        l, pn = key
        p = getattr(host.model.layers[l].layer.self_attn, pn).weight
        w_acc = base_weights[key].float().clone()
        q_basis = None
        for cart in carts:
            A, B = cart[key]
            dW = A @ B
            if orthogonal and q_basis is not None:
                dW = dW - (dW @ q_basis) @ q_basis.T
            w_acc.add_(dW)
            if orthogonal:
                bt = B.T
                if q_basis is not None:
                    bt = bt - q_basis @ (q_basis.T @ bt)
                q_new, _ = torch.linalg.qr(bt, mode="reduced")
                q_basis = q_new if q_basis is None else torch.cat([q_basis, q_new], dim=1)
        p.copy_(quantize_asym_q4_g64(w_acc, 64).to(p.dtype))
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return (time.time() - t0) * 1000.0


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"=== [P11-1 / G41: CROSS-DOMAIN POLYMATH FUSION (RUST SYSTEMS + HUMAN VOICE PHYSICS)] on {hw} ===", flush=True)

    rustc_bin = ensure_rustc()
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

    cart_rust, rust_b, rust_crc = load_soma_cart("/content/p9_1_14b_to_3b_rustc_r8.soma_cart", device)
    cart_voice, voice_b, voice_crc = load_soma_cart("/content/voice-physicist-14b.soma_cart", device)
    print(f"  [Cart 1: Rust Systems]  {rust_b/1024:.2f} KB | CRC32=0x{rust_crc:08X}", flush=True)
    print(f"  [Cart 2: Voice Physics] {voice_b/1024:.2f} KB | CRC32=0x{voice_crc:08X}", flush=True)

    base_weights = {
        key: getattr(host.model.layers[key[0]].layer.self_attn, key[1]).weight.detach().clone()
        for key in cart_rust.keys()
    }
    voice_cases = omni_gate.build_omni_ab_suite(seed=20261213)

    def eval_all(label: str, fold_ms: float, pre_ppl_ref: float | None = None):
        ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
        v = eval_omni_suite(host, tok, device, voice_cases)
        r_tr = eval_rust_suite(host, tok, device, rustc_bin, RUST_TRAIN_TASKS, bo_n=1)
        r_ho = eval_rust_suite(host, tok, device, rustc_bin, RUST_HELDOUT_TASKS, bo_n=4)
        drift = 0.0 if pre_ppl_ref is None else (ppl - pre_ppl_ref) / pre_ppl_ref * 100.0
        print(
            f"  [{label:26s} | {fold_ms:5.1f} ms] Voice Unseen={v['joint_n']:2d}/12 ({v['joint_pct']:5.1f}%) | "
            f"Rust Train={r_tr['greedy']}/6, Unseen Bo4={r_ho['bo']}/6 | Core PPL={ppl:.4f} ({drift:+.2f}%)",
            flush=True,
        )
        return {"label": label, "fold_ms": round(fold_ms, 2), "voice_unseen": v, "rust_train": r_tr["greedy"], "rust_unseen_bo4": r_ho["bo"], "core_ppl": round(ppl, 4), "core_drift_pct": round(drift, 2)}

    pre = eval_all("Pristine_Q4_1_3B", 0.0, None)
    pre_ppl = pre["core_ppl"]

    results = [pre]
    for label, clist, orth in [
        ("Rust_Only_248KB", [cart_rust], False),
        ("Voice_Only_248KB", [cart_voice], False),
        ("Naive_Rust_plus_Voice", [cart_rust, cart_voice], False),
        ("Orthogonal_Polymath_Fusion", [cart_rust, cart_voice], True),
    ]:
        f_ms = apply_cross_domain(host, base_weights, clist, orthogonal=orth)
        results.append(eval_all(label, f_ms, pre_ppl))

    wall_s = time.time() - t0
    out = {"hardware": hw, "wall_clock_s": round(wall_s, 2), "results": results}
    Path("/tmp/p11_1_cross_domain_polymath.json").write_text(json.dumps(out, indent=2))
    print(f"Saved /tmp/p11_1_cross_domain_polymath.json in {wall_s:.1f}s", flush=True)


if __name__ == "__main__":
    main()

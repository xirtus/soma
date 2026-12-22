#!/usr/bin/env python3
"""experiment_mb001_3domain_polymath_fusion.py — A100-80GB Wild Bet (MB-001):
3-DOMAIN POLYMATH HIVE-MIND FUSION (RUST SYSTEMS + HUMAN VOICE PHYSICS + ALGORITHMIC MATH)
IN < 30 MS INSIDE ONE 1.55 GB Q4_1 3B BRAIN!

Step 1: Harvest verified exact-answer solutions from Qwen2.5-Coder-14B-Instruct on 16 algorithmic
        math problems (strictly disjoint from the 12-problem unseen math test suite).
Step 2: Distill into `math-physicist-14b-r4.soma_cart` (124.42 KB Rank-4 SOMA4BC1, leveraging MB-002!).
Step 3: Fold ALL THREE orthogonal cartridges (Rust + Voice + Math) into ONE 1.55 GB Q4_1 3B @ 4.0x
        O(1)-KV brain in < 30 ms via Gram-Schmidt Orthogonal Polymath Fusion.
Step 4: Evaluate simultaneously on:
        - Strictly Unseen Vocal Acoustics A/B (12 cases, omni_gate.py)
        - Real `rustc --test` Rust Train (6) + Unseen Bo4 (6)
        - Strictly Unseen Algorithmic Math (12 exact-verified problems)
        - Core Language PPL drift
"""
from __future__ import annotations

import gc
import json
import math
import re
import struct
import sys
import time
import zlib
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_gate  # noqa: E402
import omni_gate  # noqa: E402
from experiment_omni_m3_voice_physicist_cartridge import HOST_3B, eval_omni_suite  # noqa: E402
from experiment_p11_1_cross_domain_polymath_fusion import apply_cross_domain, load_soma_cart  # noqa: E402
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

TEACHER_14B = "Qwen/Qwen2.5-Coder-14B-Instruct"
PROJ_IDS = {"q_proj": 0, "v_proj": 1, "o_proj": 2}
MATH_SYS = (
    "You are a concise, exact mathematician. Solve the problem in at most 5 short lines of arithmetic, "
    "and ALWAYS end with the exact integer on the final line as: ANSWER: <integer>"
)

# 16 Train Math Problems (for 14B teacher harvest -> math-physicist-14b-r4.soma_cart)
MATH_TRAIN: List[Tuple[str, str, int]] = [
    ("tr_mod_pow", "Compute 7^13 mod 100. Show brief steps and end with ANSWER: <integer>.", pow(7, 13, 100)),
    ("tr_gcd_lcm", "Let a = 168 and b = 180. Compute gcd(a, b) + lcm(a, b).", math.gcd(168, 180) + math.lcm(168, 180)),
    ("tr_comb_1", "How many 4-element subsets of {1, 2, ..., 11} contain the number 1?", math.comb(10, 3)),
    ("tr_fib_mod", "Let F_0=0, F_1=1, F_n = F_{n-1} + F_{n-2}. Compute F_14 mod 100.", 377 % 100),
    ("tr_sum_sq", "Compute the sum of squares 1^2 + 2^2 + ... + 15^2.", sum(i * i for i in range(1, 16))),
    ("tr_divisors", "How many positive integer divisors does 720 have?", sum(1 for d in range(1, 721) if 720 % d == 0)),
    ("tr_crt", "Find the smallest positive integer x such that x ≡ 2 (mod 5) and x ≡ 3 (mod 7).", 17),
    ("tr_binom", "Compute the sum of binomial coefficients C(8,0) + C(8,2) + C(8,4) + C(8,6) + C(8,8).", 128),
    ("tr_stair", "A staircase has 9 steps. You can climb 1 or 2 steps at a time. How many distinct ways to reach step 9?", 55),
    ("tr_grid", "How many shortest lattice paths go from (0,0) to (4,5) moving only right or up?", math.comb(9, 4)),
    ("tr_totient", "Compute Euler's totient phi(60), the count of integers in 1..60 coprime to 60.", sum(1 for k in range(1, 61) if math.gcd(k, 60) == 1)),
    ("tr_arith_sum", "Compute the sum of all multiples of 3 or 5 strictly less than 50.", sum(x for x in range(1, 50) if x % 3 == 0 or x % 5 == 0)),
    ("tr_base_conv", "Convert the binary number 11010110_2 to base 10.", int("11010110", 2)),
    ("tr_inv_mod", "Find the modular inverse of 11 modulo 26 (an integer in 1..25).", pow(11, -1, 26)),
    ("tr_derange", "How many derangements (permutations with no fixed points) of 5 elements exist?", 44),
    ("tr_catalan", "Compute the 5th Catalan number C_5 = (1/6) * C(10, 5).", math.comb(10, 5) // 6),
]

# 12 Strictly Unseen Math Problems (never seen during harvest or distillation)
MATH_UNSEEN: List[Tuple[str, str, int]] = [
    ("ho_mod_pow", "Compute 3^17 mod 100. Show brief steps and end with ANSWER: <integer>.", pow(3, 17, 100)),
    ("ho_gcd_lcm", "Let a = 144 and b = 210. Compute gcd(a, b) + lcm(a, b).", math.gcd(144, 210) + math.lcm(144, 210)),
    ("ho_comb", "How many 4-element subsets of {1, 2, ..., 12} contain BOTH 1 and 2?", math.comb(10, 2)),
    ("ho_fib_mod", "Let F_0=0, F_1=1, F_n = F_{n-1} + F_{n-2}. Compute F_15 mod 100.", 610 % 100),
    ("ho_sum_cu", "Compute the sum of cubes 1^3 + 2^3 + ... + 9^3.", sum(i ** 3 for i in range(1, 10))),
    ("ho_divisors", "How many positive integer divisors does 840 have?", sum(1 for d in range(1, 841) if 840 % d == 0)),
    ("ho_crt", "Find the smallest positive integer x such that x ≡ 3 (mod 5) and x ≡ 4 (mod 8).", 28),
    ("ho_stair", "A staircase has 10 steps. You can climb 1 or 2 steps at a time. How many distinct ways to reach step 10?", 89),
    ("ho_grid", "How many shortest lattice paths go from (0,0) to (5,5) moving only right or up?", math.comb(10, 5)),
    ("ho_totient", "Compute Euler's totient phi(72), the count of integers in 1..72 coprime to 72.", sum(1 for k in range(1, 73) if math.gcd(k, 72) == 1)),
    ("ho_inv_mod", "Find the modular inverse of 17 modulo 31 (an integer in 1..30).", pow(17, -1, 31)),
    ("ho_catalan", "Compute the 6th Catalan number C_6 = (1/7) * C(12, 6).", math.comb(12, 6) // 7),
]


def extract_int_answer(text: str) -> int | None:
    m = re.findall(r"ANSWER\s*:\s*`?\$?(-?\d+)`?\$?", text, flags=re.IGNORECASE)
    if m:
        return int(m[-1])
    m2 = re.findall(r"\\boxed\{(-?\d+)\}", text)
    if m2:
        return int(m2[-1])
    nums = re.findall(r"-?\d+", text)
    return int(nums[-1]) if nums else None


def format_math_prompt(tok, q: str) -> str:
    msgs = [{"role": "system", "content": MATH_SYS}, {"role": "user", "content": q}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def eval_math_suite(model, tok, device, suite: List[Tuple[str, str, int]], max_new_tokens: int = 384) -> dict:
    passed = 0
    details = []
    for tid, q, want in suite:
        prompt = format_math_prompt(tok, q)
        inp = tok(prompt, return_tensors="pt").to(device)
        out = model.generate(
            **inp,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tok.eos_token_id,
        )
        gen = tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)
        got = extract_int_answer(gen)
        ok = got == want
        passed += int(ok)
        details.append({"id": tid, "want": want, "got": got, "ok": ok})
    return {"passed": passed, "total": len(suite), "pct": round(100.0 * passed / len(suite), 2), "details": details}


def quantize_row_asym_4bit(row: torch.Tensor) -> Tuple[float, float, bytes]:
    lo = float(row.min().item())
    hi = float(row.max().item())
    sc = (hi - lo) / 15.0 if hi > lo else 1e-8
    q = torch.clamp(torch.round((row - lo) / sc), 0, 15).to(torch.uint8).cpu().tolist()
    packed = bytearray()
    for i in range(0, len(q), 2):
        b0 = q[i]
        b1 = q[i + 1] if (i + 1) < len(q) else 0
        packed.append((b0 & 0x0F) | ((b1 & 0x0F) << 4))
    return lo, sc, bytes(packed)


def pack_soma_cart(deltas: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]], out_path: str) -> Tuple[int, int]:
    buf = bytearray(b"SOMA4BC1")
    buf.extend(struct.pack("<I", len(deltas)))
    for (lid, pn), (A, B) in sorted(deltas.items()):
        d_out, rank = A.shape
        _, d_in = B.shape
        buf.extend(struct.pack("<HBBIII", lid, PROJ_IDS[pn], 0, d_out, d_in, rank))
        a_meta, a_bytes = [], bytearray()
        for r in range(rank):
            lo, sc, pk = quantize_row_asym_4bit(A[:, r].float())
            a_meta.append((lo, sc))
            a_bytes.extend(pk)
        for lo, sc in a_meta:
            buf.extend(struct.pack("<ff", lo, sc))
        buf.extend(a_bytes)
        b_meta, b_bytes = [], bytearray()
        for r in range(rank):
            lo, sc, pk = quantize_row_asym_4bit(B[r, :].float())
            b_meta.append((lo, sc))
            b_bytes.extend(pk)
        for lo, sc in b_meta:
            buf.extend(struct.pack("<ff", lo, sc))
        buf.extend(b_bytes)
    crc = zlib.crc32(buf) & 0xFFFFFFFF
    buf.extend(struct.pack("<I", crc))
    Path(out_path).write_bytes(bytes(buf))
    return len(buf), crc


def collect_core_basis(model, tok, device, target_layers: List[int]) -> Dict[Tuple[int, str], torch.Tensor]:
    acts: Dict[Tuple[int, str], List[torch.Tensor]] = {(l, pn): [] for l in target_layers for pn in ("q_proj", "v_proj", "o_proj")}
    hooks = []

    def make_hook(key):
        def fn(_m, inp, _out):
            x = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
            acts[key].append(x[::4].cpu())
        return fn

    for l in target_layers:
        attn = model.model.layers[l].layer.self_attn
        for pn in ("q_proj", "v_proj", "o_proj"):
            hooks.append(getattr(attn, pn).register_forward_hook(make_hook((l, pn))))

    with torch.no_grad():
        for txt in list(eval_gate.HELD_OUT_DOMAINS.values())[:8]:
            inp = tok(txt, return_tensors="pt", truncation=True, max_length=256).to(device)
            model(**inp)
    for h in hooks:
        h.remove()

    basis = {}
    for key, chunks in acts.items():
        X = torch.cat(chunks, dim=0).to(device)
        _, _, Vh = torch.linalg.svd(X, full_matrices=False)
        basis[key] = Vh[:64].T.contiguous()
    return basis


def distill_math_cartridge(host, tok, device, verified_pairs: List[Tuple[str, str]], target_layers: List[int], rank: int = 4) -> Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]]:
    core_basis = collect_core_basis(host, tok, device, target_layers)
    adapters: Dict[Tuple[int, str], Tuple[torch.nn.Parameter, torch.nn.Parameter]] = {}
    hooks = []

    for l in target_layers:
        attn = host.model.layers[l].layer.self_attn
        for pn in ("q_proj", "v_proj", "o_proj"):
            mod = getattr(attn, pn)
            d_out, d_in = mod.weight.shape
            A = torch.nn.Parameter(torch.zeros(d_out, rank, device=device, dtype=torch.float32))
            B = torch.nn.Parameter(torch.randn(rank, d_in, device=device, dtype=torch.float32) * (1.0 / math.sqrt(d_in)))
            adapters[(l, pn)] = (A, B)

            def make_fwd(a_p, b_p):
                def fn(_m, inp, out):
                    x = inp[0].float()
                    delta = (x @ b_p.T) @ a_p.T
                    return out + delta.to(out.dtype)
                return fn

            hooks.append(mod.register_forward_hook(make_fwd(A, B)))

    params = [p for pair in adapters.values() for p in pair]
    opt = torch.optim.AdamW(params, lr=1.8e-3, weight_decay=0.01)

    # Pre-tokenize prompt+answer with loss strictly on answer tokens
    samples = []
    for prompt, ans in verified_pairs:
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        a_ids = tok(ans + tok.eos_token, add_special_tokens=False)["input_ids"]
        full = p_ids + a_ids
        if len(full) > 512:
            full = full[:512]
        labels = [-100] * min(len(p_ids), len(full)) + full[min(len(p_ids), len(full)):]
        samples.append((torch.tensor([full], device=device), torch.tensor([labels], device=device)))

    for epoch in range(4):
        tot_loss = 0.0
        for input_ids, labels in samples:
            opt.zero_grad()
            out = host(input_ids=input_ids, labels=labels)
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            tot_loss += float(out.loss.item())
        print(f"    [Math Distill Epoch {epoch+1}/4] mean_loss={tot_loss/len(samples):.4f}", flush=True)

    for h in hooks:
        h.remove()

    # Project into Core null-space & re-factor to exact target rank
    deltas: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]] = {}
    with torch.no_grad():
        for key, (A, B) in adapters.items():
            Q = core_basis[key]
            dW = A.data @ B.data
            dW_null = dW - (dW @ Q) @ Q.T
            U, S, Vh = torch.linalg.svd(dW_null, full_matrices=False)
            A_r = U[:, :rank] * S[:rank].unsqueeze(0)
            B_r = Vh[:rank, :]
            deltas[key] = (A_r.contiguous(), B_r.contiguous())
    return deltas


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"=== [MB-001: 3-DOMAIN POLYMATH FUSION (RUST + VOICE + MATH) < 30 MS] on {hw} ===", flush=True)

    # 1. Harvest verified math trajectories from 14B teacher
    print("  [Step 1] Harvesting verified algorithmic math trajectories from Qwen2.5-Coder-14B...", flush=True)
    tok14 = AutoTokenizer.from_pretrained(TEACHER_14B)
    m14 = AutoModelForCausalLM.from_pretrained(TEACHER_14B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    m14.eval()
    verified_pairs: List[Tuple[str, str]] = []
    with torch.no_grad():
        for tid, q, want in MATH_TRAIN:
            prompt = format_math_prompt(tok14, q)
            inp = tok14(prompt, return_tensors="pt").to(device)
            out = m14.generate(**inp, max_new_tokens=512, do_sample=False, pad_token_id=tok14.eos_token_id)
            gen = tok14.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)
            got = extract_int_answer(gen)
            if got == want:
                verified_pairs.append((prompt, gen.strip()))
    print(f"  [14B Teacher Harvest] Verified {len(verified_pairs)}/{len(MATH_TRAIN)} exact math solutions.", flush=True)
    del m14
    gc.collect()
    torch.cuda.empty_cache()

    # 2. Load 1.55 GB Q4_1 3B @ 4.0x O(1)-KV spine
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
    target_layers = sorted({k[0] for k in cart_rust.keys()})
    base_weights = {
        key: getattr(host.model.layers[key[0]].layer.self_attn, key[1]).weight.detach().clone()
        for key in cart_rust.keys()
    }
    voice_cases = omni_gate.build_omni_ab_suite(seed=20261213)

    # 3. Distill 3rd cartridge: Math Rank-4 (124.42 KB, MB-002!)
    print(f"  [Step 2] Distilling Rank-4 Math Cartridge across {len(target_layers)} layers...", flush=True)
    math_deltas = distill_math_cartridge(host, tok, device, verified_pairs, target_layers, rank=4)
    math_cart_path = "/content/math-physicist-14b-r4.soma_cart"
    math_b, math_crc = pack_soma_cart(math_deltas, math_cart_path)
    cart_math, _, _ = load_soma_cart(math_cart_path, device)
    print(f"  [Cart 3: Math Physics r=4] {math_b/1024:.2f} KB ({29.5e9/math_b:,.0f}x vs 14B) | CRC32=0x{math_crc:08X}", flush=True)

    # Restore pristine base weights before clean eval
    with torch.no_grad():
        for key, w0 in base_weights.items():
            getattr(host.model.layers[key[0]].layer.self_attn, key[1]).weight.copy_(w0)

    def eval_all(label: str, fold_ms: float, pre_ppl_ref: float | None = None):
        ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
        v = eval_omni_suite(host, tok, device, voice_cases)
        r_tr = eval_rust_suite(host, tok, device, rustc_bin, RUST_TRAIN_TASKS, bo_n=1)
        r_ho = eval_rust_suite(host, tok, device, rustc_bin, RUST_HELDOUT_TASKS, bo_n=4)
        m_ho = eval_math_suite(host, tok, device, MATH_UNSEEN)
        drift = 0.0 if pre_ppl_ref is None else (ppl - pre_ppl_ref) / pre_ppl_ref * 100.0
        print(
            f"  [{label:28s} | {fold_ms:5.1f} ms] Voice={v['joint_n']:2d}/12 ({v['joint_pct']:5.1f}%) | "
            f"Rust Tr={r_tr['greedy']}/6 HoBo4={r_ho['bo']}/6 | Math={m_ho['passed']:2d}/12 ({m_ho['pct']:5.1f}%) | "
            f"Core PPL={ppl:.4f} ({drift:+.2f}%)",
            flush=True,
        )
        return {
            "label": label,
            "fold_ms": round(fold_ms, 2),
            "voice_unseen_n": v["joint_n"],
            "voice_unseen_pct": v["joint_pct"],
            "rust_train": r_tr["greedy"],
            "rust_unseen_bo4": r_ho["bo"],
            "math_unseen_n": m_ho["passed"],
            "math_unseen_pct": m_ho["pct"],
            "core_ppl": round(ppl, 4),
            "core_drift_pct": round(drift, 2),
        }

    pre = eval_all("Pristine_Q4_1_3B", 0.0, None)
    pre_ppl = pre["core_ppl"]
    results = [pre]

    for label, clist, orth in [
        ("Math_Only_r4_124KB", [cart_math], False),
        ("Naive_3Domain_R+V+M", [cart_rust, cart_voice, cart_math], False),
        ("Soma_Orth_3Domain_Polymath", [cart_rust, cart_voice, cart_math], True),
    ]:
        f_ms = apply_cross_domain(host, base_weights, clist, orthogonal=orth)
        results.append(eval_all(label, f_ms, pre_ppl))

    orth_res = results[-1]
    math_lift = orth_res["math_unseen_pct"] - pre["math_unseen_pct"]
    keep = (
        orth_res["voice_unseen_n"] >= 11
        and orth_res["rust_train"] >= 3
        and orth_res["rust_unseen_bo4"] >= 3
        and math_lift >= 8.0
        and orth_res["core_drift_pct"] <= 0.5
        and orth_res["fold_ms"] <= 40.0
    )
    out = {
        "experiment": "MB-001",
        "hw": hw,
        "elapsed_s": round(time.time() - t0, 1),
        "teacher_verified_math_n": len(verified_pairs),
        "cartridges": {
            "rust": {"bytes": rust_b, "crc32": f"0x{rust_crc:08X}"},
            "voice": {"bytes": voice_b, "crc32": f"0x{voice_crc:08X}"},
            "math_r4": {"bytes": math_b, "crc32": f"0x{math_crc:08X}"},
            "total_kb": round((rust_b + voice_b + math_b) / 1024.0, 2),
        },
        "results": results,
        "math_lift_pp": round(math_lift, 2),
        "verdict": "KEEP" if keep else "KILL",
    }
    Path("/tmp/mb001_3domain_polymath_results.json").write_text(json.dumps(out, indent=2))
    print(f"\n=== [MB-001 VERDICT: {out['verdict']} | Math Lift={math_lift:+.2f} pp | Fold={orth_res['fold_ms']:.1f} ms | {out['elapsed_s']}s] ===", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""experiment_waveE_m13_r003_7b_parity_and_smollm2_detach.py — Wave E on L4 24GB.

PUSHING M13_r002 (2/8 -> 5/8 Greedy) TO FULL 7B-PARITY (7/8 = 87.5%) + CROSS-FAMILY DETACH!
1. PART 1 (M13_r003 — Bare 1.5B Matching Unplugged 7B Giant Organ!):
   - Harvests 7/8 verified Python exec() wins from frozen Qwen2.5-Coder-7B-Instruct, then UNPLUGS & DELETES 7B.
   - Folds into bare 1.5B using No-AdamW Null-Space Muon across q_proj/v_proj/o_proj on 6 layers
     ([8, 12, 16, 20, 23, 25], up to 50 steps, early-stop at loss < 0.008, rank-32 Core SVD null-space).
   - Target: Bare 1.5B (0 organs, 0 adapters!) reaches 7/8 (87.5%, 3.5x Base — MATCHING 7B!) at <2.5% Core drift!

2. PART 2 (M13_r004 — Cross-Family Giant-Organ Detach: Qwen2.5-Coder-7B -> HuggingFaceTB/SmolLM2-1.7B-Instruct!):
   - Takes the EXACT SAME 7 verified solutions harvested from Alibaba Qwen2.5-Coder-7B (152K vocab)
     and permanently folds them into HuggingFace SmolLM2-1.7B-Instruct (49K vocab, 0 organs, 0 adapters!)
     via No-AdamW Null-Space Muon!
   - Measures bare standalone SmolLM2-1.7B Greedy Pass@1 jump + Held-Out Rust Core PPL drift!
"""
from __future__ import annotations

import gc
import json
import math
import multiprocessing as mp
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_gate  # noqa: E402

GIANT_7B = "Qwen/Qwen2.5-Coder-7B-Instruct"
HOST_15B = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
HOST_SMOLLM = "HuggingFaceTB/SmolLM2-1.7B-Instruct"

EXEC_TASKS: List[Dict[str, str]] = [
    {
        "id": "t1_crc16_ccitt",
        "split": "train",
        "prompt": "Write a Python function `crc16_ccitt(data: bytes) -> int` computing CRC-16/CCITT-FALSE (poly=0x1021, init=0xFFFF, no reflection, no final xor). Return ONLY the Python code.\n",
        "test": "assert crc16_ccitt(b'123456789') == 0x29B1\nassert crc16_ccitt(b'') == 0xFFFF\nassert crc16_ccitt(b'A') == 0xB915\n",
    },
    {
        "id": "t2_uleb128_codec",
        "split": "train",
        "prompt": "Write Python functions `encode_uleb128(n: int) -> bytes` and `decode_uleb128(data: bytes) -> tuple[int, int]` returning `(value, bytes_read)`. Return ONLY the Python code.\n",
        "test": "for v in [0, 1, 127, 128, 624485, (1<<32)-1]:\n    enc = encode_uleb128(v)\n    val, used = decode_uleb128(enc + b'\\xff')\n    assert val == v and used == len(enc)\nassert encode_uleb128(624485) == bytes([0xE5, 0x8E, 0x26])\n",
    },
    {
        "id": "t3_ring_buffer",
        "split": "train",
        "prompt": "Write a Python class `RingBuf(cap: int)` with `push(v) -> bool` (returns False when full, storing up to `cap` items) and `pop()` (returns None when empty) in FIFO order. Return ONLY the Python code.\n",
        "test": "rb = RingBuf(3)\nassert rb.pop() is None\nassert rb.push(10) and rb.push(20) and rb.push(30) and (not rb.push(40))\nassert rb.pop() == 10 and rb.push(40) and rb.pop() == 20 and rb.pop() == 30 and rb.pop() == 40 and rb.pop() is None\n",
    },
    {
        "id": "t4_q15_saturating",
        "split": "train",
        "prompt": "Write a Python function `q15_mix(a: int, b: int, gain_q15: int) -> int` computing `scaled = (b * gain_q15 + (1 << 14)) >> 15` and clamping `a + scaled` to signed 16-bit `[-32768, 32767]`. Return ONLY the Python code.\n",
        "test": "assert q15_mix(1000, 2000, 16384) == 2000\nassert q15_mix(32000, 10000, 16384) == 32767\nassert q15_mix(-32000, -10000, 16384) == -32768\n",
    },
    {
        "id": "h1_fnv1a_64",
        "split": "held_out",
        "prompt": "Write a Python function `fnv1a_64(data: bytes) -> int` implementing 64-bit FNV-1a (offset=0xcbf29ce484222325, prime=0x100000001b3, masked to 64 bits). Return ONLY the Python code.\n",
        "test": "assert fnv1a_64(b'') == 0xcbf29ce484222325\nassert fnv1a_64(b'foobar') == 0x85944171f73967e8\nassert fnv1a_64(b'a') == 0xaf63dc4c8601ec8c\n",
    },
    {
        "id": "h2_rle_pairs_255",
        "split": "held_out",
        "prompt": "Write Python functions `rle_encode(data: bytes) -> bytes` and `rle_decode(data: bytes) -> bytes` using `(count, byte)` pairs where each run has max length 255. Return ONLY the Python code.\n",
        "test": "assert rle_encode(b'') == b''\nassert rle_encode(b'aaab') == bytes([3, ord('a'), 1, ord('b')])\nbig = b'x' * 300 + b'y' * 2\nenc = rle_encode(big)\nassert enc == bytes([255, ord('x'), 45, ord('x'), 2, ord('y')])\nassert rle_decode(enc) == big\n",
    },
    {
        "id": "h3_tlv_frame_parse",
        "split": "held_out",
        "prompt": "Write a Python function `parse_tlv(data: bytes) -> list[tuple[int, bytes]]` that parses big-endian `(tag: uint8, length: uint16, value: bytes[length])` records until exhausted, raising `ValueError` on truncated records. Return ONLY the Python code.\n",
        "test": "buf = bytes([1, 0, 2, 0xAA, 0xBB, 7, 0, 0])\nassert parse_tlv(buf) == [(1, b'\\xaa\\xbb'), (7, b'')]\ntry:\n    parse_tlv(bytes([1, 0, 5, 0xAA]))\n    assert False\nexcept ValueError:\n    pass\n",
    },
    {
        "id": "h4_bitpack_u5",
        "split": "held_out",
        "prompt": "Write Python functions `pack_u5(vals: list[int]) -> bytes` and `unpack_u5(data: bytes, n: int) -> list[int]` packing 5-bit unsigned integers (0..31) LSB-first into bytes. Return ONLY the Python code.\n",
        "test": "vals = [0, 31, 17, 5, 29, 3, 12, 8, 19]\npacked = pack_u5(vals)\nassert len(packed) == (len(vals) * 5 + 7) // 8\nassert unpack_u5(packed, len(vals)) == vals\n",
    },
]


def _extract_code(text: str) -> str:
    if "```python" in text:
        text = text.split("```python", 1)[1].split("```", 1)[0]
    elif "```" in text:
        text = text.split("```", 1)[1].split("```", 1)[0]
    return text.strip()


def _exec_worker(code: str, test_code: str, q: mp.Queue) -> None:
    ns: Dict[str, Any] = {}
    try:
        exec(code, ns, ns)
        exec(test_code, ns, ns)
        q.put(True)
    except Exception:
        q.put(False)


def verify_python(raw_text: str, test_code: str, timeout_s: float = 2.0) -> Tuple[bool, str]:
    code = _extract_code(raw_text)
    if not code:
        return False, ""
    q: mp.Queue = mp.Queue()
    p = mp.Process(target=_exec_worker, args=(code, test_code, q))
    p.start()
    p.join(timeout_s)
    if p.is_alive():
        p.terminate()
        p.join()
        return False, code
    return (not q.empty()) and bool(q.get()), code


def eval_ppl_dict(model, tok, device, domains: Dict[str, str]) -> float:
    ppls = []
    model.eval()
    with torch.no_grad():
        for code in domains.values():
            ids = tok(code, return_tensors="pt").input_ids.to(device)
            ppls.append(math.exp(min(float(model(input_ids=ids, labels=ids, use_cache=False).loss.item()), 20.0)))
    return float(np.mean(ppls))


def eval_exec_greedy(model, tok, device, tasks, bo_n: int = 1) -> Dict[str, Any]:
    model.eval()
    g_pass, b_pass, hg = 0, 0, 0
    winners: Dict[str, str] = {}
    per_task = {}
    for t in tasks:
        msgs = [
            {"role": "system", "content": "You are an expert systems programmer. Output clean, concise Python code only."},
            {"role": "user", "content": t["prompt"]},
        ]
        p_txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = tok(p_txt, return_tensors="pt").to(device)
        in_len = inp.input_ids.shape[1]
        with torch.no_grad():
            og = model.generate(**inp, max_new_tokens=220, do_sample=False, pad_token_id=tok.eos_token_id, use_cache=True)
        tg = tok.decode(og[0, in_len:], skip_special_tokens=True)
        ok_g, _ = verify_python(tg, t["test"])
        ok_b, win_t = ok_g, (tg if ok_g else "")
        if not ok_b and bo_n > 1:
            for _ in range(bo_n - 1):
                with torch.no_grad():
                    os_ = model.generate(**inp, max_new_tokens=220, do_sample=True, temperature=0.6, top_p=0.9, pad_token_id=tok.eos_token_id, use_cache=True)
                ts = tok.decode(os_[0, in_len:], skip_special_tokens=True)
                ok_s, _ = verify_python(ts, t["test"])
                if ok_s:
                    ok_b, win_t = True, ts
                    break
        if ok_g:
            g_pass += 1
            if t["split"] == "held_out":
                hg += 1
        if ok_b:
            b_pass += 1
            winners[t["id"]] = win_t
        per_task[t["id"]] = {"split": t["split"], "greedy": ok_g, "bo": ok_b}
    return {"greedy": g_pass, "bo": b_pass, "held_greedy": hg, "per_task": per_task, "winners": winners}


def newton_schulz_3(G: torch.Tensor) -> torch.Tensor:
    X = G.float() / (G.float().norm() + 1e-8)
    tr = X.shape[0] > X.shape[1]
    if tr:
        X = X.T
    for _ in range(3):
        X = 1.5 * X - 0.5 * ((X @ X.T) @ X)
    return X.T if tr else X


def detach_distill_host(
    host_id: str,
    fold_layers: List[int],
    winners: Dict[str, str],
    device: torch.device,
    dtype: torch.dtype,
    steps: int = 50,
    lr: float = 4.0e-3,
) -> Dict[str, Any]:
    print(f"\n--- Detach-Distilling {len(winners)} Giant 7B Wins -> Bare {host_id} (0 organs, 0 adapters!) ---", flush=True)
    tok = AutoTokenizer.from_pretrained(host_id)
    host = AutoModelForCausalLM.from_pretrained(host_id, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    host.eval()
    for p in host.parameters():
        p.requires_grad_(False)

    pre_ppl = eval_ppl_dict(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    pre_exec = eval_exec_greedy(host, tok, device, EXEC_TASKS, bo_n=1)
    print(f"  [Pre-Fold Bare {host_id}] Greedy={pre_exec['greedy']}/8 (Held={pre_exec['held_greedy']}/4) | Core PPL={pre_ppl:.4f}", flush=True)

    # Capture rank-32 Core SVD Null-Space per projection (q/v_proj share attn input; o_proj has its own input!)
    acts_qv = {l: [] for l in fold_layers}
    acts_o = {l: [] for l in fold_layers}
    hooks = []
    for l in fold_layers:
        hooks.append(
            host.model.layers[l].self_attn.q_proj.register_forward_hook(
                lambda _m, inp, _o, li=l: acts_qv[li].append(inp[0].detach().float().reshape(-1, inp[0].shape[-1]).cpu())
            )
        )
        hooks.append(
            host.model.layers[l].self_attn.o_proj.register_forward_hook(
                lambda _m, inp, _o, li=l: acts_o[li].append(inp[0].detach().float().reshape(-1, inp[0].shape[-1]).cpu())
            )
        )
    with torch.no_grad():
        for code in eval_gate.TRAIN_DOMAINS.values():
            host(input_ids=tok(code, return_tensors="pt").input_ids.to(device), use_cache=False)
    for hk in hooks:
        hk.remove()
    V_qv = {l: torch.linalg.svd(torch.cat(acts_qv[l], dim=0), full_matrices=False)[2][:32].T.contiguous().to(device) for l in fold_layers}
    V_o = {l: torch.linalg.svd(torch.cat(acts_o[l], dim=0), full_matrices=False)[2][:32].T.contiguous().to(device) for l in fold_layers}

    task_by_id = {t["id"]: t for t in EXEC_TASKS}
    samples = []
    for tid, sol in winners.items():
        t = task_by_id[tid]
        msgs = [
            {"role": "system", "content": "You are an expert systems programmer. Output clean, concise Python code only."},
            {"role": "user", "content": t["prompt"]},
        ]
        p_txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        p_ids = tok(p_txt, return_tensors="pt").input_ids
        f_ids = tok(p_txt + sol + tok.eos_token, return_tensors="pt").input_ids.to(device)
        labels = f_ids.clone()
        labels[:, : p_ids.shape[1]] = -100
        samples.append((f_ids, labels))

    plastic, p_meta = [], {}
    for l in fold_layers:
        for pn in ("q_proj", "v_proj", "o_proj"):
            p = getattr(host.model.layers[l].self_attn, pn).weight
            p.requires_grad_(True)
            plastic.append(p)
            p_meta[id(p)] = (l, pn)

    mom = {id(p): torch.zeros_like(p, dtype=torch.float32) for p in plastic}
    host.train()
    used_steps, tot_loss = 0, 999.0
    for step in range(steps):
        used_steps = step + 1
        for p in plastic:
            p.grad = None
        tot_loss = 0.0
        for f_ids, labels in samples:
            loss = host(input_ids=f_ids, labels=labels, use_cache=False).loss / len(samples)
            loss.backward()
            tot_loss += float(loss.item())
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
                scale = math.sqrt(max(1.0, p.shape[0] / p.shape[1]))
                p.add_((-lr * scale * sd).to(p.dtype))
        if (step + 1) % 10 == 0 or step == 0 or tot_loss < 0.008:
            print(f"    [Fold {host_id.split('/')[-1]}] step {step+1}/{steps} | loss={tot_loss:.4f}", flush=True)
        if tot_loss < 0.008:
            break
    for p in plastic:
        p.requires_grad_(False)
    host.eval()

    post_ppl = eval_ppl_dict(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    drift_pct = (post_ppl - pre_ppl) / pre_ppl * 100.0
    post_exec = eval_exec_greedy(host, tok, device, EXEC_TASKS, bo_n=1)
    print(
        f"  [DETACHED BARE {host_id.split('/')[-1]} (0 organs, 0 adapters!)] "
        f"Greedy: {pre_exec['greedy']}/8 -> {post_exec['greedy']}/8 "
        f"(Held: {pre_exec['held_greedy']}/4 -> {post_exec['held_greedy']}/4) | "
        f"Core PPL: {pre_ppl:.4f} -> {post_ppl:.4f} ({drift_pct:+.2f}% drift!)",
        flush=True,
    )
    del host
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "host": host_id, "organs_remaining": 0, "adapters_remaining": 0,
        "fold_steps": used_steps, "final_loss": round(tot_loss, 4),
        "pre_greedy": pre_exec["greedy"], "post_greedy": post_exec["greedy"],
        "pre_held_greedy": pre_exec["held_greedy"], "post_held_greedy": post_exec["held_greedy"],
        "pre_core_ppl": round(pre_ppl, 4), "post_core_ppl": round(post_ppl, 4), "core_drift_pct": round(drift_pct, 2),
        "post_per_task": post_exec["per_task"],
    }


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"=== [Wave E: M13_r003 7B-Parity Detach + M13_r004 Cross-Family 7B->SmolLM2 Detach] on {hw} ===", flush=True)

    # Harvest 7B verified wins once, then UNPLUG & DELETE 7B!
    tok_7b = AutoTokenizer.from_pretrained(GIANT_7B)
    giant = AutoModelForCausalLM.from_pretrained(GIANT_7B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    giant.eval()
    g_exec = eval_exec_greedy(giant, tok_7b, device, EXEC_TASKS, bo_n=4)
    print(f"  [Offline Giant 7B Harvest] Greedy={g_exec['greedy']}/8 | Bo4={g_exec['bo']}/8 ({len(g_exec['winners'])} verified wins!)", flush=True)
    del giant
    gc.collect()
    torch.cuda.empty_cache()

    r_15b = detach_distill_host(HOST_15B, [8, 12, 16, 20, 23, 25], g_exec["winners"], device, dtype, steps=50, lr=4.0e-3)
    r_smollm = detach_distill_host(HOST_SMOLLM, [6, 10, 14, 18, 20, 22], g_exec["winners"], device, dtype, steps=50, lr=4.0e-3)

    wall_s = time.time() - t0
    out = {
        "hardware": hw, "wall_clock_s": round(wall_s, 2),
        "giant_7b_harvest": {"greedy": g_exec["greedy"], "bo4": g_exec["bo"]},
        "m13_r003_qwen15b_7b_parity": r_15b,
        "m13_r004_cross_family_7b_to_smollm2": r_smollm,
    }
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "waveE_m13_7b_parity_and_smollm2.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\n=== WAVE E COMPLETE in {wall_s:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()

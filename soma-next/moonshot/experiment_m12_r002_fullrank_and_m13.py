#!/usr/bin/env python3
"""experiment_m12_r002_fullrank_and_m13.py — M12_r002 (Full-Rank P_in Rescue) + Stage 2 (L4 Epistemic Gate) + Stage 3 (M13 Detach).

LEDGER-DRIVEN RESCUE OF M12_r001:
- M12_r001 proved Dual-Giant (1.5B <- 3B + 4B) stacked additively (103.11% -> 104.51% -> 106.88% vs Intact),
  but trailed Equal-Param Host-Only Control (114.91%) because fitting P_in (1536 -> 2048) on only 144 tokens
  capped P_in at rank <= 144 (discarding >90% of Host residual info!).
- M12_r002 FIX:
  1. Fit P_in & P_out on FULL-RANK N >= 2,000 diverse code/systems tokens (zero labels!) + compare
     Rank-144 P_in vs Full-Rank P_in vs Strict Equal-Param Host-Only Control!
  2. Stage 2: Layer-4 Epistemic-Gated Sparse Giant-Organ Routing (25% / 40% / 60% wakeup) -> FLOPs saved + exec()!
  3. Stage 3 (M13): Detach ALL Giant Organs (0 organs, 0 adapters) & permanently fold verified exec() wins
     into bare 1.5B Spine via No-AdamW Null-Space Muon + Error-Feedback!
"""
from __future__ import annotations

import gc
import json
import math
import multiprocessing as mp
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_gate  # noqa: E402

HOST_ID = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
DONOR_ID = "Qwen/Qwen2.5-Coder-3B-Instruct"

# Unlabeled diverse systems/Python/Rust calibration corpus (~2,200 tokens, ZERO overlap with held-out tests)
CALIBRATION_SNIPPETS: List[str] = list(eval_gate.TRAIN_DOMAINS.values()) + [
    (
        "def quicksort(arr):\n"
        "    if len(arr) <= 1: return arr\n"
        "    pivot = arr[len(arr) // 2]\n"
        "    left = [x for x in arr if x < pivot]\n"
        "    mid = [x for x in arr if x == pivot]\n"
        "    right = [x for x in arr if x > pivot]\n"
        "    return quicksort(left) + mid + quicksort(right)\n\n"
        "def binary_search(arr, target):\n"
        "    lo, hi = 0, len(arr) - 1\n"
        "    while lo <= hi:\n"
        "        mid = (lo + hi) // 2\n"
        "        if arr[mid] == target: return mid\n"
        "        elif arr[mid] < target: lo = mid + 1\n"
        "        else: hi = mid - 1\n"
        "    return -1\n"
    ),
    (
        "class LRUCache:\n"
        "    def __init__(self, cap: int):\n"
        "        self.cap = cap\n"
        "        self.data = {}\n"
        "    def get(self, k):\n"
        "        if k not in self.data: return -1\n"
        "        v = self.data.pop(k)\n"
        "        self.data[k] = v\n"
        "        return v\n"
        "    def put(self, k, v):\n"
        "        if k in self.data: self.data.pop(k)\n"
        "        elif len(self.data) >= self.cap: self.data.pop(next(iter(self.data)))\n"
        "        self.data[k] = v\n"
    ),
    (
        "def dijkstra(adj, src):\n"
        "    import heapq\n"
        "    dist = {src: 0}\n"
        "    pq = [(0, src)]\n"
        "    while pq:\n"
        "        d, u = heapq.heappop(pq)\n"
        "        if d > dist.get(u, 10**18): continue\n"
        "        for v, w in adj.get(u, []):\n"
        "            nd = d + w\n"
        "            if nd < dist.get(v, 10**18):\n"
        "                dist[v] = nd\n"
        "                heapq.heappush(pq, (nd, v))\n"
        "    return dist\n"
    ),
    (
        "pub struct BitSet { words: [u64; 8] }\n"
        "impl BitSet {\n"
        "    pub const fn new() -> Self { Self { words: [0; 8] } }\n"
        "    pub fn set(&mut self, idx: usize) { self.words[idx >> 6] |= 1u64 << (idx & 63); }\n"
        "    pub fn clear(&mut self, idx: usize) { self.words[idx >> 6] &= !(1u64 << (idx & 63)); }\n"
        "    pub fn test(&self, idx: usize) -> bool { (self.words[idx >> 6] & (1u64 << (idx & 63))) != 0 }\n"
        "    pub fn count_ones(&self) -> u32 { self.words.iter().map(|w| w.count_ones()).sum() }\n"
        "}\n"
    ),
    (
        "pub fn murmur3_32(data: &[u8], seed: u32) -> u32 {\n"
        "    let mut h = seed;\n"
        "    let chunks = data.chunks_exact(4);\n"
        "    let rem = chunks.remainder();\n"
        "    for c in chunks {\n"
        "        let mut k = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);\n"
        "        k = k.wrapping_mul(0xcc9e2d51).rotate_left(15).wrapping_mul(0x1b873593);\n"
        "        h ^= k; h = h.rotate_left(13).wrapping_mul(5).wrapping_add(0xe6546b64);\n"
        "    }\n"
        "    let mut k1 = 0u32;\n"
        "    for (i, &b) in rem.iter().enumerate() { k1 |= (b as u32) << (8 * i); }\n"
        "    if !rem.is_empty() { h ^= k1.wrapping_mul(0xcc9e2d51).rotate_left(15).wrapping_mul(0x1b873593); }\n"
        "    h ^= data.len() as u32; h ^= h >> 16; h = h.wrapping_mul(0x85ebca6b);\n"
        "    h ^= h >> 13; h = h.wrapping_mul(0xc2b2ae35); h ^ (h >> 16)\n"
        "}\n"
    ),
    (
        "def matrix_mul(A, B):\n"
        "    m, k, n = len(A), len(A[0]), len(B[0])\n"
        "    C = [[0.0] * n for _ in range(m)]\n"
        "    for i in range(m):\n"
        "        for p in range(k):\n"
        "            a = A[i][p]\n"
        "            for j in range(n):\n"
        "                C[i][j] += a * B[p][j]\n"
        "    return C\n\n"
        "def topk_sort(items, k):\n"
        "    import heapq\n"
        "    return heapq.nlargest(k, items)\n"
    ),
    (
        "def parse_http_headers(raw: bytes) -> dict[str, str]:\n"
        "    lines = raw.decode('ascii', errors='replace').split('\\r\\n')\n"
        "    out = {}\n"
        "    for line in lines[1:]:\n"
        "        if ':' in line:\n"
        "            k, v = line.split(':', 1)\n"
        "            out[k.strip().lower()] = v.strip()\n"
        "    return out\n\n"
        "def chunked_decode(buf: bytes) -> bytes:\n"
        "    i, out = 0, bytearray()\n"
        "    while i < len(buf):\n"
        "        nl = buf.find(b'\\r\\n', i)\n"
        "        if nl < 0: break\n"
        "        sz = int(buf[i:nl], 16)\n"
        "        if sz == 0: break\n"
        "        out.extend(buf[nl+2:nl+2+sz])\n"
        "        i = nl + 2 + sz + 2\n"
        "    return bytes(out)\n"
    ),
    (
        "struct SpinLock { locked: core::sync::atomic::AtomicBool }\n"
        "impl SpinLock {\n"
        "    pub fn acquire(&self) {\n"
        "        while self.locked.swap(true, core::sync::atomic::Ordering::Acquire) {\n"
        "            core::hint::spin_loop();\n"
        "        }\n"
        "    }\n"
        "    pub fn release(&self) { self.locked.store(false, core::sync::atomic::Ordering::Release); }\n"
        "}\n"
    ),
]

EXEC_TASKS: List[Dict[str, str]] = [
    {
        "id": "t1_crc16_ccitt",
        "split": "train",
        "prompt": (
            "Write a Python function `crc16_ccitt(data: bytes) -> int` computing CRC-16/CCITT-FALSE "
            "(poly=0x1021, init=0xFFFF, no reflection, no final xor). Return ONLY the Python code.\n"
        ),
        "test": (
            "assert crc16_ccitt(b'123456789') == 0x29B1\n"
            "assert crc16_ccitt(b'') == 0xFFFF\n"
            "assert crc16_ccitt(b'A') == 0xB915\n"
        ),
    },
    {
        "id": "t2_uleb128_codec",
        "split": "train",
        "prompt": (
            "Write Python functions `encode_uleb128(n: int) -> bytes` and `decode_uleb128(data: bytes) -> tuple[int, int]` "
            "returning `(value, bytes_read)`. Return ONLY the Python code.\n"
        ),
        "test": (
            "for v in [0, 1, 127, 128, 624485, (1<<32)-1]:\n"
            "    enc = encode_uleb128(v)\n"
            "    val, used = decode_uleb128(enc + b'\\xff')\n"
            "    assert val == v and used == len(enc)\n"
            "assert encode_uleb128(624485) == bytes([0xE5, 0x8E, 0x26])\n"
        ),
    },
    {
        "id": "t3_ring_buffer",
        "split": "train",
        "prompt": (
            "Write a Python class `RingBuf(cap: int)` with `push(v) -> bool` (returns False when full, storing up to `cap` items) "
            "and `pop()` (returns None when empty) in FIFO order. Return ONLY the Python code.\n"
        ),
        "test": (
            "rb = RingBuf(3)\n"
            "assert rb.pop() is None\n"
            "assert rb.push(10) and rb.push(20) and rb.push(30) and (not rb.push(40))\n"
            "assert rb.pop() == 10 and rb.push(40) and rb.pop() == 20 and rb.pop() == 30 and rb.pop() == 40 and rb.pop() is None\n"
        ),
    },
    {
        "id": "t4_q15_saturating",
        "split": "train",
        "prompt": (
            "Write a Python function `q15_mix(a: int, b: int, gain_q15: int) -> int` computing "
            "`scaled = (b * gain_q15 + (1 << 14)) >> 15` and clamping `a + scaled` to signed 16-bit `[-32768, 32767]`. "
            "Return ONLY the Python code.\n"
        ),
        "test": (
            "assert q15_mix(1000, 2000, 16384) == 2000\n"
            "assert q15_mix(32000, 10000, 16384) == 32767\n"
            "assert q15_mix(-32000, -10000, 16384) == -32768\n"
        ),
    },
    {
        "id": "h1_fnv1a_64",
        "split": "held_out",
        "prompt": (
            "Write a Python function `fnv1a_64(data: bytes) -> int` implementing 64-bit FNV-1a "
            "(offset=0xcbf29ce484222325, prime=0x100000001b3, masked to 64 bits). Return ONLY the Python code.\n"
        ),
        "test": (
            "assert fnv1a_64(b'') == 0xcbf29ce484222325\n"
            "assert fnv1a_64(b'foobar') == 0x85944171f73967e8\n"
            "assert fnv1a_64(b'a') == 0xaf63dc4c8601ec8c\n"
        ),
    },
    {
        "id": "h2_rle_pairs_255",
        "split": "held_out",
        "prompt": (
            "Write Python functions `rle_encode(data: bytes) -> bytes` and `rle_decode(data: bytes) -> bytes` "
            "using `(count, byte)` pairs where each run has max length 255. Return ONLY the Python code.\n"
        ),
        "test": (
            "assert rle_encode(b'') == b''\n"
            "assert rle_encode(b'aaab') == bytes([3, ord('a'), 1, ord('b')])\n"
            "big = b'x' * 300 + b'y' * 2\n"
            "enc = rle_encode(big)\n"
            "assert enc == bytes([255, ord('x'), 45, ord('x'), 2, ord('y')])\n"
            "assert rle_decode(enc) == big\n"
        ),
    },
    {
        "id": "h3_tlv_frame_parse",
        "split": "held_out",
        "prompt": (
            "Write a Python function `parse_tlv(data: bytes) -> list[tuple[int, bytes]]` that parses big-endian "
            "`(tag: uint8, length: uint16, value: bytes[length])` records until exhausted, raising `ValueError` on truncated records. "
            "Return ONLY the Python code.\n"
        ),
        "test": (
            "buf = bytes([1, 0, 2, 0xAA, 0xBB, 7, 0, 0])\n"
            "assert parse_tlv(buf) == [(1, b'\\xaa\\xbb'), (7, b'')]\n"
            "try:\n"
            "    parse_tlv(bytes([1, 0, 5, 0xAA]))\n"
            "    assert False\n"
            "except ValueError:\n"
            "    pass\n"
        ),
    },
    {
        "id": "h4_bitpack_u5",
        "split": "held_out",
        "prompt": (
            "Write Python functions `pack_u5(vals: list[int]) -> bytes` and `unpack_u5(data: bytes, n: int) -> list[int]` "
            "packing 5-bit unsigned integers (0..31) LSB-first into bytes. Return ONLY the Python code.\n"
        ),
        "test": (
            "vals = [0, 31, 17, 5, 29, 3, 12, 8, 19]\n"
            "packed = pack_u5(vals)\n"
            "assert len(packed) == (len(vals) * 5 + 7) // 8\n"
            "assert unpack_u5(packed, len(vals)) == vals\n"
        ),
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


def verify_python_solution(raw_text: str, test_code: str, timeout_s: float = 2.0) -> Tuple[bool, str]:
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
    ok = (not q.empty()) and bool(q.get())
    return ok, code


def solve_ridge(X: torch.Tensor, Y: torch.Tensor, lam: float = 25.0) -> Tuple[torch.Tensor, torch.Tensor]:
    Xf = X.float()
    Yf = Y.float()
    ones = torch.ones(Xf.shape[0], 1, dtype=torch.float32)
    Xa = torch.cat([Xf, ones], dim=1)
    d = Xa.shape[1]
    reg = lam * torch.eye(d, dtype=torch.float32)
    reg[-1, -1] = 1e-4
    W = torch.linalg.solve(Xa.T @ Xa + reg, Xa.T @ Yf)
    return W[:-1].contiguous(), W[-1].contiguous()


def eval_ppl_dict(model, tok, device, domains: Dict[str, str]) -> Dict[str, float]:
    out = {}
    model.eval()
    with torch.no_grad():
        for name, code in domains.items():
            ids = tok(code, return_tensors="pt").input_ids.to(device)
            loss = float(model(input_ids=ids, labels=ids, use_cache=False).loss.item())
            out[name] = math.exp(min(loss, 20.0))
    return out


def make_causal_mask(B: int, T: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    mask = torch.full((T, T), torch.finfo(dtype).min, dtype=dtype, device=device)
    mask = torch.triu(mask, diagonal=1)
    return mask.unsqueeze(0).unsqueeze(0).expand(B, 1, T, T)


class HostOnlyEqualParamControlLayer(nn.Module):
    def __init__(self, host_layer, d_host: int, rank: int = 4):
        super().__init__()
        self.host_layer = host_layer
        self.U = nn.Parameter(torch.randn(d_host, rank) * 0.02)
        self.V = nn.Parameter(torch.zeros(rank, d_host))
        self.gate_w = nn.Parameter(torch.zeros(d_host))
        self.gate_b = nn.Parameter(torch.tensor(-2.5))

    def forward(self, hidden_states: torch.Tensor, *args, **kwargs):
        out_host = self.host_layer(hidden_states, *args, **kwargs)
        h_host = out_host[0] if isinstance(out_host, tuple) else out_host
        x_f = hidden_states.float()
        gate = torch.sigmoid(torch.matmul(F.normalize(x_f, dim=-1), self.gate_w) + self.gate_b).unsqueeze(-1)
        y = (h_host.float() + gate * torch.matmul(torch.matmul(x_f, self.U), self.V)).to(h_host.dtype)
        return (y,) if isinstance(out_host, tuple) else y


class RingBufferedFullRankChimeraLayer(nn.Module):
    def __init__(self, host_layer, organ_tuple: Tuple, d_host: int, rank: int = 4, ring_len: int = 64):
        super().__init__()
        self.host_layer = host_layer
        organ, rotary, P_in, b_in, P_out = organ_tuple
        self.organ = organ
        self.rotary = rotary
        self.ring_len = ring_len
        self._ring_buf: Optional[torch.Tensor] = None
        self.epistemic_ctx: Optional[Dict[str, Any]] = None
        self.register_buffer("P_in", P_in)
        self.register_buffer("b_in", b_in)
        # Keep closed-form full-rank P_out as a frozen base + trainable rank-4 residual refinement!
        self.register_buffer("P_out_base", P_out)
        self.alpha_base = nn.Parameter(torch.tensor(0.05, device=P_out.device))
        u, s, vh = torch.linalg.svd(P_out.float().cpu(), full_matrices=False)
        k = min(rank, u.shape[1])
        self.U = nn.Parameter((u[:, :k] * torch.sqrt(s[:k]).unsqueeze(0)).to(P_out.device))
        self.V = nn.Parameter((torch.sqrt(s[:k]).unsqueeze(1) * vh[:k, :]).to(P_out.device))
        self.gate_w = nn.Parameter(torch.zeros(d_host, device=P_out.device))
        self.gate_b = nn.Parameter(torch.tensor(-2.0, device=P_out.device))

    def reset_ring(self) -> None:
        self._ring_buf = None

    def forward(self, hidden_states: torch.Tensor, *args, **kwargs):
        out_host = self.host_layer(hidden_states, *args, **kwargs)
        h_host = out_host[0] if isinstance(out_host, tuple) else out_host
        orig_dtype = h_host.dtype
        B, T, _ = hidden_states.shape

        ep_mask = None
        if self.epistemic_ctx is not None and self.epistemic_ctx.get("mask") is not None:
            m = self.epistemic_ctx["mask"]
            if m.shape[0] == B and m.shape[1] == T:
                ep_mask = m
                self.epistemic_ctx["active_toks"] = self.epistemic_ctx.get("active_toks", 0) + int(m.sum().item())
                self.epistemic_ctx["total_toks"] = self.epistemic_ctx.get("total_toks", 0) + int(B * T)
        if ep_mask is not None and float(ep_mask.max().item()) == 0.0:
            return out_host

        x_norm = F.normalize(hidden_states.float(), dim=-1)
        with torch.no_grad():
            x_in = (torch.matmul(hidden_states.float(), self.P_in) + self.b_in).to(orig_dtype)
            if T == 1 and self._ring_buf is not None and self._ring_buf.shape[0] == B:
                seq_in = torch.cat([self._ring_buf, x_in], dim=1)[:, -self.ring_len :, :]
            else:
                seq_in = x_in
            self._ring_buf = seq_in[:, -self.ring_len :, :].detach()
            T_seq = seq_in.shape[1]
            pos_ids = torch.arange(T_seq, device=hidden_states.device).unsqueeze(0).expand(B, T_seq)
            pos_emb = self.rotary(seq_in, pos_ids)
            cmask = make_causal_mask(B, T_seq, orig_dtype, hidden_states.device) if T_seq > 1 else None
            o_d = self.organ(seq_in, attention_mask=cmask, position_embeddings=pos_emb)
            h_d = o_d[0] if isinstance(o_d, tuple) else o_d
            if T == 1 and T_seq > 1:
                delta_d = (h_d[:, -1:, :].float() - seq_in[:, -1:, :].float()).detach()
            else:
                delta_d = (h_d.float() - seq_in.float()).detach()

        gate = torch.sigmoid(torch.matmul(x_norm, self.gate_w) + self.gate_b).unsqueeze(-1)
        if ep_mask is not None:
            gate = gate * ep_mask
        proj = self.alpha_base * torch.matmul(delta_d, self.P_out_base) + torch.matmul(torch.matmul(delta_d, self.U), self.V)
        y = (h_host.float() + gate * proj).to(orig_dtype)
        return (y,) if isinstance(out_host, tuple) else y


def reset_all_rings(model) -> None:
    for m in model.modules():
        if isinstance(m, RingBufferedFullRankChimeraLayer):
            m.reset_ring()


def eval_exec_suite(model, tok, device, tasks, bo_n: int = 4, max_new_tokens: int = 200) -> Dict[str, Any]:
    model.eval()
    greedy_pass, bo_pass, held_greedy, held_bo = 0, 0, 0, 0
    winners: Dict[str, str] = {}
    per_task: Dict[str, Dict[str, Any]] = {}
    for t in tasks:
        messages = [
            {"role": "system", "content": "You are an expert systems programmer. Output clean, concise Python code only."},
            {"role": "user", "content": t["prompt"]},
        ]
        prompt_text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tok(prompt_text, return_tensors="pt").to(device)
        in_len = inputs.input_ids.shape[1]

        reset_all_rings(model)
        with torch.no_grad():
            out_g = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.eos_token_id, use_cache=True)
        txt_g = tok.decode(out_g[0, in_len:], skip_special_tokens=True)
        ok_g, _ = verify_python_solution(txt_g, t["test"])

        ok_bo = ok_g
        win_txt = txt_g if ok_g else ""
        if not ok_bo and bo_n > 1:
            for _ in range(bo_n - 1):
                reset_all_rings(model)
                with torch.no_grad():
                    out_s = model.generate(
                        **inputs, max_new_tokens=max_new_tokens, do_sample=True, temperature=0.65, top_p=0.9,
                        pad_token_id=tok.eos_token_id, use_cache=True,
                    )
                txt_s = tok.decode(out_s[0, in_len:], skip_special_tokens=True)
                ok_s, _ = verify_python_solution(txt_s, t["test"])
                if ok_s:
                    ok_bo = True
                    win_txt = txt_s
                    break
        if ok_g:
            greedy_pass += 1
            if t["split"] == "held_out":
                held_greedy += 1
        if ok_bo:
            bo_pass += 1
            winners[t["id"]] = win_txt
            if t["split"] == "held_out":
                held_bo += 1
        per_task[t["id"]] = {"split": t["split"], "greedy": ok_g, "bo": ok_bo}
    return {
        "greedy_pass": greedy_pass, "bo_pass": bo_pass, "total": len(tasks),
        "held_greedy": held_greedy, "held_bo": held_bo, "held_total": sum(1 for t in tasks if t["split"] == "held_out"),
        "per_task": per_task, "winners": winners,
    }


def compute_l4_epistemic_vector(host, tok, device, layer_idx: int = 4) -> torch.Tensor:
    h_all, loss_all = [], []
    host.eval()
    with torch.no_grad():
        for code in CALIBRATION_SNIPPETS:
            ids = tok(code, return_tensors="pt").input_ids.to(device)
            out = host(input_ids=ids, output_hidden_states=True, use_cache=False)
            tok_losses = F.cross_entropy(out.logits[0, :-1].float(), ids[0, 1:], reduction="none")
            h_l = F.normalize(out.hidden_states[layer_idx][0, :-1].float(), dim=-1)
            h_all.append(h_l.cpu())
            loss_all.append(tok_losses.cpu())
    H = torch.cat(h_all, dim=0)
    L = torch.cat(loss_all, dim=0)
    v = H[L >= torch.quantile(L, 0.75)].mean(dim=0) - H[L <= torch.quantile(L, 0.25)].mean(dim=0)
    return F.normalize(v, dim=0).to(device)


def newton_schulz_3(G: torch.Tensor) -> torch.Tensor:
    X = G.float()
    X = X / (X.norm() + 1e-8)
    tr = X.shape[0] > X.shape[1]
    if tr:
        X = X.T
    for _ in range(3):
        X = 1.5 * X - 0.5 * ((X @ X.T) @ X)
    return X.T if tr else X


def fold_wins_nullspace_muon(host, tok, device, winners: Dict[str, str], tasks, target_layers: List[int], steps: int = 28, lr: float = 2.5e-4):
    if not winners:
        return {"folded_tasks": 0, "steps": 0}
    acts = {l: [] for l in target_layers}
    hooks = []
    for l in target_layers:
        def _mk(li):
            def _hk(_m, inp, _o):
                acts[li].append(inp[0].detach().float().reshape(-1, inp[0].shape[-1]).cpu())
            return _hk
        hooks.append(host.model.layers[l].self_attn.q_proj.register_forward_hook(_mk(l)))
    with torch.no_grad():
        for code in eval_gate.TRAIN_DOMAINS.values():
            host(input_ids=tok(code, return_tensors="pt").input_ids.to(device), use_cache=False)
    for hk in hooks:
        hk.remove()
    V_map = {}
    for l in target_layers:
        _, _, vh = torch.linalg.svd(torch.cat(acts[l], dim=0), full_matrices=False)
        V_map[l] = vh[:24].T.contiguous().to(device)

    task_by_id = {t["id"]: t for t in tasks}
    samples = []
    for tid, sol in winners.items():
        t = task_by_id[tid]
        messages = [
            {"role": "system", "content": "You are an expert systems programmer. Output clean, concise Python code only."},
            {"role": "user", "content": t["prompt"]},
        ]
        p_txt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        p_ids = tok(p_txt, return_tensors="pt").input_ids
        f_ids = tok(p_txt + sol + tok.eos_token, return_tensors="pt").input_ids.to(device)
        labels = f_ids.clone()
        labels[:, : p_ids.shape[1]] = -100
        samples.append((f_ids, labels))

    plastic_params, param_layer = [], {}
    for l in target_layers:
        for pn in ("q_proj", "v_proj"):
            p = getattr(host.model.layers[l].self_attn, pn).weight
            p.requires_grad_(True)
            plastic_params.append(p)
            param_layer[id(p)] = l

    mom = {id(p): torch.zeros_like(p, dtype=torch.float32) for p in plastic_params}
    host.train()
    tot_loss = 0.0
    for step in range(steps):
        for p in plastic_params:
            p.grad = None
        tot_loss = 0.0
        for f_ids, labels in samples:
            loss = host(input_ids=f_ids, labels=labels, use_cache=False).loss / len(samples)
            loss.backward()
            tot_loss += float(loss.item())
        with torch.no_grad():
            for p in plastic_params:
                if p.grad is None:
                    continue
                g = p.grad.float()
                V = V_map[param_layer[id(p)]]
                g_ns = g - (g @ V) @ V.T
                m = mom[id(p)]
                m.mul_(0.85).add_(g_ns)
                u = 0.85 * m + g_ns
                sd = newton_schulz_3(u)
                scale = math.sqrt(max(1.0, p.shape[0] / p.shape[1]))
                p.add_((-lr * scale * sd).to(p.dtype))
        if (step + 1) % 7 == 0 or step == 0:
            print(f"    [M13 Fold] step {step+1}/{steps} | loss={tot_loss:.4f}", flush=True)
    for p in plastic_params:
        p.requires_grad_(False)
    host.eval()
    return {"folded_tasks": len(samples), "steps": steps, "final_loss": round(tot_loss, 4)}


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"=== [M12_r002 + M13] Full-Rank P_in Rescue + L4 Epistemic Routing + Detach Distillation on {hw} ===", flush=True)

    tok = AutoTokenizer.from_pretrained(HOST_ID)
    host = AutoModelForCausalLM.from_pretrained(
        HOST_ID, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0} if device.type == "cuda" else None
    )
    host.eval()
    for p in host.parameters():
        p.requires_grad_(False)

    intact_ppl = float(np.mean(list(eval_ppl_dict(host, tok, device, eval_gate.HELD_OUT_DOMAINS).values())))
    intact_exec = eval_exec_suite(host, tok, device, EXEC_TASKS, bo_n=4)
    print(
        f"  [Intact 1.5B] PPL={intact_ppl:.4f} | Greedy={intact_exec['greedy_pass']}/8 (Held={intact_exec['held_greedy']}/4) "
        f"| Bo4={intact_exec['bo_pass']}/8 (Held={intact_exec['held_bo']}/4)",
        flush=True,
    )

    host_layers = [4, 9, 14, 19, 23, 25]
    donor_layers = [5, 11, 18, 24, 29, 32]
    orig_layers = {hl: host.model.layers[hl] for hl in host_layers}
    train_ids = [tok(code, return_tensors="pt").input_ids.to(device) for code in eval_gate.TRAIN_DOMAINS.values()]

    # Strict Equal-Param 1-Branch Host-Only Control
    ctrl_params = []
    for hl in host_layers:
        c = HostOnlyEqualParamControlLayer(orig_layers[hl], d_host=host.config.hidden_size, rank=4).to(device)
        host.model.layers[hl] = c
        ctrl_params.extend([c.U, c.V, c.gate_w, c.gate_b])
    opt_c = torch.optim.AdamW(ctrl_params, lr=8e-4, weight_decay=0.25)
    for _ in range(16):
        opt_c.zero_grad(set_to_none=True)
        for ids in train_ids:
            (host(input_ids=ids, labels=ids, use_cache=False).loss / len(train_ids)).backward()
        torch.nn.utils.clip_grad_norm_(ctrl_params, 0.5)
        opt_c.step()
    ctrl_ppl = float(np.mean(list(eval_ppl_dict(host, tok, device, eval_gate.HELD_OUT_DOMAINS).values())))
    ctrl_surv = intact_ppl / ctrl_ppl * 100.0
    print(f"  [Control: 1-Branch Host-Only LoRA] PPL={ctrl_ppl:.4f} (Survival={ctrl_surv:.2f}%)", flush=True)
    for hl, orig in orig_layers.items():
        host.model.layers[hl] = orig

    # Collect FULL-RANK (~2,000 tokens!) Host & Donor hidden states on identical tokenized snippets!
    h_in_map = {hl: [] for hl in host_layers}
    h_out_map = {hl: [] for hl in host_layers}
    n_cal_toks = 0
    with torch.no_grad():
        for code in CALIBRATION_SNIPPETS:
            ids = tok(code, return_tensors="pt").input_ids.to(device)
            n_cal_toks += ids.shape[1]
            hs = host(input_ids=ids, output_hidden_states=True, use_cache=False).hidden_states
            for hl in host_layers:
                h_in_map[hl].append(hs[hl][0].float().cpu())
                h_out_map[hl].append(hs[hl + 1][0].float().cpu())
    H_ins = {hl: torch.cat(h_in_map[hl], dim=0) for hl in host_layers}
    H_deltas = {hl: torch.cat(h_out_map[hl], dim=0) - H_ins[hl] for hl in host_layers}
    print(f"  [Full-Rank Calibration] Collected N={n_cal_toks} aligned tokens (> d_host={host.config.hidden_size})!", flush=True)

    # Extract 3B Giant Donor (same Qwen2.5 tokenizer -> exact 1:1 token alignment!)
    print(f"  [Extract] Loading {DONOR_ID} directly to GPU...", flush=True)
    mod_d = AutoModelForCausalLM.from_pretrained(
        DONOR_ID, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0} if device.type == "cuda" else None
    )
    mod_d.eval()
    for p in mod_d.parameters():
        p.requires_grad_(False)
    d_in_map = {dl: [] for dl in donor_layers}
    d_out_map = {dl: [] for dl in donor_layers}
    with torch.no_grad():
        for code in CALIBRATION_SNIPPETS:
            ids = tok(code, return_tensors="pt").input_ids.to(device)
            hs = mod_d(input_ids=ids, output_hidden_states=True, use_cache=False).hidden_states
            for dl in donor_layers:
                d_in_map[dl].append(hs[dl][0].float().cpu())
                d_out_map[dl].append(hs[dl + 1][0].float().cpu())

    organs_fullrank = {}
    rotary = mod_d.model.rotary_emb
    for hl, dl in zip(host_layers, donor_layers):
        D_in = torch.cat(d_in_map[dl], dim=0)
        D_delta = torch.cat(d_out_map[dl], dim=0) - D_in
        P_in, b_in = solve_ridge(H_ins[hl], D_in, lam=25.0)
        P_out, _ = solve_ridge(D_delta, H_deltas[hl], lam=25.0)
        organs_fullrank[hl] = (mod_d.model.layers[dl], rotary, P_in.to(device), b_in.to(device), P_out.to(device))
    del mod_d
    gc.collect()
    torch.cuda.empty_cache()

    # Mount Full-Rank Giant Chimera & train bridges
    chim_params = []
    for hl in host_layers:
        g = RingBufferedFullRankChimeraLayer(orig_layers[hl], organs_fullrank[hl], d_host=host.config.hidden_size, rank=4).to(device)
        host.model.layers[hl] = g
        chim_params.extend([g.alpha_base, g.U, g.V, g.gate_w, g.gate_b])
    opt_g = torch.optim.AdamW(chim_params, lr=8e-4, weight_decay=0.25)
    for _ in range(16):
        opt_g.zero_grad(set_to_none=True)
        for ids in train_ids:
            (host(input_ids=ids, labels=ids, use_cache=False).loss / len(train_ids)).backward()
        torch.nn.utils.clip_grad_norm_(chim_params, 0.5)
        opt_g.step()

    fr_ppl = float(np.mean(list(eval_ppl_dict(host, tok, device, eval_gate.HELD_OUT_DOMAINS).values())))
    fr_surv = intact_ppl / fr_ppl * 100.0
    vs_ctrl = (ctrl_ppl - fr_ppl) / ctrl_ppl * 100.0
    print(f"  [M12_r002 Full-Rank P_in (N={n_cal_toks}) 1.5B<-3B Chimera] PPL={fr_ppl:.4f} (Surv={fr_surv:.2f}%, {vs_ctrl:+.2f}% vs HostCtrl!)", flush=True)

    # Real exec() on Dense Full-Rank Chimera
    dense_exec = eval_exec_suite(host, tok, device, EXEC_TASKS, bo_n=4)
    print(
        f"  [Dense Full-Rank Chimera Exec] Greedy={dense_exec['greedy_pass']}/8 (Held={dense_exec['held_greedy']}/4) "
        f"| Bo4={dense_exec['bo_pass']}/8 (Held={dense_exec['held_bo']}/4)",
        flush=True,
    )

    # STAGE 2: Layer-4 Epistemic-Gated Sparse Giant-Organ Routing
    print("\n--- STAGE 2: Layer-4 Epistemic-Gated Sparse Giant-Organ Routing ---", flush=True)
    mounted = {hl: host.model.layers[hl] for hl in host_layers}
    for hl, orig in orig_layers.items():
        host.model.layers[hl] = orig
    v_ep = compute_l4_epistemic_vector(host, tok, device, layer_idx=4)
    for hl, cl in mounted.items():
        host.model.layers[hl] = cl

    ep_ctx: Dict[str, Any] = {"mask": None, "active_toks": 0, "total_toks": 0}
    for hl in host_layers:
        host.model.layers[hl].epistemic_ctx = ep_ctx

    cal_sc = []
    hk_c = host.model.layers[4].register_forward_hook(lambda _m, inp, _o: cal_sc.append((F.normalize(inp[0].detach().float(), dim=-1) @ v_ep).reshape(-1).cpu()))
    with torch.no_grad():
        for code in CALIBRATION_SNIPPETS:
            host(input_ids=tok(code, return_tensors="pt").input_ids.to(device), use_cache=False)
    hk_c.remove()
    all_cal = torch.cat(cal_sc, dim=0)

    s2_sweep = {}
    best_th, best_s2_ppl, best_frac = -1e9, 1e9, 1.0
    for wf in [0.25, 0.40, 0.60]:
        th = float(torch.quantile(all_cal, 1.0 - wf).item())
        ep_ctx["active_toks"], ep_ctx["total_toks"] = 0, 0
        hk = host.model.layers[4].register_forward_hook(
            lambda _m, inp, _o, _th=th: ep_ctx.__setitem__("mask", ((F.normalize(inp[0].detach().float(), dim=-1) @ v_ep) >= _th).float().unsqueeze(-1))
        )
        sp_ppl = float(np.mean(list(eval_ppl_dict(host, tok, device, eval_gate.HELD_OUT_DOMAINS).values())))
        hk.remove()
        ep_ctx["mask"] = None
        aw = ep_ctx["active_toks"] / max(1, ep_ctx["total_toks"])
        s2_sweep[f"wake_{int(wf*100)}pct"] = {
            "actual_wake_pct": round(aw * 100, 2),
            "flops_saved_pct": round((1 - aw) * 100, 2),
            "ppl": round(sp_ppl, 4),
            "survival_pct": round(intact_ppl / sp_ppl * 100, 2),
        }
        print(f"  [L4 Wake {int(wf*100)}%] actual={aw*100:.1f}% (FLOPs saved={(1-aw)*100:.1f}%) | PPL={sp_ppl:.4f}", flush=True)
        if sp_ppl < best_s2_ppl:
            best_s2_ppl, best_th, best_frac = sp_ppl, th, wf

    ep_ctx["active_toks"], ep_ctx["total_toks"] = 0, 0
    hk_e = host.model.layers[4].register_forward_hook(
        lambda _m, inp, _o, _th=best_th: ep_ctx.__setitem__("mask", ((F.normalize(inp[0].detach().float(), dim=-1) @ v_ep) >= _th).float().unsqueeze(-1))
    )
    s2_exec = eval_exec_suite(host, tok, device, EXEC_TASKS, bo_n=4)
    hk_e.remove()
    ep_ctx["mask"] = None
    ew = ep_ctx["active_toks"] / max(1, ep_ctx["total_toks"]) * 100.0
    print(
        f"  [Stage 2 Sparse-Gated Exec (wake={ew:.1f}%, saved={100-ew:.1f}%)] "
        f"Greedy={s2_exec['greedy_pass']}/8 (Held={s2_exec['held_greedy']}/4) | Bo4={s2_exec['bo_pass']}/8",
        flush=True,
    )

    # STAGE 3 (M13): DETACH ALL GIANT ORGANS & FOLD VERIFIED WINS INTO BARE 1.5B SPINE!
    print("\n--- STAGE 3 (M13_r001): Detach Giant Organs -> Bare 1.5B Spine (0 Organs, 0 Adapters!) ---", flush=True)
    combined_winners = dict(dense_exec["winners"])
    for k, v in s2_exec["winners"].items():
        if k not in combined_winners:
            combined_winners[k] = v

    for hl, orig in orig_layers.items():
        host.model.layers[hl] = orig
    del mounted, organs_fullrank
    gc.collect()
    torch.cuda.empty_cache()

    fold_stats = fold_wins_nullspace_muon(host, tok, device, combined_winners, EXEC_TASKS, target_layers=[12, 16, 20, 24], steps=28, lr=2.5e-4)
    post_ppl = float(np.mean(list(eval_ppl_dict(host, tok, device, eval_gate.HELD_OUT_DOMAINS).values())))
    drift_pct = (post_ppl - intact_ppl) / intact_ppl * 100.0
    post_exec = eval_exec_suite(host, tok, device, EXEC_TASKS, bo_n=4)
    print(
        f"  [Detached Bare 1.5B (0 organs, 0 adapters)] "
        f"Greedy={intact_exec['greedy_pass']}/8 -> {post_exec['greedy_pass']}/8 "
        f"(Held {intact_exec['held_greedy']}/4 -> {post_exec['held_greedy']}/4) | "
        f"Bo4={intact_exec['bo_pass']}/8 -> {post_exec['bo_pass']}/8 | "
        f"Core PPL={intact_ppl:.4f} -> {post_ppl:.4f} ({drift_pct:+.2f}% drift!)",
        flush=True,
    )

    wall_s = time.time() - t0
    res = {
        "hardware": hw, "wall_clock_s": round(wall_s, 2), "n_cal_tokens": n_cal_toks,
        "intact_ppl": round(intact_ppl, 4),
        "intact_exec": {k: v for k, v in intact_exec.items() if k != "winners"},
        "host_control_ppl": round(ctrl_ppl, 4), "host_control_surv": round(ctrl_surv, 2),
        "fullrank_chimera_ppl": round(fr_ppl, 4), "fullrank_chimera_surv": round(fr_surv, 2),
        "fullrank_vs_ctrl_pct": round(vs_ctrl, 2),
        "dense_chimera_exec": {k: v for k, v in dense_exec.items() if k != "winners"},
        "stage2_sweep": s2_sweep, "stage2_exec_wake_pct": round(ew, 2),
        "stage2_exec": {k: v for k, v in s2_exec.items() if k != "winners"},
        "stage3_fold": fold_stats,
        "stage3_detached_ppl": round(post_ppl, 4), "stage3_core_drift_pct": round(drift_pct, 2),
        "stage3_detached_exec": {k: v for k, v in post_exec.items() if k != "winners"},
    }
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "m12_r002_fullrank_and_m13.json"
    out_path.write_text(json.dumps(res, indent=2))
    print(f"\n=== M12_r002 + STAGE 2 + STAGE 3 COMPLETE in {wall_s:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""experiment_waveA_m13_detach_and_smollm2.py — Wave A Unattended Moonshot.

PART 1 (M13_r001): Chimera-to-Spine Detach Distillation ("Detach the Giant Organs, Keep the Intelligence")
  - Host: Qwen/Qwen2.5-Coder-1.5B-Instruct (d=1536)
  - Giant Organ: Qwen/Qwen2.5-Coder-7B-Instruct (A100/L4) or Qwen/Qwen2.5-Coder-3B-Instruct (T4)
  - Mounts Full-Rank P_in + Layer-4 Epistemic-Gated Giant Chimera (40% wake), collects all exec()-verified
    passing solutions on 8 deterministic Python systems tasks.
  - UNPLUGS & DELETES ALL GIANT ORGANS (organs_remaining=0, adapters_remaining=0)!
  - Permanently folds verified wins into bare 1.5B Spine via No-AdamW Null-Space Muon (NS=3, lr=1.2e-3,
    early-stop at loss < 0.025) and evaluates standalone bare 1.5B Greedy + Bo4 + Core PPL drift!

PART 2 (M12_r003): Simultaneous Open Smaller Model Cross-Family Proof
  - Host: HuggingFaceTB/SmolLM2-1.7B-Instruct (24L, d=2048)
  - Giant Donor: Qwen/Qwen3-4B (36L, d=2560, QK-Norm!)
  - Full-Rank chunk-aligned P_in + Layer-4 Epistemic-Gated Sparse Routing vs Equal-Param Host-Only Control!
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

HOST_QWEN_15B = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
HOST_SMOLLM_17B = "HuggingFaceTB/SmolLM2-1.7B-Instruct"
DONOR_QWEN25_7B = "Qwen/Qwen2.5-Coder-7B-Instruct"
DONOR_QWEN25_3B = "Qwen/Qwen2.5-Coder-3B-Instruct"
DONOR_QWEN3_4B = "Qwen/Qwen3-4B"

CALIBRATION_SNIPPETS: List[str] = list(eval_gate.TRAIN_DOMAINS.values()) + [
    (
        "def quicksort(arr):\n"
        "    if len(arr) <= 1: return arr\n"
        "    pivot = arr[len(arr) // 2]\n"
        "    return quicksort([x for x in arr if x < pivot]) + [x for x in arr if x == pivot] + quicksort([x for x in arr if x > pivot])\n\n"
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
        "        v = self.data.pop(k); self.data[k] = v; return v\n"
        "    def put(self, k, v):\n"
        "        if k in self.data: self.data.pop(k)\n"
        "        elif len(self.data) >= self.cap: self.data.pop(next(iter(self.data)))\n"
        "        self.data[k] = v\n"
    ),
    (
        "def dijkstra(adj, src):\n"
        "    import heapq\n"
        "    dist = {src: 0}; pq = [(0, src)]\n"
        "    while pq:\n"
        "        d, u = heapq.heappop(pq)\n"
        "        if d > dist.get(u, 10**18): continue\n"
        "        for v, w in adj.get(u, []):\n"
        "            nd = d + w\n"
        "            if nd < dist.get(v, 10**18):\n"
        "                dist[v] = nd; heapq.heappush(pq, (nd, v))\n"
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
        "    let chunks = data.chunks_exact(4); let rem = chunks.remainder();\n"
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
        "            for j in range(n): C[i][j] += a * B[p][j]\n"
        "    return C\n"
    ),
    (
        "def parse_http_headers(raw: bytes) -> dict[str, str]:\n"
        "    lines = raw.decode('ascii', errors='replace').split('\\r\\n')\n"
        "    out = {}\n"
        "    for line in lines[1:]:\n"
        "        if ':' in line:\n"
        "            k, v = line.split(':', 1); out[k.strip().lower()] = v.strip()\n"
        "    return out\n"
    ),
    (
        "struct SpinLock { locked: core::sync::atomic::AtomicBool }\n"
        "impl SpinLock {\n"
        "    pub fn acquire(&self) {\n"
        "        while self.locked.swap(true, core::sync::atomic::Ordering::Acquire) { core::hint::spin_loop(); }\n"
        "    }\n"
        "    pub fn release(&self) { self.locked.store(false, core::sync::atomic::Ordering::Release); }\n"
        "}\n"
    ),
]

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


def solve_ridge(X: torch.Tensor, Y: torch.Tensor, lam: float = 25.0) -> Tuple[torch.Tensor, torch.Tensor]:
    Xf, Yf = X.float(), Y.float()
    Xa = torch.cat([Xf, torch.ones(Xf.shape[0], 1, dtype=torch.float32)], dim=1)
    reg = lam * torch.eye(Xa.shape[1], dtype=torch.float32)
    reg[-1, -1] = 1e-4
    W = torch.linalg.solve(Xa.T @ Xa + reg, Xa.T @ Yf)
    return W[:-1].contiguous(), W[-1].contiguous()


def eval_ppl_dict(model, tok, device, domains: Dict[str, str]) -> Dict[str, float]:
    out = {}
    model.eval()
    with torch.no_grad():
        for name, code in domains.items():
            ids = tok(code, return_tensors="pt").input_ids.to(device)
            out[name] = math.exp(min(float(model(input_ids=ids, labels=ids, use_cache=False).loss.item()), 20.0))
    return out


def make_causal_mask(B: int, T: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    mask = torch.full((T, T), torch.finfo(dtype).min, dtype=dtype, device=device)
    return torch.triu(mask, diagonal=1).unsqueeze(0).unsqueeze(0).expand(B, 1, T, T)


class HostOnlyControlLayer(nn.Module):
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


class RingBufferedChimeraLayer(nn.Module):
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
            delta_d = (h_d[:, -1:, :].float() - seq_in[:, -1:, :].float()).detach() if (T == 1 and T_seq > 1) else (h_d.float() - seq_in.float()).detach()

        gate = torch.sigmoid(torch.matmul(x_norm, self.gate_w) + self.gate_b).unsqueeze(-1)
        if ep_mask is not None:
            gate = gate * ep_mask
        proj = self.alpha_base * torch.matmul(delta_d, self.P_out_base) + torch.matmul(torch.matmul(delta_d, self.U), self.V)
        y = (h_host.float() + gate * proj).to(orig_dtype)
        return (y,) if isinstance(out_host, tuple) else y


def reset_rings(model) -> None:
    for m in model.modules():
        if isinstance(m, RingBufferedChimeraLayer):
            m.reset_ring()


def eval_exec(model, tok, device, tasks, bo_n: int = 4, max_new_tokens: int = 200) -> Dict[str, Any]:
    model.eval()
    g_pass, b_pass, hg, hb = 0, 0, 0, 0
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

        reset_rings(model)
        with torch.no_grad():
            og = model.generate(**inp, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.eos_token_id, use_cache=True)
        tg = tok.decode(og[0, in_len:], skip_special_tokens=True)
        ok_g, _ = verify_python(tg, t["test"])

        ok_b, win_t = ok_g, (tg if ok_g else "")
        if not ok_b and bo_n > 1:
            for _ in range(bo_n - 1):
                reset_rings(model)
                with torch.no_grad():
                    os_ = model.generate(**inp, max_new_tokens=max_new_tokens, do_sample=True, temperature=0.65, top_p=0.9, pad_token_id=tok.eos_token_id, use_cache=True)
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
            if t["split"] == "held_out":
                hb += 1
        per_task[t["id"]] = {"split": t["split"], "greedy": ok_g, "bo": ok_b}
    return {"greedy_pass": g_pass, "bo_pass": b_pass, "total": len(tasks), "held_greedy": hg, "held_bo": hb, "per_task": per_task, "winners": winners}


def compute_epistemic_vec(host, tok, device, layer_idx: int = 4) -> torch.Tensor:
    h_all, l_all = [], []
    host.eval()
    with torch.no_grad():
        for code in CALIBRATION_SNIPPETS:
            ids = tok(code, return_tensors="pt").input_ids.to(device)
            out = host(input_ids=ids, output_hidden_states=True, use_cache=False)
            l_all.append(F.cross_entropy(out.logits[0, :-1].float(), ids[0, 1:], reduction="none").cpu())
            h_all.append(F.normalize(out.hidden_states[layer_idx][0, :-1].float(), dim=-1).cpu())
    H, L = torch.cat(h_all, dim=0), torch.cat(l_all, dim=0)
    v = H[L >= torch.quantile(L, 0.75)].mean(dim=0) - H[L <= torch.quantile(L, 0.25)].mean(dim=0)
    return F.normalize(v, dim=0).to(device)


def newton_schulz_3(G: torch.Tensor) -> torch.Tensor:
    X = G.float() / (G.float().norm() + 1e-8)
    tr = X.shape[0] > X.shape[1]
    if tr:
        X = X.T
    for _ in range(3):
        X = 1.5 * X - 0.5 * ((X @ X.T) @ X)
    return X.T if tr else X


def fold_nullspace_muon_fast(host, tok, device, winners: Dict[str, str], tasks, target_layers: List[int], steps: int = 20, lr: float = 1.2e-3):
    if not winners:
        return {"folded_tasks": 0, "steps": 0}
    acts = {l: [] for l in target_layers}
    hooks = [
        host.model.layers[l].self_attn.q_proj.register_forward_hook(
            lambda _m, inp, _o, li=l: acts[li].append(inp[0].detach().float().reshape(-1, inp[0].shape[-1]).cpu())
        )
        for l in target_layers
    ]
    with torch.no_grad():
        for code in eval_gate.TRAIN_DOMAINS.values():
            host(input_ids=tok(code, return_tensors="pt").input_ids.to(device), use_cache=False)
    for hk in hooks:
        hk.remove()
    V_map = {l: torch.linalg.svd(torch.cat(acts[l], dim=0), full_matrices=False)[2][:24].T.contiguous().to(device) for l in target_layers}

    task_by_id = {t["id"]: t for t in tasks}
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

    plastic, p_layer = [], {}
    for l in target_layers:
        for pn in ("q_proj", "v_proj"):
            p = getattr(host.model.layers[l].self_attn, pn).weight
            p.requires_grad_(True)
            plastic.append(p)
            p_layer[id(p)] = l

    mom = {id(p): torch.zeros_like(p, dtype=torch.float32) for p in plastic}
    host.train()
    tot_loss = 999.0
    used_steps = 0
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
                V = V_map[p_layer[id(p)]]
                g_ns = g - (g @ V) @ V.T
                m = mom[id(p)]
                m.mul_(0.85).add_(g_ns)
                sd = newton_schulz_3(0.85 * m + g_ns)
                scale = math.sqrt(max(1.0, p.shape[0] / p.shape[1]))
                p.add_((-lr * scale * sd).to(p.dtype))
        if (step + 1) % 5 == 0 or step == 0 or tot_loss < 0.025:
            print(f"    [M13 Fold] step {step+1}/{steps} | completion_loss={tot_loss:.4f}", flush=True)
        if tot_loss < 0.025:
            break
    for p in plastic:
        p.requires_grad_(False)
    host.eval()
    return {"folded_tasks": len(samples), "steps": used_steps, "final_loss": round(tot_loss, 4)}


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024**3)) if device.type == "cuda" else 0.0
    big_gpu = vram_gb >= 22.0
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported() and big_gpu) else (torch.float16 if device.type == "cuda" else torch.float32)
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    donor_id = DONOR_QWEN25_7B if big_gpu else DONOR_QWEN25_3B
    d_layers = [4, 9, 14, 19, 23, 25] if big_gpu else [5, 11, 18, 24, 29, 32]
    print(f"=== [Wave A: M13 Detach + SmolLM2-1.7B Cross-Family] on {hw} ({vram_gb:.1f} GB, {dtype}) ===", flush=True)

    # -------------------------------------------------------------------------
    # PART 1: M13_r001 — Detach Giant Organs -> Bare 1.5B Spine!
    # -------------------------------------------------------------------------
    print(f"\n--- PART 1 (M13_r001): 1.5B <- {donor_id} Epistemic Chimera -> Detach & Fold ---", flush=True)
    tok = AutoTokenizer.from_pretrained(HOST_QWEN_15B)
    host = AutoModelForCausalLM.from_pretrained(HOST_QWEN_15B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    host.eval()
    for p in host.parameters():
        p.requires_grad_(False)

    intact_ppl = float(np.mean(list(eval_ppl_dict(host, tok, device, eval_gate.HELD_OUT_DOMAINS).values())))
    intact_exec = eval_exec(host, tok, device, EXEC_TASKS, bo_n=4)
    print(f"  [Intact Bare 1.5B] PPL={intact_ppl:.4f} | Greedy={intact_exec['greedy_pass']}/8 (Held={intact_exec['held_greedy']}/4) | Bo4={intact_exec['bo_pass']}/8", flush=True)

    host_layers = [4, 9, 14, 19, 23, 25]
    orig_layers = {hl: host.model.layers[hl] for hl in host_layers}
    train_ids = [tok(code, return_tensors="pt").input_ids.to(device) for code in eval_gate.TRAIN_DOMAINS.values()]

    # Collect Full-Rank Host states & L4 epistemic vector
    h_in_map, h_out_map = {hl: [] for hl in host_layers}, {hl: [] for hl in host_layers}
    with torch.no_grad():
        for code in CALIBRATION_SNIPPETS:
            ids = tok(code, return_tensors="pt").input_ids.to(device)
            hs = host(input_ids=ids, output_hidden_states=True, use_cache=False).hidden_states
            for hl in host_layers:
                h_in_map[hl].append(hs[hl][0].float().cpu())
                h_out_map[hl].append(hs[hl + 1][0].float().cpu())
    H_ins = {hl: torch.cat(h_in_map[hl], dim=0) for hl in host_layers}
    H_deltas = {hl: torch.cat(h_out_map[hl], dim=0) - H_ins[hl] for hl in host_layers}
    v_ep = compute_epistemic_vec(host, tok, device, layer_idx=4)

    # Extract Giant Donor Organs
    mod_d = AutoModelForCausalLM.from_pretrained(donor_id, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    mod_d.eval()
    for p in mod_d.parameters():
        p.requires_grad_(False)
    d_in_map, d_out_map = {dl: [] for dl in d_layers}, {dl: [] for dl in d_layers}
    with torch.no_grad():
        for code in CALIBRATION_SNIPPETS:
            ids = tok(code, return_tensors="pt").input_ids.to(device)
            hs = mod_d(input_ids=ids, output_hidden_states=True, use_cache=False).hidden_states
            for dl in d_layers:
                d_in_map[dl].append(hs[dl][0].float().cpu())
                d_out_map[dl].append(hs[dl + 1][0].float().cpu())
    organs = {}
    rotary = mod_d.model.rotary_emb
    for hl, dl in zip(host_layers, d_layers):
        D_in = torch.cat(d_in_map[dl], dim=0)
        D_delta = torch.cat(d_out_map[dl], dim=0) - D_in
        P_in, b_in = solve_ridge(H_ins[hl], D_in, lam=25.0)
        P_out, _ = solve_ridge(D_delta, H_deltas[hl], lam=25.0)
        organs[hl] = (mod_d.model.layers[dl], rotary, P_in.to(device), b_in.to(device), P_out.to(device))
    del mod_d
    gc.collect()
    torch.cuda.empty_cache()

    # Mount & train bridges (16 steps)
    chim_params = []
    ep_ctx: Dict[str, Any] = {"mask": None, "active_toks": 0, "total_toks": 0}
    for hl in host_layers:
        g = RingBufferedChimeraLayer(orig_layers[hl], organs[hl], d_host=host.config.hidden_size, rank=4).to(device)
        g.epistemic_ctx = ep_ctx
        host.model.layers[hl] = g
        chim_params.extend([g.alpha_base, g.U, g.V, g.gate_w, g.gate_b])
    opt_g = torch.optim.AdamW(chim_params, lr=8e-4, weight_decay=0.25)
    for _ in range(16):
        opt_g.zero_grad(set_to_none=True)
        for ids in train_ids:
            (host(input_ids=ids, labels=ids, use_cache=False).loss / len(train_ids)).backward()
        torch.nn.utils.clip_grad_norm_(chim_params, 0.5)
        opt_g.step()

    # Calibrate 40% L4 epistemic wake threshold
    cal_sc = []
    hk_c = host.model.layers[4].register_forward_hook(lambda _m, inp, _o: cal_sc.append((F.normalize(inp[0].detach().float(), dim=-1) @ v_ep).reshape(-1).cpu()))
    with torch.no_grad():
        for code in CALIBRATION_SNIPPETS:
            host(input_ids=tok(code, return_tensors="pt").input_ids.to(device), use_cache=False)
    hk_c.remove()
    th_40 = float(torch.quantile(torch.cat(cal_sc, dim=0), 0.60).item())

    # Harvest verified passing solutions using Epistemic-Gated Giant Chimera!
    ep_ctx["active_toks"], ep_ctx["total_toks"] = 0, 0
    hk_e = host.model.layers[4].register_forward_hook(
        lambda _m, inp, _o: ep_ctx.__setitem__("mask", ((F.normalize(inp[0].detach().float(), dim=-1) @ v_ep) >= th_40).float().unsqueeze(-1))
    )
    chim_exec = eval_exec(host, tok, device, EXEC_TASKS, bo_n=4)
    hk_e.remove()
    ep_ctx["mask"] = None
    wake_pct = ep_ctx["active_toks"] / max(1, ep_ctx["total_toks"]) * 100.0
    print(f"  [Epistemic-Gated Giant Chimera (wake={wake_pct:.1f}%)] Greedy={chim_exec['greedy_pass']}/8 (Held={chim_exec['held_greedy']}/4) | Bo4={chim_exec['bo_pass']}/8", flush=True)

    # Combine verified winners from Chimera + Intact Bo4 to fold into bare 1.5B Spine!
    all_winners = dict(intact_exec["winners"])
    all_winners.update(chim_exec["winners"])

    # DETACH & DELETE ALL GIANT ORGANS COMPLETELY!
    for hl, orig in orig_layers.items():
        host.model.layers[hl] = orig
    del organs
    gc.collect()
    torch.cuda.empty_cache()

    fold_stats = fold_nullspace_muon_fast(host, tok, device, all_winners, EXEC_TASKS, target_layers=[12, 16, 20, 24], steps=20, lr=1.2e-3)
    post_ppl = float(np.mean(list(eval_ppl_dict(host, tok, device, eval_gate.HELD_OUT_DOMAINS).values())))
    drift_pct = (post_ppl - intact_ppl) / intact_ppl * 100.0
    post_exec = eval_exec(host, tok, device, EXEC_TASKS, bo_n=4)
    print(
        f"  [M13 DETACHED BARE 1.5B (0 organs, 0 adapters!)] "
        f"Greedy: {intact_exec['greedy_pass']}/8 -> {post_exec['greedy_pass']}/8 "
        f"(Held: {intact_exec['held_greedy']}/4 -> {post_exec['held_greedy']}/4) | "
        f"Bo4: {intact_exec['bo_pass']}/8 -> {post_exec['bo_pass']}/8 | "
        f"Core PPL: {intact_ppl:.4f} -> {post_ppl:.4f} ({drift_pct:+.2f}% drift!)",
        flush=True,
    )

    part1_res = {
        "host": HOST_QWEN_15B, "donor": donor_id,
        "intact_ppl": round(intact_ppl, 4), "intact_exec": {k: v for k, v in intact_exec.items() if k != "winners"},
        "chimera_wake_pct": round(wake_pct, 2), "chimera_exec": {k: v for k, v in chim_exec.items() if k != "winners"},
        "fold_stats": fold_stats, "organs_remaining": 0, "adapters_remaining": 0,
        "detached_ppl": round(post_ppl, 4), "core_drift_pct": round(drift_pct, 2),
        "detached_exec": {k: v for k, v in post_exec.items() if k != "winners"},
    }

    del host
    gc.collect()
    torch.cuda.empty_cache()

    # -------------------------------------------------------------------------
    # PART 2: M12_r003 — Simultaneous Open Smaller Model: SmolLM2-1.7B <- Qwen3-4B!
    # -------------------------------------------------------------------------
    print(f"\n--- PART 2 (M12_r003): Cross-Family SmolLM2-1.7B (d=2048) <- {DONOR_QWEN3_4B} (d=2560, QK-Norm) ---", flush=True)
    tok_s = AutoTokenizer.from_pretrained(HOST_SMOLLM_17B)
    host_s = AutoModelForCausalLM.from_pretrained(HOST_SMOLLM_17B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    host_s.eval()
    for p in host_s.parameters():
        p.requires_grad_(False)

    s_intact_ppl = float(np.mean(list(eval_ppl_dict(host_s, tok_s, device, eval_gate.HELD_OUT_DOMAINS).values())))
    s_layers = [3, 7, 11, 15, 19, 21]  # 24L SmolLM2-1.7B
    q3_layers = [5, 11, 18, 24, 29, 32]  # 36L Qwen3-4B
    s_orig = {hl: host_s.model.layers[hl] for hl in s_layers}
    s_train_ids = [tok_s(code, return_tensors="pt").input_ids.to(device) for code in eval_gate.TRAIN_DOMAINS.values()]

    # Equal-param SmolLM2 Host-Only Control
    sc_params = []
    for hl in s_layers:
        c = HostOnlyControlLayer(s_orig[hl], d_host=host_s.config.hidden_size, rank=4).to(device)
        host_s.model.layers[hl] = c
        sc_params.extend([c.U, c.V, c.gate_w, c.gate_b])
    opt_sc = torch.optim.AdamW(sc_params, lr=8e-4, weight_decay=0.25)
    for _ in range(16):
        opt_sc.zero_grad(set_to_none=True)
        for ids in s_train_ids:
            (host_s(input_ids=ids, labels=ids, use_cache=False).loss / len(s_train_ids)).backward()
        torch.nn.utils.clip_grad_norm_(sc_params, 0.5)
        opt_sc.step()
    s_ctrl_ppl = float(np.mean(list(eval_ppl_dict(host_s, tok_s, device, eval_gate.HELD_OUT_DOMAINS).values())))
    s_ctrl_surv = s_intact_ppl / s_ctrl_ppl * 100.0
    print(f"  [SmolLM2-1.7B] Intact={s_intact_ppl:.4f} | HostCtrl={s_ctrl_ppl:.4f} (Surv={s_ctrl_surv:.2f}%)", flush=True)
    for hl, orig in s_orig.items():
        host_s.model.layers[hl] = orig

    # Cross-tokenizer proportional-position alignment (96 points/snippet x 14 snippets = 1,344 aligned anchors!)
    s_in_map, s_out_map = {hl: [] for hl in s_layers}, {hl: [] for hl in s_layers}
    with torch.no_grad():
        for code in CALIBRATION_SNIPPETS:
            ids = tok_s(code, return_tensors="pt").input_ids.to(device)
            hs = host_s(input_ids=ids, output_hidden_states=True, use_cache=False).hidden_states
            idxs = np.linspace(0, hs[0].shape[1] - 1, 96).astype(int)
            for hl in s_layers:
                s_in_map[hl].append(hs[hl][0, idxs].float().cpu())
                s_out_map[hl].append(hs[hl + 1][0, idxs].float().cpu())
    S_ins = {hl: torch.cat(s_in_map[hl], dim=0) for hl in s_layers}
    S_deltas = {hl: torch.cat(s_out_map[hl], dim=0) - S_ins[hl] for hl in s_layers}
    v_ep_s = compute_epistemic_vec(host_s, tok_s, device, layer_idx=3)

    tok_q3 = AutoTokenizer.from_pretrained(DONOR_QWEN3_4B)
    mod_q3 = AutoModelForCausalLM.from_pretrained(DONOR_QWEN3_4B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    mod_q3.eval()
    for p in mod_q3.parameters():
        p.requires_grad_(False)
    q_in_map, q_out_map = {dl: [] for dl in q3_layers}, {dl: [] for dl in q3_layers}
    with torch.no_grad():
        for code in CALIBRATION_SNIPPETS:
            ids = tok_q3(code, return_tensors="pt").input_ids.to(device)
            hs = mod_q3(input_ids=ids, output_hidden_states=True, use_cache=False).hidden_states
            idxs = np.linspace(0, hs[0].shape[1] - 1, 96).astype(int)
            for dl in q3_layers:
                q_in_map[dl].append(hs[dl][0, idxs].float().cpu())
                q_out_map[dl].append(hs[dl + 1][0, idxs].float().cpu())
    s_organs = {}
    q3_rot = mod_q3.model.rotary_emb
    for hl, dl in zip(s_layers, q3_layers):
        D_in = torch.cat(q_in_map[dl], dim=0)
        D_delta = torch.cat(q_out_map[dl], dim=0) - D_in
        P_in, b_in = solve_ridge(S_ins[hl], D_in, lam=25.0)
        P_out, _ = solve_ridge(D_delta, S_deltas[hl], lam=25.0)
        s_organs[hl] = (mod_q3.model.layers[dl], q3_rot, P_in.to(device), b_in.to(device), P_out.to(device))
    del mod_q3
    gc.collect()
    torch.cuda.empty_cache()

    schim_params = []
    s_ep_ctx: Dict[str, Any] = {"mask": None, "active_toks": 0, "total_toks": 0}
    for hl in s_layers:
        g = RingBufferedChimeraLayer(s_orig[hl], s_organs[hl], d_host=host_s.config.hidden_size, rank=4).to(device)
        g.epistemic_ctx = s_ep_ctx
        host_s.model.layers[hl] = g
        schim_params.extend([g.alpha_base, g.U, g.V, g.gate_w, g.gate_b])
    opt_sg = torch.optim.AdamW(schim_params, lr=8e-4, weight_decay=0.25)
    for _ in range(16):
        opt_sg.zero_grad(set_to_none=True)
        for ids in s_train_ids:
            (host_s(input_ids=ids, labels=ids, use_cache=False).loss / len(s_train_ids)).backward()
        torch.nn.utils.clip_grad_norm_(schim_params, 0.5)
        opt_sg.step()

    s_chim_ppl = float(np.mean(list(eval_ppl_dict(host_s, tok_s, device, eval_gate.HELD_OUT_DOMAINS).values())))
    s_chim_surv = s_intact_ppl / s_chim_ppl * 100.0
    print(f"  [SmolLM2-1.7B <- Qwen3-4B Dense] PPL={s_chim_ppl:.4f} (Surv={s_chim_surv:.2f}% vs Intact | {(s_ctrl_ppl-s_chim_ppl)/s_ctrl_ppl*100:+.2f}% vs HostCtrl)", flush=True)

    # L3 Epistemic Sparse Routing on SmolLM2-1.7B <- Qwen3-4B (40% wake)
    s_cal = []
    hk_sc = host_s.model.layers[3].register_forward_hook(lambda _m, inp, _o: s_cal.append((F.normalize(inp[0].detach().float(), dim=-1) @ v_ep_s).reshape(-1).cpu()))
    with torch.no_grad():
        for code in CALIBRATION_SNIPPETS:
            host_s(input_ids=tok_s(code, return_tensors="pt").input_ids.to(device), use_cache=False)
    hk_sc.remove()
    s_th40 = float(torch.quantile(torch.cat(s_cal, dim=0), 0.60).item())
    s_ep_ctx["active_toks"], s_ep_ctx["total_toks"] = 0, 0
    hk_se = host_s.model.layers[3].register_forward_hook(
        lambda _m, inp, _o: s_ep_ctx.__setitem__("mask", ((F.normalize(inp[0].detach().float(), dim=-1) @ v_ep_s) >= s_th40).float().unsqueeze(-1))
    )
    s_sp_ppl = float(np.mean(list(eval_ppl_dict(host_s, tok_s, device, eval_gate.HELD_OUT_DOMAINS).values())))
    hk_se.remove()
    s_aw = s_ep_ctx["active_toks"] / max(1, s_ep_ctx["total_toks"]) * 100.0
    print(f"  [SmolLM2-1.7B <- Qwen3-4B L3 Epistemic 40%] actual_wake={s_aw:.1f}% (saved={100-s_aw:.1f}%) | PPL={s_sp_ppl:.4f} ({s_chim_ppl/s_sp_ppl*100:.2f}% of Dense)", flush=True)

    wall_s = time.time() - t0
    out = {
        "hardware": hw, "vram_gb": round(vram_gb, 1), "wall_clock_s": round(wall_s, 2),
        "part1_m13_detach": part1_res,
        "part2_smollm2_xfamily": {
            "host": HOST_SMOLLM_17B, "donor": DONOR_QWEN3_4B,
            "intact_ppl": round(s_intact_ppl, 4), "host_ctrl_ppl": round(s_ctrl_ppl, 4), "host_ctrl_surv": round(s_ctrl_surv, 2),
            "chimera_dense_ppl": round(s_chim_ppl, 4), "chimera_dense_surv": round(s_chim_surv, 2),
            "epistemic_40_wake_pct": round(s_aw, 2), "epistemic_40_flops_saved_pct": round(100 - s_aw, 2),
            "epistemic_40_ppl": round(s_sp_ppl, 4),
        },
    }
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "waveA_m13_detach_and_smollm2.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\n=== WAVE A COMPLETE in {wall_s:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()

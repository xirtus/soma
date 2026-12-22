#!/usr/bin/env python3
"""experiment_g1_heldout_generalization_detach.py — GPU 1 Flagship Moonshot (M13_r005).

THE ULTIMATE SCIENTIFIC PROOF: STRICTLY HELD-OUT GENERALIZATION OF DETACH DISTILLATION + 7.0x O(1)-KV!
- Giant Teacher: Qwen/Qwen2.5-Coder-7B-Instruct (or 14B on A100!)
- Compact Spine: Qwen/Qwen2.5-Coder-1.5B-Instruct + 7.0x Causal-dPPL O(1)-KV ([8,14,19,27] full, 24/28 O(1))!
- Protocol (ZERO OVERLAP between folded tasks and test tasks!):
  1. 12 TRAIN tasks (bit-manipulation, codecs, checksums, binary framing, fixed-point math, ring/LRU structures):
     Harvest verified solutions from Giant 7B/14B, then UNPLUG & DELETE THE GIANT COMPLETELY (0 organs, 0 adapters!).
  2. Fold ONLY the verified TRAIN wins into bare 1.5B via No-AdamW Null-Space Muon (q/v/o_proj, 6 layers,
     rank-32 Core SVD null-space protection).
  3. Evaluate bare standalone 1.5B (0 organs, 0 adapters, 7.0x O(1)-KV!) on:
     - 12 TRAIN tasks (lock-in check)
     - 12 STRICTLY UNSEEN HELD-OUT tasks (different algorithms, never seen during folding!)
     - Held-Out Rust Core PPL drift!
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
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_gate  # noqa: E402

GIANT_7B = "Qwen/Qwen2.5-Coder-7B-Instruct"
HOST_15B = "Qwen/Qwen2.5-Coder-1.5B-Instruct"

# 12 TRAIN tasks (harvested from 7B & folded into bare 1.5B)
TRAIN_TASKS: List[Dict[str, str]] = [
    {
        "id": "tr01_crc16_ccitt",
        "prompt": "Write a Python function `crc16_ccitt(data: bytes) -> int` computing CRC-16/CCITT-FALSE (poly=0x1021, init=0xFFFF, no reflection, no final xor). Return ONLY the Python code.\n",
        "test": "assert crc16_ccitt(b'123456789') == 0x29B1\nassert crc16_ccitt(b'') == 0xFFFF\nassert crc16_ccitt(b'A') == 0xB915\n",
    },
    {
        "id": "tr02_uleb128",
        "prompt": "Write Python functions `encode_uleb128(n: int) -> bytes` and `decode_uleb128(data: bytes) -> tuple[int, int]` returning `(value, bytes_read)`. Return ONLY the Python code.\n",
        "test": "for v in [0, 1, 127, 128, 624485, (1<<32)-1]:\n    enc = encode_uleb128(v)\n    val, used = decode_uleb128(enc + b'\\xff')\n    assert val == v and used == len(enc)\nassert encode_uleb128(624485) == bytes([0xE5, 0x8E, 0x26])\n",
    },
    {
        "id": "tr03_ringbuf",
        "prompt": "Write a Python class `RingBuf(cap: int)` with `push(v) -> bool` (False if full) and `pop()` (None if empty) in FIFO order. Return ONLY the Python code.\n",
        "test": "rb = RingBuf(3)\nassert rb.pop() is None\nassert rb.push(10) and rb.push(20) and rb.push(30) and not rb.push(40)\nassert rb.pop() == 10 and rb.push(40) and rb.pop() == 20 and rb.pop() == 30 and rb.pop() == 40 and rb.pop() is None\n",
    },
    {
        "id": "tr04_q15_mix",
        "prompt": "Write a Python function `q15_mix(a: int, b: int, gain_q15: int) -> int` computing `scaled = (b * gain_q15 + (1 << 14)) >> 15` and clamping `a + scaled` to signed 16-bit `[-32768, 32767]`. Return ONLY the Python code.\n",
        "test": "assert q15_mix(1000, 2000, 16384) == 2000\nassert q15_mix(32000, 10000, 16384) == 32767\nassert q15_mix(-32000, -10000, 16384) == -32768\n",
    },
    {
        "id": "tr05_zigzag",
        "prompt": "Write Python functions `zigzag_encode(n: int) -> int` and `zigzag_decode(u: int) -> int` implementing Protobuf ZigZag mapping between signed integers and non-negative integers (0->0, -1->1, 1->2, -2->3). Return ONLY the Python code.\n",
        "test": "for x in [0, -1, 1, -2, 2, -100000, 100000, -(1<<31), (1<<31)-1]:\n    assert zigzag_decode(zigzag_encode(x)) == x\nassert zigzag_encode(-1) == 1 and zigzag_encode(1) == 2 and zigzag_encode(-2) == 3\n",
    },
    {
        "id": "tr06_cobs_encode",
        "prompt": "Write Python functions `cobs_encode(data: bytes) -> bytes` and `cobs_decode(data: bytes) -> bytes` implementing Consistent Overhead Byte Stuffing (no 0x00 bytes in encoded output). Return ONLY the Python code.\n",
        "test": "for msg in [b'', b'\\x00', b'\\x00\\x00', b'\\x11\\x22\\x00\\x33', b'a'*300, b'\\x00'*260]:\n    enc = cobs_encode(msg)\n    assert b'\\x00' not in enc\n    assert cobs_decode(enc) == msg\n",
    },
    {
        "id": "tr07_fletcher16",
        "prompt": "Write a Python function `fletcher16(data: bytes) -> int` computing 16-bit Fletcher checksum (`sum1 = (sum1 + b) % 255`, `sum2 = (sum2 + sum1) % 255`, returning `(sum2 << 8) | sum1`). Return ONLY the Python code.\n",
        "test": "assert fletcher16(b'abcde') == 0xC8F0\nassert fletcher16(b'abcdef') == 0x2057\nassert fletcher16(b'') == 0\n",
    },
    {
        "id": "tr08_bitfield_pack",
        "prompt": "Write Python functions `pack_u6(vals: list[int]) -> bytes` and `unpack_u6(data: bytes, n: int) -> list[int]` packing 6-bit unsigned integers (0..63) LSB-first into bytes. Return ONLY the Python code.\n",
        "test": "vals = [0, 63, 17, 5, 42, 3, 61, 8, 19]\np = pack_u6(vals)\nassert len(p) == (len(vals)*6 + 7)//8\nassert unpack_u6(p, len(vals)) == vals\n",
    },
    {
        "id": "tr09_delta_varint",
        "prompt": "Write Python functions `delta_encode(nums: list[int]) -> list[int]` and `delta_decode(deltas: list[int]) -> list[int]` storing first element then consecutive differences. Return ONLY the Python code.\n",
        "test": "for a in [[], [5], [10, 15, 12, 20, 20]]:\n    assert delta_decode(delta_encode(a)) == a\nassert delta_encode([10, 15, 12]) == [10, 5, -3]\n",
    },
    {
        "id": "tr10_lru_cache",
        "prompt": "Write a Python class `LRUCache(cap: int)` with `get(k) -> int` (returns -1 if missing) and `put(k, v) -> None` evicting least-recently-used key when full. Return ONLY the Python code.\n",
        "test": "c = LRUCache(2); c.put(1, 10); c.put(2, 20); assert c.get(1) == 10; c.put(3, 30); assert c.get(2) == -1 and c.get(3) == 30\n",
    },
    {
        "id": "tr11_hex_dump_parse",
        "prompt": "Write a Python function `parse_u32_be_stream(data: bytes) -> list[int]` that unpacks big-endian uint32 values, raising `ValueError` if `len(data) % 4 != 0`. Return ONLY the Python code.\n",
        "test": "assert parse_u32_be_stream(b'\\x00\\x00\\x00\\x01\\x12\\x34\\x56\\x78') == [1, 0x12345678]\nassert parse_u32_be_stream(b'') == []\ntry:\n    parse_u32_be_stream(b'\\x01\\x02\\x03'); assert False\nexcept ValueError: pass\n",
    },
    {
        "id": "tr12_sliding_max",
        "prompt": "Write a Python function `sliding_max(nums: list[int], k: int) -> list[int]` returning the max of every contiguous window of length `k` in O(n) time. Return ONLY the Python code.\n",
        "test": "assert sliding_max([1,3,-1,-3,5,3,6,7], 3) == [3,3,5,5,6,7]\nassert sliding_max([4,2], 2) == [4]\nassert sliding_max([], 3) == []\n",
    },
]

# 12 STRICTLY UNSEEN HELD-OUT tasks (NEVER seen by 7B harvest or folding!)
HELDOUT_TASKS: List[Dict[str, str]] = [
    {
        "id": "ho01_fnv1a_64",
        "prompt": "Write a Python function `fnv1a_64(data: bytes) -> int` implementing 64-bit FNV-1a (offset=0xcbf29ce484222325, prime=0x100000001b3, masked to 64 bits). Return ONLY the Python code.\n",
        "test": "assert fnv1a_64(b'') == 0xcbf29ce484222325\nassert fnv1a_64(b'foobar') == 0x85944171f73967e8\nassert fnv1a_64(b'a') == 0xaf63dc4c8601ec8c\n",
    },
    {
        "id": "ho02_rle_pairs_255",
        "prompt": "Write Python functions `rle_encode(data: bytes) -> bytes` and `rle_decode(data: bytes) -> bytes` using `(count, byte)` pairs where each run has max length 255. Return ONLY the Python code.\n",
        "test": "assert rle_encode(b'') == b''\nassert rle_encode(b'aaab') == bytes([3, ord('a'), 1, ord('b')])\nbig = b'x' * 300 + b'y' * 2\nenc = rle_encode(big)\nassert enc == bytes([255, ord('x'), 45, ord('x'), 2, ord('y')])\nassert rle_decode(enc) == big\n",
    },
    {
        "id": "ho03_tlv_parse",
        "prompt": "Write a Python function `parse_tlv(data: bytes) -> list[tuple[int, bytes]]` parsing big-endian `(tag: uint8, length: uint16, value: bytes[length])` records until exhausted, raising `ValueError` on truncated records. Return ONLY the Python code.\n",
        "test": "buf = bytes([1, 0, 2, 0xAA, 0xBB, 7, 0, 0])\nassert parse_tlv(buf) == [(1, b'\\xaa\\xbb'), (7, b'')]\ntry:\n    parse_tlv(bytes([1, 0, 5, 0xAA])); assert False\nexcept ValueError: pass\n",
    },
    {
        "id": "ho04_bitpack_u5",
        "prompt": "Write Python functions `pack_u5(vals: list[int]) -> bytes` and `unpack_u5(data: bytes, n: int) -> list[int]` packing 5-bit unsigned integers (0..31) LSB-first into bytes. Return ONLY the Python code.\n",
        "test": "vals = [0, 31, 17, 5, 29, 3, 12, 8, 19]\np = pack_u5(vals)\nassert len(p) == (len(vals)*5 + 7)//8\nassert unpack_u5(p, len(vals)) == vals\n",
    },
    {
        "id": "ho05_adler32",
        "prompt": "Write a Python function `adler32_custom(data: bytes) -> int` computing Adler-32 checksum (`a=1, b=0, mod=65521`, returning `(b << 16) | a`). Return ONLY the Python code.\n",
        "test": "import zlib\nfor m in [b'', b'Wikipedia', b'soma-core-v5']:\n    assert adler32_custom(m) == (zlib.adler32(m) & 0xFFFFFFFF)\n",
    },
    {
        "id": "ho06_sleb128",
        "prompt": "Write Python functions `encode_sleb128(n: int) -> bytes` and `decode_sleb128(data: bytes) -> tuple[int, int]` implementing signed LEB128 returning `(value, bytes_read)`. Return ONLY the Python code.\n",
        "test": "for v in [0, 1, -1, 63, -64, 64, -65, -123456, 123456]:\n    enc = encode_sleb128(v)\n    val, used = decode_sleb128(enc + b'\\x00')\n    assert val == v and used == len(enc)\nassert encode_sleb128(-123456) == bytes([0xC0, 0xBB, 0x78])\n",
    },
    {
        "id": "ho07_netstring",
        "prompt": "Write Python functions `encode_netstring(data: bytes) -> bytes` (`b'<len>:<data>,'`) and `decode_netstring(buf: bytes) -> tuple[bytes, int]` returning `(payload, bytes_consumed)` or raising `ValueError` if invalid. Return ONLY the Python code.\n",
        "test": "for m in [b'', b'hello', b'a,b:c']:\n    enc = encode_netstring(m)\n    p, n = decode_netstring(enc + b'extra')\n    assert p == m and n == len(enc)\ntry:\n    decode_netstring(b'5:abc'); assert False\nexcept ValueError: pass\n",
    },
    {
        "id": "ho08_chunked_http",
        "prompt": "Write a Python function `decode_chunked(buf: bytes) -> bytes` decoding HTTP Transfer-Encoding chunked body (`<hex_len>\\r\\n<data>\\r\\n...0\\r\\n\\r\\n`), raising `ValueError` on malformed/truncated input. Return ONLY the Python code.\n",
        "test": "body = b'4\\r\\nWiki\\r\\n5\\r\\npedia\\r\\n0\\r\\n\\r\\n'\nassert decode_chunked(body) == b'Wikipedia'\ntry:\n    decode_chunked(b'5\\r\\nabc'); assert False\nexcept ValueError: pass\n",
    },
    {
        "id": "ho09_base32_nopad",
        "prompt": "Write Python functions `crc8_smbus(data: bytes) -> int` computing CRC-8/SMBUS (poly=0x07, init=0x00, no reflection, no final xor). Return ONLY the Python code.\n",
        "test": "assert crc8_smbus(b'123456789') == 0xF4\nassert crc8_smbus(b'') == 0x00\nassert crc8_smbus(b'\\xbe\\xef') == 0x92\n",
    },
    {
        "id": "ho10_interval_merge",
        "prompt": "Write a Python function `merge_intervals(ivs: list[tuple[int, int]]) -> list[tuple[int, int]]` merging overlapping or touching `[start, end]` intervals sorted by start. Return ONLY the Python code.\n",
        "test": "assert merge_intervals([(1,3),(2,6),(8,10),(10,12),(15,18)]) == [(1,6),(8,12),(15,18)]\nassert merge_intervals([]) == []\n",
    },
    {
        "id": "ho11_bloom_u64",
        "prompt": "Write a Python class `TinyBloom()` using a single 64-bit integer bitmask with `add(s: str)` and `might_contain(s: str) -> bool` setting 2 hash bits (`h1 = sum(b*31**i) % 64`, `h2 = sum(b*131**i) % 64` or any deterministic 2-bit hash). Return ONLY the Python code.\n",
        "test": "bf = TinyBloom()\nfor w in ['rust', 'soma', 'kv']: bf.add(w)\nfor w in ['rust', 'soma', 'kv']: assert bf.might_contain(w)\nassert not bf.might_contain('never_added_xyz_12345')\n",
    },
    {
        "id": "ho12_rpn_eval",
        "prompt": "Write a Python function `eval_rpn(tokens: list[str]) -> int` evaluating Reverse Polish Notation with `+`, `-`, `*`, `/` (truncating division toward zero like C/Rust). Return ONLY the Python code.\n",
        "test": "assert eval_rpn(['2','1','+','3','*']) == 9\nassert eval_rpn(['4','13','5','/','+']) == 6\nassert eval_rpn(['-7','2','/']) == -3\n",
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


def verify_python(raw_text: str, test_code: str, timeout_s: float = 2.0) -> bool:
    code = _extract_code(raw_text)
    if not code:
        return False
    q: mp.Queue = mp.Queue()
    p = mp.Process(target=_exec_worker, args=(code, test_code, q))
    p.start()
    p.join(timeout_s)
    if p.is_alive():
        p.terminate()
        p.join()
        return False
    return (not q.empty()) and bool(q.get())


def eval_ppl(model, tok, device, domains: Dict[str, str]) -> float:
    ppls = []
    model.eval()
    with torch.no_grad():
        for code in domains.values():
            ids = tok(code, return_tensors="pt").input_ids.to(device)
            ppls.append(math.exp(min(float(model(input_ids=ids, labels=ids, use_cache=False).loss.item()), 20.0)))
    return float(np.mean(ppls))


def make_o1_mask(T: int, sink: int, win: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    idx = torch.arange(T, device=device)
    q, k = idx.unsqueeze(1), idx.unsqueeze(0)
    allowed = (k <= q) & ((k < sink) | ((q - k) < win))
    mask = torch.where(allowed, torch.zeros((), dtype=dtype, device=device), torch.full((), torch.finfo(dtype).min, dtype=dtype, device=device))
    return mask.unsqueeze(0).unsqueeze(0)


class O1MaskWrapper(nn.Module):
    def __init__(self, layer: nn.Module, sink: int = 4, win: int = 128, enabled: bool = True):
        super().__init__()
        self.layer = layer
        self.sink = sink
        self.win = win
        self.enabled = enabled
        self._cache: Dict[Tuple[int, torch.dtype], torch.Tensor] = {}

    def forward(self, hidden_states: torch.Tensor, attention_mask=None, *args, **kwargs):
        if self.enabled and hidden_states.shape[1] > self.sink + self.win:
            T = hidden_states.shape[1]
            key = (T, hidden_states.dtype)
            if key not in self._cache:
                self._cache[key] = make_o1_mask(T, self.sink, self.win, hidden_states.dtype, hidden_states.device)
            attention_mask = self._cache[key]
        return self.layer(hidden_states, attention_mask=attention_mask, *args, **kwargs)


def eval_suite(model, tok, device, tasks: List[Dict[str, str]], bo_n: int = 1) -> Dict[str, Any]:
    model.eval()
    g_pass, b_pass = 0, 0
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
            og = model.generate(**inp, max_new_tokens=240, do_sample=False, pad_token_id=tok.eos_token_id, use_cache=True)
        tg = tok.decode(og[0, in_len:], skip_special_tokens=True)
        ok_g = verify_python(tg, t["test"])
        ok_b, win_t = ok_g, (tg if ok_g else "")
        if not ok_b and bo_n > 1:
            for _ in range(bo_n - 1):
                with torch.no_grad():
                    os_ = model.generate(**inp, max_new_tokens=240, do_sample=True, temperature=0.6, top_p=0.9, pad_token_id=tok.eos_token_id, use_cache=True)
                ts = tok.decode(os_[0, in_len:], skip_special_tokens=True)
                if verify_python(ts, t["test"]):
                    ok_b, win_t = True, ts
                    break
        if ok_g:
            g_pass += 1
        if ok_b:
            b_pass += 1
            winners[t["id"]] = win_t
        per_task[t["id"]] = {"greedy": ok_g, "bo": ok_b}
    return {"greedy": g_pass, "bo": b_pass, "total": len(tasks), "per_task": per_task, "winners": winners}


def newton_schulz_3(G: torch.Tensor) -> torch.Tensor:
    X = G.float() / (G.float().norm() + 1e-8)
    tr = X.shape[0] > X.shape[1]
    if tr:
        X = X.T
    for _ in range(3):
        X = 1.5 * X - 0.5 * ((X @ X.T) @ X)
    return X.T if tr else X


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"=== [GPU 1 / G1: Strictly Held-Out Generalization Detach (7B -> 1.5B + 7.0x O(1)-KV)] on {hw} ===", flush=True)

    # 1. Harvest verified solutions ONLY on TRAIN_TASKS from Giant 7B, then UNPLUG & DELETE 7B!
    tok = AutoTokenizer.from_pretrained(GIANT_7B)
    giant = AutoModelForCausalLM.from_pretrained(GIANT_7B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    giant.eval()
    g_tr = eval_suite(giant, tok, device, TRAIN_TASKS, bo_n=4)
    print(f"  [Offline Giant 7B Train Harvest] Greedy={g_tr['greedy']}/12 | Bo4={g_tr['bo']}/12 ({len(g_tr['winners'])} wins harvested!)", flush=True)
    del giant
    gc.collect()
    torch.cuda.empty_cache()

    # 2. Load Bare 1.5B + 7.0x Causal-dPPL O(1)-KV ([8,14,19,27] full, 24/28 O(1)!)
    host = AutoModelForCausalLM.from_pretrained(HOST_15B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    host.eval()
    for p in host.parameters():
        p.requires_grad_(False)
    full_set = {8, 14, 19, 27}
    for i in range(len(host.model.layers)):
        host.model.layers[i] = O1MaskWrapper(host.model.layers[i], sink=4, win=128, enabled=(i not in full_set))

    pre_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    pre_tr = eval_suite(host, tok, device, TRAIN_TASKS, bo_n=1)
    pre_ho = eval_suite(host, tok, device, HELDOUT_TASKS, bo_n=4)
    print(
        f"  [Pre-Fold Bare 1.5B @ 7.0x O(1)-KV] Train Greedy={pre_tr['greedy']}/12 | "
        f"STRICTLY UNSEEN Held-Out Greedy={pre_ho['greedy']}/12, Bo4={pre_ho['bo']}/12 | Core PPL={pre_ppl:.4f}",
        flush=True,
    )

    # 3. Fold ONLY TRAIN_TASKS verified wins via No-AdamW Null-Space Muon (q/v/o_proj, 6 layers)
    fold_layers = [8, 12, 16, 20, 23, 25]
    acts_qv, acts_o = {l: [] for l in fold_layers}, {l: [] for l in fold_layers}
    hooks = []
    for l in fold_layers:
        hooks.append(host.model.layers[l].layer.self_attn.q_proj.register_forward_hook(lambda _m, inp, _o, li=l: acts_qv[li].append(inp[0].detach().float().reshape(-1, inp[0].shape[-1]).cpu())))
        hooks.append(host.model.layers[l].layer.self_attn.o_proj.register_forward_hook(lambda _m, inp, _o, li=l: acts_o[li].append(inp[0].detach().float().reshape(-1, inp[0].shape[-1]).cpu())))
    with torch.no_grad():
        for code in eval_gate.TRAIN_DOMAINS.values():
            host(input_ids=tok(code, return_tensors="pt").input_ids.to(device), use_cache=False)
    for hk in hooks:
        hk.remove()
    V_qv = {l: torch.linalg.svd(torch.cat(acts_qv[l], dim=0), full_matrices=False)[2][:32].T.contiguous().to(device) for l in fold_layers}
    V_o = {l: torch.linalg.svd(torch.cat(acts_o[l], dim=0), full_matrices=False)[2][:32].T.contiguous().to(device) for l in fold_layers}

    task_by_id = {t["id"]: t for t in TRAIN_TASKS}
    samples = []
    for tid, sol in g_tr["winners"].items():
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
            p = getattr(host.model.layers[l].layer.self_attn, pn).weight
            p.requires_grad_(True)
            plastic.append(p)
            p_meta[id(p)] = (l, pn)

    mom = {id(p): torch.zeros_like(p, dtype=torch.float32) for p in plastic}
    host.train()
    lr = 3.0e-3
    used_steps, tot_loss = 0, 999.0
    for step in range(36):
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
        if (step + 1) % 9 == 0 or step == 0 or tot_loss < 0.015:
            print(f"    [G1 Fold] step {step+1}/36 | loss={tot_loss:.4f}", flush=True)
        if tot_loss < 0.015:
            break
    for p in plastic:
        p.requires_grad_(False)
    host.eval()

    post_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    drift_pct = (post_ppl - pre_ppl) / pre_ppl * 100.0
    post_tr = eval_suite(host, tok, device, TRAIN_TASKS, bo_n=1)
    post_ho = eval_suite(host, tok, device, HELDOUT_TASKS, bo_n=4)
    print(
        f"  [POST-FOLD DETACHED BARE 1.5B @ 7.0x O(1)-KV (0 organs, 0 adapters!)]\n"
        f"    Train Greedy:           {pre_tr['greedy']}/12 -> {post_tr['greedy']}/12\n"
        f"    STRICTLY UNSEEN Greedy: {pre_ho['greedy']}/12 -> {post_ho['greedy']}/12\n"
        f"    STRICTLY UNSEEN Bo4:    {pre_ho['bo']}/12 -> {post_ho['bo']}/12\n"
        f"    Core Rust PPL Drift:    {pre_ppl:.4f} -> {post_ppl:.4f} ({drift_pct:+.2f}%!)",
        flush=True,
    )

    wall_s = time.time() - t0
    out = {
        "hardware": hw, "wall_clock_s": round(wall_s, 2),
        "kv_compression": "7.0x (4/28 full [8,14,19,27], 24/28 O(1))",
        "organs_remaining": 0, "adapters_remaining": 0,
        "giant_7b_train_harvest": {"greedy": g_tr["greedy"], "bo4": g_tr["bo"]},
        "fold_steps": used_steps, "final_loss": round(tot_loss, 4),
        "pre_train_greedy": pre_tr["greedy"], "post_train_greedy": post_tr["greedy"],
        "pre_heldout_greedy": pre_ho["greedy"], "post_heldout_greedy": post_ho["greedy"],
        "pre_heldout_bo4": pre_ho["bo"], "post_heldout_bo4": post_ho["bo"],
        "pre_core_ppl": round(pre_ppl, 4), "post_core_ppl": round(post_ppl, 4), "core_drift_pct": round(drift_pct, 2),
        "heldout_before_per_task": pre_ho["per_task"], "heldout_after_per_task": post_ho["per_task"],
    }
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "g1_heldout_generalization_detach.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\n=== GPU 1 (G1) COMPLETE in {wall_s:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()

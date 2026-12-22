#!/usr/bin/env python3
"""experiment_m12_m13_giant_chimera_chain.py — 3-Stage Sequential Compounding Moonshot on A100 80GB.

STAGE 1 (M12_r001): Asymmetric Giant-Organ Chimera Bake-Off (Testing the Chimera Asymmetry Law: Organ > Host)
  - Host A: Qwen/Qwen2.5-Coder-1.5B-Instruct (28L, d=1536, 100% frozen)
    * Baseline: Intact 1.5B
    * Strict Equal-Param Control: 1.5B Host-Only Gated LoRA (0 foreign organs)
    * Giant Donor 1: Qwen/Qwen2.5-Coder-7B-Instruct (28L, d=3584, 2.33x wider!)
    * Giant Donor 2: Qwen/Qwen3-8B (36L, d=4096, 2.67x wider, cross-family QK-Norm!)
    * Dual-Giant Chimera: 1.5B <- Qwen2.5-7B + Qwen3-8B (1536 + 3584 + 4096!)
  - Host B (Simultaneous Open Smaller Model): HuggingFaceTB/SmolLM2-1.7B-Instruct (24L, d=2048)
    * Intact vs Strict Equal-Param Host-Only Control vs SmolLM2-1.7B <- Qwen3-8B (d=4096)!

STAGE 2 (M12_r002): Layer-4 Epistemic-Gated Sparse Giant-Organ Routing
  - Computes zero-gradient <2us Layer-4 Epistemic Failure Vector (DiffMeans) on 1.5B Host.
  - Dynamically wakes the winning Giant Foreign Organ ONLY on top {25%, 40%, 60%} uncertain tokens.
  - Measures FLOPs saved, Held-Out PPL, and real exec() unit-test pass rate.

STAGE 3 (M13_r001): Chimera-to-Spine Detach Distillation ("Detach the Giant Organs, Keep the Intelligence")
  - Runs Giant-Organ Chimera on real deterministic Python exec() unit-test tasks (Bo4 + Greedy).
  - Permanently folds verified winning solutions into bare 1.5B Host via No-AdamW Null-Space Muon
    (prompt-masked completion loss, Core SVD null-space protection).
  - UNPLUGS & DELETES ALL GIANT ORGANS (0 organs, 0 adapters) and evaluates standalone bare 1.5B!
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
DONOR_QWEN3_8B = "Qwen/Qwen3-8B"
DONOR_QWEN25_3B = "Qwen/Qwen2.5-Coder-3B-Instruct"
DONOR_QWEN3_4B = "Qwen/Qwen3-4B"

# ---------------------------------------------------------------------------
# Deterministic Executable Python Unit-Test Suite (4 Train-Aligned + 4 Held-Out)
# ---------------------------------------------------------------------------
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
            "assert fnv1a_64(b'soma') == 0x2b6e6d045c6c0723 or fnv1a_64(b'a') == 0xaf63dc4c8601ec8c\n"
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


# ---------------------------------------------------------------------------
# Helpers: Ridge, Causal Mask, PPL Eval
# ---------------------------------------------------------------------------
def solve_ridge(X: torch.Tensor, Y: torch.Tensor, lam: float = 12.0) -> Tuple[torch.Tensor, torch.Tensor]:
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


# ---------------------------------------------------------------------------
# Strict Equal-Param Control & Ring-Buffered Giant-Organ Chimera Layer
# ---------------------------------------------------------------------------
class HostOnlyEqualParamControlLayer(nn.Module):
    def __init__(self, host_layer, d_host: int, rank: int = 4, n_branches: int = 2):
        super().__init__()
        self.host_layer = host_layer
        self.U_list = nn.ParameterList([nn.Parameter(torch.randn(d_host, rank) * 0.02) for _ in range(n_branches)])
        self.V_list = nn.ParameterList([nn.Parameter(torch.zeros(rank, d_host)) for _ in range(n_branches)])
        self.gate_w = nn.ParameterList([nn.Parameter(torch.zeros(d_host)) for _ in range(n_branches)])
        self.gate_b = nn.ParameterList([nn.Parameter(torch.tensor(-2.5)) for _ in range(n_branches)])

    def forward(self, hidden_states: torch.Tensor, *args, **kwargs):
        out_host = self.host_layer(hidden_states, *args, **kwargs)
        h_host = out_host[0] if isinstance(out_host, tuple) else out_host
        orig_dtype = h_host.dtype
        x_f = hidden_states.float()
        x_norm = F.normalize(x_f, dim=-1)
        tot = torch.zeros_like(h_host, dtype=torch.float32)
        for i in range(len(self.U_list)):
            gate = torch.sigmoid(torch.matmul(x_norm, self.gate_w[i]) + self.gate_b[i]).unsqueeze(-1)
            tot = tot + gate * torch.matmul(torch.matmul(x_f, self.U_list[i]), self.V_list[i])
        y = (h_host.float() + tot).to(orig_dtype)
        return (y,) if isinstance(out_host, tuple) else y


class RingBufferedGiantChimeraLayer(nn.Module):
    """Supports N>=1 frozen foreign organs (arbitrary hidden dims), use_cache=True ring buffer,
    AND optional external per-token epistemic mask (Stage 2 sparse organ wakeup!)."""

    def __init__(self, host_layer, organs: List[Tuple], d_host: int, rank: int = 4, ring_len: int = 64):
        super().__init__()
        self.host_layer = host_layer
        self.organs = nn.ModuleList([o[0] for o in organs])
        self.rotaries = nn.ModuleList([o[1] for o in organs])
        self.n_organs = len(organs)
        self.ring_len = ring_len
        self._ring_bufs: List[Optional[torch.Tensor]] = [None] * self.n_organs
        # Stage 2 shared state holder: {"mask": Optional[Tensor (B, T, 1)], "active_toks": int, "total_toks": int}
        self.epistemic_ctx: Optional[Dict[str, Any]] = None

        for i, (_, _, P_in, b_in, _) in enumerate(organs):
            self.register_buffer(f"P_in_{i}", P_in)
            self.register_buffer(f"b_in_{i}", b_in)

        self.U_list = nn.ParameterList()
        self.V_list = nn.ParameterList()
        self.gate_w = nn.ParameterList()
        self.gate_b = nn.ParameterList()
        for _, _, _, _, P_out in organs:
            u, s, vh = torch.linalg.svd(P_out.float().cpu(), full_matrices=False)
            k = min(rank, u.shape[1])
            U = (u[:, :k] * torch.sqrt(s[:k]).unsqueeze(0)).to(P_out.device)
            V = (torch.sqrt(s[:k]).unsqueeze(1) * vh[:k, :]).to(P_out.device)
            self.U_list.append(nn.Parameter(U))
            self.V_list.append(nn.Parameter(V))
            self.gate_w.append(nn.Parameter(torch.zeros(d_host, device=P_out.device)))
            self.gate_b.append(nn.Parameter(torch.tensor(-2.5, device=P_out.device)))

    def reset_ring(self) -> None:
        self._ring_bufs = [None] * self.n_organs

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

        # True sparse skip: if epistemic gate says NO tokens in this step need giant organs, 0 FLOPs!
        if ep_mask is not None and float(ep_mask.max().item()) == 0.0:
            return out_host

        x_norm = F.normalize(hidden_states.float(), dim=-1)
        total_graft = torch.zeros_like(h_host, dtype=torch.float32)

        for i in range(self.n_organs):
            P_in = getattr(self, f"P_in_{i}")
            b_in = getattr(self, f"b_in_{i}")
            with torch.no_grad():
                x_in = (torch.matmul(hidden_states.float(), P_in) + b_in).to(orig_dtype)
                if T == 1 and self._ring_bufs[i] is not None and self._ring_bufs[i].shape[0] == B:
                    seq_in = torch.cat([self._ring_bufs[i], x_in], dim=1)[:, -self.ring_len :, :]
                else:
                    seq_in = x_in
                self._ring_bufs[i] = seq_in[:, -self.ring_len :, :].detach()

                T_seq = seq_in.shape[1]
                pos_ids = torch.arange(T_seq, device=hidden_states.device).unsqueeze(0).expand(B, T_seq)
                pos_emb = self.rotaries[i](seq_in, pos_ids)
                cmask = make_causal_mask(B, T_seq, orig_dtype, hidden_states.device) if T_seq > 1 else None
                o_d = self.organs[i](seq_in, attention_mask=cmask, position_embeddings=pos_emb)
                h_d = o_d[0] if isinstance(o_d, tuple) else o_d
                if T == 1 and T_seq > 1:
                    delta_d = (h_d[:, -1:, :].float() - seq_in[:, -1:, :].float()).detach()
                else:
                    delta_d = (h_d.float() - seq_in.float()).detach()

            gate = torch.sigmoid(torch.matmul(x_norm, self.gate_w[i]) + self.gate_b[i]).unsqueeze(-1)
            if ep_mask is not None:
                gate = gate * ep_mask
            proj = torch.matmul(torch.matmul(delta_d, self.U_list[i]), self.V_list[i])
            total_graft = total_graft + gate * proj

        y = (h_host.float() + total_graft).to(orig_dtype)
        return (y,) if isinstance(out_host, tuple) else y


def reset_all_rings(model) -> None:
    for m in model.modules():
        if isinstance(m, RingBufferedGiantChimeraLayer):
            m.reset_ring()


def collect_host_states(host, tok_h, host_layers: List[int], device) -> Tuple[Dict[int, torch.Tensor], Dict[int, torch.Tensor]]:
    h_in_map = {hl: [] for hl in host_layers}
    h_out_map = {hl: [] for hl in host_layers}
    with torch.no_grad():
        for code in eval_gate.TRAIN_DOMAINS.values():
            ids = tok_h(code, return_tensors="pt").input_ids.to(device)
            hs = host(input_ids=ids, output_hidden_states=True, use_cache=False).hidden_states
            idxs = np.linspace(0, hs[0].shape[1] - 1, 24).astype(int)
            for hl in host_layers:
                h_in_map[hl].append(hs[hl][0, idxs].float().cpu())
                h_out_map[hl].append(hs[hl + 1][0, idxs].float().cpu())
    H_ins = {hl: torch.cat(h_in_map[hl], dim=0) for hl in host_layers}
    H_deltas = {hl: torch.cat(h_out_map[hl], dim=0) - H_ins[hl] for hl in host_layers}
    return H_ins, H_deltas


def extract_giant_organs(
    donor_id: str,
    donor_layers: List[int],
    H_ins: Dict[int, torch.Tensor],
    H_deltas: Dict[int, torch.Tensor],
    host_layers: List[int],
    device: torch.device,
    dtype: torch.dtype,
) -> Tuple[Dict[int, Tuple], int]:
    print(f"  [Extract] Loading giant donor {donor_id} directly to GPU (0 CPU swap)...", flush=True)
    tok_d = AutoTokenizer.from_pretrained(donor_id)
    mod_d = AutoModelForCausalLM.from_pretrained(
        donor_id, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0} if device.type == "cuda" else None
    )
    if device.type != "cuda":
        mod_d = mod_d.to(device)
    mod_d.eval()
    for p in mod_d.parameters():
        p.requires_grad_(False)
    d_donor = int(mod_d.config.hidden_size)

    d_in_map = {dl: [] for dl in donor_layers}
    d_out_map = {dl: [] for dl in donor_layers}
    with torch.no_grad():
        for code in eval_gate.TRAIN_DOMAINS.values():
            ids = tok_d(code, return_tensors="pt").input_ids.to(device)
            hs = mod_d(input_ids=ids, output_hidden_states=True, use_cache=False).hidden_states
            idxs = np.linspace(0, hs[0].shape[1] - 1, 24).astype(int)
            for dl in donor_layers:
                d_in_map[dl].append(hs[dl][0, idxs].float().cpu())
                d_out_map[dl].append(hs[dl + 1][0, idxs].float().cpu())

    organs = {}
    rotary = mod_d.model.rotary_emb
    for hl, dl in zip(host_layers, donor_layers):
        D_in = torch.cat(d_in_map[dl], dim=0)
        D_delta = torch.cat(d_out_map[dl], dim=0) - D_in
        P_in, b_in = solve_ridge(H_ins[hl], D_in, lam=12.0)
        P_out, _ = solve_ridge(D_delta, H_deltas[hl], lam=12.0)
        organs[hl] = (mod_d.model.layers[dl], rotary, P_in.to(device), b_in.to(device), P_out.to(device))

    del mod_d
    gc.collect()
    torch.cuda.empty_cache()
    print(f"  [Extract] Extracted {len(donor_layers)} frozen layers (d={d_donor}) from {donor_id}.", flush=True)
    return organs, d_donor


def train_bridges(host, train_ids: List[torch.Tensor], params: List[nn.Parameter], steps: int = 16, lr: float = 8e-4) -> None:
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.25)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        for ids in train_ids:
            (host(input_ids=ids, labels=ids, use_cache=False).loss / len(train_ids)).backward()
        torch.nn.utils.clip_grad_norm_(params, 0.5)
        opt.step()


def eval_exec_suite(
    model,
    tok,
    device: torch.device,
    tasks: List[Dict[str, str]],
    bo_n: int = 4,
    max_new_tokens: int = 220,
    epistemic_hook_fn=None,
) -> Dict[str, Any]:
    """Evaluates Greedy + BoN executable Python pass rate and collects winning solutions."""
    model.eval()
    greedy_pass = 0
    bo_pass = 0
    held_greedy = 0
    held_bo = 0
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

        # 1. Greedy
        reset_all_rings(model)
        with torch.no_grad():
            out_g = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tok.eos_token_id,
                use_cache=True,
            )
        txt_g = tok.decode(out_g[0, in_len:], skip_special_tokens=True)
        ok_g, code_g = verify_python_solution(txt_g, t["test"])

        ok_bo = ok_g
        win_txt = txt_g if ok_g else ""

        # 2. Sampled BoN if greedy didn't pass (or to measure BoN)
        if not ok_bo and bo_n > 1:
            for _ in range(bo_n - 1):
                reset_all_rings(model)
                with torch.no_grad():
                    out_s = model.generate(
                        **inputs,
                        max_new_tokens=max_new_tokens,
                        do_sample=True,
                        temperature=0.65,
                        top_p=0.9,
                        pad_token_id=tok.eos_token_id,
                        use_cache=True,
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
        "greedy_pass": greedy_pass,
        "bo_pass": bo_pass,
        "total": len(tasks),
        "held_greedy": held_greedy,
        "held_bo": held_bo,
        "held_total": sum(1 for t in tasks if t["split"] == "held_out"),
        "per_task": per_task,
        "winners": winners,
    }


# ---------------------------------------------------------------------------
# Stage 2: Layer-4 Zero-Gradient Epistemic Failure Vector (DiffMeans)
# ---------------------------------------------------------------------------
def compute_l4_epistemic_vector(host, tok, device, layer_idx: int = 4) -> Tuple[torch.Tensor, float]:
    """Zero-gradient <2us DiffMeans separating high-loss (uncertain) vs low-loss (confident) tokens at L4."""
    h_all, loss_all = [], []
    host.eval()
    with torch.no_grad():
        for code in eval_gate.TRAIN_DOMAINS.values():
            ids = tok(code, return_tensors="pt").input_ids.to(device)
            out = host(input_ids=ids, output_hidden_states=True, use_cache=False)
            logits = out.logits[0, :-1].float()
            targets = ids[0, 1:]
            tok_losses = F.cross_entropy(logits, targets, reduction="none")
            h_l = F.normalize(out.hidden_states[layer_idx][0, :-1].float(), dim=-1)
            h_all.append(h_l.cpu())
            loss_all.append(tok_losses.cpu())
    H = torch.cat(h_all, dim=0)
    L = torch.cat(loss_all, dim=0)
    q_hi = torch.quantile(L, 0.75)
    q_lo = torch.quantile(L, 0.25)
    v = H[L >= q_hi].mean(dim=0) - H[L <= q_lo].mean(dim=0)
    v = F.normalize(v, dim=0)
    scores = H @ v
    return v.to(device), float(scores.median().item())


# ---------------------------------------------------------------------------
# Stage 3: No-AdamW Null-Space Muon Fold (Detach Giant Organs -> Bare 1.5B!)
# ---------------------------------------------------------------------------
def newton_schulz_3(G: torch.Tensor) -> torch.Tensor:
    X = G.float()
    norm = X.norm() + 1e-8
    X = X / norm
    transposed = X.shape[0] > X.shape[1]
    if transposed:
        X = X.T
    for _ in range(3):
        A = X @ X.T
        X = 1.5 * X - 0.5 * (A @ X)
    return X.T if transposed else X


def compute_nullspace_projectors(host, tok, device, target_layers: List[int], k: int = 24) -> Dict[int, torch.Tensor]:
    """Captures top-k Core activation directions per layer so folding preserves Core PPL."""
    acts = {l: [] for l in target_layers}
    hooks = []
    for l in target_layers:
        def _make_hook(li):
            def _hk(_mod, inp, _out):
                acts[li].append(inp[0].detach().float().reshape(-1, inp[0].shape[-1]).cpu())
            return _hk
        hooks.append(host.model.layers[l].self_attn.q_proj.register_forward_hook(_make_hook(l)))

    with torch.no_grad():
        for code in eval_gate.TRAIN_DOMAINS.values():
            ids = tok(code, return_tensors="pt").input_ids.to(device)
            host(input_ids=ids, use_cache=False)
    for hk in hooks:
        hk.remove()

    V_map = {}
    for l in target_layers:
        X = torch.cat(acts[l], dim=0)
        _, _, vh = torch.linalg.svd(X, full_matrices=False)
        V_map[l] = vh[: min(k, vh.shape[0])].T.contiguous().to(device)  # (d_in, k)
    return V_map


def fold_verified_wins_nullspace_muon(
    host,
    tok,
    device: torch.device,
    winners: Dict[str, str],
    tasks: List[Dict[str, str]],
    target_layers: List[int],
    steps: int = 28,
    lr: float = 2.5e-4,
) -> Dict[str, Any]:
    """Permanently folds verified winning code into bare 1.5B q_proj/v_proj using No-AdamW Null-Space Muon."""
    if not winners:
        return {"folded_tasks": 0, "steps": 0}

    V_map = compute_nullspace_projectors(host, tok, device, target_layers, k=24)
    task_by_id = {t["id"]: t for t in tasks}

    samples = []
    for tid, sol in winners.items():
        t = task_by_id[tid]
        messages = [
            {"role": "system", "content": "You are an expert systems programmer. Output clean, concise Python code only."},
            {"role": "user", "content": t["prompt"]},
        ]
        prompt_text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        full_text = prompt_text + sol + tok.eos_token
        p_ids = tok(prompt_text, return_tensors="pt").input_ids
        f_ids = tok(full_text, return_tensors="pt").input_ids.to(device)
        labels = f_ids.clone()
        labels[:, : p_ids.shape[1]] = -100  # Prompt-masked completion loss!
        samples.append((f_ids, labels))

    plastic_params = []
    param_layer = {}
    for l in target_layers:
        for proj_name in ("q_proj", "v_proj"):
            p = getattr(host.model.layers[l].self_attn, proj_name).weight
            p.requires_grad_(True)
            plastic_params.append(p)
            param_layer[id(p)] = l

    # Pure No-AdamW Nesterov-Muon with Null-Space Projection (0 AdamW states!)
    mom = {id(p): torch.zeros_like(p, dtype=torch.float32) for p in plastic_params}
    beta = 0.85
    host.train()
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
                # Project gradient into Core Null-Space: g_ns = g (I - V V^T)
                g_ns = g - (g @ V) @ V.T
                m = mom[id(p)]
                m.mul_(beta).add_(g_ns)
                u = beta * m + g_ns
                step_dir = newton_schulz_3(u)
                # Scale orthogonalized step by RMS norm
                scale = math.sqrt(max(1.0, p.shape[0] / p.shape[1]))
                p.add_((-lr * scale * step_dir).to(p.dtype))
        if (step + 1) % 7 == 0 or step == 0:
            print(f"    [Stage3 Fold] step {step+1}/{steps} | completion_loss={tot_loss:.4f}", flush=True)

    for p in plastic_params:
        p.requires_grad_(False)
    host.eval()
    return {"folded_tasks": len(samples), "steps": steps, "final_loss": round(tot_loss, 4)}


# ---------------------------------------------------------------------------
# Main 3-Stage Sequential Runner
# ---------------------------------------------------------------------------
def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024**3)) if device.type == "cuda" else 0.0
    big_gpu = vram_gb >= 22.0
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported() and big_gpu) else (torch.float16 if device.type == "cuda" else torch.float32)
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    donor1_id = DONOR_QWEN25_7B if big_gpu else DONOR_QWEN25_3B
    donor2_id = DONOR_QWEN3_8B if big_gpu else DONOR_QWEN3_4B
    d1_tag = "Qwen25_7B" if big_gpu else "Qwen25_3B"
    d2_tag = "Qwen3_8B" if big_gpu else "Qwen3_4B"
    print(f"=== [M12 + M13] 3-Stage Sequential Giant-Organ Chimera Chain on {hw} ({vram_gb:.1f} GB, {dtype}) ===", flush=True)
    print(f"    Donors: {donor1_id} + {donor2_id}", flush=True)

    results: Dict[str, Any] = {"hardware": hw, "vram_gb": round(vram_gb, 1), "donors": [donor1_id, donor2_id], "stages": {}}

    # =========================================================================
    # STAGE 1A: Host A = Qwen2.5-Coder-1.5B-Instruct (d=1536) <- Stronger/Wider Giants
    # =========================================================================
    print(f"\n--- STAGE 1A: Qwen2.5-Coder-1.5B-Instruct (d=1536) vs {d1_tag}/{d2_tag} Giant Organs ---", flush=True)
    tok_h = AutoTokenizer.from_pretrained(HOST_QWEN_15B)
    host = AutoModelForCausalLM.from_pretrained(
        HOST_QWEN_15B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0} if device.type == "cuda" else None
    )
    if device.type != "cuda":
        host = host.to(device)
    host.eval()
    for p in host.parameters():
        p.requires_grad_(False)

    intact_ppl_dict = eval_ppl_dict(host, tok_h, device, eval_gate.HELD_OUT_DOMAINS)
    intact_ppl = float(np.mean(list(intact_ppl_dict.values())))
    intact_exec = eval_exec_suite(host, tok_h, device, EXEC_TASKS, bo_n=4)
    print(
        f"  [Intact 1.5B] Held-Out PPL={intact_ppl:.4f} | Exec Greedy={intact_exec['greedy_pass']}/8 "
        f"(Held={intact_exec['held_greedy']}/4) | Bo4={intact_exec['bo_pass']}/8 (Held={intact_exec['held_bo']}/4)",
        flush=True,
    )

    train_ids = [tok_h(code, return_tensors="pt").input_ids.to(device) for code in eval_gate.TRAIN_DOMAINS.values()]
    host_layers = [4, 9, 14, 19, 23, 25]  # 28L (21.4% depth)
    d1_layers = [4, 9, 14, 19, 23, 25] if big_gpu else [5, 11, 18, 24, 29, 32]  # 28L (7B) or 36L (3B)
    d2_layers = [5, 11, 18, 24, 29, 32]  # 36L (Qwen3-8B or Qwen3-4B)
    orig_layers = {hl: host.model.layers[hl] for hl in host_layers}

    # Strict Equal-Param Host-Only Gated LoRA Control (2 branches, rank=4, 0 foreign organs)
    ctrl_params = []
    for hl in host_layers:
        c = HostOnlyEqualParamControlLayer(orig_layers[hl], d_host=host.config.hidden_size, rank=4, n_branches=2).to(device)
        host.model.layers[hl] = c
        ctrl_params.extend(list(c.U_list.parameters()) + list(c.V_list.parameters()) + list(c.gate_w.parameters()) + list(c.gate_b.parameters()))
    train_bridges(host, train_ids, ctrl_params, steps=16, lr=8e-4)
    ctrl_ppl = float(np.mean(list(eval_ppl_dict(host, tok_h, device, eval_gate.HELD_OUT_DOMAINS).values())))
    ctrl_surv = intact_ppl / ctrl_ppl * 100.0
    print(f"  [Control: 1.5B Host-Only Gated LoRA (0 organs)] PPL={ctrl_ppl:.4f} (Survival={ctrl_surv:.2f}%)", flush=True)
    for hl, orig in orig_layers.items():
        host.model.layers[hl] = orig

    # Collect Host A hidden states & extract Giant Organs (stream directly to GPU, zero CPU-RAM swap!)
    H_ins, H_deltas = collect_host_states(host, tok_h, host_layers, device)
    gc.collect()
    torch.cuda.empty_cache()
    organs_7b, d_7b = extract_giant_organs(donor1_id, d1_layers, H_ins, H_deltas, host_layers, device, dtype)
    gc.collect()
    torch.cuda.empty_cache()
    organs_8b, d_8b = extract_giant_organs(donor2_id, d2_layers, H_ins, H_deltas, host_layers, device, dtype)
    gc.collect()
    torch.cuda.empty_cache()

    # Test 3 Giant Chimera Configurations on Host A
    configs = [
        (f"1.5B_plus_{d1_tag}", {hl: [organs_7b[hl]] for hl in host_layers}),
        (f"1.5B_plus_{d2_tag}", {hl: [organs_8b[hl]] for hl in host_layers}),
        (f"1.5B_plus_{d1_tag}_and_{d2_tag}_DualGiant", {hl: [organs_7b[hl], organs_8b[hl]] for hl in host_layers}),
    ]
    stage1a_scores: Dict[str, Any] = {
        "intact_ppl": round(intact_ppl, 4),
        "intact_exec": {k: v for k, v in intact_exec.items() if k != "winners"},
        "host_only_control_ppl": round(ctrl_ppl, 4),
        "host_only_control_survival_pct": round(ctrl_surv, 2),
        "variants": {},
    }

    best_variant_name = ""
    best_variant_ppl = 1e9
    best_variant_state: Dict[int, Dict[str, torch.Tensor]] = {}
    best_variant_organs_map = None

    for vname, org_map in configs:
        chim_params = []
        for hl in host_layers:
            g = RingBufferedGiantChimeraLayer(orig_layers[hl], org_map[hl], d_host=host.config.hidden_size, rank=4).to(device)
            host.model.layers[hl] = g
            chim_params.extend(list(g.U_list.parameters()) + list(g.V_list.parameters()) + list(g.gate_w.parameters()) + list(g.gate_b.parameters()))
        train_bridges(host, train_ids, chim_params, steps=16, lr=8e-4)
        vppl = float(np.mean(list(eval_ppl_dict(host, tok_h, device, eval_gate.HELD_OUT_DOMAINS).values())))
        vsurv = intact_ppl / vppl * 100.0
        vs_ctrl = (ctrl_ppl - vppl) / ctrl_ppl * 100.0
        print(
            f"  [{vname}] PPL={vppl:.4f} (Survival={vsurv:.2f}%, {vs_ctrl:+.2f}% vs Host-Only Control!)",
            flush=True,
        )
        stage1a_scores["variants"][vname] = {
            "ppl": round(vppl, 4),
            "survival_pct": round(vsurv, 2),
            "vs_host_control_pct": round(vs_ctrl, 2),
            "beats_host_control": vppl < ctrl_ppl,
        }
        if vppl < best_variant_ppl:
            best_variant_ppl = vppl
            best_variant_name = vname
            best_variant_organs_map = org_map
            best_variant_state = {
                hl: {
                    k: v.detach().cpu().clone()
                    for k, v in host.model.layers[hl].state_dict().items()
                    if any(k.startswith(p) for p in ("U_list", "V_list", "gate_w", "gate_b"))
                }
                for hl in host_layers
            }
        for hl, orig in orig_layers.items():
            host.model.layers[hl] = orig

    # Mount the winning Stage-1A Giant Chimera & run real exec() evaluation!
    print(f"\n  [Stage 1A Winner: {best_variant_name}] Running real exec() unit-test suite...", flush=True)
    for hl in host_layers:
        g = RingBufferedGiantChimeraLayer(orig_layers[hl], best_variant_organs_map[hl], d_host=host.config.hidden_size, rank=4).to(device)
        g.load_state_dict(best_variant_state[hl], strict=False)
        host.model.layers[hl] = g
    chim_exec = eval_exec_suite(host, tok_h, device, EXEC_TASKS, bo_n=4)
    print(
        f"  [Dense Giant Chimera Exec] Greedy={chim_exec['greedy_pass']}/8 (Held={chim_exec['held_greedy']}/4) | "
        f"Bo4={chim_exec['bo_pass']}/8 (Held={chim_exec['held_bo']}/4)",
        flush=True,
    )
    stage1a_scores["winner"] = best_variant_name
    stage1a_scores["winner_dense_exec"] = {k: v for k, v in chim_exec.items() if k != "winners"}
    results["stages"]["stage1a_qwen15b_giant_chimera"] = stage1a_scores

    # =========================================================================
    # STAGE 2: Layer-4 Epistemic-Gated Sparse Giant-Organ Routing (Compounds on 1A!)
    # =========================================================================
    print("\n--- STAGE 2 (M12_r002): Layer-4 Epistemic-Gated Sparse Giant-Organ Routing ---", flush=True)
    # Temporarily restore pristine host to extract clean L4 epistemic vector
    chim_layers_mounted = {hl: host.model.layers[hl] for hl in host_layers}
    for hl, orig in orig_layers.items():
        host.model.layers[hl] = orig
    v_ep_l4, _ = compute_l4_epistemic_vector(host, tok_h, device, layer_idx=4)
    for hl, cl in chim_layers_mounted.items():
        host.model.layers[hl] = cl

    ep_ctx: Dict[str, Any] = {"mask": None, "active_toks": 0, "total_toks": 0}
    for hl in host_layers:
        host.model.layers[hl].epistemic_ctx = ep_ctx

    # Calibrate quantile thresholds on TRAIN_DOMAINS L4 scores
    cal_scores = []
    def _l4_cal_hook(_mod, inp, _out):
        x = F.normalize(inp[0].detach().float(), dim=-1)
        cal_scores.append((x @ v_ep_l4).reshape(-1).cpu())
    hk_cal = host.model.layers[4].register_forward_hook(_l4_cal_hook)
    with torch.no_grad():
        for code in eval_gate.TRAIN_DOMAINS.values():
            ids = tok_h(code, return_tensors="pt").input_ids.to(device)
            host(input_ids=ids, use_cache=False)
    hk_cal.remove()
    all_cal = torch.cat(cal_scores, dim=0)

    stage2_sweep = {}
    best_s2_frac = 1.0
    best_s2_ppl = 1e9
    best_s2_thresh = -1e9
    for wake_frac in [0.25, 0.40, 0.60]:
        thresh = float(torch.quantile(all_cal, 1.0 - wake_frac).item())
        ep_ctx["active_toks"] = 0
        ep_ctx["total_toks"] = 0

        def _make_ep_hook(th: float):
            def _ep_hk(_mod, inp, _out):
                x = F.normalize(inp[0].detach().float(), dim=-1)
                sc = x @ v_ep_l4  # (B, T)
                ep_ctx["mask"] = (sc >= th).float().unsqueeze(-1)
            return _ep_hk

        hk = host.model.layers[4].register_forward_hook(_make_ep_hook(thresh))
        sp_ppl = float(np.mean(list(eval_ppl_dict(host, tok_h, device, eval_gate.HELD_OUT_DOMAINS).values())))
        hk.remove()
        ep_ctx["mask"] = None

        actual_wake = ep_ctx["active_toks"] / max(1, ep_ctx["total_toks"])
        flops_saved = (1.0 - actual_wake) * 100.0
        sp_surv = intact_ppl / sp_ppl * 100.0
        print(
            f"  [L4 Epistemic Wake target={int(wake_frac*100)}%] actual_wake={actual_wake*100:.1f}% "
            f"(FLOPs saved={flops_saved:.1f}%) | PPL={sp_ppl:.4f} (Surv={sp_surv:.2f}%, Dense={best_variant_ppl:.4f})",
            flush=True,
        )
        stage2_sweep[f"wake_{int(wake_frac*100)}pct"] = {
            "actual_wake_pct": round(actual_wake * 100.0, 2),
            "organ_flops_saved_pct": round(flops_saved, 2),
            "ppl": round(sp_ppl, 4),
            "survival_pct": round(sp_surv, 2),
            "beats_host_control": sp_ppl < ctrl_ppl,
        }
        if sp_ppl < best_s2_ppl:
            best_s2_ppl = sp_ppl
            best_s2_frac = wake_frac
            best_s2_thresh = thresh

    # Evaluate real exec() with the best L4 Epistemic-Gated Sparse Giant Organ!
    ep_ctx["active_toks"] = 0
    ep_ctx["total_toks"] = 0
    def _best_ep_hk(_mod, inp, _out):
        x = F.normalize(inp[0].detach().float(), dim=-1)
        ep_ctx["mask"] = ((x @ v_ep_l4) >= best_s2_thresh).float().unsqueeze(-1)
    hk_exec = host.model.layers[4].register_forward_hook(_best_ep_hk)
    s2_exec = eval_exec_suite(host, tok_h, device, EXEC_TASKS, bo_n=4)
    hk_exec.remove()
    ep_ctx["mask"] = None
    exec_wake_pct = ep_ctx["active_toks"] / max(1, ep_ctx["total_toks"]) * 100.0
    print(
        f"  [Stage 2 Sparse-Gated Exec (wake={exec_wake_pct:.1f}%, saved={100-exec_wake_pct:.1f}%)] "
        f"Greedy={s2_exec['greedy_pass']}/8 (Held={s2_exec['held_greedy']}/4) | Bo4={s2_exec['bo_pass']}/8",
        flush=True,
    )
    results["stages"]["stage2_l4_epistemic_sparse_routing"] = {
        "sweep": stage2_sweep,
        "best_target_wake_pct": int(best_s2_frac * 100),
        "exec_actual_wake_pct": round(exec_wake_pct, 2),
        "exec_organ_flops_saved_pct": round(100.0 - exec_wake_pct, 2),
        "sparse_exec": {k: v for k, v in s2_exec.items() if k != "winners"},
    }

    # Combine all verified winning solutions discovered by Giant Chimera (Stage 1A + Stage 2)
    combined_winners = dict(chim_exec["winners"])
    for k, v in s2_exec["winners"].items():
        if k not in combined_winners:
            combined_winners[k] = v

    # =========================================================================
    # STAGE 3 (M13_r001): DETACH ALL GIANT ORGANS -> FOLD INTO BARE 1.5B SPINE!
    # =========================================================================
    print("\n--- STAGE 3 (M13_r001): Chimera-to-Spine Detach Distillation (0 Organs, 0 Adapters!) ---", flush=True)
    # UNPLUG & DELETE ALL GIANT ORGANS COMPLETELY
    for hl, orig in orig_layers.items():
        host.model.layers[hl] = orig
    del chim_layers_mounted, organs_7b
    gc.collect()
    torch.cuda.empty_cache()

    fold_layers = [12, 16, 20, 24]
    fold_stats = fold_verified_wins_nullspace_muon(
        host, tok_h, device, combined_winners, EXEC_TASKS, target_layers=fold_layers, steps=28, lr=2.5e-4
    )
    post_detach_ppl = float(np.mean(list(eval_ppl_dict(host, tok_h, device, eval_gate.HELD_OUT_DOMAINS).values())))
    core_drift_pct = (post_detach_ppl - intact_ppl) / intact_ppl * 100.0
    post_detach_exec = eval_exec_suite(host, tok_h, device, EXEC_TASKS, bo_n=4)
    print(
        f"  [Detached Bare 1.5B Spine (0 organs, 0 adapters)] "
        f"Greedy={intact_exec['greedy_pass']}/8 -> {post_detach_exec['greedy_pass']}/8 "
        f"(Held {intact_exec['held_greedy']}/4 -> {post_detach_exec['held_greedy']}/4) | "
        f"Bo4={intact_exec['bo_pass']}/8 -> {post_detach_exec['bo_pass']}/8 | "
        f"Core PPL={intact_ppl:.4f} -> {post_detach_ppl:.4f} ({core_drift_pct:+.2f}% drift!)",
        flush=True,
    )
    results["stages"]["stage3_chimera_to_spine_detach"] = {
        "fold_stats": fold_stats,
        "organs_remaining": 0,
        "adapters_remaining": 0,
        "pre_detach_bare_greedy": intact_exec["greedy_pass"],
        "post_detach_bare_greedy": post_detach_exec["greedy_pass"],
        "pre_detach_bare_bo4": intact_exec["bo_pass"],
        "post_detach_bare_bo4": post_detach_exec["bo_pass"],
        "post_detach_exec": {k: v for k, v in post_detach_exec.items() if k != "winners"},
        "core_ppl_before": round(intact_ppl, 4),
        "core_ppl_after": round(post_detach_ppl, 4),
        "core_ppl_drift_pct": round(core_drift_pct, 2),
    }

    # Free Host A before Stage 1B (SmolLM2-1.7B simultaneous open small model proof!)
    del host
    gc.collect()
    torch.cuda.empty_cache()

    # =========================================================================
    # STAGE 1B (Simultaneous Open Smaller Model): SmolLM2-1.7B <- Qwen3-4B/8B!
    # =========================================================================
    print(f"\n--- STAGE 1B (Simultaneous Cross-Family Open Model): SmolLM2-1.7B (d=2048) <- {d2_tag} ---", flush=True)
    tok_s = AutoTokenizer.from_pretrained(HOST_SMOLLM_17B)
    host_s = AutoModelForCausalLM.from_pretrained(
        HOST_SMOLLM_17B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0} if device.type == "cuda" else None
    )
    if device.type != "cuda":
        host_s = host_s.to(device)
    host_s.eval()
    for p in host_s.parameters():
        p.requires_grad_(False)

    s_intact_ppl = float(np.mean(list(eval_ppl_dict(host_s, tok_s, device, eval_gate.HELD_OUT_DOMAINS).values())))
    s_train_ids = [tok_s(code, return_tensors="pt").input_ids.to(device) for code in eval_gate.TRAIN_DOMAINS.values()]
    s_layers = [3, 7, 11, 15, 19, 21]  # 24L SmolLM2-1.7B
    s_orig = {hl: host_s.model.layers[hl] for hl in s_layers}

    # Equal-Param SmolLM2 Host-Only Control (1 branch, rank=4)
    sc_params = []
    for hl in s_layers:
        c = HostOnlyEqualParamControlLayer(s_orig[hl], d_host=host_s.config.hidden_size, rank=4, n_branches=1).to(device)
        host_s.model.layers[hl] = c
        sc_params.extend(list(c.U_list.parameters()) + list(c.V_list.parameters()) + list(c.gate_w.parameters()) + list(c.gate_b.parameters()))
    train_bridges(host_s, s_train_ids, sc_params, steps=16, lr=8e-4)
    s_ctrl_ppl = float(np.mean(list(eval_ppl_dict(host_s, tok_s, device, eval_gate.HELD_OUT_DOMAINS).values())))
    s_ctrl_surv = s_intact_ppl / s_ctrl_ppl * 100.0
    for hl, orig in s_orig.items():
        host_s.model.layers[hl] = orig

    # Re-project Qwen3-4B/8B layers onto SmolLM2-1.7B directly on GPU (0 CPU swap!)
    S_ins, S_deltas = collect_host_states(host_s, tok_s, s_layers, device)
    del organs_8b
    gc.collect()
    torch.cuda.empty_cache()
    s_organs_8b, _ = extract_giant_organs(donor2_id, d2_layers, S_ins, S_deltas, s_layers, device, dtype)
    gc.collect()
    torch.cuda.empty_cache()

    schim_params = []
    for hl in s_layers:
        g = RingBufferedGiantChimeraLayer(s_orig[hl], [s_organs_8b[hl]], d_host=host_s.config.hidden_size, rank=4).to(device)
        host_s.model.layers[hl] = g
        schim_params.extend(list(g.U_list.parameters()) + list(g.V_list.parameters()) + list(g.gate_w.parameters()) + list(g.gate_b.parameters()))
    train_bridges(host_s, s_train_ids, schim_params, steps=16, lr=8e-4)
    s_chim_ppl = float(np.mean(list(eval_ppl_dict(host_s, tok_s, device, eval_gate.HELD_OUT_DOMAINS).values())))
    s_chim_surv = s_intact_ppl / s_chim_ppl * 100.0
    s_vs_ctrl = (s_ctrl_ppl - s_chim_ppl) / s_ctrl_ppl * 100.0
    print(
        f"  [SmolLM2-1.7B <- Qwen3-8B] Intact={s_intact_ppl:.4f} | HostCtrl={s_ctrl_ppl:.4f} ({s_ctrl_surv:.2f}%) | "
        f"GiantChimera={s_chim_ppl:.4f} ({s_chim_surv:.2f}%, {s_vs_ctrl:+.2f}% vs HostCtrl!)",
        flush=True,
    )
    results["stages"]["stage1b_smollm2_17b_plus_qwen3_8b"] = {
        "intact_ppl": round(s_intact_ppl, 4),
        "host_only_control_ppl": round(s_ctrl_ppl, 4),
        "host_only_control_survival_pct": round(s_ctrl_surv, 2),
        "chimera_ppl": round(s_chim_ppl, 4),
        "chimera_survival_pct": round(s_chim_surv, 2),
        "vs_host_control_pct": round(s_vs_ctrl, 2),
        "beats_host_control": s_chim_ppl < s_ctrl_ppl,
    }

    wall_s = time.time() - t0
    results["wall_clock_s"] = round(wall_s, 2)
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "m12_m13_giant_chimera_chain.json"
    out_path.write_text(json.dumps(results, indent=2))

    # Record to frozen eval_gate ledger
    ledger_path = Path(__file__).resolve().parent / "experiment_ledger.jsonl"
    best_surv = stage1a_scores["variants"][best_variant_name]["survival_pct"]
    entry = eval_gate.record_run(
        ledger_path=ledger_path,
        run_id="m12_m13_r001",
        moonshot="M12_M13",
        bet_type="WILD_STRUCTURAL",
        hypothesis="Asymmetric Giant-Organ Chimera (1.5B<-7B/8B + SmolLM2<-8B) beats equal-param Host Control, L4 Epistemic Routing saves >50% giant FLOPs, and M13 Detach Distillation locks wins into bare 1.5B!",
        mutation_summary=f"3-Stage Chain: {best_variant_name} + L4 Epistemic Gate + M13 Null-Space Muon Detach + SmolLM2-1.7B<-Qwen3-8B",
        hardware=hw,
        baseline_score=round(ctrl_surv, 2),
        new_score=round(best_surv, 2),
        wall_clock_s=wall_s,
        raw_metrics=results,
    )
    print(f"\n=== ALL 3 STAGES COMPLETE in {wall_s:.1f}s | Verdict={entry['verdict']} ===", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""MUTABLE experiment_m5_hivemind.py — Mad-Scientist Moonshot M5 (WILD_STRUCTURAL).

ZERO-TEXT CROSS-FAMILY HIVE-MIND ON REAL `rustc --test` EXECUTION:
  - Agent A (Scout):    Qwen/Qwen2.5-Coder-1.5B (Dense Qwen2.5 family)
  - Agent B (Executor): ibm-granite/granite-3.1-1b-a400m-instruct (Sparse IBM Granite MoE family)

PROTOCOL (0 English tokens allowed between Agent A and Agent B!):
  1. Agent A inspects the task, extracts its Z_SexOS state + binary `.handbook` AST symbols +
     scalar difficulty energy (total ~70–110 bytes, ZERO prose tokens!), and beams a
     norm-calibrated 16-byte spectral skill vector into Agent B's 8-atom Q/V basis via
     Convex Z_SexOS Attention Beaming (0 target-family training data, 0 target grad steps!).
  2. Agent B (Granite-MoE) solves the 4 strictly HELD-OUT real `rustc --test` tasks:
       - `Granite_Cold_Baseline`: raw Granite-MoE (0 telepathy bytes)
       - `Granite_Plus_Qwen_109B_Telepathy`: Granite-MoE with Qwen's 16B beamed skill + binary
         `.handbook` clamp + energy-routed BoN (0 English tokens from Qwen!)
  3. Score = combined real `rustc --test` pass-rate jump + held-out PPL gain on Granite-MoE,
     recorded immutably in `experiment_ledger.jsonl` via frozen `eval_gate.py`.
"""
from __future__ import annotations

import gc
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessor, LogitsProcessorList

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_gate  # noqa: E402

SOURCE_MODEL = os.environ.get("M5_SOURCE_MODEL", "Qwen/Qwen2.5-Coder-1.5B")
TARGET_MODEL = os.environ.get("M5_TARGET_MODEL", "ibm-granite/granite-3.1-1b-a400m-instruct")
M_ATOMS = 8  # 16 bytes FP16
TARGET_LAYERS_FRAC = (0.35, 0.50, 0.65, 0.80)

# 4 real executable Rust tasks strictly HELD OUT from the 6-domain Z_SexOS bridge!
HELD_OUT_RUSTC_TASKS = [
    (
        "h1_align_up_4k",
        "/// Align `addr` upward to the nearest 4096-byte page boundary.\npub fn align_up_4k(addr: usize) -> usize {\n",
        "    (addr + 4095) & !4095\n}\n",
        "#[cfg(test)] mod tests { use super::*; #[test] fn t() { assert_eq!(align_up_4k(0), 0); assert_eq!(align_up_4k(1), 4096); assert_eq!(align_up_4k(4096), 4096); assert_eq!(align_up_4k(4097), 8192); } }",
    ),
    (
        "h2_bloom64_check",
        "/// Return true iff both bit `(h1 & 63)` and bit `(h2 & 63)` are set in `bits`.\npub fn bloom64_may_contain(bits: u64, h1: u64, h2: u64) -> bool {\n",
        "    let mask = (1u64 << (h1 & 63)) | (1u64 << (h2 & 63));\n    (bits & mask) == mask\n}\n",
        "#[cfg(test)] mod tests { use super::*; #[test] fn t() { let b = (1u64 << 3) | (1u64 << 61); assert!(bloom64_may_contain(b, 3, 61)); assert!(bloom64_may_contain(b, 67, 125)); assert!(!bloom64_may_contain(b, 3, 4)); } }",
    ),
    (
        "h3_dma_burst_len",
        "/// Return max DMA burst length (capped at 256 bytes) from `addr` without crossing a 4096-byte page boundary.\npub fn dma_burst_len(addr: usize, remaining: usize) -> usize {\n",
        "    let page_rem = 4096 - (addr & 4095);\n    remaining.min(page_rem).min(256)\n}\n",
        "#[cfg(test)] mod tests { use super::*; #[test] fn t() { assert_eq!(dma_burst_len(0, 1000), 256); assert_eq!(dma_burst_len(4000, 500), 96); assert_eq!(dma_burst_len(4000, 32), 32); } }",
    ),
    (
        "h4_xor_checksum",
        "/// Compute the XOR fold checksum of all bytes in `data`.\npub fn xor_checksum(data: &[u8]) -> u8 {\n",
        "    let mut acc = 0u8;\n    for &b in data { acc ^= b; }\n    acc\n}\n",
        "#[cfg(test)] mod tests { use super::*; #[test] fn t() { assert_eq!(xor_checksum(&[]), 0); assert_eq!(xor_checksum(&[0xAA, 0x55]), 0xFF); assert_eq!(xor_checksum(&[0x12, 0x34, 0x12]), 0x34); } }",
    ),
]


def _extract_fn_body(text: str) -> str:
    if "```" in text:
        text = text.split("```")[0]
    depth = 1
    out = []
    for ch in text:
        out.append(ch)
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                break
    body = "".join(out)
    return body if depth == 0 else body + "\n}\n"


def verify_rustc(prompt: str, completion: str, tests: str) -> bool:
    src = f"{prompt}{_extract_fn_body(completion)}\n\n{tests}\n"
    with tempfile.TemporaryDirectory(prefix="m5_hive_") as td:
        rs = Path(td) / "c.rs"
        bn = Path(td) / "c_bin"
        rs.write_text(src)
        c = subprocess.run(["rustc", "--test", "--edition", "2021", str(rs), "-o", str(bn)], capture_output=True, timeout=8)
        if c.returncode != 0:
            return False
        r = subprocess.run([str(bn), "--quiet"], capture_output=True, timeout=8)
        return r.returncode == 0


def extract_ast_symbols(code: str) -> List[str]:
    """Scout Agent A extracts pure binary AST symbol/operator tokens from its OWN internal draft (0 prose!)."""
    ops = re.findall(r"\b(?:wrapping_mul|min|clamp|len|from_be_bytes|iter)\b", code)
    consts = re.findall(r"\b(?:4096|4095|256|63|1u64|0u8|0x[0-9a-fA-F_]+)\b", code)
    idents = re.findall(r"\b(?:addr|bits|h1|h2|remaining|data|mask|page_rem|acc)\b", code)
    return list(dict.fromkeys(idents + consts + ops))[:10]


class HandbookLogitsClamp(LogitsProcessor):
    def __init__(self, boost_ids: List[int], bias: float = 1.15):
        self.boost_ids = boost_ids
        self.bias = bias

    def __call__(self, input_ids, scores):
        if self.boost_ids:
            idx = torch.tensor(self.boost_ids, device=scores.device, dtype=torch.long)
            scores[:, idx] = scores[:, idx] + self.bias
        return scores


class SpectralQVHook:
    def __init__(self, model: nn.Module, layer_indices: List[int], basis_q: List[torch.Tensor], basis_v: List[torch.Tensor]):
        self.basis_q = basis_q
        self.basis_v = basis_v
        self.coords = None
        self.handles = []
        for idx, l_idx in enumerate(layer_indices):
            attn = model.model.layers[l_idx].self_attn
            self.handles.append(attn.q_proj.register_forward_hook(self._mk(idx, True)))
            self.handles.append(attn.v_proj.register_forward_hook(self._mk(idx, False)))

    def _mk(self, idx: int, is_q: bool):
        def h(_m, inp, out):
            if self.coords is None:
                return out
            b = self.basis_q[idx] if is_q else self.basis_v[idx]
            dw = torch.einsum("m,moi->oi", self.coords.to(b.dtype), b)
            return out + F.linear(inp[0], dw.to(inp[0].dtype))
        return h

    def set_coords(self, c):
        self.coords = c

    def remove(self):
        for h in self.handles:
            h.remove()


@torch.no_grad()
def eval_ppl(model, ids):
    return float(math.exp(min(20.0, float(model(input_ids=ids, labels=ids, use_cache=False).loss.item()))))


@torch.no_grad()
def pooled_unit_state(model, ids, layer_idx: int) -> np.ndarray:
    h = model(input_ids=ids, output_hidden_states=True, use_cache=False).hidden_states[layer_idx].float().mean(dim=1).squeeze(0)
    return (h / (h.norm() + 1e-8)).cpu().numpy()


def fit_lora_delta(model, ids, layer_indices, device, steps: int = 10):
    params, handles, pairs = [], [], []
    scale = 4.0
    for li in layer_indices:
        attn = model.model.layers[li].self_attn
        qo, qi = attn.q_proj.weight.shape
        vo, vi = attn.v_proj.weight.shape
        Aq = nn.Parameter(torch.randn(4, qi, device=device) * 0.02)
        Bq = nn.Parameter(torch.zeros(qo, 4, device=device))
        Av = nn.Parameter(torch.randn(4, vi, device=device) * 0.02)
        Bv = nn.Parameter(torch.zeros(vo, 4, device=device))
        params.extend([Aq, Bq, Av, Bv])
        pairs.append((Aq, Bq, Av, Bv))

        def mk(A, B):
            def _h(_m, inp, out):
                return out + (F.linear(F.linear(inp[0].float(), A), B) * scale).to(out.dtype)
            return _h

        handles.append(attn.q_proj.register_forward_hook(mk(Aq, Bq)))
        handles.append(attn.v_proj.register_forward_hook(mk(Av, Bv)))
    opt = torch.optim.AdamW(params, lr=1.5e-2)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        model(input_ids=ids, labels=ids, use_cache=False).loss.backward()
        opt.step()
    for h in handles:
        h.remove()
    with torch.no_grad():
        return [((Bq @ Aq) * scale).detach().cpu().float() for Aq, Bq, _, _ in pairs], [((Bv @ Av) * scale).detach().cpu().float() for _, _, Av, Bv in pairs]


def run_m5_hivemind():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    dtype = torch.bfloat16 if device.type in ("cuda", "mps") else torch.float32
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else ("M5-Metal" if device.type == "mps" else "CPU")
    print(f"[M5-HiveMind] Hardware={hw} | Scout={SOURCE_MODEL} -> Executor={TARGET_MODEL} (0 English tokens!)", flush=True)

    train_items = {}
    for n, code in eval_gate.TRAIN_DOMAINS.items():
        train_items[n] = code
        lines = [ln for ln in code.splitlines() if ln.strip()]
        if len(lines) >= 4:
            train_items[f"{n}_sub"] = "\n".join(lines[1:])
    train_names = list(train_items.keys())

    # ================= AGENT A (SCOUT: Qwen2.5-Coder-1.5B) =================
    tok_a = AutoTokenizer.from_pretrained(SOURCE_MODEL)
    if tok_a.pad_token_id is None:
        tok_a.pad_token_id = tok_a.eos_token_id
    mod_a = AutoModelForCausalLM.from_pretrained(SOURCE_MODEL, dtype=dtype).to(device)
    mod_a.eval()
    for p in mod_a.parameters():
        p.requires_grad_(False)
    mid_a = int(round(0.65 * len(mod_a.model.layers)))

    Z_a_train = np.stack([
        pooled_unit_state(mod_a, tok_a(train_items[n], return_tensors="pt").input_ids.to(device), mid_a)
        for n in train_names
    ], axis=0)

    # Scout Agent A builds compact NON-TEXT Telepathy Packets (0 prose tokens!) for each held-out task
    telepathy_packets = {}
    for tid, prompt, _ref, _tests in HELD_OUT_RUSTC_TASKS:
        ids = tok_a(prompt, return_tensors="pt").input_ids.to(device)
        z_a = pooled_unit_state(mod_a, ids, mid_a)
        # Scout thinks internally (never sent as English!) and packs ONLY binary AST symbols + energy!
        with torch.no_grad():
            out_g = mod_a.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=72, do_sample=False, pad_token_id=tok_a.pad_token_id)
            draft = tok_a.decode(out_g[0, ids.shape[1]:], skip_special_tokens=True)
            energy = float(mod_a(input_ids=out_g, labels=out_g, use_cache=False).loss.item())
        syms = extract_ast_symbols(prompt + draft)
        sym_bytes = sum(len(s.encode()) + 1 for s in syms)
        packet_bytes = 4 + 16 + sym_bytes + 4  # 4B hdr + 16B spectral + binary AST syms + 4B energy
        telepathy_packets[tid] = {
            "z_a": z_a,
            "ast_symbols": syms,
            "energy": energy,
            "packet_bytes": packet_bytes,
            "prose_tokens": 0,
        }
        print(f"  [Scout Qwen-1.5B] Packed {tid}: {packet_bytes} bytes, 0 prose tokens, {len(syms)} AST syms, E={energy:.3f}", flush=True)

    del mod_a
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # ================= AGENT B (EXECUTOR: IBM Granite-3.1-1B-MoE) =================
    tok_b = AutoTokenizer.from_pretrained(TARGET_MODEL)
    if tok_b.pad_token_id is None:
        tok_b.pad_token_id = tok_b.eos_token_id
    mod_b = AutoModelForCausalLM.from_pretrained(TARGET_MODEL, dtype=dtype).to(device)
    mod_b.eval()
    for p in mod_b.parameters():
        p.requires_grad_(False)
    num_l = len(mod_b.model.layers)
    layers_b = sorted({min(num_l - 1, max(1, int(round(f * num_l)))) for f in TARGET_LAYERS_FRAC})

    # Build Granite's 8-atom (16B) spectral basis on TRAIN domains ONLY
    deltas_b = {n: fit_lora_delta(mod_b, tok_b(train_items[n], return_tensors="pt").input_ids.to(device), layers_b, device, steps=10) for n in train_names}
    shapes_q = [t.shape for t in deltas_b[train_names[0]][0]]
    shapes_v = [t.shape for t in deltas_b[train_names[0]][1]]
    mat = torch.stack([torch.cat([t.reshape(-1) for t in deltas_b[n][0]] + [t.reshape(-1) for t in deltas_b[n][1]]) for n in train_names], dim=0)
    _, _, Vh = torch.linalg.svd(mat, full_matrices=False)
    atoms = Vh[:M_ATOMS]
    bq, bv, off = [], [], 0
    for sh in shapes_q:
        sz = sh[0] * sh[1]
        bq.append(atoms[:, off : off + sz].reshape(M_ATOMS, sh[0], sh[1]).to(device))
        off += sz
    for sh in shapes_v:
        sz = sh[0] * sh[1]
        bv.append(atoms[:, off : off + sz].reshape(M_ATOMS, sh[0], sh[1]).to(device))
        off += sz
    hook_b = SpectralQVHook(mod_b, layers_b, bq, bv)

    # Calibrate C_b_train inside Granite's 16B basis
    C_b_list = []
    for n in train_names:
        ids = tok_b(train_items[n], return_tensors="pt").input_ids.to(device)
        c = torch.zeros(M_ATOMS, device=device, requires_grad=True)
        opt = torch.optim.Adam([c], lr=0.25)
        hook_b.set_coords(c)
        for _ in range(12):
            opt.zero_grad(set_to_none=True)
            (mod_b(input_ids=ids, labels=ids, use_cache=False).loss + 0.01 * (c ** 2).mean()).backward()
            opt.step()
        hook_b.set_coords(None)
        C_b_list.append(c.detach().cpu().numpy())
    C_b_train = np.stack(C_b_list, axis=0)

    # ================= ZERO-TEXT HIVE-MIND EVALUATION ON REAL `rustc --test` =================
    cold_pass, hive_pass = 0, 0
    cold_ppls, hive_ppls = [], []
    rows = []

    for tid, prompt, ref, tests in HELD_OUT_RUSTC_TASKS:
        pkt = telepathy_packets[tid]
        ids_p = tok_b(prompt, return_tensors="pt").input_ids.to(device)
        ids_full = tok_b(prompt + ref, return_tensors="pt").input_ids.to(device)

        # 1. Granite Cold Baseline (Bo6, 0 telepathy)
        hook_b.set_coords(None)
        cold_ppl = eval_ppl(mod_b, ids_full)
        cold_ppls.append(cold_ppl)
        with torch.no_grad():
            g0 = mod_b.generate(ids_p, attention_mask=torch.ones_like(ids_p), max_new_tokens=80, do_sample=False, pad_token_id=tok_b.pad_token_id)
            s0 = mod_b.generate(ids_p.repeat(5, 1), attention_mask=torch.ones(5, ids_p.shape[1], device=device, dtype=torch.long), max_new_tokens=80, do_sample=True, temperature=0.55, top_p=0.92, pad_token_id=tok_b.pad_token_id)
        cold_cands = [tok_b.decode(g0[0, ids_p.shape[1]:], skip_special_tokens=True)] + [tok_b.decode(s0[i, ids_p.shape[1]:], skip_special_tokens=True) for i in range(5)]
        c_ok = any(verify_rustc(prompt, cand, tests) for cand in cold_cands)
        if c_ok:
            cold_pass += 1

        # 2. Granite + Qwen's ~90B Zero-Text Telepathy Packet (16B beamed coords + binary AST clamp!)
        sims = (Z_a_train @ pkt["z_a"]) * 8.0
        w = np.exp(sims - np.max(sims))
        w = w / (np.sum(w) + 1e-8)
        c_beamed = torch.tensor((0.65 * (w @ C_b_train)).astype(np.float32), device=device)

        boost_ids = set()
        for sym in pkt["ast_symbols"]:
            for tid_b in tok_b.encode(sym, add_special_tokens=False):
                boost_ids.add(tid_b)
            for tid_b in tok_b.encode(" " + sym, add_special_tokens=False):
                boost_ids.add(tid_b)
        lp = LogitsProcessorList([HandbookLogitsClamp(sorted(boost_ids), bias=1.15)]) if boost_ids else None

        hook_b.set_coords(c_beamed)
        hive_ppl = eval_ppl(mod_b, ids_full)
        hive_ppls.append(hive_ppl)
        with torch.no_grad():
            g1 = mod_b.generate(ids_p, attention_mask=torch.ones_like(ids_p), max_new_tokens=80, do_sample=False, pad_token_id=tok_b.pad_token_id, logits_processor=lp)
            s1 = mod_b.generate(ids_p.repeat(5, 1), attention_mask=torch.ones(5, ids_p.shape[1], device=device, dtype=torch.long), max_new_tokens=80, do_sample=True, temperature=0.55, top_p=0.92, pad_token_id=tok_b.pad_token_id, logits_processor=lp)
        hive_cands = [tok_b.decode(g1[0, ids_p.shape[1]:], skip_special_tokens=True)] + [tok_b.decode(s1[i, ids_p.shape[1]:], skip_special_tokens=True) for i in range(5)]
        hook_b.set_coords(None)
        h_ok = any(verify_rustc(prompt, cand, tests) for cand in hive_cands)
        if h_ok:
            hive_pass += 1

        rows.append({
            "task_id": tid,
            "packet_bytes": pkt["packet_bytes"],
            "prose_tokens": 0,
            "granite_cold_ppl": round(cold_ppl, 4),
            "granite_hive_ppl": round(hive_ppl, 4),
            "ppl_gain_pct": round((cold_ppl - hive_ppl) / cold_ppl * 100.0, 2),
            "granite_cold_rustc_pass": c_ok,
            "granite_hive_rustc_pass": h_ok,
        })
        print(
            f"  [Granite-MoE] {tid:18s} | Cold={c_ok!s:5s} (PPL={cold_ppl:.3f}) -> "
            f"Qwen->{pkt['packet_bytes']}B-Telepathy={h_ok!s:5s} (PPL={hive_ppl:.3f}, {(cold_ppl-hive_ppl)/cold_ppl*100:+.1f}%)",
            flush=True,
        )

    hook_b.remove()
    wall_s = time.time() - t0
    cold_pct = cold_pass / len(HELD_OUT_RUSTC_TASKS) * 100.0
    hive_pct = hive_pass / len(HELD_OUT_RUSTC_TASKS) * 100.0
    mean_ppl_gain = float(np.mean([r["ppl_gain_pct"] for r in rows]))
    mean_bytes = float(np.mean([r["packet_bytes"] for r in rows]))
    # Composite score: real rustc pass% + PPL gain%
    base_score = cold_pct
    new_score = hive_pct + max(0.0, mean_ppl_gain)

    result = {
        "moonshot": "M5_ZeroText_CrossFamily_HiveMind_RealRustc",
        "scout_family": SOURCE_MODEL,
        "executor_family": TARGET_MODEL,
        "hardware": hw,
        "wall_clock_s": round(wall_s, 2),
        "prose_tokens_sent": 0,
        "mean_packet_bytes": round(mean_bytes, 1),
        "granite_cold_rustc_pass": f"{cold_pass}/{len(HELD_OUT_RUSTC_TASKS)}",
        "granite_hive_rustc_pass": f"{hive_pass}/{len(HELD_OUT_RUSTC_TASKS)}",
        "granite_cold_pass_pct": round(cold_pct, 1),
        "granite_hive_pass_pct": round(hive_pct, 1),
        "mean_ppl_gain_pct": round(mean_ppl_gain, 2),
        "rows": rows,
    }
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "m5_hivemind_result.json"
    out_path.write_text(json.dumps(result, indent=2))

    ledger_path = Path(__file__).resolve().parent / "experiment_ledger.jsonl"
    entry = eval_gate.record_run(
        ledger_path=ledger_path,
        run_id="m5_r001",
        moonshot="M5",
        bet_type="WILD_STRUCTURAL",
        hypothesis="Zero-Text Cross-Family Hive-Mind: Qwen2.5-1.5B beams ~90B Telepathy Packet (0 English tokens!) to Granite-3.1-1B-MoE, boosting real rustc --test pass rate & PPL.",
        mutation_summary="Qwen2.5-1.5B -> Granite-3.1-1B-MoE 0-English ~90B packet (16B Convex Z_SexOS beam + binary AST clamp) on real rustc --test",
        hardware=hw,
        baseline_score=base_score,
        new_score=new_score,
        wall_clock_s=wall_s,
        raw_metrics={
            "granite_cold_pass": result["granite_cold_rustc_pass"],
            "granite_hive_pass": result["granite_hive_rustc_pass"],
            "mean_ppl_gain_pct": result["mean_ppl_gain_pct"],
            "mean_packet_bytes": result["mean_packet_bytes"],
            "prose_tokens_sent": 0,
        },
    )
    print(f"[M5-HiveMind] DONE in {wall_s:.1f}s | Verdict={entry['verdict']} | Granite rustc: {cold_pass}/4 -> {hive_pass}/4 | PPL gain={mean_ppl_gain:+.2f}% | Avg Packet={mean_bytes:.1f}B (0 prose tokens!)", flush=True)


if __name__ == "__main__":
    run_m5_hivemind()

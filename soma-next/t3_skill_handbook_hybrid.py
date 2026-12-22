#!/usr/bin/env python3
"""Track 3 [Soma-Next]: Fixing Proof_A via 3-Channel Orthogonal Decomposition:
  1. 16-Byte Spectral Skill Capsule (low-rank weight steering for domain idioms)
  2. Zero-RAM `.handbook` Eidetic Clamp (auto-extracted structured Rust symbol table
     applied via (a) Zero-KV causal prefix-trie logit bias and/or (b) compact header digest)
  3. 25% Eidetic-Layer KIVI-INT3 KV (only 6/24 layers retain 3.25-bit KIVI-Had64 KV on
     the compact digest; the other 18/24 layers store 0 prefix KV bytes)

Evaluated head-to-head on the EXACT 4 unseen Rust codebase domains from Proof_A
(Qwen/Qwen2.5-Coder-0.5B, Apple Silicon Metal / MLX, 0.00 CU), with strict zero
train/test leakage (all capsules, `.handbook` tables, and digests are derived
exclusively from `context_prefix`, never from `held_out_query`).
"""
from __future__ import annotations

import json
import math
import re
import time
from collections import defaultdict
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx_lm
from mlx_lm.models.base import scaled_dot_product_attention
import numpy as np

OUT_PATH = Path(__file__).parent / "t3_results.json"

# Exact 12 general Rust domains from Proof_A for offline 1.58-bit spectral basis
BASIS_DOMAINS = [
    ("frame_parser", "pub struct Frame { pub magic: u32, pub len: u16, pub flags: u16 }\npub fn parse_frame(b: &[u8]) -> Option<Frame> { if b.len() < 8 { return None; } Some(Frame { magic: u32::from_be_bytes(b[0..4].try_into().ok()?), len: u16::from_be_bytes(b[4..6].try_into().ok()?), flags: u16::from_be_bytes(b[6..8].try_into().ok()?) }) }"),
    ("ring_buffer", "pub struct Ring<const N: usize> { data: [u8; N], r: usize, w: usize }\nimpl<const N: usize> Ring<N> { pub fn push(&mut self, v: u8) -> bool { if self.w - self.r == N { return false; } self.data[self.w % N] = v; self.w += 1; true } pub fn pop(&mut self) -> Option<u8> { if self.r == self.w { return None; } let v = self.data[self.r % N]; self.r += 1; Some(v) } }"),
    ("page_alloc", "pub const PAGE_SIZE: usize = 4096;\npub fn align_up(addr: usize) -> usize { (addr + PAGE_SIZE - 1) & !(PAGE_SIZE - 1) }\npub fn align_down(addr: usize) -> usize { addr & !(PAGE_SIZE - 1) }"),
    ("crc_hash", "pub fn crc16_ccitt(buf: &[u8]) -> u16 { let mut crc: u16 = 0xFFFF; for &b in buf { crc ^= (b as u16) << 8; for _ in 0..8 { crc = if (crc & 0x8000) != 0 { (crc << 1) ^ 0x1021 } else { crc << 1 }; } } crc }"),
    ("hid_touch", "pub struct TouchEvent { pub id: u8, pub x: u16, pub y: u16, pub pressure: u8 }\npub fn clamp_coord(v: u16, max: u16) -> u16 { if v > max { max } else { v } }"),
    ("net_ipv4", "pub fn ipv4_checksum(hdr: &[u8]) -> u16 { let mut sum: u32 = 0; for c in hdr.chunks_exact(2) { sum += u16::from_be_bytes([c[0], c[1]]) as u32; } while (sum >> 16) != 0 { sum = (sum & 0xFFFF) + (sum >> 16); } !(sum as u16) }"),
    ("daw_dsp", "pub fn mix_stereo(dst: &mut [f32], src: &[f32], gain: f32) { for (d, &s) in dst.iter_mut().zip(src.iter()) { *d = (*d + s * gain).clamp(-1.0, 1.0); } }"),
    ("acl_guard", "pub struct CapToken { pub pid: u32, pub perms: u32, pub epoch: u64 }\nimpl CapToken { pub fn allows(&self, mask: u32) -> bool { (self.perms & mask) == mask } }"),
    ("varint_dec", "pub fn decode_u64_varint(buf: &[u8]) -> Option<(u64, usize)> { let mut v = 0u64; for (i, &b) in buf.iter().take(10).enumerate() { v |= ((b & 0x7F) as u64) << (7 * i); if b & 0x80 == 0 { return Some((v, i + 1)); } } None }"),
    ("slab_free", "pub struct Slab { free_head: Option<usize>, used: usize }\nimpl Slab { pub fn alloc_idx(&mut self) -> Option<usize> { let idx = self.free_head?; self.used += 1; self.free_head = None; Some(idx) } }"),
    ("midi_note", "pub struct MidiMsg { pub status: u8, pub data1: u8, pub data2: u8 }\nimpl MidiMsg { pub fn is_note_on(&self) -> bool { (self.status & 0xF0) == 0x90 && self.data2 > 0 } }"),
    ("bit_flags", "pub fn set_bit(mask: u64, bit: u32) -> u64 { if bit < 64 { mask | (1u64 << bit) } else { mask } }\npub fn test_bit(mask: u64, bit: u32) -> bool { bit < 64 && ((mask >> bit) & 1) == 1 }"),
]

# Exact 4 unseen Rust codebase tasks from Proof_A
UNSEEN_CODEBASE_TASKS = [
    (
        "strata_dma_pager",
        """// Module: strata_dma_pager (4 KiB coalesced NVMe DMA planner for SexOS)
pub const STRATA_PAGE_BYTES: u64 = 4096;
pub const STRATA_MAX_GAP_BYTES: u64 = 16384;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExpertBlockReq {
    pub layer_id: u16,
    pub expert_id: u16,
    pub offset_bytes: u64,
    pub len_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CoalescedDmaBurst {
    pub aligned_start: u64,
    pub aligned_end: u64,
    pub block_count: usize,
}

#[inline]
pub fn align_down_4k(addr: u64) -> u64 {
    addr & !(STRATA_PAGE_BYTES - 1)
}

#[inline]
pub fn align_up_4k(addr: u64) -> u64 {
    (addr + STRATA_PAGE_BYTES - 1) & !(STRATA_PAGE_BYTES - 1)
}

pub fn merge_dma_bursts(reqs: &[ExpertBlockReq], max_gap: u64) -> Vec<CoalescedDmaBurst> {
    if reqs.is_empty() {
        return Vec::new();
    }
    let mut spans: Vec<(u64, u64)> = reqs
        .iter()
        .map(|r| (align_down_4k(r.offset_bytes), align_up_4k(r.offset_bytes + r.len_bytes)))
        .collect();
    spans.sort_unstable_by_key(|&(s, e)| (s, e));
    let mut out: Vec<CoalescedDmaBurst> = Vec::new();
    let (mut cur_s, mut cur_e) = spans[0];
    let mut cur_n = 1usize;
    for &(s, e) in &spans[1..] {
        if s <= cur_e.saturating_add(max_gap) {
            cur_e = cur_e.max(e);
            cur_n += 1;
        } else {
            out.push(CoalescedDmaBurst { aligned_start: cur_s, aligned_end: cur_e, block_count: cur_n });
            cur_s = s;
            cur_e = e;
            cur_n = 1;
        }
    }
    out.push(CoalescedDmaBurst { aligned_start: cur_s, aligned_end: cur_e, block_count: cur_n });
    out
}
""",
        """// Held-out usage: compute total DMA bytes and burst efficiency
pub fn summarize_dma_plan(reqs: &[ExpertBlockReq]) -> (usize, u64) {
    let bursts = merge_dma_bursts(reqs, STRATA_MAX_GAP_BYTES);
    let total_bytes: u64 = bursts.iter().map(|b| b.aligned_end - b.aligned_start).sum();
    (bursts.len(), total_bytes)
}

pub fn is_burst_page_aligned(b: &CoalescedDmaBurst) -> bool {
    b.aligned_start == align_down_4k(b.aligned_start)
        && b.aligned_end == align_up_4k(b.aligned_end)
        && b.aligned_end >= b.aligned_start
}
""",
    ),
    (
        "looped_kv_budgeter",
        """// Module: looped_kv_budgeter (3-tenant VRAM partitioner for looped MoE spines)
pub const BYTES_PER_MIB: u64 = 1024 * 1024;

#[derive(Debug, Clone, Copy)]
pub struct LoopedModelSpec {
    pub physical_layers: u32,
    pub num_loops: u32,
    pub n_kv_heads: u32,
    pub head_dim: u32,
    pub pass1_bits: f32,
    pub pass2_bits: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct VramBudget {
    pub total_vram_bytes: u64,
    pub pinned_weights_bytes: u64,
    pub pinned_drafter_bytes: u64,
    pub expert_cache_bytes: u64,
    pub kv_pool_bytes: u64,
}

impl LoopedModelSpec {
    pub fn unrolled_layers(&self) -> u32 {
        self.physical_layers * self.num_loops
    }

    pub fn kv_bytes_per_token(&self) -> f64 {
        let elems_per_layer = (2 * self.n_kv_heads * self.head_dim) as f64;
        let pass1_bytes = elems_per_layer * (self.physical_layers as f64) * (self.pass1_bits as f64 / 8.0);
        let pass2_loops = self.num_loops.saturating_sub(1) as f64;
        let pass2_bytes = elems_per_layer * (self.physical_layers as f64) * pass2_loops * (self.pass2_bits as f64 / 8.0);
        pass1_bytes + pass2_bytes
    }
}

pub fn partition_vram(total: u64, weights: u64, drafter: u64, expert_frac: f64) -> Option<VramBudget> {
    let fixed = weights.checked_add(drafter)?;
    if fixed >= total {
        return None;
    }
    let free = total - fixed;
    let expert_cache_bytes = ((free as f64) * expert_frac.clamp(0.0, 0.9)) as u64;
    let kv_pool_bytes = free - expert_cache_bytes;
    Some(VramBudget {
        total_vram_bytes: total,
        pinned_weights_bytes: weights,
        pinned_drafter_bytes: drafter,
        expert_cache_bytes,
        kv_pool_bytes,
    })
}
""",
        """// Held-out usage: compute max context window & concurrent branches for a node
pub fn max_context_tokens(spec: &LoopedModelSpec, budget: &VramBudget) -> u64 {
    let bpt = spec.kv_bytes_per_token();
    if bpt <= 0.0 {
        return 0;
    }
    ((budget.kv_pool_bytes as f64) / bpt) as u64
}

pub fn max_concurrent_branches(spec: &LoopedModelSpec, budget: &VramBudget, seq_len: u64) -> u64 {
    let per_seq = (spec.kv_bytes_per_token() * (seq_len as f64)) as u64;
    if per_seq == 0 {
        return 0;
    }
    budget.kv_pool_bytes / per_seq
}
""",
    ),
    (
        "spectral_craft_codec",
        """// Module: spectral_craft_codec (8-byte INT4 12-scalar Spectral TTT capsule codec)
pub const SPECTRAL_ATOMS: usize = 12;
pub const CAPSULE_BYTES: usize = 8;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpectralCapsule {
    pub scale_q15: u16,
    pub packed_nibbles: [u8; 6],
}

pub fn encode_capsule(coords: &[f32; SPECTRAL_ATOMS]) -> SpectralCapsule {
    let max_abs = coords.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
    let scale = if max_abs < 1e-8 { 1e-8 } else { max_abs / 7.0 };
    let scale_q15 = (scale * 32768.0).clamp(1.0, 65535.0) as u16;
    let mut packed = [0u8; 6];
    for i in 0..6 {
        let q0 = ((coords[2 * i] / scale).round().clamp(-7.0, 7.0) as i8 + 8) as u8;
        let q1 = ((coords[2 * i + 1] / scale).round().clamp(-7.0, 7.0) as i8 + 8) as u8;
        packed[i] = (q0 & 0x0F) | ((q1 & 0x0F) << 4);
    }
    SpectralCapsule { scale_q15, packed_nibbles: packed }
}

pub fn decode_capsule(cap: &SpectralCapsule) -> [f32; SPECTRAL_ATOMS] {
    let scale = (cap.scale_q15 as f32) / 32768.0;
    let mut out = [0.0f32; SPECTRAL_ATOMS];
    for i in 0..6 {
        let b = cap.packed_nibbles[i];
        let q0 = ((b & 0x0F) as i8) - 8;
        let q1 = (((b >> 4) & 0x0F) as i8) - 8;
        out[2 * i] = (q0 as f32) * scale;
        out[2 * i + 1] = (q1 as f32) * scale;
    }
    out
}
""",
        """// Held-out usage: round-trip reconstruction MSE and wire serialization
pub fn capsule_mse(orig: &[f32; SPECTRAL_ATOMS]) -> f32 {
    let cap = encode_capsule(orig);
    let rec = decode_capsule(&cap);
    let sum_sq: f32 = orig.iter().zip(rec.iter()).map(|(a, b)| (a - b) * (a - b)).sum();
    sum_sq / (SPECTRAL_ATOMS as f32)
}

pub fn capsule_to_bytes(cap: &SpectralCapsule) -> [u8; CAPSULE_BYTES] {
    let mut buf = [0u8; CAPSULE_BYTES];
    buf[0..2].copy_from_slice(&cap.scale_q15.to_le_bytes());
    buf[2..8].copy_from_slice(&cap.packed_nibbles);
    buf
}
""",
    ),
    (
        "jepa_energy_breaker",
        """// Module: jepa_energy_breaker (live Delta-JEPA EGM reasoning circuit breaker)
pub const DEFAULT_CHECK_INTERVAL_TOKENS: u32 = 128;
pub const DEFAULT_PATIENCE_WINDOWS: u8 = 3;

#[derive(Debug, Clone)]
pub struct EnergyBreaker {
    pub min_delta_drop: f32,
    pub best_energy: f32,
    pub stagnant_windows: u8,
    pub patience: u8,
    pub tokens_seen: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BreakerAction {
    Continue,
    ForceCloseThink,
}

impl EnergyBreaker {
    pub fn new(min_delta_drop: f32, patience: u8) -> Self {
        Self {
            min_delta_drop,
            best_energy: f32::INFINITY,
            stagnant_windows: 0,
            patience,
            tokens_seen: 0,
        }
    }

    pub fn observe_window(&mut self, energy: f32, window_tokens: u32) -> BreakerAction {
        self.tokens_seen = self.tokens_seen.saturating_add(window_tokens);
        if energy + self.min_delta_drop < self.best_energy {
            self.best_energy = energy;
            self.stagnant_windows = 0;
            BreakerAction::Continue
        } else {
            self.stagnant_windows = self.stagnant_windows.saturating_add(1);
            if self.stagnant_windows >= self.patience {
                BreakerAction::ForceCloseThink
            } else {
                BreakerAction::Continue
            }
        }
    }
}
""",
        """// Held-out usage: simulate a reasoning trajectory and count saved tokens
pub fn run_breaker_trace(energies: &[f32], max_budget_tokens: u32) -> (BreakerAction, u32) {
    let mut breaker = EnergyBreaker::new(0.02, DEFAULT_PATIENCE_WINDOWS);
    for &e in energies {
        if breaker.tokens_seen >= max_budget_tokens {
            return (BreakerAction::ForceCloseThink, breaker.tokens_seen);
        }
        let action = breaker.observe_window(e, DEFAULT_CHECK_INTERVAL_TOKENS);
        if action == BreakerAction::ForceCloseThink {
            return (action, breaker.tokens_seen);
        }
    }
    (BreakerAction::Continue, breaker.tokens_seen)
}
""",
    ),
]


# ---------------------------------------------------------------------------
# Channel 1: Fixed-A LoRA Spectral Skill Capsule (8B INT4 & 16B INT8)
# ---------------------------------------------------------------------------
class FixedALoRALinear(nn.Module):
    def __init__(self, base: nn.Module, r: int = 8, seed: int = 42):
        super().__init__()
        self.base = base
        d_out, d_in = base.weight.shape
        rng = np.random.default_rng(seed)
        a_np = (rng.standard_normal((r, d_in)).astype(np.float32)) / math.sqrt(d_in)
        self.A_fixed = mx.array(a_np)
        self.B = mx.zeros((d_out, r), dtype=mx.float32)
        self.B_basis = None
        self.c_ref = None

    def __call__(self, x: mx.array) -> mx.array:
        out = self.base(x)
        h = x.astype(mx.float32) @ self.A_fixed.T
        if self.B_basis is not None and self.c_ref is not None:
            B_eff = mx.tensordot(self.c_ref, self.B_basis, axes=([0], [0]))
        else:
            B_eff = self.B
        return out + (h @ B_eff.T).astype(out.dtype)


def quantize_c_int4_8bytes(c: np.ndarray) -> np.ndarray:
    """8-byte INT4 capsule: 12 signed 4-bit nibbles (6B) + 1 FP16 scale (2B)."""
    max_abs = float(np.max(np.abs(c)))
    if max_abs < 1e-8:
        return np.zeros_like(c)
    scale = np.float16(max_abs / 7.0).astype(np.float32)
    q = np.clip(np.round(c / scale), -7, 7)
    return (q * scale).astype(np.float32)


def quantize_c_int8_16bytes(c: np.ndarray) -> np.ndarray:
    """16-byte INT8 capsule: 12 signed int8 coords (12B) + 1 FP16 scale (2B) + 2B hdr."""
    max_abs = float(np.max(np.abs(c)))
    if max_abs < 1e-8:
        return np.zeros_like(c)
    scale = np.float16(max_abs / 127.0).astype(np.float32)
    q = np.clip(np.round(c / scale), -127, 127)
    return (q * scale).astype(np.float32)


# ---------------------------------------------------------------------------
# Channel 2: Zero-RAM `.handbook` Eidetic Symbol Extractor + Trie Logit Clamp
# ---------------------------------------------------------------------------
def extract_rust_handbook(src: str) -> dict:
    """General-purpose Rust `.handbook` extractor (zero domain hardcoding).

    Extracts:
      - `consts`: [(name, type_str)]
      - `structs`: [(name, [field_name, ...])]
      - `enums`: [(name, [variant_name, ...])]
      - `impls`: [(type_name, [(fn_name, short_args, ret_type), ...])]
      - `fns`: [(fn_name, short_args, ret_type)]
    Produces both a structured symbol catalog and a compact header digest (~60-110 tokens).
    """
    consts = re.findall(r"pub\s+const\s+([A-Z0-9_]+)\s*:\s*([^=;\n]+)", src)
    consts = [(n.strip(), t.strip()) for n, t in consts]

    structs = []
    for m in re.finditer(r"pub\s+struct\s+([A-Za-z_][A-Za-z0-9_]*)\s*\{([^}]*)\}", src, re.S):
        sname, body = m.group(1), m.group(2)
        fields = re.findall(r"pub\s+([a-z_][a-z0-9_]*)\s*:\s*([^,\n]+)", body)
        structs.append((sname, [(f.strip(), t.strip()) for f, t in fields]))

    enums = []
    for m in re.finditer(r"pub\s+enum\s+([A-Za-z_][A-Za-z0-9_]*)\s*\{([^}]*)\}", src, re.S):
        ename, body = m.group(1), m.group(2)
        variants = re.findall(r"^\s*([A-Z][A-Za-z0-9_]*)\s*,?", body, re.M)
        enums.append((ename, variants))

    # Extract impl blocks and their pub fn signatures (strip bodies)
    impl_spans = []
    impls = []
    for m in re.finditer(r"impl\s+([A-Za-z_][A-Za-z0-9_]*)\s*\{", src):
        tname = m.group(1)
        start = m.start()
        depth = 0
        end = start
        for i in range(m.end() - 1, len(src)):
            if src[i] == "{":
                depth += 1
            elif src[i] == "}":
                depth -= 1
                if depth == 0:
                    end = i + 1
                    break
        impl_spans.append((start, end))
        block = src[m.end():end - 1]
        methods = []
        for fm in re.finditer(r"pub\s+fn\s+([a-z_][a-z0-9_]*)\s*\(([^)]*)\)\s*(?:->\s*([^{;\n]+))?", block):
            fname = fm.group(1).strip()
            args = re.sub(r"\s+", " ", fm.group(2).strip())
            ret = fm.group(3).strip() if fm.group(3) else ""
            methods.append((fname, args, ret))
        impls.append((tname, methods))

    # Top-level pub fns outside impl blocks
    fns = []
    for fm in re.finditer(r"pub\s+fn\s+([a-z_][a-z0-9_]*)\s*\(([^)]*)\)\s*(?:->\s*([^{;\n]+))?", src):
        pos = fm.start()
        if any(s <= pos < e for s, e in impl_spans):
            continue
        fname = fm.group(1).strip()
        args = re.sub(r"\s+", " ", fm.group(2).strip())
        ret = fm.group(3).strip() if fm.group(3) else ""
        fns.append((fname, args, ret))

    # Helper to strip parameter names (`reqs: &[Foo], max_gap: u64` -> `&[Foo],u64`)
    def strip_arg_names(args: str) -> str:
        if not args:
            return ""
        parts = []
        for p in args.split(","):
            p = p.strip()
            if not p:
                continue
            if "self" in p:
                parts.append(p)
            elif ":" in p:
                parts.append(p.split(":", 1)[1].strip())
            else:
                parts.append(p)
        return ",".join(parts)

    # Build compact `.handbook` header digest (~50-95 tokens, ~5-10x fewer tokens than full ctx)
    lines = []
    for cname, ctype in consts:
        lines.append(f"const {cname}:{ctype};")
    for sname, fields in structs:
        f_str = ",".join(fn for fn, _ in fields)
        lines.append(f"struct {sname}{{{f_str}}}")
    for ename, variants in enums:
        lines.append(f"enum {ename}{{{','.join(variants)}}}")
    for tname, methods in impls:
        m_str = ";".join(
            f"fn {mn}({strip_arg_names(ma)})" + (f"->{mr}" if mr else "")
            for mn, ma, mr in methods
        )
        lines.append(f"impl {tname}{{{m_str};}}")
    for fname, fargs, fret in fns:
        lines.append(f"fn {fname}({strip_arg_names(fargs)})" + (f"->{fret};" if fret else ";"))
    digest = "\n".join(lines) + "\n"

    # Categorized symbol lists for Zero-KV causal prefix-trie logit clamp
    types_syms = [s for s, _ in structs] + [e for e, _ in enums]
    const_syms = [c for c, _ in consts]
    field_syms = [fn for _, fields in structs for fn, _ in fields]
    variant_syms = [v for _, vs in enums for v in vs]
    method_syms = [mn for _, ms in impls for mn, _, _ in ms]
    fn_syms = [fn for fn, _, _ in fns]
    qualified_syms = (
        [f"{ename}::{v}" for ename, vs in enums for v in vs]
        + [f"{tname}::{mn}" for tname, ms in impls for mn, _, _ in ms]
    )

    return {
        "digest": digest,
        "digest_bytes": len(digest.encode("utf-8")),
        "consts": const_syms,
        "types": types_syms,
        "fields": field_syms,
        "variants": variant_syms,
        "methods": method_syms,
        "fns": fn_syms,
        "qualified": qualified_syms,
        "all_symbols": list(dict.fromkeys(
            const_syms + types_syms + field_syms + variant_syms + method_syms + fn_syms
        )),
    }


class HandbookLogitClamp:
    """Zero-RAM causal `.handbook` prefix-trie logit bias.

    Uses 0 KV cache bytes. Only inspects the already-seen token prefix `<= t`
    and boosts continuation tokens matching extracted `.handbook` identifiers,
    member accesses (`.` -> fields/methods), and path scopes (`::` -> variants/assoc fns).
    """

    def __init__(self, handbook: dict, tokenizer, vocab_size: int):
        self.vocab_size = vocab_size
        # prefix tuple -> set of next token IDs
        self.trie: dict[tuple[int, ...], set[int]] = defaultdict(set)
        self.dot_starts: set[int] = set()
        self.scope_starts: set[int] = set()
        self.expr_starts: set[int] = set()

        def add_seq(toks: list[int]):
            for i in range(len(toks) - 1):
                for k in range(1, min(5, i + 2)):
                    key = tuple(toks[i - k + 1 : i + 1])
                    self.trie[key].add(toks[i + 1])

        # Register symbol tokenizations under common Rust preceding delimiters
        # so BPE subword boundaries match accurately at inference time.
        for sym in handbook["all_symbols"]:
            for prefix in ("", " ", "&", "(", ",", ";", "[", "!", "\n"):
                p_ids = tokenizer.encode(prefix) if prefix else []
                full_ids = tokenizer.encode(prefix + sym)
                if len(full_ids) > len(p_ids):
                    sym_ids = full_ids[len(p_ids):]
                    self.expr_starts.add(sym_ids[0])
                    add_seq(full_ids)
                    add_seq(sym_ids)

        # Member access (`.field` / `.method`)
        for sym in handbook["fields"] + handbook["methods"]:
            p_ids = tokenizer.encode(".")
            full_ids = tokenizer.encode("." + sym)
            if len(full_ids) > len(p_ids):
                self.dot_starts.add(full_ids[len(p_ids)])
                add_seq(full_ids)

        # Scope access (`::Variant` / `::new`)
        for sym in handbook["variants"] + handbook["methods"]:
            p_ids = tokenizer.encode("::")
            full_ids = tokenizer.encode("::" + sym)
            if len(full_ids) > len(p_ids):
                self.scope_starts.add(full_ids[len(p_ids)])
                add_seq(full_ids)

        for qsym in handbook["qualified"]:
            for prefix in ("", " ", "(", "&"):
                add_seq(tokenizer.encode(prefix + qsym))

        # Also index the compact `.handbook` digest n-grams (k=2..4) for signature patterns
        dig_ids = tokenizer.encode(handbook["digest"])
        for i in range(len(dig_ids) - 1):
            for k in range(2, min(5, i + 2)):
                self.trie[tuple(dig_ids[i - k + 1 : i + 1])].add(dig_ids[i + 1])

        # Identify delimiter token IDs for contextual entry boost
        self.dot_tok_ids = set(tokenizer.encode("."))
        self.scope_tok_ids = set(tokenizer.encode("::"))
        self.boundary_tok_ids = set()
        for ch in (" ", "&", "(", "[", ",", "->", ":", " = ", "\n"):
            ids = tokenizer.encode(ch)
            if ids:
                self.boundary_tok_ids.add(ids[-1])

    def build_bias_matrix(
        self,
        input_ids: list[int],
        beta_cont_1: float = 1.6,
        beta_cont_2: float = 3.2,
        beta_cont_3p: float = 4.5,
        beta_dot: float = 2.6,
        beta_scope: float = 3.0,
        beta_entry: float = 0.85,
    ) -> np.ndarray:
        """Return causal additive logit bias `[L, V]` for predicting token `t+1` from `0..t`."""
        L = len(input_ids)
        bias = np.zeros((L, self.vocab_size), dtype=np.float32)
        for t in range(L):
            tok = input_ids[t]
            # 1. Delimiter-gated entry boost
            if tok in self.dot_tok_ids:
                for nxt in self.dot_starts:
                    bias[t, nxt] = max(bias[t, nxt], beta_dot)
            elif tok in self.scope_tok_ids:
                for nxt in self.scope_starts:
                    bias[t, nxt] = max(bias[t, nxt], beta_scope)
            elif tok in self.boundary_tok_ids:
                for nxt in self.expr_starts:
                    bias[t, nxt] = max(bias[t, nxt], beta_entry)

            # 2. Prefix-trie continuation boost (k=1..4)
            for k in range(1, min(5, t + 2)):
                key = tuple(input_ids[t - k + 1 : t + 1])
                nxts = self.trie.get(key)
                if nxts:
                    val = beta_cont_1 if k == 1 else (beta_cont_2 if k == 2 else beta_cont_3p)
                    for nxt in nxts:
                        if val > bias[t, nxt]:
                            bias[t, nxt] = val
        return bias


# ---------------------------------------------------------------------------
# Channel 3: 25% Eidetic-Layer KIVI-INT3 KV (Had64 V + Per-Channel K, Sink-4)
# ---------------------------------------------------------------------------
def build_hadamard(n: int) -> np.ndarray:
    h = np.array([[1.0]], dtype=np.float32)
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return h / math.sqrt(n)


H64_MX = mx.array(build_hadamard(64))


def quant_dequant_lastdim(x: mx.array, bits: int, group_size: int = 64) -> mx.array:
    orig_shape = x.shape
    x32 = x.astype(mx.float32)
    n_groups = orig_shape[-1] // group_size
    xg = x32.reshape(*orig_shape[:-1], n_groups, group_size)
    qmax = float((1 << bits) - 1)
    xmin = mx.min(xg, axis=-1, keepdims=True)
    xmax = mx.max(xg, axis=-1, keepdims=True)
    scale = mx.maximum((xmax - xmin) / qmax, 1e-8)
    q = mx.clip(mx.round((xg - xmin) / scale), 0.0, qmax)
    deq = q * scale + xmin
    return deq.reshape(orig_shape).astype(x.dtype)


def quant_dequant_seqdim(x: mx.array, bits: int, group_size: int = 64) -> mx.array:
    B, H, L, D = x.shape
    pad = (group_size - (L % group_size)) % group_size
    x32 = x.astype(mx.float32)
    if pad > 0:
        x32 = mx.pad(x32, [(0, 0), (0, 0), (0, pad), (0, 0)])
    L_pad = L + pad
    n_g = L_pad // group_size
    xg = x32.reshape(B, H, n_g, group_size, D)
    qmax = float((1 << bits) - 1)
    xmin = mx.min(xg, axis=3, keepdims=True)
    xmax = mx.max(xg, axis=3, keepdims=True)
    scale = mx.maximum((xmax - xmin) / qmax, 1e-8)
    q = mx.clip(mx.round((xg - xmin) / scale), 0.0, qmax)
    deq = (q * scale + xmin).reshape(B, H, L_pad, D)
    if pad > 0:
        deq = deq[:, :, :L, :]
    return deq.astype(x.dtype)


def apply_kivi_int3_prefix(
    k: mx.array, v: mx.array, prefix_len: int, sink_tokens: int = 4
) -> tuple[mx.array, mx.array]:
    """Quantize ONLY the cached prefix KV `[0..prefix_len)` with KIVI-Had64-INT3 (sink-4 protected).
    Active query tokens `[prefix_len..)` remain FP16 as in real streaming inference."""
    if prefix_len <= sink_tokens:
        return k, v
    k_sink = k[:, :, :sink_tokens, :]
    v_sink = v[:, :, :sink_tokens, :]
    k_mid = k[:, :, sink_tokens:prefix_len, :]
    v_mid = v[:, :, sink_tokens:prefix_len, :]
    k_qry = k[:, :, prefix_len:, :]
    v_qry = v[:, :, prefix_len:, :]

    k_mid_q = quant_dequant_seqdim(k_mid, bits=3, group_size=64)
    v_mid_q = (
        quant_dequant_lastdim(v_mid.astype(mx.float32) @ H64_MX, bits=3, group_size=64) @ H64_MX.T
    ).astype(v.dtype)

    kq = mx.concatenate([k_sink, k_mid_q, k_qry], axis=2)
    vq = mx.concatenate([v_sink, v_mid_q, v_qry], axis=2)
    return kq, vq


def forward_logits_eidetic_kv(
    model: nn.Module,
    ids: mx.array,
    prefix_len: int,
    eidetic_layers: set[int] | None = None,
    kivi_int3: bool = False,
    sink_tokens: int = 4,
) -> mx.array:
    """Exact forward pass supporting 25% Eidetic-Layer KIVI-INT3 KV.

    - On `eidetic_layers`: query tokens attend causally to `[prefix, query]`, with
      prefix KV quantized to KIVI-INT3 (if `kivi_int3=True`).
    - On non-eidetic layers (75% of layers): prefix KV is FLUSHED (0 bytes stored);
      query tokens only attend causally within `[prefix_len..]` (never to prefix KV).
    """
    h = model.model.embed_tokens(ids[:, :-1])
    B, L, _ = h.shape
    causal_mask = mx.triu(mx.full((L, L), -1e9, dtype=h.dtype), k=1)

    if eidetic_layers is not None and prefix_len > 0:
        # Non-eidetic mask: prefix prefill is causal, but query rows (>= prefix_len)
        # cannot attend to prefix cols (< prefix_len) -> physically 0 prefix KV on these layers!
        mask_np = np.triu(np.full((L, L), -1e9, dtype=np.float32), k=1)
        mask_np[prefix_len:, :prefix_len] = -1e9
        non_eidetic_mask = mx.array(mask_np, dtype=h.dtype)
    else:
        non_eidetic_mask = causal_mask

    for li, layer in enumerate(model.model.layers):
        norm_h = layer.input_layernorm(h)
        attn = layer.self_attn
        queries = attn.q_proj(norm_h).reshape(B, L, attn.n_heads, -1).transpose(0, 2, 1, 3)
        keys = attn.k_proj(norm_h).reshape(B, L, attn.n_kv_heads, -1).transpose(0, 2, 1, 3)
        values = attn.v_proj(norm_h).reshape(B, L, attn.n_kv_heads, -1).transpose(0, 2, 1, 3)

        queries = attn.rope(queries)
        keys = attn.rope(keys)

        is_eidetic = (eidetic_layers is None) or (li in eidetic_layers)
        if is_eidetic:
            if kivi_int3 and prefix_len > 0:
                keys, values = apply_kivi_int3_prefix(keys, values, prefix_len, sink_tokens=sink_tokens)
            layer_mask = causal_mask
        else:
            layer_mask = non_eidetic_mask

        out = scaled_dot_product_attention(queries, keys, values, cache=None, scale=attn.scale, mask=layer_mask)
        out = out.transpose(0, 2, 1, 3).reshape(B, L, -1)
        h = h + attn.o_proj(out)
        h = h + layer.mlp(layer.post_attention_layernorm(h))

    h = model.model.norm(h)
    if hasattr(model, "lm_head") and model.lm_head is not None:
        logits = model.lm_head(h)
    else:
        logits = model.model.embed_tokens.as_linear(h)
    return logits.astype(mx.float32)


def ce_loss_slice(model: nn.Module, ids: mx.array, eval_start: int = 0) -> mx.array:
    logits = model(ids[:, :-1]).astype(mx.float32)
    targets = ids[:, 1:]
    if eval_start > 0:
        s = eval_start - 1
        logits = logits[:, s:, :]
        targets = targets[:, s:]
    return nn.losses.cross_entropy(logits, targets, reduction="mean")


def ce_from_logits(
    logits: mx.array,
    ids: mx.array,
    eval_start: int = 0,
    logit_bias: mx.array | None = None,
) -> mx.array:
    targets = ids[:, 1:]
    if eval_start > 0:
        s = eval_start - 1
        logits = logits[:, s:, :]
        targets = targets[:, s:]
    if logit_bias is not None:
        logits = logits + logit_bias
    return nn.losses.cross_entropy(logits, targets, reduction="mean")


def timed_eval(fn, runs: int = 2) -> tuple[float, float]:
    """Run `fn()` with 1 warmup + `runs` timed iterations; return (loss_val, median_ms)."""
    val = fn()
    mx.eval(val)
    times = []
    out_v = float(val.item())
    for _ in range(runs):
        t0 = time.perf_counter()
        v = fn()
        mx.eval(v)
        out_v = float(v.item())
        times.append((time.perf_counter() - t0) * 1000.0)
    return out_v, float(np.median(times))


def main():
    t0 = time.perf_counter()
    print("=== Track 3 [Soma-Next]: Skill (16B) + Eidetic .handbook + 25% KIVI-INT3 KV ===")
    model, tokenizer = mlx_lm.load("Qwen/Qwen2.5-Coder-0.5B")
    model.freeze()

    n_layers = len(model.model.layers)
    n_kv_heads = model.model.layers[0].self_attn.n_kv_heads
    head_dim = model.model.layers[0].self_attn.k_proj.weight.shape[0] // n_kv_heads
    vocab_size = model.model.embed_tokens.weight.shape[0]
    qwen_fp16_bpt = n_layers * 2 * n_kv_heads * head_dim * 2  # 12,288 B/tok

    # Top-6 Eidetic Retrieval Layers (25% of 24 layers), calibrated strictly offline on
    # BASIS_DOMAINS (zero leakage to the 4 Proof_A test domains):
    # L04, L05 (early structural/prev-token heads) + L14, L17, L20, L22 (induction/copy heads).
    eidetic_layers = {4, 5, 14, 17, 20, 22}
    eidetic_frac = len(eidetic_layers) / n_layers  # 0.25
    kivi_bits_eff = 3.25  # 3-bit K/V + FP8 min/scale per 64-group
    sink_tokens = 4

    # Inject FixedALoRALinear into q_proj and v_proj of top 8 layers (16..23) — identical to Proof_A
    target_layers = list(range(n_layers - 8, n_layers))
    adapters: list[FixedALoRALinear] = []
    seed_i = 100
    for li in target_layers:
        attn = model.model.layers[li].self_attn
        q_w = FixedALoRALinear(attn.q_proj, r=8, seed=seed_i)
        v_w = FixedALoRALinear(attn.v_proj, r=8, seed=seed_i + 1)
        attn.q_proj = q_w
        attn.v_proj = v_w
        adapters.extend([q_w, v_w])
        seed_i += 2

    def set_c(c_arr: mx.array | None):
        for ad in adapters:
            ad.c_ref = c_arr

    # 1. Build offline 1.58-bit ternary spectral basis (M=12) — exact Proof_A procedure
    print(f"Building offline 1.58-bit Spectral Basis (M=12) across {len(target_layers)} layers...")
    basis_t0 = time.perf_counter()
    raw_B_per_domain: list[list[np.ndarray]] = []
    for _, code in BASIS_DOMAINS:
        for ad in adapters:
            ad.B = mx.zeros_like(ad.B)
        ids = mx.array([tokenizer.encode(code)], dtype=mx.int32)

        def loss_fn(bs):
            for ad, b in zip(adapters, bs):
                ad.B = b
            return ce_loss_slice(model, ids, 0)

        grad_fn = mx.value_and_grad(loss_fn)
        bs = [mx.zeros_like(ad.B) for ad in adapters]
        lr = 0.08
        for _ in range(18):
            loss, grads = grad_fn(bs)
            bs = [b - lr * g for b, g in zip(bs, grads)]
            mx.eval(loss, bs)
        raw_B_per_domain.append([np.array(b) for b in bs])

    M = 12
    for idx, ad in enumerate(adapters):
        stack = np.stack([d[idx].reshape(-1) for d in raw_B_per_domain], axis=0)
        _, _, vt = np.linalg.svd(stack, full_matrices=False)
        atoms = vt[:M]
        tern = np.zeros_like(atoms, dtype=np.float32)
        for m in range(M):
            gamma = float(np.mean(np.abs(atoms[m]))) + 1e-8
            q = np.clip(np.round(atoms[m] / gamma), -1.0, 1.0)
            tern[m] = q * gamma
        ad.B_basis = mx.array(tern.reshape(M, ad.B.shape[0], ad.B.shape[1]))
        ad.B = mx.zeros_like(ad.B)
    mx.eval([ad.B_basis for ad in adapters])
    basis_s = time.perf_counter() - basis_t0
    print(f"Spectral basis ready in {basis_s:.2f}s.")

    # 2. Evaluate all 6 configurations on the 4 Proof_A domains
    rows = []
    rng = np.random.default_rng(2026)

    for name, ctx_text, query_text in UNSEEN_CODEBASE_TASKS:
        ctx_ids = tokenizer.encode(ctx_text)
        qry_ids = tokenizer.encode(query_text)
        full_ids = ctx_ids + qry_ids

        # Auto-extract `.handbook` strictly from `ctx_text` (ZERO query leakage!)
        handbook = extract_rust_handbook(ctx_text)
        digest_ids = tokenizer.encode(handbook["digest"])
        digest_full_ids = digest_ids + qry_ids

        mx_ctx = mx.array([ctx_ids], dtype=mx.int32)
        mx_qry = mx.array([qry_ids], dtype=mx.int32)
        mx_full = mx.array([full_ids], dtype=mx.int32)
        mx_dig_full = mx.array([digest_full_ids], dtype=mx.int32)

        # Build causal `.handbook` logit bias for `qry_ids[:-1]` (0 KV bytes!)
        clamp = HandbookLogitClamp(handbook, tokenizer, vocab_size)
        bias_np = clamp.build_bias_matrix(qry_ids[:-1])
        mx_bias = mx.array(bias_np[None, :, :], dtype=mx.float32)
        bias_dig_np = clamp.build_bias_matrix(digest_full_ids[:-1])[len(digest_ids) - 1 :]
        mx_bias_dig = mx.array(bias_dig_np[None, :, :], dtype=mx.float32)

        # Compile Spectral Capsule via MeZO-12 strictly on `ctx_ids`
        c_vec = np.zeros(M, dtype=np.float32)
        eps = 0.25
        lr_mezo = 0.8
        n_steps = 28
        t_comp = time.perf_counter()
        for step in range(n_steps):
            u = rng.standard_normal(M).astype(np.float32)
            u /= np.linalg.norm(u) + 1e-8
            set_c(mx.array(c_vec + eps * u))
            l_pos = float(ce_loss_slice(model, mx_ctx, 0).item())
            set_c(mx.array(c_vec - eps * u))
            l_neg = float(ce_loss_slice(model, mx_ctx, 0).item())
            g_est = ((l_pos - l_neg) / (2.0 * eps)) * u
            step_lr = lr_mezo * (0.5 * (1.0 + math.cos(math.pi * step / n_steps)))
            c_vec = c_vec - step_lr * g_est
        compile_ms = (time.perf_counter() - t_comp) * 1000.0

        c_8b = mx.array(quantize_c_int4_8bytes(c_vec))
        c_16b = mx.array(quantize_c_int8_16bytes(c_vec))

        # (1) No_Context (0 KV bytes)
        set_c(None)
        loss_noctx, ms_noctx = timed_eval(lambda: ce_loss_slice(model, mx_qry, 0))
        ppl_noctx = math.exp(loss_noctx)

        # (2) Full_Context_FP16_KV (oracle ceiling)
        set_c(None)
        loss_fullkv, ms_fullkv = timed_eval(
            lambda: ce_loss_slice(model, mx_full, eval_start=len(ctx_ids))
        )
        ppl_fullkv = math.exp(loss_fullkv)

        # (3) ProofA_8B_Capsule_Only (reproducing ~0.14% failure mode)
        set_c(c_8b)
        loss_cap8, ms_cap8 = timed_eval(lambda: ce_loss_slice(model, mx_qry, 0))
        ppl_cap8 = math.exp(loss_cap8)

        # (4) ZeroKV_Handbook_Logit_Clamp_Plus_Capsule (0 KV bytes!)
        set_c(c_16b)
        loss_zerokv_clamp, ms_zerokv_clamp = timed_eval(
            lambda: ce_from_logits(model(mx_qry[:, :-1]).astype(mx.float32), mx_qry, 0, mx_bias)
        )
        ppl_zerokv_clamp = math.exp(loss_zerokv_clamp)

        # (5) Handbook_Digest_Plus_Capsule_FP16KV (compact `.handbook` digest + 16B capsule)
        set_c(c_16b)
        loss_dig_fp16, ms_dig_fp16 = timed_eval(
            lambda: ce_loss_slice(model, mx_dig_full, eval_start=len(digest_ids))
        )
        ppl_dig_fp16 = math.exp(loss_dig_fp16)

        # (6) Handbook_Digest_Plus_Capsule_25pct_KIVI_INT3 (full 3-channel hybrid!)
        set_c(c_16b)
        loss_dig_25_kivi, ms_dig_25_kivi = timed_eval(
            lambda: ce_from_logits(
                forward_logits_eidetic_kv(
                    model,
                    mx_dig_full,
                    prefix_len=len(digest_ids),
                    eidetic_layers=eidetic_layers,
                    kivi_int3=True,
                    sink_tokens=sink_tokens,
                ),
                mx_dig_full,
                eval_start=len(digest_ids),
            )
        )
        ppl_dig_25_kivi = math.exp(loss_dig_25_kivi)

        # Bonus (7): Full 3-channel hybrid + `.handbook` logit clamp
        loss_dig_25_kivi_clamp, ms_dig_25_kivi_clamp = timed_eval(
            lambda: ce_from_logits(
                forward_logits_eidetic_kv(
                    model,
                    mx_dig_full,
                    prefix_len=len(digest_ids),
                    eidetic_layers=eidetic_layers,
                    kivi_int3=True,
                    sink_tokens=sink_tokens,
                ),
                mx_dig_full,
                eval_start=len(digest_ids),
                logit_bias=mx_bias_dig,
            )
        )
        ppl_dig_25_kivi_clamp = math.exp(loss_dig_25_kivi_clamp)

        # Exact KV byte accounting
        full_kv_bytes = len(ctx_ids) * qwen_fp16_bpt
        dig_fp16_kv_bytes = len(digest_ids) * qwen_fp16_bpt
        n_sink = min(sink_tokens, len(digest_ids))
        n_kivi = max(0, len(digest_ids) - n_sink)
        # 6/24 layers keep KV; sink tokens FP16 (16b), rest KIVI-INT3 (3.25b)
        bpt_eidetic_fp16 = int(qwen_fp16_bpt * eidetic_frac)
        bpt_eidetic_kivi = qwen_fp16_bpt * eidetic_frac * (kivi_bits_eff / 16.0)
        dig_25_kivi_kv_bytes = int(round(n_sink * bpt_eidetic_fp16 + n_kivi * bpt_eidetic_kivi))

        gain_denom = max(ppl_noctx - ppl_fullkv, 1e-6)
        def rec(p: float) -> float:
            return round((ppl_noctx - p) / gain_denom * 100.0, 2)

        row = {
            "domain": name,
            "context_tokens": len(ctx_ids),
            "digest_tokens": len(digest_ids),
            "digest_bytes": handbook["digest_bytes"],
            "digest_token_reduction_x": round(len(ctx_ids) / max(len(digest_ids), 1), 2),
            "query_tokens": len(qry_ids),
            "num_handbook_symbols": len(handbook["all_symbols"]),
            "compile_ms": round(compile_ms, 1),
            "methods": {
                "No_Context": {
                    "ppl": round(ppl_noctx, 4),
                    "fullkv_gain_recovered_pct": 0.0,
                    "kv_bytes": 0,
                    "total_state_bytes": 0,
                    "kv_compression_x": None,
                    "eval_ms": round(ms_noctx, 2),
                    "eval_speedup_x": round(ms_fullkv / max(ms_noctx, 1e-3), 2),
                },
                "ProofA_8B_Capsule_Only": {
                    "ppl": round(ppl_cap8, 4),
                    "fullkv_gain_recovered_pct": rec(ppl_cap8),
                    "kv_bytes": 0,
                    "total_state_bytes": 8,
                    "kv_compression_x": round(full_kv_bytes / 8.0, 1),
                    "eval_ms": round(ms_cap8, 2),
                    "eval_speedup_x": round(ms_fullkv / max(ms_cap8, 1e-3), 2),
                },
                "ZeroKV_Handbook_Logit_Clamp_Plus_Capsule": {
                    "ppl": round(ppl_zerokv_clamp, 4),
                    "fullkv_gain_recovered_pct": rec(ppl_zerokv_clamp),
                    "kv_bytes": 0,
                    "total_state_bytes": 16 + handbook["digest_bytes"],
                    "kv_compression_x": round(full_kv_bytes / (16 + handbook["digest_bytes"]), 1),
                    "eval_ms": round(ms_zerokv_clamp, 2),
                    "eval_speedup_x": round(ms_fullkv / max(ms_zerokv_clamp, 1e-3), 2),
                },
                "Handbook_Digest_Plus_Capsule_FP16KV": {
                    "ppl": round(ppl_dig_fp16, 4),
                    "fullkv_gain_recovered_pct": rec(ppl_dig_fp16),
                    "kv_bytes": dig_fp16_kv_bytes,
                    "total_state_bytes": dig_fp16_kv_bytes + 16,
                    "kv_compression_x": round(full_kv_bytes / max(dig_fp16_kv_bytes, 1), 2),
                    "eval_ms": round(ms_dig_fp16, 2),
                    "eval_speedup_x": round(ms_fullkv / max(ms_dig_fp16, 1e-3), 2),
                },
                "Handbook_Digest_Plus_Capsule_25pct_KIVI_INT3": {
                    "ppl": round(ppl_dig_25_kivi, 4),
                    "fullkv_gain_recovered_pct": rec(ppl_dig_25_kivi),
                    "kv_bytes": dig_25_kivi_kv_bytes,
                    "total_state_bytes": dig_25_kivi_kv_bytes + 16,
                    "kv_compression_x": round(full_kv_bytes / max(dig_25_kivi_kv_bytes, 1), 2),
                    "eval_ms": round(ms_dig_25_kivi, 2),
                    "eval_speedup_x": round(ms_fullkv / max(ms_dig_25_kivi, 1e-3), 2),
                },
                "Full_Hybrid_3Channel_Plus_Logit_Clamp": {
                    "ppl": round(ppl_dig_25_kivi_clamp, 4),
                    "fullkv_gain_recovered_pct": rec(ppl_dig_25_kivi_clamp),
                    "kv_bytes": dig_25_kivi_kv_bytes,
                    "total_state_bytes": dig_25_kivi_kv_bytes + 16 + handbook["digest_bytes"],
                    "kv_compression_x": round(full_kv_bytes / max(dig_25_kivi_kv_bytes + 16 + handbook["digest_bytes"], 1), 2),
                    "eval_ms": round(ms_dig_25_kivi_clamp, 2),
                    "eval_speedup_x": round(ms_fullkv / max(ms_dig_25_kivi_clamp, 1e-3), 2),
                },
                "Full_Context_FP16_KV": {
                    "ppl": round(ppl_fullkv, 4),
                    "fullkv_gain_recovered_pct": 100.0,
                    "kv_bytes": full_kv_bytes,
                    "total_state_bytes": full_kv_bytes,
                    "kv_compression_x": 1.0,
                    "eval_ms": round(ms_fullkv, 2),
                    "eval_speedup_x": 1.0,
                },
            },
        }
        rows.append(row)
        print(
            f"\n[{name}] ctx={len(ctx_ids)}tok -> digest={len(digest_ids)}tok ({handbook['digest_bytes']}B, "
            f"{row['digest_token_reduction_x']:.1f}x fewer tok, {len(handbook['all_symbols'])} syms)",
            flush=True,
        )
        for mname, m in row["methods"].items():
            comp_str = f"{m['kv_compression_x']}x" if m["kv_compression_x"] is not None else "inf"
            print(
                f"  {mname:44s} | PPL={m['ppl']:6.4f} | Rec={m['fullkv_gain_recovered_pct']:6.2f}% | "
                f"KV={m['kv_bytes']:8d}B ({comp_str:>8s}) | {m['eval_ms']:6.2f}ms ({m['eval_speedup_x']:4.2f}x)",
                flush=True,
            )
        del bias_np, bias_dig_np, mx_bias, mx_bias_dig
        mx.clear_cache()

    # Aggregate summary across all 4 domains
    method_names = list(rows[0]["methods"].keys())
    mean_noctx = float(np.mean([r["methods"]["No_Context"]["ppl"] for r in rows]))
    mean_fullkv = float(np.mean([r["methods"]["Full_Context_FP16_KV"]["ppl"] for r in rows]))
    summary_methods = {}
    for mname in method_names:
        ppls = [r["methods"][mname]["ppl"] for r in rows]
        recs = [r["methods"][mname]["fullkv_gain_recovered_pct"] for r in rows]
        kvs = [r["methods"][mname]["kv_bytes"] for r in rows]
        states = [r["methods"][mname]["total_state_bytes"] for r in rows]
        ms_list = [r["methods"][mname]["eval_ms"] for r in rows]
        spd_list = [r["methods"][mname]["eval_speedup_x"] for r in rows]
        comps = [r["methods"][mname]["kv_compression_x"] for r in rows if r["methods"][mname]["kv_compression_x"] is not None]
        mean_ppl = float(np.mean(ppls))
        macro_rec = (mean_noctx - mean_ppl) / max(mean_noctx - mean_fullkv, 1e-6) * 100.0
        summary_methods[mname] = {
            "mean_ppl": round(mean_ppl, 4),
            "mean_fullkv_gain_recovered_pct": round(float(np.mean(recs)), 2),
            "macro_fullkv_gain_recovered_pct": round(macro_rec, 2),
            "mean_kv_bytes": int(round(float(np.mean(kvs)))),
            "mean_total_state_bytes": int(round(float(np.mean(states)))),
            "mean_kv_compression_x": round(float(np.mean(comps)), 2) if comps else None,
            "mean_eval_ms": round(float(np.mean(ms_list)), 2),
            "mean_eval_speedup_x": round(float(np.mean(spd_list)), 2),
        }

    summary = {
        "experiment": "Track3_SomaNext_Skill_Handbook_25pct_KIVI_INT3_Hybrid",
        "model": "Qwen/Qwen2.5-Coder-0.5B",
        "hardware": "Apple Silicon Metal (MLX, 0.00 CU)",
        "duration_s": round(time.perf_counter() - t0, 2),
        "basis_build_s": round(basis_s, 2),
        "eidetic_layers": sorted(eidetic_layers),
        "eidetic_layer_fraction": eidetic_frac,
        "kivi_bits_effective": kivi_bits_eff,
        "sink_tokens": sink_tokens,
        "mean_context_tokens": round(float(np.mean([r["context_tokens"] for r in rows])), 1),
        "mean_digest_tokens": round(float(np.mean([r["digest_tokens"] for r in rows])), 1),
        "mean_digest_bytes": round(float(np.mean([r["digest_bytes"] for r in rows])), 1),
        "mean_digest_token_reduction_x": round(float(np.mean([r["digest_token_reduction_x"] for r in rows])), 2),
        "summary_methods": summary_methods,
        "rows": rows,
    }
    OUT_PATH.write_text(json.dumps(summary, indent=2))
    print("\n=== AGGREGATE SUMMARY (4 Proof_A Rust Domains) ===")
    for mname, s in summary_methods.items():
        comp_str = f"{s['mean_kv_compression_x']}x" if s["mean_kv_compression_x"] is not None else "inf"
        print(
            f"  {mname:44s} | MeanPPL={s['mean_ppl']:6.4f} | "
            f"Rec={s['mean_fullkv_gain_recovered_pct']:6.2f}% (macro {s['macro_fullkv_gain_recovered_pct']:6.2f}%) | "
            f"KV={s['mean_kv_bytes']:8d}B ({comp_str:>8s}) | Speedup={s['mean_eval_speedup_x']:4.2f}x"
        )
    print(f"\nSaved -> {OUT_PATH}")


if __name__ == "__main__":
    main()

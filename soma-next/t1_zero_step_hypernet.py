#!/usr/bin/env python3
"""Track 1 [Soma-Next]: Zero-Step Spectral Weight-Space Hypernetwork.

Tests whether a tiny (<1 MB) JEPA Prototype-Attention Weight-Space Hypernetwork
can read a domain's single-pass pooled hidden-state + residual-error summary
embedding and emit the M=8 spectral `.craft` coordinates (16 bytes FP16) in
<1 ms (0 gradient steps, 0 backward passes) on Qwen/Qwen2.5-Coder-0.5B (MLX).

Evaluates strictly held-out unseen Rust domains across 4 regimes:
  1. Base_Model (0 ms, 0 gradient steps)
  2. Iterative_TTT (15-step gradient TTT in R^8, ~600-900 ms)
  3. ZeroStep_Hypernet (single forward pass, 0 gradient steps, <1 ms hypernet)
  4. Hypernet_WarmStart_Plus_2Step (Hypernet init + 2 fast refinement steps)
Plus strict 12-fold LODO cross-validation on the training bank and 0.0%
unmount core drift verification on CORE_GENERAL.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import mlx_lm
import numpy as np

CORE_GENERAL = [
    (
        "py_quicksort",
        "def quicksort(arr):\n"
        "    if len(arr) <= 1:\n"
        "        return arr\n"
        "    pivot = arr[len(arr) // 2]\n"
        "    return quicksort([x for x in arr if x < pivot]) + [x for x in arr if x == pivot] + quicksort([x for x in arr if x > pivot])",
    ),
    (
        "rs_bsearch",
        "pub fn binary_search(arr: &[i32], target: i32) -> Option<usize> { "
        "let (mut lo, mut hi) = (0, arr.len()); "
        "while lo < hi { let mid = lo + (hi - lo) / 2; "
        "if arr[mid] == target { return Some(mid); } "
        "else if arr[mid] < target { lo = mid + 1; } else { hi = mid; } } None }",
    ),
    (
        "prose_fft",
        "The Fourier transform decomposes a function of time into its constituent frequencies, "
        "enabling efficient spectral analysis and convolution.",
    ),
    (
        "rs_gcd",
        "pub fn gcd(mut a: u64, mut b: u64) -> u64 { while b != 0 { let t = b; b = a % b; a = t; } a }",
    ),
]

TRAIN_DOMAINS = [
    (
        "frame_codec",
        """#[derive(Clone, Copy)]
pub struct SomaFrame { pub magic: u32, pub seq: u16, pub len: u16, pub flags: u8 }
pub enum FrameErr { TooShort, BadMagic(u32), Truncated }
impl SomaFrame {
    pub fn decode(raw: &[u8]) -> Result<(Self, &[u8]), FrameErr> {
        if raw.len() < 9 { return Err(FrameErr::TooShort); }
        let magic = u32::from_be_bytes(raw[0..4].try_into().unwrap());
        if magic != 0x534F_4D41 { return Err(FrameErr::BadMagic(magic)); }
        let seq = u16::from_be_bytes(raw[4..6].try_into().unwrap());
        let len = u16::from_be_bytes(raw[6..8].try_into().unwrap());
        let flags = raw[8];
        let end = 9usize + (len as usize);
        if raw.len() < end { return Err(FrameErr::Truncated); }
        Ok((Self { magic, seq, len, flags }, &raw[9..end]))
    }
    pub fn is_ack(&self) -> bool { (self.flags & 0x04) != 0 }
}""",
    ),
    (
        "page_buddy",
        """pub const PAGE_SHIFT: usize = 12;
pub const PAGE_BYTES: usize = 1 << PAGE_SHIFT;
pub struct BuddyZone { pub base_pfn: usize, pub order_masks: [u64; 8] }
impl BuddyZone {
    pub fn align_up(addr: usize) -> usize { (addr + PAGE_BYTES - 1) & !(PAGE_BYTES - 1) }
    pub fn align_down(addr: usize) -> usize { addr & !(PAGE_BYTES - 1) }
    pub fn pages_needed(bytes: usize) -> usize { Self::align_up(bytes) >> PAGE_SHIFT }
    pub fn has_order(&self, ord: usize) -> bool { ord < 8 && self.order_masks[ord] != 0 }
    pub fn mark_free(&mut self, ord: usize, idx: u32) {
        if ord < 8 && idx < 64 { self.order_masks[ord] |= 1u64 << idx; }
    }
}""",
    ),
    (
        "crc16_table",
        """pub struct Crc16Ccitt { pub state: u16 }
impl Crc16Ccitt {
    pub const fn new() -> Self { Self { state: 0xFFFF } }
    pub fn update_byte(&mut self, byte: u8) {
        self.state ^= (byte as u16) << 8;
        for _ in 0..8 {
            self.state = if (self.state & 0x8000) != 0 {
                (self.state << 1) ^ 0x1021
            } else {
                self.state << 1
            };
        }
    }
    pub fn feed(&mut self, data: &[u8]) -> u16 {
        for &b in data { self.update_byte(b); }
        self.state
    }
    pub fn check(data: &[u8], tag: u16) -> bool {
        let mut c = Self::new();
        c.feed(data) == tag
    }
}""",
    ),
    (
        "ipv4_cksum",
        """pub struct NetCksum { pub acc: u32 }
impl NetCksum {
    pub const fn init() -> Self { Self { acc: 0 } }
    pub fn add_words(&mut self, buf: &[u8]) {
        let mut chunks = buf.chunks_exact(2);
        for c in &mut chunks {
            self.acc += u16::from_be_bytes([c[0], c[1]]) as u32;
        }
        if let Some(&rem) = chunks.remainder().first() {
            self.acc += (rem as u32) << 8;
        }
    }
    pub fn finish(mut self) -> u16 {
        while (self.acc >> 16) != 0 {
            self.acc = (self.acc & 0xFFFF) + (self.acc >> 16);
        }
        !(self.acc as u16)
    }
}""",
    ),
    (
        "stereo_pan",
        """pub struct StereoBus { pub trim: f32, pub pan: f32, pub clip_count: u32 }
impl StereoBus {
    pub fn mix_frame(&mut self, dst: &mut [f32; 2], src: [f32; 2]) {
        let p = self.pan.clamp(-1.0, 1.0);
        let gl = ((1.0 - p) * 0.5).sqrt() * self.trim;
        let gr = ((1.0 + p) * 0.5).sqrt() * self.trim;
        let l = dst[0] + src[0] * gl;
        let r = dst[1] + src[1] * gr;
        if l.abs() > 1.0 || r.abs() > 1.0 { self.clip_count += 1; }
        dst[0] = l.clamp(-1.0, 1.0);
        dst[1] = r.clamp(-1.0, 1.0);
    }
    pub fn soft_tanh(x: f32) -> f32 { x / (1.0 + x.abs()) }
}""",
    ),
    (
        "cap_policy",
        """pub struct CapGate { pub subj_id: u32, pub allow_mask: u64, pub deny_mask: u64, pub valid_epoch: u64 }
pub enum CapDenial { Expired, ForbiddenBit, MissingPerm }
impl CapGate {
    pub fn authorize(&self, req: u64, now_epoch: u64) -> Result<(), CapDenial> {
        if now_epoch > self.valid_epoch { return Err(CapDenial::Expired); }
        if (req & self.deny_mask) != 0 { return Err(CapDenial::ForbiddenBit); }
        if (self.allow_mask & req) != req { return Err(CapDenial::MissingPerm); }
        Ok(())
    }
    pub fn restrict(&self, mask: u64) -> Self {
        Self { subj_id: self.subj_id, allow_mask: self.allow_mask & mask, deny_mask: self.deny_mask | !mask, valid_epoch: self.valid_epoch }
    }
}""",
    ),
    (
        "varint_uleb",
        """pub enum LebErr { Empty, Overflow }
pub fn encode_uleb(mut v: u64, out: &mut [u8]) -> Option<usize> {
    let mut n = 0;
    loop {
        if n >= out.len() { return None; }
        let lo = (v & 0x7F) as u8;
        v >>= 7;
        out[n] = if v != 0 { lo | 0x80 } else { lo };
        n += 1;
        if v == 0 { return Some(n); }
    }
}
pub fn decode_uleb(buf: &[u8]) -> Result<(u64, usize), LebErr> {
    let (mut val, mut shift) = (0u64, 0u32);
    for (i, &b) in buf.iter().enumerate() {
        if shift >= 64 { return Err(LebErr::Overflow); }
        val |= ((b & 0x7F) as u64) << shift;
        if (b & 0x80) == 0 { return Ok((val, i + 1)); }
        shift += 7;
    }
    Err(LebErr::Empty)
}""",
    ),
    (
        "slab_bitmap",
        """pub struct SlabSlots<const N: usize> { pub free_bits: u64, pub active: usize }
impl<const N: usize> SlabSlots<N> {
    pub const fn with_all_free() -> Self {
        let mask = if N >= 64 { u64::MAX } else { (1u64 << N) - 1 };
        Self { free_bits: mask, active: 0 }
    }
    pub fn take_slot(&mut self) -> Option<usize> {
        let idx = self.free_bits.trailing_zeros() as usize;
        if idx >= N { return None; }
        self.free_bits &= !(1u64 << idx);
        self.active += 1;
        Some(idx)
    }
    pub fn release_slot(&mut self, idx: usize) -> bool {
        if idx >= N || (self.free_bits & (1u64 << idx)) != 0 { return false; }
        self.free_bits |= 1u64 << idx;
        self.active -= 1;
        true
    }
}""",
    ),
    (
        "midi_stream",
        """#[derive(Clone, Copy)]
pub struct MidiPacket { pub status: u8, pub key: u8, pub vel: u8 }
impl MidiPacket {
    pub fn chan(&self) -> u8 { self.status & 0x0F }
    pub fn opcode(&self) -> u8 { self.status & 0xF0 }
    pub fn is_note_on(&self) -> bool { self.opcode() == 0x90 && self.vel > 0 }
    pub fn is_note_off(&self) -> bool {
        self.opcode() == 0x80 || (self.opcode() == 0x90 && self.vel == 0)
    }
    pub fn clamp_vel(&mut self, max_v: u8) { if self.vel > max_v { self.vel = max_v; } }
}""",
    ),
    (
        "spin_backoff",
        """use core::sync::atomic::{AtomicBool, Ordering};
pub struct TicketSpin { flag: AtomicBool, spins: core::cell::Cell<u32> }
impl TicketSpin {
    pub const fn unlocked() -> Self { Self { flag: AtomicBool::new(false), spins: core::cell::Cell::new(0) } }
    pub fn try_acquire(&self) -> bool {
        self.flag.compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed).is_ok()
    }
    pub fn lock_with_limit(&self, max_iters: u32) -> bool {
        for k in 0..max_iters {
            if self.try_acquire() { self.spins.set(k); return true; }
            core::hint::spin_loop();
        }
        false
    }
    pub fn release(&self) { self.flag.store(false, Ordering::Release); }
}""",
    ),
    (
        "dsp_envelope",
        """pub struct EnvFollower { pub env: f32, pub attack: f32, pub release: f32 }
impl EnvFollower {
    pub fn with_rates(attack: f32, release: f32) -> Self {
        Self { env: 0.0, attack: attack.clamp(0.0, 1.0), release: release.clamp(0.0, 1.0) }
    }
    pub fn track(&mut self, sample: f32) -> f32 {
        let level = sample.abs();
        let coeff = if level > self.env { self.attack } else { self.release };
        self.env += coeff * (level - self.env);
        self.env
    }
    pub fn gain_db(level: f32) -> f32 { 20.0 * level.max(1e-6).log10() }
}""",
    ),
    (
        "utf8_lexer",
        """pub struct LexCursor<'a> { pub src: &'a [u8], pub pos: usize }
impl<'a> LexCursor<'a> {
    pub fn peek(&self) -> Option<u8> { self.src.get(self.pos).copied() }
    pub fn count_ascii_run(&mut self) -> usize {
        let start = self.pos;
        while let Some(b) = self.peek() {
            if b >= 0x80 { break; }
            self.pos += 1;
        }
        self.pos - start
    }
    pub fn is_cont_byte(b: u8) -> bool { (b & 0xC0) == 0x80 }
}""",
    ),
]

UNSEEN_DOMAINS = [
    (
        "unseen_tlv_decode",
        """pub struct TlvRecord<'a> { pub tag: u8, pub value: &'a [u8] }
pub enum TlvErr { HeaderTooShort, LengthOverflow(u16) }
pub fn parse_next_tlv(buf: &[u8]) -> Result<(TlvRecord<'_>, &[u8]), TlvErr> {
    if buf.len() < 3 { return Err(TlvErr::HeaderTooShort); }
    let tag = buf[0];
    let len = u16::from_be_bytes([buf[1], buf[2]]);
    let end = 3usize + (len as usize);
    if buf.len() < end { return Err(TlvErr::LengthOverflow(len)); }
    Ok((TlvRecord { tag, value: &buf[3..end] }, &buf[end..]))
}""",
    ),
    (
        "unseen_fnv1a_hash",
        """pub struct Fnv1a64 { pub hash: u64 }
impl Fnv1a64 {
    pub const OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    pub const PRIME: u64 = 0x0100_0000_01b3;
    pub const fn new() -> Self { Self { hash: Self::OFFSET } }
    pub fn write_bytes(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.hash ^= b as u64;
            self.hash = self.hash.wrapping_mul(Self::PRIME);
        }
    }
    pub fn fold_u32(&self) -> u32 { ((self.hash >> 32) ^ self.hash) as u32 }
}""",
    ),
    (
        "unseen_biquad_dsp",
        """pub struct BiquadDf2 { pub b0: f32, pub b1: f32, pub b2: f32, pub a1: f32, pub a2: f32, pub z1: f32, pub z2: f32 }
impl BiquadDf2 {
    pub fn reset(&mut self) { self.z1 = 0.0; self.z2 = 0.0; }
    pub fn tick(&mut self, x: f32) -> f32 {
        let y = self.b0 * x + self.z1;
        self.z1 = self.b1 * x - self.a1 * y + self.z2;
        self.z2 = self.b2 * x - self.a2 * y;
        y
    }
    pub fn process_block(&mut self, buf: &mut [f32]) {
        for s in buf.iter_mut() { *s = self.tick(*s); }
    }
}""",
    ),
    (
        "unseen_bloom_ring",
        """pub struct BloomBitset { pub words: [u64; 4], pub count: u32 }
impl BloomBitset {
    pub const fn empty() -> Self { Self { words: [0; 4], count: 0 } }
    pub fn insert_hash(&mut self, h: u64) {
        let p1 = (h as usize) & 255;
        let p2 = ((h >> 17) as usize) & 255;
        self.words[p1 >> 6] |= 1u64 << (p1 & 63);
        self.words[p2 >> 6] |= 1u64 << (p2 & 63);
        self.count += 1;
    }
    pub fn may_contain(&self, h: u64) -> bool {
        let p1 = (h as usize) & 255;
        let p2 = ((h >> 17) as usize) & 255;
        ((self.words[p1 >> 6] >> (p1 & 63)) & 1) == 1 && ((self.words[p2 >> 6] >> (p2 & 63)) & 1) == 1
    }
}""",
    ),
]


class FixedALoRALinear(nn.Module):
    """Fixed-A / B-only LoRA wrapper so DeltaW(c) = (sum_m c_m B_m) @ A_fixed is strictly linear in c."""

    def __init__(self, base: nn.Module, r: int = 16, seed: int = 42):
        super().__init__()
        self.base = base
        d_out, d_in = base.weight.shape
        rng = np.random.default_rng(seed)
        a_np = (rng.standard_normal((r, d_in)).astype(np.float32)) / math.sqrt(d_in)
        self.A_fixed = mx.array(a_np)
        self.B = mx.zeros((d_out, r), dtype=mx.float32)
        self.B_basis_flat = None
        self.d_out = d_out
        self.r = r
        self.c_ref = None

    def __call__(self, x: mx.array) -> mx.array:
        out = self.base(x)
        h = x.astype(mx.float32) @ self.A_fixed.T
        if self.B_basis_flat is not None and self.c_ref is not None:
            B_eff = (self.c_ref @ self.B_basis_flat).reshape(self.d_out, self.r)
        else:
            B_eff = self.B
        return out + (h @ B_eff.T).astype(out.dtype)


class ProtoJepaHyperNet(nn.Module):
    """Compact (<1 MB) JEPA Prototype-Attention + Bottleneck Residual Hypernetwork."""

    def __init__(self, d_in: int, m: int, n_proto: int = 24, hidden: int = 64, res_scale: float = 0.05):
        super().__init__()
        self.proj = nn.Linear(d_in, hidden)
        self.ln = nn.LayerNorm(hidden)
        self.k_proto = mx.random.normal((n_proto, hidden)) * 0.15
        self.v_proto = mx.zeros((n_proto, m))
        self.res1 = nn.Linear(hidden, hidden)
        self.res2 = nn.Linear(hidden, m)
        self.drop = nn.Dropout(0.30)
        self.logit_scale = mx.array([2.2])
        self.res_scale = res_scale

    def __call__(self, x: mx.array) -> mx.array:
        z = nn.silu(self.ln(self.proj(x)))
        z_norm = z / (mx.sqrt(mx.sum(z * z, axis=-1, keepdims=True)) + 1e-6)
        k_norm = self.k_proto / (mx.sqrt(mx.sum(self.k_proto * self.k_proto, axis=-1, keepdims=True)) + 1e-6)
        scale = mx.clip(mx.exp(self.logit_scale), 1.0, 8.0)
        attn = mx.softmax((z_norm @ k_norm.T) * scale, axis=-1)
        c_proto = attn @ self.v_proto
        h = self.drop(nn.silu(self.res1(z)))
        c_res = self.res_scale * mx.tanh(self.res2(h))
        return c_proto + c_res


def ce_loss(model: nn.Module, ids: mx.array) -> mx.array:
    logits = model(ids[:, :-1])
    targets = ids[:, 1:]
    return nn.losses.cross_entropy(logits, targets, reduction="mean")


def extract_domain_embed(model: nn.Module, ids: mx.array) -> tuple[np.ndarray, float]:
    """Single forward pass (0 grad steps) extracting pooled hidden + residual-error embedding."""
    ts = time.perf_counter()
    h = model.model(ids)
    logits = (
        model.model.embed_tokens.as_linear(h)
        if getattr(model.args, "tie_word_embeddings", True)
        else model.lm_head(h)
    )
    h0 = h[0, :-1].astype(mx.float32)
    targets = ids[0, 1:]
    nll = nn.losses.cross_entropy(logits[0, :-1], targets, reduction="none")
    w_err = mx.softmax(nll, axis=0)[:, None]
    h_mean = mx.mean(h0, axis=0)
    h_err = mx.sum(w_err * h0, axis=0)
    h_diff = h_err - h_mean
    pred_id = mx.argmax(logits[0, :-1], axis=-1)
    emb_w = model.model.embed_tokens.weight
    g_out = mx.mean(emb_w[pred_id].astype(mx.float32) - emb_w[targets].astype(mx.float32), axis=0)
    nll_mean = mx.mean(nll)
    nll_std = mx.std(nll)
    mx.eval(h_mean, h_err, h_diff, g_out, nll_mean, nll_std)
    embed_ms = (time.perf_counter() - ts) * 1000.0

    def unit_np(arr: mx.array) -> np.ndarray:
        v = np.array(arr, dtype=np.float32)
        return v / (np.linalg.norm(v) + 1e-8)

    stats = np.array([float(nll_mean.item()) / 5.0, float(nll_std.item()) / 5.0], dtype=np.float32)
    emb = np.concatenate([unit_np(h_mean), unit_np(h_err), unit_np(h_diff), unit_np(g_out), stats], axis=0)
    return emb, embed_ms


def make_windows(txt: str, n_win: int = 6) -> list[str]:
    """Slice overlapping sub-windows from a domain snippet for training augmentation."""
    lines = [ln for ln in txt.strip().splitlines() if ln.strip()]
    L = len(lines)
    wins = [txt]
    if L >= 5:
        for k in range(n_win):
            a = int(round(k * 0.10 * L))
            b = max(a + 4, int(round(L - (n_win - 1 - k) * 0.08 * L)))
            sub = "\n".join(lines[a:b])
            if sub not in wins and len(sub) > 40:
                wins.append(sub)
    return wins[:n_win + 1]


def split_prefix(txt: str, frac: float = 0.6) -> str:
    """Return only the prefix lines of a snippet for strictly non-overlapping Support->Query testing."""
    lines = [ln for ln in txt.strip().splitlines() if ln.strip()]
    keep = max(3, int(round(len(lines) * frac)))
    return "\n".join(lines[:keep])


def count_module_params(mod: nn.Module) -> int:
    total = 0

    def walk(node):
        nonlocal total
        if isinstance(node, mx.array):
            total += node.size
        elif isinstance(node, dict):
            for v in node.values():
                walk(v)
        elif isinstance(node, (list, tuple)):
            for v in node:
                walk(v)

    walk(mod.parameters())
    return total


def train_hypernet(Xtr: np.ndarray, Ytr: np.ndarray, m: int, epochs: int = 110, seed: int = 42) -> tuple[ProtoJepaHyperNet, float]:
    """Train ProtoJepaHyperNet on (embed, target_coords) pairs and return (model, train_seconds)."""
    mx.random.seed(seed)
    hnet = ProtoJepaHyperNet(Xtr.shape[1], m, n_proto=24, hidden=64, res_scale=0.05)
    opt = optim.AdamW(learning_rate=3e-3, weight_decay=0.06)

    def h_loss(net, xb, yb):
        pred = net(xb)
        mse = mx.mean((pred - yb) ** 2)
        pn = pred / (mx.sqrt(mx.sum(pred * pred, axis=-1, keepdims=True)) + 1e-6)
        yn = yb / (mx.sqrt(mx.sum(yb * yb, axis=-1, keepdims=True)) + 1e-6)
        cos_l = mx.mean(1.0 - mx.sum(pn * yn, axis=-1))
        l2_c = 0.05 * mx.mean(mx.sum(pred * pred, axis=-1))
        return mse + 0.25 * cos_l + l2_c

    vg_h = nn.value_and_grad(hnet, h_loss)
    xb_mx, yb_mx = mx.array(Xtr), mx.array(Ytr)
    t0 = time.perf_counter()
    hnet.train()
    for _ in range(epochs):
        _, grads = vg_h(hnet, xb_mx, yb_mx)
        opt.update(hnet, grads)
        mx.eval(hnet.parameters(), opt.state)
    hnet.eval()
    return hnet, time.perf_counter() - t0


def run_adam_ttt(vg_c, ids: mx.array, c_init: mx.array, steps: int, lr: float) -> tuple[mx.array, float]:
    """Run `steps` gradient TTT updates in R^M starting from `c_init`."""
    c = c_init
    m_c = mx.zeros_like(c)
    v_c = mx.zeros_like(c)
    ts = time.perf_counter()
    for st in range(1, steps + 1):
        _, g = vg_c(c, ids)
        m_c = 0.9 * m_c + 0.1 * g
        v_c = 0.999 * v_c + 0.001 * (g * g)
        c = c - lr * (m_c / (1.0 - 0.9 ** st)) / (mx.sqrt(v_c / (1.0 - 0.999 ** st)) + 1e-8)
        mx.eval(c, m_c, v_c)
    ms = (time.perf_counter() - ts) * 1000.0
    return c, ms


def main() -> None:
    t0 = time.time()
    model_id = "Qwen/Qwen2.5-Coder-0.5B"
    rank = 16
    M = 8
    ttt_steps = 15
    warm_steps = 2

    print(f"[T1] Loading {model_id} on Apple Silicon MLX...", flush=True)
    model, tok = mlx_lm.load(model_id)
    model.freeze()

    loras: list[FixedALoRALinear] = []
    for i, layer in enumerate(model.model.layers):
        for j, attr in enumerate(("q_proj", "v_proj")):
            orig = getattr(layer.self_attn, attr)
            wrapped = FixedALoRALinear(orig, r=rank, seed=42 + i * 2 + j)
            setattr(layer.self_attn, attr, wrapped)
            loras.append(wrapped)

    D_B = sum(l.B.size for l in loras)
    print(f"[T1] Wrapped {len(loras)} Q/V linears (Fixed-A r={rank}, D_B={D_B:,}, M={M} atoms = {M*2}B FP16)", flush=True)

    def encode_txt(txt: str) -> mx.array:
        return mx.array([tok.encode(txt)], dtype=mx.int32)

    def set_c(c_arr: mx.array | None) -> None:
        for l in loras:
            l.c_ref = c_arr

    def eval_ppl(ids: mx.array) -> float:
        loss = ce_loss(model, ids)
        mx.eval(loss)
        return math.exp(float(loss.item()))

    def eval_core_ppl() -> float:
        tot_nll, tot_tok = 0.0, 0
        for _, ctxt in CORE_GENERAL:
            ids = encode_txt(ctxt)
            loss = ce_loss(model, ids)
            mx.eval(loss)
            n = ids.shape[1] - 1
            tot_nll += float(loss.item()) * n
            tot_tok += n
        return math.exp(tot_nll / max(tot_tok, 1))

    # 1. Train per-domain Q/V LoRAs on the 12 training domains
    print(f"[T1] Step 1: Training {len(TRAIN_DOMAINS)} domain LoRA deltas for SVD basis...", flush=True)
    for l in loras:
        l.unfreeze(keys=["B"])
    val_and_grad = nn.value_and_grad(model, lambda m, ids: ce_loss(m, ids))

    B_vecs = []
    train_ids = [encode_txt(txt) for _, txt in TRAIN_DOMAINS]
    for i, (dname, _) in enumerate(TRAIN_DOMAINS):
        ids = train_ids[i]
        for l in loras:
            l.B = mx.zeros_like(l.B)
        bp = eval_ppl(ids)
        mom = [mx.zeros_like(l.B) for l in loras]
        for _ in range(5):
            _, grads = val_and_grad(model, ids)
            for idx, l in enumerate(loras):
                li = idx // 2
                attr = ("q_proj", "v_proj")[idx % 2]
                g = grads["model"]["layers"][li]["self_attn"][attr]["B"]
                mom[idx] = 0.7 * mom[idx] + g
                l.B = l.B - 0.08 * mom[idx]
            mx.eval([l.B for l in loras] + mom)
        op = eval_ppl(ids)
        B_vecs.append(np.concatenate([np.array(l.B, dtype=np.float32).reshape(-1) for l in loras]))
        mx.clear_cache()
        print(f"  [Train {i+1:2d}/{len(TRAIN_DOMAINS)}] {dname:12s} | base={bp:5.2f} -> lora={op:5.2f}", flush=True)

    # 2. Extract M=8 orthonormal spectral basis via SVD
    model.freeze()
    V = np.stack(B_vecs, axis=0)
    _, S, Vh = np.linalg.svd(V, full_matrices=False)
    basis = Vh[:M].astype(np.float32)
    gram_err = float(np.max(np.abs(basis @ basis.T - np.eye(M, dtype=np.float32))))
    explained_var = float(np.sum(S[:M] ** 2) / np.sum(S ** 2))
    print(f"[T1] Step 2: SVD Basis M={M} | Gram max err={gram_err:.2e} | Energy retained={explained_var*100:.1f}%", flush=True)

    off = 0
    for l in loras:
        nb = l.B.size
        l.B_basis_flat = mx.array(basis[:, off:off + nb])
        l.B = mx.zeros_like(l.B)
        off += nb
    mx.eval([l.B_basis_flat for l in loras])

    def loss_of_c(c_vec: mx.array, ids: mx.array) -> mx.array:
        set_c(c_vec)
        return ce_loss(model, ids) + 0.005 * mx.sum(c_vec * c_vec)

    vg_c = mx.value_and_grad(loss_of_c)
    _l, _g = vg_c(mx.zeros((M,), dtype=mx.float32), train_ids[0])
    mx.eval(_l, _g)

    # 3. Ground-truth spectral coordinates + augmented sub-windows & mixups
    C_svd = (V @ basis.T).astype(np.float32)  # [12, M] canonical orthonormal coordinates
    set_c(mx.zeros((M,), dtype=mx.float32))
    _ = extract_domain_embed(model, train_ids[0])  # warmup

    full_embeds = []
    win_samples = []  # (dom_idx, embed)
    for d_idx, (_, txt) in enumerate(TRAIN_DOMAINS):
        emb_full, _ = extract_domain_embed(model, train_ids[d_idx])
        full_embeds.append(emb_full)
        for wtxt in make_windows(txt, n_win=6):
            w_emb, _ = extract_domain_embed(model, encode_txt(wtxt))
            win_samples.append((d_idx, w_emb))
        mx.clear_cache()

    # Strict 12-fold LODO cross-validation on training domains (zero unseen leakage)
    lodo_rows = []
    for hold in range(len(TRAIN_DOMAINS)):
        tr_e = np.stack([w[1] for w in win_samples if w[0] != hold], axis=0)
        tr_c = np.stack([C_svd[w[0]] for w in win_samples if w[0] != hold], axis=0)
        in_doms = [d for d in range(len(TRAIN_DOMAINS)) if d != hold]
        rng = np.random.default_rng(100 + hold)
        mix_e, mix_c = [], []
        for _ in range(48):
            d1, d2 = rng.choice(in_doms, size=2, replace=False)
            a = float(rng.uniform(0.2, 0.8))
            mix_e.append(a * full_embeds[d1] + (1.0 - a) * full_embeds[d2])
            mix_c.append(a * C_svd[d1] + (1.0 - a) * C_svd[d2])
        Xtr_f = np.concatenate([tr_e, np.stack(mix_e)], axis=0)
        Ytr_f = np.concatenate([tr_c, np.stack(mix_c)], axis=0)
        h_fold, _ = train_hypernet(Xtr_f, Ytr_f, M, epochs=110, seed=42)
        c_fold = h_fold(mx.array(full_embeds[hold][None, :]))[0]
        mx.eval(c_fold)
        set_c(mx.zeros((M,), dtype=mx.float32))
        bp = eval_ppl(train_ids[hold])
        set_c(c_fold)
        jp = eval_ppl(train_ids[hold])
        c_w2, _ = run_adam_ttt(vg_c, train_ids[hold], c_fold, steps=warm_steps, lr=0.18)
        set_c(c_w2)
        wp = eval_ppl(train_ids[hold])
        lodo_rows.append({
            "domain": TRAIN_DOMAINS[hold][0],
            "base_ppl": round(bp, 4),
            "zerostep_ppl": round(jp, 4),
            "zerostep_gain_pct": round((bp - jp) / bp * 100.0, 2),
            "warm2_ppl": round(wp, 4),
            "warm2_gain_pct": round((bp - wp) / bp * 100.0, 2),
        })
        mx.clear_cache()

    lodo_zs_mean = round(sum(r["zerostep_gain_pct"] for r in lodo_rows) / len(lodo_rows), 2)
    lodo_zs_wins = sum(1 for r in lodo_rows if r["zerostep_gain_pct"] > 0)
    lodo_w2_mean = round(sum(r["warm2_gain_pct"] for r in lodo_rows) / len(lodo_rows), 2)
    print(f"[T1] Step 3 (12-Fold LODO): ZeroStep={lodo_zs_mean:+.2f}% ({lodo_zs_wins}/12 wins) | WarmStart+2Step={lodo_w2_mean:+.2f}%", flush=True)

    # 4. Build full training set (~120 pairs) and train the final Hypernetwork
    tr_e_all = np.stack([w[1] for w in win_samples], axis=0)
    tr_c_all = np.stack([C_svd[w[0]] for w in win_samples], axis=0)
    rng = np.random.default_rng(777)
    n_mix = max(36, 120 - len(win_samples))
    mix_e_all, mix_c_all = [], []
    for _ in range(n_mix):
        d1, d2 = rng.choice(len(TRAIN_DOMAINS), size=2, replace=False)
        a = float(rng.uniform(0.2, 0.8))
        mix_e_all.append(a * full_embeds[d1] + (1.0 - a) * full_embeds[d2])
        mix_c_all.append(a * C_svd[d1] + (1.0 - a) * C_svd[d2])
    X_train = np.concatenate([tr_e_all, np.stack(mix_e_all)], axis=0)
    Y_train = np.concatenate([tr_c_all, np.stack(mix_c_all)], axis=0)

    hnet, train_s = train_hypernet(X_train, Y_train, M, epochs=120, seed=42)
    n_params = count_module_params(hnet)
    size_fp32_mb = n_params * 4 / (1024 ** 2)
    size_fp16_mb = n_params * 2 / (1024 ** 2)
    print(
        f"[T1] Step 4: Trained ProtoJepaHyperNet on {len(X_train)} pairs in {train_s:.2f}s | "
        f"{n_params:,} params ({size_fp32_mb:.3f} MB FP32 / {size_fp16_mb:.3f} MB FP16)",
        flush=True,
    )

    # Warmup hypernetwork inference
    _w = hnet(mx.array(full_embeds[0][None, :]))
    mx.eval(_w)

    # Baseline Core PPL with c=0
    set_c(mx.zeros((M,), dtype=mx.float32))
    base_core_ppl = eval_core_ppl()

    # 5. Evaluate on the 4 strictly HELD-OUT unseen domains across all 4 regimes
    print("\n=== [T1] HELD-OUT UNSEEN DOMAINS: 4-REGIME BENCHMARK ===", flush=True)
    unseen_rows = []
    for uname, utxt in UNSEEN_DOMAINS:
        ids = encode_txt(utxt)
        pref_ids = encode_txt(split_prefix(utxt, frac=0.6))

        # Regime 1: Base_Model
        set_c(mx.zeros((M,), dtype=mx.float32))
        base_ppl = eval_ppl(ids)

        # Regime 2: Iterative_TTT (15 gradient steps in R^8)
        c_ttt, ttt_ms = run_adam_ttt(vg_c, ids, mx.zeros((M,), dtype=mx.float32), steps=ttt_steps, lr=0.20)
        set_c(c_ttt)
        ttt_ppl = eval_ppl(ids)

        # Regime 3: ZeroStep_Hypernet (0 gradient steps!)
        set_c(mx.zeros((M,), dtype=mx.float32))
        emb_u, embed_ms = extract_domain_embed(model, ids)
        emb_mx = mx.array(emb_u[None, :])
        # Time pure hypernet forward pass (averaged cleanly over 20 warmed calls to resolve sub-ms Metal dispatch)
        t_h0 = time.perf_counter()
        for _ in range(20):
            c_zs_batch = hnet(emb_mx)
            mx.eval(c_zs_batch)
        hypernet_ms = (time.perf_counter() - t_h0) * 1000.0 / 20.0
        c_zs = c_zs_batch[0]
        set_c(c_zs)
        zs_ppl = eval_ppl(ids)

        # Also evaluate non-overlapping prefix->full generalization (0 target token leakage into embed!)
        emb_pref, _ = extract_domain_embed(model, pref_ids)
        c_pref = hnet(mx.array(emb_pref[None, :]))[0]
        mx.eval(c_pref)
        set_c(c_pref)
        zs_prefix_ppl = eval_ppl(ids)

        # Regime 4: Hypernet_WarmStart_Plus_2Step
        c_w2, w2_steps_ms = run_adam_ttt(vg_c, ids, c_zs, steps=warm_steps, lr=0.20)
        set_c(c_w2)
        w2_ppl = eval_ppl(ids)

        # Unmount check -> c = 0 must yield 0.0% core drift
        set_c(mx.zeros((M,), dtype=mx.float32))
        after_core_ppl = eval_core_ppl()
        core_drift_pct = (after_core_ppl - base_core_ppl) / base_core_ppl * 100.0

        ttt_gain = (base_ppl - ttt_ppl) / base_ppl * 100.0
        zs_gain = (base_ppl - zs_ppl) / base_ppl * 100.0
        zs_pref_gain = (base_ppl - zs_prefix_ppl) / base_ppl * 100.0
        w2_gain = (base_ppl - w2_ppl) / base_ppl * 100.0
        zs_recovery = (base_ppl - zs_ppl) / max(base_ppl - ttt_ppl, 1e-6) * 100.0
        w2_recovery = (base_ppl - w2_ppl) / max(base_ppl - ttt_ppl, 1e-6) * 100.0

        row = {
            "domain": uname,
            "tokens": int(ids.shape[1]),
            "Base_Model": {"ppl": round(base_ppl, 4), "time_ms": 0.0, "grad_steps": 0},
            "Iterative_TTT": {"ppl": round(ttt_ppl, 4), "gain_pct": round(ttt_gain, 2), "time_ms": round(ttt_ms, 2), "grad_steps": ttt_steps},
            "ZeroStep_Hypernet": {
                "ppl": round(zs_ppl, 4),
                "gain_pct": round(zs_gain, 2),
                "recovery_vs_ttt_pct": round(zs_recovery, 1),
                "hypernet_forward_ms": round(hypernet_ms, 3),
                "embed_extract_ms": round(embed_ms, 2),
                "total_with_embed_ms": round(embed_ms + hypernet_ms, 2),
                "prefix_only_ppl": round(zs_prefix_ppl, 4),
                "prefix_only_gain_pct": round(zs_pref_gain, 2),
                "grad_steps": 0,
            },
            "Hypernet_WarmStart_Plus_2Step": {
                "ppl": round(w2_ppl, 4),
                "gain_pct": round(w2_gain, 2),
                "recovery_vs_ttt_pct": round(w2_recovery, 1),
                "refinement_ms": round(w2_steps_ms, 2),
                "total_ms": round(embed_ms + hypernet_ms + w2_steps_ms, 2),
                "grad_steps": warm_steps,
            },
            "unmount_core_drift_pct": round(core_drift_pct, 6),
            "c_zerostep_norm": round(float(mx.sqrt(mx.sum(c_zs * c_zs)).item()), 3),
            "c_ttt_norm": round(float(mx.sqrt(mx.sum(c_ttt * c_ttt)).item()), 3),
            "c_cosine_sim": round(
                float(mx.sum(c_zs * c_ttt).item())
                / max(float(mx.sqrt(mx.sum(c_zs * c_zs)).item() * mx.sqrt(mx.sum(c_ttt * c_ttt)).item()), 1e-8),
                3,
            ),
        }
        unseen_rows.append(row)
        mx.clear_cache()
        print(
            f"  {uname:18s} | Base={base_ppl:5.2f} | TTT({ttt_ms:5.0f}ms)={ttt_ppl:5.2f} ({ttt_gain:+5.1f}%) | "
            f"ZeroStep({hypernet_ms:4.2f}ms/{embed_ms+hypernet_ms:4.1f}ms)={zs_ppl:5.2f} ({zs_gain:+5.1f}%, {zs_recovery:4.0f}% TTT) | "
            f"Warm+2({w2_steps_ms:4.0f}ms)={w2_ppl:5.2f} ({w2_gain:+5.1f}%) | Drift={core_drift_pct:.1f}%",
            flush=True,
        )

    n_u = len(unseen_rows)
    summary = {
        "mean_base_ppl": round(sum(r["Base_Model"]["ppl"] for r in unseen_rows) / n_u, 4),
        "mean_iterative_ttt_ppl": round(sum(r["Iterative_TTT"]["ppl"] for r in unseen_rows) / n_u, 4),
        "mean_iterative_ttt_gain_pct": round(sum(r["Iterative_TTT"]["gain_pct"] for r in unseen_rows) / n_u, 2),
        "mean_iterative_ttt_ms": round(sum(r["Iterative_TTT"]["time_ms"] for r in unseen_rows) / n_u, 1),
        "mean_zerostep_ppl": round(sum(r["ZeroStep_Hypernet"]["ppl"] for r in unseen_rows) / n_u, 4),
        "mean_zerostep_gain_pct": round(sum(r["ZeroStep_Hypernet"]["gain_pct"] for r in unseen_rows) / n_u, 2),
        "mean_zerostep_prefix_only_gain_pct": round(sum(r["ZeroStep_Hypernet"]["prefix_only_gain_pct"] for r in unseen_rows) / n_u, 2),
        "mean_zerostep_recovery_pct": round(sum(r["ZeroStep_Hypernet"]["recovery_vs_ttt_pct"] for r in unseen_rows) / n_u, 1),
        "mean_hypernet_forward_ms": round(sum(r["ZeroStep_Hypernet"]["hypernet_forward_ms"] for r in unseen_rows) / n_u, 3),
        "mean_total_with_embed_ms": round(sum(r["ZeroStep_Hypernet"]["total_with_embed_ms"] for r in unseen_rows) / n_u, 1),
        "speedup_hypernet_only_x": round(
            sum(r["Iterative_TTT"]["time_ms"] for r in unseen_rows)
            / max(sum(r["ZeroStep_Hypernet"]["hypernet_forward_ms"] for r in unseen_rows), 1e-6),
            1,
        ),
        "speedup_with_embed_x": round(
            sum(r["Iterative_TTT"]["time_ms"] for r in unseen_rows)
            / max(sum(r["ZeroStep_Hypernet"]["total_with_embed_ms"] for r in unseen_rows), 1e-6),
            1,
        ),
        "mean_warm2_ppl": round(sum(r["Hypernet_WarmStart_Plus_2Step"]["ppl"] for r in unseen_rows) / n_u, 4),
        "mean_warm2_gain_pct": round(sum(r["Hypernet_WarmStart_Plus_2Step"]["gain_pct"] for r in unseen_rows) / n_u, 2),
        "mean_warm2_recovery_pct": round(sum(r["Hypernet_WarmStart_Plus_2Step"]["recovery_vs_ttt_pct"] for r in unseen_rows) / n_u, 1),
        "mean_warm2_refinement_ms": round(sum(r["Hypernet_WarmStart_Plus_2Step"]["refinement_ms"] for r in unseen_rows) / n_u, 1),
        "max_unmount_core_drift_pct": max(abs(r["unmount_core_drift_pct"]) for r in unseen_rows),
        "unseen_wins_zerostep": sum(1 for r in unseen_rows if r["ZeroStep_Hypernet"]["gain_pct"] > 0),
    }

    payload = {
        "experiment": "T1_zero_step_spectral_weight_space_hypernetwork",
        "model": model_id,
        "runtime": "Apple Silicon Metal (MLX)",
        "lora_targets": ["q_proj", "v_proj"],
        "lora_rank": rank,
        "M_atoms": M,
        "adapter_bytes_fp16": M * 2,
        "D_B_params": D_B,
        "basis_gram_max_err": round(gram_err, 8),
        "basis_svd_energy_retained_pct": round(explained_var * 100.0, 2),
        "train_domains_count": len(TRAIN_DOMAINS),
        "unseen_domains_count": len(UNSEEN_DOMAINS),
        "hypernet": {
            "arch": "ProtoJepaHyperNet (Prototype Attention + Bounded Residual)",
            "embed_dim": int(X_train.shape[1]),
            "train_pairs": int(len(X_train)),
            "train_time_s": round(train_s, 3),
            "params": n_params,
            "size_fp32_mb": round(size_fp32_mb, 4),
            "size_fp16_mb": round(size_fp16_mb, 4),
        },
        "lodo_12fold_cv": {
            "mean_zerostep_gain_pct": lodo_zs_mean,
            "wins": lodo_zs_wins,
            "total": len(lodo_rows),
            "mean_warm2_gain_pct": lodo_w2_mean,
            "rows": lodo_rows,
        },
        "base_core_ppl": round(base_core_ppl, 4),
        "summary": summary,
        "unseen_domains": unseen_rows,
        "peak_memory_mb": round(mx.get_peak_memory() / (1024 ** 2), 1),
        "duration_s": round(time.time() - t0, 2),
    }

    out_path = Path("/Users/xmacbookm5/Projects/soma/soma-next/t1_results.json")
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\n[T1] Saved {out_path} in {payload['duration_s']}s | Peak Mem={payload['peak_memory_mb']} MB", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

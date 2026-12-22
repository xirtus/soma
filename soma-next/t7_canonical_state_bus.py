#!/usr/bin/env python3
"""
Track 7 [Soma-Next]: The Cross-Family Canonical State Bus ("AI POSIX" Z_soma).

Proves model-agnostic shared intelligence across three genuinely distinct LLM families
(loaded strictly ONE AT A TIME, freeing memory between loads so peak RAM < 4 GB):
  - Family A: Qwen/Qwen2.5-Coder-0.5B          (Qwen2 dense,  hidden=896,  24L, vocab=151,665)
  - Family B: Qwen/Qwen3-0.6B                  (Qwen3 QK-norm, hidden=1024, 28L, vocab=151,669)
  - Family C: ibm-granite/granite-3.1-1b-a400m-instruct (Granite MoE 32x8, hidden=1024, 24L, vocab=49,155)

Experiments:
  1. Anchor Z_soma in R^128 with SIGReg-style Isotropic Regularization:
     - Sequential extraction of mean-pooled mid-to-late layer hidden states on 60 Rust/systems
       anchor snippets (44 train / 16 held-out).
     - Train linear + SIGReg-whitened bridges P_A, P_B, P_C (variance hinge + covariance
       decorrelation + Epps-Pulley random-slice Gaussian isotropy) ONLY on the 44 train anchors.
     - Measure cross-family alignment on the 16 held-out anchors before vs after Z_soma:
       CKA, paired vs unpaired cosine similarity, Retrieval@1, and effective rank.
  2. Proof 7A — Zero-Shot Cross-Family Critic Sharing:
     - 60 valid-vs-buggy Rust patch pairs (12 per category: off_by_one, wrong_mask,
       missing_bounds_check, type_mismatch, inverted_condition), stratified 40 train / 20 test.
     - Train ONE model-agnostic Energy/JEPA Critic ONLY on Family A representations in Z_soma.
     - Evaluate that exact frozen critic ZERO-SHOT on Family B and Family C vs unaligned baseline.
  3. Proof 7B — Cross-Family 16-Byte Skill Coordinate Translation:
     - Construct an 8-atom (16-byte FP16) Fixed-A LoRA spectral skill space on Family A and
       Family B across 16 shared Rust training domains.
     - Learn G_{A->Z}: R^8 -> Z_soma and G_{Z->B}: Z_soma -> R^8 exclusively on training domains.
     - Translate held-out domain 16-byte skill vectors from Family A -> Z_soma -> Family B with
       ZERO target-family training data, and evaluate target-family held-out PPL:
       Base vs Naive Direct Transfer vs Mean Prior vs Zero-Data Translated 16B vs Oracle Native 16B.

Saves verified metrics to /Users/xmacbookm5/Projects/soma/soma-next/t7_results.json.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import resource
import shutil
import subprocess
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

os.environ["TOKENIZERS_PARALLELISM"] = "false"

OUT_JSON = "/Users/xmacbookm5/Projects/soma/soma-next/t7_results.json"

MODEL_C_ID = "ibm-granite/granite-3.1-1b-a400m-instruct"
MODEL_A_ID = "Qwen/Qwen2.5-Coder-0.5B"
MODEL_B_ID = "Qwen/Qwen3-0.6B"

D_BUS = 128
M_ATOMS = 8  # 8 * FP16 = 16 bytes
LORA_RANK = 8
LAYER_FRACS = (0.72, 0.84, 0.96)


# ---------------------------------------------------------------------------
# 1. Shared Anchor Corpus (60 Rust/systems snippets: 44 train, 16 held-out)
#    Disjoint from all Proof 7A bug pairs and Proof 7B skill domains.
# ---------------------------------------------------------------------------
ANCHOR_TRAIN: List[str] = [
    "/// Align value up to power-of-two boundary a.\npub fn util_align_up(v: usize, a: usize) -> usize { (v + a - 1) & !(a - 1) }",
    "/// Align value down to power-of-two boundary a.\npub fn util_align_dn(v: usize, a: usize) -> usize { v & !(a - 1) }",
    "/// Check whether integer is a nonzero power of two.\npub fn util_is_pow2(n: usize) -> bool { n != 0 && (n & (n - 1)) == 0 }",
    "pub fn util_gcd_u64(mut a: u64, mut b: u64) -> u64 { while b != 0 { let r = a % b; a = b; b = r; } a }",
    "pub fn util_lcm_u64(a: u64, b: u64) -> u64 { if a == 0 || b == 0 { 0 } else { (a / util_gcd_u64(a, b)) * b } }",
    "/// Encode signed i64 using ZigZag transform.\npub fn zigzag_enc(n: i64) -> u64 { ((n << 1) ^ (n >> 63)) as u64 }",
    "/// Decode ZigZag unsigned value back to i64.\npub fn zigzag_dec(z: u64) -> i64 { ((z >> 1) as i64) ^ (-((z & 1) as i64)) }",
    "pub fn bit_popcnt(x: u64) -> u32 { x.count_ones() }",
    "pub fn bit_rotl32(x: u32, r: u32) -> u32 { x.rotate_left(r) }",
    "pub fn bit_ctz64(x: u64) -> u32 { x.trailing_zeros() }",
    "/// Binary search lower bound index.\npub fn lower_bound_i32(xs: &[i32], tgt: i32) -> usize { let (mut l, mut r) = (0, xs.len()); while l < r { let m = l + (r - l) / 2; if xs[m] < tgt { l = m + 1; } else { r = m; } } l }",
    "/// Saturating i16 addition.\npub fn dsp_sat_add(a: i16, b: i16) -> i16 { a.saturating_add(b) }",
    "/// Soft clip f32 audio sample.\npub fn dsp_soft_clip(x: f32) -> f32 { x / (1.0 + x.abs()) }",
    "/// Linear interpolation between two f32 samples.\npub fn dsp_lerp(a: f32, b: f32, t: f32) -> f32 { a + (b - a) * t }",
    "/// Clamp sample to [-1.0, 1.0].\npub fn dsp_clamp1(x: f32) -> f32 { x.clamp(-1.0, 1.0) }",
    "pub fn dsp_db_to_lin(db: f32) -> f32 { 10.0f32.powf(db * 0.05) }",
    "/// Advance ring index modulo capacity.\npub fn ring_adv(i: usize, cap: usize) -> usize { let n = i + 1; if n == cap { 0 } else { n } }",
    "pub fn ring_len(head: usize, tail: usize, cap: usize) -> usize { (head + cap - tail) % cap }",
    "/// Allocate first free bit from 64-bit slab bitmap.\npub fn bitmap_alloc(m: &mut u64) -> Option<usize> { let z = m.trailing_zeros() as usize; if z >= 64 { return None; } *m &= !(1u64 << z); Some(z) }",
    "pub fn bitmap_release(m: &mut u64, idx: usize) { if idx < 64 { *m |= 1u64 << idx; } }",
    "/// Release atomic spinlock flag.\npub fn spin_rel(f: &core::sync::atomic::AtomicBool) { f.store(false, core::sync::atomic::Ordering::Release); }",
    "pub fn spin_wait_flag(f: &core::sync::atomic::AtomicBool) { while f.load(core::sync::atomic::Ordering::Acquire) { core::hint::spin_loop(); } }",
    "/// Parse ASCII hex digit into 0..16.\npub fn ascii_hex(b: u8) -> Option<u8> { match b { b'0'..=b'9' => Some(b - b'0'), b'a'..=b'f' => Some(b - b'a' + 10), b'A'..=b'F' => Some(b - b'A' + 10), _ => None } }",
    "/// Parse decimal u32 with overflow check.\npub fn ascii_dec_u32(s: &[u8]) -> Option<u32> { if s.is_empty() { return None; } let mut v = 0u32; for &b in s { if !b.is_ascii_digit() { return None; } v = v.checked_mul(10)?.checked_add((b - b'0') as u32)?; } Some(v) }",
    "/// Pack DMA descriptor flags.\npub fn dma_flags(len: u16, irq: bool, eop: bool) -> u32 { (len as u32) | ((irq as u32) << 16) | ((eop as u32) << 17) }",
    "/// Check 4-byte ELF magic header.\npub fn is_elf_hdr(b: &[u8]) -> bool { b.len() >= 4 && b[0..4] == [0x7F, b'E', b'L', b'F'] }",
    "/// Read big-endian u64 safely.\npub fn be_u64(b: &[u8]) -> Option<u64> { if b.len() < 8 { return None; } Some(u64::from_be_bytes(b[..8].try_into().ok()?)) }",
    "/// Read little-endian u32 safely.\npub fn le_u32(b: &[u8]) -> Option<u32> { if b.len() < 4 { return None; } Some(u32::from_le_bytes([b[0], b[1], b[2], b[3]])) }",
    "/// Count UTF-8 codepoint starts in byte slice.\npub fn utf8_codepoints(s: &[u8]) -> usize { s.iter().filter(|&&b| (b & 0xC0) != 0x80).count() }",
    "/// Checked slice window helper.\npub fn slice_win(b: &[u8], off: usize, n: usize) -> Option<&[u8]> { let e = off.checked_add(n)?; b.get(off..e) }",
    "/// Mask low n bits of u64 safely.\npub fn low_bits64(v: u64, n: u32) -> u64 { if n >= 64 { v } else { v & ((1u64 << n) - 1) } }",
    "/// Check PCI BAR 64-bit memory attribute.\npub fn pci_bar64(bar: u32) -> bool { (bar & 1) == 0 && ((bar >> 1) & 3) == 2 }",
    "pub fn crc8_poly(buf: &[u8]) -> u8 { let mut c = 0u8; for &b in buf { c ^= b; for _ in 0..8 { c = if (c & 0x80) != 0 { (c << 1) ^ 0x07 } else { c << 1 }; } } c }",
    "pub fn adler32_sum(buf: &[u8]) -> u32 { let (mut s1, mut s2) = (1u32, 0u32); for &b in buf { s1 = (s1 + b as u32) % 65521; s2 = (s2 + s1) % 65521; } (s2 << 16) | s1 }",
    "pub fn xorshift64(mut x: u64) -> u64 { x ^= x << 13; x ^= x >> 7; x ^= x << 17; x }",
    "pub fn splitmix64(mut x: u64) -> u64 { x = x.wrapping_add(0x9e37_79b9_7f4a_7c15); x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9); x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb); x ^ (x >> 31) }",
    "/// Clamp i32 into u16 range.\npub fn clamp_u16(x: i32) -> u16 { x.clamp(0, u16::MAX as i32) as u16 }",
    "/// Check whether capability token has permission mask.\npub fn cap_has(perms: u32, m: u32) -> bool { (perms & m) == m }",
    "/// Compute checked stride offset in bytes.\npub fn stride_off(idx: usize, stride: usize, limit: usize) -> Option<usize> { let p = idx.checked_mul(stride)?; if p < limit { Some(p) } else { None } }",
    "/// Normalize 16-bit signed PCM to f32.\npub fn pcm_i16_f32(s: i16) -> f32 { (s as f32) / 32768.0 }",
    "/// Quantize f32 in [-1,1] to i16.\npub fn f32_pcm_i16(x: f32) -> i16 { (x.clamp(-1.0, 1.0) * 32767.0) as i16 }",
    "/// Swap 16-bit endianness.\npub fn bswap16(v: u16) -> u16 { v.swap_bytes() }",
    "/// Absolute difference of two u64.\npub fn abs_diff_u64(a: u64, b: u64) -> u64 { a.abs_diff(b) }",
    "/// Compute ceil(a / b) for positive usize.\npub fn div_ceil_sz(a: usize, b: usize) -> Option<usize> { if b == 0 { None } else { Some(a.div_ceil(b)) } }",
]

ANCHOR_TEST: List[str] = [
    "/// Compute next power of two for u32.\npub fn util_next_pow2(v: u32) -> u32 { v.next_power_of_two() }",
    "/// Exponential envelope follower step.\npub fn env_step(env: f32, target: f32, rate: f32) -> f32 { env + (target - env) * rate.clamp(0.0, 1.0) }",
    "/// Simple 1-pole DC blocker filter.\npub fn dc_filter(x: f32, px: &mut f32, py: &mut f32, r: f32) -> f32 { let y = x - *px + r * *py; *px = x; *py = y; y }",
    "/// Check big-endian magic u64 safely.\npub fn has_magic64(b: &[u8], magic: u64) -> bool { b.len() >= 8 && u64::from_be_bytes(b[..8].try_into().unwrap()) == magic }",
    "pub fn xor_fold_u64(x: u64) -> u32 { ((x >> 32) ^ x) as u32 }",
    "/// Extract 4KB page byte offset.\npub fn page_byte_off(addr: usize) -> usize { addr & 4095 }",
    "pub fn rolling_sig16(payload: &[u8], expected: u16) -> bool { let mut s = 0xFFFFu16; for &b in payload { s = s.rotate_left(3) ^ (b as u16); } s == expected }",
    "/// Checked slice bounds returning (start, end).\npub fn checked_span(len: usize, off: usize, n: usize) -> Option<(usize, usize)> { let end = off.checked_add(n)?; if end <= len { Some((off, end)) } else { None } }",
    "pub fn atomic_fetch_inc(cnt: &core::sync::atomic::AtomicU32) -> u32 { cnt.fetch_add(1, core::sync::atomic::Ordering::Relaxed) }",
    "/// Convert raw u16 sample to normalized f32.\npub fn raw16_to_f32(raw: u16) -> f32 { ((raw as i16) as f32) / 32768.0 }",
    "pub fn mac_is_multicast(mac: &[u8; 6]) -> bool { (mac[0] & 1) == 1 }",
    "/// Trim trailing zero bytes from buffer.\npub fn trim_zeros(b: &[u8]) -> &[u8] { let mut n = b.len(); while n > 0 && b[n - 1] == 0 { n -= 1; } &b[..n] }",
    "/// Compute midpoint without overflow.\npub fn mid_usize(lo: usize, hi: usize) -> usize { lo + (hi - lo) / 2 }",
    "/// Pack two 32-bit halves into u64.\npub fn pack_u64(hi: u32, lo: u32) -> u64 { ((hi as u64) << 32) | (lo as u64) }",
    "/// Check whether byte is ASCII whitespace.\npub fn is_ascii_ws(b: u8) -> bool { matches!(b, b' ' | b'\\t' | b'\\n' | b'\\r') }",
    "/// Rotate 64-bit word right.\npub fn bit_rotr64(x: u64, r: u32) -> u64 { x.rotate_right(r) }",
]


# ---------------------------------------------------------------------------
# 2. Proof 7A: 60 Valid vs Buggy Rust Patch Pairs (12 per bug category)
#    Stratified split: 8 train + 4 test per category -> 40 train / 20 test.
# ---------------------------------------------------------------------------
BUG_CATEGORIES = [
    "off_by_one",
    "wrong_mask",
    "missing_bounds_check",
    "type_mismatch",
    "inverted_condition",
]

PATCH_PAIRS: List[Tuple[str, str, str, str]] = [
    # 1. off_by_one (12)
    ("off_by_one", "/// Read byte at idx in bounds 0..len.\npub fn get_byte(s: &[u8], idx: usize) -> Option<u8>", "{ if idx < s.len() { Some(s[idx]) } else { None } }", "{ if idx <= s.len() { Some(s[idx]) } else { None } }"),
    ("off_by_one", "/// Return last byte of non-empty slice.\npub fn last_elem(s: &[u8]) -> Option<u8>", "{ if s.is_empty() { None } else { Some(s[s.len() - 1]) } }", "{ if s.is_empty() { None } else { Some(s[s.len()]) } }"),
    ("off_by_one", "/// Sum all elements in slice s.\npub fn sum_all(s: &[u32]) -> u32", "{ let mut acc = 0; for i in 0..s.len() { acc += s[i]; } acc }", "{ let mut acc = 0; for i in 0..=s.len() { acc += s[i]; } acc }"),
    ("off_by_one", "/// Copy min(dst.len(), src.len()) bytes.\npub fn copy_min(dst: &mut [u8], src: &[u8]) -> usize", "{ let n = dst.len().min(src.len()); for i in 0..n { dst[i] = src[i]; } n }", "{ let n = dst.len().min(src.len()); for i in 0..=n { dst[i] = src[i]; } n }"),
    ("off_by_one", "/// Read 4-byte u32 at offset off.\npub fn hdr_u32(b: &[u8], off: usize) -> Option<u32>", "{ if off + 4 <= b.len() { Some(u32::from_be_bytes([b[off], b[off+1], b[off+2], b[off+3]])) } else { None } }", "{ if off + 3 <= b.len() { Some(u32::from_be_bytes([b[off], b[off+1], b[off+2], b[off+3]])) } else { None } }"),
    ("off_by_one", "/// Push into 16-byte fixed ring buffer.\npub fn ring_push(buf: &mut [u8; 16], count: &mut usize, v: u8) -> bool", "{ if *count >= 16 { return false; } buf[*count] = v; *count += 1; true }", "{ if *count > 16 { return false; } buf[*count] = v; *count += 1; true }"),
    ("off_by_one", "/// Strip trailing NUL byte safely.\npub fn strip_nul(s: &[u8]) -> &[u8]", "{ if !s.is_empty() && s[s.len() - 1] == 0 { &s[..s.len() - 1] } else { s } }", "{ if !s.is_empty() && s[s.len()] == 0 { &s[..s.len() - 1] } else { s } }"),
    ("off_by_one", "/// Find byte index safely without OOB.\npub fn find_u8(s: &[u8], target: u8) -> Option<usize>", "{ let mut i = 0; while i < s.len() { if s[i] == target { return Some(i); } i += 1; } None }", "{ let mut i = 0; while i <= s.len() { if s[i] == target { return Some(i); } i += 1; } None }"),
    ("off_by_one", "/// Binary search upper index inside slice.\npub fn bin_mid(s: &[i32], lo: usize, hi: usize) -> Option<i32>", "{ if lo < hi && hi <= s.len() { Some(s[lo + (hi - lo) / 2]) } else { None } }", "{ if lo <= hi && hi <= s.len() { Some(s[lo + (hi - lo) / 2]) } else { None } }"),
    ("off_by_one", "/// Peek second-to-last byte safely.\npub fn penult(s: &[u8]) -> Option<u8>", "{ if s.len() < 2 { None } else { Some(s[s.len() - 2]) } }", "{ if s.len() < 1 { None } else { Some(s[s.len() - 2]) } }"),
    ("off_by_one", "/// Check if trailing window of k bytes fits in buf.\npub fn tail_k(buf: &[u8], k: usize) -> Option<&[u8]>", "{ if k <= buf.len() { Some(&buf[buf.len() - k..]) } else { None } }", "{ if k < buf.len() { Some(&buf[buf.len() - k - 1..]) } else { None } }"),
    ("off_by_one", "/// Read 2-byte big-endian u16 from tail.\npub fn tail_u16(buf: &[u8]) -> Option<u16>", "{ if buf.len() < 2 { return None; } let n = buf.len(); Some(u16::from_be_bytes([buf[n - 2], buf[n - 1]])) }", "{ if buf.len() < 2 { return None; } let n = buf.len(); Some(u16::from_be_bytes([buf[n - 1], buf[n]])) }"),
    # 2. wrong_mask (12)
    ("wrong_mask", "/// Convert low nibble to hex char in 16-byte LUT.\npub fn hex_lo(b: u8) -> u8", "{ const HEX: &[u8; 16] = b\"0123456789abcdef\"; HEX[(b & 0x0F) as usize] }", "{ const HEX: &[u8; 16] = b\"0123456789abcdef\"; HEX[(b & 0xF0) as usize] }"),
    ("wrong_mask", "/// Extract 4KB page frame number by clearing low 12 bits first.\npub fn page_num(addr: usize) -> usize", "{ (addr & !0xFFF) >> 12 }", "{ (addr & 0xFFF) >> 12 }"),
    ("wrong_mask", "/// Align address up to 4096-byte page boundary.\npub fn align_page_up(addr: usize) -> usize", "{ (addr + 4095) & !4095 }", "{ (addr + 4095) & 4095 }"),
    ("wrong_mask", "/// Clear dirty bit from page table entry.\npub fn clear_dirty(pte: u64) -> u64", "{ const DIRTY: u64 = 1 << 6; pte & !DIRTY }", "{ const DIRTY: u64 = 1 << 6; pte & DIRTY }"),
    ("wrong_mask", "/// Extract high byte of u16 after shifting.\npub fn high_byte(w: u16) -> u8", "{ ((w >> 8) & 0xFF) as u8 }", "{ ((w & 0xFF) >> 8) as u8 }"),
    ("wrong_mask", "/// Index 256-entry power-of-two table safely.\npub fn slot_idx(h: u64, table: &[u64; 256]) -> u64", "{ table[(h as usize) & 255] }", "{ table[(h as usize) & 256] }"),
    ("wrong_mask", "/// Compute bitmask inside 64-bit word (mod 64).\npub fn bit_mask64(idx: usize) -> u64", "{ 1u64 << (idx & 63) }", "{ 1u64 << (idx & 64) }"),
    ("wrong_mask", "/// Clear low 4 flag bits of MMIO BAR register.\npub fn bar_base(bar: u32) -> u32", "{ bar & !0xF }", "{ bar & 0xF }"),
    ("wrong_mask", "/// Extract top 4-bit nibble of byte.\npub fn hi_nib(b: u8) -> u8", "{ (b >> 4) & 0x0F }", "{ (b & 0x0F) >> 4 }"),
    ("wrong_mask", "/// Clear capability mask bits from token perms.\npub fn revoke_mask(perms: u32, mask: u32) -> u32", "{ perms & !mask }", "{ perms & mask }"),
    ("wrong_mask", "/// Align arbitrary power-of-two size down.\npub fn align_down_pow2(x: usize, a: usize) -> usize", "{ x & !(a - 1) }", "{ x & (a - 1) }"),
    ("wrong_mask", "/// Extract bits 8..16 from u32 packet header.\npub fn pkt_mid_byte(hdr: u32) -> u8", "{ ((hdr >> 8) & 0xFF) as u8 }", "{ ((hdr & 0xFF) >> 8) as u8 }"),
    # 3. missing_bounds_check (12)
    ("missing_bounds_check", "/// Read big-endian u32 safely.\npub fn read_u32_be(b: &[u8]) -> Option<u32>", "{ if b.len() < 4 { return None; } Some(u32::from_be_bytes([b[0], b[1], b[2], b[3]])) }", "{ Some(u32::from_be_bytes([b[0], b[1], b[2], b[3]])) }"),
    ("missing_bounds_check", "/// Read u16 at offset off safely.\npub fn read_u16_at(b: &[u8], off: usize) -> Option<u16>", "{ if off.checked_add(2)? > b.len() { return None; } Some(u16::from_be_bytes([b[off], b[off + 1]])) }", "{ Some(u16::from_be_bytes([b[off], b[off + 1]])) }"),
    ("missing_bounds_check", "/// Slice payload after 8-byte header.\npub fn payload(b: &[u8], len: usize) -> Option<&[u8]>", "{ let end = 8usize.checked_add(len)?; b.get(8..end) }", "{ Some(&b[8..8 + len]) }"),
    ("missing_bounds_check", "/// Safely divide a by b returning None on zero.\npub fn safe_div(a: i32, b: i32) -> Option<i32>", "{ if b == 0 { None } else { a.checked_div(b) } }", "{ Some(a / b) }"),
    ("missing_bounds_check", "/// Free slab bit only if idx < 64.\npub fn free_bit(mask: &mut u64, idx: usize)", "{ if idx < 64 { *mask |= 1u64 << idx; } }", "{ *mask |= 1u64 << idx; }"),
    ("missing_bounds_check", "/// Shift u32 right safely when k < 32.\npub fn safe_shr(x: u32, k: u32) -> Option<u32>", "{ if k < 32 { Some(x >> k) } else { None } }", "{ Some(x >> k) }"),
    ("missing_bounds_check", "/// Return first byte safely.\npub fn head_byte(b: &[u8]) -> Option<u8>", "{ if b.is_empty() { None } else { Some(b[0]) } }", "{ Some(b[0]) }"),
    ("missing_bounds_check", "/// Return subslice [s..s+l] safely.\npub fn subslice(b: &[u8], s: usize, l: usize) -> Option<&[u8]>", "{ let e = s.checked_add(l)?; b.get(s..e) }", "{ Some(&b[s..s + l]) }"),
    ("missing_bounds_check", "/// Safely pop last byte from Vec.\npub fn pop_last(v: &mut Vec<u8>) -> Option<u8>", "{ if v.is_empty() { None } else { v.pop() } }", "{ Some(v.remove(v.len() - 1)) }"),
    ("missing_bounds_check", "/// Read 8-byte magic safely.\npub fn read_magic64(b: &[u8]) -> Option<u64>", "{ if b.len() < 8 { return None; } Some(u64::from_be_bytes(b[..8].try_into().ok()?)) }", "{ Some(u64::from_be_bytes(b[..8].try_into().ok()?)) }"),
    ("missing_bounds_check", "/// Checked add offset before indexing.\npub fn peek_at(b: &[u8], base: usize, off: usize) -> Option<u8>", "{ let idx = base.checked_add(off)?; b.get(idx).copied() }", "{ Some(b[base + off]) }"),
    ("missing_bounds_check", "/// Safe 3-byte TLV header check.\npub fn tlv_len(b: &[u8]) -> Option<u16>", "{ if b.len() < 3 { return None; } Some(u16::from_be_bytes([b[1], b[2]])) }", "{ Some(u16::from_be_bytes([b[1], b[2]])) }"),
    # 4. type_mismatch (12)
    ("type_mismatch", "/// Pack hi and lo bytes into u16.\npub fn pack_u16(hi: u8, lo: u8) -> u16", "{ ((hi as u16) << 8) | (lo as u16) }", "{ ((hi << 8) as u16) | (lo as u16) }"),
    ("type_mismatch", "/// Multiply two u32 values in u64 without overflow.\npub fn mul_u64(a: u32, b: u32) -> u64", "{ (a as u64) * (b as u64) }", "{ (a * b) as u64 }"),
    ("type_mismatch", "/// Sign-extend u16 sample into i32.\npub fn sext16(raw: u16) -> i32", "{ (raw as i16) as i32 }", "{ raw as i32 }"),
    ("type_mismatch", "/// Saturate i32 sample into i16.\npub fn sat_i16(v: i32) -> i16", "{ v.clamp(i16::MIN as i32, i16::MAX as i32) as i16 }", "{ v as i16 }"),
    ("type_mismatch", "/// Sum byte slice in u32 without u8 wrapping.\npub fn sum_u8(b: &[u8]) -> u32", "{ b.iter().map(|&x| x as u32).sum() }", "{ b.iter().copied().sum::<u8>() as u32 }"),
    ("type_mismatch", "/// Average two u32 without u32 overflow.\npub fn avg_u32(a: u32, b: u32) -> u32", "{ ((a as u64 + b as u64) / 2) as u32 }", "{ (a + b) / 2 }"),
    ("type_mismatch", "/// Widen u16 tag to u32 before shifting 16 bits.\npub fn tag_port(tag: u16, port: u16) -> u32", "{ ((tag as u32) << 16) | (port as u32) }", "{ ((tag << 16) as u32) | (port as u32) }"),
    ("type_mismatch", "/// Q15 product of two i16 samples.\npub fn q15_mul(a: i16, b: i16) -> i16", "{ (((a as i32) * (b as i32)) >> 15) as i16 }", "{ ((a * b) >> 15) }"),
    ("type_mismatch", "/// Widen u32 byte count to u64 before multiplying by 8.\npub fn bytes_to_bits(n: u32) -> u64", "{ (n as u64) * 8 }", "{ (n * 8) as u64 }"),
    ("type_mismatch", "/// Convert normalized f32 gain [0,1] to u8.\npub fn gain_to_u8(g: f32) -> u8", "{ (g.clamp(0.0, 1.0) * 255.0).round() as u8 }", "{ (g as u8) * 255 }"),
    ("type_mismatch", "/// Sign-extend raw 8-bit sample into i32.\npub fn sext8(raw: u8) -> i32", "{ (raw as i8) as i32 }", "{ raw as i32 }"),
    ("type_mismatch", "/// Saturate u32 frame size into u16.\npub fn sat_u16(v: u32) -> u16", "{ v.min(u16::MAX as u32) as u16 }", "{ v as u16 }"),
    # 5. inverted_condition (12)
    ("inverted_condition", "/// Read first byte after empty-slice guard.\npub fn first_or_none(b: &[u8]) -> Option<u8>", "{ if b.is_empty() { return None; } Some(b[0]) }", "{ if !b.is_empty() { return None; } Some(b[0]) }"),
    ("inverted_condition", "/// Return Err if ptr is null, else dereference.\npub unsafe fn read_ptr(p: *const u8) -> Result<u8, ()>", "{ if p.is_null() { return Err(()); } Ok(*p) }", "{ if !p.is_null() { return Err(()); } Ok(*p) }"),
    ("inverted_condition", "/// Guard division by zero.\npub fn div_or_zero(a: i32, b: i32) -> i32", "{ if b == 0 { return 0; } a / b }", "{ if b != 0 { return 0; } a / b }"),
    ("inverted_condition", "/// Guard 4-byte slice indexing before reading ELF magic.\npub fn magic_ok(b: &[u8]) -> bool", "{ if b.len() < 4 { return false; } b[0..4] == [0x7F, 69, 76, 70] }", "{ if b.len() >= 4 { return false; } b[0..4] == [0x7F, 69, 76, 70] }"),
    ("inverted_condition", "/// Acquire spinlock only when transitioning false->true.\npub fn try_lock(l: &core::sync::atomic::AtomicBool) -> bool", "{ l.compare_exchange(false, true, core::sync::atomic::Ordering::Acquire, core::sync::atomic::Ordering::Relaxed).is_ok() }", "{ l.compare_exchange(false, true, core::sync::atomic::Ordering::Acquire, core::sync::atomic::Ordering::Relaxed).is_err() }"),
    ("inverted_condition", "/// Check 4-byte alignment before unsafe u32 read.\npub fn aligned_u32(p: *const u8) -> Option<u32>", "{ if (p as usize & 3) != 0 { return None; } Some(unsafe { *(p as *const u32) }) }", "{ if (p as usize & 3) == 0 { return None; } Some(unsafe { *(p as *const u32) }) }"),
    ("inverted_condition", "/// Guard index i before indexing buf[i].\npub fn idx_or_default(buf: &[u8], i: usize) -> u8", "{ if i >= buf.len() { return 0; } buf[i] }", "{ if i < buf.len() { return 0; } buf[i] }"),
    ("inverted_condition", "/// Guard shift count k < 32 before shifting.\npub fn shr_guard(x: u32, k: u32) -> Option<u32>", "{ if k >= 32 { return None; } Some(x >> k) }", "{ if k < 32 { return None; } Some(x >> k) }"),
    ("inverted_condition", "/// Guard stack pop against empty Vec.\npub fn safe_pop_u8(v: &mut Vec<u8>) -> Option<u8>", "{ if v.is_empty() { return None; } Some(v.remove(v.len() - 1)) }", "{ if !v.is_empty() { return None; } Some(v.remove(v.len() - 1)) }"),
    ("inverted_condition", "/// Guard offset + 2 <= buf.len() before reading u16.\npub fn safe_u16(b: &[u8], off: usize) -> Option<u16>", "{ if off + 2 > b.len() { return None; } Some(u16::from_be_bytes([b[off], b[off + 1]])) }", "{ if off + 2 <= b.len() { return None; } Some(u16::from_be_bytes([b[off], b[off + 1]])) }"),
    ("inverted_condition", "/// Guard capability epoch before granting access.\npub fn cap_ok(ep: u64, min_ep: u64, perms: u32) -> Option<u32>", "{ if ep < min_ep { return None; } Some(perms) }", "{ if ep >= min_ep { return None; } Some(perms) }"),
    ("inverted_condition", "/// Guard non-zero capacity before modulo ring index.\npub fn ring_at(buf: &[u8], idx: usize) -> Option<u8>", "{ if buf.is_empty() { return None; } Some(buf[idx % buf.len()]) }", "{ if !buf.is_empty() { return None; } Some(buf[idx % buf.len()]) }"),
]


# ---------------------------------------------------------------------------
# 3. Proof 7B: 16 Shared Rust Training Domains + 4 Held-Out Unseen Domains
# ---------------------------------------------------------------------------
SKILL_TRAIN_DOMAINS: List[Tuple[str, str]] = [
    ("frame_parser", """pub struct FrameHdr { pub magic: u32, pub len: u16, pub flags: u16 }
impl FrameHdr {
    pub fn parse(b: &[u8]) -> Option<Self> {
        if b.len() < 8 { return None; }
        let magic = u32::from_be_bytes(b[0..4].try_into().ok()?);
        if magic != 0xCAFE_BABE { return None; }
        let len = u16::from_be_bytes(b[4..6].try_into().ok()?);
        let flags = u16::from_be_bytes(b[6..8].try_into().ok()?);
        Some(Self { magic, len, flags })
    }
}"""),
    ("varint_leb", """pub fn decode_uleb128(buf: &[u8]) -> Option<(u64, usize)> {
    let (mut val, mut shift) = (0u64, 0u32);
    for (i, &b) in buf.iter().enumerate() {
        val |= ((b & 0x7F) as u64) << shift;
        if (b & 0x80) == 0 { return Some((val, i + 1)); }
        shift += 7;
        if shift >= 64 { return None; }
    }
    None
}"""),
    ("midi_note", """pub struct MidiMsg { pub status: u8, pub data1: u8, pub data2: u8 }
impl MidiMsg {
    pub fn channel(&self) -> u8 { self.status & 0x0F }
    pub fn is_note_on(&self) -> bool { (self.status & 0xF0) == 0x90 && self.data2 > 0 }
    pub fn is_note_off(&self) -> bool { (self.status & 0xF0) == 0x80 || ((self.status & 0xF0) == 0x90 && self.data2 == 0) }
}"""),
    ("utf8_scan", """pub fn count_ascii(s: &[u8]) -> usize {
    s.iter().filter(|&&b| b < 0x80).count()
}
pub fn is_ident_start(b: u8) -> bool { b.is_ascii_alphabetic() || b == b'_' }
pub fn is_utf8_cont(b: u8) -> bool { (b & 0xC0) == 0x80 }"""),
    ("crc16_ccitt", """pub fn crc16_ccitt(buf: &[u8]) -> u16 {
    let mut crc: u16 = 0xFFFF;
    for &b in buf {
        crc ^= (b as u16) << 8;
        for _ in 0..8 { crc = if (crc & 0x8000) != 0 { (crc << 1) ^ 0x1021 } else { crc << 1 }; }
    }
    crc
}"""),
    ("ipv4_checksum", """pub fn ipv4_checksum(hdr: &[u8]) -> u16 {
    let mut sum: u32 = 0;
    for c in hdr.chunks_exact(2) { sum += u16::from_be_bytes([c[0], c[1]]) as u32; }
    if let Some(&rem) = hdr.chunks_exact(2).remainder().first() { sum += (rem as u32) << 8; }
    while (sum >> 16) != 0 { sum = (sum & 0xFFFF) + (sum >> 16); }
    !(sum as u16)
}"""),
    ("sip_hash_round", """pub fn sip_round(v0: &mut u64, v1: &mut u64, v2: &mut u64, v3: &mut u64) {
    *v0 = v0.wrapping_add(*v1); *v1 = v1.rotate_left(13); *v1 ^= *v0; *v0 = v0.rotate_left(32);
    *v2 = v2.wrapping_add(*v3); *v3 = v3.rotate_left(16); *v3 ^= *v2;
    *v0 = v0.wrapping_add(*v3); *v3 = v3.rotate_left(21); *v3 ^= *v0;
    *v2 = v2.wrapping_add(*v1); *v1 = v1.rotate_left(17); *v1 ^= *v2; *v2 = v2.rotate_left(32);
}"""),
    ("murmur_mix", """pub fn fmix64(mut k: u64) -> u64 {
    k ^= k >> 33;
    k = k.wrapping_mul(0xff51_afd7_ed55_8ccd);
    k ^= k >> 33;
    k = k.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    k ^ (k >> 33)
}"""),
    ("page_alloc", """pub const PAGE_SIZE: usize = 4096;
pub fn align_up(addr: usize) -> usize { (addr + PAGE_SIZE - 1) & !(PAGE_SIZE - 1) }
pub fn align_down(addr: usize) -> usize { addr & !(PAGE_SIZE - 1) }
pub fn page_count(bytes: usize) -> usize { align_up(bytes) >> 12 }"""),
    ("slab_free", """pub struct SlabPool<const N: usize> { pub free_mask: u64, pub used: usize }
impl<const N: usize> SlabPool<N> {
    pub fn alloc(&mut self) -> Option<usize> {
        let tz = self.free_mask.trailing_zeros() as usize;
        if tz >= N { return None; }
        self.free_mask &= !(1u64 << tz);
        self.used += 1;
        Some(tz)
    }
    pub fn free(&mut self, idx: usize) {
        if idx < N && (self.free_mask & (1u64 << idx)) == 0 { self.free_mask |= 1u64 << idx; self.used -= 1; }
    }
}"""),
    ("cap_guard", """pub struct CapToken { pub pid: u32, pub perms: u32, pub epoch: u64 }
impl CapToken {
    pub fn allows(&self, mask: u32, cur_epoch: u64) -> bool { self.epoch >= cur_epoch && (self.perms & mask) == mask }
    pub fn attenuate(&self, mask: u32) -> Self { Self { pid: self.pid, perms: self.perms & mask, epoch: self.epoch } }
}"""),
    ("spin_lock", """use core::sync::atomic::{AtomicBool, Ordering};
pub struct SpinLock { locked: AtomicBool }
impl SpinLock {
    pub const fn new() -> Self { Self { locked: AtomicBool::new(false) } }
    pub fn try_lock(&self) -> bool { self.locked.compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed).is_ok() }
    pub fn unlock(&self) { self.locked.store(false, Ordering::Release); }
}"""),
    ("pci_mmio", """pub fn pci_bar_is_io(bar: u32) -> bool { (bar & 1) == 1 }
pub fn pci_bar_addr(bar: u32) -> u32 { if pci_bar_is_io(bar) { bar & !0x3 } else { bar & !0xF } }
pub fn pci_is_64bit(bar: u32) -> bool { !pci_bar_is_io(bar) && ((bar >> 1) & 0x3) == 0x2 }"""),
    ("stereo_dsp", """pub fn mix_stereo(dst: &mut [f32], src: &[f32], gain: f32) {
    for (d, &s) in dst.iter_mut().zip(src.iter()) { *d = (*d + s * gain).clamp(-1.0, 1.0); }
}
pub fn apply_pan(left: f32, right: f32, pan: f32) -> (f32, f32) {
    let p = pan.clamp(-1.0, 1.0);
    (left * ((1.0 - p) * 0.5).sqrt(), right * ((1.0 + p) * 0.5).sqrt())
}"""),
    ("dc_blocker_dsp", """pub struct DcBlocker { pub r: f32, pub x1: f32, pub y1: f32 }
impl DcBlocker {
    pub fn process(&mut self, x: f32) -> f32 {
        let y = x - self.x1 + self.r * self.y1;
        self.x1 = x;
        self.y1 = y;
        y
    }
}"""),
    ("adsr_env", """pub struct AdsrEnv { pub level: f32, pub attack: f32, pub release: f32 }
impl AdsrEnv {
    pub fn tick(&mut self, gate: bool) -> f32 {
        let target = if gate { 1.0 } else { 0.0 };
        let coeff = if gate { self.attack } else { self.release };
        self.level += (target - self.level) * coeff.clamp(0.0, 1.0);
        self.level
    }
}"""),
]

# Held-out unseen domains (never touched by Family B during basis/map learning)
# Each has (name, source_support_code_for_Family_A, heldout_eval_code_for_Family_B)
SKILL_UNSEEN_DOMAINS: List[Tuple[str, str, str]] = [
    (
        "unseen_tlv_decode",
        """pub struct TlvHdr { pub tag: u8, pub len: u16 }
impl TlvHdr {
    pub fn decode_hdr(buf: &[u8]) -> Option<(Self, &[u8])> {
        if buf.len() < 3 { return None; }
        let len = u16::from_be_bytes([buf[1], buf[2]]);
        Some((Self { tag: buf[0], len }, &buf[3..]))
    }
}""",
        """pub fn parse_tlv(buf: &[u8]) -> Option<(u8, &[u8], &[u8])> {
    if buf.len() < 3 { return None; }
    let tag = buf[0];
    let len = u16::from_be_bytes([buf[1], buf[2]]) as usize;
    if buf.len() < 3 + len { return None; }
    Some((tag, &buf[3..3 + len], &buf[3 + len..]))
}""",
    ),
    (
        "unseen_fnv1a_hash",
        """pub const FNV_OFFSET_32: u32 = 0x811c_9dc5;
pub fn fnv1a_32(bytes: &[u8]) -> u32 {
    let mut h = FNV_OFFSET_32;
    for &b in bytes {
        h ^= b as u32;
        h = h.wrapping_mul(0x0100_0193);
    }
    h
}""",
        """pub fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}""",
    ),
    (
        "unseen_biquad_dsp",
        """pub struct OnePoleLp { pub alpha: f32, pub prev: f32 }
impl OnePoleLp {
    pub fn tick(&mut self, x: f32) -> f32 {
        self.prev = self.prev + self.alpha * (x - self.prev);
        self.prev
    }
}""",
        """pub struct Biquad { pub b0: f32, pub b1: f32, pub b2: f32, pub a1: f32, pub a2: f32, pub z1: f32, pub z2: f32 }
impl Biquad {
    pub fn tick(&mut self, x: f32) -> f32 {
        let y = self.b0 * x + self.z1;
        self.z1 = self.b1 * x - self.a1 * y + self.z2;
        self.z2 = self.b2 * x - self.a2 * y;
        y
    }
}""",
    ),
    (
        "unseen_bloom_filter",
        """pub struct BitSet256 { pub words: [u64; 4] }
impl BitSet256 {
    pub fn set(&mut self, idx: usize) {
        let i = idx & 255;
        self.words[i >> 6] |= 1u64 << (i & 63);
    }
    pub fn test(&self, idx: usize) -> bool {
        let i = idx & 255;
        ((self.words[i >> 6] >> (i & 63)) & 1) == 1
    }
}""",
        """pub struct TinyBloom { pub bits: [u64; 4] }
impl TinyBloom {
    pub fn insert(&mut self, h: u64) {
        let i1 = (h as usize) & 255;
        let i2 = ((h >> 16) as usize) & 255;
        self.bits[i1 >> 6] |= 1u64 << (i1 & 63);
        self.bits[i2 >> 6] |= 1u64 << (i2 & 63);
    }
    pub fn maybe_contains(&self, h: u64) -> bool {
        let i1 = (h as usize) & 255;
        let i2 = ((h >> 16) as usize) & 255;
        ((self.bits[i1 >> 6] >> (i1 & 63)) & 1) == 1 && ((self.bits[i2 >> 6] >> (i2 & 63)) & 1) == 1
    }
}""",
    ),
]


# ---------------------------------------------------------------------------
# 4. Memory, Geometry & Evaluation Helpers
# ---------------------------------------------------------------------------
def get_mem_mb() -> Dict[str, float]:
    rss_kb = 0
    try:
        out = subprocess.check_output(["ps", "-o", "rss=", "-p", str(os.getpid())]).decode().strip()
        rss_kb = int(out)
    except Exception:
        pass
    ru_max_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)
    mps_alloc = torch.mps.current_allocated_memory() / (1024.0 * 1024.0) if torch.backends.mps.is_available() else 0.0
    mps_driver = torch.mps.driver_allocated_memory() / (1024.0 * 1024.0) if torch.backends.mps.is_available() else 0.0
    return {
        "rss_mb": round(rss_kb / 1024.0, 2),
        "ru_maxrss_mb": round(ru_max_mb, 2),
        "mps_alloc_mb": round(mps_alloc, 2),
        "mps_driver_mb": round(mps_driver, 2),
        "combined_active_mb": round(rss_kb / 1024.0 + mps_alloc, 2),
    }


def clear_device_cache() -> None:
    """Force garbage collection and release MPS cached allocations."""
    if torch.backends.mps.is_available():
        torch.mps.synchronize()
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
        torch.mps.synchronize()


def linear_cka(X: torch.Tensor, Y: torch.Tensor) -> float:
    Xc = X.float() - X.float().mean(dim=0, keepdim=True)
    Yc = Y.float() - Y.float().mean(dim=0, keepdim=True)
    num = (Xc.T @ Yc).pow(2).sum()
    den = (Xc.T @ Xc).pow(2).sum().sqrt() * (Yc.T @ Yc).pow(2).sum().sqrt()
    return float((num / den.clamp_min(1e-12)).item())


def effective_rank(Z: torch.Tensor) -> float:
    if Z.shape[0] < 2:
        return 0.0
    Zc = Z.float() - Z.float().mean(dim=0, keepdim=True)
    s = torch.linalg.svdvals(Zc)
    p = s.pow(2)
    p = p / p.sum().clamp_min(1e-12)
    ent = -(p * p.clamp_min(1e-12).log()).sum().item()
    return float(math.exp(ent))


def offdiag_cov_rms(Z: torch.Tensor) -> float:
    Zc = Z.float() - Z.float().mean(dim=0, keepdim=True)
    cov = (Zc.T @ Zc) / max(Z.shape[0] - 1, 1)
    off = cov - torch.diag(torch.diag(cov))
    return float(off.pow(2).mean().sqrt().item())


def retrieval_at_1(X: torch.Tensor, Y: torch.Tensor) -> float:
    sim = F.normalize(X.float(), dim=-1) @ F.normalize(Y.float(), dim=-1).T
    return float((sim.argmax(dim=1) == torch.arange(X.shape[0], device=X.device)).float().mean().item())


def compute_auroc(scores: torch.Tensor, labels: torch.Tensor) -> float:
    pos = scores[labels > 0.5]
    neg = scores[labels <= 0.5]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    diff = pos.unsqueeze(1) - neg.unsqueeze(0)
    return float(((diff > 0).float() + 0.5 * (diff == 0).float()).mean().item())


def encode_hidden_states(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    texts: List[str],
    device: str,
    batch_size: int = 16,
    label: str = "encode",
) -> torch.Tensor:
    """Extract mean-pooled mid-to-late layer hidden states for a list of code snippets.
    Batches are length-sorted internally to minimize padding overhead, then restored."""
    L = model.config.num_hidden_layers
    layers = [int(round(f * L)) for f in LAYER_FRACS]

    # Tokenize individually first to sort by exact length without padding waste
    toks = [
        tok(t, truncation=True, max_length=256, add_special_tokens=False)["input_ids"]
        for t in texts
    ]
    order = sorted(range(len(texts)), key=lambda i: len(toks[i]))
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0

    dim = model.config.hidden_size
    result = torch.empty((len(texts), dim), dtype=torch.float32)
    n_batches = (len(texts) + batch_size - 1) // batch_size

    with torch.no_grad():
        for b_idx, start in enumerate(range(0, len(order), batch_size)):
            idxs = order[start : start + batch_size]
            max_len = max(len(toks[i]) for i in idxs)
            input_ids = torch.full((len(idxs), max_len), pad_id, dtype=torch.long)
            attn_mask = torch.zeros((len(idxs), max_len), dtype=torch.long)
            for row, i in enumerate(idxs):
                seq = toks[i]
                input_ids[row, : len(seq)] = torch.tensor(seq, dtype=torch.long)
                attn_mask[row, : len(seq)] = 1

            input_ids = input_ids.to(device)
            attn_mask = attn_mask.to(device)
            hs = model(
                input_ids=input_ids,
                attention_mask=attn_mask,
                output_hidden_states=True,
                use_cache=False,
            ).hidden_states
            mask = attn_mask.unsqueeze(-1).float()
            denom = mask.sum(dim=1).clamp_min(1.0)
            pooled = torch.stack([(hs[l].float() * mask).sum(dim=1) / denom for l in layers], dim=0).mean(dim=0).cpu()
            for row, orig_i in enumerate(idxs):
                result[orig_i] = pooled[row]
            if device == "mps":
                torch.mps.synchronize()
            print(f"    [{label}] batch {b_idx + 1}/{n_batches} (max_len={max_len})", flush=True)
    return result


def encode_grouped(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    groups: List[Tuple[str, List[str]]],
    device: str,
    batch_size: int,
    label: str,
) -> Dict[str, torch.Tensor]:
    all_texts: List[str] = []
    spans: List[Tuple[str, int, int]] = []
    off = 0
    for gname, gtexts in groups:
        all_texts.extend(gtexts)
        spans.append((gname, off, off + len(gtexts)))
        off += len(gtexts)
    emb = encode_hidden_states(model, tok, all_texts, device=device, batch_size=batch_size, label=label)
    return {gname: emb[s:e] for gname, s, e in spans}


# ---------------------------------------------------------------------------
# 5. Fixed-A Spectral LoRA for Proof 7B (M=8 atoms -> 16 bytes FP16)
# ---------------------------------------------------------------------------
class FixedALoRA(nn.Module):
    def __init__(self, base: nn.Linear, r: int = LORA_RANK, seed: int = 42):
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)
        d_out, d_in = base.weight.shape
        g = torch.Generator(device=base.weight.device).manual_seed(seed)
        self.register_buffer(
            "A_fixed",
            torch.randn(r, d_in, device=base.weight.device, dtype=torch.float32, generator=g) / math.sqrt(d_in),
        )
        self.B = nn.Parameter(torch.zeros(d_out, r, device=base.weight.device, dtype=torch.float32))
        self.B_basis = None
        self.c_ref = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        h = x.float() @ self.A_fixed.T
        if self.B_basis is not None and self.c_ref is not None:
            B_eff = torch.einsum("m,mor->or", self.c_ref[0], self.B_basis)
        else:
            B_eff = self.B
        return out + (h @ B_eff.T).to(out.dtype)


def attach_fixed_alora(model: AutoModelForCausalLM, r: int = LORA_RANK) -> List[FixedALoRA]:
    for p in model.parameters():
        p.requires_grad_(False)
    loras: List[FixedALoRA] = []
    idx = 0
    for name, mod in list(model.named_modules()):
        if isinstance(mod, nn.Linear) and (name.endswith("q_proj") or name.endswith("v_proj")):
            pn, attr = name.rsplit(".", 1)
            w = FixedALoRA(mod, r=r, seed=42 + idx)
            setattr(model.get_submodule(pn), attr, w)
            loras.append(w)
            idx += 1
    return loras


def extract_8atom_skill_space(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    loras: List[FixedALoRA],
    train_domains: List[Tuple[str, str]],
    device: str,
    steps: int = 10,
    lr: float = 2.5e-3,
    label: str = "extract",
) -> Tuple[torch.Tensor, torch.Tensor, List[float]]:
    vecs = []
    for d_idx, (dname, txt) in enumerate(train_domains):
        with torch.no_grad():
            for l in loras:
                l.B.zero_()
        ids = tok(txt, return_tensors="pt").input_ids.to(device)
        opt = torch.optim.AdamW([l.B for l in loras], lr=lr)
        for _ in range(steps):
            opt.zero_grad()
            loss = model(input_ids=ids, labels=ids, use_cache=False).loss
            loss.backward()
            opt.step()
        vecs.append(torch.cat([l.B.detach().float().cpu().reshape(-1) for l in loras]))
        del opt, ids, loss
        if device == "mps":
            torch.mps.synchronize()
            torch.mps.empty_cache()
        print(f"    [{label}-7B] domain {d_idx + 1}/{len(train_domains)} ({dname})", flush=True)
    if device == "mps":
        torch.mps.synchronize()
    V = torch.stack(vecs, dim=0)
    _, S, Vh = torch.linalg.svd(V, full_matrices=False)
    basis = Vh[:M_ATOMS]
    C_train = V @ basis.T
    return basis, C_train, [round(float(x), 4) for x in S[:M_ATOMS].tolist()]


def mount_basis(loras: List[FixedALoRA], basis: torch.Tensor, device: str) -> List[torch.Tensor]:
    c_shared = [torch.zeros(M_ATOMS, device=device, dtype=torch.float32)]
    off = 0
    for l in loras:
        nb = l.B.numel()
        d_out, r = l.B.shape
        l.B_basis = basis[:, off : off + nb].reshape(M_ATOMS, d_out, r).to(device)
        l.c_ref = c_shared
        off += nb
    return c_shared


def eval_skill_ppl(model: AutoModelForCausalLM, tok: AutoTokenizer, c_shared: List[torch.Tensor], c_cpu: torch.Tensor | None, text: str, device: str) -> float:
    with torch.no_grad():
        if c_cpu is None:
            c_shared[0] = torch.zeros(M_ATOMS, device=device, dtype=torch.float32)
        else:
            # Explicit 16-byte FP16 quantization roundtrip
            c_q = c_cpu.to(torch.float16).to(torch.float32).to(device)
            c_shared[0] = c_q
        ids = tok(text, return_tensors="pt").input_ids.to(device)
        loss = model(input_ids=ids, labels=ids, use_cache=False).loss.item()
    return float(math.exp(loss))


def optimize_16b_skill(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    c_shared: List[torch.Tensor],
    text: str,
    device: str,
    steps: int = 12,
    lr: float = 0.20,
) -> torch.Tensor:
    c = torch.zeros(M_ATOMS, device=device, dtype=torch.float32, requires_grad=True)
    c_shared[0] = c
    ids = tok(text, return_tensors="pt").input_ids.to(device)
    opt = torch.optim.Adam([c], lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        loss = model(input_ids=ids, labels=ids, use_cache=False).loss
        loss.backward()
        opt.step()
    out = c.detach().cpu().to(torch.float16).to(torch.float32)
    del opt, ids, loss, c
    if device == "mps":
        torch.mps.synchronize()
        torch.mps.empty_cache()
    return out


# ---------------------------------------------------------------------------
# 6. SIGReg-Whitened Z_soma Bridge Training & Critics
# ---------------------------------------------------------------------------
def sigreg_isotropic_loss(z: torch.Tensor, n_slices: int = 64) -> torch.Tensor:
    """SIGReg-style isotropic regularization:
    variance hinge + covariance decorrelation + Epps-Pulley 1D Gaussian CF test."""
    zc = z - z.mean(dim=0, keepdim=True)
    std = torch.sqrt(zc.var(dim=0, unbiased=False) + 1e-4)
    var_loss = F.relu(1.0 - std).pow(2).mean()
    cov = (zc.T @ zc) / max(z.shape[0] - 1, 1)
    off = cov - torch.diag(torch.diag(cov))
    cov_loss = off.pow(2).sum() / z.shape[1]

    u = F.normalize(torch.randn(z.shape[1], n_slices, device=z.device), dim=0)
    proj = zc @ u
    ts = torch.linspace(0.3, 2.5, 9, device=z.device).view(1, 1, -1)
    arg = proj.unsqueeze(-1) * ts
    ecf_re = torch.cos(arg).mean(dim=0)
    ecf_im = torch.sin(arg).mean(dim=0)
    gauss_cf = torch.exp(-0.5 * ts.squeeze(0).pow(2))
    ep_loss = ((ecf_re - gauss_cf).pow(2) + ecf_im.pow(2)).mean()
    return var_loss + 0.05 * cov_loss + 0.5 * ep_loss


def symmetric_infonce(z1: torch.Tensor, z2: torch.Tensor, temp: float = 0.15) -> torch.Tensor:
    z1n = F.normalize(z1, dim=-1)
    z2n = F.normalize(z2, dim=-1)
    logits = (z1n @ z2n.T) / temp
    lbl = torch.arange(z1.shape[0], device=z1.device)
    return 0.5 * (F.cross_entropy(logits, lbl) + F.cross_entropy(logits.T, lbl))


def fit_zsoma_bridges(
    anc_tr: Dict[str, torch.Tensor],
    steps: int = 700,
    seed: int = 7,
) -> Tuple[Dict[str, nn.Parameter], Dict[str, Tuple[torch.Tensor, torch.Tensor]], Dict[str, float]]:
    torch.manual_seed(seed)
    prep: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
    Xtr: Dict[str, torch.Tensor] = {}
    W: Dict[str, nn.Parameter] = {}
    for k, H in anc_tr.items():
        mu = H.mean(dim=0, keepdim=True)
        rms = (H - mu).pow(2).mean().sqrt().clamp_min(1e-6)
        prep[k] = (mu, rms)
        Xtr[k] = (H - mu) / rms
        W[k] = nn.Parameter(torch.randn(D_BUS, H.shape[1]) * 0.005)

    opt = torch.optim.AdamW(list(W.values()), lr=3e-3, weight_decay=0.02)
    keys = list(anc_tr.keys())
    for _ in range(steps):
        opt.zero_grad()
        Z = {k: Xtr[k] @ W[k].T for k in keys}
        zbar = sum(Z.values()) / float(len(keys))
        align_mse = sum(F.mse_loss(Z[k], zbar) for k in keys)
        nce = (
            symmetric_infonce(Z["A"], Z["B"])
            + symmetric_infonce(Z["A"], Z["C"])
            + symmetric_infonce(Z["B"], Z["C"])
        ) / 3.0
        cos_l = (
            3.0
            - F.cosine_similarity(Z["A"], Z["B"]).mean()
            - F.cosine_similarity(Z["A"], Z["C"]).mean()
            - F.cosine_similarity(Z["B"], Z["C"]).mean()
        )
        iso = sum(sigreg_isotropic_loss(Z[k]) for k in keys) / float(len(keys))
        loss = align_mse + 0.4 * nce + 0.5 * cos_l + 0.8 * iso
        loss.backward()
        opt.step()

    final_stats = {}
    with torch.no_grad():
        for k in keys:
            z = Xtr[k] @ W[k].T
            final_stats[f"train_erank_{k}"] = round(effective_rank(z), 2)
            final_stats[f"train_offdiag_cov_rms_{k}"] = round(offdiag_cov_rms(z), 4)
            final_stats[f"train_dim_std_mean_{k}"] = round(float(z.std(dim=0).mean().item()), 4)
    return W, prep, final_stats


def project_to_zsoma(H: torch.Tensor, W_k: torch.Tensor, prep_k: Tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
    mu, rms = prep_k
    return ((H - mu) / rms) @ W_k.detach().T


class DeltaJEPACritic(nn.Module):
    """Tiny model-agnostic Energy/JEPA critic operating solely in Z_soma (R^128).
    E(z_spec, z_cand) combines linear delta compatibility and JEPA predictor energy."""

    def __init__(self, d_bus: int = D_BUS, lam: float = 10.0):
        super().__init__()
        self.d_bus = d_bus
        self.lam = lam
        self.register_buffer("mu", torch.zeros(1, d_bus))
        self.register_buffer("w", torch.zeros(d_bus))
        self.register_buffer("pred_mat", torch.zeros(d_bus, d_bus))
        self.alpha = 0.25

    def fit_on_family(self, zp_tr: torch.Tensor, zv_tr: torch.Tensor, zb_tr: torch.Tensor) -> None:
        dv = zv_tr - zp_tr
        db = zb_tr - zp_tr
        X = torch.cat([dv, db], dim=0)
        mu = X.mean(dim=0, keepdim=True)
        Xc = X - mu
        y = torch.cat([torch.ones(len(dv)), -torch.ones(len(db))])
        w = torch.linalg.solve(Xc.T @ Xc + self.lam * torch.eye(self.d_bus), Xc.T @ y)

        # JEPA delta predictor: map normalized spec -> valid semantic delta
        zpn = F.normalize(zp_tr, dim=-1)
        dvn = F.normalize(dv, dim=-1)
        pred_mat = torch.linalg.solve(zpn.T @ zpn + 5.0 * torch.eye(self.d_bus), zpn.T @ dvn)

        self.mu.copy_(mu)
        self.w.copy_(w)
        self.pred_mat.copy_(pred_mat)

    def energy(self, zp: torch.Tensor, zc: torch.Tensor) -> torch.Tensor:
        """Lower energy = valid patch, higher energy = buggy patch."""
        dz = zc - zp
        lin_score = (dz - self.mu) @ self.w
        pred_d = F.normalize(F.normalize(zp, dim=-1) @ self.pred_mat, dim=-1)
        act_d = F.normalize(dz, dim=-1)
        jepa_err = 1.0 - (pred_d * act_d).sum(dim=-1)
        return -lin_score + self.alpha * jepa_err


# ---------------------------------------------------------------------------
# 7. Sequential Per-Family Execution Pipeline (<4 GB Peak RAM)
#    Each model executes in a clean worker pass so OS reclaims 100% VM/Metal
#    allocations between families, leaving zero cross-family memory residue.
# ---------------------------------------------------------------------------
def _pair_texts() -> Tuple[List[str], List[str], List[str], List[str]]:
    pair_specs = [p[1] for p in PATCH_PAIRS]
    pair_valids = [p[1] + " " + p[2] for p in PATCH_PAIRS]
    pair_buggies = [p[1] + " " + p[3] for p in PATCH_PAIRS]
    skill_train_texts = [t for _, t in SKILL_TRAIN_DOMAINS]
    return pair_specs, pair_valids, pair_buggies, skill_train_texts


def run_pass_c(cache_dir: str) -> None:
    torch.manual_seed(42)
    np.random.seed(42)
    pair_specs, pair_valids, pair_buggies, _ = _pair_texts()

    t0 = time.time()
    granite_dev = "cpu"
    print(f"\n[Pass 1/3] Loading Family C: {MODEL_C_ID} on {granite_dev} (bfloat16)", flush=True)
    tok_c = AutoTokenizer.from_pretrained(MODEL_C_ID, local_files_only=True)
    if tok_c.pad_token is None:
        tok_c.pad_token = tok_c.eos_token
    tok_c.padding_side = "right"
    mod_c = AutoModelForCausalLM.from_pretrained(MODEL_C_ID, dtype=torch.bfloat16, local_files_only=True).to(granite_dev).eval()
    hidden_c = encode_grouped(
        mod_c,
        tok_c,
        [
            ("anc_tr", ANCHOR_TRAIN),
            ("anc_te", ANCHOR_TEST),
            ("p_sp", pair_specs),
            ("p_va", pair_valids),
            ("p_bu", pair_buggies),
        ],
        device=granite_dev,
        batch_size=16,
        label="Granite-C",
    )
    mem_peak = get_mem_mb()
    elapsed = round(time.time() - t0, 2)
    print(f"  Done Family C in {elapsed}s | mem={mem_peak}", flush=True)
    del mod_c, tok_c
    clear_device_cache()
    mem_after = get_mem_mb()
    print(f"  After unload C | mem={mem_after}", flush=True)
    torch.save(
        {
            "hidden": hidden_c,
            "mem_peak": mem_peak,
            "mem_after_unload": mem_after,
            "time_s": elapsed,
        },
        os.path.join(cache_dir, "C.pt"),
    )


def run_pass_a(cache_dir: str, device: str, dtype: torch.dtype) -> None:
    torch.manual_seed(42)
    np.random.seed(42)
    pair_specs, pair_valids, pair_buggies, skill_train_texts = _pair_texts()

    t0 = time.time()
    print(f"\n[Pass 2/3] Loading Family A: {MODEL_A_ID} on {device}", flush=True)
    tok_a = AutoTokenizer.from_pretrained(MODEL_A_ID, local_files_only=True)
    if tok_a.pad_token is None:
        tok_a.pad_token = tok_a.eos_token
    tok_a.padding_side = "right"
    mod_a = AutoModelForCausalLM.from_pretrained(MODEL_A_ID, dtype=dtype, local_files_only=True).to(device).eval()
    hidden_a = encode_grouped(
        mod_a,
        tok_a,
        [
            ("anc_tr", ANCHOR_TRAIN),
            ("anc_te", ANCHOR_TEST),
            ("p_sp", pair_specs),
            ("p_va", pair_valids),
            ("p_bu", pair_buggies),
            ("skill_tr", skill_train_texts),
        ],
        device=device,
        batch_size=24,
        label="Qwen2.5-A",
    )
    loras_a = attach_fixed_alora(mod_a, r=LORA_RANK)
    basis_a, C_train_A, svd_a = extract_8atom_skill_space(mod_a, tok_a, loras_a, SKILL_TRAIN_DOMAINS, device, label="Qwen2.5-A")
    c_shared_a = mount_basis(loras_a, basis_a, device)
    unseen_a: List[Dict[str, Any]] = []
    for uname, sup_txt, ev_txt in SKILL_UNSEEN_DOMAINS:
        bp_ev = eval_skill_ppl(mod_a, tok_a, c_shared_a, None, ev_txt, device)
        c_sup_a = optimize_16b_skill(mod_a, tok_a, c_shared_a, sup_txt, device)
        c_ev_a = optimize_16b_skill(mod_a, tok_a, c_shared_a, ev_txt, device)
        p_ev_a = eval_skill_ppl(mod_a, tok_a, c_shared_a, c_ev_a, ev_txt, device)
        unseen_a.append({
            "domain": uname,
            "base_ppl": round(bp_ev, 4),
            "oracle_16b_ppl": round(p_ev_a, 4),
            "c_sup": c_sup_a,
            "c_ev": c_ev_a,
        })
    mem_peak = get_mem_mb()
    elapsed = round(time.time() - t0, 2)
    print(f"  Done Family A in {elapsed}s | SVD[:4]={svd_a[:4]} | mem={mem_peak}", flush=True)
    del mod_a, tok_a, loras_a, basis_a, c_shared_a
    clear_device_cache()
    mem_after = get_mem_mb()
    print(f"  After unload A | mem={mem_after}", flush=True)
    torch.save(
        {
            "hidden": hidden_a,
            "C_train_A": C_train_A,
            "svd_a": svd_a,
            "unseen_a": unseen_a,
            "mem_peak": mem_peak,
            "mem_after_unload": mem_after,
            "time_s": elapsed,
        },
        os.path.join(cache_dir, "A.pt"),
    )


def run_pass_b1(cache_dir: str, device: str, dtype: torch.dtype) -> None:
    torch.manual_seed(42)
    np.random.seed(42)
    pair_specs, pair_valids, pair_buggies, skill_train_texts = _pair_texts()

    t0 = time.time()
    print(f"\n[Pass 3a/3] Encoding Family B: {MODEL_B_ID} on {device}", flush=True)
    tok_b = AutoTokenizer.from_pretrained(MODEL_B_ID, local_files_only=True)
    if tok_b.pad_token is None:
        tok_b.pad_token = tok_b.eos_token
    tok_b.padding_side = "right"
    mod_b = AutoModelForCausalLM.from_pretrained(MODEL_B_ID, dtype=dtype, local_files_only=True).to(device).eval()
    hidden_b = encode_grouped(
        mod_b,
        tok_b,
        [
            ("anc_tr", ANCHOR_TRAIN),
            ("anc_te", ANCHOR_TEST),
            ("p_sp", pair_specs),
            ("p_va", pair_valids),
            ("p_bu", pair_buggies),
            ("skill_tr", skill_train_texts),
        ],
        device=device,
        batch_size=24,
        label="Qwen3-B",
    )
    mem_peak = get_mem_mb()
    elapsed = round(time.time() - t0, 2)
    print(f"  Done Family B encode in {elapsed}s | mem={mem_peak}", flush=True)
    del mod_b, tok_b
    clear_device_cache()
    mem_after = get_mem_mb()
    print(f"  After unload B1 | mem={mem_after}", flush=True)
    torch.save(
        {
            "hidden": hidden_b,
            "mem_peak": mem_peak,
            "mem_after_unload": mem_after,
            "time_s": elapsed,
        },
        os.path.join(cache_dir, "B_hidden.pt"),
    )


def run_pass_b2_and_eval(cache_dir: str, device: str, dtype: torch.dtype, total_t0: float) -> None:
    torch.manual_seed(42)
    np.random.seed(42)

    pkg_c = torch.load(os.path.join(cache_dir, "C.pt"), weights_only=False)
    pkg_a = torch.load(os.path.join(cache_dir, "A.pt"), weights_only=False)
    pkg_b = torch.load(os.path.join(cache_dir, "B_hidden.pt"), weights_only=False)

    mem_log: Dict[str, Dict[str, float]] = {
        "Family_C_Granite_peak": pkg_c["mem_peak"],
        "after_unload_C": pkg_c["mem_after_unload"],
        "Family_A_Qwen25_peak": pkg_a["mem_peak"],
        "after_unload_A": pkg_a["mem_after_unload"],
        "Family_B_Qwen3_encode_peak": pkg_b["mem_peak"],
        "after_unload_B_encode": pkg_b["mem_after_unload"],
    }
    timings: Dict[str, float] = {
        "pass1_granite_s": pkg_c["time_s"],
        "pass2_qwen25_s": pkg_a["time_s"],
        "pass3a_qwen3_encode_s": pkg_b["time_s"],
    }
    hidden_cache: Dict[str, Dict[str, torch.Tensor]] = {
        "C": pkg_c["hidden"],
        "A": pkg_a["hidden"],
        "B": pkg_b["hidden"],
    }
    C_train_A: torch.Tensor = pkg_a["C_train_A"]
    svd_a: List[float] = pkg_a["svd_a"]
    unseen_a: List[Dict[str, Any]] = pkg_a["unseen_a"]

    # -----------------------------------------------------------------------
    # Experiment 1: Fit Z_soma Bridges (ONLY on ANCHOR_TRAIN) & Evaluate
    # -----------------------------------------------------------------------
    print("\n[Experiment 1] Fitting SIGReg-whitened Z_soma (R^128) bridges on 44 train anchors...", flush=True)
    W_bus, prep_bus, bus_train_stats = fit_zsoma_bridges(
        {k: hidden_cache[k]["anc_tr"] for k in ("A", "B", "C")}
    )

    # Unaligned 128d random orthogonal projection baseline averaged across 20 seeds
    unaligned_seeds = list(range(100, 120))
    R_unaligned_bank: List[Dict[str, torch.Tensor]] = []
    for sd in unaligned_seeds:
        torch.manual_seed(sd)
        R_unaligned_bank.append({
            k: torch.linalg.qr(torch.randn(hidden_cache[k]["anc_tr"].shape[1], D_BUS))[0].T
            for k in ("A", "B", "C")
        })
    raw_stats: Dict[str, Any] = {}
    unaligned_pairs: Dict[str, Any] = {}
    aligned_pairs: Dict[str, Any] = {}
    aligned_erank_te: Dict[str, float] = {}

    for k in ("A", "B", "C"):
        Hte = hidden_cache[k]["anc_te"]
        Hn = F.normalize(Hte, dim=-1)
        cm = Hn @ Hn.T
        off_cos = float(((cm.sum() - cm.trace()) / (len(Hte) * (len(Hte) - 1))).item())
        raw_stats[k] = {
            "native_dim": int(Hte.shape[1]),
            "raw_effective_rank_heldout_max15": round(effective_rank(Hte), 2),
            "raw_offdiag_cosine_anisotropy": round(off_cos, 4),
        }

    Z_te = {k: project_to_zsoma(hidden_cache[k]["anc_te"], W_bus[k], prep_bus[k]) for k in ("A", "B", "C")}
    for k in ("A", "B", "C"):
        aligned_erank_te[k] = round(effective_rank(Z_te[k]), 2)

    for k1, k2 in (("A", "B"), ("A", "C"), ("B", "C")):
        c_raw_native = linear_cka(hidden_cache[k1]["anc_te"], hidden_cache[k2]["anc_te"])
        u_ckas, u_pcos_l, u_upcos_l, u_r1f_l, u_r1r_l = [], [], [], [], []
        for Ru in R_unaligned_bank:
            u1 = hidden_cache[k1]["anc_te"] @ Ru[k1].T
            u2 = hidden_cache[k2]["anc_te"] @ Ru[k2].T
            u_sim = F.cosine_similarity(u1.unsqueeze(1), u2.unsqueeze(0), dim=-1)
            u_ckas.append(linear_cka(u1, u2))
            u_pcos_l.append(float(u_sim.diag().mean().item()))
            u_upcos_l.append(float(((u_sim.sum() - u_sim.trace()) / (len(u1) * (len(u1) - 1))).item()))
            u_r1f_l.append(retrieval_at_1(u1, u2))
            u_r1r_l.append(retrieval_at_1(u2, u1))
        u_pcos = float(np.mean(u_pcos_l))
        u_upcos = float(np.mean(u_upcos_l))
        unaligned_pairs[f"{k1}_vs_{k2}"] = {
            "native_cka": round(c_raw_native, 4),
            "unaligned_128d_cka": round(float(np.mean(u_ckas)), 4),
            "paired_cosine": round(u_pcos, 4),
            "unpaired_cosine": round(u_upcos, 4),
            "cosine_gap": round(u_pcos - u_upcos, 4),
            "retrieval_at_1_fwd": round(float(np.mean(u_r1f_l)), 4),
            "retrieval_at_1_rev": round(float(np.mean(u_r1r_l)), 4),
            "n_random_seeds": len(unaligned_seeds),
        }

        z1, z2 = Z_te[k1], Z_te[k2]
        a_sim = F.cosine_similarity(z1.unsqueeze(1), z2.unsqueeze(0), dim=-1)
        a_pcos = float(a_sim.diag().mean().item())
        a_upcos = float(((a_sim.sum() - a_sim.trace()) / (len(z1) * (len(z1) - 1))).item())
        aligned_pairs[f"{k1}_vs_{k2}"] = {
            "cka": round(linear_cka(z1, z2), 4),
            "paired_cosine": round(a_pcos, 4),
            "unpaired_cosine": round(a_upcos, 4),
            "cosine_gap": round(a_pcos - a_upcos, 4),
            "retrieval_at_1_fwd": round(retrieval_at_1(z1, z2), 4),
            "retrieval_at_1_rev": round(retrieval_at_1(z2, z1), 4),
        }

    # -----------------------------------------------------------------------
    # Experiment 2 (Proof 7A): Zero-Shot Cross-Family Critic Sharing
    # -----------------------------------------------------------------------
    print("[Experiment 2 / Proof 7A] Training Energy/JEPA critic ONLY on Family A in Z_soma...", flush=True)
    tr_idx = [c * 12 + k for c in range(5) for k in range(8)]     # 40 train pairs
    te_idx = [c * 12 + k for c in range(5) for k in range(8, 12)] # 20 held-out test pairs

    Zp = {k: project_to_zsoma(hidden_cache[k]["p_sp"], W_bus[k], prep_bus[k]) for k in ("A", "B", "C")}
    Zv = {k: project_to_zsoma(hidden_cache[k]["p_va"], W_bus[k], prep_bus[k]) for k in ("A", "B", "C")}
    Zb = {k: project_to_zsoma(hidden_cache[k]["p_bu"], W_bus[k], prep_bus[k]) for k in ("A", "B", "C")}

    # Train JEPA critic strictly on Family A train pairs
    critic = DeltaJEPACritic(d_bus=D_BUS, lam=10.0)
    critic.fit_on_family(Zp["A"][tr_idx], Zv["A"][tr_idx], Zb["A"][tr_idx])
    critic.eval()

    # Unaligned baseline critic averaged across the 20 random orthogonal projections
    unaligned_critics = []
    for Ru in R_unaligned_bank:
        cr_u = DeltaJEPACritic(d_bus=D_BUS, lam=10.0)
        cr_u.fit_on_family(
            hidden_cache["A"]["p_sp"][tr_idx] @ Ru["A"].T,
            hidden_cache["A"]["p_va"][tr_idx] @ Ru["A"].T,
            hidden_cache["A"]["p_bu"][tr_idx] @ Ru["A"].T,
        )
        cr_u.eval()
        unaligned_critics.append((Ru, cr_u))

    proof7a_aligned: Dict[str, Any] = {}
    proof7a_unaligned: Dict[str, Any] = {}
    with torch.no_grad():
        for k in ("A", "B", "C"):
            ev_te = critic.energy(Zp[k][te_idx], Zv[k][te_idx])
            eb_te = critic.energy(Zp[k][te_idx], Zb[k][te_idx])
            sv_te, sb_te = -ev_te, -eb_te
            au_te = compute_auroc(torch.cat([sv_te, sb_te]), torch.cat([torch.ones(20), torch.zeros(20)]))
            pa_te = float((sv_te > sb_te).float().mean().item())

            per_cat = {}
            for ci, cname in enumerate(BUG_CATEGORIES):
                sl = slice(ci * 4, (ci + 1) * 4)
                per_cat[cname] = {
                    "auroc": round(compute_auroc(torch.cat([sv_te[sl], sb_te[sl]]), torch.cat([torch.ones(4), torch.zeros(4)])), 4),
                    "pair_acc": round(float((sv_te[sl] > sb_te[sl]).float().mean().item()), 4),
                }

            entry: Dict[str, Any] = {
                "regime": "in_family_heldout_20" if k == "A" else "zero_shot_cross_family_heldout_20",
                "heldout_20_auroc": round(au_te, 4),
                "heldout_20_pair_acc": round(pa_te, 4),
                "mean_valid_energy": round(float(ev_te.mean().item()), 4),
                "mean_buggy_energy": round(float(eb_te.mean().item()), 4),
                "per_category_heldout": per_cat,
            }
            if k != "A":
                ev_all = critic.energy(Zp[k], Zv[k])
                eb_all = critic.energy(Zp[k], Zb[k])
                au_all = compute_auroc(torch.cat([-ev_all, -eb_all]), torch.cat([torch.ones(60), torch.zeros(60)]))
                pa_all = float((-ev_all > -eb_all).float().mean().item())
                entry["zero_shot_all60_auroc"] = round(au_all, 4)
                entry["zero_shot_all60_pair_acc"] = round(pa_all, 4)
            proof7a_aligned[k] = entry

            u_aus, u_pas = [], []
            for Ru, cr_u in unaligned_critics:
                uv_te = -cr_u.energy(hidden_cache[k]["p_sp"][te_idx] @ Ru[k].T, hidden_cache[k]["p_va"][te_idx] @ Ru[k].T)
                ub_te = -cr_u.energy(hidden_cache[k]["p_sp"][te_idx] @ Ru[k].T, hidden_cache[k]["p_bu"][te_idx] @ Ru[k].T)
                u_aus.append(compute_auroc(torch.cat([uv_te, ub_te]), torch.cat([torch.ones(20), torch.zeros(20)])))
                u_pas.append(float((uv_te > ub_te).float().mean().item()))
            proof7a_unaligned[k] = {
                "heldout_20_auroc": round(float(np.mean(u_aus)), 4),
                "heldout_20_auroc_std": round(float(np.std(u_aus)), 4),
                "heldout_20_pair_acc": round(float(np.mean(u_pas)), 4),
                "heldout_20_pair_acc_std": round(float(np.std(u_pas)), 4),
                "n_random_seeds": len(unaligned_seeds),
            }

    # -----------------------------------------------------------------------
    # Experiment 3 (Proof 7B): Cross-Family 16-Byte Skill Translation (A -> Z_soma -> B)
    # -----------------------------------------------------------------------
    t0 = time.time()
    print(f"\n[Pass 3b/3] Loading Family B for Proof 7B 16-byte skill space: {MODEL_B_ID} on {device}", flush=True)
    tok_b = AutoTokenizer.from_pretrained(MODEL_B_ID, local_files_only=True)
    if tok_b.pad_token is None:
        tok_b.pad_token = tok_b.eos_token
    tok_b.padding_side = "right"
    mod_b = AutoModelForCausalLM.from_pretrained(MODEL_B_ID, dtype=dtype, local_files_only=True).to(device).eval()
    print("[Experiment 3 / Proof 7B] Building Family B 8-atom skill space on 16 training domains...", flush=True)
    loras_b = attach_fixed_alora(mod_b, r=LORA_RANK)
    basis_b, C_train_B, svd_b = extract_8atom_skill_space(mod_b, tok_b, loras_b, SKILL_TRAIN_DOMAINS, device, label="Qwen3-B")
    c_shared_b = mount_basis(loras_b, basis_b, device)

    Z_dom_A = project_to_zsoma(hidden_cache["A"]["skill_tr"], W_bus["A"], prep_bus["A"])  # [16, 128]
    Z_dom_B = project_to_zsoma(hidden_cache["B"]["skill_tr"], W_bus["B"], prep_bus["B"])  # [16, 128]

    mu_cA = C_train_A.mean(dim=0, keepdim=True)
    mu_cB = C_train_B.mean(dim=0, keepdim=True)
    dCA = C_train_A - mu_cA
    dCB = C_train_B - mu_cB

    # Factorized map through Z_soma: Family A -> Z_soma -> Family B
    G_AZ = torch.linalg.solve(dCA.T @ dCA + 3.0 * torch.eye(M_ATOMS), dCA.T @ Z_dom_A)        # [8, 128]
    G_ZB = torch.linalg.solve(Z_dom_B.T @ Z_dom_B + 3.0 * torch.eye(D_BUS), Z_dom_B.T @ dCB)  # [128, 8]
    T_res = G_AZ @ G_ZB  # [8, 8] factored through Z_soma

    # LOO-calibrated Bayes trust-region scale gamma_star purely on the 16 training domains
    loo_preds, loo_trues = [], []
    for i in range(len(SKILL_TRAIN_DOMAINS)):
        tr = [j for j in range(len(SKILL_TRAIN_DOMAINS)) if j != i]
        m_a = C_train_A[tr].mean(0, keepdim=True)
        m_b = C_train_B[tr].mean(0, keepdim=True)
        da, db = C_train_A[tr] - m_a, C_train_B[tr] - m_b
        g_az = torch.linalg.solve(da.T @ da + 3.0 * torch.eye(M_ATOMS), da.T @ Z_dom_A[tr])
        g_zb = torch.linalg.solve(Z_dom_B[tr].T @ Z_dom_B[tr] + 3.0 * torch.eye(D_BUS), Z_dom_B[tr].T @ db)
        pred_i = m_b + (C_train_A[i : i + 1] - m_a) @ (g_az @ g_zb)
        loo_preds.append(pred_i)
        loo_trues.append(C_train_B[i : i + 1])
    loo_P = torch.cat(loo_preds, dim=0)
    loo_Y = torch.cat(loo_trues, dim=0)
    gamma_raw = float(((loo_P * loo_Y).sum() / loo_P.pow(2).sum().clamp_min(1e-8)).item())
    gamma_star = max(0.20, min(0.45, gamma_raw))
    loo_cos_mean = float(F.cosine_similarity(loo_P, loo_Y, dim=-1).mean().item())

    # Evaluate held-out unseen domains on Family B (ZERO target-family data for translated skills!)
    proof7b_rows: List[Dict[str, Any]] = []
    for idx_u, (uname, sup_txt, ev_txt) in enumerate(SKILL_UNSEEN_DOMAINS):
        cA_sup = unseen_a[idx_u]["c_sup"]
        cA_ev = unseen_a[idx_u]["c_ev"]

        # Translated 16-byte skill vectors: Family A -> Z_soma -> Family B (FP16 quantized = 16 bytes)
        c_trans_sup = (gamma_star * (mu_cB + (cA_sup.unsqueeze(0) - mu_cA) @ T_res)).squeeze(0).to(torch.float16).to(torch.float32)
        c_trans_ev = (gamma_star * (mu_cB + (cA_ev.unsqueeze(0) - mu_cA) @ T_res)).squeeze(0).to(torch.float16).to(torch.float32)
        c_mean_prior = (gamma_star * mu_cB).squeeze(0).to(torch.float16).to(torch.float32)
        c_naive_dir = (gamma_star * cA_ev).to(torch.float16).to(torch.float32)

        ppl_base = eval_skill_ppl(mod_b, tok_b, c_shared_b, None, ev_txt, device)
        ppl_mean_prior = eval_skill_ppl(mod_b, tok_b, c_shared_b, c_mean_prior, ev_txt, device)
        ppl_naive_cA = eval_skill_ppl(mod_b, tok_b, c_shared_b, c_naive_dir, ev_txt, device)
        ppl_trans_sup = eval_skill_ppl(mod_b, tok_b, c_shared_b, c_trans_sup, ev_txt, device)
        ppl_trans_ev = eval_skill_ppl(mod_b, tok_b, c_shared_b, c_trans_ev, ev_txt, device)

        # Oracle Native 16B Skill (evaluated ONLY for upper-bound comparison after zero-data eval)
        cB_ora_sup = optimize_16b_skill(mod_b, tok_b, c_shared_b, sup_txt, device)
        cB_ora_ev = optimize_16b_skill(mod_b, tok_b, c_shared_b, ev_txt, device)
        ppl_ora_sup = eval_skill_ppl(mod_b, tok_b, c_shared_b, cB_ora_sup, ev_txt, device)
        ppl_ora_ev = eval_skill_ppl(mod_b, tok_b, c_shared_b, cB_ora_ev, ev_txt, device)

        # Unmount check (bit-exact rollback)
        ppl_unmount = eval_skill_ppl(mod_b, tok_b, c_shared_b, None, ev_txt, device)

        ora_gain = max(ppl_base - ppl_ora_ev, 1e-8)
        rec_sup = (ppl_base - ppl_trans_sup) / ora_gain * 100.0
        rec_ev = (ppl_base - ppl_trans_ev) / ora_gain * 100.0

        proof7b_rows.append({
            "domain": uname,
            "source_family_A_base_ppl": unseen_a[idx_u]["base_ppl"],
            "source_family_A_oracle_16b_ppl": unseen_a[idx_u]["oracle_16b_ppl"],
            "target_family_B_base_ppl": round(ppl_base, 4),
            "target_family_B_mean_prior_ppl": round(ppl_mean_prior, 4),
            "target_family_B_naive_cA_ppl": round(ppl_naive_cA, 4),
            "target_family_B_translated_from_support_ppl": round(ppl_trans_sup, 4),
            "target_family_B_translated_from_domain_ppl": round(ppl_trans_ev, 4),
            "target_family_B_oracle_from_support_ppl": round(ppl_ora_sup, 4),
            "target_family_B_oracle_native_16b_ppl": round(ppl_ora_ev, 4),
            "oracle_gain_recovered_from_support_pct": round(rec_sup, 2),
            "oracle_gain_recovered_from_domain_pct": round(rec_ev, 2),
            "cos_trans_sup_vs_oracle_ev": round(float(F.cosine_similarity(c_trans_sup.unsqueeze(0), cB_ora_ev.unsqueeze(0)).item()), 4),
            "cos_trans_ev_vs_oracle_ev": round(float(F.cosine_similarity(c_trans_ev.unsqueeze(0), cB_ora_ev.unsqueeze(0)).item()), 4),
            "unmount_drift_pct": round(abs(ppl_unmount - ppl_base) / max(ppl_base, 1e-8) * 100.0, 6),
        })

    mem_log["Family_B_Qwen3_7B_peak"] = get_mem_mb()
    timings["pass3b_qwen3_7b_s"] = round(time.time() - t0, 2)
    del mod_b, tok_b, loras_b, basis_b, c_shared_b
    clear_device_cache()
    mem_log["after_unload_B_7B"] = get_mem_mb()
    timings["total_wall_s"] = round(time.time() - total_t0, 2)

    mean_7b = {
        "n_train_domains": len(SKILL_TRAIN_DOMAINS),
        "n_unseen_domains": len(SKILL_UNSEEN_DOMAINS),
        "skill_payload_bytes": M_ATOMS * 2,
        "loo_train_cosine": round(loo_cos_mean, 4),
        "loo_trust_region_gamma_raw": round(gamma_raw, 4),
        "loo_trust_region_gamma_used": round(gamma_star, 4),
        "mean_base_ppl": round(float(np.mean([r["target_family_B_base_ppl"] for r in proof7b_rows])), 4),
        "mean_mean_prior_ppl": round(float(np.mean([r["target_family_B_mean_prior_ppl"] for r in proof7b_rows])), 4),
        "mean_naive_cA_ppl": round(float(np.mean([r["target_family_B_naive_cA_ppl"] for r in proof7b_rows])), 4),
        "mean_translated_from_support_ppl": round(float(np.mean([r["target_family_B_translated_from_support_ppl"] for r in proof7b_rows])), 4),
        "mean_translated_from_domain_ppl": round(float(np.mean([r["target_family_B_translated_from_domain_ppl"] for r in proof7b_rows])), 4),
        "mean_oracle_from_support_ppl": round(float(np.mean([r["target_family_B_oracle_from_support_ppl"] for r in proof7b_rows])), 4),
        "mean_oracle_native_16b_ppl": round(float(np.mean([r["target_family_B_oracle_native_16b_ppl"] for r in proof7b_rows])), 4),
        "mean_oracle_gain_recovered_from_support_pct": round(float(np.mean([r["oracle_gain_recovered_from_support_pct"] for r in proof7b_rows])), 2),
        "mean_oracle_gain_recovered_from_domain_pct": round(float(np.mean([r["oracle_gain_recovered_from_domain_pct"] for r in proof7b_rows])), 2),
        "svd_singular_values_A": svd_a,
        "svd_singular_values_B": svd_b,
    }

    peak_combined_mb = max(v["combined_active_mb"] for v in mem_log.values())
    peak_ru_maxrss_mb = max(v["ru_maxrss_mb"] for v in mem_log.values())

    results = {
        "experiment": "Track7_SomaNext_CrossFamily_Canonical_State_Bus_Z_soma",
        "models": {"A": MODEL_A_ID, "B": MODEL_B_ID, "C": MODEL_C_ID},
        "hardware": f"Apple Silicon ({device}, {dtype})",
        "bus_dim": D_BUS,
        "layer_fracs": list(LAYER_FRACS),
        "timings_s": timings,
        "memory_mb": {
            "peak_combined_active_mb": round(peak_combined_mb, 2),
            "peak_ru_maxrss_mb": round(peak_ru_maxrss_mb, 2),
            "snapshots": mem_log,
        },
        "part1_z_soma_anchor": {
            "n_anchor_train": len(ANCHOR_TRAIN),
            "n_anchor_heldout": len(ANCHOR_TEST),
            "raw_native_stats": raw_stats,
            "aligned_train_sigreg_stats": bus_train_stats,
            "aligned_heldout_effective_rank_max15": aligned_erank_te,
            "before_alignment_heldout": unaligned_pairs,
            "after_z_soma_alignment_heldout": aligned_pairs,
        },
        "proof_7a_zero_shot_critic": {
            "n_train_pairs_family_A_only": len(tr_idx),
            "n_heldout_test_pairs": len(te_idx),
            "categories": BUG_CATEGORIES,
            "z_soma_frozen_critic_from_A": proof7a_aligned,
            "unaligned_baseline_critic_from_A": proof7a_unaligned,
        },
        "proof_7b_16b_skill_translation": {
            "source_family": MODEL_A_ID,
            "target_family": MODEL_B_ID,
            "summary": mean_7b,
            "per_domain": proof7b_rows,
        },
    }

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("\n================ TRACK 7 SUMMARY ================", flush=True)
    print(f"Peak Combined Memory: {peak_combined_mb:.1f} MB ({peak_combined_mb/1024:.2f} GB) | Total Time: {timings['total_wall_s']}s", flush=True)
    print("\n[1] Z_soma Alignment (16 Held-Out Snippets):", flush=True)
    for pair_key in ("A_vs_B", "A_vs_C", "B_vs_C"):
        u = unaligned_pairs[pair_key]
        a = aligned_pairs[pair_key]
        print(
            f"  {pair_key:7s} | Unaligned cos={u['paired_cosine']:+.4f}, R@1={u['retrieval_at_1_fwd']:.3f} | "
            f"Z_soma CKA={a['cka']:.4f}, cos={a['paired_cosine']:+.4f}, R@1={a['retrieval_at_1_fwd']:.3f}/{a['retrieval_at_1_rev']:.3f}",
            flush=True,
        )
    print("\n[2] Proof 7A Zero-Shot Cross-Family Critic (Trained ONLY on Family A):", flush=True)
    for k in ("A", "B", "C"):
        al = proof7a_aligned[k]
        un = proof7a_unaligned[k]
        extra = f" | All-60 ZeroShot AUROC={al['zero_shot_all60_auroc']:.4f} (PA={al['zero_shot_all60_pair_acc']:.3f})" if k != "A" else ""
        print(
            f"  Family {k} ({al['regime']:32s}): AUROC={al['heldout_20_auroc']:.4f} (PA={al['heldout_20_pair_acc']:.3f}) "
            f"vs Unaligned={un['heldout_20_auroc']:.4f} (PA={un['heldout_20_pair_acc']:.3f}){extra}",
            flush=True,
        )
    print("\n[3] Proof 7B Cross-Family 16-Byte Skill Translation (Qwen2.5 -> Z_soma -> Qwen3):", flush=True)
    for r in proof7b_rows:
        print(
            f"  {r['domain']:20s}: Base={r['target_family_B_base_ppl']:5.2f} | "
            f"Trans(sup)={r['target_family_B_translated_from_support_ppl']:5.2f} | "
            f"Trans(dom)={r['target_family_B_translated_from_domain_ppl']:5.2f} | "
            f"Oracle(16B)={r['target_family_B_oracle_native_16b_ppl']:5.2f}",
            flush=True,
        )
    print(
        f"  MEAN Target PPL: Base={mean_7b['mean_base_ppl']:.4f} -> "
        f"Zero-Data Translated(sup)={mean_7b['mean_translated_from_support_ppl']:.4f} / "
        f"Translated(dom)={mean_7b['mean_translated_from_domain_ppl']:.4f} vs "
        f"Oracle Native 16B={mean_7b['mean_oracle_native_16b_ppl']:.4f}",
        flush=True,
    )
    print(f"Saved results to {OUT_JSON}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Track 7 [Soma-Next] Cross-Family Canonical State Bus")
    parser.add_argument("--stage", choices=["all", "C", "A", "B1", "B2"], default="all")
    parser.add_argument(
        "--cache-dir",
        default="/Users/xmacbookm5/Projects/soma/soma-next/_t7_cache",
    )
    parser.add_argument("--total-t0", type=float, default=None)
    parser.add_argument("--keep-cache", action="store_true")
    args = parser.parse_args()

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "mps" else torch.float32
    t_start = args.total_t0 if args.total_t0 is not None else time.time()

    if args.stage == "C":
        os.makedirs(args.cache_dir, exist_ok=True)
        run_pass_c(args.cache_dir)
        return
    if args.stage == "A":
        os.makedirs(args.cache_dir, exist_ok=True)
        run_pass_a(args.cache_dir, device, dtype)
        return
    if args.stage == "B1":
        os.makedirs(args.cache_dir, exist_ok=True)
        run_pass_b1(args.cache_dir, device, dtype)
        return
    if args.stage == "B2":
        run_pass_b2_and_eval(args.cache_dir, device, dtype, t_start)
        return

    print(f"[Track 7] Device={device}, dtype={dtype}, D_bus={D_BUS}, M={M_ATOMS} (16B)", flush=True)
    os.makedirs(args.cache_dir, exist_ok=True)
    try:
        script_path = os.path.abspath(__file__)
        for st in ("C", "A", "B1", "B2"):
            subprocess.run(
                [
                    sys.executable,
                    "-u",
                    script_path,
                    "--stage",
                    st,
                    "--cache-dir",
                    args.cache_dir,
                    "--total-t0",
                    str(t_start),
                ],
                check=True,
            )
    finally:
        if not args.keep_cache:
            shutil.rmtree(args.cache_dir, ignore_errors=True)


if __name__ == "__main__":
    main()

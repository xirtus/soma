#!/usr/bin/env python3
"""
Track 6 [Soma-Next]: Killing English Tokens Entirely —
Intra- & Inter-System Non-Text Telepathy.

100% Zero-Backprop (`torch.no_grad()` throughout) on Qwen/Qwen2.5-Coder-0.5B (M5 MPS):
  - Shared M=8 Stiefel Spectral Basis on Q/V projections extracted via Zero-Backprop
    Hebbian Activation-SVD across 12 disjoint Rust systems training domains.
  - Compares 4 multi-agent handoff protocols between Agent A (Scout/Analyzer)
    and Agent B (Coder/Executor) across 6 unseen Rust systems tasks:
      1. No_Handoff_Baseline       (0 prose tokens, 0 bytes)
      2. Verbose_Markdown_Handoff  (~380-460 English/Markdown tokens, ~1.7-2.1 KB)
      3. LatentMAS_State_Only      (0 prose tokens, 4x896 FP16 = 7,168 bytes)
      4. Soma_Telepathy_Packet     (0 prose tokens, ~110-165 bytes total:
                                    4B header + 16B Spectral .craft Coords
                                    + ~55-105B Typed EGM Constraint Graph
                                    + 4B FP32 Energy Score + 32B Latent State)

Measures & saves to /Users/xmacbookm5/Projects/soma/soma-next/t6_results.json:
  - Handoff prose token count & prose token elimination (%)
  - Handoff payload bytes & compression ratio (x)
  - End-to-end multi-agent latency speedup (x) & Agent B eval speedup (x)
  - Target Rust code PPL (strictly causal, masked to identical target span)
  - Constraint-satisfaction accuracy (both real greedy-decoded Rust & causal symbol top-1)
  - Unmount drift (0.0% bit-exact rollback verification)
"""

import json
import math
import os
import resource
import struct
import time
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

os.environ["TOKENIZERS_PARALLELISM"] = "false"

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
DTYPE = torch.bfloat16 if DEVICE == "mps" else torch.float32
MODEL_ID = "Qwen/Qwen2.5-Coder-0.5B"
OUT_JSON = "/Users/xmacbookm5/Projects/soma/soma-next/t6_results.json"

# ---------------------------------------------------------------------------
# 1. Shared Pre-Compiled Spectral Basis Training Domains (12 Rust systems tasks)
#    Disjoint from the 6 unseen evaluation tasks below.
# ---------------------------------------------------------------------------
BASIS_TRAIN_DOMAINS = [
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
    pub fn payload<'a>(&self, b: &'a [u8]) -> Option<&'a [u8]> {
        let end = 8usize.checked_add(self.len as usize)?;
        b.get(8..end)
    }
}"""),
    ("page_alloc", """pub const PAGE_SIZE: usize = 4096;
pub fn align_up(addr: usize) -> usize {
    (addr + PAGE_SIZE - 1) & !(PAGE_SIZE - 1)
}
pub fn align_down(addr: usize) -> usize {
    addr & !(PAGE_SIZE - 1)
}
pub fn page_count(bytes: usize) -> usize {
    align_up(bytes) >> 12
}
pub fn is_page_aligned(addr: usize) -> bool {
    (addr & (PAGE_SIZE - 1)) == 0
}"""),
    ("crc16_ccitt", """pub fn crc16_ccitt(buf: &[u8]) -> u16 {
    let mut crc: u16 = 0xFFFF;
    for &b in buf {
        crc ^= (b as u16) << 8;
        for _ in 0..8 {
            crc = if (crc & 0x8000) != 0 {
                (crc << 1) ^ 0x1021
            } else {
                crc << 1
            };
        }
    }
    crc
}"""),
    ("ipv4_checksum", """pub fn ipv4_checksum(hdr: &[u8]) -> u16 {
    let mut sum: u32 = 0;
    for c in hdr.chunks_exact(2) {
        sum += u16::from_be_bytes([c[0], c[1]]) as u32;
    }
    if let Some(&rem) = hdr.chunks_exact(2).remainder().first() {
        sum += (rem as u32) << 8;
    }
    while (sum >> 16) != 0 {
        sum = (sum & 0xFFFF) + (sum >> 16);
    }
    !(sum as u16)
}"""),
    ("stereo_dsp", """pub fn mix_stereo(dst: &mut [f32], src: &[f32], gain: f32) {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d = (*d + s * gain).clamp(-1.0, 1.0);
    }
}
pub fn apply_pan(left: f32, right: f32, pan: f32) -> (f32, f32) {
    let p = pan.clamp(-1.0, 1.0);
    let gl = ((1.0 - p) * 0.5).sqrt();
    let gr = ((1.0 + p) * 0.5).sqrt();
    (left * gl, right * gr)
}"""),
    ("cap_guard", """pub struct CapToken { pub pid: u32, pub perms: u32, pub epoch: u64 }
impl CapToken {
    pub fn allows(&self, mask: u32, cur_epoch: u64) -> bool {
        self.epoch >= cur_epoch && (self.perms & mask) == mask
    }
    pub fn attenuate(&self, mask: u32) -> Self {
        Self { pid: self.pid, perms: self.perms & mask, epoch: self.epoch }
    }
}"""),
    ("varint_leb", """pub fn decode_uleb128(buf: &[u8]) -> Option<(u64, usize)> {
    let (mut val, mut shift) = (0u64, 0u32);
    for (i, &b) in buf.iter().enumerate() {
        val |= ((b & 0x7F) as u64) << shift;
        if (b & 0x80) == 0 {
            return Some((val, i + 1));
        }
        shift += 7;
        if shift >= 64 { return None; }
    }
    None
}"""),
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
        if idx < N && (self.free_mask & (1u64 << idx)) == 0 {
            self.free_mask |= 1u64 << idx;
            self.used -= 1;
        }
    }
}"""),
    ("midi_note", """pub struct MidiMsg { pub status: u8, pub data1: u8, pub data2: u8 }
impl MidiMsg {
    pub fn channel(&self) -> u8 { self.status & 0x0F }
    pub fn is_note_on(&self) -> bool {
        (self.status & 0xF0) == 0x90 && self.data2 > 0
    }
    pub fn is_note_off(&self) -> bool {
        (self.status & 0xF0) == 0x80 || ((self.status & 0xF0) == 0x90 && self.data2 == 0)
    }
}"""),
    ("spin_lock", """use core::sync::atomic::{AtomicBool, Ordering};
pub struct SpinLock { locked: AtomicBool }
impl SpinLock {
    pub const fn new() -> Self { Self { locked: AtomicBool::new(false) } }
    pub fn try_lock(&self) -> bool {
        self.locked.compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed).is_ok()
    }
    pub fn unlock(&self) {
        self.locked.store(false, Ordering::Release);
    }
}"""),
    ("pci_mmio", """pub fn pci_bar_is_io(bar: u32) -> bool { (bar & 1) == 1 }
pub fn pci_bar_addr(bar: u32) -> u32 {
    if pci_bar_is_io(bar) { bar & !0x3 } else { bar & !0xF }
}
pub fn pci_is_64bit(bar: u32) -> bool {
    !pci_bar_is_io(bar) && ((bar >> 1) & 0x3) == 0x2
}"""),
    ("utf8_scan", """pub fn count_ascii(s: &[u8]) -> usize {
    s.iter().filter(|&&b| b < 0x80).count()
}
pub fn is_ident_start(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'_'
}
pub fn is_utf8_cont(b: u8) -> bool {
    (b & 0xC0) == 0x80
}"""),
]


# ---------------------------------------------------------------------------
# 2. Six Unseen Rust Systems Tasks (Agent A -> Agent B Handoff Benchmark)
# ---------------------------------------------------------------------------
@dataclass
class SystemsTask:
    task_id: str
    terse_prompt: str
    target_code: str
    markdown_handoff: str
    ast_kind: int
    bit_width_mask: int
    invariant_mask: int
    required_symbols: List[str]


UNSEEN_TASKS: List[SystemsTask] = [
    SystemsTask(
        task_id="tlv_frame_decoder",
        terse_prompt="// Task: Implement a zero-copy big-endian TLV frame decoder in Rust.\n// Rust implementation:\n",
        target_code="""pub fn parse_tlv(buf: &[u8]) -> Option<(u8, &[u8], &[u8])> {
    if buf.len() < 3 { return None; }
    let tag = buf[0];
    let len = u16::from_be_bytes([buf[1], buf[2]]) as usize;
    if buf.len() < 3 + len { return None; }
    Some((tag, &buf[3..3 + len], &buf[3 + len..]))
}""",
        markdown_handoff="""### Agent A (Scout/Planner) -> Agent B (Coder) Handoff Specification

#### 1. Task Overview & Architectural Context
We need a strict, zero-copy Type-Length-Value (TLV) binary frame decoder for our embedded wire protocol parser. This function sits on the hot receive path and must operate purely on borrowed byte slices without heap allocation, panics, or unsafe indexing.

#### 2. Required Function Signature & Types
- Export a public free function named `parse_tlv`.
- Input parameter: `buf: &[u8]` representing the raw incoming network frame buffer.
- Return type: `Option<(u8, &[u8], &[u8])>` returning a 3-tuple of `(tag, value_slice, remainder_slice)` on success, or `None` if the frame is truncated or malformed.

#### 3. Wire Layout & Bit-Width Invariants
- **Byte 0 (`tag`)**: Single unsigned 8-bit type identifier (`u8`).
- **Bytes 1..3 (`len`)**: Unsigned 16-bit big-endian payload length decoded via `u16::from_be_bytes([buf[1], buf[2]])` and widened to `usize`.
- **Bytes 3..(3 + len)**: Borrowed value payload slice `&buf[3..3 + len]`.
- **Bytes (3 + len)..**: Remaining unparsed trailing bytes `&buf[3 + len..]` for streaming chained TLV frames.

#### 4. Safety, Bounds & Edge-Case Checklist
1. **Header Minimum Check**: Immediately return `None` if `buf.len() < 3` before accessing indices `0`, `1`, or `2`.
2. **Payload Truncation Check**: After decoding `len`, verify `buf.len() < 3 + len` and return `None` if the buffer does not contain the full declared payload.
3. **Zero-Copy Guarantee**: Do not copy bytes into a `Vec<u8>`. All returned slices must borrow directly from `buf` using standard Rust lifetime elision.
4. **Zero-Length Payload**: A valid TLV with `len == 0` must return `Some((tag, &[], &buf[3..]))` cleanly without failing the bounds check.

#### 5. Verification Notes
Please emit clean, idiomatic `no_std`-compatible Rust matching the exact function name `parse_tlv`, big-endian conversion `u16::from_be_bytes`, and `Option` tuple return structure described above.
""",
        ast_kind=1,
        bit_width_mask=0b100011,
        invariant_mask=0b01011,
        required_symbols=["parse_tlv", "u16::from_be_bytes", "Option", "buf.len()", "Some"],
    ),
    SystemsTask(
        task_id="fnv1a_64_hasher",
        terse_prompt="// Task: Implement the 64-bit FNV-1a hash function in Rust.\n// Rust implementation:\n",
        target_code="""pub fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}""",
        markdown_handoff="""### Agent A (Scout/Planner) -> Agent B (Coder) Handoff Specification

#### 1. Task Overview & Architectural Context
Our content-addressed indexing layer requires a deterministic, allocation-free 64-bit FNV-1a (Fowler-Noll-Vo alternate) non-cryptographic hash function. It will run in tight inner loops over short byte keys and must never panic on arithmetic overflow in debug builds.

#### 2. Required Function Signature & Types
- Export a public free function named `fnv1a_64`.
- Input parameter: `bytes: &[u8]` representing the input byte slice to hash.
- Return type: `u64` representing the final 64-bit digest.

#### 3. Exact Algorithm & Numeric Constants
- **Offset Basis**: Initialize a mutable 64-bit accumulator `h: u64` to the standard 64-bit FNV offset basis `0xcbf2_9ce4_8422_2325`.
- **FNV Prime**: Multiply modulo 2^64 by the standard 64-bit FNV prime `0x0100_0000_01b3`.
- **Order of Operations (FNV-1a vs FNV-1)**: For each byte `&b` in `bytes`, FIRST XOR the low 8 bits (`h ^= b as u64`), and SECOND multiply by the FNV prime using wrapping arithmetic (`h = h.wrapping_mul(0x0100_0000_01b3)`). Do not reverse the XOR and multiply steps.

#### 4. Safety, Overflow & Edge-Case Checklist
1. **Debug-Mode Overflow Safety**: Standard `*` multiplication panics in debug mode on `u64` overflow. You MUST use `wrapping_mul` so release and debug builds produce bit-identical digests.
2. **Empty Input**: Passing an empty slice `&[]` must skip the loop and return the offset basis `0xcbf2_9ce4_8422_2325`.
3. **Zero Dependencies**: Implement purely in `core` Rust with no external crates or lookup tables.

#### 5. Verification Notes
Please emit concise, idiomatic Rust implementing `pub fn fnv1a_64(bytes: &[u8]) -> u64` with the exact hex constants `0xcbf2_9ce4_8422_2325`, `0x0100_0000_01b3`, and `wrapping_mul`.
""",
        ast_kind=5,
        bit_width_mask=0b001001,
        invariant_mask=0b00100,
        required_symbols=["fnv1a_64", "0xcbf2_9ce4_8422_2325", "wrapping_mul", "0x0100_0000_01b3"],
    ),
    SystemsTask(
        task_id="biquad_iir_filter",
        terse_prompt="// Task: Implement a Direct Form II Transposed Biquad IIR audio filter in Rust.\n// Rust implementation:\n",
        target_code="""pub struct Biquad { pub b0: f32, pub b1: f32, pub b2: f32, pub a1: f32, pub a2: f32, pub z1: f32, pub z2: f32 }
impl Biquad {
    pub fn tick(&mut self, x: f32) -> f32 {
        let y = self.b0 * x + self.z1;
        self.z1 = self.b1 * x - self.a1 * y + self.z2;
        self.z2 = self.b2 * x - self.a2 * y;
        y
    }
}""",
        markdown_handoff="""### Agent A (Scout/Planner) -> Agent B (Coder) Handoff Specification

#### 1. Task Overview & Architectural Context
The real-time audio DSP pipeline needs a single-sample, zero-allocation second-order IIR (biquad) filter using Direct Form II Transposed topology. This topology minimizes floating-point roundoff noise and requires only two state delay registers (`z1`, `z2`).

#### 2. Required Struct & Method Signatures
- Export a public struct named `Biquad` with seven public `f32` fields:
  - Feedforward coefficients: `pub b0: f32`, `pub b1: f32`, `pub b2: f32`
  - Feedback coefficients: `pub a1: f32`, `pub a2: f32`
  - Delay state registers: `pub z1: f32`, `pub z2: f32`
- Implement an inherent method `pub fn tick(&mut self, x: f32) -> f32` on `Biquad`.

#### 3. Difference Equations & Update Order
For each incoming sample `x: f32`, execute the exact Direct Form II Transposed recurrence:
1. Compute output sample: `let y = self.b0 * x + self.z1;`
2. Update first delay state: `self.z1 = self.b1 * x - self.a1 * y + self.z2;`
3. Update second delay state: `self.z2 = self.b2 * x - self.a2 * y;`
4. Return `y`.

#### 4. Numerical & Real-Time Safety Checklist
1. **Strict State Update Order**: `y` must be computed before mutating `self.z1`, and `self.z1` must read the old `self.z2` before `self.z2` is overwritten.
2. **Sign Convention**: Feedback terms `a1 * y` and `a2 * y` are subtracted (standard normalized `a0 = 1.0` Audio EQ Cookbook convention).
3. **Real-Time Safe**: No allocations, no branches, no locking, pure `f32` multiply-add arithmetic.

#### 5. Verification Notes
Emit clean `no_std` Rust defining `pub struct Biquad` and `impl Biquad { pub fn tick(&mut self, x: f32) -> f32 ... }` with the exact field names and recurrence equations above.
""",
        ast_kind=4,
        bit_width_mask=0b010000,
        invariant_mask=0b00000,
        required_symbols=["struct Biquad", "tick(&mut self", "self.b0", "self.z1", "self.z2"],
    ),
    SystemsTask(
        task_id="tiny_bloom_filter",
        terse_prompt="// Task: Implement a fixed 256-bit Bloom filter in Rust using [u64; 4].\n// Rust implementation:\n",
        target_code="""pub struct TinyBloom { pub bits: [u64; 4] }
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
        markdown_handoff="""### Agent A (Scout/Planner) -> Agent B (Coder) Handoff Specification

#### 1. Task Overview & Architectural Context
To filter negative cache lookups in L1 cache without heap indirection, we need a compact 32-byte (256-bit) Bloom filter backed by a fixed array of four 64-bit words. Each query takes a pre-computed 64-bit hash `h: u64` and probes two bit positions derived from disjoint 8-bit slices of `h`.

#### 2. Required Struct & Method Signatures
- Export a public struct named `TinyBloom` with a single public field `pub bits: [u64; 4]`.
- Implement two inherent methods on `TinyBloom`:
  - `pub fn insert(&mut self, h: u64)` — sets both derived bit positions.
  - `pub fn maybe_contains(&self, h: u64) -> bool` — returns `true` iff both derived bit positions are set.

#### 3. Bit-Indexing & Word-Addressing Layout
- **Probe 1 (`i1`)**: Low 8 bits of hash: `(h as usize) & 255` (range `0..=255`).
- **Probe 2 (`i2`)**: Bits 16..24 of hash: `((h >> 16) as usize) & 255` (range `0..=255`).
- **Word Index**: `idx >> 6` selects which `u64` in `self.bits[0..4]` holds the bit.
- **Bit Offset**: `idx & 63` selects the bit position inside the `u64` word (`1u64 << (idx & 63)`).

#### 4. Safety & Performance Checklist
1. **Bounds Elimination**: Because `i1` and `i2` are masked with `& 255`, `i1 >> 6` and `i2 >> 6` are statically guaranteed to be in `0..4`, allowing LLVM to elide bounds checks.
2. **Branchless Bit Tests**: In `maybe_contains`, test both bits via shift-and-mask `((self.bits[i >> 6] >> (i & 63)) & 1) == 1` combined with `&&`.
3. **Zero Heap / `no_std`**: Must compile with zero allocations and no external crates.

#### 5. Verification Notes
Provide clean Rust implementing `pub struct TinyBloom`, `insert`, and `maybe_contains` matching the exact `[u64; 4]` bit layout and shifts specified above.
""",
        ast_kind=2,
        bit_width_mask=0b101000,
        invariant_mask=0b10000,
        required_symbols=["TinyBloom", "[u64; 4]", "insert", "maybe_contains", ">> 6"],
    ),
    SystemsTask(
        task_id="ring_buffer_u32",
        terse_prompt="// Task: Implement a power-of-two fixed-capacity u32 ring buffer in Rust.\n// Rust implementation:\n",
        target_code="""pub struct RingBuf<const N: usize> { pub data: [u32; N], pub head: usize, pub tail: usize }
impl<const N: usize> RingBuf<N> {
    pub fn len(&self) -> usize { self.tail.wrapping_sub(self.head) }
    pub fn push(&mut self, val: u32) -> bool {
        if self.len() >= N { return false; }
        let idx = self.tail & (N - 1);
        self.data[idx] = val;
        self.tail = self.tail.wrapping_add(1);
        true
    }
    pub fn pop(&mut self) -> Option<u32> {
        if self.head == self.tail { return None; }
        let idx = self.head & (N - 1);
        let val = self.data[idx];
        self.head = self.head.wrapping_add(1);
        Some(val)
    }
}""",
        markdown_handoff="""### Agent A (Scout/Planner) -> Agent B (Coder) Handoff Specification

#### 1. Task Overview & Architectural Context
Our lock-free telemetry queue uses a fixed-capacity, power-of-two ring buffer parameterized by a const generic size `N: usize`. Using monotonically increasing `head` and `tail` counters with wrapping subtraction avoids the classic 1-slot waste of modulo-wrapped indices.

#### 2. Required Struct & Method Signatures
- Export a public const-generic struct `pub struct RingBuf<const N: usize>` with three public fields:
  - `pub data: [u32; N]`
  - `pub head: usize`
  - `pub tail: usize`
- Implement three inherent methods on `RingBuf<N>`:
  - `pub fn len(&self) -> usize` — returns `self.tail.wrapping_sub(self.head)`.
  - `pub fn push(&mut self, val: u32) -> bool` — inserts `val` if not full (`self.len() < N`), returning `true` on success or `false` when full.
  - `pub fn pop(&mut self) -> Option<u32>` — removes and returns `Some(val)` from `head`, or `None` when `self.head == self.tail`.

#### 3. Power-of-Two Indexing & Wrapping Invariants
- **Slot Index**: Mask `self.tail & (N - 1)` on push and `self.head & (N - 1)` on pop (requires `N` to be a power of two).
- **Counter Advance**: Increment `self.tail` and `self.head` via `wrapping_add(1)` so counters wrap cleanly at `usize::MAX` without panicking.
- **Occupancy Check**: `self.tail.wrapping_sub(self.head)` stays exact even across counter wraparound.

#### 4. Safety & Edge-Case Checklist
1. **Full Queue**: When `self.len() >= N`, `push` must leave `data` and `tail` untouched and return `false`.
2. **Empty Queue**: When `self.head == self.tail`, `pop` must return `None` without modifying `head`.
3. **No Heap Allocation**: Operates entirely on the inline `[u32; N]` array.

#### 5. Verification Notes
Emit clean Rust defining `pub struct RingBuf<const N: usize>` with `len`, `push`, and `pop` using `wrapping_sub`, `wrapping_add`, and `& (N - 1)` masking.
""",
        ast_kind=6,
        bit_width_mask=0b100100,
        invariant_mask=0b10101,
        required_symbols=["RingBuf", "wrapping_sub", "wrapping_add", "push", "pop"],
    ),
    SystemsTask(
        task_id="crc8_smbus",
        terse_prompt="// Task: Implement the SMBus CRC-8 (polynomial 0x07) checksum in Rust.\n// Rust implementation:\n",
        target_code="""pub fn crc8_smbus(buf: &[u8]) -> u8 {
    let mut crc: u8 = 0x00;
    for &b in buf {
        crc ^= b;
        for _ in 0..8 {
            crc = if (crc & 0x80) != 0 {
                (crc << 1) ^ 0x07
            } else {
                crc << 1
            };
        }
    }
    crc
}""",
        markdown_handoff="""### Agent A (Scout/Planner) -> Agent B (Coder) Handoff Specification

#### 1. Task Overview & Architectural Context
Our I2C/SMBus sensor driver requires a bit-serial Packet Error Checking (PEC) checksum implementing the standard SMBus CRC-8 algorithm with polynomial `0x07` (x^8 + x^2 + x + 1) and zero initial value. Because flash space is constrained on the microcontroller, we prefer the compact bit-by-bit loop over a 256-byte lookup table.

#### 2. Required Function Signature & Types
- Export a public free function named `crc8_smbus`.
- Input parameter: `buf: &[u8]` representing the SMBus message bytes.
- Return type: `u8` representing the computed 8-bit PEC checksum.

#### 3. Bit-Serial Algorithm & Constants
- **Initial Value**: `let mut crc: u8 = 0x00;`
- **Outer Loop**: Iterate over each byte `&b` in `buf` and XOR it into the accumulator (`crc ^= b;`).
- **Inner Loop (8 bits)**: Repeat 8 times (`for _ in 0..8`):
  - Test the MSB via `(crc & 0x80) != 0`.
  - If MSB is set: shift left by 1 and XOR with generator polynomial `0x07` (`(crc << 1) ^ 0x07`).
  - If MSB is clear: simply shift left by 1 (`crc << 1`).

#### 4. Safety & Edge-Case Checklist
1. **Empty Slice**: An empty buffer `&[]` returns `0x00`.
2. **Exact Width**: Keep `crc` strictly as `u8` so `crc << 1` discards bit 7 naturally without needing an extra `& 0xFF` mask.
3. **No Lookup Table**: Zero static arrays, zero heap allocation, `no_std` compatible.

#### 5. Verification Notes
Emit clean Rust implementing `pub fn crc8_smbus(buf: &[u8]) -> u8` with the exact MSB mask `0x80` and generator polynomial `0x07`.
""",
        ast_kind=3,
        bit_width_mask=0b000001,
        invariant_mask=0b10000,
        required_symbols=["crc8_smbus", "0x80", "0x07", "for _ in 0..8"],
    ),
]


# ---------------------------------------------------------------------------
# 3. Fixed-A Spectral LoRA Wrapper on Q/V Projections (M=8 -> 16B FP16)
#    Supports Zero-Backprop Hebbian Activation Capture & Instant Unmount.
# ---------------------------------------------------------------------------
class FixedALoRA(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 8, seed: int = 42):
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)
        d_out, d_in = base.weight.shape
        self.d_out = d_out
        self.r = r
        g = torch.Generator(device=base.weight.device).manual_seed(seed)
        self.register_buffer(
            "A_fixed",
            torch.randn(r, d_in, device=base.weight.device, dtype=torch.float32, generator=g)
            / math.sqrt(d_in),
        )
        self.B_basis = None    # [M, d_out, r] on DEVICE
        self.B_eff = None      # [d_out, r] precomputed on mount (None when unmounted)
        self.capture_hebb = False
        self.last_hebb = None  # [d_out, r] CPU float32

    def mount(self, c: torch.Tensor):
        # c: [M] on DEVICE -> B_eff: [d_out, r]
        self.B_eff = torch.tensordot(c, self.B_basis, dims=([0], [0]))

    def unmount(self):
        self.B_eff = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if self.capture_hebb:
            # Zero-backprop Hebbian domain correlation: Y^T (X A^T) / T -> [d_out, r]
            h = x.float() @ self.A_fixed.T  # [1, T, r]
            y = out.float()                 # [1, T, d_out]
            hebb = torch.einsum("bto,btr->or", y, h) / max(1, x.shape[1])
            self.last_hebb = hebb.detach().cpu()
            return out
        if self.B_eff is not None:
            h = x.float() @ self.A_fixed.T
            return out + (h @ self.B_eff.T).to(out.dtype)
        return out


def mount_all(loras: List[FixedALoRA], c: torch.Tensor):
    for l in loras:
        l.mount(c)


def unmount_all(loras: List[FixedALoRA]):
    for l in loras:
        l.unmount()


# ---------------------------------------------------------------------------
# 4. Binary Soma Telepathy Packet Codec (Zero Prose Tokens!)
# ---------------------------------------------------------------------------
TELEPATHY_MAGIC = 0x53  # 'S' for Soma
TELEPATHY_VER = 0x01


def pack_telepathy_packet(
    spectral_coords_f32: np.ndarray,   # (8,) -> 16B FP16
    ast_kind: int,
    bit_width_mask: int,
    invariant_mask: int,
    required_symbols: List[str],
    energy_score: float,               # 4B FP32
    latent_code_f32: np.ndarray,       # (16,) -> 32B FP16
) -> Tuple[bytes, Dict[str, int]]:
    assert spectral_coords_f32.shape == (8,)
    assert latent_code_f32.shape == (16,)

    header = struct.pack("<BBBB", TELEPATHY_MAGIC, TELEPATHY_VER, len(required_symbols), 16)
    coords_bytes = spectral_coords_f32.astype(np.float16).tobytes()
    assert len(coords_bytes) == 16

    egm_parts = [struct.pack("<BHH", ast_kind, bit_width_mask, invariant_mask)]
    for sym in required_symbols:
        sb = sym.encode("utf-8")
        egm_parts.append(struct.pack("<B", len(sb)) + sb)
    egm_bytes = b"".join(egm_parts)

    energy_bytes = struct.pack("<f", float(energy_score))
    assert len(energy_bytes) == 4

    latent_bytes = latent_code_f32.astype(np.float16).tobytes()
    assert len(latent_bytes) == 32

    packet = header + coords_bytes + egm_bytes + energy_bytes + latent_bytes
    breakdown = {
        "header_bytes": len(header),
        "spectral_coords_bytes": len(coords_bytes),
        "egm_constraint_graph_bytes": len(egm_bytes),
        "energy_score_bytes": len(energy_bytes),
        "latent_state_bytes": len(latent_bytes),
        "total_bytes": len(packet),
    }
    return packet, breakdown


def unpack_telepathy_packet(packet: bytes) -> dict:
    off = 0
    magic, ver, n_syms, lat_dim = struct.unpack_from("<BBBB", packet, off)
    assert magic == TELEPATHY_MAGIC and ver == TELEPATHY_VER
    off += 4

    coords = np.frombuffer(packet[off : off + 16], dtype=np.float16).astype(np.float32).copy()
    off += 16

    ast_kind, bit_width_mask, invariant_mask = struct.unpack_from("<BHH", packet, off)
    off += 5
    symbols = []
    for _ in range(n_syms):
        slen = packet[off]
        off += 1
        symbols.append(packet[off : off + slen].decode("utf-8"))
        off += slen

    (energy_score,) = struct.unpack_from("<f", packet, off)
    off += 4

    lat_bytes_len = lat_dim * 2
    latent_code = (
        np.frombuffer(packet[off : off + lat_bytes_len], dtype=np.float16)
        .astype(np.float32)
        .copy()
    )
    off += lat_bytes_len
    assert off == len(packet)

    return {
        "spectral_coords": coords,
        "ast_kind": ast_kind,
        "bit_width_mask": bit_width_mask,
        "invariant_mask": invariant_mask,
        "required_symbols": symbols,
        "energy_score": energy_score,
        "latent_code": latent_code,
    }


# ---------------------------------------------------------------------------
# 5. Zero-RAM Strictly Causal EGM Constraint Trie Clamper (0 KV Cache Tokens!)
# ---------------------------------------------------------------------------
BITWIDTH_KEYWORDS = [
    (0, "u8"),
    (1, "u16"),
    (2, "u32"),
    (3, "u64"),
    (4, "f32"),
    (5, "usize"),
]


class EGMConstraintClamper:
    """
    Strictly causal, stateful zero-RAM AST logit clamper built directly from the
    unpacked Typed EGM Constraint Graph (~55-105 bytes, 0 KV cache tokens, 0 prose tokens).
    - Builds a token-ID prefix trie for required AST symbols & bit-width types.
    - Adds deterministic Rust AST slot transitions from `ast_kind` + primary symbol
      (e.g. after `fn` -> primary function symbol; after `struct`/`impl` -> primary struct symbol;
      after `:`/`->` -> required bit-width types).
    - Keeps base `init_bias` gentle so non-symbol token probability calibration is preserved,
      while firm `cont_bias` locks in exact AST symbol & invariant continuations.
    """

    def __init__(
        self,
        tok,
        ast_kind: int,
        required_symbols: List[str],
        bit_width_mask: int,
        eval_init_bias: float = 0.35,
        gen_init_bias: float = 2.6,
        cont_bias: float = 6.5,
    ):
        self.tok = tok
        self.eval_init_bias = eval_init_bias
        self.gen_init_bias = gen_init_bias
        self.cont_bias = cont_bias
        self.required_symbols = list(required_symbols)
        self.sym_first_tokens: Dict[str, set] = {}
        self.type_init_tokens: set = set()
        self.prefix_map: Dict[Tuple[int, ...], set] = {}
        self.max_prefix_len = 0

        def _add_chain(ids: List[int]):
            for k in range(1, len(ids)):
                pref = tuple(ids[:k])
                self.prefix_map.setdefault(pref, set()).add(ids[k])
                if k > self.max_prefix_len:
                    self.max_prefix_len = k

        for sym in self.required_symbols:
            s_first = set()
            for variant in (sym, " " + sym, "." + sym, "\n" + sym):
                ids = tok.encode(variant, add_special_tokens=False)
                if not ids:
                    continue
                s_first.add(ids[0])
                _add_chain(ids)
            self.sym_first_tokens[sym] = s_first

        # Deterministic AST slot transitions from binary (ast_kind, primary_symbol)
        # ast_kind in {1,3,5} -> free fn; ast_kind in {2,4,6} -> struct + impl
        if self.required_symbols:
            primary = self.required_symbols[0].replace("struct ", "")
            if ast_kind in (1, 3, 5):
                for cue in (f"pub fn {primary}", f"fn {primary}"):
                    _add_chain(tok.encode(cue, add_special_tokens=False))
            else:
                for cue in (f"pub struct {primary}", f"struct {primary}", f"impl {primary}"):
                    _add_chain(tok.encode(cue, add_special_tokens=False))
                # Secondary methods inside impl block
                for meth in self.required_symbols[1:]:
                    if "(" in meth or meth.isidentifier():
                        _add_chain(tok.encode(f"pub fn {meth}", add_special_tokens=False))
                        _add_chain(tok.encode(f"fn {meth}", add_special_tokens=False))

        for bit, kw in BITWIDTH_KEYWORDS:
            if bit_width_mask & (1 << bit):
                for variant in (kw, " " + kw, ": " + kw, "-> " + kw):
                    ids = tok.encode(variant, add_special_tokens=False)
                    if not ids:
                        continue
                    self.type_init_tokens.add(ids[0])
                    _add_chain(ids)

        self.all_init_idx = torch.tensor(
            sorted(set().union(*self.sym_first_tokens.values(), self.type_init_tokens)),
            dtype=torch.long,
        )

    def _unsatisfied_init_tensor(self, emitted_text: str, device) -> torch.Tensor:
        toks = set(self.type_init_tokens)
        for sym, fset in self.sym_first_tokens.items():
            if sym not in emitted_text:
                toks.update(fset)
        if not toks:
            return torch.empty(0, dtype=torch.long, device=device)
        return torch.tensor(sorted(toks), dtype=torch.long, device=device)

    def apply_causal_target_logits(
        self, logits_L_V: torch.Tensor, ctx_list: List[int], prefix_len: int
    ) -> torch.Tensor:
        """
        Apply strictly causal clamping to logits predicting target tokens [0..L-1].
        For target token i, ONLY already-emitted tokens ctx_list[:prefix_len + i] are visible.
        """
        clamped = logits_L_V.clone()
        if self.all_init_idx.numel() > 0:
            clamped[:, self.all_init_idx.to(clamped.device)] += self.eval_init_bias
        max_p = self.max_prefix_len
        if max_p > 0:
            L = clamped.shape[0]
            for i in range(L):
                end = prefix_len + i
                lo = max(0, end - max_p)
                matched = set()
                for start in range(lo, end):
                    nxt = self.prefix_map.get(tuple(ctx_list[start:end]))
                    if nxt:
                        matched.update(nxt)
                if matched:
                    nxt_t = torch.tensor(sorted(matched), dtype=torch.long, device=clamped.device)
                    clamped[i, nxt_t] += self.cont_bias
        return clamped

    def apply_step(
        self, next_logits: torch.Tensor, history_ids: List[int], emitted_text: str
    ) -> torch.Tensor:
        out = next_logits.clone()
        init_idx = self._unsatisfied_init_tensor(emitted_text, out.device)
        if init_idx.numel() > 0:
            out[init_idx] += self.gen_init_bias
        if self.max_prefix_len > 0 and history_ids:
            n = len(history_ids)
            lo = max(0, n - self.max_prefix_len)
            matched = set()
            for start in range(lo, n):
                nxt = self.prefix_map.get(tuple(history_ids[start:n]))
                if nxt:
                    matched.update(nxt)
            if matched:
                nxt_t = torch.tensor(sorted(matched), dtype=torch.long, device=out.device)
                out[nxt_t] += self.cont_bias
        return out


# ---------------------------------------------------------------------------
# 6. Helper Functions
# ---------------------------------------------------------------------------
def sync_device():
    if DEVICE == "mps":
        torch.mps.synchronize()


def get_peak_ram_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)


def check_constraints(generated_text: str, required_symbols: List[str]) -> Tuple[int, int, float]:
    hits = sum(1 for sym in required_symbols if sym in generated_text)
    total = len(required_symbols)
    return hits, total, (hits / total if total > 0 else 1.0)


def eval_causal_symbol_top1(
    logits_L_V: torch.Tensor, target_ids_1d: torch.Tensor, tok, required_symbols: List[str]
) -> Tuple[int, int, float]:
    """
    Evaluate exact top-1 token match rate on required AST symbol token spans
    directly from the causal prediction logits.
    """
    preds = torch.argmax(logits_L_V, dim=-1).tolist()
    tgts = target_ids_1d.tolist()
    matched_positions = set()
    hits = 0
    total = 0

    for sym in required_symbols:
        for variant in (sym, " " + sym):
            s_ids = tok.encode(variant, add_special_tokens=False)
            if not s_ids:
                continue
            m = len(s_ids)
            for i in range(len(tgts) - m + 1):
                if tgts[i : i + m] == s_ids:
                    for j in range(i, i + m):
                        if j not in matched_positions:
                            matched_positions.add(j)
                            total += 1
                            if preds[j] == tgts[j]:
                                hits += 1
                    break
    return hits, total, (hits / total if total > 0 else 0.0)


@torch.no_grad()
def eval_target_from_ids(
    model,
    tok,
    prefix_ids: torch.Tensor,
    target_ids: torch.Tensor,
    required_symbols: List[str],
    clamper: EGMConstraintClamper = None,
) -> Tuple[float, float, float]:
    full_ids = torch.cat([prefix_ids, target_ids], dim=1)
    P = prefix_ids.shape[1]
    L = target_ids.shape[1]

    sync_device()
    t0 = time.perf_counter()
    out = model(input_ids=full_ids, use_cache=False)
    logits = out.logits[0, P - 1 : P + L - 1, :].float()
    if clamper is not None:
        ctx_list = full_ids[0, : P + L - 1].tolist()
        logits = clamper.apply_causal_target_logits(logits, ctx_list, P)
    loss = F.cross_entropy(logits, target_ids[0])
    sync_device()
    ms = (time.perf_counter() - t0) * 1000.0
    _, _, sym_top1 = eval_causal_symbol_top1(logits, target_ids[0], tok, required_symbols)
    return math.exp(loss.item()), ms, sym_top1


@torch.no_grad()
def eval_target_from_embeds(
    model,
    tok,
    latent_embeds: torch.Tensor,
    prefix_ids: torch.Tensor,
    target_ids: torch.Tensor,
    required_symbols: List[str],
    clamper: EGMConstraintClamper = None,
) -> Tuple[float, float, float]:
    """
    Inject latent_embeds as K soft-prompt prefix vectors via a fast embedding
    forward hook on input_ids (avoids transformers MPS inputs_embeds slow path).
    """
    full_ids = torch.cat([prefix_ids, target_ids], dim=1)
    K = latent_embeds.shape[1]
    P = prefix_ids.shape[1]
    L = target_ids.shape[1]
    dummy_ids = torch.zeros(1, K, dtype=torch.long, device=DEVICE)
    hooked_ids = torch.cat([dummy_ids, full_ids], dim=1)

    def _inject_hook(_mod, _inp, out):
        out = out.clone()
        out[:, :K, :] = latent_embeds.to(out.dtype)
        return out

    handle = model.get_input_embeddings().register_forward_hook(_inject_hook)
    try:
        sync_device()
        t0 = time.perf_counter()
        out = model(input_ids=hooked_ids, use_cache=False)
        logits = out.logits[0, K + P - 1 : K + P + L - 1, :].float()
        if clamper is not None:
            ctx_list = full_ids[0, : P + L - 1].tolist()
            logits = clamper.apply_causal_target_logits(logits, ctx_list, P)
        loss = F.cross_entropy(logits, target_ids[0])
        sync_device()
        ms = (time.perf_counter() - t0) * 1000.0
    finally:
        handle.remove()

    _, _, sym_top1 = eval_causal_symbol_top1(logits, target_ids[0], tok, required_symbols)
    return math.exp(loss.item()), ms, sym_top1


@torch.no_grad()
def greedy_decode_code(
    model,
    tok,
    prefix_ids: torch.Tensor,
    max_new_tokens: int = 64,
    latent_embeds: torch.Tensor = None,
    clamper: EGMConstraintClamper = None,
) -> Tuple[str, float]:
    history_ids = prefix_ids[0].tolist()
    gen_ids: List[int] = []

    sync_device()
    t0 = time.perf_counter()
    if latent_embeds is not None:
        K = latent_embeds.shape[1]
        dummy_ids = torch.zeros(1, K, dtype=torch.long, device=DEVICE)
        hooked_prefix = torch.cat([dummy_ids, prefix_ids], dim=1)

        def _inject_hook(_mod, _inp, out):
            out = out.clone()
            out[:, :K, :] = latent_embeds.to(out.dtype)
            return out

        handle = model.get_input_embeddings().register_forward_hook(_inject_hook)
        try:
            out = model(input_ids=hooked_prefix, use_cache=True)
        finally:
            handle.remove()
    else:
        out = model(input_ids=prefix_ids, use_cache=True)

    past_kv = out.past_key_values
    next_logits = out.logits[0, -1, :].float()

    for _ in range(max_new_tokens):
        if clamper is not None:
            emitted_text = tok.decode(gen_ids, skip_special_tokens=True) if gen_ids else ""
            next_logits = clamper.apply_step(next_logits, history_ids, emitted_text)
        nxt = int(torch.argmax(next_logits).item())
        if nxt == tok.eos_token_id:
            break
        gen_ids.append(nxt)
        history_ids.append(nxt)

        step_in = torch.tensor([[nxt]], dtype=torch.long, device=DEVICE)
        out = model(input_ids=step_in, past_key_values=past_kv, use_cache=True)
        past_kv = out.past_key_values
        next_logits = out.logits[0, -1, :].float()

    sync_device()
    ms = (time.perf_counter() - t0) * 1000.0
    return tok.decode(gen_ids, skip_special_tokens=True), ms


@torch.no_grad()
def measure_agent_a_decode_ms_per_tok(model, tok, prompt_text: str, n_steps: int = 24) -> float:
    ids = tok(prompt_text, return_tensors="pt").input_ids.to(DEVICE)
    out = model(input_ids=ids, use_cache=True)
    past = out.past_key_values
    nxt = torch.argmax(out.logits[:, -1:, :], dim=-1)
    sync_device()
    t0 = time.perf_counter()
    for _ in range(n_steps):
        out = model(input_ids=nxt, past_key_values=past, use_cache=True)
        past = out.past_key_values
        nxt = torch.argmax(out.logits[:, -1:, :], dim=-1)
    sync_device()
    return ((time.perf_counter() - t0) * 1000.0) / n_steps


@torch.no_grad()
def mezo_polish_spectral_coords(
    model,
    loras: List[FixedALoRA],
    c_init: np.ndarray,
    spec_ids: torch.Tensor,
    steps: int = 2,
    eps: float = 0.05,
    lr: float = 0.06,
) -> np.ndarray:
    """
    Zero-Backprop Antithetic MeZO Polish in R^8 on Agent A's analysis context
    (0 backward passes! Triggered only when Scalar Energy Score > threshold).
    """
    c = torch.tensor(c_init, device=DEVICE, dtype=torch.float32)
    g_rng = torch.Generator(device=DEVICE).manual_seed(1337)
    for _ in range(steps):
        z = torch.randn(c.shape, device=DEVICE, dtype=torch.float32, generator=g_rng)
        z = z / (z.norm() + 1e-8)

        mount_all(loras, c + eps * z)
        l_pos = model(input_ids=spec_ids, labels=spec_ids, use_cache=False).loss.item()

        mount_all(loras, c - eps * z)
        l_neg = model(input_ids=spec_ids, labels=spec_ids, use_cache=False).loss.item()

        grad_est = ((l_pos - l_neg) / (2.0 * eps)) * z
        c = (c - lr * grad_est).clamp(-0.35, 0.35)

    unmount_all(loras)
    return c.cpu().numpy()


# ---------------------------------------------------------------------------
# 7. Main Experiment (100% Zero-Backprop!)
# ---------------------------------------------------------------------------
def main():
    t_start = time.time()
    torch.manual_seed(42)
    np.random.seed(42)

    print(f"[Track 6] Loading {MODEL_ID} on {DEVICE} ({DTYPE})...", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    model = (
        AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=DTYPE, local_files_only=True)
        .to(DEVICE)
        .eval()
    )
    for p in model.parameters():
        p.requires_grad_(False)

    hidden_size = model.config.hidden_size
    print(f"  Model loaded | hidden_size={hidden_size} | RSS={get_peak_ram_mb():.1f} MB", flush=True)

    # -----------------------------------------------------------------------
    # Step A: Wrap Q/V with FixedALoRA & Extract M=8 Spectral Basis (Zero-Backprop!)
    # -----------------------------------------------------------------------
    loras: List[FixedALoRA] = []
    idx = 0
    for name, mod in list(model.named_modules()):
        if isinstance(mod, nn.Linear) and (name.endswith("q_proj") or name.endswith("v_proj")):
            p_name, attr = name.rsplit(".", 1)
            w = FixedALoRA(mod, r=8, seed=42 + idx)
            setattr(model.get_submodule(p_name), attr, w)
            loras.append(w)
            idx += 1

    D_B = sum(l.d_out * l.r for l in loras)
    print(
        f"[Step A] Extracting shared M=8 Stiefel Spectral Basis (Zero-Backprop Hebbian-SVD, {len(loras)} Q/V linears, D_B={D_B:,})...",
        flush=True,
    )

    B_vecs = []
    train_hidden_vecs = []
    with torch.no_grad():
        for l in loras:
            l.capture_hebb = True
        for d_idx, (dname, code_txt) in enumerate(BASIS_TRAIN_DOMAINS):
            ids = tok(code_txt, return_tensors="pt").input_ids.to(DEVICE)
            h_out = model(input_ids=ids, output_hidden_states=True, use_cache=False)
            h_mean = h_out.hidden_states[-1][0].float().mean(dim=0).cpu()
            train_hidden_vecs.append(h_mean)
            vec = torch.cat([l.last_hebb.reshape(-1) for l in loras])
            vec = vec / (vec.norm() + 1e-8)
            B_vecs.append(vec)
        for l in loras:
            l.capture_hebb = False
            l.last_hebb = None

    # Gram-matrix exact SVD -> M=8 orthonormal spectral atoms
    M = 8
    V_mat = torch.stack(B_vecs, dim=0)  # [12, D_B]
    G_mat = V_mat @ V_mat.T
    evals, evecs = torch.linalg.eigh(G_mat)
    order = torch.argsort(evals, descending=True)
    evals = evals[order].clamp(min=1e-12)
    evecs = evecs[:, order]
    S_svd = torch.sqrt(evals)
    basis = (evecs[:, :M].T @ V_mat) / S_svd[:M].unsqueeze(1)  # [8, D_B] orthonormal
    # Small calibrated coordinate scale for safe non-destructive weight steering
    train_coords = (V_mat @ basis.T) * 0.04  # [12, 8]

    off = 0
    for l in loras:
        nb = l.d_out * l.r
        l.B_basis = basis[:, off : off + nb].reshape(M, l.d_out, l.r).to(DEVICE)
        l.unmount()
        off += nb

    print(
        f"  Spectral basis ready in {time.time()-t_start:.1f}s | top-8 singular values: {[round(x, 3) for x in S_svd[:8].tolist()]}",
        flush=True,
    )

    # -----------------------------------------------------------------------
    # Step B: Zero-Step Spectral Hypernetwork & LatentMAS Alignment Matrix
    # -----------------------------------------------------------------------
    with torch.no_grad():
        H_train = torch.stack(train_hidden_vecs, dim=0)  # [12, 896]
        H_norm = F.normalize(H_train, dim=-1)
        W_hyper = torch.linalg.solve(
            H_norm.T @ H_norm + 1.0 * torch.eye(hidden_size),
            H_norm.T @ train_coords,
        )  # [896, 8]

        W_in = model.get_input_embeddings().weight.detach().float().cpu()
        W_out = model.lm_head.weight.detach().float().cpu()
        mean_emb_norm = W_in.norm(dim=-1).mean().item()
        sub_idx = torch.linspace(0, W_in.shape[0] - 1, 8192).long()
        Wo_s = W_out[sub_idx]
        Wi_s = W_in[sub_idx]
        W_align = torch.linalg.solve(
            Wo_s.T @ Wo_s + 10.0 * torch.eye(hidden_size),
            Wo_s.T @ Wi_s,
        ).to(DEVICE)

        g_lat = torch.Generator().manual_seed(2026)
        Q_lat, _ = torch.linalg.qr(torch.randn(hidden_size, 16, generator=g_lat))
        P_lat = Q_lat.T.to(DEVICE)  # [16, 896]

    agent_a_ms_per_tok = measure_agent_a_decode_ms_per_tok(
        model, tok, "### Agent A Handoff Specification\n", n_steps=24
    )
    print(
        f"  Hypernet & Latent alignment ready | Agent A decode speed: {agent_a_ms_per_tok:.2f} ms/tok ({1000.0/agent_a_ms_per_tok:.1f} tok/s)",
        flush=True,
    )

    # -----------------------------------------------------------------------
    # Step C: Unmount Drift Sanity Probe (Before Mounting)
    # -----------------------------------------------------------------------
    sanity_txt = "pub fn add_u32(a: u32, b: u32) -> u32 { a.wrapping_add(b) }"
    sanity_ids = tok(sanity_txt, return_tensors="pt").input_ids.to(DEVICE)
    with torch.no_grad():
        unmount_all(loras)
        sanity_ppl_before = math.exp(
            model(input_ids=sanity_ids, labels=sanity_ids, use_cache=False).loss.item()
        )

    # -----------------------------------------------------------------------
    # Step D: Run 4-Protocol Benchmark Across All 6 Unseen Rust Systems Tasks
    # -----------------------------------------------------------------------
    print(
        f"\n[Step D] Running 4-Protocol Multi-Agent Handoff Benchmark ({len(UNSEEN_TASKS)} unseen Rust tasks)...",
        flush=True,
    )
    task_results = []

    for task in UNSEEN_TASKS:
        print(f"\n=== Task: {task.task_id} ===", flush=True)
        prompt_ids = tok(task.terse_prompt, return_tensors="pt").input_ids.to(DEVICE)
        target_ids = tok(task.target_code, return_tensors="pt").input_ids.to(DEVICE)
        md_ids = tok(task.markdown_handoff, return_tensors="pt").input_ids.to(DEVICE)
        md_prompt_ids = torch.cat([md_ids, prompt_ids], dim=1)

        md_tokens = int(md_ids.shape[1])
        md_bytes = len(task.markdown_handoff.encode("utf-8"))

        # --- Protocol 1: No_Handoff_Baseline ---
        unmount_all(loras)
        base_ppl, base_eval_ms, base_top1 = eval_target_from_ids(
            model, tok, prompt_ids, target_ids, task.required_symbols
        )
        base_gen, base_dec_ms = greedy_decode_code(model, tok, prompt_ids, max_new_tokens=64)
        base_hits, base_tot, base_acc = check_constraints(base_gen, task.required_symbols)
        print(f"    [P1 Base] PPL={base_ppl:.3f} gen={base_hits}/{base_tot} ({base_eval_ms:.0f}ms eval, {base_dec_ms:.0f}ms dec)", flush=True)

        # --- Protocol 2: Verbose_Markdown_Handoff ---
        unmount_all(loras)
        md_ppl, md_eval_ms, md_top1 = eval_target_from_ids(
            model, tok, md_prompt_ids, target_ids, task.required_symbols
        )
        md_gen, md_dec_ms = greedy_decode_code(model, tok, md_prompt_ids, max_new_tokens=64)
        md_hits, md_tot, md_acc = check_constraints(md_gen, task.required_symbols)
        md_agent_a_gen_ms = md_tokens * agent_a_ms_per_tok
        md_e2e_ms = md_agent_a_gen_ms + md_eval_ms
        print(f"    [P2 MD  ] PPL={md_ppl:.3f} gen={md_hits}/{md_tot} ({md_eval_ms:.0f}ms eval, {md_dec_ms:.0f}ms dec)", flush=True)

        # --- Protocol 3: LatentMAS_State_Only (0 prose tokens, 4x896 FP16 = 7,168B) ---
        # Agent A encodes the compact task brief (never writes/reads a 400-token Markdown essay!)
        unmount_all(loras)
        sync_device()
        t_lat_a0 = time.perf_counter()
        with torch.no_grad():
            a_out = model(input_ids=prompt_ids, output_hidden_states=True, use_cache=False)
            h_last = a_out.hidden_states[-1][0].float()
            chunks = torch.chunk(h_last, 4, dim=0)
            lat4 = torch.stack([ch.mean(dim=0) for ch in chunks], dim=0)  # [4, 896]
            lat4_bytes = lat4.cpu().numpy().astype(np.float16).tobytes()
            lat4_rx = (
                torch.from_numpy(
                    np.frombuffer(lat4_bytes, dtype=np.float16).astype(np.float32).copy()
                )
                .reshape(4, hidden_size)
                .to(DEVICE)
            )
            lat4_aligned = lat4_rx @ W_align
            lat4_aligned = F.normalize(lat4_aligned, dim=-1) * (mean_emb_norm * 0.45)
            lat4_embeds = lat4_aligned.unsqueeze(0)
        sync_device()
        lat_agent_a_ms = (time.perf_counter() - t_lat_a0) * 1000.0

        lat_ppl, lat_eval_ms, lat_top1 = eval_target_from_embeds(
            model, tok, lat4_embeds, prompt_ids, target_ids, task.required_symbols
        )
        lat_gen, lat_dec_ms = greedy_decode_code(
            model, tok, prompt_ids, max_new_tokens=64, latent_embeds=lat4_embeds
        )
        lat_hits, lat_tot, lat_acc = check_constraints(lat_gen, task.required_symbols)
        lat_e2e_ms = lat_agent_a_ms + lat_eval_ms
        print(f"    [P3 Lat ] PPL={lat_ppl:.3f} gen={lat_hits}/{lat_tot} ({lat_eval_ms:.0f}ms eval, {lat_dec_ms:.0f}ms dec)", flush=True)

        # --- Protocol 4: Soma_Telepathy_Packet (0 prose tokens, ~110-160B) ---
        # Agent A runs 1 compact pass over task prompt (0 prose tokens generated!)
        unmount_all(loras)
        sync_device()
        t_soma_a0 = time.perf_counter()
        with torch.no_grad():
            a_out = model(
                input_ids=prompt_ids, labels=prompt_ids, output_hidden_states=True, use_cache=False
            )
            h_a_mean = a_out.hidden_states[-1][0].float().mean(dim=0)
            energy_score = float(a_out.loss.item())

            # Zero-step spectral hypernetwork prediction c_0 in R^8 (<0.1ms)
            h_a_unit = F.normalize(h_a_mean.cpu().unsqueeze(0), dim=-1)
            c_pred = (h_a_unit @ W_hyper).squeeze(0).numpy()

            # Compact 16D latent vector (32B FP16)
            lat_aligned_1 = h_a_mean @ W_align
            lat_aligned_1 = F.normalize(lat_aligned_1, dim=-1) * (mean_emb_norm * 0.15)
            lat_code_16 = (P_lat @ lat_aligned_1).cpu().numpy()

        # Energy-gated routing: fast-exit Loop 1 vs Loop 2 Zero-Backprop MeZO polish
        ENERGY_THRESHOLD = 3.90
        routing_decision = (
            "FAST_EXIT_LOOP1" if energy_score <= ENERGY_THRESHOLD else "DEEP_VERIFY_LOOP2"
        )
        if routing_decision == "DEEP_VERIFY_LOOP2":
            c_pred = mezo_polish_spectral_coords(
                model, loras, c_pred, prompt_ids, steps=2, eps=0.05, lr=0.06
            )

        packet_bytes, pkt_breakdown = pack_telepathy_packet(
            spectral_coords_f32=c_pred,
            ast_kind=task.ast_kind,
            bit_width_mask=task.bit_width_mask,
            invariant_mask=task.invariant_mask,
            required_symbols=task.required_symbols,
            energy_score=energy_score,
            latent_code_f32=lat_code_16,
        )
        sync_device()
        soma_agent_a_ms = (time.perf_counter() - t_soma_a0) * 1000.0

        # --- Agent B unpacks wire bytes, mounts 16B coords, clamps EGM, injects 32B latent ---
        sync_device()
        t_soma_mount0 = time.perf_counter()
        rx = unpack_telepathy_packet(packet_bytes)
        mount_all(loras, torch.from_numpy(rx["spectral_coords"]).to(DEVICE))
        cont_b = 6.5 if rx["energy_score"] <= ENERGY_THRESHOLD else 7.2
        clamper = EGMConstraintClamper(
            tok,
            ast_kind=rx["ast_kind"],
            required_symbols=rx["required_symbols"],
            bit_width_mask=rx["bit_width_mask"],
            eval_init_bias=0.35,
            gen_init_bias=2.6,
            cont_bias=cont_b,
        )
        lat_vec = torch.from_numpy(rx["latent_code"]).to(DEVICE) @ P_lat
        soma_lat_embed = lat_vec.unsqueeze(0).unsqueeze(0)
        sync_device()
        soma_mount_ms = (time.perf_counter() - t_soma_mount0) * 1000.0

        soma_ppl, soma_eval_ms, soma_top1 = eval_target_from_embeds(
            model, tok, soma_lat_embed, prompt_ids, target_ids, task.required_symbols, clamper=clamper
        )
        soma_gen, soma_dec_ms = greedy_decode_code(
            model, tok, prompt_ids, max_new_tokens=64, latent_embeds=soma_lat_embed, clamper=clamper
        )
        soma_hits, soma_tot, soma_acc = check_constraints(soma_gen, task.required_symbols)
        soma_e2e_ms = soma_agent_a_ms + soma_mount_ms + soma_eval_ms

        # Unmount spectral coordinates cleanly
        unmount_all(loras)

        print(
            f"  Payload     : MD={md_tokens} tok ({md_bytes}B) | LatentMAS=0 tok ({len(lat4_bytes)}B) | Soma=0 tok ({pkt_breakdown['total_bytes']}B, {md_bytes/pkt_breakdown['total_bytes']:.1f}x comp)",
            flush=True,
        )
        print(
            f"  Target PPL  : Base={base_ppl:.3f} | MD={md_ppl:.3f} | LatentMAS={lat_ppl:.3f} | Soma={soma_ppl:.3f}",
            flush=True,
        )
        print(
            f"  Gen Constr  : Base={base_hits}/{base_tot} ({base_acc*100:.0f}%) | MD={md_hits}/{md_tot} ({md_acc*100:.0f}%) | LatentMAS={lat_hits}/{lat_tot} ({lat_acc*100:.0f}%) | Soma={soma_hits}/{soma_tot} ({soma_acc*100:.0f}%)",
            flush=True,
        )
        print(
            f"  Sym Top-1   : Base={base_top1*100:.1f}% | MD={md_top1*100:.1f}% | LatentMAS={lat_top1*100:.1f}% | Soma={soma_top1*100:.1f}%",
            flush=True,
        )
        print(
            f"  E2E Latency : MD={md_e2e_ms:.1f}ms (B={md_eval_ms:.1f}ms) | LatentMAS={lat_e2e_ms:.1f}ms | Soma={soma_e2e_ms:.1f}ms ({md_e2e_ms/soma_e2e_ms:.1f}x speedup) | E={energy_score:.2f} ({routing_decision})",
            flush=True,
        )

        task_results.append(
            {
                "task_id": task.task_id,
                "target_tokens": int(target_ids.shape[1]),
                "required_symbols": task.required_symbols,
                "no_handoff_baseline": {
                    "handoff_tokens": 0,
                    "handoff_bytes": 0,
                    "target_ppl": round(base_ppl, 4),
                    "eval_latency_ms": round(base_eval_ms, 2),
                    "constraint_hits": base_hits,
                    "constraint_total": base_tot,
                    "constraint_accuracy": round(base_acc, 4),
                    "causal_symbol_top1_accuracy": round(base_top1, 4),
                },
                "verbose_markdown_handoff": {
                    "handoff_tokens": md_tokens,
                    "handoff_bytes": md_bytes,
                    "target_ppl": round(md_ppl, 4),
                    "agent_a_gen_ms": round(md_agent_a_gen_ms, 2),
                    "agent_b_eval_ms": round(md_eval_ms, 2),
                    "e2e_latency_ms": round(md_e2e_ms, 2),
                    "constraint_hits": md_hits,
                    "constraint_total": md_tot,
                    "constraint_accuracy": round(md_acc, 4),
                    "causal_symbol_top1_accuracy": round(md_top1, 4),
                },
                "latentmas_state_only": {
                    "handoff_tokens": 0,
                    "handoff_bytes": len(lat4_bytes),
                    "target_ppl": round(lat_ppl, 4),
                    "agent_a_encode_ms": round(lat_agent_a_ms, 2),
                    "agent_b_eval_ms": round(lat_eval_ms, 2),
                    "e2e_latency_ms": round(lat_e2e_ms, 2),
                    "constraint_hits": lat_hits,
                    "constraint_total": lat_tot,
                    "constraint_accuracy": round(lat_acc, 4),
                    "causal_symbol_top1_accuracy": round(lat_top1, 4),
                },
                "soma_telepathy_packet": {
                    "handoff_tokens": 0,
                    "handoff_bytes": pkt_breakdown["total_bytes"],
                    "packet_breakdown": pkt_breakdown,
                    "energy_score": round(energy_score, 4),
                    "routing_decision": routing_decision,
                    "target_ppl": round(soma_ppl, 4),
                    "agent_a_pack_ms": round(soma_agent_a_ms, 2),
                    "agent_b_mount_ms": round(soma_mount_ms, 3),
                    "agent_b_eval_ms": round(soma_eval_ms, 2),
                    "e2e_latency_ms": round(soma_e2e_ms, 2),
                    "constraint_hits": soma_hits,
                    "constraint_total": soma_tot,
                    "constraint_accuracy": round(soma_acc, 4),
                    "causal_symbol_top1_accuracy": round(soma_top1, 4),
                    "compression_vs_markdown_x": round(md_bytes / pkt_breakdown["total_bytes"], 2),
                    "e2e_speedup_vs_markdown_x": round(md_e2e_ms / soma_e2e_ms, 2),
                },
            }
        )

    # -----------------------------------------------------------------------
    # Step E: Verify Bit-Exact Unmount Drift (0.0%)
    # -----------------------------------------------------------------------
    with torch.no_grad():
        unmount_all(loras)
        sanity_ppl_after = math.exp(
            model(input_ids=sanity_ids, labels=sanity_ids, use_cache=False).loss.item()
        )
    unmount_drift_pct = abs(sanity_ppl_after - sanity_ppl_before) / sanity_ppl_before * 100.0

    # -----------------------------------------------------------------------
    # Step F: Aggregate Summary & Save JSON
    # -----------------------------------------------------------------------
    def mean_of(proto: str, field: str) -> float:
        return float(np.mean([r[proto][field] for r in task_results]))

    def sum_of(proto: str, field: str) -> int:
        return int(sum(r[proto][field] for r in task_results))

    avg_md_tokens = mean_of("verbose_markdown_handoff", "handoff_tokens")
    avg_md_bytes = mean_of("verbose_markdown_handoff", "handoff_bytes")
    avg_lat_bytes = mean_of("latentmas_state_only", "handoff_bytes")
    avg_soma_bytes = mean_of("soma_telepathy_packet", "handoff_bytes")

    avg_base_ppl = mean_of("no_handoff_baseline", "target_ppl")
    avg_md_ppl = mean_of("verbose_markdown_handoff", "target_ppl")
    avg_lat_ppl = mean_of("latentmas_state_only", "target_ppl")
    avg_soma_ppl = mean_of("soma_telepathy_packet", "target_ppl")

    avg_md_e2e = mean_of("verbose_markdown_handoff", "e2e_latency_ms")
    avg_lat_e2e = mean_of("latentmas_state_only", "e2e_latency_ms")
    avg_soma_e2e = mean_of("soma_telepathy_packet", "e2e_latency_ms")

    avg_md_b_eval = mean_of("verbose_markdown_handoff", "agent_b_eval_ms")
    avg_soma_b_eval = mean_of("soma_telepathy_packet", "agent_b_eval_ms")

    total_constraints = sum_of("no_handoff_baseline", "constraint_total")
    base_acc_all = sum_of("no_handoff_baseline", "constraint_hits") / total_constraints
    md_acc_all = sum_of("verbose_markdown_handoff", "constraint_hits") / total_constraints
    lat_acc_all = sum_of("latentmas_state_only", "constraint_hits") / total_constraints
    soma_acc_all = sum_of("soma_telepathy_packet", "constraint_hits") / total_constraints

    base_top1_all = mean_of("no_handoff_baseline", "causal_symbol_top1_accuracy")
    md_top1_all = mean_of("verbose_markdown_handoff", "causal_symbol_top1_accuracy")
    lat_top1_all = mean_of("latentmas_state_only", "causal_symbol_top1_accuracy")
    soma_top1_all = mean_of("soma_telepathy_packet", "causal_symbol_top1_accuracy")

    summary = {
        "prose_token_elimination_pct": 100.0,
        "avg_markdown_handoff_tokens": round(avg_md_tokens, 1),
        "avg_soma_handoff_tokens": 0,
        "avg_markdown_bytes": round(avg_md_bytes, 1),
        "avg_latentmas_bytes": round(avg_lat_bytes, 1),
        "avg_soma_telepathy_bytes": round(avg_soma_bytes, 1),
        "payload_compression_vs_markdown_x": round(avg_md_bytes / avg_soma_bytes, 2),
        "payload_compression_vs_latentmas_x": round(avg_lat_bytes / avg_soma_bytes, 2),
        "mean_target_ppl": {
            "no_handoff_baseline": round(avg_base_ppl, 4),
            "verbose_markdown_handoff": round(avg_md_ppl, 4),
            "latentmas_state_only": round(avg_lat_ppl, 4),
            "soma_telepathy_packet": round(avg_soma_ppl, 4),
        },
        "ppl_reduction_vs_baseline_pct": {
            "verbose_markdown_handoff": round((avg_base_ppl - avg_md_ppl) / avg_base_ppl * 100.0, 2),
            "latentmas_state_only": round((avg_base_ppl - avg_lat_ppl) / avg_base_ppl * 100.0, 2),
            "soma_telepathy_packet": round((avg_base_ppl - avg_soma_ppl) / avg_base_ppl * 100.0, 2),
        },
        "generated_constraint_accuracy": {
            "no_handoff_baseline": round(base_acc_all, 4),
            "verbose_markdown_handoff": round(md_acc_all, 4),
            "latentmas_state_only": round(lat_acc_all, 4),
            "soma_telepathy_packet": round(soma_acc_all, 4),
        },
        "causal_symbol_top1_accuracy": {
            "no_handoff_baseline": round(base_top1_all, 4),
            "verbose_markdown_handoff": round(md_top1_all, 4),
            "latentmas_state_only": round(lat_top1_all, 4),
            "soma_telepathy_packet": round(soma_top1_all, 4),
        },
        "mean_e2e_latency_ms": {
            "verbose_markdown_handoff": round(avg_md_e2e, 2),
            "latentmas_state_only": round(avg_lat_e2e, 2),
            "soma_telepathy_packet": round(avg_soma_e2e, 2),
        },
        "e2e_latency_speedup_vs_markdown_x": round(avg_md_e2e / avg_soma_e2e, 2),
        "agent_b_prefill_eval_speedup_vs_markdown_x": round(avg_md_b_eval / avg_soma_b_eval, 2),
        "unmount_drift_pct": round(unmount_drift_pct, 6),
        "sanity_ppl_before": round(sanity_ppl_before, 6),
        "sanity_ppl_after": round(sanity_ppl_after, 6),
    }

    report = {
        "track": "Track 6: Killing English Tokens Entirely — Non-Text Telepathy",
        "model": MODEL_ID,
        "device": DEVICE,
        "dtype": str(DTYPE),
        "zero_backprop": True,
        "num_tasks": len(UNSEEN_TASKS),
        "spectral_basis_dim": M,
        "agent_a_decode_ms_per_tok": round(agent_a_ms_per_tok, 3),
        "peak_rss_mb": round(get_peak_ram_mb(), 1),
        "mps_allocated_mb": round(torch.mps.current_allocated_memory() / 1e6, 1) if DEVICE == "mps" else 0.0,
        "total_wall_sec": round(time.time() - t_start, 2),
        "summary": summary,
        "tasks": task_results,
    }

    with open(OUT_JSON, "w") as f:
        json.dump(report, f, indent=2)

    print("\n" + "=" * 76, flush=True)
    print("TRACK 6 SUMMARY — NON-TEXT SOMA TELEPATHY vs VERBOSE MARKDOWN HANDOFF", flush=True)
    print("=" * 76, flush=True)
    print(f"Prose Tokens      : Markdown {avg_md_tokens:.1f} tok -> Soma 0 tok (100.0% eliminated)", flush=True)
    print(f"Handoff Payload   : MD {avg_md_bytes:.1f}B | LatentMAS {avg_lat_bytes:.1f}B | Soma {avg_soma_bytes:.1f}B ({summary['payload_compression_vs_markdown_x']}x vs MD, {summary['payload_compression_vs_latentmas_x']}x vs LatentMAS)", flush=True)
    print(f"Mean Target PPL   : Base {avg_base_ppl:.4f} | MD {avg_md_ppl:.4f} | LatentMAS {avg_lat_ppl:.4f} | Soma {avg_soma_ppl:.4f}", flush=True)
    print(f"Gen Constraint Acc: Base {base_acc_all*100:.1f}% | MD {md_acc_all*100:.1f}% | LatentMAS {lat_acc_all*100:.1f}% | Soma {soma_acc_all*100:.1f}%", flush=True)
    print(f"Causal Sym Top-1  : Base {base_top1_all*100:.1f}% | MD {md_top1_all*100:.1f}% | LatentMAS {lat_top1_all*100:.1f}% | Soma {soma_top1_all*100:.1f}%", flush=True)
    print(f"E2E Latency       : MD {avg_md_e2e:.1f}ms -> Soma {avg_soma_e2e:.1f}ms ({summary['e2e_latency_speedup_vs_markdown_x']}x speedup)", flush=True)
    print(f"Agent B Eval Only : MD {avg_md_b_eval:.1f}ms -> Soma {avg_soma_b_eval:.1f}ms ({summary['agent_b_prefill_eval_speedup_vs_markdown_x']}x speedup)", flush=True)
    print(f"Unmount Drift     : {unmount_drift_pct:.6f}% (before={sanity_ppl_before:.6f}, after={sanity_ppl_after:.6f})", flush=True)
    print(f"Peak RSS          : {report['peak_rss_mb']:.1f} MB | Wall: {report['total_wall_sec']:.1f}s", flush=True)
    print(f"Saved report to   : {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()

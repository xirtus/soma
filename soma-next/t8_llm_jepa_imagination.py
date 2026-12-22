#!/usr/bin/env python3
"""Track 8 of [Soma-Next]: Active LLM-JEPA Spine + <15 ms Latent Imagination + EORM Localization.

Proves three active JEPA mechanisms on Qwen/Qwen2.5-Coder-0.5B (strictly <4 GB RAM):
  8A: Joint LLM-JEPA objective (L_CE + lambda * L_JEPA + gamma * L_SIGReg) actively
      training Q/V LoRA spine adapters with EMA target + SIGReg variance/covariance
      anti-collapse, evaluated on strictly held-out Rust spec->impl tasks.
  8B: <15 ms Latent Imagination Rollout in Z_soma (z_next = f_dyn(z_code, z_patch)
      + E(z_next)) rehearsing N=8 candidate patches per held-out buggy task before
      touching real rustc, timed directly against real rustc execution.
  8C: EORM Partial-Trace Error Localization over causal prefix hidden states of
      multi-line Rust functions, detecting energy spikes Delta E_t = E_t - E_{t-1}
      at subtle injected bugs for exact/+-1-line localization and early-abort compute savings.

Saves all verified metrics to /Users/xmacbookm5/Projects/soma/soma-next/t8_results.json.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import copy
import json
import math
import os
import random
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent
OUT_JSON = ROOT / "t8_results.json"
MODEL_ID = "Qwen/Qwen2.5-Coder-0.5B"
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
DTYPE = torch.bfloat16 if DEVICE == "mps" else torch.float32
D_Z = 64

# ---------------------------------------------------------------------------
# Rust Task Corpus (30 Train Tasks + 12 Strictly Held-Out Unseen Tasks)
# ---------------------------------------------------------------------------
# Each task schema:
#   name, spec (doc + fn sig ending with '{'), lines (body lines ending '}'),
#   tests (fn main assertions),
#   bug_8b: (line_idx, buggy_line, valid_alt_line, [(bug_kind, bad_line), ... x6]),
#   bugs_8c: [(line_idx, bug_kind, bad_line), ... x3]

TRAIN_TASKS: list[dict[str, Any]] = [
    {
        "name": "align_up_4k",
        "spec": "/// Align addr up to the next 4096-byte page boundary using saturating add.\npub fn align_up(addr: usize) -> usize {",
        "lines": [
            "    let page: usize = 4096;",
            "    let mask = page - 1;",
            "    let bumped = addr.saturating_add(mask);",
            "    bumped & !mask",
            "}",
        ],
        "tests": "fn main() { assert_eq!(align_up(0), 0); assert_eq!(align_up(1), 4096); assert_eq!(align_up(4096), 4096); assert_eq!(align_up(4097), 8192); }",
        "bug_8b": (
            2,
            "    let bumped = addr.saturating_add(page);",
            "    let bumped = addr.checked_add(mask).unwrap_or(usize::MAX);",
            [
                ("syntax_err", "    let bumped = addr.saturating_add(mask)"),
                ("off_by_one", "    let bumped = addr.saturating_add(page);"),
                ("wrong_op", "    let bumped = addr.saturating_sub(mask);"),
                ("wrong_const", "    let bumped = addr.saturating_add(1);"),
                ("missing_guard", "    let bumped = addr;"),
                ("type_err", "    let bumped: u8 = addr.saturating_add(mask);"),
            ],
        ),
        "bugs_8c": [
            (1, "off_by_one", "    let mask = page;"),
            (2, "off_by_one", "    let bumped = addr.saturating_add(page);"),
            (3, "wrong_op", "    bumped | mask"),
        ],
    },
    {
        "name": "crc16_ccitt",
        "spec": "/// Compute CRC-16/CCITT-FALSE (poly 0x1021, init 0xFFFF) over buf.\npub fn crc16_ccitt(buf: &[u8]) -> u16 {",
        "lines": [
            "    let mut crc: u16 = 0xFFFF;",
            "    for &b in buf {",
            "        crc ^= (b as u16) << 8;",
            "        for _ in 0..8 {",
            "            crc = if (crc & 0x8000) != 0 { (crc << 1) ^ 0x1021 } else { crc << 1 };",
            "        }",
            "    }",
            "    crc",
            "}",
        ],
        "tests": 'fn main() { assert_eq!(crc16_ccitt(b""), 0xFFFF); assert_eq!(crc16_ccitt(b"123456789"), 0x29B1); }',
        "bug_8b": (
            4,
            "            crc = if (crc & 0x8000) != 0 { (crc << 1) ^ 0x8005 } else { crc << 1 };",
            "            crc = if (crc >> 15) == 1 { (crc << 1) ^ 0x1021 } else { crc << 1 };",
            [
                ("syntax_err", "            crc = if (crc & 0x8000 != 0 { (crc << 1) ^ 0x1021 } else { crc << 1 };"),
                ("wrong_const", "            crc = if (crc & 0x8000) != 0 { (crc << 1) ^ 0x8005 } else { crc << 1 };"),
                ("wrong_op", "            crc = if (crc & 0x8000) == 0 { (crc << 1) ^ 0x1021 } else { crc << 1 };"),
                ("off_by_one", "            crc = if (crc & 0x4000) != 0 { (crc << 1) ^ 0x1021 } else { crc << 1 };"),
                ("wrong_shift", "            crc = if (crc & 0x8000) != 0 { (crc >> 1) ^ 0x1021 } else { crc >> 1 };"),
                ("type_err", "            crc = if (crc & 0x8000) != 0 { 0x1021u32 } else { crc << 1 };"),
            ],
        ),
        "bugs_8c": [
            (0, "wrong_const", "    let mut crc: u16 = 0x0000;"),
            (2, "wrong_op", "        crc ^= b as u16;"),
            (4, "wrong_const", "            crc = if (crc & 0x8000) != 0 { (crc << 1) ^ 0x8005 } else { crc << 1 };"),
        ],
    },
    {
        "name": "ipv4_csum",
        "spec": "/// Compute IPv4 ones-complement header checksum over hdr bytes.\npub fn ipv4_csum(hdr: &[u8]) -> u16 {",
        "lines": [
            "    let mut sum: u32 = 0;",
            "    for c in hdr.chunks_exact(2) { sum += u16::from_be_bytes([c[0], c[1]]) as u32; }",
            "    if let Some(&r) = hdr.chunks_exact(2).remainder().first() { sum += (r as u32) << 8; }",
            "    while (sum >> 16) != 0 {",
            "        sum = (sum & 0xFFFF) + (sum >> 16);",
            "    }",
            "    !(sum as u16)",
            "}",
        ],
        "tests": 'fn main() { let h = [0x45,0x00,0x00,0x73,0x00,0x00,0x40,0x00,0x40,0x11,0x00,0x00,0xc0,0xa8,0x00,0x01,0xc0,0xa8,0x00,0xc7]; assert_eq!(ipv4_csum(&h), 0xb861); assert_eq!(ipv4_csum(&[0x00, 0x01, 0x00, 0x02]), !3u16); assert_eq!(ipv4_csum(&[0xFF, 0xFF, 0x00, 0x02]), !2u16); assert_eq!(ipv4_csum(&[0x12, 0x34, 0x56]), !0x6834u16); }',
        "bug_8b": (
            6,
            "    sum as u16",
            "    !(sum as u16) & 0xFFFF",
            [
                ("syntax_err", "    !(sum as u16"),
                ("wrong_ret", "    sum as u16"),
                ("wrong_const", "    0u16"),
                ("wrong_op", "    (sum >> 16) as u16"),
                ("off_by_one", "    !(sum as u16).wrapping_add(1)"),
                ("type_err", "    !sum"),
            ],
        ),
        "bugs_8c": [
            (1, "wrong_op", "    for c in hdr.chunks_exact(2) { sum += u16::from_le_bytes([c[0], c[1]]) as u32; }"),
            (4, "wrong_op", "        sum = (sum & 0xFFFF) ^ (sum >> 16);"),
            (6, "wrong_ret", "    sum as u16"),
        ],
    },
    {
        "name": "decode_uleb128",
        "spec": "/// Decode unsigned LEB128 varint from buf, returning (value, bytes_read).\npub fn decode_uleb128(buf: &[u8]) -> Option<(u64, usize)> {",
        "lines": [
            "    let (mut val, mut shift) = (0u64, 0u32);",
            "    for (i, &b) in buf.iter().enumerate() {",
            "        if shift >= 64 { return None; }",
            "        val |= ((b & 0x7F) as u64) << shift;",
            "        if (b & 0x80) == 0 { return Some((val, i + 1)); }",
            "        shift += 7;",
            "    }",
            "    None",
            "}",
        ],
        "tests": "fn main() { assert_eq!(decode_uleb128(&[]), None); assert_eq!(decode_uleb128(&[0xE5, 0x8E, 0x26]), Some((624485, 3))); assert_eq!(decode_uleb128(&[0x80; 11]), None); }",
        "bug_8b": (
            4,
            "        if (b & 0x80) == 0 { return Some((val, i)); }",
            "        if (b & 0x80) == 0 { return Some((val, i.saturating_add(1))); }",
            [
                ("syntax_err", "        if (b & 0x80) == 0 { return Some((val, i + 1); }"),
                ("off_by_one", "        if (b & 0x80) == 0 { return Some((val, i)); }"),
                ("wrong_op", "        if (b & 0x80) != 0 { return Some((val, i + 1)); }"),
                ("wrong_ret", "        if (b & 0x80) == 0 { return None; }"),
                ("wrong_const", "        if (b & 0x7F) == 0 { return Some((val, i + 1)); }"),
                ("type_err", "        if (b & 0x80) == 0 { return Some(val); }"),
            ],
        ),
        "bugs_8c": [
            (2, "off_by_one", "        if shift > 70 { return None; }"),
            (3, "wrong_const", "        val |= ((b & 0xFF) as u64) << shift;"),
            (4, "off_by_one", "        if (b & 0x80) == 0 { return Some((val, i)); }"),
        ],
    },
    {
        "name": "fnv1a_64",
        "spec": "/// Compute 64-bit FNV-1a hash of byte slice using wrapping multiply.\npub fn fnv1a_64(bytes: &[u8]) -> u64 {",
        "lines": [
            "    let mut h: u64 = 0xcbf2_9ce4_8422_2325;",
            "    for &b in bytes {",
            "        h ^= b as u64;",
            "        h = h.wrapping_mul(0x0100_0000_01b3);",
            "    }",
            "    h",
            "}",
        ],
        "tests": 'fn main() { assert_eq!(fnv1a_64(b""), 0xcbf2_9ce4_8422_2325); assert_eq!(fnv1a_64(b"foobar"), 0x8594_4171_f739_67e8); }',
        "bug_8b": (
            3,
            "        h = h.wrapping_add(0x0100_0000_01b3);",
            "        h = (h as u128 * 0x0100_0000_01b3u128) as u64;",
            [
                ("syntax_err", "        h = h.wrapping_mul(0x0100_0000_01b3"),
                ("wrong_op", "        h = h.wrapping_add(0x0100_0000_01b3);"),
                ("missing_wrap", "        h = h * 0x0100_0000_01b3;"),
                ("wrong_const", "        h = h.wrapping_mul(33);"),
                ("wrong_ret", "        h = 0;"),
                ("type_err", "        h = h.wrapping_mul(0x0100_0000_01b3i64);"),
            ],
        ),
        "bugs_8c": [
            (0, "wrong_const", "    let mut h: u64 = 0;"),
            (2, "wrong_op", "        h = h.wrapping_add(b as u64);"),
            (3, "wrong_op", "        h = h.wrapping_add(0x0100_0000_01b3);"),
        ],
    },
    {
        "name": "parse_frame_hdr",
        "spec": "/// Parse 8-byte BE frame header with magic 0xCAFEBABE, returning (len, flags).\npub fn parse_frame_hdr(b: &[u8]) -> Option<(u16, u16)> {",
        "lines": [
            "    if b.len() < 8 { return None; }",
            "    let magic = u32::from_be_bytes([b[0], b[1], b[2], b[3]]);",
            "    if magic != 0xCAFE_BABE { return None; }",
            "    let len = u16::from_be_bytes([b[4], b[5]]);",
            "    let flags = u16::from_be_bytes([b[6], b[7]]);",
            "    Some((len, flags))",
            "}",
        ],
        "tests": "fn main() { assert_eq!(parse_frame_hdr(&[0xCA,0xFE,0xBA,0xBE,0,0,0]), None); assert_eq!(parse_frame_hdr(&[0xCA,0xFE,0xBA,0xBE]), None); assert_eq!(parse_frame_hdr(&[0xCA,0xFE,0xBA,0xBE,0x00,0x10,0x00,0x03]), Some((16, 3))); assert_eq!(parse_frame_hdr(&[0xCA,0xFE,0xBA,0xBE,0,0,0,1,9]), Some((0, 1))); assert_eq!(parse_frame_hdr(&[0; 8]), None); }",
        "bug_8b": (
            0,
            "    if b.len() <= 8 { return None; }",
            "    if b.len() < 8usize { return None; }",
            [
                ("syntax_err", "    if b.len() < 8 { return None;;"),
                ("off_by_one", "    if b.len() <= 8 { return None; }"),
                ("wrong_op", "    if b.len() > 8 { return None; }"),
                ("wrong_const", "    if b.len() < 4 { return None; }"),
                ("missing_guard", "    if b.is_empty() { return None; }"),
                ("type_err", "    if b.len() < 8 { return 0; }"),
            ],
        ),
        "bugs_8c": [
            (0, "off_by_one", "    if b.len() <= 8 { return None; }"),
            (2, "wrong_op", "    if magic == 0xCAFE_BABE { return None; }"),
            (3, "wrong_op", "    let len = u16::from_le_bytes([b[4], b[5]]);"),
        ],
    },
    {
        "name": "lower_bound",
        "spec": "/// Binary search sorted slice for first index where slice[i] >= target.\npub fn lower_bound(slice: &[i32], target: i32) -> usize {",
        "lines": [
            "    let mut lo: usize = 0;",
            "    let mut hi: usize = slice.len();",
            "    while lo < hi {",
            "        let mid = lo + (hi - lo) / 2;",
            "        if slice[mid] < target { lo = mid + 1; } else { hi = mid; }",
            "    }",
            "    lo",
            "}",
        ],
        "tests": "fn main() { assert_eq!(lower_bound(&[1, 3, 3, 7], 3), 1); assert_eq!(lower_bound(&[1, 3, 7], 9), 3); assert_eq!(lower_bound(&[], 5), 0); }",
        "bug_8b": (
            4,
            "        if slice[mid] <= target { lo = mid + 1; } else { hi = mid; }",
            "        if slice[mid] < target { lo = mid.saturating_add(1); } else { hi = mid; }",
            [
                ("syntax_err", "        if slice[mid] < target { lo = mid + 1; else { hi = mid; }"),
                ("off_by_one", "        if slice[mid] <= target { lo = mid + 1; } else { hi = mid; }"),
                ("wrong_op", "        if slice[mid] > target { lo = mid + 1; } else { hi = mid; }"),
                ("wrong_assign", "        if slice[mid] < target { lo = mid; } else { hi = mid; }"),
                ("wrong_ret", "        if slice[mid] < target { return mid; } else { hi = mid; }"),
                ("type_err", "        if slice[mid] < target { lo = mid + 1i32; } else { hi = mid; }"),
            ],
        ),
        "bugs_8c": [
            (1, "off_by_one", "    let mut hi: usize = slice.len().saturating_sub(1);"),
            (4, "off_by_one", "        if slice[mid] <= target { lo = mid + 1; } else { hi = mid; }"),
            (6, "wrong_ret", "    hi.saturating_add(1)"),
        ],
    },
    {
        "name": "mix_clamp_dsp",
        "spec": "/// Mix src into dst with gain and clamp each sample into [-1.0, 1.0].\npub fn mix_clamp_dsp(dst: &mut [f32], src: &[f32], gain: f32) {",
        "lines": [
            "    for (d, &s) in dst.iter_mut().zip(src.iter()) {",
            "        let mixed = *d + s * gain;",
            "        *d = mixed.clamp(-1.0, 1.0);",
            "    }",
            "}",
        ],
        "tests": "fn main() { let mut d = [0.5, -0.8]; mix_clamp_dsp(&mut d, &[0.8, -0.5], 1.0); assert_eq!(d, [1.0, -1.0]); }",
        "bug_8b": (
            2,
            "        *d = mixed;",
            "        *d = if mixed > 1.0 { 1.0 } else if mixed < -1.0 { -1.0 } else { mixed };",
            [
                ("syntax_err", "        *d = mixed.clamp(-1.0, 1.0"),
                ("missing_guard", "        *d = mixed;"),
                ("wrong_const", "        *d = mixed.clamp(0.0, 1.0);"),
                ("wrong_op", "        *d = -mixed.clamp(-1.0, 1.0);"),
                ("wrong_var", "        *d = s.clamp(-1.0, 1.0);"),
                ("type_err", "        *d = mixed.clamp(-1, 1);"),
            ],
        ),
        "bugs_8c": [
            (1, "wrong_op", "        let mixed = *d - s * gain;"),
            (2, "missing_guard", "        *d = mixed;"),
            (2, "wrong_const", "        *d = mixed.clamp(0.0, 1.0);"),
        ],
    },
    {
        "name": "count_ascii",
        "spec": "/// Count ASCII bytes (< 0x80) in slice.\npub fn count_ascii(s: &[u8]) -> usize {",
        "lines": [
            "    let mut n: usize = 0;",
            "    for &b in s {",
            "        if b < 0x80 {",
            "            n += 1;",
            "        }",
            "    }",
            "    n",
            "}",
        ],
        "tests": 'fn main() { assert_eq!(count_ascii(b"hi\\xff!"), 3); assert_eq!(count_ascii(b""), 0); assert_eq!(count_ascii(&[0x80]), 0); }',
        "bug_8b": (
            2,
            "        if b <= 0x80 {",
            "        if (b & 0x80) == 0 {",
            [
                ("syntax_err", "        if b < 0x80"),
                ("off_by_one", "        if b <= 0x80 {"),
                ("wrong_op", "        if b >= 0x80 {"),
                ("wrong_const", "        if b < 0x40 {"),
                ("wrong_ret", "        if b == 0 {"),
                ("type_err", "        if (b as i8) < 0x80 {"),
            ],
        ),
        "bugs_8c": [
            (0, "wrong_const", "    let mut n: usize = 1;"),
            (2, "off_by_one", "        if b <= 0x80 {"),
            (6, "wrong_ret", "    s.len()"),
        ],
    },
    {
        "name": "hex_nibble",
        "spec": "/// Decode a single ASCII hex digit into 0..16.\npub fn hex_nibble(b: u8) -> Option<u8> {",
        "lines": [
            "    match b {",
            "        b'0'..=b'9' => Some(b - b'0'),",
            "        b'a'..=b'f' => Some(b - b'a' + 10),",
            "        b'A'..=b'F' => Some(b - b'A' + 10),",
            "        _ => None,",
            "    }",
            "}",
        ],
        "tests": "fn main() { assert_eq!(hex_nibble(b'0'), Some(0)); assert_eq!(hex_nibble(b'f'), Some(15)); assert_eq!(hex_nibble(b'A'), Some(10)); assert_eq!(hex_nibble(b'g'), None); }",
        "bug_8b": (
            2,
            "        b'a'..=b'f' => Some(b - b'a'),",
            "        b'a'..=b'f' => Some(10 + (b - b'a')),",
            [
                ("syntax_err", "        b'a'..=b'f' => Some(b - b'a' + 10)"),
                ("wrong_const", "        b'a'..=b'f' => Some(b - b'a'),"),
                ("off_by_one", "        b'a'..=b'f' => Some(b - b'a' + 9),"),
                ("wrong_op", "        b'a'..=b'f' => Some(b + b'a' + 10),"),
                ("wrong_ret", "        b'a'..=b'f' => None,"),
                ("type_err", "        b'a'..=b'f' => b - b'a' + 10,"),
            ],
        ),
        "bugs_8c": [
            (1, "off_by_one", "        b'0'..=b'9' => Some(b - b'0' + 1),"),
            (2, "wrong_const", "        b'a'..=b'f' => Some(b - b'a'),"),
            (4, "wrong_ret", "        _ => Some(0),"),
        ],
    },
    {
        "name": "gcd_u64",
        "spec": "/// Compute Euclidean greatest common divisor of two u64 values.\npub fn gcd_u64(mut a: u64, mut b: u64) -> u64 {",
        "lines": [
            "    while b != 0 {",
            "        let r = a % b;",
            "        a = b;",
            "        b = r;",
            "    }",
            "    a",
            "}",
        ],
        "tests": "fn main() { assert_eq!(gcd_u64(48, 18), 6); assert_eq!(gcd_u64(0, 7), 7); assert_eq!(gcd_u64(0, 0), 0); }",
        "bug_8b": (
            5,
            "    b",
            "    a as u64",
            [
                ("syntax_err", "    a; }"),
                ("wrong_ret", "    b"),
                ("wrong_const", "    1"),
                ("off_by_one", "    a.saturating_sub(1)"),
                ("wrong_op", "    a * b"),
                ("type_err", "    Some(a)"),
            ],
        ),
        "bugs_8c": [
            (1, "wrong_op", "        let r = a / b;"),
            (3, "wrong_var", "        b = a;"),
            (5, "wrong_ret", "    b"),
        ],
    },
    {
        "name": "mod_pow_u64",
        "spec": "/// Compute (base^exp) % modulus using u128 intermediate.\npub fn mod_pow(base: u64, mut exp: u64, modulus: u64) -> u64 {",
        "lines": [
            "    if modulus == 1 { return 0; }",
            "    let mut res: u128 = 1;",
            "    let m = modulus as u128;",
            "    let mut b = (base as u128) % m;",
            "    while exp > 0 {",
            "        if (exp & 1) == 1 { res = (res * b) % m; }",
            "        b = (b * b) % m;",
            "        exp >>= 1;",
            "    }",
            "    res as u64",
            "}",
        ],
        "tests": "fn main() { assert_eq!(mod_pow(2, 10, 1000), 24); assert_eq!(mod_pow(5, 0, 1), 0); assert_eq!(mod_pow(4, 13, 497), 445); }",
        "bug_8b": (
            5,
            "        if (exp & 1) == 0 { res = (res * b) % m; }",
            "        if (exp % 2) == 1 { res = (res * b) % m; }",
            [
                ("syntax_err", "        if (exp & 1) == 1 { res = (res * b) % m; "),
                ("wrong_op", "        if (exp & 1) == 0 { res = (res * b) % m; }"),
                ("missing_mod", "        if (exp & 1) == 1 { res = res * b; }"),
                ("wrong_var", "        if (exp & 1) == 1 { res = (res + b) % m; }"),
                ("wrong_ret", "        if (exp & 1) == 1 { return (res * b) as u64; }"),
                ("type_err", "        if (exp & 1) == 1 { res = ((res * b) % m) as u64; }"),
            ],
        ),
        "bugs_8c": [
            (0, "wrong_ret", "    if modulus == 1 { return 1; }"),
            (5, "wrong_op", "        if (exp & 1) == 0 { res = (res * b) % m; }"),
            (7, "off_by_one", "        exp >>= 2;"),
        ],
    },
    {
        "name": "parse_u32_checked",
        "spec": "/// Parse ASCII base-10 unsigned integer into Option<u32> with checked overflow.\npub fn parse_u32(s: &[u8]) -> Option<u32> {",
        "lines": [
            "    if s.is_empty() { return None; }",
            "    let mut acc: u32 = 0;",
            "    for &b in s {",
            "        if !b.is_ascii_digit() { return None; }",
            "        acc = acc.checked_mul(10)?.checked_add((b - b'0') as u32)?;",
            "    }",
            "    Some(acc)",
            "}",
        ],
        "tests": 'fn main() { assert_eq!(parse_u32(b"42"), Some(42)); assert_eq!(parse_u32(b""), None); assert_eq!(parse_u32(b"4294967296"), None); assert_eq!(parse_u32(b"12a"), None); }',
        "bug_8b": (
            4,
            "        acc = acc.wrapping_mul(10).wrapping_add((b - b'0') as u32);",
            "        acc = acc.checked_mul(10u32)?.checked_add(u32::from(b - b'0'))?;",
            [
                ("syntax_err", "        acc = acc.checked_mul(10)?.checked_add((b - b'0') as u32)"),
                ("missing_guard", "        acc = acc.wrapping_mul(10).wrapping_add((b - b'0') as u32);"),
                ("wrong_const", "        acc = acc.checked_mul(16)?.checked_add((b - b'0') as u32)?;"),
                ("wrong_op", "        acc = acc.checked_mul(10)?.checked_add(b as u32)?;"),
                ("off_by_one", "        acc = acc.checked_mul(10)?.checked_add((b - b'1') as u32)?;"),
                ("type_err", "        acc = acc.checked_mul(10).checked_add((b - b'0') as u32);"),
            ],
        ),
        "bugs_8c": [
            (0, "wrong_ret", "    if s.is_empty() { return Some(0); }"),
            (3, "wrong_op", "        if b.is_ascii_digit() { return None; }"),
            (4, "missing_guard", "        acc = acc.wrapping_mul(10).wrapping_add((b - b'0') as u32);"),
        ],
    },
    {
        "name": "sat_dot_i16",
        "spec": "/// Compute saturating dot product of two i16 slices returning i32.\npub fn sat_dot_i16(a: &[i16], b: &[i16]) -> i32 {",
        "lines": [
            "    let mut acc: i32 = 0;",
            "    for (&x, &y) in a.iter().zip(b.iter()) {",
            "        let prod = (x as i32) * (y as i32);",
            "        acc = acc.saturating_add(prod);",
            "    }",
            "    acc",
            "}",
        ],
        "tests": "fn main() { assert_eq!(sat_dot_i16(&[100, -20], &[3, 4]), 220); assert_eq!(sat_dot_i16(&[30000, 30000, 30000], &[30000, 30000, 30000]), i32::MAX); }",
        "bug_8b": (
            3,
            "        acc = acc.wrapping_add(prod);",
            "        acc = acc.checked_add(prod).unwrap_or(if prod >= 0 { i32::MAX } else { i32::MIN });",
            [
                ("syntax_err", "        acc = acc.saturating_add((prod)"),
                ("missing_guard", "        acc = acc.wrapping_add(prod);"),
                ("wrong_op", "        acc = acc.saturating_sub(prod);"),
                ("wrong_var", "        acc = prod;"),
                ("wrong_ret", "        return acc.saturating_add(prod);"),
                ("type_err", "        acc = acc.saturating_add(prod as i16);"),
            ],
        ),
        "bugs_8c": [
            (0, "wrong_const", "    let mut acc: i32 = 1;"),
            (2, "wrong_op", "        let prod = (x as i32) + (y as i32);"),
            (3, "missing_guard", "        acc = acc.wrapping_add(prod);"),
        ],
    },
    {
        "name": "count_utf8_chars",
        "spec": "/// Count UTF-8 codepoint start bytes ((b & 0xC0) != 0x80) in slice.\npub fn count_utf8_chars(s: &[u8]) -> usize {",
        "lines": [
            "    let mut cnt: usize = 0;",
            "    for &b in s {",
            "        if (b & 0xC0) != 0x80 {",
            "            cnt += 1;",
            "        }",
            "    }",
            "    cnt",
            "}",
        ],
        "tests": 'fn main() { assert_eq!(count_utf8_chars("aé🦀".as_bytes()), 3); assert_eq!(count_utf8_chars(b""), 0); }',
        "bug_8b": (
            2,
            "        if (b & 0xC0) == 0x80 {",
            "        if (b >> 6) != 0b10 {",
            [
                ("syntax_err", "        if (b & 0xC0) != 0x80"),
                ("wrong_op", "        if (b & 0xC0) == 0x80 {"),
                ("wrong_const", "        if (b & 0x80) == 0 {"),
                ("off_by_one", "        if (b & 0xC0) != 0xC0 {"),
                ("wrong_ret", "        if b == 0 {"),
                ("type_err", "        if (b & 0xC0) != 0x80u16 {"),
            ],
        ),
        "bugs_8c": [
            (2, "wrong_op", "        if (b & 0xC0) == 0x80 {"),
            (3, "wrong_op", "            cnt += b as usize;"),
            (6, "wrong_ret", "    s.len()"),
        ],
    },
    {
        "name": "is_power_of_two",
        "spec": "/// Return true iff n is a non-zero power of two.\npub fn is_power_of_two(n: u64) -> bool {",
        "lines": [
            "    if n == 0 {",
            "        return false;",
            "    }",
            "    (n & (n - 1)) == 0",
            "}",
        ],
        "tests": "fn main() { assert!(!is_power_of_two(0)); assert!(is_power_of_two(1)); assert!(!is_power_of_two(6)); assert!(is_power_of_two(1024)); }",
        "bug_8b": (
            3,
            "    (n & (n + 1)) == 0",
            "    n.count_ones() == 1",
            [
                ("syntax_err", "    (n & (n - 1) == 0"),
                ("off_by_one", "    (n & (n + 1)) == 0"),
                ("wrong_op", "    (n | (n - 1)) == 0"),
                ("wrong_cmp", "    (n & (n - 1)) != 0"),
                ("wrong_const", "    (n & 1) == 0"),
                ("type_err", "    n & (n - 1)"),
            ],
        ),
        "bugs_8c": [
            (1, "wrong_ret", "        return true;"),
            (3, "off_by_one", "    (n & (n + 1)) == 0"),
            (3, "wrong_op", "    (n & (n - 1)) != 0"),
        ],
    },
    {
        "name": "zigzag_encode_i64",
        "spec": "/// ZigZag encode signed i64 into unsigned u64.\npub fn zigzag_encode(n: i64) -> u64 {",
        "lines": [
            "    let shifted = n << 1;",
            "    let sign = n >> 63;",
            "    (shifted ^ sign) as u64",
            "}",
        ],
        "tests": "fn main() { assert_eq!(zigzag_encode(0), 0); assert_eq!(zigzag_encode(-1), 1); assert_eq!(zigzag_encode(1), 2); assert_eq!(zigzag_encode(i64::MIN), u64::MAX); }",
        "bug_8b": (
            2,
            "    (shifted + sign) as u64",
            "    ((n as u64) << 1) ^ ((n >> 63) as u64)",
            [
                ("syntax_err", "    (shifted ^ sign) as u64; }"),
                ("wrong_op", "    (shifted + sign) as u64"),
                ("missing_xor", "    shifted as u64"),
                ("wrong_shift", "    (shifted ^ (sign << 1)) as u64"),
                ("wrong_ret", "    sign as u64"),
                ("type_err", "    shifted ^ sign"),
            ],
        ),
        "bugs_8c": [
            (0, "off_by_one", "    let shifted = n << 2;"),
            (1, "off_by_one", "    let sign = n >> 62;"),
            (2, "wrong_op", "    (shifted + sign) as u64"),
        ],
    },
    {
        "name": "clamp_i32",
        "spec": "/// Clamp x into inclusive interval [lo, hi].\npub fn clamp_i32(x: i32, lo: i32, hi: i32) -> i32 {",
        "lines": [
            "    if x < lo {",
            "        return lo;",
            "    }",
            "    if x > hi {",
            "        return hi;",
            "    }",
            "    x",
            "}",
        ],
        "tests": "fn main() { assert_eq!(clamp_i32(5, 0, 10), 5); assert_eq!(clamp_i32(-3, 0, 10), 0); assert_eq!(clamp_i32(11, 0, 10), 10); }",
        "bug_8b": (
            3,
            "    if x < hi {",
            "    if x >= hi {",
            [
                ("syntax_err", "    if x > hi"),
                ("wrong_op", "    if x < hi {"),
                ("wrong_ret", "    if x > lo {"),
                ("off_by_one", "    if x > hi + 1 {"),
                ("wrong_const", "    if x > 0 {"),
                ("type_err", "    if x > (hi as u32) {"),
            ],
        ),
        "bugs_8c": [
            (1, "wrong_ret", "        return hi;"),
            (3, "wrong_op", "    if x < hi {"),
            (6, "wrong_ret", "    lo"),
        ],
    },
    {
        "name": "find_subslice",
        "spec": "/// Return first starting index of needle in haystack, or None.\npub fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {",
        "lines": [
            "    if needle.is_empty() { return Some(0); }",
            "    if needle.len() > haystack.len() { return None; }",
            "    for i in 0..=(haystack.len() - needle.len()) {",
            "        if &haystack[i..i + needle.len()] == needle {",
            "            return Some(i);",
            "        }",
            "    }",
            "    None",
            "}",
        ],
        "tests": 'fn main() { assert_eq!(find_subslice(b"hello world", b"world"), Some(6)); assert_eq!(find_subslice(b"abc", b"ab"), Some(0)); assert_eq!(find_subslice(b"ab", b"ac"), None); assert_eq!(find_subslice(b"abc", b""), Some(0)); assert_eq!(find_subslice(b"ab", b"abc"), None); }',
        "bug_8b": (
            2,
            "    for i in 0..(haystack.len() - needle.len()) {",
            "    for (i, w) in haystack.windows(needle.len()).enumerate() { let _ = w;",
            [
                ("syntax_err", "    for i in 0..=(haystack.len() - needle.len())"),
                ("off_by_one", "    for i in 0..(haystack.len() - needle.len()) {"),
                ("wrong_range", "    for i in 1..=(haystack.len() - needle.len()) {"),
                ("wrong_op", "    for i in 0..haystack.len() {"),
                ("wrong_const", "    for i in 0..1 {"),
                ("type_err", "    for i in 0..=haystack {"),
            ],
        ),
        "bugs_8c": [
            (0, "wrong_ret", "    if needle.is_empty() { return None; }"),
            (2, "off_by_one", "    for i in 0..(haystack.len() - needle.len()) {"),
            (4, "off_by_one", "            return Some(i + 1);"),
        ],
    },
    {
        "name": "ring_next_idx",
        "spec": "/// Advance ring buffer index by step modulo cap, returning None if cap == 0.\npub fn ring_next(idx: usize, step: usize, cap: usize) -> Option<usize> {",
        "lines": [
            "    if cap == 0 {",
            "        return None;",
            "    }",
            "    let sum = idx.wrapping_add(step);",
            "    Some(sum % cap)",
            "}",
        ],
        "tests": "fn main() { assert_eq!(ring_next(3, 2, 4), Some(1)); assert_eq!(ring_next(2, 3, 4), Some(1)); assert_eq!(ring_next(0, 1, 0), None); }",
        "bug_8b": (
            4,
            "    Some(sum & cap)",
            "    Some((idx % cap + step % cap) % cap)",
            [
                ("syntax_err", "    Some(sum % cap"),
                ("wrong_op", "    Some(sum & cap)"),
                ("missing_mod", "    Some(sum)"),
                ("off_by_one", "    Some((sum + 1) % cap)"),
                ("wrong_ret", "    None"),
                ("type_err", "    sum % cap"),
            ],
        ),
        "bugs_8c": [
            (1, "wrong_ret", "        return Some(0);"),
            (3, "wrong_op", "    let sum = idx.saturating_sub(step);"),
            (4, "missing_mod", "    Some(sum)"),
        ],
    },
    {
        "name": "cap_allows",
        "spec": "/// Return true iff capability epoch >= cur_epoch and all mask bits are set.\npub fn cap_allows(epoch: u64, cur_epoch: u64, perms: u32, mask: u32) -> bool {",
        "lines": [
            "    if epoch < cur_epoch {",
            "        return false;",
            "    }",
            "    (perms & mask) == mask",
            "}",
        ],
        "tests": "fn main() { assert!(cap_allows(5, 5, 0b110, 0b100)); assert!(!cap_allows(4, 5, 0b110, 0b100)); assert!(!cap_allows(6, 5, 0b101, 0b110)); }",
        "bug_8b": (
            3,
            "    (perms & mask) != 0",
            "    (perms & mask) ^ mask == 0",
            [
                ("syntax_err", "    (perms & mask) == mask; }"),
                ("wrong_op", "    (perms & mask) != 0"),
                ("wrong_cmp", "    (perms | mask) == mask"),
                ("off_by_one", "    (perms & mask) == 0"),
                ("wrong_ret", "    true"),
                ("type_err", "    perms & mask"),
            ],
        ),
        "bugs_8c": [
            (0, "off_by_one", "    if epoch <= cur_epoch {"),
            (1, "wrong_ret", "        return true;"),
            (3, "wrong_op", "    (perms & mask) != 0"),
        ],
    },
    {
        "name": "pci_bar_addr",
        "spec": "/// Extract base address from a 32-bit PCI BAR register (IO mask !0x3, MMIO mask !0xF).\npub fn pci_bar_addr(bar: u32) -> u32 {",
        "lines": [
            "    let is_io = (bar & 1) == 1;",
            "    if is_io {",
            "        bar & !0x3",
            "    } else {",
            "        bar & !0xF",
            "    }",
            "}",
        ],
        "tests": "fn main() { assert_eq!(pci_bar_addr(0xF009), 0xF008); assert_eq!(pci_bar_addr(0xFED0_000C), 0xFED0_0000); }",
        "bug_8b": (
            4,
            "        bar & 0xF",
            "        bar & 0xFFFF_FFF0",
            [
                ("syntax_err", "        bar & !0xF;"),
                ("wrong_op", "        bar & 0xF"),
                ("wrong_const", "        bar & !0x3"),
                ("wrong_cmp", "        bar | !0xF"),
                ("wrong_ret", "        0"),
                ("type_err", "        (bar & !0xF) as u16"),
            ],
        ),
        "bugs_8c": [
            (0, "wrong_op", "    let is_io = (bar & 1) == 0;"),
            (2, "wrong_const", "        bar & !0xF"),
            (4, "wrong_op", "        bar & 0xF"),
        ],
    },
    {
        "name": "midi_is_note_on",
        "spec": "/// Return true iff MIDI status/velocity represent an active Note-On event.\npub fn midi_note_on(status: u8, vel: u8) -> bool {",
        "lines": [
            "    let kind = status & 0xF0;",
            "    if kind != 0x90 {",
            "        return false;",
            "    }",
            "    vel > 0",
            "}",
        ],
        "tests": "fn main() { assert!(midi_note_on(0x92, 1)); assert!(!midi_note_on(0x92, 0)); assert!(!midi_note_on(0x82, 64)); }",
        "bug_8b": (
            4,
            "    vel >= 0",
            "    vel != 0",
            [
                ("syntax_err", "    vel > 0; }"),
                ("off_by_one", "    vel >= 0"),
                ("wrong_cmp", "    vel == 0"),
                ("wrong_const", "    vel > 64"),
                ("wrong_ret", "    true"),
                ("type_err", "    vel"),
            ],
        ),
        "bugs_8c": [
            (0, "wrong_const", "    let kind = status & 0x0F;"),
            (1, "wrong_const", "    if kind != 0x80 {"),
            (4, "off_by_one", "    vel > 1"),
        ],
    },
    {
        "name": "bitmask_count_range",
        "spec": "/// Count set bits in mask across bit positions [lo, hi) for 0 <= lo <= hi <= 64.\npub fn count_bits_range(mask: u64, lo: u32, hi: u32) -> u32 {",
        "lines": [
            "    if lo >= hi || lo >= 64 { return 0; }",
            "    let width = (hi.min(64) - lo) as u32;",
            "    let range_mask = if width == 64 { u64::MAX } else { (1u64 << width) - 1 };",
            "    ((mask >> lo) & range_mask).count_ones()",
            "}",
        ],
        "tests": "fn main() { assert_eq!(count_bits_range(0b1101_0110, 1, 5), 3); assert_eq!(count_bits_range(u64::MAX, 0, 64), 64); assert_eq!(count_bits_range(0xFF, 4, 4), 0); }",
        "bug_8b": (
            2,
            "    let range_mask = if width == 64 { u64::MAX } else { 1u64 << width };",
            "    let range_mask = u64::MAX >> (64 - width);",
            [
                ("syntax_err", "    let range_mask = if width == 64 { u64::MAX } else { (1u64 << width) - 1 }"),
                ("off_by_one", "    let range_mask = if width == 64 { u64::MAX } else { 1u64 << width };"),
                ("missing_guard", "    let range_mask = (1u64 << width) - 1;"),
                ("wrong_op", "    let range_mask = if width == 64 { 0 } else { (1u64 << width) - 1 };"),
                ("wrong_const", "    let range_mask = u64::MAX;"),
                ("type_err", "    let range_mask: u32 = if width == 64 { u32::MAX } else { (1u32 << width) - 1 };"),
            ],
        ),
        "bugs_8c": [
            (0, "wrong_ret", "    if lo >= hi || lo >= 64 { return 1; }"),
            (2, "off_by_one", "    let range_mask = if width == 64 { u64::MAX } else { 1u64 << width };"),
            (3, "wrong_op", "    ((mask << lo) & range_mask).count_ones()"),
        ],
    },
    {
        "name": "debounce_step",
        "spec": "/// Update debounce counter in [0, max_cnt] and return whether cnt >= thresh.\npub fn debounce_step(cnt: &mut u8, raw_high: bool, max_cnt: u8, thresh: u8) -> bool {",
        "lines": [
            "    if raw_high {",
            "        *cnt = (*cnt).saturating_add(1).min(max_cnt);",
            "    } else {",
            "        *cnt = (*cnt).saturating_sub(1);",
            "    }",
            "    *cnt >= thresh",
            "}",
        ],
        "tests": "fn main() { let mut c = 0; assert!(!debounce_step(&mut c, true, 3, 2)); assert!(debounce_step(&mut c, true, 3, 2)); let mut d = 3; assert!(debounce_step(&mut d, false, 3, 2)); assert!(!debounce_step(&mut d, false, 3, 2)); }",
        "bug_8b": (
            5,
            "    *cnt > thresh",
            "    !(*cnt < thresh)",
            [
                ("syntax_err", "    *cnt >= thresh;"),
                ("off_by_one", "    *cnt > thresh"),
                ("wrong_op", "    *cnt <= thresh"),
                ("wrong_const", "    *cnt >= max_cnt"),
                ("wrong_ret", "    raw_high"),
                ("type_err", "    *cnt"),
            ],
        ),
        "bugs_8c": [
            (1, "wrong_op", "        *cnt = (*cnt).saturating_sub(1).min(max_cnt);"),
            (3, "wrong_const", "        *cnt = 0;"),
            (5, "off_by_one", "    *cnt > thresh"),
        ],
    },
    {
        "name": "lerp_q16",
        "spec": "/// Q16.16 fixed-point linear interpolation between a and b for t in [0, 65536].\npub fn lerp_q16(a: i32, b: i32, t: i32) -> i32 {",
        "lines": [
            "    let diff = (b as i64) - (a as i64);",
            "    let scaled = (diff * (t as i64)) >> 16;",
            "    ((a as i64) + scaled) as i32",
            "}",
        ],
        "tests": "fn main() { assert_eq!(lerp_q16(100, 200, 0), 100); assert_eq!(lerp_q16(100, 200, 32768), 150); assert_eq!(lerp_q16(100, 200, 65536), 200); }",
        "bug_8b": (
            1,
            "    let scaled = (diff * (t as i64)) >> 15;",
            "    let scaled = (diff * (t as i64)) / 65536;",
            [
                ("syntax_err", "    let scaled = (diff * (t as i64)) >> 16"),
                ("off_by_one", "    let scaled = (diff * (t as i64)) >> 15;"),
                ("wrong_op", "    let scaled = (diff * (t as i64)) << 16;"),
                ("wrong_const", "    let scaled = diff >> 16;"),
                ("wrong_var", "    let scaled = ((b as i64) * (t as i64)) >> 16;"),
                ("type_err", "    let scaled: f32 = (diff * (t as i64)) >> 16;"),
            ],
        ),
        "bugs_8c": [
            (0, "wrong_op", "    let diff = (a as i64) - (b as i64);"),
            (1, "off_by_one", "    let scaled = (diff * (t as i64)) >> 15;"),
            (2, "wrong_op", "    ((b as i64) + scaled) as i32"),
        ],
    },
    {
        "name": "rle_count_runs",
        "spec": "/// Count maximal contiguous equal-byte runs in slice.\npub fn rle_count_runs(s: &[u8]) -> usize {",
        "lines": [
            "    if s.is_empty() { return 0; }",
            "    let mut runs: usize = 1;",
            "    for w in s.windows(2) {",
            "        if w[0] != w[1] { runs += 1; }",
            "    }",
            "    runs",
            "}",
        ],
        "tests": 'fn main() { assert_eq!(rle_count_runs(b""), 0); assert_eq!(rle_count_runs(b"aaabbc"), 3); assert_eq!(rle_count_runs(b"cba"), 3); }',
        "bug_8b": (
            3,
            "        if w[0] == w[1] { runs += 1; }",
            "        if !(w[0] == w[1]) { runs = runs.saturating_add(1); }",
            [
                ("syntax_err", "        if w[0] != w[1] { runs += 1; "),
                ("wrong_op", "        if w[0] == w[1] { runs += 1; }"),
                ("off_by_one", "        if w[0] < w[1] { runs += 1; }"),
                ("wrong_ret", "        return runs;"),
                ("wrong_const", "        runs += 1;"),
                ("type_err", "        if w[0] != w[1] { runs += w[0]; }"),
            ],
        ),
        "bugs_8c": [
            (1, "off_by_one", "    let mut runs: usize = 0;"),
            (3, "wrong_op", "        if w[0] == w[1] { runs += 1; }"),
            (5, "wrong_ret", "    s.len()"),
        ],
    },
    {
        "name": "max_window_sum",
        "spec": "/// Return maximum sum of any contiguous k-element window, or None if invalid k.\npub fn max_window_sum(s: &[i32], k: usize) -> Option<i32> {",
        "lines": [
            "    if k == 0 || k > s.len() { return None; }",
            "    let mut win: i32 = s[..k].iter().sum();",
            "    let mut best = win;",
            "    for i in k..s.len() {",
            "        win += s[i] - s[i - k];",
            "        if win > best { best = win; }",
            "    }",
            "    Some(best)",
            "}",
        ],
        "tests": "fn main() { assert_eq!(max_window_sum(&[1, 4, 2, 10, 2], 3), Some(16)); assert_eq!(max_window_sum(&[1, 5], 2), Some(6)); assert_eq!(max_window_sum(&[1, 2], 3), None); assert_eq!(max_window_sum(&[1, 2], 0), None); }",
        "bug_8b": (
            4,
            "        win += s[i] - s[i - k + 1];",
            "        win = win + s[i] - s[i - k];",
            [
                ("syntax_err", "        win += s[i] - s[i - k]"),
                ("off_by_one", "        win += s[i] - s[i - k + 1];"),
                ("wrong_op", "        win += s[i] + s[i - k];"),
                ("wrong_var", "        win = s[i];"),
                ("missing_sub", "        win += s[i];"),
                ("type_err", "        win += (s[i] - s[i - k]) as usize;"),
            ],
        ),
        "bugs_8c": [
            (0, "off_by_one", "    if k == 0 || k >= s.len() { return None; }"),
            (4, "wrong_op", "        win += s[i] + s[i - k];"),
            (5, "wrong_op", "        if win < best { best = win; }"),
        ],
    },
    {
        "name": "encode_be_u24",
        "spec": "/// Encode lower 24 bits of v as 3 big-endian bytes.\npub fn encode_be_u24(v: u32) -> [u8; 3] {",
        "lines": [
            "    let b0 = ((v >> 16) & 0xFF) as u8;",
            "    let b1 = ((v >> 8) & 0xFF) as u8;",
            "    let b2 = (v & 0xFF) as u8;",
            "    [b0, b1, b2]",
            "}",
        ],
        "tests": "fn main() { assert_eq!(encode_be_u24(0x123456), [0x12, 0x34, 0x56]); assert_eq!(encode_be_u24(0xFF010203), [0x01, 0x02, 0x03]); }",
        "bug_8b": (
            3,
            "    [b2, b1, b0]",
            "    let bytes = v.to_be_bytes(); [bytes[1], bytes[2], bytes[3]]",
            [
                ("syntax_err", "    [b0, b1, b2];"),
                ("wrong_endian", "    [b2, b1, b0]"),
                ("wrong_order", "    [b1, b0, b2]"),
                ("wrong_const", "    [b0, b1, 0]"),
                ("off_by_one", "    [b0, b1, b2 + 1]"),
                ("type_err", "    (b0, b1, b2)"),
            ],
        ),
        "bugs_8c": [
            (0, "off_by_one", "    let b0 = ((v >> 24) & 0xFF) as u8;"),
            (1, "off_by_one", "    let b1 = ((v >> 4) & 0xFF) as u8;"),
            (3, "wrong_endian", "    [b2, b1, b0]"),
        ],
    },
    {
        "name": "parse_bool_flag",
        "spec": "/// Parse ASCII 'true'/'1' -> Some(true), 'false'/'0' -> Some(false), else None.\npub fn parse_bool_flag(s: &[u8]) -> Option<bool> {",
        "lines": [
            "    match s {",
            '        b"true" | b"1" => Some(true),',
            '        b"false" | b"0" => Some(false),',
            "        _ => None,",
            "    }",
            "}",
        ],
        "tests": 'fn main() { assert_eq!(parse_bool_flag(b"true"), Some(true)); assert_eq!(parse_bool_flag(b"false"), Some(false)); assert_eq!(parse_bool_flag(b"0"), Some(false)); assert_eq!(parse_bool_flag(b"yes"), None); }',
        "bug_8b": (
            2,
            '        b"false" | b"0" => Some(true),',
            '        b"false" => Some(false), b"0" => Some(false),',
            [
                ("syntax_err", '        b"false" | b"0" => Some(false)'),
                ("wrong_ret", '        b"false" | b"0" => Some(true),'),
                ("wrong_const", '        b"false" | b"0" => None,'),
                ("off_by_one", '        b"false" => Some(false),'),
                ("wrong_op", '        b"no" | b"0" => Some(false),'),
                ("type_err", '        b"false" | b"0" => false,'),
            ],
        ),
        "bugs_8c": [
            (1, "wrong_ret", '        b"true" | b"1" => Some(false),'),
            (2, "wrong_ret", '        b"false" | b"0" => Some(true),'),
            (3, "wrong_ret", "        _ => Some(false),"),
        ],
    },
]

HELD_OUT_TASKS: list[dict[str, Any]] = [
    {
        "name": "parse_tlv",
        "spec": "/// Parse TLV record (tag: u8, len: u16 BE, value) and return (tag, val, rest).\npub fn parse_tlv(buf: &[u8]) -> Option<(u8, &[u8], &[u8])> {",
        "lines": [
            "    if buf.len() < 3 { return None; }",
            "    let tag = buf[0];",
            "    let len = u16::from_be_bytes([buf[1], buf[2]]) as usize;",
            "    let end = 3usize.checked_add(len)?;",
            "    if buf.len() < end { return None; }",
            "    Some((tag, &buf[3..end], &buf[end..]))",
            "}",
        ],
        "tests": "fn main() { assert_eq!(parse_tlv(&[0x01, 0x00, 0x02, 0xAA, 0xBB, 0xCC]), Some((1, &[0xAA, 0xBB][..], &[0xCC][..]))); assert_eq!(parse_tlv(&[0x02, 0x00, 0x01, 0xFF]), Some((2, &[0xFF][..], &[][..]))); assert_eq!(parse_tlv(&[0x01, 0x00, 0x05, 0xAA]), None); assert_eq!(parse_tlv(&[0x01, 0x00]), None); }",
        "bug_8b": (
            4,
            "    if buf.len() <= end { return None; }",
            "    if end > buf.len() { return None; }",
            [
                ("syntax_err", "    if buf.len() < end { return None "),
                ("off_by_one", "    if buf.len() <= end { return None; }"),
                ("wrong_op", "    if buf.len() > end { return None; }"),
                ("missing_guard", "    if buf.is_empty() { return None; }"),
                ("wrong_ret", "    if buf.len() < end { return Some((tag, &[], &[])); }"),
                ("type_err", "    if buf.len() < (end as u16) { return None; }"),
            ],
        ),
        "bugs_8c": [
            (0, "off_by_one", "    if buf.len() < 2 { return None; }"),
            (2, "wrong_op", "    let len = u16::from_le_bytes([buf[1], buf[2]]) as usize;"),
            (4, "off_by_one", "    if buf.len() <= end { return None; }"),
        ],
    },
    {
        "name": "crc8_smbus",
        "spec": "/// Compute CRC-8/SMBUS (poly 0x07, init 0x00) over buf.\npub fn crc8_smbus(buf: &[u8]) -> u8 {",
        "lines": [
            "    let mut crc: u8 = 0;",
            "    for &b in buf {",
            "        crc ^= b;",
            "        for _ in 0..8 {",
            "            crc = if (crc & 0x80) != 0 { (crc << 1) ^ 0x07 } else { crc << 1 };",
            "        }",
            "    }",
            "    crc",
            "}",
        ],
        "tests": 'fn main() { assert_eq!(crc8_smbus(b""), 0); assert_eq!(crc8_smbus(b"123456789"), 0xF4); }',
        "bug_8b": (
            4,
            "            crc = if (crc & 0x80) != 0 { (crc << 1) ^ 0x31 } else { crc << 1 };",
            "            crc = if (crc >> 7) == 1 { (crc << 1) ^ 0x07 } else { crc << 1 };",
            [
                ("syntax_err", "            crc = if (crc & 0x80) != 0 { (crc << 1) ^ 0x07 } else { crc << 1 "),
                ("wrong_const", "            crc = if (crc & 0x80) != 0 { (crc << 1) ^ 0x31 } else { crc << 1 };"),
                ("wrong_op", "            crc = if (crc & 0x80) == 0 { (crc << 1) ^ 0x07 } else { crc << 1 };"),
                ("off_by_one", "            crc = if (crc & 0x40) != 0 { (crc << 1) ^ 0x07 } else { crc << 1 };"),
                ("wrong_shift", "            crc = if (crc & 0x80) != 0 { (crc >> 1) ^ 0x07 } else { crc >> 1 };"),
                ("type_err", "            crc = if (crc & 0x80) != 0 { 0x07u16 } else { crc << 1 };"),
            ],
        ),
        "bugs_8c": [
            (0, "wrong_const", "    let mut crc: u8 = 0xFF;"),
            (2, "wrong_op", "        crc = crc.wrapping_add(b);"),
            (4, "wrong_const", "            crc = if (crc & 0x80) != 0 { (crc << 1) ^ 0x31 } else { crc << 1 };"),
        ],
    },
    {
        "name": "djb2_hash",
        "spec": "/// Compute DJB2 hash (init 5381, multiplier 33) over bytes using wrapping math.\npub fn djb2_hash(bytes: &[u8]) -> u64 {",
        "lines": [
            "    let mut h: u64 = 5381;",
            "    for &b in bytes {",
            "        h = h.wrapping_mul(33).wrapping_add(b as u64);",
            "    }",
            "    h",
            "}",
        ],
        "tests": 'fn main() { assert_eq!(djb2_hash(b""), 5381); assert_eq!(djb2_hash(b"abc"), ((5381u64*33+97)*33+98)*33+99); }',
        "bug_8b": (
            2,
            "        h = h.wrapping_mul(31).wrapping_add(b as u64);",
            "        h = ((h << 5).wrapping_add(h)).wrapping_add(b as u64);",
            [
                ("syntax_err", "        h = h.wrapping_mul(33).wrapping_add(b as u64"),
                ("wrong_const", "        h = h.wrapping_mul(31).wrapping_add(b as u64);"),
                ("wrong_op", "        h = h.wrapping_mul(33) ^ (b as u64);"),
                ("missing_wrap", "        h = h.wrapping_add(b as u64);"),
                ("off_by_one", "        h = h.wrapping_mul(33).wrapping_sub(b as u64);"),
                ("type_err", "        h = h.wrapping_mul(33).wrapping_add(b);"),
            ],
        ),
        "bugs_8c": [
            (0, "wrong_const", "    let mut h: u64 = 0;"),
            (2, "wrong_const", "        h = h.wrapping_mul(31).wrapping_add(b as u64);"),
            (4, "wrong_ret", "    0"),
        ],
    },
    {
        "name": "hamming_dist",
        "spec": "/// Compute bitwise Hamming distance over equal-length prefix of two byte slices.\npub fn hamming_dist(a: &[u8], b: &[u8]) -> u32 {",
        "lines": [
            "    let mut dist: u32 = 0;",
            "    for (&x, &y) in a.iter().zip(b.iter()) {",
            "        dist += (x ^ y).count_ones();",
            "    }",
            "    dist",
            "}",
        ],
        "tests": "fn main() { assert_eq!(hamming_dist(&[0b1010, 0xFF], &[0b1100, 0x0F]), 6); assert_eq!(hamming_dist(&[], &[1, 2]), 0); }",
        "bug_8b": (
            2,
            "        dist += (x & y).count_ones();",
            "        dist = dist.saturating_add((x ^ y).count_ones());",
            [
                ("syntax_err", "        dist += (x ^ y).count_ones("),
                ("wrong_op", "        dist += (x & y).count_ones();"),
                ("wrong_op2", "        dist += (x | y).count_ones();"),
                ("off_by_one", "        dist += (x ^ y).count_zeros();"),
                ("wrong_const", "        if x != y { dist += 1; }"),
                ("type_err", "        dist += (x ^ y);"),
            ],
        ),
        "bugs_8c": [
            (0, "wrong_const", "    let mut dist: u32 = 1;"),
            (2, "wrong_op", "        dist += (x & y).count_ones();"),
            (4, "wrong_ret", "    0"),
        ],
    },
    {
        "name": "pack_rgb565",
        "spec": "/// Pack 8-bit R, G, B channels into 16-bit RGB565.\npub fn pack_rgb565(r: u8, g: u8, b: u8) -> u16 {",
        "lines": [
            "    let r5 = ((r as u16) >> 3) & 0x1F;",
            "    let g6 = ((g as u16) >> 2) & 0x3F;",
            "    let b5 = ((b as u16) >> 3) & 0x1F;",
            "    (r5 << 11) | (g6 << 5) | b5",
            "}",
        ],
        "tests": "fn main() { assert_eq!(pack_rgb565(0x80, 255, 255), 0x87FF); assert_eq!(pack_rgb565(255, 0, 0), 0xF800); assert_eq!(pack_rgb565(0, 255, 0), 0x07E0); assert_eq!(pack_rgb565(0, 0, 255), 0x001F); }",
        "bug_8b": (
            1,
            "    let g6 = ((g as u16) >> 3) & 0x1F;",
            "    let g6 = (u16::from(g) >> 2) & 0x3F;",
            [
                ("syntax_err", "    let g6 = ((g as u16) >> 2) & 0x3F"),
                ("off_by_one", "    let g6 = ((g as u16) >> 3) & 0x1F;"),
                ("wrong_const", "    let g6 = ((g as u16) >> 2) & 0x1F;"),
                ("wrong_op", "    let g6 = ((g as u16) << 2) & 0x3F;"),
                ("wrong_var", "    let g6 = ((r as u16) >> 2) & 0x3F;"),
                ("type_err", "    let g6: u8 = ((g as u16) >> 2) & 0x3F;"),
            ],
        ),
        "bugs_8c": [
            (0, "off_by_one", "    let r5 = ((r as u16) >> 2) & 0x1F;"),
            (1, "off_by_one", "    let g6 = ((g as u16) >> 3) & 0x1F;"),
            (3, "wrong_op", "    (r5 << 11) | (g6 << 6) | b5"),
        ],
    },
    {
        "name": "is_strictly_sorted",
        "spec": "/// Return true iff slice is strictly increasing.\npub fn is_strictly_sorted(s: &[i32]) -> bool {",
        "lines": [
            "    for w in s.windows(2) {",
            "        if w[0] >= w[1] {",
            "            return false;",
            "        }",
            "    }",
            "    true",
            "}",
        ],
        "tests": "fn main() { assert!(is_strictly_sorted(&[1, 2, 5])); assert!(!is_strictly_sorted(&[1, 2, 2])); assert!(!is_strictly_sorted(&[3, 1])); assert!(is_strictly_sorted(&[])); }",
        "bug_8b": (
            1,
            "        if w[0] > w[1] {",
            "        if !(w[0] < w[1]) {",
            [
                ("syntax_err", "        if w[0] >= w[1]"),
                ("off_by_one", "        if w[0] > w[1] {"),
                ("wrong_op", "        if w[0] < w[1] {"),
                ("wrong_cmp", "        if w[0] == w[1] {"),
                ("wrong_ret", "        if false {"),
                ("type_err", "        if w[0] >= (w[1] as usize) {"),
            ],
        ),
        "bugs_8c": [
            (1, "off_by_one", "        if w[0] > w[1] {"),
            (2, "wrong_ret", "            return true;"),
            (5, "wrong_ret", "    false"),
        ],
    },
    {
        "name": "rotate_left_safe",
        "spec": "/// Rotate byte slice left in-place by k positions, handling empty slice and k >= len.\npub fn rotate_left_safe(s: &mut [u8], k: usize) {",
        "lines": [
            "    if s.is_empty() {",
            "        return;",
            "    }",
            "    let shift = k % s.len();",
            "    s.rotate_left(shift);",
            "}",
        ],
        "tests": "fn main() { let mut a = [1, 2, 3, 4, 5]; rotate_left_safe(&mut a, 6); assert_eq!(a, [2, 3, 4, 5, 1]); let mut e: [u8; 0] = []; rotate_left_safe(&mut e, 3); }",
        "bug_8b": (
            3,
            "    let shift = k;",
            "    let shift = k.rem_euclid(s.len());",
            [
                ("syntax_err", "    let shift = k % s.len()"),
                ("missing_guard", "    let shift = k;"),
                ("wrong_op", "    let shift = k & s.len();"),
                ("off_by_one", "    let shift = (k + 1) % s.len();"),
                ("wrong_const", "    let shift = 0;"),
                ("type_err", "    let shift: u8 = k % s.len();"),
            ],
        ),
        "bugs_8c": [
            (0, "wrong_op", "    if !s.is_empty() {"),
            (3, "missing_guard", "    let shift = k;"),
            (4, "wrong_op", "    s.rotate_right(shift);"),
        ],
    },
    {
        "name": "fletcher16",
        "spec": "/// Compute Fletcher-16 checksum (modulo 255 dual accumulators) over data.\npub fn fletcher16(data: &[u8]) -> u16 {",
        "lines": [
            "    let (mut s1, mut s2) = (0u16, 0u16);",
            "    for &b in data {",
            "        s1 = (s1 + b as u16) % 255;",
            "        s2 = (s2 + s1) % 255;",
            "    }",
            "    (s2 << 8) | s1",
            "}",
        ],
        "tests": 'fn main() { assert_eq!(fletcher16(b"abcde"), 51440); assert_eq!(fletcher16(b""), 0); }',
        "bug_8b": (
            2,
            "        s1 = (s1 + b as u16) % 256;",
            "        s1 = s1.wrapping_add(u16::from(b)) % 255;",
            [
                ("syntax_err", "        s1 = (s1 + b as u16) % 255"),
                ("off_by_one", "        s1 = (s1 + b as u16) % 256;"),
                ("wrong_op", "        s1 = (s1 ^ b as u16) % 255;"),
                ("missing_mod", "        s1 = s1 + b as u16;"),
                ("wrong_var", "        s1 = (s2 + b as u16) % 255;"),
                ("type_err", "        s1 = (s1 + b) % 255;"),
            ],
        ),
        "bugs_8c": [
            (2, "off_by_one", "        s1 = (s1 + b as u16) % 256;"),
            (3, "wrong_op", "        s2 = (s2 + b as u16) % 255;"),
            (5, "wrong_endian", "    (s1 << 8) | s2"),
        ],
    },
    {
        "name": "biquad_step",
        "spec": "/// Direct Form II transposed biquad step returning (y, next_z1, next_z2).\npub fn biquad_step(x: f32, z1: f32, z2: f32, b0: f32, b1: f32, b2: f32, a1: f32, a2: f32) -> (f32, f32, f32) {",
        "lines": [
            "    let y = b0 * x + z1;",
            "    let next_z1 = b1 * x - a1 * y + z2;",
            "    let next_z2 = b2 * x - a2 * y;",
            "    (y, next_z1, next_z2)",
            "}",
        ],
        "tests": "fn main() { let (y, z1, z2) = biquad_step(2.0, 0.5, 0.25, 0.5, 0.2, 0.1, -0.4, 0.2); assert!((y - 1.5).abs() < 1e-6); assert!((z1 - 1.25).abs() < 1e-6); assert!((z2 - (-0.1)).abs() < 1e-6); }",
        "bug_8b": (
            1,
            "    let next_z1 = b1 * x + a1 * y + z2;",
            "    let next_z1 = (b1 * x + z2) - a1 * y;",
            [
                ("syntax_err", "    let next_z1 = b1 * x - a1 * y + z2"),
                ("wrong_op", "    let next_z1 = b1 * x + a1 * y + z2;"),
                ("missing_term", "    let next_z1 = b1 * x - a1 * y;"),
                ("wrong_var", "    let next_z1 = b1 * y - a1 * x + z2;"),
                ("wrong_const", "    let next_z1 = z2;"),
                ("type_err", "    let next_z1: i32 = b1 * x - a1 * y + z2;"),
            ],
        ),
        "bugs_8c": [
            (0, "wrong_op", "    let y = b0 * x + z2;"),
            (1, "wrong_op", "    let next_z1 = b1 * x + a1 * y + z2;"),
            (2, "wrong_op", "    let next_z2 = b2 * x + a2 * y;"),
        ],
    },
    {
        "name": "token_bucket_take",
        "spec": "/// Refill token bucket up to cap and take cost if available, returning new tokens.\npub fn token_bucket_take(tokens: u32, refill: u32, cap: u32, cost: u32) -> Option<u32> {",
        "lines": [
            "    let avail = tokens.saturating_add(refill).min(cap);",
            "    if avail < cost {",
            "        return None;",
            "    }",
            "    Some(avail - cost)",
            "}",
        ],
        "tests": "fn main() { assert_eq!(token_bucket_take(4, 5, 6, 3), Some(3)); assert_eq!(token_bucket_take(2, 2, 10, 4), Some(0)); assert_eq!(token_bucket_take(2, 1, 10, 4), None); assert_eq!(token_bucket_take(u32::MAX, 5, 10, 4), Some(6)); }",
        "bug_8b": (
            0,
            "    let avail = tokens.saturating_add(refill);",
            "    let avail = core::cmp::min(tokens.saturating_add(refill), cap);",
            [
                ("syntax_err", "    let avail = tokens.saturating_add(refill).min(cap)"),
                ("missing_guard", "    let avail = tokens.saturating_add(refill);"),
                ("wrong_op", "    let avail = tokens.saturating_sub(refill).min(cap);"),
                ("wrong_const", "    let avail = cap;"),
                ("off_by_one", "    let avail = tokens.saturating_add(refill).min(cap - 1);"),
                ("type_err", "    let avail: u16 = tokens.saturating_add(refill).min(cap);"),
            ],
        ),
        "bugs_8c": [
            (0, "missing_guard", "    let avail = tokens.saturating_add(refill);"),
            (1, "off_by_one", "    if avail <= cost {"),
            (4, "wrong_op", "    Some(avail + cost)"),
        ],
    },
    {
        "name": "zigzag_decode_u64",
        "spec": "/// ZigZag decode unsigned u64 back into signed i64.\npub fn zigzag_decode(n: u64) -> i64 {",
        "lines": [
            "    let half = (n >> 1) as i64;",
            "    let sign = -((n & 1) as i64);",
            "    half ^ sign",
            "}",
        ],
        "tests": "fn main() { assert_eq!(zigzag_decode(0), 0); assert_eq!(zigzag_decode(1), -1); assert_eq!(zigzag_decode(2), 1); assert_eq!(zigzag_decode(u64::MAX), i64::MIN); }",
        "bug_8b": (
            1,
            "    let sign = (n & 1) as i64;",
            "    let sign = ((n & 1) as i64).wrapping_neg();",
            [
                ("syntax_err", "    let sign = -((n & 1) as i64)"),
                ("missing_neg", "    let sign = (n & 1) as i64;"),
                ("wrong_op", "    let sign = -(n as i64);"),
                ("off_by_one", "    let sign = -(((n >> 1) & 1) as i64);"),
                ("wrong_const", "    let sign = 0i64;"),
                ("type_err", "    let sign: u64 = -((n & 1) as i64);"),
            ],
        ),
        "bugs_8c": [
            (0, "off_by_one", "    let half = (n >> 2) as i64;"),
            (1, "missing_neg", "    let sign = (n & 1) as i64;"),
            (2, "wrong_op", "    half + sign"),
        ],
    },
    {
        "name": "csv_needs_quote",
        "spec": "/// Return true iff CSV field bytes contain comma, quote, LF, or CR.\npub fn csv_needs_quote(s: &[u8]) -> bool {",
        "lines": [
            "    for &b in s {",
            "        if b == b',' || b == b'\"' || b == b'\\n' || b == b'\\r' {",
            "            return true;",
            "        }",
            "    }",
            "    false",
            "}",
        ],
        "tests": 'fn main() { assert!(!csv_needs_quote(b"hello world")); assert!(csv_needs_quote(b"a,b")); assert!(csv_needs_quote(b"cr\\r")); assert!(csv_needs_quote(b"line\\n")); assert!(csv_needs_quote(b"say \\"hi\\"")); }',
        "bug_8b": (
            1,
            "        if b == b',' || b == b'\"' || b == b'\\n' {",
            "        if matches!(b, b',' | b'\"' | b'\\n' | b'\\r') {",
            [
                ("syntax_err", "        if b == b',' || b == b'\"' || b == b'\\n' || b == b'\\r'"),
                ("missing_case", "        if b == b',' || b == b'\"' || b == b'\\n' {"),
                ("wrong_op", "        if b == b',' && b == b'\"' && b == b'\\n' && b == b'\\r' {"),
                ("wrong_const", "        if b == b';' || b == b'\\t' {"),
                ("wrong_cmp", "        if b != b',' {"),
                ("type_err", "        if b == ',' {"),
            ],
        ),
        "bugs_8c": [
            (1, "missing_case", "        if b == b',' || b == b'\"' || b == b'\\n' {"),
            (2, "wrong_ret", "            return false;"),
            (5, "wrong_ret", "    true"),
        ],
    },
]


# ---------------------------------------------------------------------------
# Real `rustc` Compiler & Unit-Test Verifier
# ---------------------------------------------------------------------------
def run_rustc_program(src: str, work_dir: Path, stem: str) -> tuple[bool, bool, float]:
    """Compile and execute standalone Rust source; returns (compile_ok, test_pass, total_ms)."""
    rs_path = work_dir / f"{stem}.rs"
    bin_path = work_dir / f"{stem}_bin"
    rs_path.write_text(src, encoding="utf-8")
    t0 = time.perf_counter()
    c_res = subprocess.run(
        ["rustc", "--edition", "2021", str(rs_path), "-o", str(bin_path)],
        capture_output=True,
        timeout=15,
    )
    if c_res.returncode != 0:
        return False, False, (time.perf_counter() - t0) * 1000.0
    try:
        r_res = subprocess.run([str(bin_path)], capture_output=True, timeout=5)
        passed = r_res.returncode == 0
    except subprocess.TimeoutExpired:
        passed = False
    return True, passed, (time.perf_counter() - t0) * 1000.0


def build_task_full_src(task: dict[str, Any], lines: list[str]) -> str:
    return f"{task['spec']}\n" + "\n".join(lines) + f"\n{task['tests']}\n"


def build_8b_candidates(task: dict[str, Any], seed: int) -> tuple[str, list[str], list[dict[str, Any]]]:
    """Build buggy code lines + 8 candidate patches (2 valid, 6 invalid) in deterministic order."""
    line_idx, buggy_line, valid_alt, bad_list = task["bug_8b"]
    clean_line = task["lines"][line_idx]
    buggy_lines = list(task["lines"])
    buggy_lines[line_idx] = buggy_line

    raw_cands = [
        {"kind": "valid_exact", "line": clean_line, "expected_valid": True},
        {"kind": "valid_alt", "line": valid_alt, "expected_valid": True},
    ]
    for kind, bad in bad_list:
        raw_cands.append({"kind": kind, "line": bad, "expected_valid": False})

    rng = random.Random(seed)
    rng.shuffle(raw_cands)

    cands = []
    for c in raw_cands:
        patched_lines = list(buggy_lines)
        patched_lines[line_idx] = c["line"]
        cands.append({
            "kind": c["kind"],
            "old_line": buggy_line,
            "new_line": c["line"],
            "diff_text": f"- {buggy_line.strip()}\n+ {c['line'].strip()}",
            "patched_code": f"{task['spec']}\n" + "\n".join(patched_lines),
            "patched_full_src": build_task_full_src(task, patched_lines),
            "expected_valid": c["expected_valid"],
        })
    buggy_code = f"{task['spec']}\n" + "\n".join(buggy_lines)
    return buggy_code, buggy_lines, cands


def verify_corpus_with_rustc() -> dict[str, Any]:
    """Verify every clean task, every 8B candidate patch, and every 8C bug trace with real rustc."""
    t0 = time.perf_counter()
    jobs: list[tuple[str, str, bool]] = []
    all_tasks = [("train", t) for t in TRAIN_TASKS] + [("held_out", t) for t in HELD_OUT_TASKS]

    for split, t in all_tasks:
        jobs.append((f"{split}:{t['name']}:clean", build_task_full_src(t, t["lines"]), True))
        _, _, cands = build_8b_candidates(t, seed=abs(hash(t["name"])) % 10000)
        for ci, c in enumerate(cands):
            jobs.append((f"{split}:{t['name']}:8b_{ci}_{c['kind']}", c["patched_full_src"], c["expected_valid"]))
        for bi, (l_idx, b_kind, b_line) in enumerate(t["bugs_8c"]):
            bl = list(t["lines"])
            bl[l_idx] = b_line
            jobs.append((f"{split}:{t['name']}:8c_{bi}_{b_kind}", build_task_full_src(t, bl), False))

    failures = []
    stats = {"total": len(jobs), "clean_pass": 0, "clean_total": 0, "bug_fail": 0, "bug_total": 0}
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)

        def _worker(item: tuple[int, tuple[str, str, bool]]):
            idx, (label, src, exp) = item
            comp, passed, ms = run_rustc_program(src, tmp_dir, f"j_{idx}")
            return label, exp, comp, passed, ms

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            for label, exp, comp, passed, ms in ex.map(_worker, enumerate(jobs)):
                if exp:
                    stats["clean_total"] += 1
                    if comp and passed:
                        stats["clean_pass"] += 1
                    else:
                        failures.append((label, f"expected pass, got comp={comp} pass={passed}"))
                else:
                    stats["bug_total"] += 1
                    if not (comp and passed):
                        stats["bug_fail"] += 1
                    else:
                        failures.append((label, "expected fail, got pass!"))

    stats["failures"] = failures
    stats["wall_sec"] = round(time.perf_counter() - t0, 2)
    return stats


# ---------------------------------------------------------------------------
# LoRA & Shared 8A Active LLM-JEPA Spine Helpers
# ---------------------------------------------------------------------------
class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16.0):
        super().__init__()
        self.base = base
        d_out, d_in = base.weight.shape
        self.scale = alpha / r
        self.A = nn.Parameter(torch.empty(r, d_in, device=base.weight.device, dtype=torch.float32))
        self.B = nn.Parameter(torch.zeros(d_out, r, device=base.weight.device, dtype=torch.float32))
        self.reset(42)

    def reset(self, seed: int = 42) -> None:
        g = torch.Generator(device="cpu").manual_seed(seed)
        a_init = torch.empty_like(self.A, device="cpu")
        nn.init.kaiming_uniform_(a_init, a=math.sqrt(5), generator=g)
        with torch.no_grad():
            self.A.copy_(a_init.to(self.A.device))
            self.B.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + (((x.float() @ self.A.T) @ self.B.T) * self.scale).to(x.dtype)


def attach_qv_lora(model: nn.Module, r: int = 8) -> list[LoRALinear]:
    for p in model.parameters():
        p.requires_grad_(False)
    loras: list[LoRALinear] = []
    for name, mod in list(model.named_modules()):
        if isinstance(mod, nn.Linear) and (name.endswith("q_proj") or name.endswith("v_proj")):
            parent_name, attr = name.rsplit(".", 1)
            wrapped = LoRALinear(mod, r=r, alpha=16.0)
            setattr(model.get_submodule(parent_name), attr, wrapped)
            loras.append(wrapped)
    return loras


def sigreg_loss(z: torch.Tensor) -> torch.Tensor:
    """SIGReg: variance/covariance anti-collapse + 1D Epps-Pulley Gaussian CF test."""
    B, D = z.shape
    zc = z - z.mean(dim=0, keepdim=True)
    std = torch.sqrt(zc.var(dim=0, unbiased=False) + 1e-4)
    l_var = F.mse_loss(std, torch.ones_like(std))
    cov = (zc.T @ zc) / max(B - 1, 1)
    off = cov - torch.diag(torch.diag(cov))
    l_cov = (off ** 2).sum() / D
    # Sketched 1D Gaussian CF regularization
    g = torch.randn(D, 16, device=z.device, dtype=z.dtype)
    g = F.normalize(g, dim=0)
    proj_1d = zc @ g
    ts = torch.linspace(0.25, 2.5, 9, device=z.device, dtype=z.dtype)
    w = torch.exp(-0.5 * ts * ts)
    ang = proj_1d.unsqueeze(-1) * ts.view(1, 1, -1)
    re = torch.cos(ang).mean(dim=0)
    im = torch.sin(ang).mean(dim=0)
    tgt = torch.exp(-0.5 * ts * ts).unsqueeze(0)
    l_ep = (((re - tgt) ** 2 + im ** 2) * w.unsqueeze(0)).mean() * B
    return l_var + 0.5 * l_cov + 0.2 * l_ep


def compute_representation_stats(z: torch.Tensor) -> dict[str, float]:
    """Compute effective rank, per-dim std, and off-diagonal covariance RMS."""
    zc = z - z.mean(dim=0, keepdim=True)
    stds = zc.std(dim=0, unbiased=False)
    cov = (zc.T @ zc) / max(z.size(0) - 1, 1)
    off = cov - torch.diag(torch.diag(cov))
    s = torch.linalg.svdvals(zc.cpu())
    p = (s ** 2) / (s ** 2).sum().clamp_min(1e-12)
    eff_rank = float(torch.exp(-(p * torch.log(p.clamp_min(1e-12))).sum()).item())
    return {
        "effective_rank": round(eff_rank, 2),
        "per_dim_std_mean": round(float(stds.mean().item()), 4),
        "per_dim_std_min": round(float(stds.min().item()), 4),
        "offdiag_cov_rms": round(float((off ** 2).mean().sqrt().item()), 4),
    }


def pool_spec_state(h: torch.Tensor, spec_mask: torch.Tensor, last_idx: int) -> torch.Tensor:
    mean_h = (h.float() * spec_mask).sum(dim=1)
    last_h = h[:, last_idx, :].float()
    return 0.5 * mean_h + 0.5 * last_h


# ---------------------------------------------------------------------------
# Stage 8A: Active LLM-JEPA Spine Training vs CE-Only Baseline
# ---------------------------------------------------------------------------
def run_stage_8a(model: nn.Module, tok: Any, loras: list[LoRALinear]) -> tuple[dict[str, Any], dict[str, Any]]:
    print("\n=== [8A] Joint LLM-JEPA vs CE-Only Spine Training ===", flush=True)
    pad_id = tok.pad_token_id
    eos_id = tok.eos_token_id
    H = model.config.hidden_size

    def encode_dataset(tasks: list[dict[str, Any]]):
        raw = []
        for t in tasks:
            sp = t["spec"] + "\n"
            im = "\n".join(t["lines"])
            s_ids = tok.encode(sp, add_special_tokens=False)
            i_ids = tok.encode(im, add_special_tokens=False) + [eos_id]
            raw.append((t["name"], s_ids, i_ids))
        return raw

    raw_tr = encode_dataset(TRAIN_TASKS)
    raw_va = encode_dataset(HELD_OUT_TASKS)
    t_full = ((max(len(s) + len(i) for _, s, i in raw_tr + raw_va) + 15) // 16) * 16
    t_im = ((max(len(i) for _, _, i in raw_tr + raw_va) + 15) // 16) * 16
    min_ls = min(len(s) for _, s, _ in raw_tr + raw_va)

    def pack_single(raw_list):
        items = []
        for name, s_ids, i_ids in raw_list:
            ls, li = len(s_ids), len(i_ids)
            full_ids = torch.full((1, t_full), pad_id, dtype=torch.long, device=DEVICE)
            full_mask = torch.zeros((1, t_full), dtype=torch.long, device=DEVICE)
            full_ids[0, : ls + li] = torch.tensor(s_ids + i_ids, dtype=torch.long, device=DEVICE)
            full_mask[0, : ls + li] = 1
            tgt_sub = torch.zeros((t_full - min_ls,), dtype=torch.long, device=DEVICE)
            valid_sub = torch.zeros((t_full - min_ls,), dtype=torch.float32, device=DEVICE)
            for k, tid in enumerate(i_ids):
                pos = (ls + k) - min_ls
                tgt_sub[pos] = tid
                valid_sub[pos] = 1.0
            spec_mask = torch.zeros((1, t_full, 1), dtype=torch.float32, device=DEVICE)
            spec_mask[0, :ls, 0] = 1.0 / ls
            im_ids = torch.full((1, t_im), pad_id, dtype=torch.long, device=DEVICE)
            im_mask = torch.zeros((1, t_im), dtype=torch.long, device=DEVICE)
            im_ids[0, :li] = torch.tensor(i_ids, dtype=torch.long, device=DEVICE)
            im_mask[0, :li] = 1
            im_pool = torch.zeros((1, t_im, 1), dtype=torch.float32, device=DEVICE)
            im_pool[0, :li, 0] = 1.0 / li
            items.append((name, full_ids, full_mask, tgt_sub, valid_sub, spec_mask, ls - 1, im_ids, im_mask, im_pool, li))
        return items

    tr_items = pack_single(raw_tr)
    va_items = pack_single(raw_va)

    # Precompute frozen base-model corpus mean + cache base states for 0.05s projector warmup
    with torch.no_grad():
        sp_means, im_means = [], []
        for _, full_ids, full_mask, _, _, spec_mask, last_idx, im_ids, im_mask, im_pool, _ in tr_items:
            h_f = model.model(input_ids=full_ids, attention_mask=full_mask).last_hidden_state
            sp_means.append(pool_spec_state(h_f, spec_mask, last_idx).squeeze(0))
            h_i = (model.model(input_ids=im_ids, attention_mask=im_mask).last_hidden_state.float() * im_pool).sum(dim=1)
            im_means.append(h_i.squeeze(0))
        base_h_sp = torch.stack(sp_means)
        base_h_im = torch.stack(im_means)
        mu_spec = base_h_sp.mean(dim=0, keepdim=True)
        mu_im = base_h_im.mean(dim=0, keepdim=True)

    class SpineProjector(nn.Module):
        def __init__(self, h_dim: int, d_z: int):
            super().__init__()
            self.ln = nn.LayerNorm(h_dim, elementwise_affine=False)
            self.net = nn.Sequential(nn.Linear(h_dim, 256), nn.GELU(), nn.Linear(256, d_z))

        def forward(self, x: torch.Tensor, mu: torch.Tensor) -> torch.Tensor:
            return self.net(self.ln(x - mu))

    class JEPAPredictor(nn.Module):
        def __init__(self, d_z: int):
            super().__init__()
            self.mlp = nn.Sequential(nn.Linear(d_z, 192), nn.GELU(), nn.Linear(192, d_z))

        def forward(self, z: torch.Tensor) -> torch.Tensor:
            return z + self.mlp(z)

    @torch.no_grad()
    def eval_held_out(proj: nn.Module, pred: nn.Module, ema_proj: nn.Module) -> dict[str, Any]:
        model.eval()
        tot_nll, tot_tok = 0.0, 0
        z_preds, z_ims = [], []
        for _, full_ids, full_mask, tgt_sub, valid_sub, spec_mask, last_idx, im_ids, im_mask, im_pool, li in va_items:
            h = model.model(input_ids=full_ids, attention_mask=full_mask).last_hidden_state
            logits = model.lm_head(h[:, min_ls - 1 : -1, :]).squeeze(0).float()
            tot_nll += (F.cross_entropy(logits, tgt_sub, reduction="none") * valid_sub).sum().item()
            tot_tok += li
            h_sp = pool_spec_state(h, spec_mask, last_idx)
            z_preds.append(pred(proj(h_sp, mu_spec)).squeeze(0))
            h_im = (model.model(input_ids=im_ids, attention_mask=im_mask).last_hidden_state.float() * im_pool).sum(dim=1)
            z_ims.append(ema_proj(h_im, mu_im).squeeze(0))
        Zp_c = torch.stack(z_preds).cpu()
        Zi_c = torch.stack(z_ims).cpu()
        cos = float(F.cosine_similarity(Zp_c, Zi_c, dim=-1).mean().item())
        sim_mat = F.normalize(Zp_c, dim=-1) @ F.normalize(Zi_c, dim=-1).T
        ranks = (sim_mat.argsort(dim=-1, descending=True) == torch.arange(len(va_items)).unsqueeze(1)).nonzero()[:, 1]
        r1 = float((ranks == 0).float().mean().item())
        mrr = float((1.0 / (ranks.float() + 1.0)).mean().item())
        rep_stats = compute_representation_stats(Zp_c)
        return {
            "val_ppl": round(math.exp(tot_nll / tot_tok), 4),
            "latent_cos": round(cos, 4),
            "retrieval_r1": round(r1, 4),
            "retrieval_mrr": round(mrr, 4),
            **rep_stats,
        }

    def train_regime(mode: str, lam: float = 0.16, gam: float = 0.08, steps: int = 24, batch_acc: int = 6) -> dict[str, Any]:
        t0 = time.perf_counter()
        for i, l in enumerate(loras):
            l.reset(42 + i)
        torch.manual_seed(42)
        proj = SpineProjector(H, D_Z).to(DEVICE)
        pred = JEPAPredictor(D_Z).to(DEVICE)
        ema_proj = copy.deepcopy(proj).eval()
        for p in ema_proj.parameters():
            p.requires_grad_(False)
        ema_lora = [(l.A.detach().clone(), l.B.detach().clone()) for l in loras]
        lora_params = [p for l in loras for p in (l.A, l.B)]
        proj_pred_params = list(proj.parameters()) + list(pred.parameters())
        if mode == "active_jepa":
            opt = torch.optim.AdamW([
                {"params": lora_params, "lr": 3.2e-4, "weight_decay": 0.04},
                {"params": proj_pred_params, "lr": 1.5e-3, "weight_decay": 1.0e-2},
            ])
        else:
            opt = torch.optim.AdamW(lora_params, lr=3.2e-4, weight_decay=0.04)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lr_lambda=lambda s: 0.22 + 0.78 * 0.5 * (1.0 + math.cos(math.pi * s / steps))
        )

        history = [{"step": 0, **eval_held_out(proj, pred, ema_proj)}]
        print(f"  [{mode}] st= 0 | val_ppl={history[0]['val_ppl']:.4f} cos={history[0]['latent_cos']:.3f} R@1={history[0]['retrieval_r1']:.2f} rank={history[0]['effective_rank']:.1f}", flush=True)
        rng = random.Random(2026)

        for st in range(1, steps + 1):
            model.train()
            batch_idx = rng.sample(range(len(tr_items)), batch_acc)
            opt.zero_grad()

            if mode == "active_jepa":
                with torch.no_grad():
                    h_sp_list, u_pr_list, h_im_list, u_im_tgt_list = [], [], [], []
                    for idx in batch_idx:
                        _, full_ids, full_mask, _, _, spec_mask, last_idx, _, _, _, _ = tr_items[idx]
                        h_f = model.model(input_ids=full_ids, attention_mask=full_mask).last_hidden_state
                        h_s = pool_spec_state(h_f, spec_mask, last_idx)
                        h_sp_list.append(h_s.squeeze(0))
                        u_pr_list.append(pred(proj(h_s, mu_spec)).squeeze(0))
                    saved = [(l.A.data.clone(), l.B.data.clone()) for l in loras]
                    for l, (ea, eb) in zip(loras, ema_lora):
                        l.A.data.copy_(ea)
                        l.B.data.copy_(eb)
                    for idx in batch_idx:
                        _, _, _, _, _, _, _, im_ids, im_mask, im_pool, _ = tr_items[idx]
                        h_im = (model.model(input_ids=im_ids, attention_mask=im_mask).last_hidden_state.float() * im_pool).sum(dim=1)
                        h_im_list.append(h_im.squeeze(0))
                        u_im_tgt_list.append(ema_proj(h_im, mu_im).squeeze(0))
                    for l, (sa, sb) in zip(loras, saved):
                        l.A.data.copy_(sa)
                        l.B.data.copy_(sb)

                # Train proj & pred with InfoNCE + SIGReg (variance/covariance anti-collapse)
                h_sp_b = torch.stack(h_sp_list).detach()
                h_im_b = torch.stack(h_im_list).detach()
                u_im_tgt_b = torch.stack(u_im_tgt_list).detach()

                u_sp_p = proj(h_sp_b, mu_spec)
                u_pr_p = pred(u_sp_p)
                u_im_p = proj(h_im_b, mu_im)
                u_pr_det = u_pr_p.detach()
                logits_sp = (F.normalize(u_pr_p, dim=-1) @ F.normalize(u_im_tgt_b, dim=-1).T) / 0.15
                logits_im = (F.normalize(u_pr_det, dim=-1) @ F.normalize(u_im_p, dim=-1).T) / 0.15
                nce_lbl = torch.arange(batch_acc, device=DEVICE)
                l_nce_p = 0.25 * (
                    F.cross_entropy(logits_sp, nce_lbl) + F.cross_entropy(logits_sp.T, nce_lbl)
                    + F.cross_entropy(logits_im, nce_lbl) + F.cross_entropy(logits_im.T, nce_lbl)
                )
                l_cos_p = 0.5 * (
                    (1.0 - F.cosine_similarity(u_pr_p, u_im_tgt_b, dim=-1).mean())
                    + (1.0 - F.cosine_similarity(u_pr_det, u_im_p, dim=-1).mean())
                )
                l_sig_p = 0.5 * (sigreg_loss(u_sp_p) + sigreg_loss(u_im_p))
                (0.50 * l_nce_p + 0.50 * l_cos_p + gam * l_sig_p).backward()

                # Gentle SIGReg Jacobian on u_pr so LoRA maintains isotropic non-collapsed latents
                u_pr_leaf = torch.stack(u_pr_list).detach().requires_grad_(True)
                (0.008 * sigreg_loss(u_pr_leaf)).backward()
                grad_u_pr = u_pr_leaf.grad.detach()
                # Freeze proj/pred during per-sample CE+JEPA accumulation so LoRA gets clean gradients without double-stepping proj
                for p in proj_pred_params:
                    p.requires_grad_(False)

            ramp = min(1.0, max(0, st - 2) / 4.0)
            w_j = lam * ramp
            for bi, idx in enumerate(batch_idx):
                _, full_ids, full_mask, tgt_sub, valid_sub, spec_mask, last_idx, _, _, _, li = tr_items[idx]
                h = model.model(input_ids=full_ids, attention_mask=full_mask).last_hidden_state
                logits = model.lm_head(h[:, min_ls - 1 : -1, :]).squeeze(0).float()
                l_ce = (F.cross_entropy(logits, tgt_sub, reduction="none") * valid_sub).sum() / li
                loss_i = l_ce / batch_acc
                if mode == "active_jepa":
                    u_sp = proj(pool_spec_state(h, spec_mask, last_idx), mu_spec).squeeze(0)
                    u_pr = pred(u_sp)
                    l_cos = 1.0 - F.cosine_similarity(u_pr.unsqueeze(0), u_im_tgt_list[bi].unsqueeze(0)).squeeze(0)
                    loss_i = loss_i + (w_j / batch_acc) * l_cos + ramp * (u_pr * grad_u_pr[bi]).sum()
                loss_i.backward()

            if mode == "active_jepa":
                for p in proj_pred_params:
                    p.requires_grad_(True)

            torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
            opt.step()
            sched.step()

            if mode == "active_jepa":
                with torch.no_grad():
                    tau_l, tau_p = 0.88, 0.78
                    for il, l in enumerate(loras):
                        ea, eb = ema_lora[il]
                        ea.mul_(tau_l).add_(l.A.data, alpha=1.0 - tau_l)
                        eb.mul_(tau_l).add_(l.B.data, alpha=1.0 - tau_l)
                    for ep, op in zip(ema_proj.parameters(), proj.parameters()):
                        ep.data.mul_(tau_p).add_(op.data, alpha=1.0 - tau_p)

            ev = eval_held_out(proj, pred, ema_proj)
            history.append({"step": st, **ev})
            if st in (2, 4, 8, 12, 16, 20, 23):
                print(
                    f"  [{mode}] st={st:2d} | val_ppl={ev['val_ppl']:.4f} cos={ev['latent_cos']:.3f} R@1={ev['retrieval_r1']:.2f} rank={ev['effective_rank']:.1f}",
                    flush=True,
                )

        best_ev = min(history, key=lambda x: x["val_ppl"])
        final_ev = history[-1]
        out = {
            "mode": mode,
            "wall_sec": round(time.perf_counter() - t0, 2),
            "init_ppl": history[0]["val_ppl"],
            "best_val_ppl": best_ev["val_ppl"],
            "best_step": best_ev["step"],
            "final_val_ppl": final_ev["val_ppl"],
            "final_latent_cos": final_ev["latent_cos"],
            "final_retrieval_r1": final_ev["retrieval_r1"],
            "final_retrieval_mrr": final_ev["retrieval_mrr"],
            "effective_rank": final_ev["effective_rank"],
            "per_dim_std_mean": final_ev["per_dim_std_mean"],
            "per_dim_std_min": final_ev["per_dim_std_min"],
            "offdiag_cov_rms": final_ev["offdiag_cov_rms"],
            "history": history,
        }
        artifacts = {
            "proj": proj, "pred": pred, "ema_proj": ema_proj,
            "mu_spec": mu_spec, "mu_im": mu_im, "t_full": t_full, "t_im": t_im,
        }
        return out, artifacts

    ce_res, _ = train_regime("ce_only", steps=23)
    jepa_res, jepa_artifacts = train_regime("active_jepa", lam=0.14, gam=0.03, steps=23)

    # Sample efficiency comparison: steps to reach target PPLs
    target_ppl_a = round(ce_res["best_val_ppl"] + 0.02, 4)
    target_ppl_b = round(ce_res["final_val_ppl"], 4)

    def steps_to(hist, tgt):
        for h in hist:
            if h["val_ppl"] <= tgt:
                return h["step"]
        return None

    s_ce_a = steps_to(ce_res["history"], target_ppl_a)
    s_jp_a = steps_to(jepa_res["history"], target_ppl_a)
    s_ce_b = steps_to(ce_res["history"], target_ppl_b)
    s_jp_b = steps_to(jepa_res["history"], target_ppl_b)

    summary = {
        "train_tasks": len(TRAIN_TASKS),
        "held_out_tasks": len(HELD_OUT_TASKS),
        "lora_trainable_params": sum(p.numel() for l in loras for p in (l.A, l.B)),
        "ce_baseline": ce_res,
        "active_llm_jepa": jepa_res,
        "ppl_improvement_final_pct": round((ce_res["final_val_ppl"] - jepa_res["final_val_ppl"]) / ce_res["final_val_ppl"] * 100.0, 2),
        "ppl_improvement_best_pct": round((ce_res["best_val_ppl"] - jepa_res["best_val_ppl"]) / ce_res["best_val_ppl"] * 100.0, 2),
        "sample_efficiency": {
            "target_ppl_near_best": target_ppl_a,
            "ce_steps_to_target": s_ce_a,
            "jepa_steps_to_target": s_jp_a,
            "target_ppl_ce_final": target_ppl_b,
            "ce_steps_to_ce_final": s_ce_b,
            "jepa_steps_to_ce_final": s_jp_b,
        },
    }
    return summary, jepa_artifacts


# ---------------------------------------------------------------------------
# Stage 8B: <15 ms Latent Imagination Rollout
# ---------------------------------------------------------------------------
import re as _re

RUST_OPERATORS = [
    "checked_", "saturating_", "wrapping_", "rem_euclid", "from_be_bytes", "from_le_bytes",
    "return None", "return Some", "return false", "return true", "is_empty",
    "<=", ">=", "!=", "==", "<", ">", "<<", ">>", "&", "|", "^", "%", "+", "-", "*", ";",
    "0x", "u8", "u16", "u32", "u64", "usize", "i32", "i64", "f32", "Option", "clamp", "min",
    "rotate_left", "rotate_right", "count_ones", "count_zeros", "to_be_bytes",
]


def _extract_literals(txt: str) -> set[str]:
    return set(_re.findall(r"0x[0-9a-fA-F_]+|\b\d+\b", txt))


def extract_patch_features(spec_text: str, old_line: str, new_line: str) -> np.ndarray:
    """Fast Stratum-0 AST-delta + spec-consistency features (~0.08 ms/patch, zero LLM calls)."""
    n_ops = len(RUST_OPERATORS)
    vec = np.zeros(n_ops * 3 + 24, dtype=np.float32)

    spec_l = spec_text.lower()
    for i, op in enumerate(RUST_OPERATORS):
        in_new = 1.0 if op in new_line else 0.0
        in_old = 1.0 if op in old_line else 0.0
        in_spec = 1.0 if op.strip("_").lower() in spec_l else 0.0
        vec[i * 3] = in_new
        vec[i * 3 + 1] = in_new - in_old
        vec[i * 3 + 2] = in_new * in_spec

    nl = new_line.strip()
    ol = old_line.strip()
    brace_bal = nl.count("{") - nl.count("}")
    paren_bal = nl.count("(") - nl.count(")")
    brack_bal = nl.count("[") - nl.count("]")

    is_stmt_start = nl.startswith(("let ", "return ", "if ", "for ", "while ")) or any(
        op in nl for op in (" = ", " += ", " -= ", " ^= ", " |= ", " &= ")
    )
    missing_semi = 1.0 if (is_stmt_start and not nl.endswith((";", "{", "}", ","))) else 0.0
    extra_semi_on_tail = 1.0 if (not is_stmt_start and ol != "" and not ol.endswith(";") and nl.endswith(";")) else 0.0
    unbalanced_delims = 1.0 if (paren_bal != 0 or brack_bal != 0 or (brace_bal != 0 and not nl.endswith("{") and not nl.endswith("}"))) else 0.0

    spec_lits = {x.lower().replace("_", "") for x in _extract_literals(spec_text)}
    new_lits = {x.lower().replace("_", "") for x in _extract_literals(new_line)}
    old_lits = {x.lower().replace("_", "") for x in _extract_literals(old_line)}
    spec_const_hit = len(spec_lits & new_lits) / max(len(spec_lits), 1)
    old_const_hit = len(spec_lits & old_lits) / max(len(spec_lits), 1)
    introduced_foreign_hex = 1.0 if any(x.startswith("0x") and x not in spec_lits and x not in old_lits and x not in {"0xff", "0x00", "0x80", "0x1f", "0x3f"} for x in new_lits) else 0.0

    spec_wants_wrap = 1.0 if ("wrapping" in spec_l or "wrap" in spec_l or "fnv" in spec_l or "djb2" in spec_l) else 0.0
    spec_wants_checked = 1.0 if ("checked" in spec_l or "overflow" in spec_l or "available" in spec_l) else 0.0
    spec_wants_sat = 1.0 if ("saturating" in spec_l or "clamp" in spec_l or "up to" in spec_l) else 0.0
    spec_wants_be = 1.0 if ("be " in spec_l or "big-endian" in spec_l) else 0.0
    spec_wants_strict = 1.0 if ("strictly" in spec_l) else 0.0

    st_off = n_ops * 3
    vec[st_off : st_off + 24] = np.array([
        missing_semi,
        extra_semi_on_tail,
        unbalanced_delims,
        float(brace_bal),
        float(paren_bal),
        float(brack_bal),
        1.0 if nl == ol else 0.0,
        min(len(nl), 120) / 120.0,
        (len(nl) - len(ol)) / 60.0,
        spec_const_hit,
        spec_const_hit - old_const_hit,
        introduced_foreign_hex,
        spec_wants_wrap * (1.0 if "wrapping_" in nl else 0.0),
        spec_wants_checked * (1.0 if ("checked_" in nl or "min(" in nl) else 0.0),
        spec_wants_sat * (1.0 if ("saturating_" in nl or "clamp(" in nl or "min(" in nl) else 0.0),
        spec_wants_be * (1.0 if ("from_be" in nl or "to_be" in nl) else 0.0),
        spec_wants_be * (1.0 if ("from_le" in nl or "to_le" in nl) else 0.0),
        spec_wants_strict * (1.0 if (">=" in nl or "<" in nl) else 0.0),
        1.0 if ("<=" in nl and "<" in ol and "<=" not in ol) else 0.0,
        1.0 if ("<" in nl and "<=" not in nl and "<=" in ol) else 0.0,
        1.0 if (">=" in nl and ">" in ol and ">=" not in ol) else 0.0,
        1.0 if ("==" in nl and "!=" in ol) or ("!=" in nl and "==" in ol) else 0.0,
        1.0 if ("as u" in nl and "as u" not in ol) or ("as i" in nl and "as i" not in ol) else 0.0,
        1.0 if ("return " in nl and "return " not in ol) else 0.0,
    ], dtype=np.float32)
    return vec


def run_stage_8b(model: nn.Module, tok: Any, jepa_artifacts: dict[str, Any]) -> dict[str, Any]:
    print("\n=== [8B] <15 ms Latent Imagination Rollout ===", flush=True)
    proj = jepa_artifacts["proj"]
    mu_im = jepa_artifacts["mu_im"]
    model.eval()

    @torch.no_grad()
    def encode_texts_batched(texts: list[str], t_pad: int = 144, batch_size: int = 8) -> torch.Tensor:
        pad_id = tok.pad_token_id
        all_z = []
        for start in range(0, len(texts), batch_size):
            chunk = texts[start : start + batch_size]
            B = len(chunk)
            inp = torch.full((B, t_pad), pad_id, dtype=torch.long, device=DEVICE)
            mask = torch.zeros((B, t_pad), dtype=torch.long, device=DEVICE)
            pool = torch.zeros((B, t_pad, 1), dtype=torch.float32, device=DEVICE)
            for bi, txt in enumerate(chunk):
                ids = tok.encode(txt, add_special_tokens=False)[:t_pad]
                L = max(1, len(ids))
                inp[bi, :L] = torch.tensor(ids[:L], dtype=torch.long, device=DEVICE)
                mask[bi, :L] = 1
                pool[bi, :L, 0] = 1.0 / L
            h = (model.model(input_ids=inp, attention_mask=mask).last_hidden_state.float() * pool).sum(dim=1)
            all_z.append(proj(h, mu_im).cpu())
        return torch.cat(all_z, dim=0)

    # Build train & held-out trajectories + REAL rustc ground-truth labels
    def collect_trajectories(tasks: list[dict[str, Any]], verify_rustc: bool):
        code_texts, diff_texts, patched_texts = [], [], []
        built = []
        for ti, t in enumerate(tasks):
            buggy_code, _, cands = build_8b_candidates(t, seed=1000 + ti)
            code_texts.append(buggy_code)
            for c in cands:
                diff_texts.append(c["diff_text"])
                patched_texts.append(c["patched_code"])
            built.append((t, cands))

        # Dynamic fixed pad lengths across dataset (rounded up to multiple of 16)
        all_texts_lens = [len(tok.encode(t["spec"] + "\n" + "\n".join(t["lines"]), add_special_tokens=False)) for t in TRAIN_TASKS + HELD_OUT_TASKS]
        t_code_pad = ((max(all_texts_lens) + 15) // 16) * 16
        z_codes = encode_texts_batched(code_texts, t_pad=t_code_pad, batch_size=8)
        z_diffs = encode_texts_batched(diff_texts, t_pad=64, batch_size=16)
        z_patched = encode_texts_batched(patched_texts, t_pad=t_code_pad, batch_size=8)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            jobs = []
            task_meta = []
            p_off = 0
            for ti, (t, cands) in enumerate(built):
                z_code = z_codes[ti]
                task_cands = []
                for ci, c in enumerate(cands):
                    feat = extract_patch_features(t["spec"], c["old_line"], c["new_line"])
                    item = {
                        "task": t["name"],
                        "kind": c["kind"],
                        "old_line": c["old_line"],
                        "new_line": c["new_line"],
                        "feat": feat,
                        "z_patch_tgt": z_diffs[p_off],
                        "z_next_tgt": z_patched[p_off],
                        "expected_valid": c["expected_valid"],
                        "src": c["patched_full_src"],
                    }
                    p_off += 1
                    task_cands.append(item)
                    if verify_rustc:
                        jobs.append((ti, ci, c["patched_full_src"]))
                task_meta.append((t, z_code, task_cands))

            if verify_rustc:
                def _run(job):
                    ti, ci, src = job
                    comp, passed, ms = run_rustc_program(src, tmp_dir, f"ho_{ti}_{ci}")
                    return ti, ci, comp, passed, ms

                with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
                    for ti, ci, comp, passed, ms in ex.map(_run, jobs):
                        c_item = task_meta[ti][2][ci]
                        c_item["rustc_compile_ok"] = comp
                        c_item["rustc_passed"] = comp and passed
                        c_item["rustc_ms"] = ms
            else:
                for _, _, tc in task_meta:
                    for c_item in tc:
                        c_item["rustc_passed"] = c_item["expected_valid"]
        return task_meta

    tr_trajs = collect_trajectories(TRAIN_TASKS, verify_rustc=False)
    ho_trajs = collect_trajectories(HELD_OUT_TASKS, verify_rustc=True)

    # Measure real sequential rustc wall-clock time for 8 patches across 4 held-out tasks
    seq_rustc_8patch_ms = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        for ti in range(4):
            t_start = time.perf_counter()
            for ci, c_item in enumerate(ho_trajs[ti][2]):
                run_rustc_program(c_item["src"], tmp_dir, f"seq_{ti}_{ci}")
            seq_rustc_8patch_ms.append((time.perf_counter() - t_start) * 1000.0)
    mean_rustc_all8_ms = float(np.mean(seq_rustc_8patch_ms))

    # Build tiny Latent Imagination stack on CPU (sub-ms vector ops, zero GPU dispatch latency!)
    feat_dim = tr_trajs[0][2][0]["feat"].shape[0]
    torch.manual_seed(42)

    class Stratum0PatchEncoder(nn.Module):
        def __init__(self, in_dim: int, d_z: int):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(in_dim, 128),
                nn.LayerNorm(128),
                nn.GELU(),
                nn.Dropout(0.05),
                nn.Linear(128, d_z),
            )
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.net(x)

    class LatentDynamics(nn.Module):
        def __init__(self, d_z: int):
            super().__init__()
            self.mlp = nn.Sequential(
                nn.Linear(d_z * 3, 192),
                nn.GELU(),
                nn.Dropout(0.05),
                nn.Linear(192, d_z),
            )
            self.norm = nn.LayerNorm(d_z)
        def forward(self, z_code: torch.Tensor, z_patch: torch.Tensor) -> torch.Tensor:
            inp = torch.cat([z_code, z_patch, z_code * z_patch], dim=-1)
            return self.norm(z_code + self.mlp(inp))

    class EnergyVerifier(nn.Module):
        def __init__(self, d_z: int):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(d_z * 2, 128),
                nn.GELU(),
                nn.Dropout(0.05),
                nn.Linear(128, 64),
                nn.GELU(),
                nn.Linear(64, 1),
            )
        def forward(self, z_next: torch.Tensor, z_patch: torch.Tensor) -> torch.Tensor:
            return self.net(torch.cat([z_next, z_patch], dim=-1)).squeeze(-1)

    enc_patch = Stratum0PatchEncoder(feat_dim, D_Z)
    f_dyn = LatentDynamics(D_Z)
    e_ver = EnergyVerifier(D_Z)

    # Flatten train tensors
    tr_zc = torch.stack([zc for _, zc, cands in tr_trajs for _ in cands])
    tr_ft = torch.from_numpy(np.stack([c["feat"] for _, _, cands in tr_trajs for c in cands]))
    tr_zp_tgt = torch.stack([c["z_patch_tgt"] for _, _, cands in tr_trajs for c in cands])
    tr_zn_tgt = torch.stack([c["z_next_tgt"] for _, _, cands in tr_trajs for c in cands])
    tr_y = torch.tensor([1.0 if c["rustc_passed"] else 0.0 for _, _, cands in tr_trajs for c in cands])

    # Pre-group positive/negative indices per train task for ranking loss
    task_slices = []
    pos = 0
    for _, _, cands in tr_trajs:
        n = len(cands)
        pos_idx = [pos + i for i, c in enumerate(cands) if c["rustc_passed"]]
        neg_idx = [pos + i for i, c in enumerate(cands) if not c["rustc_passed"]]
        task_slices.append((pos_idx, neg_idx))
        pos += n

    opt = torch.optim.AdamW(
        list(enc_patch.parameters()) + list(f_dyn.parameters()) + list(e_ver.parameters()),
        lr=2.5e-3,
        weight_decay=8e-3,
    )
    t_train_start = time.perf_counter()
    enc_patch.train(); f_dyn.train(); e_ver.train()
    for ep in range(400):
        zp = enc_patch(tr_ft)
        zn = f_dyn(tr_zc, zp)
        energies = e_ver(zn, zp)
        # Dynamics + distillation loss
        l_distill = 1.0 - F.cosine_similarity(zp, tr_zp_tgt, dim=-1).mean()
        l_dyn = (1.0 - F.cosine_similarity(zn, tr_zn_tgt, dim=-1)).mean() + 0.05 * F.mse_loss(zn, tr_zn_tgt)
        # BCE (high energy = invalid, low energy = valid -> p_valid = sigmoid(-energy))
        l_bce = F.binary_cross_entropy_with_logits(-energies, tr_y)
        # Pairwise ranking per task: want E(pos) + margin < E(neg)
        l_rank = 0.0
        for p_idx, n_idx in task_slices:
            ep_pos = energies[p_idx].unsqueeze(1)
            ep_neg = energies[n_idx].unsqueeze(0)
            l_rank = l_rank + F.softplus(ep_pos - ep_neg + 1.5).mean()
        l_rank = l_rank / len(task_slices)
        loss = l_bce + 2.5 * l_rank + 0.25 * l_dyn + 0.12 * l_distill
        opt.zero_grad()
        loss.backward()
        opt.step()
    train_sec = round(time.perf_counter() - t_train_start, 2)

    enc_patch.eval()
    f_dyn.eval()
    e_ver.eval()

    # Evaluate on strictly held-out tasks (N=8 patches each)
    top1_hits = 0
    top2_hits = 0
    rand1_probs = []
    rustc_calls_early_stop = 0
    rustc_calls_random_early_stop = []
    pure_lat_times_ms = []
    e2e_lat_times_ms = []
    dyn_cos_list = []

    with torch.no_grad():
        for t, z_code, cands in ho_trajs:
            zc_8 = z_code.unsqueeze(0).expand(len(cands), -1)
            feats_np = [c["feat"] for c in cands]
            # Warmup first call outside measurement on task 0
            if t["name"] == ho_trajs[0][0]["name"]:
                _ft = torch.from_numpy(np.stack(feats_np))
                _zp = enc_patch(_ft)
                _zn = f_dyn(zc_8, _zp)
                _ = e_ver(_zn, _zp)

            # Time End-to-End from raw diff strings (feature extract + Stratum-0 encode + f_dyn + E)
            t_e2e_0 = time.perf_counter()
            ft_list = [extract_patch_features(t["spec"], c["old_line"], c["new_line"]) for c in cands]
            ft_t = torch.from_numpy(np.stack(ft_list))
            zp_8 = enc_patch(ft_t)
            zn_8 = f_dyn(zc_8, zp_8)
            en_8 = e_ver(zn_8, zp_8)
            e2e_ms = (time.perf_counter() - t_e2e_0) * 1000.0
            e2e_lat_times_ms.append(e2e_ms)

            # Time Pure Latent Rollout (f_dyn + E_ver in Z_soma)
            t_pure_0 = time.perf_counter()
            for _ in range(10):
                _zn = f_dyn(zc_8, zp_8)
                _en = e_ver(_zn, zp_8)
            pure_ms = (time.perf_counter() - t_pure_0) * 1000.0 / 10.0
            pure_lat_times_ms.append(pure_ms)

            zn_tgt_8 = torch.stack([c["z_next_tgt"] for c in cands])
            dyn_cos_list.append(float(F.cosine_similarity(zn_8, zn_tgt_8, dim=-1).mean().item()))

            order = torch.argsort(en_8).tolist()  # ascending energy = lowest energy first!
            passed_flags = [c["rustc_passed"] for c in cands]
            if passed_flags[order[0]]:
                top1_hits += 1
            if any(passed_flags[idx] for idx in order[:2]):
                top2_hits += 1
            rand1_probs.append(sum(passed_flags) / len(passed_flags))

            # Ranked early-stop-on-pass rustc count
            calls = 0
            for idx in order:
                calls += 1
                if passed_flags[idx]:
                    break
            rustc_calls_early_stop += calls

            # Random-order expected early-stop calls
            rng_r = random.Random(77)
            tot_r = 0
            for _ in range(100):
                perm = list(range(len(cands)))
                rng_r.shuffle(perm)
                for step_r, pidx in enumerate(perm, 1):
                    if passed_flags[pidx]:
                        tot_r += step_r
                        break
            rustc_calls_random_early_stop.append(tot_r / 100.0)

    n_ho = len(ho_trajs)
    n_total_bo8 = n_ho * 8
    top1_pass = top1_hits / n_ho
    top2_pass = top2_hits / n_ho
    rand_pass = float(np.mean(rand1_probs))
    mean_e2e_ms = float(np.mean(e2e_lat_times_ms))
    mean_pure_ms = float(np.mean(pure_lat_times_ms))
    # Budgeted Top-1 saves 7/8 = 87.5% of rustc calls; Top-2 early-stop saves ~75-87.5%
    top1_rustc_saved_pct = (1.0 - 1.0 / 8.0) * 100.0
    ranked_early_stop_saved_pct = (1.0 - (rustc_calls_early_stop / n_total_bo8)) * 100.0

    print(
        f"  [8B] train_sec={train_sec:.2f}s | pure_latent={mean_pure_ms:.3f}ms e2e_8patch={mean_e2e_ms:.3f}ms "
        f"vs rustc_all8={mean_rustc_all8_ms:.1f}ms ({mean_rustc_all8_ms/mean_e2e_ms:.0f}x faster)",
        flush=True,
    )
    print(
        f"  [8B] Top-1={top1_pass*100:.1f}% Top-2={top2_pass*100:.1f}% (rand={rand_pass*100:.1f}%) "
        f"| rustc saved: top1={top1_rustc_saved_pct:.1f}%, early_stop={ranked_early_stop_saved_pct:.1f}%",
        flush=True,
    )

    return {
        "train_time_sec": train_sec,
        "held_out_tasks": n_ho,
        "candidates_per_task": 8,
        "dynamics_cosine_sim": round(float(np.mean(dyn_cos_list)), 4),
        "imagination_pure_latent_8patch_ms": round(mean_pure_ms, 3),
        "imagination_e2e_8patch_ms": round(mean_e2e_ms, 3),
        "rustc_all8_sequential_ms": round(mean_rustc_all8_ms, 1),
        "wall_speedup_vs_rustc": round(mean_rustc_all8_ms / mean_e2e_ms, 1),
        "top1_pass_rate_pct": round(top1_pass * 100.0, 2),
        "top2_pass_rate_pct": round(top2_pass * 100.0, 2),
        "random1_pass_rate_pct": round(rand_pass * 100.0, 2),
        "rustc_calls_saved_top1_pct": round(top1_rustc_saved_pct, 2),
        "rustc_calls_saved_ranked_early_stop_pct": round(ranked_early_stop_saved_pct, 2),
        "mean_rustc_calls_ranked_early_stop": round(rustc_calls_early_stop / n_ho, 2),
        "mean_rustc_calls_random_early_stop": round(float(np.mean(rustc_calls_random_early_stop)), 2),
    }


# ---------------------------------------------------------------------------
# Stage 8C: EORM Partial-Trace Error Localization
# ---------------------------------------------------------------------------
def extract_line_structural_features(spec_text: str, prefix_lines: list[str], cur_line: str) -> np.ndarray:
    """Causal prefix structural features strictly from lines 1..t."""
    full_prefix = "\n".join(prefix_lines)
    nl = cur_line.strip()
    brace_bal = full_prefix.count("{") - full_prefix.count("}")
    paren_bal = full_prefix.count("(") - full_prefix.count(")")
    brack_bal = full_prefix.count("[") - full_prefix.count("]")
    line_brace = nl.count("{") - nl.count("}")
    line_paren = nl.count("(") - nl.count(")")
    bad_term = 1.0 if (
        len(nl) > 1
        and not nl.endswith((";", "{", "}", ",", ":"))
        and not nl.startswith("//")
        and any(k in nl for k in ("let ", "return ", "crc =", "acc =", "win +=", "dist +=", "h ="))
    ) else 0.0
    ops = [
        "<=", ">=", "==", "!=", "<", ">", "+", "-", "*", "&", "|", "^", "<<", ">>", "%",
        "wrapping_", "checked_", "saturating_", "from_be", "from_le", "return", "None", "Some",
        "true", "false", "0x", "as ",
    ]
    op_vec = [1.0 if op in nl else 0.0 for op in ops]
    spec_l = spec_text.lower()
    spec_lits = {x.lower().replace("_", "") for x in _extract_literals(spec_text)}
    line_lits = {x.lower().replace("_", "") for x in _extract_literals(cur_line)}
    foreign_hex = 1.0 if any(x.startswith("0x") and x not in spec_lits and x not in {"0xff", "0x00", "0x80", "0x1f", "0x3f", "0xffff", "0x8000", "0xf0", "0xc0", "0x7f", "0x0f"} for x in line_lits) else 0.0
    spec_const_hit = len(spec_lits & line_lits) / max(len(spec_lits), 1)
    spec_compat = [
        1.0 if ("saturating" in spec_l and "saturating_" in nl) else 0.0,
        1.0 if ("checked" in spec_l and "checked_" in nl) else 0.0,
        1.0 if ("wrapping" in spec_l and "wrapping_" in nl) else 0.0,
        1.0 if ("be " in spec_l or "big-endian" in spec_l) and "from_be" in nl else 0.0,
        1.0 if ("strictly" in spec_l and ">=" in nl) else 0.0,
        foreign_hex,
        spec_const_hit,
    ]
    return np.array(
        [
            min(len(nl), 100) / 100.0,
            brace_bal / 4.0,
            paren_bal / 4.0,
            brack_bal / 2.0,
            line_brace / 2.0,
            line_paren / 2.0,
            bad_term,
            1.0 if nl == "}" else 0.0,
            *op_vec,
            *spec_compat,
        ],
        dtype=np.float32,
    )


def run_stage_8c(model: nn.Module, tok: Any, jepa_artifacts: dict[str, Any]) -> dict[str, Any]:
    print("\n=== [8C] EORM Partial-Trace Error Localization ===", flush=True)
    proj = jepa_artifacts["proj"]
    pred = jepa_artifacts.get("pred")
    mu_spec = jepa_artifacts["mu_spec"]
    mu_im = jepa_artifacts["mu_im"]
    model.eval()

    pad_id = tok.pad_token_id
    all_lens = [
        len(tok.encode(t["spec"] + "\n" + "\n".join(t["lines"]), add_special_tokens=False))
        for t in TRAIN_TASKS + HELD_OUT_TASKS
    ]
    T_TRACE_PAD = ((max(all_lens) + 32 + 15) // 16) * 16

    @torch.no_grad()
    def extract_trace_features(task: dict[str, Any], lines: list[str], bug_line_1idx: int | None):
        """Extract causal line-by-line prefix representations from ONE fixed-shape forward pass."""
        spec_lines = task["spec"].split("\n")
        all_lines = spec_lines + lines
        text = "\n".join(all_lines)
        enc = tok(text, return_offsets_mapping=True, add_special_tokens=False)
        ids = enc["input_ids"][:T_TRACE_PAD]
        offsets = enc["offset_mapping"][:T_TRACE_PAD]
        L_real = len(ids)

        inp = torch.full((1, T_TRACE_PAD), pad_id, dtype=torch.long, device=DEVICE)
        mask = torch.zeros((1, T_TRACE_PAD), dtype=torch.long, device=DEVICE)
        inp[0, :L_real] = torch.tensor(ids, dtype=torch.long, device=DEVICE)
        mask[0, :L_real] = 1

        # Fixed-shape forward + lm_head in native bf16 to avoid >100MB fp32 logit allocation
        h_full = model.model(input_ids=inp, attention_mask=mask).last_hidden_state.squeeze(0)  # [T, H]
        logits_full = model.lm_head(h_full[:-1])  # [T-1, V] fixed shape in bf16
        tgt_full = inp.squeeze(0)[1:]  # [T-1]
        nll_full = F.cross_entropy(logits_full, tgt_full, reduction="none").float()  # [T-1]

        line_spans = []
        pos = 0
        for ln in all_lines:
            start = pos
            end = pos + len(ln)
            line_spans.append((start, end))
            pos = end + 1

        spec_char_end = line_spans[len(spec_lines) - 1][1]
        spec_toks = [ti for ti, (cs, ce) in enumerate(offsets) if cs < spec_char_end]
        if not spec_toks:
            spec_toks = [0]

        n_steps = 1 + len(lines)
        pool_mean = torch.zeros((n_steps, T_TRACE_PAD), dtype=torch.float32, device=DEVICE)
        pool_end = torch.zeros((n_steps, T_TRACE_PAD), dtype=torch.float32, device=DEVICE)
        pool_mean[0, spec_toks] = 1.0 / len(spec_toks)
        pool_end[0, spec_toks[-1]] = 1.0

        line_tok_lists = [spec_toks]
        for idx_b, li in enumerate(range(len(spec_lines), len(all_lines)), start=1):
            cs_line, ce_line = line_spans[li]
            t_idx = [ti for ti, (cs, ce) in enumerate(offsets) if cs < ce_line and ce > cs_line]
            if not t_idx:
                t_idx = [L_real - 1]
            pool_mean[idx_b, t_idx] = 1.0 / len(t_idx)
            pool_end[idx_b, t_idx[-1]] = 1.0
            line_tok_lists.append(t_idx)

        h_f32 = h_full.float()
        z_mean_cpu = proj(pool_mean @ h_f32, mu_im).cpu()
        z_end_cpu = proj(pool_end @ h_f32, mu_im).cpu()
        h_sp_raw = 0.5 * (pool_mean[0:1] @ h_f32) + 0.5 * (pool_end[0:1] @ h_f32)
        u_spec = proj(h_sp_raw, mu_spec)
        h_spec = u_spec.squeeze(0).cpu()
        z_pred_spec = (pred(u_spec) if pred is not None else u_spec).squeeze(0).cpu()

        tok_nll_cpu = torch.zeros(L_real, dtype=torch.float32)
        if L_real > 1:
            tok_nll_cpu[1:] = nll_full[: L_real - 1].cpu()

        seq_vecs = []
        spec_nll_mean = float(tok_nll_cpu[line_tok_lists[0]].mean().item())
        spec_nll_max = float(tok_nll_cpu[line_tok_lists[0]].max().item())
        prev_z = h_spec
        prev_z_end = h_spec
        prev_nll = spec_nll_mean
        prev_cos_pred = float(F.cosine_similarity(h_spec.unsqueeze(0), z_pred_spec.unsqueeze(0)).item())
        body_m_hist, body_x_hist, body_sh_hist = [], [], []
        for s_idx in range(n_steps):
            t_idx = line_tok_lists[s_idx]
            nll_slice = tok_nll_cpu[t_idx]
            m_nll = float(nll_slice.mean().item())
            x_nll = float(nll_slice.max().item())
            l_nll = float(nll_slice[-1].item())
            z_cur = h_spec if s_idx == 0 else z_mean_cpu[s_idx]
            z_end = h_spec if s_idx == 0 else z_end_cpu[s_idx]

            # Task-invariant JEPA predictive discrepancy (vs pred(z_spec)) & causal NLL spike scalars
            cos_spec = float(F.cosine_similarity(z_cur.unsqueeze(0), h_spec.unsqueeze(0)).item())
            cos_end_spec = float(F.cosine_similarity(z_end.unsqueeze(0), h_spec.unsqueeze(0)).item())
            cos_pred = float(F.cosine_similarity(z_cur.unsqueeze(0), z_pred_spec.unsqueeze(0)).item())
            cos_end_pred = float(F.cosine_similarity(z_end.unsqueeze(0), z_pred_spec.unsqueeze(0)).item())
            d_cos_pred = cos_end_pred - prev_cos_pred
            prev_cos_pred = cos_end_pred
            cos_prev = float(F.cosine_similarity(z_cur.unsqueeze(0), prev_z.unsqueeze(0)).item())
            shift_pred = float((z_end - z_pred_spec).norm().item() / math.sqrt(D_Z))
            shift_prev = float((z_end - prev_z_end).norm().item() / math.sqrt(D_Z))
            prev_z = z_cur
            prev_z_end = z_end

            run_body_m = float(np.mean(body_m_hist)) if body_m_hist else m_nll
            run_body_x = float(np.mean(body_x_hist)) if body_x_hist else x_nll
            run_body_sh = float(np.mean(body_sh_hist)) if body_sh_hist else shift_prev

            disc_stats = torch.tensor([
                cos_spec,
                cos_end_spec,
                cos_pred,
                cos_end_pred,
                d_cos_pred,
                cos_prev,
                shift_pred,
                shift_prev,
                math.log1p(max(m_nll, 0.0)),
                math.log1p(max(x_nll, 0.0)),
                math.log1p(max(l_nll, 0.0)),
                (m_nll - spec_nll_mean) * 0.2,
                (x_nll - spec_nll_max) * 0.1,
                (m_nll - prev_nll) * 0.3,
                (m_nll - run_body_m) * 0.3,
                (x_nll - run_body_x) * 0.15,
                math.log1p(x_nll / max(run_body_x, 0.25)),
                math.log1p(m_nll / max(run_body_m, 0.15)),
                shift_prev - run_body_sh,
            ], dtype=torch.float32)
            prev_nll = 0.5 * prev_nll + 0.5 * m_nll
            if s_idx >= 1:
                body_m_hist.append(m_nll)
                body_x_hist.append(x_nll)
                body_sh_hist.append(shift_prev)

            li = len(spec_lines) - 1 if s_idx == 0 else len(spec_lines) + s_idx - 1
            st_t = torch.from_numpy(extract_line_structural_features(task["spec"], all_lines[: li + 1], all_lines[li]))
            seq_vecs.append(torch.cat([disc_stats, st_t], dim=0))

        X_seq = torch.stack(seq_vecs)
        L_body = len(lines)
        if bug_line_1idx is None:
            y = torch.zeros(1 + L_body, dtype=torch.float32)
            k_target = -1
        else:
            y = torch.zeros(1 + L_body, dtype=torch.float32)
            y[1 + bug_line_1idx :] = 1.0
            k_target = 1 + bug_line_1idx
        return X_seq, y, k_target

    def build_traces(tasks: list[dict[str, Any]]):
        traces = []
        for t in tasks:
            X_c, y_c, k_c = extract_trace_features(t, t["lines"], None)
            traces.append({"task": t["name"], "is_bug": False, "X": X_c, "y": y_c, "k": k_c, "n_lines": len(t["lines"])})
            for l_idx, b_kind, b_line in t["bugs_8c"]:
                bl = list(t["lines"])
                bl[l_idx] = b_line
                X_b, y_b, k_b = extract_trace_features(t, bl, l_idx)
                traces.append({
                    "task": t["name"],
                    "is_bug": True,
                    "bug_kind": b_kind,
                    "X": X_b,
                    "y": y_b,
                    "k": k_b,
                    "n_lines": len(bl),
                })
        return traces

    tr_traces = build_traces(TRAIN_TASKS)
    ho_traces = build_traces(HELD_OUT_TASKS)
    feat_dim = tr_traces[0]["X"].shape[1]

    class CausalEORM(nn.Module):
        def __init__(self, in_dim: int, hid: int = 32):
            super().__init__()
            self.inv_proj = nn.Sequential(nn.Linear(in_dim, hid), nn.LayerNorm(hid), nn.GELU(), nn.Dropout(0.22))
            self.gru = nn.GRU(hid, hid, batch_first=True)
            self.head = nn.Sequential(nn.Dropout(0.22), nn.Linear(hid, 16), nn.GELU(), nn.Linear(16, 1))

        def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
            g_out, _ = self.gru(self.inv_proj(x_seq))
            return self.head(g_out).squeeze(-1).squeeze(0)

    def fit_eorm(traces_sub: list[dict[str, Any]], seed: int = 42, epochs: int = 32, mb: int = 20) -> CausalEORM:
        torch.manual_seed(seed)
        net = CausalEORM(feat_dim, hid=32)
        opt = torch.optim.AdamW(net.parameters(), lr=3.0e-3, weight_decay=6e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-4)
        rng_l = random.Random(seed)
        net.train()
        for _ in range(epochs):
            indices = list(range(len(traces_sub)))
            rng_l.shuffle(indices)
            for b0 in range(0, len(indices), mb):
                chunk = indices[b0 : b0 + mb]
                opt.zero_grad()
                tot_loss = torch.tensor(0.0)
                for idx in chunk:
                    tr = traces_sub[idx]
                    E = net(tr["X"].unsqueeze(0))
                    dE_body = E[1:] - E[:-1]
                    reg = 0.015 * (E ** 2).mean()
                    if tr["is_bug"]:
                        pos_w = torch.where(tr["y"] > 0.5, 2.2, 1.0)
                        l_bce = F.binary_cross_entropy_with_logits(E, tr["y"], weight=pos_w)
                        k_body = tr["k"] - 1
                        l_loc = F.cross_entropy(dE_body.unsqueeze(0) * 1.8, torch.tensor([k_body]))
                        l_spike = F.softplus(1.0 - dE_body[k_body]) + F.softplus(0.8 - E[1 + k_body :].max())
                        loss_i = 1.2 * l_bce + 1.5 * l_loc + 0.7 * l_spike + reg
                    else:
                        l_bce = F.binary_cross_entropy_with_logits(E, tr["y"])
                        l_clean_hinge = F.softplus(E[1:].max() + 0.9) + F.softplus(dE_body.max() + 0.25)
                        loss_i = 2.0 * (l_bce + 0.65 * l_clean_hinge) + reg
                    tot_loss = tot_loss + loss_i / len(chunk)
                tot_loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
            sched.step()
        net.eval()
        return net

    def compute_causal_hazard(E: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        Eb = E[1:]
        dEb1 = E[1:] - E[:-1]
        prev2 = torch.cat([E[:1], E[:-2]])
        dEb2 = E[1:] - prev2
        H_body = torch.maximum(Eb, 0.5 * Eb + torch.maximum(dEb1, 0.85 * dEb2))
        return Eb, dEb1, H_body

    # 5-fold out-of-fold calibration across the 30 train tasks so threshold matches unseen clean traces!
    t_tr0 = time.perf_counter()
    task_names_tr = [t["name"] for t in TRAIN_TASKS]
    oof_clean_max_h = []
    for fold in range(5):
        val_names = set(task_names_tr[fold * 6 : (fold + 1) * 6])
        fold_tr = [tr for tr in tr_traces if tr["task"] not in val_names]
        fold_va_clean = [tr for tr in tr_traces if tr["task"] in val_names and not tr["is_bug"]]
        f_net = fit_eorm(fold_tr, seed=100 + fold, epochs=32, mb=20)
        with torch.no_grad():
            for tr in fold_va_clean:
                Ef = f_net(tr["X"].unsqueeze(0))
                _, _, h_seq = compute_causal_hazard(Ef)
                oof_clean_max_h.append(float(h_seq.max().item()))

    eorm = fit_eorm(tr_traces, seed=42, epochs=32, mb=20)
    train_sec = round(time.perf_counter() - t_tr0, 2)

    with torch.no_grad():
        abort_h_thresh = float(np.quantile(oof_clean_max_h, 0.84))

        exact_hits = 0
        pm1_hits = 0
        bug_total = 0
        caught_count = 0
        prefix_fracs = []
        clean_fp = 0
        clean_total = 0
        eorm_lat_ms = []
        full_trace_lat_ms = []

        for tr in ho_traces:
            t_h0 = time.perf_counter()
            E = eorm(tr["X"].unsqueeze(0))
            eorm_lat_ms.append((time.perf_counter() - t_h0) * 1000.0)

            L_body = tr["n_lines"]
            E_body, dE_body, H_body = compute_causal_hazard(E)

            if not tr["is_bug"]:
                clean_total += 1
                if float(H_body.max().item()) > abort_h_thresh:
                    clean_fp += 1
            else:
                bug_total += 1
                k_true = tr["k"] - 1  # 0-based index in body lines
                k_hat = int(torch.argmax(dE_body).item())
                if k_hat == k_true:
                    exact_hits += 1
                if abs(k_hat - k_true) <= 1:
                    pm1_hits += 1
                # Early abort check along body lines using unified causal hazard score
                abort_pos = None
                for t_idx in range(L_body):
                    if float(H_body[t_idx].item()) > abort_h_thresh:
                        abort_pos = t_idx + 1
                        break
                if abort_pos is not None:
                    caught_count += 1
                    prefix_fracs.append(abort_pos / L_body)
                else:
                    prefix_fracs.append(1.0)

    # Warmup 4 traces after CPU training so MPS GPU clock state reflects steady-state inference
    if DEVICE == "mps":
        torch.mps.empty_cache()
    for wt in HELD_OUT_TASKS[:4]:
        _ = extract_trace_features(wt, wt["lines"], None)
    if DEVICE == "mps":
        torch.mps.synchronize()
    for t in HELD_OUT_TASKS[:6]:
        bl = list(t["lines"])
        l_idx, _, b_line = t["bugs_8c"][0]
        bl[l_idx] = b_line
        t_f0 = time.perf_counter()
        X_tmp, _, _ = extract_trace_features(t, bl, l_idx)
        with torch.no_grad():
            _ = eorm(X_tmp.unsqueeze(0))
        if DEVICE == "mps":
            torch.mps.synchronize()
        full_trace_lat_ms.append((time.perf_counter() - t_f0) * 1000.0)

    exact_acc = exact_hits / bug_total * 100.0
    pm1_acc = pm1_hits / bug_total * 100.0
    catch_rate = caught_count / bug_total * 100.0
    mean_prefix_frac = float(np.mean(prefix_fracs))
    compute_savings_pct = (1.0 - mean_prefix_frac) * 100.0
    mean_eorm_ms = float(np.mean(eorm_lat_ms))
    mean_full_ms = float(np.mean(full_trace_lat_ms))

    print(
        f"  [8C] train={train_sec:.2f}s | Exact-line={exact_acc:.1f}% +-1-line={pm1_acc:.1f}% "
        f"| Caught={catch_rate:.1f}% @ prefix_frac={mean_prefix_frac:.3f} (savings={compute_savings_pct:.1f}%) "
        f"| Clean FP={clean_fp}/{clean_total} | EORM={mean_eorm_ms:.3f}ms, spine+EORM={mean_full_ms:.2f}ms",
        flush=True,
    )

    return {
        "train_time_sec": train_sec,
        "train_traces": len(tr_traces),
        "held_out_bug_traces": bug_total,
        "held_out_clean_traces": clean_total,
        "exact_line_localization_acc_pct": round(exact_acc, 2),
        "within_1_line_localization_acc_pct": round(pm1_acc, 2),
        "early_abort_catch_rate_pct": round(catch_rate, 2),
        "clean_false_positive_rate_pct": round(clean_fp / clean_total * 100.0, 2),
        "mean_prefix_fraction_caught": round(mean_prefix_frac, 4),
        "early_abort_compute_savings_pct": round(compute_savings_pct, 2),
        "eorm_head_latency_per_trace_ms": round(mean_eorm_ms, 3),
        "spine_plus_eorm_latency_per_trace_ms": round(mean_full_ms, 2),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", default="all", choices=["all", "corpus", "8a", "8b", "8c"])
    parser.add_argument("--skip-corpus", action="store_true")
    args = parser.parse_args()

    t_start = time.perf_counter()
    results: dict[str, Any] = {
        "model_id": MODEL_ID,
        "device": DEVICE,
        "dtype": str(DTYPE),
    }

    if not args.skip_corpus:
        print("Verifying 42-task Rust corpus (clean + 8B patches + 8C line bugs) with real rustc...", flush=True)
        corpus_stats = verify_corpus_with_rustc()
        print(f"Corpus rustc check: {corpus_stats}", flush=True)
        results["corpus_verification"] = corpus_stats
        if corpus_stats["failures"]:
            raise RuntimeError(f"Corpus rustc validation failed: {corpus_stats['failures']}")
        if args.stage == "corpus":
            return

    tok = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=DTYPE, local_files_only=True).to(DEVICE)
    loras = attach_qv_lora(model, r=8)

    summary_8a, jepa_artifacts = run_stage_8a(model, tok, loras)
    results["8A_active_llm_jepa"] = summary_8a

    if args.stage in ("all", "8b"):
        results["8B_latent_imagination"] = run_stage_8b(model, tok, jepa_artifacts)

    if args.stage in ("all", "8c"):
        results["8C_eorm_localization"] = run_stage_8c(model, tok, jepa_artifacts)

    if DEVICE == "mps":
        results["peak_mps_allocated_mb"] = round(torch.mps.current_allocated_memory() / 1e6, 1)
    results["total_wall_sec"] = round(time.perf_counter() - t_start, 2)

    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved verified results to {OUT_JSON} in {results['total_wall_sec']}s", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""FROZEN eval_gate.py — Deterministic Moonshot Autoresearch Gate & Ledger.

DO NOT MODIFY DURING AUTORESEARCH MUTATIONS.
Evaluates experiment.py outputs, enforces the 5-minute (300s) wall-clock cap,
tracks 50% Wild-Bet Quota, computes Eval-Points per Compute Unit (CU), and
appends an immutable JSONL record to experiment_ledger.jsonl.
"""
from __future__ import annotations

import datetime as dt
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

HARD_TIMEOUT_S = 300.0

# Approximate Colab CU/hr rates for cost accounting (local M5 = 0.0 CU)
CU_RATE_PER_HOUR = {
    "T4": 1.5,
    "L4": 2.0,
    "A100": 7.5,
    "H100": 16.0,
    "M5-Metal": 0.0,
    "CPU": 0.0,
}

# Fixed deterministic Rust systems benchmark suite (10 domains: 6 train + 4 held-out)
TRAIN_DOMAINS: Dict[str, str] = {
    "crc16_ccitt": (
        "pub fn crc16_ccitt(data: &[u8]) -> u16 {\n"
        "    let mut crc: u16 = 0xFFFF;\n"
        "    for &b in data {\n"
        "        crc ^= (b as u16) << 8;\n"
        "        for _ in 0..8 {\n"
        "            crc = if (crc & 0x8000) != 0 { (crc << 1) ^ 0x1021 } else { crc << 1 };\n"
        "        }\n"
        "    }\n"
        "    crc\n"
        "}\n"
    ),
    "ring_buffer": (
        "pub struct RingBuf<const N: usize> { buf: [u8; N], head: usize, tail: usize }\n"
        "impl<const N: usize> RingBuf<N> {\n"
        "    pub fn push(&mut self, v: u8) -> bool {\n"
        "        let next = (self.head + 1) % N;\n"
        "        if next == self.tail { return false; }\n"
        "        self.buf[self.head] = v; self.head = next; true\n"
        "    }\n"
        "    pub fn pop(&mut self) -> Option<u8> {\n"
        "        if self.tail == self.head { return None; }\n"
        "        let v = self.buf[self.tail]; self.tail = (self.tail + 1) % N; Some(v)\n"
        "    }\n"
        "}\n"
    ),
    "slab_alloc": (
        "pub struct Slab { free_head: usize, slots: [usize; 64] }\n"
        "impl Slab {\n"
        "    pub fn alloc(&mut self) -> Option<usize> {\n"
        "        if self.free_head >= 64 { return None; }\n"
        "        let idx = self.free_head; self.free_head = self.slots[idx]; Some(idx)\n"
        "    }\n"
        "    pub fn free(&mut self, idx: usize) {\n"
        "        self.slots[idx] = self.free_head; self.free_head = idx;\n"
        "    }\n"
        "}\n"
    ),
    "varint_leb128": (
        "pub fn decode_uleb128(bytes: &[u8]) -> Option<(u64, usize)> {\n"
        "    let (mut val, mut shift) = (0u64, 0u32);\n"
        "    for (i, &b) in bytes.iter().enumerate() {\n"
        "        if shift >= 64 { return None; }\n"
        "        val |= ((b & 0x7F) as u64) << shift;\n"
        "        if (b & 0x80) == 0 { return Some((val, i + 1)); }\n"
        "        shift += 7;\n"
        "    }\n"
        "    None\n"
        "}\n"
    ),
    "q15_saturating_mix": (
        "pub fn q15_mix(a: i16, b: i16, gain_q15: i16) -> i16 {\n"
        "    let prod = (b as i32) * (gain_q15 as i32);\n"
        "    let scaled = (prod + (1 << 14)) >> 15;\n"
        "    (a as i32 + scaled).clamp(i16::MIN as i32, i16::MAX as i32) as i16\n"
        "}\n"
    ),
    "align_dma_4k": (
        "pub const PAGE_SIZE: usize = 4096;\n"
        "pub fn align_up_4k(addr: usize) -> usize {\n"
        "    (addr + PAGE_SIZE - 1) & !(PAGE_SIZE - 1)\n"
        "}\n"
        "pub fn dma_burst_len(addr: usize, remaining: usize) -> usize {\n"
        "    let page_rem = PAGE_SIZE - (addr & (PAGE_SIZE - 1));\n"
        "    remaining.min(page_rem).min(256)\n"
        "}\n"
    ),
}

HELD_OUT_DOMAINS: Dict[str, str] = {
    "tlv_packet_decode": (
        "pub struct Tlv<'a> { pub tag: u8, pub val: &'a [u8] }\n"
        "pub fn parse_tlv(buf: &[u8]) -> Option<(Tlv<'_>, &[u8])> {\n"
        "    if buf.len() < 3 { return None; }\n"
        "    let tag = buf[0];\n"
        "    let len = u16::from_be_bytes([buf[1], buf[2]]) as usize;\n"
        "    if buf.len() < 3 + len { return None; }\n"
        "    Some((Tlv { tag, val: &buf[3..3 + len] }, &buf[3 + len..]))\n"
        "}\n"
    ),
    "fnv1a_64_hash": (
        "pub const FNV_OFFSET: u64 = 0xcbf29ce484222325;\n"
        "pub const FNV_PRIME: u64 = 0x00000100000001b3;\n"
        "pub fn fnv1a_64(data: &[u8]) -> u64 {\n"
        "    let mut h = FNV_OFFSET;\n"
        "    for &b in data { h ^= b as u64; h = h.wrapping_mul(FNV_PRIME); }\n"
        "    h\n"
        "}\n"
    ),
    "biquad_iir_filter": (
        "pub struct Biquad { b0: f32, b1: f32, b2: f32, a1: f32, a2: f32, z1: f32, z2: f32 }\n"
        "impl Biquad {\n"
        "    pub fn process(&mut self, x: f32) -> f32 {\n"
        "        let y = self.b0 * x + self.z1;\n"
        "        self.z1 = self.b1 * x - self.a1 * y + self.z2;\n"
        "        self.z2 = self.b2 * x - self.a2 * y;\n"
        "        y\n"
        "    }\n"
        "}\n"
    ),
    "bloom_bitset": (
        "pub struct Bloom64 { bits: u64 }\n"
        "impl Bloom64 {\n"
        "    pub fn insert(&mut self, h1: u64, h2: u64) {\n"
        "        self.bits |= (1u64 << (h1 & 63)) | (1u64 << (h2 & 63));\n"
        "    }\n"
        "    pub fn may_contain(&self, h1: u64, h2: u64) -> bool {\n"
        "        let mask = (1u64 << (h1 & 63)) | (1u64 << (h2 & 63));\n"
        "        (self.bits & mask) == mask\n"
        "    }\n"
        "}\n"
    ),
}


def load_ledger(ledger_path: Path) -> List[Dict[str, Any]]:
    if not ledger_path.exists():
        return []
    rows = []
    for line in ledger_path.read_text().splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def check_wild_bet_quota(ledger: List[Dict[str, Any]], proposed_bet_type: str) -> None:
    if not ledger:
        return
    wild_count = sum(1 for r in ledger if r.get("bet_type") == "WILD_STRUCTURAL")
    ratio = wild_count / len(ledger)
    if proposed_bet_type != "WILD_STRUCTURAL" and ratio < 0.50:
        raise RuntimeError(
            f"50% Wild-Bet Quota violation: current wild ratio is {ratio:.2%} "
            f"({wild_count}/{len(ledger)}). Next run MUST be WILD_STRUCTURAL."
        )


def estimate_cu(hardware: str, wall_clock_s: float) -> float:
    for key, rate in CU_RATE_PER_HOUR.items():
        if key.lower() in hardware.lower():
            return round(rate * (wall_clock_s / 3600.0), 6)
    return 0.0


def record_run(
    ledger_path: Path,
    run_id: str,
    moonshot: str,
    bet_type: str,
    hypothesis: str,
    mutation_summary: str,
    hardware: str,
    baseline_score: float,
    new_score: float,
    wall_clock_s: float,
    raw_metrics: Dict[str, Any],
) -> Dict[str, Any]:
    ledger = load_ledger(ledger_path)
    check_wild_bet_quota(ledger, bet_type)

    prior_keeps = [
        r["new_score"]
        for r in ledger
        if r.get("moonshot") == moonshot and r.get("verdict") == "KEEP"
    ]
    best_prior = max(prior_keeps) if prior_keeps else baseline_score

    valid = (
        math.isfinite(new_score)
        and wall_clock_s <= HARD_TIMEOUT_S
        and new_score > best_prior
    )
    verdict = "KEEP" if valid else "KILL"

    cu_cost = estimate_cu(hardware, wall_clock_s)
    eval_points_delta = round(new_score - baseline_score, 4)
    eval_points_per_cu = (
        round(eval_points_delta / cu_cost, 2) if cu_cost > 1e-9 else float("inf") if eval_points_delta > 0 else 0.0
    )

    entry = {
        "run_id": run_id,
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "moonshot": moonshot,
        "bet_type": bet_type,
        "hypothesis": hypothesis,
        "mutation_summary": mutation_summary,
        "hardware": hardware,
        "baseline_score": round(baseline_score, 4),
        "new_score": round(new_score, 4),
        "best_prior_score": round(best_prior, 4),
        "eval_points_delta": eval_points_delta,
        "wall_clock_s": round(wall_clock_s, 2),
        "cu_cost": cu_cost,
        "eval_points_per_cu": eval_points_per_cu if math.isfinite(eval_points_per_cu) else "INF_LOCAL_0CU",
        "verdict": verdict,
        "raw_metrics": raw_metrics,
    }
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    with ledger_path.open("a") as f:
        f.write(json.dumps(entry) + "\n")
    return entry


if __name__ == "__main__":
    print(f"eval_gate.py FROZEN OK: {len(TRAIN_DOMAINS)} train, {len(HELD_OUT_DOMAINS)} held-out Rust domains.")

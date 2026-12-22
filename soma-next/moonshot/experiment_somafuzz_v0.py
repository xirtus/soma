#!/usr/bin/env python3
"""SomaFuzz v0 — independent-oracle differential fuzzing of accepted C answers.

CPU only. No model is called. Reads the N1-01 SomaCross full-448 result JSON
(records with baseline_stage1 / baseline_stage2 / alt_attempts and candidate
texts), extracts every *accepted* candidate text for the chosen C families,
compiles the candidate's C function in isolation with a generated driver, runs
a spec-derived boundary+random corpus through it, and compares the result with
an independent Python oracle written from the prompt specification.

The oracle is NOT derived from the task's hidden harness.  The harness is never
compiled or read by the oracle.  (Prompts for the core families are loaded from
the original experiment modules via AST literal extraction, without importing
torch.)

Verdicts per accepted candidate:
  CLEAN            all value cases match the oracle (value modes).
  VALUE_WRONG      at least one value case differs from the oracle
                   (accepted-but-wrong for the spec-derived corpus).
  CRASH            a value mode aborted/timed out without a parsed mismatch.
  SANITIZER_ONLY   values match but UBSan/ASan reports a runtime error.
  COMPILE_FAIL     candidate did not compile in this environment.
  ORACLE_REFUSED   generated case was outside the domain the oracle pins.

Run:
  python3 experiment_somafuzz_v0.py \
      --results n1_01_somacross_full448_results.json \
      --out somafuzz_v0_results.json
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
DEFAULT_RESULTS = HERE / "n1_01_somacross_full448_results.json"
DEFAULT_AUDIT_DETAILS = REPO / "docs" / "soma-journal" / "N1_01_SOMACROSS_ADDED_PASS_AUDIT_DETAILS.json"

INT32_MIN = -(2 ** 31)
INT32_MAX = 2 ** 31 - 1
UINT32_MAX = 2 ** 32 - 1
UINT64_MAX = 2 ** 64 - 1

DEFAULT_SEED = 20261221
DEFAULT_N_RANDOM = 200
SF_CAP = 4096
SENTINEL = 0x5A5A5A5A  # 32-bit fill for "must not be touched" / uninitialised out

U32_EDGE = [0, 1, 2, 3, 4, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 127, 128, 255, 256,
            0x7FFFFFFF, 0x80000000, 0x80000001, 0xFFFFFFFE, 0xFFFFFFFF,
            0xAAAAAAAA, 0x55555555, 0x0000FFFF, 0xFFFF0000, 0x0F0F0F0F, 0x12345678]
I32_EDGE = [0, 1, -1, 2, -2, 3, -3, 127, 128, -128, 32767, 32768, -32768, -32769,
            INT32_MAX - 1, INT32_MAX, INT32_MIN + 1, INT32_MIN, 0x12345678, -0x12345678]
U64_EDGE = [0, 1, 2, 3, 4, 2 ** 31 - 1, 2 ** 31, 2 ** 32 - 1, 2 ** 32, 2 ** 63 - 1,
            2 ** 63, 2 ** 63 + 1, 2 ** 64 - 2, 2 ** 64 - 1,
            0xAAAAAAAAAAAAAAAA, 0x5555555555555555]


# ---------------------------------------------------------------------------
# Number theory helpers used only by the independent oracles
# ---------------------------------------------------------------------------

def _is_prime64(n: int) -> bool:
    if n < 2:
        return False
    small = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)
    for p in small:
        if n % p == 0:
            return n == p
    d = n - 1
    s = 0
    while d % 2 == 0:
        s += 1
        d //= 2
    # deterministic Miller-Rabin for all 64-bit integers
    for a in (2, 325, 9375, 28178, 450775, 9780504, 1795265022):
        if a % n == 0:
            continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def _pollard_rho(n: int) -> int:
    if n % 2 == 0:
        return 2
    if n % 3 == 0:
        return 3
    c = 1
    while True:
        # Brent's variant
        y, r, q, g = 2, 1, 1, 1
        m = 128
        x = ys = y
        while g == 1:
            x = y
            for _ in range(r):
                y = (y * y + c) % n
            k = 0
            while k < r and g == 1:
                ys = y
                for _ in range(min(m, r - k)):
                    y = (y * y + c) % n
                    q = q * abs(x - y) % n
                g = math.gcd(q, n)
                k += m
            r *= 2
        if g == n:
            while True:
                ys = (ys * ys + c) % n
                g = math.gcd(abs(x - ys), n)
                if g > 1:
                    break
        if g != n:
            return g
        c += 1


def _factor64(n: int, out: List[int]) -> None:
    if n == 1:
        return
    if _is_prime64(n):
        out.append(n)
        return
    d = _pollard_rho(n)
    _factor64(d, out)
    _factor64(n // d, out)


def _euler_phi(n: int) -> int:
    if n == 1:
        return 1
    fs: List[int] = []
    _factor64(n, fs)
    result = n
    for p in set(fs):
        result = result // p * (p - 1)
    return result


def _count_divisors(n: int) -> int:
    # n > 0, n <= 2**32-1: trial division to sqrt(n) is cheap enough.
    res = 1
    x = n
    e = 0
    while x % 2 == 0:
        x //= 2
        e += 1
    res *= e + 1
    p = 3
    while p * p <= x:
        e = 0
        while x % p == 0:
            x //= p
            e += 1
        res *= e + 1
        p += 2
    if x > 1:
        res *= 2
    return res


def _crc8(data: Sequence[int]) -> int:
    crc = 0
    for b in data:
        crc ^= b & 0xFF
        for _ in range(8):
            if crc & 0x80:
                crc = ((crc << 1) ^ 0x07) & 0xFF
            else:
                crc = (crc << 1) & 0xFF
    return crc


# ---------------------------------------------------------------------------
# Task registry
# ---------------------------------------------------------------------------

@dataclass
class FuzzTask:
    tid: int
    family: str
    name: str
    proto: str          # C prototype of the target function (driver-side declaration)
    body: str           # C code appended inside the driver's per-case block
    gen: Callable[[random.Random, int], List[Tuple[tuple, str]]]
    expect: Optional[Callable[[tuple], tuple]] = None
    custom_check: Optional[Callable[[tuple, tuple], Tuple[bool, str]]] = None

    def check(self, args: tuple, got: tuple) -> Tuple[bool, str]:
        if self.custom_check is not None:
            return self.custom_check(args, got)
        assert self.expect is not None
        try:
            exp = self.expect(args)
        except Exception as exc:  # oracle refused / bug
            return False, "ORACLE_ERROR: %r" % (exc,)
        exp = tuple(exp)
        got = tuple(got)
        if exp == got:
            return True, ""
        return False, "expected %s got %s" % (_short(exp), _short(got))


TASKS: Dict[int, FuzzTask] = {}


def _reg(task: FuzzTask) -> None:
    assert task.tid not in TASKS, task.tid
    TASKS[task.tid] = task


def _short(seq, cap: int = 12) -> str:
    s = repr(tuple(seq))
    return s if len(s) <= cap * 8 else s[: cap * 8] + "...(%d)" % len(seq)


def _uniq_cases(cases: Iterable[Tuple[tuple, str]]) -> List[Tuple[tuple, str]]:
    seen = set()
    out = []
    for args, tag in cases:
        key = repr(args)
        if key in seen:
            continue
        seen.add(key)
        out.append((args, tag))
    return out


def _gen_many(rng: random.Random, n: int, fn: Callable[[random.Random], tuple], tag: str = "rand"):
    return [(fn(rng), tag) for _ in range(n)]


# ---------------------------------------------------------------------------
# bit_c99 — task ids 168..177
# ---------------------------------------------------------------------------

def _bit_crc8_oracle(data):
    return (_crc8(data),)


def _bit_tasks() -> None:
    def g168(rng, n):
        cs = [((x,), "edge") for x in U32_EDGE]
        cs += _gen_many(rng, n, lambda r: (r.getrandbits(32),))
        return _uniq_cases(cs)
    _reg(FuzzTask(168, "bit_c99", "bit_reverse32",
                  "uint32_t bit_reverse32(uint32_t x);",
                  'uint32_t x=(uint32_t)sf_rd();\n'
                  'printf("SFR %lld %llu\\n", sf_t, (unsigned long long)bit_reverse32(x));\n',
                  g168,
                  lambda a: (int(format(a[0] & 0xFFFFFFFF, "032b")[::-1], 2),)))

    def g169(rng, n):
        cs = [((x,), "edge") for x in U32_EDGE + [1 << k for k in range(32)]]
        cs += _gen_many(rng, n, lambda r: (r.getrandbits(32),))
        return _uniq_cases(cs)
    _reg(FuzzTask(169, "bit_c99", "bit_ctz32",
                  "int bit_ctz32(uint32_t x);",
                  'uint32_t x=(uint32_t)sf_rd();\n'
                  'printf("SFR %lld %lld\\n", sf_t, (long long)bit_ctz32(x));\n',
                  g169,
                  lambda a: (32 if a[0] == 0 else (a[0] & -a[0]).bit_length() - 1,)))

    def g170(rng, n):
        return g169(rng, n)
    _reg(FuzzTask(170, "bit_c99", "bit_clz32",
                  "int bit_clz32(uint32_t x);",
                  'uint32_t x=(uint32_t)sf_rd();\n'
                  'printf("SFR %lld %lld\\n", sf_t, (long long)bit_clz32(x));\n',
                  g170,
                  lambda a: (32 if a[0] == 0 else 32 - a[0].bit_length(),)))

    def g171(rng, n):
        # domain: x <= 0x80000000 (for larger x no uint32 power of two >= x exists)
        cs = [((x,), "edge") for x in
              [0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 0x100, 0x1000,
               0x40000000, 0x7FFFFFFF, 0x80000000]]
        for _ in range(n):
            r = rng.random()
            if r < 0.5:
                x = rng.randrange(0, 0x80000001)
            elif r < 0.8:
                x = 1 << rng.randrange(0, 32)
            else:
                x = max(0, (1 << rng.randrange(0, 32)) + rng.randint(-1, 1))
            cs.append(((min(x, 0x80000000),), "rand"))
        return _uniq_cases(cs)
    _reg(FuzzTask(171, "bit_c99", "bit_next_pow2",
                  "uint32_t bit_next_pow2(uint32_t x);",
                  'uint32_t x=(uint32_t)sf_rd();\n'
                  'printf("SFR %lld %llu\\n", sf_t, (unsigned long long)bit_next_pow2(x));\n',
                  g171,
                  lambda a: (1 if a[0] <= 1 else 1 << (a[0] - 1).bit_length(),)))

    def g172(rng, n):
        cs = []
        for x in [0, 1, 0xFFFFFFFF, 0x80000000, 0x12345678, 0xAAAAAAAA, 0x0000FFFF]:
            for r in [0, 1, 2, 7, 15, 16, 17, 24, 30, 31, 32, 33, 63, 64,
                      0xFFFFFFFF, 0x80000000]:
                cs.append(((x, r), "edge"))
        cs += _gen_many(rng, n, lambda r: (r.getrandbits(32), r.getrandbits(32)))
        return _uniq_cases(cs)
    _reg(FuzzTask(172, "bit_c99", "bit_rotr32",
                  "uint32_t bit_rotr32(uint32_t x, unsigned int r);",
                  'uint32_t x=(uint32_t)sf_rd(); unsigned int r=(unsigned int)sf_rd();\n'
                  'printf("SFR %lld %llu\\n", sf_t, (unsigned long long)bit_rotr32(x, r));\n',
                  g172,
                  lambda a: (((a[0] >> (a[1] & 31)) | (a[0] << ((32 - (a[1] & 31)) & 31))) & 0xFFFFFFFF,)))

    def g173(rng, n):
        cs = []
        spans = [(0, 0), (0, 31), (31, 31), (0, 1), (1, 2), (30, 31), (16, 23),
                 (4, 7), (8, 15), (0, 30), (1, 31), (3, 28)]
        for x in [0, 1, 0xFFFFFFFF, 0xFFFF0000, 0xAAAAAAAA]:
            for lo, hi in spans:
                cs.append(((x, lo, hi), "edge"))
        for _ in range(n):
            lo = rng.randrange(32)
            hi = rng.randrange(lo, 32)
            cs.append(((rng.getrandbits(32), lo, hi), "rand"))
        return _uniq_cases(cs)
    _reg(FuzzTask(173, "bit_c99", "bit_set_range",
                  "uint32_t bit_set_range(uint32_t x, int lo, int hi);",
                  'uint32_t x=(uint32_t)sf_rd(); int lo=(int)sf_rd(); int hi=(int)sf_rd();\n'
                  'printf("SFR %lld %llu\\n", sf_t, (unsigned long long)bit_set_range(x, lo, hi));\n',
                  g173,
                  lambda a: (a[0] | (((1 << (a[2] - a[1] + 1)) - 1) << a[1]),)))

    def g174(rng, n):
        cs = [((x,), "edge") for x in [0, 1, 0xFFFF, 0x0100, 0x00FF, 0x1234, 0xABCD,
                                       0xFFFE, 0x7FFF, 0x8000]]
        cs += _gen_many(rng, n, lambda r: (r.randrange(0, 65536),))
        return _uniq_cases(cs)
    _reg(FuzzTask(174, "bit_c99", "bit_bswap16",
                  "uint16_t bit_bswap16(uint16_t x);",
                  'uint16_t x=(uint16_t)sf_rd();\n'
                  'printf("SFR %lld %llu\\n", sf_t, (unsigned long long)bit_bswap16(x));\n',
                  g174,
                  lambda a: (((a[0] >> 8) | (a[0] << 8)) & 0xFFFF,)))

    def g175(rng, n):
        cs = []
        vs = [0, 1, 0xFFFF, 0x8000, 0x7FFF, 0x00FF, 0xFF00, 0x5555, 0xAAAA]
        for x in vs:
            for y in vs:
                cs.append(((x, y), "edge"))
        cs += _gen_many(rng, n, lambda r: (r.randrange(0, 65536), r.randrange(0, 65536)))
        return _uniq_cases(cs)
    _reg(FuzzTask(175, "bit_c99", "bit_interleave16",
                  "uint32_t bit_interleave16(uint16_t x, uint16_t y);",
                  'uint16_t x=(uint16_t)sf_rd(); uint16_t y=(uint16_t)sf_rd();\n'
                  'printf("SFR %lld %llu\\n", sf_t, (unsigned long long)bit_interleave16(x, y));\n',
                  g175,
                  lambda a: (sum(((a[0] >> i) & 1) << (2 * i) for i in range(16)) |
                             sum(((a[1] >> i) & 1) << (2 * i + 1) for i in range(16)),)))

    def g176(rng, n):
        def B(b):
            return list(b)
        cs = [((B(b""),), "edge"), ((B(b"\x00"),), "edge"), ((B(b"\x01"),), "edge"),
              ((B(b"\x31"),), "edge"), ((B(b"\x31\x32"),), "edge"),
              ((B(b"123456789"),), "edge"), ((B(bytes([255]) * 4),), "edge"),
              ((B(bytes(range(16))),), "edge"), ((B(bytes([0]) * 8),), "edge"),
              ((B(bytes([0xFF]) * 19),), "edge")]
        for L in (254, 255, 256, 257, 300):
            cs.append(((B(bytes(rng.randrange(256) for _ in range(L))),), "edge"))
        for _ in range(n):
            L = rng.randrange(0, 65)
            cs.append(((B(bytes(rng.randrange(256) for _ in range(L))),), "rand"))
        return _uniq_cases(cs)
    _reg(FuzzTask(176, "bit_c99", "bit_crc8",
                  "uint8_t bit_crc8(const uint8_t *data, size_t len);",
                  'size_t n=(size_t)sf_rd();\n'
                  'static uint8_t d[SF_CAP];\n'
                  'for(size_t i=0;i<n;i++) d[i]=(uint8_t)sf_rd();\n'
                  'printf("SFR %lld %llu\\n", sf_t, (unsigned long long)bit_crc8(d, n));\n',
                  g176, lambda a: (_crc8(a[0]),)))

    def g177(rng, n):
        vs = [0, 1, 0xFFFFFFFF, 0x80000000, 0x7FFFFFFF, 0xAAAAAAAA, 0x55555555,
              0x12345678, 0xF0F0F0F0]
        cs = [((a, b), "edge") for a in vs for b in vs]
        cs += _gen_many(rng, n, lambda r: (r.getrandbits(32), r.getrandbits(32)))
        return _uniq_cases(cs)
    _reg(FuzzTask(177, "bit_c99", "bit_hamming_dist",
                  "int bit_hamming_dist(uint32_t a, uint32_t b);",
                  'uint32_t a=(uint32_t)sf_rd(); uint32_t b=(uint32_t)sf_rd();\n'
                  'printf("SFR %lld %lld\\n", sf_t, (long long)bit_hamming_dist(a, b));\n',
                  g177,
                  lambda a: ((a[0] ^ a[1]).bit_count(),)))


# ---------------------------------------------------------------------------
# vec_c99 — task ids 188..197
# ---------------------------------------------------------------------------

def _rand_i32(rng: random.Random) -> int:
    if rng.random() < 0.35:
        return rng.choice(I32_EDGE)
    return rng.getrandbits(32) - 2 ** 31


def _vec_tasks() -> None:
    def g188(rng, n):
        cs = [(([],), "edge"), (([5],), "edge"), (([1, 1],), "edge"),
              (([3, 1, 1],), "edge"), (([INT32_MIN],), "edge"),
              (([INT32_MAX],), "edge"), (([INT32_MAX, INT32_MIN],), "edge"),
              (([5, 4, 3, 2, 1],), "edge"), (([2, 1, 2],), "edge"),
              (([0] * 5,), "edge"), (([INT32_MIN, INT32_MIN],), "edge"),
              (([7, 3, 3, 9],), "edge")]
        for _ in range(n):
            L = rng.randrange(0, 40)
            cs.append((([_rand_i32(rng) for _ in range(L)],), "rand"))
        return _uniq_cases(cs)
    _reg(FuzzTask(188, "vec_c99", "vec_argmin_i32",
                  "int32_t vec_argmin_i32(const int32_t *a, size_t n);",
                  'size_t n=(size_t)sf_rd(); static int32_t a[SF_CAP];\n'
                  'for(size_t i=0;i<n;i++) a[i]=(int32_t)sf_rd();\n'
                  'printf("SFR %lld %lld\\n", sf_t, (long long)vec_argmin_i32(a, n));\n',
                  g188,
                  lambda a: (-1 if not a[0] else a[0].index(min(a[0])),)))

    def g189(rng, n):
        cs = [(([],), "edge"), (([0],), "edge"), (([3, -4, 5],), "edge"),
              (([INT32_MIN],), "edge"), (([INT32_MAX],), "edge"),
              (([INT32_MIN, 0, 0],), "edge"), (([INT32_MAX, 1],), "edge"),
              (([-1] * 10,), "edge"), (([1] * 10,), "edge"),
              (([32767, -32768],), "edge")]
        for _ in range(n):
            L = rng.randrange(0, 32)
            vals = [rng.randint(-5000, 5000) for _ in range(L)]
            cs.append(((vals,), "rand"))
        return _uniq_cases(cs)

    def e189(a):
        v = sum(x * x for x in a[0])
        if v > INT32_MAX * INT32_MAX * 2:  # cannot happen for our small values
            raise ValueError("oracle domain: int64 overflow")
        return (v,)
    _reg(FuzzTask(189, "vec_c99", "vec_sq_norm_i32",
                  "int64_t vec_sq_norm_i32(const int32_t *a, size_t n);",
                  'size_t n=(size_t)sf_rd(); static int32_t a[SF_CAP];\n'
                  'for(size_t i=0;i<n;i++) a[i]=(int32_t)sf_rd();\n'
                  'printf("SFR %lld %lld\\n", sf_t, (long long)vec_sq_norm_i32(a, n));\n',
                  g189, e189))

    def g190(rng, n):
        cs = [((0, 0, 0, [], []), "edge"), ((0, 2, 2, [], [1, 2, 3, 4]), "edge"),
              ((2, 0, 2, [], []), "edge"), ((2, 2, 0, [], []), "edge"),
              ((1, 1, 1, [3], [5]), "edge"),
              ((2, 2, 2, [1, 2, 3, 4], [5, 6, 7, 8]), "edge"),
              ((2, 3, 2, [1, 2, 3, 4, 5, 6], [1, 2, 3, 4, 5, 6]), "edge"),
              ((3, 3, 3, [1, 0, 0, 0, 1, 0, 0, 0, 1], [1, 0, 0, 0, 1, 0, 0, 0, 1]), "edge"),
              ((1, 4, 3, [2, -3, 5, 7], [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]), "edge"),
              ((4, 1, 3, [3, -1, 2, 4], [2, 5, 7]), "edge"),
              ((0, 0, 3, [], []), "edge"), ((3, 3, 0, [1] * 9, []), "edge")]
        for _ in range(n):
            M, K, N = (rng.choice([0, 1, 2, 3, 4, 5]) for _ in range(3))
            A = [rng.randint(-9, 9) for _ in range(M * K)]
            B = [rng.randint(-9, 9) for _ in range(K * N)]
            cs.append(((M, K, N, A, B), "rand"))
        return _uniq_cases(cs)

    def e190(a):
        M, K, N, A, B = a
        out = []
        for r in range(M):
            for c in range(N):
                out.append(sum(A[r * K + k] * B[k * N + c] for k in range(K)))
        return tuple(out)
    _reg(FuzzTask(190, "vec_c99", "mat_mul_i32",
                  "void mat_mul_i32(const int32_t *A, const int32_t *B, int32_t *C, size_t M, size_t K, size_t N);",
                  'size_t M=(size_t)sf_rd(), K=(size_t)sf_rd(), N=(size_t)sf_rd();\n'
                  'size_t la=(size_t)sf_rd(); static int32_t A[SF_CAP];\n'
                  'for(size_t i=0;i<la;i++) A[i]=(int32_t)sf_rd();\n'
                  'size_t lb=(size_t)sf_rd(); static int32_t B[SF_CAP];\n'
                  'for(size_t i=0;i<lb;i++) B[i]=(int32_t)sf_rd();\n'
                  'static int32_t C[SF_CAP]; for(size_t i=0;i<M*N;i++) C[i]=0x5a5a5a5a;\n'
                  'mat_mul_i32(A, B, C, M, K, N);\n'
                  'printf("SFR %lld", sf_t); for(size_t i=0;i<M*N;i++) printf(" %lld", (long long)C[i]);\n'
                  'printf("\\n");\n',
                  g190, e190))

    def g191(rng, n):
        cs = [(([], 0), "edge"), (([5], 1), "edge"), (([1, 2, 3, 4, 5, 6, 7, 8, 9], 3), "edge"),
              (([INT32_MIN], 1), "edge"), (([INT32_MAX], 1), "edge"),
              (([INT32_MIN, 0, 0, 0, INT32_MAX], 2), "edge")]
        for _ in range(n):
            m = rng.randrange(0, 7)
            cs.append((([rng.randint(-100, 100) for _ in range(m * m)], m), "rand"))
        return _uniq_cases(cs)
    _reg(FuzzTask(191, "vec_c99", "mat_trace_i32",
                  "int32_t mat_trace_i32(const int32_t *A, size_t n);",
                  'size_t ln=(size_t)sf_rd(); static int32_t A[SF_CAP];\n'
                  'for(size_t i=0;i<ln;i++) A[i]=(int32_t)sf_rd();\n'
                  'size_t n=(size_t)sf_rd();\n'
                  'printf("SFR %lld %lld\\n", sf_t, (long long)mat_trace_i32(A, n));\n',
                  g191,
                  lambda a: (sum(a[0][i * a[1] + i] for i in range(a[1])),)))

    def g192(rng, n):
        cs = [(([],), "edge"), (([0],), "edge"), (([-1],), "edge"),
              (([INT32_MIN],), "edge"), (([INT32_MAX],), "edge"),
              (([5, -3, 0, 4, -1],), "edge")]
        for _ in range(n):
            L = rng.randrange(0, 40)
            cs.append((([_rand_i32(rng) for _ in range(L)],), "rand"))
        return _uniq_cases(cs)
    _reg(FuzzTask(192, "vec_c99", "vec_relu_i32",
                  "void vec_relu_i32(int32_t *a, size_t n);",
                  'size_t n=(size_t)sf_rd(); static int32_t a[SF_CAP];\n'
                  'for(size_t i=0;i<n;i++) a[i]=(int32_t)sf_rd();\n'
                  'vec_relu_i32(a, n);\n'
                  'printf("SFR %lld", sf_t); for(size_t i=0;i<n;i++) printf(" %lld", (long long)a[i]);\n'
                  'printf("\\n");\n',
                  g192,
                  lambda a: tuple(v if v > 0 else 0 for v in a[0])))

    def g193(rng, n):
        cs = [(([], 0, 0), "edge"),
              (([1, 5, 10, 15, 20], 5, 15), "edge"),
              (([INT32_MIN, INT32_MAX, 0], INT32_MIN, INT32_MAX), "edge"),
              (([1, 2, 3], 2, 2), "edge"), (([1, 2, 3], 3, 1), "edge"),
              (([-5, -1], -5, -1), "edge"), (([-1, 0, 1], -1, 1), "edge"),
              (([INT32_MIN, INT32_MIN], INT32_MIN, INT32_MIN), "edge")]
        for _ in range(n):
            L = rng.randrange(0, 40)
            arr = [_rand_i32(rng) for _ in range(L)]
            if rng.random() < 0.2 and L >= 2:
                lo, hi = rng.choice([(10, -10), (5, 4), (INT32_MAX, INT32_MIN)])
            elif L >= 2:
                x, y = rng.sample(arr, 2)
                lo, hi = min(x, y), max(x, y)
                lo += rng.choice([-1, 0, 0, 1])
                hi += rng.choice([-1, 0, 0, 1])
                lo = max(INT32_MIN, min(INT32_MAX, lo))
                hi = max(INT32_MIN, min(INT32_MAX, hi))
            else:
                lo, hi = _rand_i32(rng), _rand_i32(rng)
                if lo > hi:
                    lo, hi = hi, lo
            cs.append(((arr, lo, hi), "rand"))
        return _uniq_cases(cs)
    _reg(FuzzTask(193, "vec_c99", "count_in_range_i32",
                  "size_t count_in_range_i32(const int32_t *a, size_t n, int32_t lo, int32_t hi);",
                  'size_t n=(size_t)sf_rd(); static int32_t a[SF_CAP];\n'
                  'for(size_t i=0;i<n;i++) a[i]=(int32_t)sf_rd();\n'
                  'int32_t lo=(int32_t)sf_rd(); int32_t hi=(int32_t)sf_rd();\n'
                  'printf("SFR %lld %llu\\n", sf_t, (unsigned long long)count_in_range_i32(a, n, lo, hi));\n',
                  g193,
                  lambda a: (sum(1 for v in a[0] if a[1] <= v <= a[2]),)))

    def g194(rng, n):
        cs = [(([1, 2, 3, 4, 5], [2, 1]), "edge"),
              (([1, 2, 3], [4, 5, 6]), "edge"),
              (([1, 2], [3, 4, 5]), "edge"),
              (([], [1]), "edge"), (([1], [1]), "edge"),
              (([1, 2, 3, 4], [1]), "edge"),
              (([1, 2, 3, 4, 5, 6], [2, 0, -1, 3, 1, 2]), "edge"),
              (([0, 0, 0], [1, 1]), "edge"), (([-1, 1], [INT32_MAX, -1]), "edge")]
        for _ in range(n):
            nx = rng.randrange(0, 20)
            nk = rng.randrange(1, 7)
            x = [rng.randint(-20, 20) for _ in range(nx)]
            k = [rng.randint(-20, 20) for _ in range(nk)]
            cs.append(((x, k), "rand"))
        return _uniq_cases(cs)

    def e194(a):
        x, k = a
        nx, nk = len(x), len(k)
        if nx < nk:
            return (SENTINEL, SENTINEL, SENTINEL)
        return tuple(sum(x[i + j] * k[j] for j in range(nk)) for i in range(nx - nk + 1))
    _reg(FuzzTask(194, "vec_c99", "conv1d_valid_i32",
                  "void conv1d_valid_i32(const int32_t *x, size_t nx, const int32_t *k, size_t nk, int32_t *out);",
                  'size_t nx=(size_t)sf_rd(); static int32_t x[SF_CAP];\n'
                  'for(size_t i=0;i<nx;i++) x[i]=(int32_t)sf_rd();\n'
                  'size_t nk=(size_t)sf_rd(); static int32_t k[SF_CAP];\n'
                  'for(size_t i=0;i<nk;i++) k[i]=(int32_t)sf_rd();\n'
                  'static int32_t out[SF_CAP];\n'
                  'size_t m=(nx>=nk)?(nx-nk+1):3;\n'
                  'for(size_t i=0;i<m;i++) out[i]=0x5a5a5a5a;\n'
                  'conv1d_valid_i32(x, nx, k, nk, out);\n'
                  'printf("SFR %lld", sf_t); for(size_t i=0;i<m;i++) printf(" %lld", (long long)out[i]);\n'
                  'printf("\\n");\n',
                  g194, e194))

    def g195(rng, n):
        cs = [(([],), "edge"), (([1],), "edge"), (([10, 20, 30, 40],), "edge"),
              (([INT32_MIN, 0, INT32_MAX],), "edge"), (([1, 1, 1, 2],), "edge")]
        for _ in range(n):
            L = rng.randrange(0, 40)
            cs.append((([_rand_i32(rng) for _ in range(L)],), "rand"))
        return _uniq_cases(cs)
    _reg(FuzzTask(195, "vec_c99", "vec_reverse_i32",
                  "void vec_reverse_i32(int32_t *a, size_t n);",
                  'size_t n=(size_t)sf_rd(); static int32_t a[SF_CAP];\n'
                  'for(size_t i=0;i<n;i++) a[i]=(int32_t)sf_rd();\n'
                  'vec_reverse_i32(a, n);\n'
                  'printf("SFR %lld", sf_t); for(size_t i=0;i<n;i++) printf(" %lld", (long long)a[i]);\n'
                  'printf("\\n");\n',
                  g195, lambda a: tuple(reversed(a[0]))))

    def g196(rng, n):
        cs = [(([], [], 0), "edge"), (([5], [7], 1), "edge"),
              (([2, -1, 3], [4, 5, 6], 3), "edge"),
              (([INT32_MIN], [INT32_MIN], 1), "edge"),
              (([INT32_MAX], [INT32_MIN], 1), "edge"),
              (([INT32_MIN, 0, 0], [INT32_MIN, 1, 1], 3), "edge")]
        for _ in range(n):
            L = rng.randrange(0, 32)
            cs.append((([rng.randint(-3000, 3000) for _ in range(L)],
                        [rng.randint(-3000, 3000) for _ in range(L)], L), "rand"))
        return _uniq_cases(cs)
    _reg(FuzzTask(196, "vec_c99", "mat_vec_row_dot_i32",
                  "int64_t mat_vec_row_dot_i32(const int32_t *row, const int32_t *v, size_t n);",
                  'size_t lr=(size_t)sf_rd(); static int32_t row[SF_CAP]; static int32_t v[SF_CAP];\n'
                  'for(size_t i=0;i<lr;i++) row[i]=(int32_t)sf_rd();\n'
                  'size_t lv=(size_t)sf_rd();\n'
                  'for(size_t i=0;i<lv;i++) v[i]=(int32_t)sf_rd();\n'
                  'size_t n=(size_t)sf_rd();\n'
                  'printf("SFR %lld %lld\\n", sf_t, (long long)mat_vec_row_dot_i32(row, v, n));\n',
                  g196,
                  lambda a: (sum(x * y for x, y in zip(a[0], a[1])),)))

    def g197(rng, n):
        cs = [(([],), "edge"), (([1],), "edge"), (([5, 4, 3, 2, 1],), "edge"),
              (([INT32_MIN, INT32_MAX],), "edge"), (([3, 1, 4, 2, 5],), "edge"),
              (([-5, -2, -9],), "edge"), (([0, -1, -2],), "edge")]
        for _ in range(n):
            L = rng.randrange(0, 40)
            cs.append((([_rand_i32(rng) for _ in range(L)],), "rand"))
        return _uniq_cases(cs)

    def e197(a):
        out = []
        cur = None
        for v in a[0]:
            cur = v if cur is None or v > cur else cur
            out.append(cur)
        return tuple(out)
    _reg(FuzzTask(197, "vec_c99", "running_max_i32",
                  "void running_max_i32(const int32_t *in, int32_t *out, size_t n);",
                  'size_t n=(size_t)sf_rd(); static int32_t in[SF_CAP]; static int32_t out[SF_CAP];\n'
                  'for(size_t i=0;i<n;i++) in[i]=(int32_t)sf_rd();\n'
                  'running_max_i32(in, out, n);\n'
                  'printf("SFR %lld", sf_t); for(size_t i=0;i<n;i++) printf(" %lld", (long long)out[i]);\n'
                  'printf("\\n");\n',
                  g197, e197))


# ---------------------------------------------------------------------------
# sort_c99 — task ids 208..217
# ---------------------------------------------------------------------------

def _rand_sorted(rng: random.Random, lo: int, hi: int) -> List[int]:
    L = rng.randrange(0, 34)
    if rng.random() < 0.5:
        vals = [rng.randrange(lo, hi + 1) for _ in range(L)]
    else:
        vals = [rng.choice([lo, hi, 0, 1, -1, lo + 1, hi - 1]) for _ in range(L)]
    return sorted(vals)


def _sort_tasks() -> None:
    def g208_209(rng, n, edge_only=False):
        arrays = [[], [1], [1, 2, 2, 4, 7], [1, 2, 2, 2], [1, 1, 1, 1],
                  [INT32_MIN, INT32_MAX], [INT32_MIN], [INT32_MAX],
                  list(range(-10, 11)), [INT32_MIN, -100, -1, 0, 1, 100, INT32_MAX]]
        keys = list(range(-12, 13)) + [INT32_MIN, INT32_MAX, 100, -100]
        cs = []
        if not edge_only:
            for arr in arrays:
                for key in keys:
                    cs.append(((arr, key), "edge"))
        else:
            for arr in arrays:
                for key in (0, 1, 2, 3, 4, 5, 7, 8, 12, -1, INT32_MIN, INT32_MAX):
                    cs.append(((arr, key), "edge"))
        for _ in range(n):
            arr = _rand_sorted(rng, -1000, 1000)
            if arr and rng.random() < 0.6:
                key = rng.choice(arr) + rng.choice([-1, 0, 0, 0, 1])
            else:
                key = rng.randint(-1100, 1100)
            cs.append(((arr, key), "rand"))
        return _uniq_cases(cs)

    def g208(rng, n):
        return g208_209(rng, n, edge_only=True)
    _reg(FuzzTask(208, "sort_c99", "upper_bound_i32",
                  "size_t upper_bound_i32(const int32_t *a, size_t n, int32_t key);",
                  'size_t n=(size_t)sf_rd(); static int32_t a[SF_CAP];\n'
                  'for(size_t i=0;i<n;i++) a[i]=(int32_t)sf_rd();\n'
                  'int32_t key=(int32_t)sf_rd();\n'
                  'printf("SFR %lld %llu\\n", sf_t, (unsigned long long)upper_bound_i32(a, n, key));\n',
                  g208,
                  lambda a: (_bisect_right(a[0], a[1]),)))

    def g209(rng, n):
        return g208_209(rng, n, edge_only=False)
    _reg(FuzzTask(209, "sort_c99", "count_occurrences_sorted_i32",
                  "size_t count_occurrences_sorted_i32(const int32_t *a, size_t n, int32_t key);",
                  'size_t n=(size_t)sf_rd(); static int32_t a[SF_CAP];\n'
                  'for(size_t i=0;i<n;i++) a[i]=(int32_t)sf_rd();\n'
                  'int32_t key=(int32_t)sf_rd();\n'
                  'printf("SFR %lld %llu\\n", sf_t, (unsigned long long)count_occurrences_sorted_i32(a, n, key));\n',
                  g209,
                  lambda a: (a[0].count(a[1]),)))

    def g210(rng, n):
        cs = [(([],), "edge"), (([1],), "edge"), (([5, 4, 3, 2, 1],), "edge"),
              (([1, 2, 3, 4, 5],), "edge"), (([5, 5, 5],), "edge"),
              (([INT32_MIN, INT32_MAX, 0],), "edge"),
              (([4, 2, 5, 1, 3],), "edge"), (([-1, -2, -3],), "edge")]
        for _ in range(n):
            L = rng.randrange(0, 60)
            cs.append((([_rand_i32(rng) for _ in range(L)],), "rand"))
        return _uniq_cases(cs)
    _reg(FuzzTask(210, "sort_c99", "selection_sort_i32",
                  "void selection_sort_i32(int32_t *a, size_t n);",
                  'size_t n=(size_t)sf_rd(); static int32_t a[SF_CAP];\n'
                  'for(size_t i=0;i<n;i++) a[i]=(int32_t)sf_rd();\n'
                  'selection_sort_i32(a, n);\n'
                  'printf("SFR %lld", sf_t); for(size_t i=0;i<n;i++) printf(" %lld", (long long)a[i]);\n'
                  'printf("\\n");\n',
                  g210, lambda a: tuple(sorted(a[0]))))

    def g211(rng, n):
        cs = [(([],), "edge"), (([1],), "edge"), (([2, 1],), "edge"),
              (([1, 2, 3, 4, 5],), "edge"), (([5, 4, 3, 2, 1],), "edge"),
              (([5, 5, 5],), "edge"), (([INT32_MIN, INT32_MAX],), "edge"),
              (([1, 3, 5, 4, 2],), "edge"), (([0, -1, -2, -3],), "edge")]
        for _ in range(n):
            L = rng.randrange(0, 60)
            cs.append((([_rand_i32(rng) for _ in range(L)],), "rand"))
        return _uniq_cases(cs)

    def check_heap(args, got):
        a = args[0]
        if len(got) != len(a):
            return False, "length %d != %d" % (len(got), len(a))
        if sorted(got) != sorted(a):
            return False, "multiset changed: expected %s got %s" % (_short(sorted(a)), _short(sorted(got)))
        n = len(a)
        for i in range(n):
            for c in (2 * i + 1, 2 * i + 2):
                if c < n and got[i] < got[c]:
                    return False, "heap violation at parent %d (got %d, child %d got %d)" % (i, got[i], c, got[c])
        return True, ""
    _reg(FuzzTask(211, "sort_c99", "max_heap_build_i32",
                  "void max_heap_build_i32(int32_t *h, size_t n);",
                  'size_t n=(size_t)sf_rd(); static int32_t a[SF_CAP];\n'
                  'for(size_t i=0;i<n;i++) a[i]=(int32_t)sf_rd();\n'
                  'max_heap_build_i32(a, n);\n'
                  'printf("SFR %lld", sf_t); for(size_t i=0;i<n;i++) printf(" %lld", (long long)a[i]);\n'
                  'printf("\\n");\n',
                  g211, None, check_heap))

    def g212(rng, n):
        cs = [(([], 5), "edge"), (([1], 1), "edge"), (([1], 0), "edge"),
              (([2], 2), "edge")]
        for base in ([1, 2, 3, 4, 5], [4, 5, 6, 7, 0, 1, 2],
                     [10, 20, 30, 40, 50, 60, 70, 80, 90]):
            for k in range(len(base)):
                rot = base[k:] + base[:k]
                for key in (rot[0], rot[-1], rot[len(rot) // 2], 999, -999):
                    cs.append(((rot, key), "edge"))
        for _ in range(n):
            L = rng.randrange(0, 30)
            vals = sorted(rng.sample(range(-1000, 1000), L)) if L else []
            if L:
                k = rng.randrange(L)
                rot = vals[k:] + vals[:k]
            else:
                rot = []
            if rot and rng.random() < 0.6:
                key = rng.choice(rot)
            else:
                key = rng.randint(-1100, 1100)
            cs.append(((rot, key), "rand"))
        return _uniq_cases(cs)

    def e212(a):
        arr, key = a
        return (arr.index(key) if key in arr else -1,)
    _reg(FuzzTask(212, "sort_c99", "rotated_bsearch_i32",
                  "int rotated_bsearch_i32(const int32_t *a, size_t n, int32_t key);",
                  'size_t n=(size_t)sf_rd(); static int32_t a[SF_CAP];\n'
                  'for(size_t i=0;i<n;i++) a[i]=(int32_t)sf_rd();\n'
                  'int32_t key=(int32_t)sf_rd();\n'
                  'printf("SFR %lld %lld\\n", sf_t, (long long)rotated_bsearch_i32(a, n, key));\n',
                  g212, e212))

    def g213(rng, n):
        cs = [(([], []), "edge"), (([], [1, 2]), "edge"),
              (([1, 2, 3], [2, 3, 4]), "edge"),
              (([1, 2, 2, 4, 5], [2, 2, 5, 7]), "edge"),
              (([1, 2, 3], [1, 2, 3]), "edge"),
              (([1, 3, 5], [2, 4, 6]), "edge"),
              (([1, 1, 1], [1, 1]), "edge"), (([-2, -1, 0], [-1, 0, 1]), "edge"),
              (([INT32_MIN, 0, INT32_MAX], [INT32_MIN, INT32_MAX]), "edge")]
        for _ in range(n):
            la = rng.randrange(0, 30)
            lb = rng.randrange(0, 30)
            pool = list(range(-5, 6)) if rng.random() < 0.5 else list(range(-100, 100))
            aa = sorted(rng.choice(pool) for _ in range(la))
            bb = sorted(rng.choice(pool) for _ in range(lb))
            cs.append(((aa, bb), "rand"))
        return _uniq_cases(cs)

    def e213(a):
        common = sorted(set(a[0]) & set(a[1]))
        return tuple([len(common)] + common)
    _reg(FuzzTask(213, "sort_c99", "intersect_sorted_i32",
                  "size_t intersect_sorted_i32(const int32_t *a, size_t na, const int32_t *b, size_t nb, int32_t *out);",
                  'size_t na=(size_t)sf_rd(); static int32_t a[SF_CAP];\n'
                  'for(size_t i=0;i<na;i++) a[i]=(int32_t)sf_rd();\n'
                  'size_t nb=(size_t)sf_rd(); static int32_t b[SF_CAP];\n'
                  'for(size_t i=0;i<nb;i++) b[i]=(int32_t)sf_rd();\n'
                  'static int32_t out[SF_CAP];\n'
                  'size_t k=intersect_sorted_i32(a, na, b, nb, out);\n'
                  'printf("SFR %lld %llu", sf_t, (unsigned long long)k);\n'
                  'for(size_t i=0;i<k;i++) printf(" %lld", (long long)out[i]);\n'
                  'printf("\\n");\n',
                  g213, e213))

    def g214(rng, n):
        cs = [(([],), "edge"), (([0],), "edge"), (([2, 1, 0],), "edge"),
              (([0, 1, 2],), "edge"), (([2, 2, 1, 1, 0, 0],), "edge"),
              (([0, 2, 1, 2, 1, 0],), "edge"), (([1, 1, 1],), "edge")]
        for _ in range(n):
            L = rng.randrange(0, 60)
            cs.append((([rng.randrange(3) for _ in range(L)],), "rand"))
        return _uniq_cases(cs)
    _reg(FuzzTask(214, "sort_c99", "dutch_flag_012",
                  "void dutch_flag_012(int32_t *a, size_t n);",
                  'size_t n=(size_t)sf_rd(); static int32_t a[SF_CAP];\n'
                  'for(size_t i=0;i<n;i++) a[i]=(int32_t)sf_rd();\n'
                  'dutch_flag_012(a, n);\n'
                  'printf("SFR %lld", sf_t); for(size_t i=0;i<n;i++) printf(" %lld", (long long)a[i]);\n'
                  'printf("\\n");\n',
                  g214, lambda a: tuple(sorted(a[0]))))

    def g215(rng, n):
        cs = [(([], 5), "edge"), (([5], 5), "edge"), (([5], 4), "edge"),
              (([3, 2, 3, 4, 3], 3), "edge"), (([1, 2, 3], 0), "edge"),
              (([1, 2, 3], 1), "edge"), (([1, 1, 1], 1), "edge"),
              (([INT32_MIN, INT32_MAX, INT32_MIN], INT32_MIN), "edge")]
        for _ in range(n):
            L = rng.randrange(0, 50)
            vals = [rng.choice([0, 1, 2, 3, -1]) for _ in range(L)]
            v = rng.choice([0, 1, 2, 3, -1, 7])
            cs.append(((vals, v), "rand"))
        return _uniq_cases(cs)

    def e215(a):
        vals = [v for v in a[0] if v != a[1]]
        return tuple([len(vals)] + vals)
    _reg(FuzzTask(215, "sort_c99", "remove_value_i32",
                  "size_t remove_value_i32(int32_t *a, size_t n, int32_t val);",
                  'size_t n=(size_t)sf_rd(); static int32_t a[SF_CAP];\n'
                  'for(size_t i=0;i<n;i++) a[i]=(int32_t)sf_rd();\n'
                  'int32_t val=(int32_t)sf_rd();\n'
                  'size_t k=remove_value_i32(a, n, val);\n'
                  'printf("SFR %lld %llu", sf_t, (unsigned long long)k);\n'
                  'for(size_t i=0;i<k;i++) printf(" %lld", (long long)a[i]);\n'
                  'printf("\\n");\n',
                  g215, e215))

    def g216(rng, n):
        cs = [(([0],), "edge"), (([1],), "edge"), (([-1],), "edge"),
              (([INT32_MIN],), "edge"), (([INT32_MAX],), "edge"),
              (([-5, -2, -9],), "edge"), (([-2, 1, -3, 4, -1, 2],), "edge"),
              (([INT32_MAX, -1],), "edge"), (([INT32_MIN, 0],), "edge"),
              (([1, 2, 3],), "edge"), (([3, 2, 1],), "edge"),
              (([-1, -2, -3],), "edge"), (([0, 0],), "edge")]
        for _ in range(n):
            L = rng.randrange(1, 60)
            cs.append((([rng.randint(-1000, 1000) for _ in range(L)],), "rand"))
        return _uniq_cases(cs)

    def e216(a):
        arr = a[0]
        best = cur = arr[0]
        for v in arr[1:]:
            cur = max(v, cur + v)
            best = max(best, cur)
        assert -2 ** 31 <= best <= 2 ** 31 - 1
        assert -2 ** 31 <= cur <= 2 ** 31 - 1
        return (best,)
    _reg(FuzzTask(216, "sort_c99", "max_subarray_kadane_i32",
                  "int32_t max_subarray_kadane_i32(const int32_t *a, size_t n);",
                  'size_t n=(size_t)sf_rd(); static int32_t a[SF_CAP];\n'
                  'for(size_t i=0;i<n;i++) a[i]=(int32_t)sf_rd();\n'
                  'printf("SFR %lld %lld\\n", sf_t, (long long)max_subarray_kadane_i32(a, n));\n',
                  g216, e216))

    def g217(rng, n):
        cs = [(([], 5), "edge"), (([1], 2), "edge"), (([1, 2], 3), "edge"),
              (([1, 3, 5, 8], 8), "edge"), (([1, 3, 5, 8], 99), "edge"),
              (([1, 1, 1], 2), "edge"), (([1, 2, 2, 3], 4), "edge"),
              (([INT32_MIN, INT32_MAX], -1), "edge"),
              (([-4, -1, 0, 3], -1), "edge"), (([1, 2, 3, 4], 100), "edge")]
        for _ in range(n):
            L = rng.randrange(0, 40)
            arr = sorted(rng.randint(-1000, 1000) for _ in range(L))
            if L >= 2 and rng.random() < 0.5:
                i, j = sorted(rng.sample(range(L), 2))
                target = arr[i] + arr[j]
            else:
                target = rng.randint(-2100, 2100)
            cs.append(((arr, target), "rand"))
        return _uniq_cases(cs)

    def check_two_sum(args, got):
        arr, target = args
        if len(got) != 3:
            return False, "expected (ret,i,j), got %r" % (got,)
        ret, i, j = got
        exists = any(arr[p] + arr[q] == target for p in range(len(arr)) for q in range(p + 1, len(arr)))
        if ret == 0:
            if exists:
                return False, "returned false but a pair exists"
            return True, ""
        if ret != 1:
            return False, "return value %r is not a bool" % (ret,)
        if not (0 <= i < j < len(arr)):
            return False, "returned true with invalid i=%d j=%d n=%d" % (i, j, len(arr))
        if arr[i] + arr[j] != target:
            return False, "returned true with a[i]+a[j]=%d != %d" % (arr[i] + arr[j], target)
        return True, ""
    _reg(FuzzTask(217, "sort_c99", "two_sum_sorted_i32",
                  "bool two_sum_sorted_i32(const int32_t *a, size_t n, int32_t target, size_t *i_out, size_t *j_out);",
                  'size_t n=(size_t)sf_rd(); static int32_t a[SF_CAP];\n'
                  'for(size_t i=0;i<n;i++) a[i]=(int32_t)sf_rd();\n'
                  'int32_t target=(int32_t)sf_rd();\n'
                  'size_t io=0, jo=0;\n'
                  'bool r=two_sum_sorted_i32(a, n, target, &io, &jo);\n'
                  'printf("SFR %lld %d %llu %llu\\n", sf_t, (int)r, (unsigned long long)io, (unsigned long long)jo);\n',
                  g217, None, check_two_sum))


def _bisect_right(a: List[int], key: int) -> int:
    lo, hi = 0, len(a)
    while lo < hi:
        mid = (lo + hi) // 2
        if key < a[mid]:
            hi = mid
        else:
            lo = mid + 1
    return lo


# ---------------------------------------------------------------------------
# matrix_c99 — task ids 238..247
# ---------------------------------------------------------------------------

def _det3(m: Sequence[int]) -> int:
    return (m[0] * (m[4] * m[8] - m[5] * m[7])
            - m[1] * (m[3] * m[8] - m[5] * m[6])
            + m[2] * (m[3] * m[7] - m[4] * m[6]))


def _c_div_trunc(a: int, b: int) -> int:
    q = abs(a) // abs(b)
    return q if (a >= 0) == (b >= 0) else -q


def _sobel_gx(img: Sequence[int], h: int, w: int) -> List[int]:
    out = [0] * (h * w)
    for r in range(1, h - 1):
        for c in range(1, w - 1):
            out[r * w + c] = (
                -img[(r - 1) * w + c - 1] + img[(r - 1) * w + c + 1]
                - 2 * img[r * w + c - 1] + 2 * img[r * w + c + 1]
                - img[(r + 1) * w + c - 1] + img[(r + 1) * w + c + 1])
    return out


def _matrix_tasks() -> None:
    def g238(rng, n):
        cs = [(([1, 2, 3, 0, 1, 4, 5, 6, 0],), "edge"),
              (([1, 0, 0, 0, 1, 0, 0, 0, 1],), "edge"),
              (([0] * 9,), "edge"), (([1] * 9,), "edge"),
              (([0, 1, 0, 0, 0, 1, 1, 0, 0],), "edge"),
              (([INT32_MIN, 0, 0, 0, 1, 0, 0, 0, 1],), "edge"),
              (([INT32_MAX, 0, 0, 0, 1, 0, 0, 0, 1],), "edge"),
              (([1000000, 1, 1, 1, 1000000, 1, 1, 1, 1000000],), "edge"),
              (([-1, -2, -3, -4, -5, -6, -7, -8, -9],), "edge")]
        for _ in range(n):
            cs.append((([rng.randint(-60, 60) for _ in range(9)],), "rand"))
        return _uniq_cases(cs)

    def e238(a):
        d = _det3(a[0])
        if not (-2 ** 63 <= d <= 2 ** 63 - 1):
            raise ValueError("oracle domain: determinant overflow")
        return (d,)
    _reg(FuzzTask(238, "matrix_c99", "mat3x3_det_i32",
                  "int64_t mat3x3_det_i32(const int32_t m[9]);",
                  'size_t n=(size_t)sf_rd(); static int32_t m[SF_CAP];\n'
                  'for(size_t i=0;i<n;i++) m[i]=(int32_t)sf_rd();\n'
                  'printf("SFR %lld %lld\\n", sf_t, (long long)mat3x3_det_i32(m));\n',
                  g238, e238))

    def g239(rng, n):
        cs = [((k, [SENTINEL] * (k * k)), "edge") for k in range(0, 9)]
        for _ in range(n):
            k = rng.randrange(0, 8)
            cs.append(((k, [SENTINEL] * (k * k)), "rand"))
        return _uniq_cases(cs)

    def e239(a):
        k = a[0]
        return tuple(1 if r == c else 0 for r in range(k) for c in range(k))
    _reg(FuzzTask(239, "matrix_c99", "mat_identity_i32",
                  "void mat_identity_i32(int32_t *m, size_t n);",
                  'size_t n=(size_t)sf_rd(); size_t ln=(size_t)sf_rd(); static int32_t m[SF_CAP];\n'
                  'for(size_t i=0;i<ln;i++) m[i]=(int32_t)sf_rd();\n'
                  'mat_identity_i32(m, n);\n'
                  'printf("SFR %lld", sf_t); for(size_t i=0;i<n*n;i++) printf(" %lld", (long long)m[i]);\n'
                  'printf("\\n");\n',
                  g239, e239))

    def g240(rng, n):
        cs = [((0, 0, []), "edge"), ((0, 3, []), "edge"), ((3, 0, []), "edge"),
              ((1, 1, [5]), "edge"), ((2, 3, [1, 2, 3, 4, 5, 6]), "edge"),
              ((3, 2, [1, 2, 3, 4, 5, 6]), "edge"),
              ((2, 4, [1, 2, 3, 4, 5, 6, 7, 8]), "edge")]
        for _ in range(n):
            rows = rng.randrange(0, 7)
            cols = rng.randrange(0, 7)
            cs.append(((rows, cols, [_rand_i32(rng) for _ in range(rows * cols)]), "rand"))
        return _uniq_cases(cs)

    def e240(a):
        rows, cols, data = a
        out = []
        for r in range(rows):
            out.extend(reversed(data[r * cols:(r + 1) * cols]))
        return tuple(out)
    _reg(FuzzTask(240, "matrix_c99", "flip_horiz_i32",
                  "void flip_horiz_i32(int32_t *m, size_t rows, size_t cols);",
                  'size_t rows=(size_t)sf_rd(), cols=(size_t)sf_rd();\n'
                  'size_t ln=(size_t)sf_rd(); static int32_t m[SF_CAP];\n'
                  'for(size_t i=0;i<ln;i++) m[i]=(int32_t)sf_rd();\n'
                  'flip_horiz_i32(m, rows, cols);\n'
                  'printf("SFR %lld", sf_t); for(size_t i=0;i<rows*cols;i++) printf(" %lld", (long long)m[i]);\n'
                  'printf("\\n");\n',
                  g240, e240))

    def g241(rng, n):
        cs = [((list(range(1, 10)), 3, 0, 1, 1, 2), "edge"),
              ((list(range(1, 10)), 3, 0, 0, 0, 0), "edge"),
              ((list(range(1, 10)), 3, 2, 2, 2, 2), "edge"),
              ((list(range(1, 10)), 3, 0, 0, 2, 2), "edge"),
              ((list(range(1, 10)), 3, 1, 0, 2, 0), "edge"),
              (([INT32_MAX], 1, 0, 0, 0, 0), "edge"),
              (([INT32_MIN], 1, 0, 0, 0, 0), "edge"),
              (([1, 2, 3, 4, 5, 6], 2, 0, 1, 2, 1), "edge")]
        for _ in range(n):
            rows = rng.randrange(1, 7)
            cols = rng.randrange(1, 7)
            r0 = rng.randrange(rows)
            r1 = rng.randrange(r0, rows)
            c0 = rng.randrange(cols)
            c1 = rng.randrange(c0, cols)
            m = [rng.randint(-1000, 1000) for _ in range(rows * cols)]
            cs.append(((m, cols, r0, c0, r1, c1), "rand"))
        return _uniq_cases(cs)

    def e241(a):
        m, cols, r0, c0, r1, c1 = a
        s = sum(m[r * cols + c] for r in range(r0, r1 + 1) for c in range(c0, c1 + 1))
        if not (-2 ** 31 <= s <= 2 ** 31 - 1):
            raise ValueError("oracle domain: int32 overflow")
        return (s,)
    _reg(FuzzTask(241, "matrix_c99", "sum_rect_i32",
                  "int32_t sum_rect_i32(const int32_t *m, size_t cols, size_t r0, size_t c0, size_t r1, size_t c1);",
                  'size_t ln=(size_t)sf_rd(); static int32_t m[SF_CAP];\n'
                  'for(size_t i=0;i<ln;i++) m[i]=(int32_t)sf_rd();\n'
                  'size_t cols=(size_t)sf_rd(), r0=(size_t)sf_rd(), c0=(size_t)sf_rd();\n'
                  'size_t r1=(size_t)sf_rd(), c1=(size_t)sf_rd();\n'
                  'printf("SFR %lld %lld\\n", sf_t, (long long)sum_rect_i32(m, cols, r0, c0, r1, c1));\n',
                  g241, e241))

    def g242(rng, n):
        cs = []
        for h, w in [(0, 0), (0, 2), (2, 0), (2, 2), (2, 4), (4, 2), (4, 4),
                     (4, 6), (6, 6), (8, 8), (6, 4)]:
            cs.append(((h, w, [0] * (h * w)), "edge"))
        cs.append(((4, 4, [2, 4, 6, 8, 2, 4, 6, 8, 0, 0, 4, 4, 0, 0, 4, 4]), "edge"))
        cs.append(((2, 2, [-1, -2, -3, -4]), "edge"))
        cs.append(((2, 2, [255, 255, 255, 255]), "edge"))
        cs.append(((2, 2, [INT32_MAX, INT32_MAX, INT32_MAX, INT32_MAX]), "edge"))
        for _ in range(n):
            h = rng.choice([0, 2, 4, 6, 8, 10])
            w = rng.choice([0, 2, 4, 6, 8, 10])
            cs.append(((h, w, [rng.randint(-300, 300) for _ in range(h * w)]), "rand"))
        return _uniq_cases(cs)

    def e242(a):
        h, w, data = a
        out = []
        for r in range(0, h, 2):
            for c in range(0, w, 2):
                s = data[r * w + c] + data[r * w + c + 1] + data[(r + 1) * w + c] + data[(r + 1) * w + c + 1]
                out.append(_c_div_trunc(s, 4))
        return tuple(out)
    _reg(FuzzTask(242, "matrix_c99", "avgpool2x2_i32",
                  "void avgpool2x2_i32(const int32_t *in, int32_t *out, int h, int w);",
                  'int h=(int)sf_rd(); int w=(int)sf_rd(); size_t ln=(size_t)sf_rd();\n'
                  'static int32_t in[SF_CAP]; for(size_t i=0;i<ln;i++) in[i]=(int32_t)sf_rd();\n'
                  'static int32_t out[SF_CAP];\n'
                  'avgpool2x2_i32(in, out, h, w);\n'
                  'size_t m=(size_t)((h>0?h/2:0)*(w>0?w/2:0));\n'
                  'printf("SFR %lld", sf_t); for(size_t i=0;i<m;i++) printf(" %lld", (long long)out[i]);\n'
                  'printf("\\n");\n',
                  g242, e242))

    def g243(rng, n):
        cs = [((0, 0, []), "edge"), ((1, 1, [7]), "edge"), ((1, 3, [1, 2, 3]), "edge"),
              ((3, 1, [1, 2, 3]), "edge"), ((2, 2, [1, 2, 3, 4]), "edge")]
        for h, w in [(3, 3), (3, 4), (4, 3), (4, 4), (5, 5), (3, 5), (5, 3)]:
            cs.append(((h, w, [0] * (h * w)), "edge"))
        cs.append(((3, 3, [0, 0, 10, 0, 0, 10, 0, 0, 10]), "edge"))
        cs.append(((3, 3, [0, 0, 0, 0, 0, 0, 0, 0, 0]), "edge"))
        cs.append(((4, 4, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]), "edge"))
        for _ in range(n):
            h = rng.randrange(0, 7)
            w = rng.randrange(0, 7)
            cs.append(((h, w, [rng.randrange(256) for _ in range(h * w)]), "rand"))
        return _uniq_cases(cs)

    def e243(a):
        h, w, img = a
        return tuple(_sobel_gx(img, h, w))
    _reg(FuzzTask(243, "matrix_c99", "sobel_gx_3x3_i32",
                  "void sobel_gx_3x3_i32(const uint8_t *img, int32_t *gx, int h, int w);",
                  'int h=(int)sf_rd(); int w=(int)sf_rd(); size_t ln=(size_t)sf_rd();\n'
                  'static uint8_t img[SF_CAP]; for(size_t i=0;i<ln;i++) img[i]=(uint8_t)sf_rd();\n'
                  'static int32_t gx[SF_CAP];\n'
                  'sobel_gx_3x3_i32(img, gx, h, w);\n'
                  'size_t m=(h>0&&w>0)?(size_t)h*(size_t)w:0;\n'
                  'printf("SFR %lld", sf_t); for(size_t i=0;i<m;i++) printf(" %lld", (long long)gx[i]);\n'
                  'printf("\\n");\n',
                  g243, e243))

    def g244(rng, n):
        cs = [(([5], 1, 1), "edge"), (([-5], 1, 1), "edge"),
              (([INT32_MIN], 1, 1), "edge"), (([INT32_MAX], 1, 1), "edge"),
              (([-5, 12, 3, 9], 2, 2), "edge"), (([-5, -2, -9, -4], 2, 2), "edge"),
              (([1, 2, 3, 4, 5, 6], 2, 3), "edge")]
        for _ in range(n):
            rows = rng.randrange(1, 7)
            cols = rng.randrange(1, 7)
            cs.append((([_rand_i32(rng) for _ in range(rows * cols)], rows, cols), "rand"))
        return _uniq_cases(cs)
    _reg(FuzzTask(244, "matrix_c99", "mat_max_elem_i32",
                  "int32_t mat_max_elem_i32(const int32_t *m, size_t rows, size_t cols);",
                  'size_t ln=(size_t)sf_rd(); static int32_t m[SF_CAP];\n'
                  'for(size_t i=0;i<ln;i++) m[i]=(int32_t)sf_rd();\n'
                  'size_t rows=(size_t)sf_rd(), cols=(size_t)sf_rd();\n'
                  'printf("SFR %lld %lld\\n", sf_t, (long long)mat_max_elem_i32(m, rows, cols));\n',
                  g244, lambda a: (max(a[0]),)))

    def g245(rng, n):
        cs = [((0, 5, []), "edge"), ((3, 0, []), "edge"), ((0, 0, []), "edge"),
              ((1, 1, [7]), "edge"), ((2, 3, [1, 2, 3, 4, 5, 6]), "edge"),
              ((3, 2, [1, 2, 3, 4, 5, 6]), "edge")]
        for _ in range(n):
            rows = rng.randrange(0, 7)
            cols = rng.randrange(0, 7)
            cs.append(((rows, cols, [rng.randint(-100, 100) for _ in range(rows * cols)]), "rand"))
        return _uniq_cases(cs)

    def e245(a):
        rows, cols, data = a
        return tuple(sum(data[r * cols:(r + 1) * cols]) for r in range(rows))
    _reg(FuzzTask(245, "matrix_c99", "row_sums_i32",
                  "void row_sums_i32(const int32_t *m, size_t rows, size_t cols, int32_t *out);",
                  'size_t rows=(size_t)sf_rd(), cols=(size_t)sf_rd(); size_t ln=(size_t)sf_rd();\n'
                  'static int32_t m[SF_CAP]; for(size_t i=0;i<ln;i++) m[i]=(int32_t)sf_rd();\n'
                  'static int32_t out[SF_CAP];\n'
                  'row_sums_i32(m, rows, cols, out);\n'
                  'printf("SFR %lld", sf_t); for(size_t i=0;i<rows;i++) printf(" %lld", (long long)out[i]);\n'
                  'printf("\\n");\n',
                  g245, e245))

    def g246(rng, n):
        cs = [((0, 5, []), "edge"), ((3, 0, []), "edge"), ((0, 0, []), "edge"),
              ((1, 1, [7]), "edge"), ((2, 3, [1, 2, 3, 4, 5, 6]), "edge"),
              ((3, 2, [1, 2, 3, 4, 5, 6]), "edge")]
        for _ in range(n):
            rows = rng.randrange(0, 7)
            cols = rng.randrange(0, 7)
            cs.append(((rows, cols, [rng.randint(-100, 100) for _ in range(rows * cols)]), "rand"))
        return _uniq_cases(cs)

    def e246(a):
        rows, cols, data = a
        return tuple(sum(data[r * cols + c] for r in range(rows)) for c in range(cols))
    _reg(FuzzTask(246, "matrix_c99", "col_sums_i32",
                  "void col_sums_i32(const int32_t *m, size_t rows, size_t cols, int32_t *out);",
                  'size_t rows=(size_t)sf_rd(), cols=(size_t)sf_rd(); size_t ln=(size_t)sf_rd();\n'
                  'static int32_t m[SF_CAP]; for(size_t i=0;i<ln;i++) m[i]=(int32_t)sf_rd();\n'
                  'static int32_t out[SF_CAP];\n'
                  'col_sums_i32(m, rows, cols, out);\n'
                  'printf("SFR %lld", sf_t); for(size_t i=0;i<cols;i++) printf(" %lld", (long long)out[i]);\n'
                  'printf("\\n");\n',
                  g246, e246))

    def g247(rng, n):
        cs = [(([], 128), "edge"), (([10], 0), "edge"), (([10], 255), "edge"),
              (([10, 128, 200, 127], 128), "edge"),
              (([0, 255, 254, 1], 1), "edge"),
              (([0, 255, 254, 1], 0), "edge"), (([0] * 5, 0), "edge")]
        for _ in range(n):
            L = rng.randrange(0, 60)
            vals = [rng.randrange(256) for _ in range(L)]
            th = rng.randrange(256)
            cs.append(((vals, th), "rand"))
        return _uniq_cases(cs)
    _reg(FuzzTask(247, "matrix_c99", "threshold_u8",
                  "void threshold_u8(const uint8_t *in, uint8_t *out, size_t n, uint8_t thresh);",
                  'size_t n=(size_t)sf_rd(); static uint8_t in[SF_CAP]; static uint8_t out[SF_CAP];\n'
                  'for(size_t i=0;i<n;i++) in[i]=(uint8_t)sf_rd();\n'
                  'uint8_t thresh=(uint8_t)sf_rd();\n'
                  'threshold_u8(in, out, n, thresh);\n'
                  'printf("SFR %lld", sf_t); for(size_t i=0;i<n;i++) printf(" %lld", (long long)out[i]);\n'
                  'printf("\\n");\n',
                  g247, lambda a: tuple(255 if v >= a[1] else 0 for v in a[0])))


# ---------------------------------------------------------------------------
# math_int_c99 — task ids 308..317
# ---------------------------------------------------------------------------

def _fib(n: int) -> int:
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    return a


def _enc64(v: int) -> int:
    """Encode an unsigned 64-bit token so it fits a signed long long read."""
    v &= UINT64_MAX
    return v - 2 ** 64 if v >= 2 ** 63 else v


def _math_tasks() -> None:
    def g308(rng, n):
        cs = [((x,), "edge") for x in
              [0, 1, 2, 3, 4, 5, 8, 9, 15, 16, 17, 24, 25, 26, 255, 256, 65535, 65536,
               0x7FFFFFFF, 0x80000000, 0xFFFFFFFF, 46340 ** 2, 46341 ** 2,
               65535 ** 2, 65535 ** 2 - 1]]
        cs += _gen_many(rng, n, lambda r: (r.getrandbits(32),))
        return _uniq_cases(cs)
    _reg(FuzzTask(308, "math_int_c99", "isqrt_u32",
                  "uint32_t isqrt_u32(uint32_t x);",
                  'uint32_t x=(uint32_t)sf_rd();\n'
                  'printf("SFR %lld %llu\\n", sf_t, (unsigned long long)isqrt_u32(x));\n',
                  g308, lambda a: (math.isqrt(a[0]),)))

    def g309(rng, n):
        cs = [((x,), "edge") for x in
              [1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 2 ** 32 - 1, 2 ** 32, 2 ** 32 + 1,
               2 ** 63 - 1, 2 ** 63, 2 ** 63 + 1, 2 ** 64 - 1]]
        for _ in range(n):
            r = rng.random()
            if r < 0.4:
                x = 1 << rng.randrange(0, 64)
            elif r < 0.7:
                x = max(1, (1 << rng.randrange(1, 64)) + rng.choice([-1, 0, 1]))
                x = min(x, UINT64_MAX)
            else:
                x = rng.getrandbits(64) or 1
            cs.append(((x,), "rand"))
        return _uniq_cases(cs)

    def e309(a):
        x = a[0]
        if x < 1:
            raise ValueError("domain x>0")
        return (0 if x == 1 else (x - 1).bit_length(),)
    _reg(FuzzTask(309, "math_int_c99", "ilog2_ceil_u64",
                  "uint32_t ilog2_ceil_u64(uint64_t x);",
                  'uint64_t x=(uint64_t)sf_rd();\n'
                  'printf("SFR %lld %llu\\n", sf_t, (unsigned long long)ilog2_ceil_u64(x));\n',
                  g309, e309))

    def g310(rng, n):
        cs = [((0, 0, 1), "edge"), ((1, 1, 1), "edge"), ((5, 7, 1), "edge"),
              ((UINT64_MAX, UINT64_MAX, UINT64_MAX), "edge"),
              ((UINT64_MAX, 2, UINT64_MAX), "edge"),
              ((2 ** 63, 2, UINT64_MAX), "edge"),
              ((2 ** 63, 2 ** 63, UINT64_MAX), "edge"),
              ((UINT64_MAX, UINT64_MAX - 1, UINT64_MAX - 2), "edge"),
              ((123456789, 987654321, 10 ** 9 + 7), "edge"),
              ((UINT64_MAX, UINT64_MAX, 2 ** 63), "edge")]
        for _ in range(n):
            a = rng.getrandbits(64)
            b = rng.getrandbits(64)
            m = rng.getrandbits(64) or 1
            cs.append(((a, b, m), "rand"))
        return _uniq_cases(cs)

    def e310(a):
        if a[2] == 0:
            raise ValueError("mod 0")
        return ((a[0] * a[1]) % a[2],)
    _reg(FuzzTask(310, "math_int_c99", "mul_mod_u64",
                  "uint64_t mul_mod_u64(uint64_t a, uint64_t b, uint64_t m);",
                  'uint64_t a=(uint64_t)sf_rd(), b=(uint64_t)sf_rd(), m=(uint64_t)sf_rd();\n'
                  'printf("SFR %lld %llu\\n", sf_t, (unsigned long long)mul_mod_u64(a, b, m));\n',
                  g310, e310))

    def g311(rng, n):
        cs = [((2, 10, 1000), "edge"), ((3, 5, 13), "edge"), ((5, 0, 1), "edge"),
              ((5, 0, 7), "edge"), ((0, 0, 5), "edge"), ((0, 5, 5), "edge"),
              ((1, UINT64_MAX, UINT64_MAX), "edge"),
              ((UINT64_MAX, UINT64_MAX, UINT64_MAX), "edge"),
              ((2, UINT64_MAX, 10 ** 9 + 7), "edge"),
              ((UINT64_MAX, 0, UINT64_MAX), "edge"),
              ((123456789, 987654321, 10 ** 9 + 7), "edge")]
        for _ in range(n):
            base = rng.getrandbits(64)
            r = rng.random()
            if r < 0.2:
                exp = rng.choice([0, 1, 2])
            else:
                exp = rng.getrandbits(64)
            mod = rng.getrandbits(64) or 1
            cs.append(((base, exp, mod), "rand"))
        return _uniq_cases(cs)

    def e311(a):
        base, exp, mod = a
        if mod == 0:
            raise ValueError("mod 0")
        return (pow(base, exp, mod),)
    _reg(FuzzTask(311, "math_int_c99", "pow_mod_u64",
                  "uint64_t pow_mod_u64(uint64_t base, uint64_t exp, uint64_t mod);",
                  'uint64_t base=(uint64_t)sf_rd(), exp=(uint64_t)sf_rd(), mod=(uint64_t)sf_rd();\n'
                  'printf("SFR %lld %llu\\n", sf_t, (unsigned long long)pow_mod_u64(base, exp, mod));\n',
                  g311, e311))

    def g312(rng, n):
        cs = [((x,), "edge") for x in [0, 1, 2, 3, 4, 5, 10, 20, 40, 50, 80, 90, 91, 92]]
        for _ in range(n):
            cs.append(((rng.randrange(0, 93),), "rand"))
        return _uniq_cases(cs)

    def e312(a):
        if not (0 <= a[0] <= 92):
            raise ValueError("domain 0..92 (result must fit uint64)")
        return (_fib(a[0]),)
    _reg(FuzzTask(312, "math_int_c99", "fib_u64",
                  "uint64_t fib_u64(uint32_t n);",
                  'uint32_t n=(uint32_t)sf_rd();\n'
                  'printf("SFR %lld %llu\\n", sf_t, (unsigned long long)fib_u64(n));\n',
                  g312, e312))

    def g313(rng, n):
        cs = [((0, 0), "edge"), ((0, 1), "edge"), ((1, 0), "edge"), ((1, 1), "edge"),
              ((5, 2), "edge"), ((10, 0), "edge"), ((20, 10), "edge"), ((3, 5), "edge"),
              ((67, 33), "edge"), ((67, 34), "edge"), ((66, 33), "edge"), ((67, 0), "edge"),
              ((67, 67), "edge"), ((64, 32), "edge"), ((2, 1), "edge")]
        for _ in range(n):
            nn = rng.randrange(0, 68)
            rr = rng.randrange(0, min(nn + 4, 69))
            cs.append(((nn, rr), "rand"))
        return _uniq_cases(cs)

    def e313(a):
        nn, rr = a
        if nn > 67:
            raise ValueError("domain n<=67")
        v = math.comb(nn, rr) if rr <= nn else 0
        assert v <= UINT64_MAX
        return (v,)
    _reg(FuzzTask(313, "math_int_c99", "ncr_u64",
                  "uint64_t ncr_u64(uint32_t n, uint32_t r);",
                  'uint32_t n=(uint32_t)sf_rd(), r=(uint32_t)sf_rd();\n'
                  'printf("SFR %lld %llu\\n", sf_t, (unsigned long long)ncr_u64(n, r));\n',
                  g313, e313))

    def g314(rng, n):
        cs = [((x,), "edge") for x in [0, 1, 2, 8, 9, 10, 18, 19, UINT64_MAX, UINT64_MAX - 1,
                                        2 ** 63, 10 ** 18]]
        cs += _gen_many(rng, n, lambda r: (r.getrandbits(64),))
        return _uniq_cases(cs)
    _reg(FuzzTask(314, "math_int_c99", "digital_root_u64",
                  "uint32_t digital_root_u64(uint64_t x);",
                  'uint64_t x=(uint64_t)sf_rd();\n'
                  'printf("SFR %lld %llu\\n", sf_t, (unsigned long long)digital_root_u64(x));\n',
                  g314,
                  lambda a: (0 if a[0] == 0 else 1 + (a[0] - 1) % 9,)))

    def g315(rng, n):
        cs = [((x,), "edge") for x in [1, 2, 3, 4, 6, 12, 36, 2 ** 31, 2 ** 32 - 1,
                                        999983, 1000000007, 2147483647, 4294967295,
                                        2 ** 32 - 2, 16, 64, 720720]]
        for _ in range(n):
            cs.append(((rng.randrange(1, 2 ** 32),), "rand"))
        return _uniq_cases(cs)
    _reg(FuzzTask(315, "math_int_c99", "count_divisors_u32",
                  "uint32_t count_divisors_u32(uint32_t n);",
                  'uint32_t n=(uint32_t)sf_rd();\n'
                  'printf("SFR %lld %llu\\n", sf_t, (unsigned long long)count_divisors_u32(n));\n',
                  g315, lambda a: (_count_divisors(a[0]),)))

    def g316(rng, n):
        sq = (2 ** 32 - 1) ** 2
        cs = [((x,), "edge") for x in [0, 1, 2, 3, 4, 5, 8, 9, 15, 16, 17, sq, sq - 1,
                                        sq + 1, 2 ** 63, UINT64_MAX, UINT64_MAX - 1,
                                        (2 ** 31) ** 2, (2 ** 31) ** 2 - 1,
                                        (2 ** 32 - 2) ** 2, 10000000000, 9999999999]]
        for _ in range(n):
            r = rng.random()
            if r < 0.5:
                v = rng.getrandbits(64)
            else:
                k = rng.randrange(0, 2 ** 32)
                v = min(UINT64_MAX, k * k + rng.choice([-1, 0, 0, 0, 1]))
                v = max(0, v)
            cs.append(((v,), "rand"))
        return _uniq_cases(cs)
    _reg(FuzzTask(316, "math_int_c99", "is_perfect_square_u64",
                  "bool is_perfect_square_u64(uint64_t x);",
                  'uint64_t x=(uint64_t)sf_rd();\n'
                  'printf("SFR %lld %d\\n", sf_t, (int)is_perfect_square_u64(x));\n',
                  g316,
                  lambda a: (1 if math.isqrt(a[0]) ** 2 == a[0] else 0,)))

    def g317(rng, n):
        cs = [((x,), "edge") for x in [1, 2, 3, 4, 5, 6, 9, 12, 13, 25, 36, 2 ** 63,
                                       UINT64_MAX, UINT64_MAX - 1, 2 ** 61 - 1,
                                       10 ** 18, 9999999967, 1000000007,
                                       4294967296, 4294967295]]
        for _ in range(n):
            r = rng.random()
            if r < 0.3:
                x = rng.getrandbits(64) or 1
            elif r < 0.6:
                x = rng.randrange(1, 10 ** 6)
            else:
                x = rng.randrange(1, 10 ** 15)
            cs.append(((x,), "rand"))
        return _uniq_cases(cs)
    def e317(a):
        if a[0] < 1:
            raise ValueError("domain n>=1")
        return (_euler_phi(a[0]),)
    _reg(FuzzTask(317, "math_int_c99", "euler_totient_u64",
                  "uint64_t euler_totient_u64(uint64_t n);",
                  'uint64_t n=(uint64_t)sf_rd();\n'
                  'printf("SFR %lld %llu\\n", sf_t, (unsigned long long)euler_totient_u64(n));\n',
                  g317, e317))


# ---------------------------------------------------------------------------
# Additional C families: the other 13 C alt-pass tasks (not one of the five
# core families).  Included so that 14/14 of the C alt passes of the full-448
# SomaCross run are covered (the other 8 alt passes are Rust/Python/SQL/regex).
# ---------------------------------------------------------------------------

def _jenkins_oaat(data: Sequence[int]) -> int:
    h = 0
    for b in data:
        h = (h + b) & 0xFFFFFFFF
        h = (h + ((h << 10) & 0xFFFFFFFF)) & 0xFFFFFFFF
        h ^= h >> 6
    h = (h + ((h << 3) & 0xFFFFFFFF)) & 0xFFFFFFFF
    h ^= h >> 11
    h = (h + ((h << 15) & 0xFFFFFFFF)) & 0xFFFFFFFF
    return h


_SWAR_MASK = 0x7F7F7F7F7F7F7F7F


def _swar_avg(a: int, b: int) -> int:
    return ((((a ^ b) >> 1) & _SWAR_MASK) + (a & b)) & UINT64_MAX


def _lex_op2(codes: Sequence[int]) -> int:
    for op in ("==", "!=", "<=", ">=", "&&", "||", "->"):
        oc = [ord(c) for c in op]
        if list(codes[:2]) == oc:
            return 2
    return 0


def _find_matching_paren(codes: Sequence[int], open_idx: int) -> int:
    depth = 0
    for i in range(open_idx, len(codes)):
        ch = chr(codes[i])
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return i
    return -1


def _c_ident(codes: Sequence[int]) -> int:
    s = "".join(chr(c) for c in codes)
    return 1 if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", s) else 0


def _box_blur_1d(src: Sequence[int]) -> List[int]:
    n = len(src)
    out = []
    for i in range(n):
        vals = src[max(0, i - 1):min(n, i + 2)]
        out.append(sum(vals) // len(vals))
    return out


def _decode_rle(out: Sequence[int], src_len: int) -> List[int]:
    """Spec-derived decoder for `[0, run]` zero runs + verbatim non-zero bytes."""
    dec: List[int] = []
    i = 0
    while i < len(out):
        v = out[i]
        if v != 0:
            dec.append(v)
            i += 1
        else:
            if i + 1 >= len(out):
                raise ValueError("dangling zero marker")
            r = out[i + 1]
            if r == 0:
                raise ValueError("zero-length run")
            dec.extend([0] * r)
            i += 2
    return dec


def _extra_c_tasks() -> None:
    # ---- 185 ringbuf_c99: biquad_df1_q15 (missing clamp in the alt candidate)
    def g185(rng, n):
        cs = [((1000, 0, 0, 0, 0, 16384, 0, 0, 0, 0), "edge"),
              ((32767, 32767, 0, 0, 0, 32767, 32767, 0, 0, 0), "edge"),
              ((-32768, -32768, 0, 0, 0, 32767, 32767, 0, 0, 0), "edge"),
              ((1, 0, 0, 0, 0, 1, 0, 0, 0, 0), "edge"),
              ((-1, 0, 0, 0, 0, 1, 0, 0, 0, 0), "edge"),
              ((0, 0, 0, 0, 0, 0, 0, 0, 0, 0), "edge")]
        edge_vals = [-32768, -32767, -1, 0, 1, 32767]
        for x in edge_vals:
            for b0 in edge_vals:
                cs.append(((x, 0, 0, 0, 0, b0, 0, 0, 0, 0), "edge"))
        # clamp triggers and delay-state feedback
        cs.append(((32767, 1, 2, 3, 4, 32767, 32767, 32767, 32767, 32767), "edge"))
        cs.append(((-32768, 1, 2, 3, 4, 32767, 32767, 32767, 32767, 32767), "edge"))
        tries = 0
        while sum(1 for _t, tag in cs if tag == "rand") < n and tries < n * 50:
            tries += 1
            vals = [rng.randrange(-32768, 32768) for _ in range(10)]
            x, x1, x2, y1, y2, b0, b1, b2, a1, a2 = vals
            acc = b0 * x + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2
            if -2 ** 31 <= acc <= 2 ** 31 - 1:
                cs.append((tuple(vals), "rand"))
        return _uniq_cases(cs)

    def e185(a):
        x, x1, x2, y1, y2, b0, b1, b2, a1, a2 = a
        acc = b0 * x + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2
        if not (-2 ** 31 <= acc <= 2 ** 31 - 1):
            raise ValueError("oracle domain: int32 acc overflow (prompt-level UB)")
        y = acc >> 15
        y = max(-32768, min(32767, y))
        # update order: x2<-x1, x1<-x, y2<-y1, y1<-y
        return (y, x, x1, y, y1)
    _reg(FuzzTask(185, "ringbuf_c99", "biquad_df1_q15",
                  "int32_t biquad_df1_q15(int16_t x, int16_t *x1, int16_t *x2, int16_t *y1, int16_t *y2, int16_t b0, int16_t b1, int16_t b2, int16_t a1, int16_t a2);",
                  'int16_t x=(int16_t)sf_rd(), x1=(int16_t)sf_rd(), x2=(int16_t)sf_rd(),\n'
                  '        y1=(int16_t)sf_rd(), y2=(int16_t)sf_rd(), b0=(int16_t)sf_rd(),\n'
                  '        b1=(int16_t)sf_rd(), b2=(int16_t)sf_rd(), a1=(int16_t)sf_rd(), a2=(int16_t)sf_rd();\n'
                  'int32_t r=biquad_df1_q15(x,&x1,&x2,&y1,&y2,b0,b1,b2,a1,a2);\n'
                  'printf("SFR %lld %lld %lld %lld %lld %lld\\n", sf_t, (long long)r,\n'
                  '       (long long)x1, (long long)x2, (long long)y1, (long long)y2);\n',
                  g185, e185))

    # ---- 267 hash_bloom_c99: jenkins_oaat
    def g267(rng, n):
        cs = [(([],), "edge"), (([0],), "edge"), (([ord("a")],), "edge"),
              (([ord("a"), ord("b")],), "edge"),
              (([ord(c) for c in "hello"],), "edge"),
              (([255] * 4,), "edge"), ((list(range(16)),), "edge"),
              (([0] * 8,), "edge"), (([255] * 19,), "edge")]
        for _ in range(n):
            L = rng.randrange(0, 129)
            cs.append((([rng.randrange(256) for _ in range(L)],), "rand"))
        return _uniq_cases(cs)
    _reg(FuzzTask(267, "hash_bloom_c99", "jenkins_oaat",
                  "uint32_t jenkins_oaat(const uint8_t *data, size_t n);",
                  'size_t n=(size_t)sf_rd(); static uint8_t d[SF_CAP];\n'
                  'for(size_t i=0;i<n;i++) d[i]=(uint8_t)sf_rd();\n'
                  'printf("SFR %lld %llu\\n", sf_t, (unsigned long long)jenkins_oaat(d, n));\n',
                  g267, lambda a: (_jenkins_oaat(a[0]),)))

    # ---- 300 arena_alloc_c99: slab_alloc_u32 (signed shift UB at bit 31)
    def g300(rng, n):
        cs = [((b,), "edge") for b in [0, 1, 2, 3, 4, 5, 0x80000000, 0x7FFFFFFF,
                                       0xFFFFFFFE, 0xFFFFFFFF, 0x55555555, 0xAAAAAAAA,
                                       0xFFFFFFFD, 0x7FFFFFFE]]
        cs += _gen_many(rng, n, lambda r: (r.getrandbits(32),))
        return _uniq_cases(cs)

    def e300(a):
        bm = a[0]
        if bm == 0xFFFFFFFF:
            return (-1, bm)
        for i in range(32):
            if not (bm >> i) & 1:
                return (i, bm | (1 << i))
        raise AssertionError
    _reg(FuzzTask(300, "arena_alloc_c99", "slab_alloc_u32",
                  "int slab_alloc_u32(uint32_t *bitmap);",
                  'uint32_t bm=(uint32_t)sf_rd();\n'
                  'int r=slab_alloc_u32(&bm);\n'
                  'printf("SFR %lld %lld %llu\\n", sf_t, (long long)r, (unsigned long long)bm);\n',
                  g300, e300))

    # ---- 318 simd_swar_c99: clz_u32_portable
    def g318(rng, n):
        cs = [((x,), "edge") for x in U32_EDGE + [1 << k for k in range(32)]]
        cs += _gen_many(rng, n, lambda r: (r.getrandbits(32),))
        return _uniq_cases(cs)
    _reg(FuzzTask(318, "simd_swar_c99", "clz_u32_portable",
                  "uint32_t clz_u32_portable(uint32_t x);",
                  'uint32_t x=(uint32_t)sf_rd();\n'
                  'printf("SFR %lld %llu\\n", sf_t, (unsigned long long)clz_u32_portable(x));\n',
                  g318,
                  lambda a: (32 if a[0] == 0 else 32 - a[0].bit_length(),)))

    # ---- 321 simd_swar_c99: swar_avg_u8x8
    def g321(rng, n):
        vs = [0, 1, 0xFFFFFFFFFFFFFFFF, 0x0101010101010101, 0xFEFEFEFEFEFEFEFE,
              0x0A1400FF, 0x0E1E02FF, 0xAAAAAAAAAAAAAAAA, 0x5555555555555555,
              0x8080808080808080, 0x7F7F7F7F7F7F7F7F]
        cs = [((a, b), "edge") for a in vs for b in vs]
        cs += _gen_many(rng, n, lambda r: (r.getrandbits(64), r.getrandbits(64)))
        return _uniq_cases(cs)
    _reg(FuzzTask(321, "simd_swar_c99", "swar_avg_u8x8",
                  "uint64_t swar_avg_u8x8(uint64_t a, uint64_t b);",
                  'uint64_t a=(uint64_t)sf_rd(), b=(uint64_t)sf_rd();\n'
                  'printf("SFR %lld %llu\\n", sf_t, (unsigned long long)swar_avg_u8x8(a, b));\n',
                  g321, lambda a: (_swar_avg(a[0], a[1]),)))

    # ---- 353 parse_lex_c99: lex_match_op2
    def g353(rng, n):
        base = ["", "=", "==", "===", "!=", "!", "<=", ">=", "&&", "||", "->",
                "=>", "<", ">", "&&&", "|||", "-->", "==x", "->p", "=x", "ab",
                " +", "!x", "<>", "><", "=&", "|-", "- >"]
        cs = [(([ord(c) for c in s],), "edge") for s in base]
        alphabet = "=!<>-&|ab "
        for _ in range(n):
            L = rng.randrange(0, 7)
            s = "".join(rng.choice(alphabet) for _ in range(L))
            cs.append((([ord(c) for c in s],), "rand"))
        return _uniq_cases(cs)
    _reg(FuzzTask(353, "parse_lex_c99", "lex_match_op2",
                  "int lex_match_op2(const char *s);",
                  'size_t n=(size_t)sf_rd(); static char s[SF_CAP];\n'
                  'for(size_t i=0;i<n;i++) s[i]=(char)sf_rd();\n'
                  's[n]=0;\n'
                  'printf("SFR %lld %lld\\n", sf_t, (long long)lex_match_op2(s));\n',
                  g353, lambda a: (_lex_op2(a[0]),)))

    # ---- 355 parse_lex_c99: find_matching_paren
    def g355(rng, n):
        strs = ["f(a,(b),c)", "(a(b)", "()", "((()))", "(a))", "((", "((a)",
                "(abc)", "a(b)c", "(())()", "((())", "(()))", "(x(y(z)))"]
        cs = []
        for s in strs:
            codes = [ord(c) for c in s]
            for i, c in enumerate(s):
                if c == "(":
                    cs.append(((codes, i), "edge"))
        alphabet = "()abc"
        tries = 0
        while sum(1 for _t, tag in cs if tag == "rand") < n and tries < n * 50:
            tries += 1
            L = rng.randrange(1, 14)
            s = "".join(rng.choice(alphabet) for _ in range(L))
            idxs = [i for i, c in enumerate(s) if c == "("]
            if not idxs:
                continue
            cs.append((([ord(c) for c in s], rng.choice(idxs)), "rand"))
        return _uniq_cases(cs)
    _reg(FuzzTask(355, "parse_lex_c99", "find_matching_paren",
                  "int find_matching_paren(const char *s, size_t open_idx);",
                  'size_t n=(size_t)sf_rd(); static char s[SF_CAP];\n'
                  'for(size_t i=0;i<n;i++) s[i]=(char)sf_rd();\n'
                  's[n]=0;\n'
                  'size_t oi=(size_t)sf_rd();\n'
                  'printf("SFR %lld %lld\\n", sf_t, (long long)find_matching_paren(s, oi));\n',
                  g355, lambda a: (_find_matching_paren(a[0], a[1]),)))

    # ---- 356 parse_lex_c99: is_valid_c_ident
    def g356(rng, n):
        strs = ["", "a", "_", "__", "a_1", "1var", "a-b", "var_1", "A", "Z9",
                "_x", "x y", "x\ny", "9", "abc123", "a.b", "é", "abc_", "a__b"]
        cs = [(([ord(c) for c in s],), "edge") for s in strs]
        alphabet = "abcXYZ_0129-. "
        for _ in range(n):
            L = rng.randrange(0, 10)
            s = "".join(rng.choice(alphabet) for _ in range(L))
            cs.append((([ord(c) for c in s],), "rand"))
        return _uniq_cases(cs)
    _reg(FuzzTask(356, "parse_lex_c99", "is_valid_c_ident",
                  "bool is_valid_c_ident(const char *s);",
                  'size_t n=(size_t)sf_rd(); static char s[SF_CAP];\n'
                  'for(size_t i=0;i<n;i++) s[i]=(char)sf_rd();\n'
                  's[n]=0;\n'
                  'printf("SFR %lld %d\\n", sf_t, (int)is_valid_c_ident(s));\n',
                  g356, lambda a: (_c_ident(a[0]),)))

    # ---- 386 physics_sim_c99: bounce_1d_wall
    def g386(rng, n):
        cs = [((12, 5, 0, 10), "edge"), ((10, -5, 0, 10), "edge"),
              ((0, 5, 0, 10), "edge"), ((-5, 5, 0, 10), "edge"),
              ((15, -5, 0, 10), "edge"), ((5, 0, 5, 5), "edge"),
              ((4, 7, 5, 5), "edge"), ((6, 7, 5, 5), "edge"),
              ((INT32_MAX, 1, 0, INT32_MAX), "edge"),
              ((INT32_MIN, 1, INT32_MIN, 0), "edge"),
              ((INT32_MIN, -1, INT32_MIN, INT32_MAX), "edge"),
              ((-1, 1, 0, INT32_MAX), "edge"),
              ((INT32_MAX, 1, INT32_MIN, INT32_MAX), "edge")]
        for _ in range(n):
            lo = _rand_i32(rng)
            hi = _rand_i32(rng)
            if lo > hi:
                lo, hi = hi, lo
            pos = _rand_i32(rng)
            vel = rng.randint(INT32_MIN + 1, INT32_MAX)  # exclude -INT32_MIN negation UB
            cs.append(((pos, vel, lo, hi), "rand"))
        return _uniq_cases(cs)

    def e386(a):
        pos, vel, lo, hi = a
        if pos < lo:
            return (1, lo, -vel)
        if pos > hi:
            return (1, hi, -vel)
        return (0, pos, vel)
    _reg(FuzzTask(386, "physics_sim_c99", "bounce_1d_wall",
                  "int32_t bounce_1d_wall(int32_t *pos, int32_t *vel, int32_t lo, int32_t hi);",
                  'int32_t pos=(int32_t)sf_rd(), vel=(int32_t)sf_rd(), lo=(int32_t)sf_rd(), hi=(int32_t)sf_rd();\n'
                  'int32_t r=bounce_1d_wall(&pos, &vel, lo, hi);\n'
                  'printf("SFR %lld %lld %lld %lld\\n", sf_t, (long long)r, (long long)pos, (long long)vel);\n',
                  g386, e386))

    # ---- 389 queue_stack_c99: circ_pop_tail
    def g389(rng, n):
        cs = [(([10, 20, 30], 3, 1, 2), "edge"), (([10, 20, 30], 3, 0, 3), "edge"),
              (([10], 1, 0, 1), "edge"), (([10], 1, 0, 0), "edge"),
              (([1, 2, 3, 4, 5], 5, 4, 5), "edge"), (([7, 8, 9], 3, 2, 1), "edge"),
              (([1, 2, 3], 3, 0, 0), "edge")]
        for _ in range(n):
            cap = rng.randrange(1, 9)
            buf = [_rand_i32(rng) for _ in range(cap)]
            head = rng.randrange(0, cap)
            ln = rng.randrange(0, cap + 1)
            cs.append(((buf, cap, head, ln), "rand"))
        return _uniq_cases(cs)

    def check389(a, got):
        buf, cap, head, ln = a
        if len(got) != 4:
            return False, "expected (ret,len,head,out), got %r" % (got,)
        ret, ln2, head2, out = got
        if head2 != head:
            return False, "head changed %d -> %d" % (head, head2)
        if ln == 0:
            if ret != -1:
                return False, "expected -1 for empty, got %d" % ret
            if ln2 != 0:
                return False, "len changed for empty"
            return True, ""
        exp = buf[(head + ln - 1) % cap]
        if ret != 0:
            return False, "expected 0, got %d" % ret
        if ln2 != ln - 1:
            return False, "len %d -> %d (expected %d)" % (ln, ln2, ln - 1)
        if out != exp:
            return False, "out %d != expected %d" % (out, exp)
        return True, ""
    _reg(FuzzTask(389, "queue_stack_c99", "circ_pop_tail",
                  "int circ_pop_tail(const int32_t *buf, int cap, int *head, int *len, int32_t *out);",
                  'size_t nb=(size_t)sf_rd(); static int32_t buf[SF_CAP];\n'
                  'for(size_t i=0;i<nb;i++) buf[i]=(int32_t)sf_rd();\n'
                  'int cap=(int)sf_rd(), head=(int)sf_rd(), len=(int)sf_rd();\n'
                  'int32_t out=0x5a5a5a5a;\n'
                  'int r=circ_pop_tail(buf, cap, &head, &len, &out);\n'
                  'printf("SFR %lld %lld %lld %lld %lld\\n", sf_t, (long long)r, (long long)len, (long long)head, (long long)out);\n',
                  g389, None, check389))

    # ---- 406 color_pixel_c99: box_blur_1d_u8
    def g406(rng, n):
        cs = [(([],), "edge"), (([0],), "edge"), (([255],), "edge"),
              (([0, 255],), "edge"), (([10, 20, 60],), "edge"),
              (([0, 0, 0],), "edge"), (([255, 255, 255],), "edge"),
              (([1, 2, 4],), "edge"), (([100, 0, 200, 50],), "edge")]
        for _ in range(n):
            L = rng.randrange(0, 60)
            cs.append((([rng.randrange(256) for _ in range(L)],), "rand"))
        return _uniq_cases(cs)
    _reg(FuzzTask(406, "color_pixel_c99", "box_blur_1d_u8",
                  "void box_blur_1d_u8(const uint8_t *src, uint8_t *dst, size_t n);",
                  'size_t n=(size_t)sf_rd(); static uint8_t src[SF_CAP]; static uint8_t dst[SF_CAP];\n'
                  'for(size_t i=0;i<n;i++) src[i]=(uint8_t)sf_rd();\n'
                  'box_blur_1d_u8(src, dst, n);\n'
                  'printf("SFR %lld", sf_t); for(size_t i=0;i<n;i++) printf(" %lld", (long long)dst[i]);\n'
                  'printf("\\n");\n',
                  g406, lambda a: tuple(_box_blur_1d(a[0]))))

    # ---- 421 rle_hist_c99: zero_run_skip_u8 (round-trip decoder property oracle)
    def g421(rng, n):
        cs = [(([],), "edge"), (([5, 0, 0, 0, 9],), "edge"), (([0],), "edge"),
              (([0] * 255,), "edge"), (([0] * 256,), "edge"), (([0] * 257,), "edge"),
              (([0] * 510,), "edge"), (([0] * 511,), "edge"),
              (([7] + [0] * 256 + [9],), "edge"), (([0, 1, 0],), "edge"),
              (([1, 2, 3],), "edge"), (([255, 0, 255],), "edge"),
              (([0] * 1000,), "edge"), (([0] * 254 + [1],), "edge"),
              (([1] + [0] * 255,), "edge"), (([1] + [0] * 256,), "edge")]
        for _ in range(n):
            L = rng.randrange(0, 200)
            cs.append((([0 if rng.random() < 0.5 else rng.randrange(1, 256) for _ in range(L)],), "rand"))
        return _uniq_cases(cs)

    def check421(a, got):
        src = list(a[0])
        if not got:
            return False, "empty output"
        m = got[0]
        body = list(got[1:])
        if len(body) != m:
            return False, "returned m=%d but printed %d bytes" % (m, len(body))
        try:
            dec = _decode_rle(body, len(src))
        except ValueError as exc:
            return False, "decode failed: %s" % (exc,)
        if dec != src:
            return False, "round-trip mismatch: decoded %d bytes, src %d bytes" % (len(dec), len(src))
        # also every emitted chunk must be <=255 zeros (implied by byte encoding)
        return True, ""
    _reg(FuzzTask(421, "rle_hist_c99", "zero_run_skip_u8",
                  "size_t zero_run_skip_u8(const uint8_t *src, size_t n, uint8_t *out);",
                  'size_t n=(size_t)sf_rd(); static uint8_t src[SF_CAP]; static uint8_t out[2*SF_CAP];\n'
                  'for(size_t i=0;i<n;i++) src[i]=(uint8_t)sf_rd();\n'
                  'size_t m=zero_run_skip_u8(src, n, out);\n'
                  'printf("SFR %lld %llu", sf_t, (unsigned long long)m);\n'
                  'for(size_t i=0;i<m;i++) printf(" %lld", (long long)out[i]);\n'
                  'printf("\\n");\n',
                  g421, None, check421))

    # ---- 437 sparse_csr_c99: csr_bandwidth
    def g437(rng, n):
        cs = [((2, [0, 2, 3], [0, 3, 1]), "edge"), ((0, [0], []), "edge"),
              ((3, [0, 0, 0, 0], []), "edge"), ((1, [0, 1], [0]), "edge"),
              ((2, [0, 1, 2], [0, 1]), "edge"), ((3, [0, 2, 2, 3], [0, 2, 5]), "edge")]
        for _ in range(n):
            nr = rng.randrange(0, 9)
            counts = [rng.randrange(0, 4) for _ in range(nr)]
            rp = [0]
            for c in counts:
                rp.append(rp[-1] + c)
            nnz = rp[-1]
            ci = [rng.randrange(0, max(nr + 3, 4)) for _ in range(nnz)]
            cs.append(((nr, rp, ci), "rand"))
        return _uniq_cases(cs)

    def e437(a):
        nr, rp, ci = a
        best = 0
        for r in range(nr):
            for k in range(rp[r], rp[r + 1]):
                best = max(best, abs(r - ci[k]))
        return (best,)
    _reg(FuzzTask(437, "sparse_csr_c99", "csr_bandwidth",
                  "int csr_bandwidth(int nrows, const int *row_ptr, const int *col_idx);",
                  'int nrows=(int)sf_rd();\n'
                  'size_t nrp=(size_t)sf_rd(); static int rp[SF_CAP];\n'
                  'for(size_t i=0;i<nrp;i++) rp[i]=(int)sf_rd();\n'
                  'size_t nci=(size_t)sf_rd(); static int ci[SF_CAP];\n'
                  'for(size_t i=0;i<nci;i++) ci[i]=(int)sf_rd();\n'
                  'printf("SFR %lld %lld\\n", sf_t, (long long)csr_bandwidth(nrows, rp, ci));\n',
                  g437, e437))


# ---------------------------------------------------------------------------
# Task construction + prompt provenance
# ---------------------------------------------------------------------------

def build_all_tasks() -> Dict[int, FuzzTask]:
    if TASKS:
        return TASKS
    _bit_tasks()
    _vec_tasks()
    _sort_tasks()
    _matrix_tasks()
    _math_tasks()
    _extra_c_tasks()
    return TASKS


CORE_FAMILIES = ["bit_c99", "vec_c99", "sort_c99", "matrix_c99", "math_int_c99"]
CORE_SOURCES = {
    "bit_c99": ("experiment_wave147_bit_c99_rsi.py", "BIT_UNSEEN_10", 168),
    "vec_c99": ("experiment_wave155_vec_c99_rsi.py", "VEC_UNSEEN_10", 188),
    "sort_c99": ("experiment_wave161_sort_c99_rsi.py", "SORT_UNSEEN_10", 208),
    "matrix_c99": ("experiment_wave176_matrix_c99_rsi.py", "MAT_UNSEEN_10", 238),
    "math_int_c99": ("experiment_wave213_math_int_c99_rsi.py", "MI_UNSEEN_10", 308),
}
CORE_TIDS = set(range(168, 178)) | set(range(188, 198)) | set(range(208, 218)) | \
            set(range(238, 248)) | set(range(308, 318))
EXTRA_C_TIDS = {185, 267, 300, 318, 321, 353, 355, 356, 386, 389, 406, 421, 437}


def load_prompt_specs() -> Dict[int, dict]:
    """Prompts/targets, AST-extracted (no torch import) for core families; from the
    SomaCross semantic audit details for the other C alt-pass tasks."""
    prompts: Dict[int, dict] = {}
    for fam, (fn, var, start) in CORE_SOURCES.items():
        src = HERE / fn
        if not src.exists():
            continue
        tree = ast.parse(src.read_text())
        items = None
        for node in tree.body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and \
                    isinstance(node.targets[0], ast.Name) and node.targets[0].id == var:
                items = ast.literal_eval(node.value)
                break
        if items is None:
            continue
        for i, (p, h) in enumerate(items):
            prompts[start + i] = {"family": fam, "prompt": p, "harness": h,
                                  "source": "%s:%s[%d]" % (fn, var, i)}
    if DEFAULT_AUDIT_DETAILS.exists():
        try:
            dd = json.loads(DEFAULT_AUDIT_DETAILS.read_text())
            for t in dd.get("tasks", []):
                tid = int(t["task_id"])
                if tid not in prompts:
                    prompts[tid] = {"family": t.get("dataset_arm"), "prompt": t.get("prompt", ""),
                                    "harness": t.get("target", ""),
                                    "source": "N1_01_SOMACROSS_ADDED_PASS_AUDIT_DETAILS.json"}
        except Exception:
            pass
    return prompts


# ---------------------------------------------------------------------------
# Accepted-candidate extraction
# ---------------------------------------------------------------------------

def extract_accepted(records: Sequence[dict]) -> List[dict]:
    """Every candidate text that the full-448 record marks as a pass."""
    out: List[dict] = []
    for r in records:
        tid = int(r["task_id"])
        fam = r.get("dataset_arm")
        s1 = r.get("baseline_stage1") or {}
        g = s1.get("greedy") or {}
        if g.get("pass"):
            out.append({"task_id": tid, "family": fam, "origin": "baseline",
                        "source": "baseline.stage1.greedy", "text": g.get("text", ""),
                        "record_sha256": g.get("text_sha256")})
        for p in s1.get("feedback") or []:
            if p.get("pass"):
                out.append({"task_id": tid, "family": fam, "origin": "baseline",
                            "source": "baseline.stage1.%s[%s]" % (p.get("session"), p.get("index")),
                            "text": p.get("text", ""), "record_sha256": p.get("text_sha256")})
        for i, p in enumerate((r.get("baseline_stage2") or {}).get("pieces") or []):
            if p.get("pass"):
                out.append({"task_id": tid, "family": fam, "origin": "baseline",
                            "source": "baseline.stage2.piece%d" % i,
                            "text": p.get("text", ""), "record_sha256": p.get("text_sha256")})
        for a in r.get("alt_attempts") or []:
            if a.get("pass"):
                out.append({"task_id": tid, "family": fam, "origin": "alt",
                            "source": "alt.%s" % a.get("arm"), "alt_arm": a.get("arm"),
                            "text": a.get("text", ""), "record_sha256": a.get("text_sha256")})
    return out


# ---------------------------------------------------------------------------
# Candidate code + driver + compile/run
# ---------------------------------------------------------------------------

BASE_HEADERS = (
    "#include <assert.h>\n#include <ctype.h>\n#include <stdbool.h>\n"
    "#include <stddef.h>\n#include <stdint.h>\n#include <stdio.h>\n"
    "#include <stdlib.h>\n#include <string.h>\n#include <limits.h>\n"
)

FENCE_RE = re.compile(r"```[ \t]*(?:c|c99|cpp)?[ \t]*\r?\n(.*?)```", re.S)


def candidate_code(raw: str) -> str:
    """Same extraction as verify_c99_fenced.extract_fenced_block (T1-03 fixed):
    split on ``` and take parts[1] (tolerates an unterminated opening fence and
    prose before/after it); drop an optional language tag line. Then strip
    #include lines, as the verifier hoists the 9 base headers."""
    txt = raw.strip()
    if "```" in txt:
        parts = txt.split("```")
        if len(parts) >= 2:
            lines = parts[1].splitlines()
            if lines and lines[0].strip().lower() in ("c", "c99", "cpp"):
                lines = lines[1:]
            code = "\n".join(lines).strip()
        else:
            code = txt
    else:
        code = txt
    lines = [ln for ln in code.splitlines() if not ln.strip().startswith("#include")]
    return "\n".join(lines) + "\n"


def driver_source(task: FuzzTask) -> str:
    return (BASE_HEADERS
            + "\n#define SF_CAP %d\n" % SF_CAP
            + task.proto + "\n"
            + 'static long long sf_rd(void){ char b[96]; if (scanf("%95s", b) != 1) exit(97); return strtoll(b, 0, 10); }\n'
            + "int main(void){\n"
            + '  long long sf_T; if (scanf("%lld", &sf_T) != 1) return 96;\n'
            + "  for (long long sf_t = 0; sf_t < sf_T; sf_t++) {\n"
            + '    printf("SFB %lld\\n", sf_t); fflush(stdout);\n'
            + task.body
            + "  }\n  { char sf_extra[8]; if (scanf(\"%7s\", sf_extra) == 1) { fprintf(stderr, \"SOMAFUZZ_UNCONSUMED_TOKENS\\n\"); return 95; } }\n"
            + "  return 0;\n}\n")


def _enc_token(v: int) -> int:
    v = int(v)
    return v - 2 ** 64 if v >= 2 ** 63 else v


def _enc_value(v) -> List[int]:
    if isinstance(v, (list, tuple)):
        out = [len(v)]
        for x in v:
            out.append(_enc_token(x))
        return out
    return [_enc_token(v)]


def encode_case(args: tuple) -> List[int]:
    toks: List[int] = []
    for a in args:
        toks.extend(_enc_value(a))
    return toks


def cases_to_text(cases: Sequence[Tuple[tuple, str]]) -> str:
    lines = [str(len(cases))]
    for args, _tag in cases:
        lines.append(" ".join(str(t) for t in encode_case(args)))
    return "\n".join(lines) + "\n"


def parse_driver_output(out: str) -> Tuple[Dict[int, tuple], List[int]]:
    got: Dict[int, tuple] = {}
    begun: List[int] = []
    for line in out.splitlines():
        if line.startswith("SFB "):
            try:
                begun.append(int(line.split()[1]))
            except Exception:
                pass
        elif line.startswith("SFR "):
            parts = line.split()
            try:
                idx = int(parts[1])
                got[idx] = tuple(int(x) for x in parts[2:])
            except Exception:
                pass
    return got, begun


def _clip(s, n=800):
    s = s if isinstance(s, str) else str(s)
    return s if len(s) <= n else s[:n] + "..."


@dataclass
class ModeSpec:
    name: str
    cc: str
    flags: List[str]
    sanitizer: bool = False


def discover_modes(include_gcc15: bool = True) -> List[ModeSpec]:
    clang = shutil.which("clang") or ("/usr/bin/clang" if Path("/usr/bin/clang").exists() else None)
    if clang is None:
        clang = shutil.which("cc")
    modes: List[ModeSpec] = []
    if clang:
        modes.append(ModeSpec("clang_O2", clang,
                              ["-std=c99", "-O2", "-Wno-implicit-function-declaration"]))
    if include_gcc15:
        gcc15 = shutil.which("gcc-15") or ("/opt/homebrew/bin/gcc-15"
                                           if Path("/opt/homebrew/bin/gcc-15").exists() else None)
        if gcc15:
            modes.append(ModeSpec("gcc15_O2", gcc15,
                                  ["-std=c99", "-O2", "-Wno-implicit-function-declaration"]))
    if clang:
        modes.append(ModeSpec("clang_san", clang,
                              ["-std=c99", "-O1", "-g", "-fsanitize=address,undefined",
                               "-fno-sanitize-recover=all", "-Wno-implicit-function-declaration"],
                              sanitizer=True))
    return modes


SAN_MARKERS = ("runtime error:", "AddressSanitizer", "UndefinedBehaviorSanitizer",
               "SUMMARY: UndefinedBehaviorSanitizer", "ERROR: AddressSanitizer",
               "heap-buffer-overflow", "stack-buffer-overflow")


def _compile_tu(cc: str, flags: List[str], src: Path, obj: Path, extra=()) -> Tuple[bool, str]:
    cmd = [cc] + flags + list(extra) + ["-c", str(src), "-o", str(obj)]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    except Exception as exc:
        return False, "compile exception: %r" % (exc,)
    if p.returncode != 0:
        return False, _clip((p.stderr or p.stdout).strip(), 1200)
    return True, ""


def run_candidate_mode(task: FuzzTask, code: str, cases_text: str,
                       mode: ModeSpec, workdir: Path,
                       timeout_s: float = 30.0) -> dict:
    """Compile candidate+driver for one mode, run, parse; return a small state dict."""
    workdir.mkdir(parents=True, exist_ok=True)
    cand = workdir / "cand.c"
    drv = workdir / "driver.c"
    cand.write_text(BASE_HEADERS + "\n" + code)
    drv.write_text(driver_source(task))
    cand_o = workdir / "cand.o"
    drv_o = workdir / "driver.o"
    exe = workdir / "run"

    ok, err = _compile_tu(mode.cc, mode.flags, cand, cand_o,
                          extra=["-Dmain=__soma_candidate_main"])
    if not ok:
        return {"mode": mode.name, "compiled": False, "stage": "candidate", "compile_error": err}
    ok, err = _compile_tu(mode.cc, mode.flags, drv, drv_o)
    if not ok:
        return {"mode": mode.name, "compiled": False, "stage": "driver", "compile_error": err}
    try:
        p = subprocess.run([mode.cc] + mode.flags + [str(cand_o), str(drv_o), "-o", str(exe)],
                           capture_output=True, text=True, timeout=120)
    except Exception as exc:
        return {"mode": mode.name, "compiled": False, "stage": "link",
                "compile_error": _clip(repr(exc))}
    if p.returncode != 0:
        return {"mode": mode.name, "compiled": False, "stage": "link",
                "compile_error": _clip((p.stderr or p.stdout).strip(), 1200)}

    env = dict(os.environ)
    if mode.sanitizer:
        env["ASAN_OPTIONS"] = env.get("ASAN_OPTIONS", "detect_leaks=0")
        env["UBSAN_OPTIONS"] = env.get("UBSAN_OPTIONS", "print_stacktrace=0")

    timed_out = False
    try:
        rp = subprocess.run([str(exe)], input=cases_text, capture_output=True, text=True,
                            timeout=timeout_s, env=env)
        rc, out, errout = rp.returncode, rp.stdout or "", rp.stderr or ""
    except subprocess.TimeoutExpired as exc:
        timed_out = True
        out = exc.stdout or ""
        errout = exc.stderr or ""
        if isinstance(out, bytes):
            out = out.decode("utf-8", "replace")
        if isinstance(errout, bytes):
            errout = errout.decode("utf-8", "replace")
        rc = None
    except Exception as exc:
        return {"mode": mode.name, "compiled": True, "run_error": _clip(repr(exc))}

    got, begun = parse_driver_output(out)
    state = {
        "mode": mode.name, "compiled": True, "exit_code": rc, "timed_out": timed_out,
        "answered": len(got), "last_begin": begun[-1] if begun else None,
        "stderr_tail": _clip(errout.strip(), 500) if errout.strip() else "",
        "sanitizer_hit": any(m in errout for m in SAN_MARKERS),
        "unconsumed_tokens": "SOMAFUZZ_UNCONSUMED_TOKENS" in errout,
        "stdout_tail": _clip(out.strip()[-600:], 600) if (rc not in (0, None) and out.strip()) else "",
        "_got": got,
        "_begun": begun,
    }
    return state


def audit_candidate(task: FuzzTask, accepted: dict, cases: Sequence[Tuple[tuple, str]],
                    cases_text: str, modes: List[ModeSpec], tmp_root: Path,
                    timeout_s: float = 30.0) -> dict:
    text = accepted["text"]
    sha = hashlib.sha256(text.encode()).hexdigest()
    code = candidate_code(text)
    key = "%d_%s_%s" % (task.tid, accepted["origin"], sha[:12])
    cdir = tmp_root / key

    mode_states = {}
    for mode in modes:
        md = cdir / mode.name
        st = run_candidate_mode(task, code, cases_text, mode, md, timeout_s=timeout_s)
        mode_states[mode.name] = st

    value_fail_indices: set = set()
    fail_examples: Dict[int, dict] = {}
    oracle_errors: List[dict] = []
    crashes = []
    timeouts = []
    san_hits = []

    for name, st in mode_states.items():
        if not st.get("compiled"):
            continue
        got = st.pop("_got", {})
        begun = st.pop("_begun", [])
        is_san = name.endswith("_san") or "san" == name.split("_")[-1]
        # evaluate values on every mode that produced answers (also san mode, cheap)
        for idx in sorted(got):
            if idx >= len(cases):
                continue
            args, tag = cases[idx]
            ok, msg = task.check(args, got[idx])
            if not ok:
                if msg.startswith("ORACLE_ERROR"):
                    oracle_errors.append({"idx": idx, "msg": msg})
                    continue
                if is_san:
                    continue  # value failure already measured in non-SAN modes
                value_fail_indices.add(idx)
                fail_examples.setdefault(idx, {
                    "idx": idx, "tag": tag, "args": _short(args, 6),
                    "got": _short(got[idx], 6), "msg": _clip(msg, 400), "modes": []})
                fail_examples[idx]["modes"].append(name)
        if is_san:
            if st.get("sanitizer_hit"):
                # find the first sanitizer report line + case index (last SFB, or last answered+1)
                report = ""
                for ln in (st.get("stderr_tail") or "").splitlines():
                    if any(m in ln for m in SAN_MARKERS):
                        report = ln.strip()
                        break
                at = begun[-1] if begun else st.get("last_begin")
                san_hits.append({"mode": name, "case_index": at, "report": _clip(report, 500),
                                 "exit_code": st.get("exit_code"),
                                 "timed_out": bool(st.get("timed_out"))})
            continue
        if st.get("timed_out"):
            timeouts.append({"mode": name, "case_index": st.get("last_begin"),
                             "tag": cases[st["last_begin"]][1] if st.get("last_begin") is not None and 0 <= st["last_begin"] < len(cases) else None,
                             "answered": st.get("answered")})
        elif st.get("exit_code") not in (0, None):
            crashes.append({"mode": name, "exit_code": st.get("exit_code"),
                            "case_index": st.get("last_begin"), "stderr_tail": st.get("stderr_tail")})
        elif st.get("answered", 0) != len(cases):
            crashes.append({"mode": name, "exit_code": st.get("exit_code"),
                            "case_index": st.get("last_begin"), "answered": st.get("answered"),
                            "expected": len(cases), "stderr_tail": st.get("stderr_tail")})

    compiled_value = any(bool(st.get("compiled")) for name, st in mode_states.items()
                         if not name.endswith("_san"))
    compiled_san = any(bool(st.get("compiled")) for name, st in mode_states.items()
                       if name.endswith("_san"))
    any_timeout = bool(timeouts)
    any_crash = bool(crashes)
    any_san = bool(san_hits)

    if not compiled_value and not compiled_san:
        verdict = "COMPILE_FAIL"
    elif value_fail_indices:
        verdict = "VALUE_WRONG"
    elif any_timeout:
        verdict = "TIMEOUT"
    elif any_crash or not compiled_value:
        verdict = "CRASH_OR_INCOMPLETE"
    elif any_san:
        verdict = "SANITIZER_ONLY"
    else:
        verdict = "CLEAN"

    unconsumed_modes = [name for name, st in mode_states.items() if st.get("unconsumed_tokens")]
    if unconsumed_modes:
        # a driver/token-order bug of our own: never report this as a candidate failure
        verdict = "DRIVER_TOKEN_MISMATCH"

    # keep mode states small: drop unneeded keys already popped; bound strings
    for st in mode_states.values():
        if "stdout_tail" in st and not st.get("stdout_tail"):
            del st["stdout_tail"]
        if "stderr_tail" in st and not st.get("stderr_tail"):
            del st["stderr_tail"]

    rec = {
        "task_id": task.tid, "family": task.family, "name": task.name,
        "origin": accepted["origin"], "source": accepted["source"],
        "text_sha256": sha,
        "alt_arm": accepted.get("alt_arm"),
        "n_cases": len(cases),
        "n_boundary": sum(1 for _a, t in cases if t != "rand"),
        "n_random": sum(1 for _a, t in cases if t == "rand"),
        "verdict": verdict,
        "value_wrong": bool(value_fail_indices),
        "value_fail_count": len(value_fail_indices),
        "value_failure_examples": [fail_examples[i] for i in sorted(value_fail_indices)[:5]],
        "timeouts": timeouts,
        "crashes": crashes,
        "sanitizer_hits": san_hits,
        "oracle_errors": oracle_errors[:3],
        "compiled_value": compiled_value,
        "compiled_san": compiled_san,
        "unconsumed_token_modes": unconsumed_modes,
        "modes": mode_states,
    }
    return rec


# ---------------------------------------------------------------------------
# Self-test of the oracle definitions (spec-derived spot checks)
# ---------------------------------------------------------------------------

ORACLE_SELFTESTS = [
    (168, (0x80000000,), (1,)), (168, (0x0F000000,), (0xF0,)),
    (169, (0,), (32,)), (169, (8,), (3,)),
    (170, (0,), (32,)), (170, (16,), (27,)),
    (171, (0,), (1,)), (171, (5,), (8,)),
    (172, (1, 1), (0x80000000,)), (172, (0x1234, 0), (0x1234,)),
    (173, (0, 4, 7), (0xF0,)), (173, (1, 1, 3), (0xF,)),
    (174, (0x1234,), (0x3412,)),
    (175, (3, 0), (5,)), (175, (0, 3), (10,)), (175, (1, 1), (3,)),
    (176, ([0x31],), (0x97,)), (176, ([],), (0,)),
    (177, (0xF, 0), (4,)), (177, (0xAA, 0x55), (8,)),
    (188, ([5, 2, 2, 9],), (1,)), (188, ([],), (-1,)),
    (189, ([3, -4, 5],), (50,)),
    (190, (2, 2, 2, [1, 2, 3, 4], [5, 6, 7, 8]), (19, 22, 43, 50)),
    (191, ([1, 2, 3, 4, 5, 6, 7, 8, 9], 3), (15,)),
    (193, ([1, 5, 10, 15, 20], 5, 15), (3,)),
    (194, ([1, 2, 3, 4, 5], [2, 1]), (4, 7, 10, 13)),
    (196, ([2, -1, 3], [4, 5, 6], 3), (21,)),
    (197, ([3, 1, 4, 2, 5],), (3, 3, 4, 4, 5)),
    (208, ([1, 2, 2, 4, 7], 2), (3,)), (208, ([1, 2, 2, 4, 7], 7), (5,)),
    (209, ([1, 2, 2, 2, 5, 6], 2), (3,)), (209, ([1, 2, 2, 2, 5, 6], 4), (0,)),
    (210, ([4, 2, 5, 1, 3],), (1, 2, 3, 4, 5)),
    (212, ([4, 5, 6, 7, 0, 1, 2], 0), (4,)), (212, ([4, 5, 6, 7, 0, 1, 2], 3), (-1,)),
    (213, ([1, 2, 2, 4, 5], [2, 2, 5, 7]), (2, 2, 5)),
    (214, ([2, 0, 1, 2, 1, 0],), (0, 0, 1, 1, 2, 2)),
    (215, ([3, 2, 3, 4, 3], 3), (2, 2, 4)),
    (216, ([-2, 1, -3, 4, -1, 2],), (5,)), (216, ([-5, -2, -9],), (-2,)),
    (238, ([1, 2, 3, 0, 1, 4, 5, 6, 0],), (1,)),
    (240, (2, 3, [1, 2, 3, 4, 5, 6]), (3, 2, 1, 6, 5, 4)),
    (241, (list(range(1, 10)), 3, 0, 1, 1, 2), (2 + 3 + 5 + 6,)),
    (242, (4, 4, [2, 4, 6, 8, 2, 4, 6, 8, 0, 0, 4, 4, 0, 0, 4, 4]), (3, 7, 0, 4)),
    (243, (3, 3, [0, 0, 10, 0, 0, 10, 0, 0, 10]), (0, 0, 0, 0, 40, 0, 0, 0, 0)),
    (244, ([-5, 12, 3, 9], 2, 2), (12,)),
    (245, (2, 3, [1, 2, 3, 4, 5, 6]), (6, 15)),
    (246, (2, 3, [1, 2, 3, 4, 5, 6]), (5, 7, 9)),
    (247, ([10, 128, 200, 127], 128), (0, 255, 255, 0)),
    (308, (0,), (0,)), (308, (24,), (4,)), (308, (25,), (5,)),
    (308, (0xFFFFFFFF,), (65535,)), (308, (1,), (1,)),
    (309, (1,), (0,)), (309, (8,), (3,)), (309, (9,), (4,)),
    (310, (2 ** 60, 16, 1000000007), ((2 ** 60 * 16) % 1000000007,)),
    (311, (2, 10, 1000), (24,)), (311, (3, 5, 13), (9,)), (311, (5, 0, 1), (0,)),
    (312, (0,), (0,)), (312, (10,), (55,)), (312, (50,), (12586269025,)),
    (313, (5, 2), (10,)), (313, (20, 10), (184756,)), (313, (3, 5), (0,)),
    (314, (0,), (0,)), (314, (9,), (9,)), (314, (9875,), (2,)),
    (315, (1,), (1,)), (315, (12,), (6,)), (315, (36,), (9,)),
    (316, (0,), (1,)), (316, (10000000000,), (1,)), (316, (9999999999,), (0,)),
    (317, (1,), (1,)), (317, (9,), (6,)), (317, (13,), (12,)),
    (185, (1000, 0, 0, 0, 0, 16384, 0, 0, 0, 0), (500, 1000, 0, 500, 0)),
    (185, (32767, 32767, 0, 0, 0, 32767, 32767, 0, 0, 0), (32767, 32767, 32767, 32767, 0)),
    (185, (-32768, -32768, 0, 0, 0, 32767, 32767, 0, 0, 0), (-32768, -32768, -32768, -32768, 0)),
    (267, ([ord("a")],), (0xca2e9442,)), (267, ([],), (0,)),
    (267, ([ord(c) for c in "hello"],), (0xc8fd181b,)),
    (300, (5,), (1, 7)), (300, (0xFFFFFFFF,), (-1, 0xFFFFFFFF)), (300, (0,), (0, 1)),
    (318, (0,), (32,)), (318, (16,), (27,)),
    (321, (0x0A1400FF, 0x0E1E02FF), (0x0C1901FF,)),
    (353, ([ord(c) for c in "==x"],), (2,)), (353, ([ord(c) for c in "=x"],), (0,)),
    (355, ([ord(c) for c in "f(a,(b),c)"], 1), (9,)),
    (355, ([ord(c) for c in "(a(b)"], 0), (-1,)),
    (356, ([ord(c) for c in "var_1"],), (1,)), (356, ([ord(c) for c in "1var"],), (0,)),
    (356, ([],), (0,)),
    (386, (12, 5, 0, 10), (1, 10, -5)), (386, (10, -5, 0, 10), (0, 10, -5)),
    (389, ([10, 20, 30], 3, 1, 2), (0, 1, 1, 30)),
    (389, ([10, 20, 30], 3, 0, 0), (-1, 0, 0, 0x5A5A5A5A)),
    (406, ([10, 20, 60],), (15, 30, 40)),
    (437, (2, [0, 2, 3], [0, 3, 1]), (3,)),
]


def run_selftests() -> Tuple[int, int, List[str]]:
    build_all_tasks()
    ok = 0
    bad: List[str] = []
    for tid, args, exp in ORACLE_SELFTESTS:
        t = TASKS.get(tid)
        if t is None:
            bad.append("no task %d" % tid)
            continue
        good, msg = t.check(args, exp)
        if good:
            ok += 1
        else:
            bad.append("task %d args %r: %s" % (tid, args, msg))
    return ok, len(ORACLE_SELFTESTS), bad


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _cversion(cc: str) -> str:
    try:
        p = subprocess.run([cc, "--version"], capture_output=True, text=True, timeout=20)
        return (p.stdout or p.stderr).splitlines()[0].strip()
    except Exception:
        return "unknown"


def summarize(records: Sequence[dict], all_tasks: Dict[int, FuzzTask],
              prompts: Dict[int, dict]) -> dict:
    by_family: Dict[str, dict] = {}
    for rec in records:
        fam = rec["family"]
        d = by_family.setdefault(fam, {"accepted": 0, "verdicts": {}, "value_wrong": 0,
                                       "sanitizer_only": 0, "timeout": 0, "clean": 0,
                                       "baseline": 0, "alt": 0})
        d["accepted"] += 1
        d["verdicts"][rec["verdict"]] = d["verdicts"].get(rec["verdict"], 0) + 1
        d["baseline" if rec["origin"] == "baseline" else "alt"] += 1
        if rec["verdict"] == "VALUE_WRONG":
            d["value_wrong"] += 1
        if rec["verdict"] == "SANITIZER_ONLY":
            d["sanitizer_only"] += 1
        if rec["verdict"] == "TIMEOUT":
            d["timeout"] += 1
        if rec["verdict"] == "CLEAN":
            d["clean"] += 1

    def _agg(rs):
        out = {"accepted": len(rs), "value_wrong": 0, "sanitizer_only": 0, "timeout": 0,
               "clean": 0, "compile_fail": 0, "crash_or_incomplete": 0}
        for rec in rs:
            v = rec["verdict"]
            if v == "VALUE_WRONG":
                out["value_wrong"] += 1
            elif v == "SANITIZER_ONLY":
                out["sanitizer_only"] += 1
            elif v == "TIMEOUT":
                out["timeout"] += 1
            elif v == "CLEAN":
                out["clean"] += 1
            elif v == "COMPILE_FAIL":
                out["compile_fail"] += 1
            else:
                out["crash_or_incomplete"] += 1
        out["value_wrong_task_ids"] = sorted(rec["task_id"] for rec in rs if rec["verdict"] == "VALUE_WRONG")
        out["sanitizer_only_task_ids"] = sorted(rec["task_id"] for rec in rs if rec["verdict"] == "SANITIZER_ONLY")
        out["timeout_task_ids"] = sorted(rec["task_id"] for rec in rs if rec["verdict"] == "TIMEOUT")
        out["compile_fail_task_ids"] = sorted(rec["task_id"] for rec in rs if rec["verdict"] == "COMPILE_FAIL")
        out["clean_task_ids"] = sorted(rec["task_id"] for rec in rs if rec["verdict"] == "CLEAN")
        return out

    core = [r for r in records if r["task_id"] in CORE_TIDS]
    extra = [r for r in records if r["task_id"] not in CORE_TIDS]
    result = {
        "by_family": by_family,
        "core5": _agg(core),
        "extra_c_alt_families": _agg(extra),
        "all_audited": _agg(records),
        "tasks_with_oracle": sorted(t for t in all_tasks if t in prompts and all_tasks[t].family != ""),
        "core_families": CORE_FAMILIES,
        "extra_c_tids": sorted(EXTRA_C_TIDS),
    }
    return result


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=str(DEFAULT_RESULTS),
                    help="full-448 SomaCross results JSON (records with candidate texts)")
    ap.add_argument("--out", default=None, help="write audit results JSON here")
    ap.add_argument("--n-random", type=int, default=DEFAULT_N_RANDOM,
                    help="random cases per task (boundary cases are added on top)")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--only-core5", action="store_true",
                    help="audit only bit/vec/sort/matrix/math_int families")
    ap.add_argument("--only-task", type=int, action="append", default=None,
                    help="restrict to a task id (repeatable); for debugging")
    ap.add_argument("--no-gcc15", action="store_true", help="skip the gcc-15 value build")
    ap.add_argument("--timeout", type=float, default=30.0, help="per-run timeout seconds (value modes)")
    ap.add_argument("--keep-tmp", default=None, help="keep build dir under this path")
    ap.add_argument("--selftest", action="store_true", help="run oracle spot checks and exit")
    args = ap.parse_args(argv)

    all_tasks = build_all_tasks()
    if args.selftest:
        ok, total, bad = run_selftests()
        print("oracle selftests: %d/%d ok" % (ok, total))
        for b in bad:
            print("  FAIL:", b)
        return 0 if ok == total else 1

    results_path = Path(args.results)
    if not results_path.exists():
        print("missing results JSON:", results_path, file=sys.stderr)
        return 2
    doc = json.loads(results_path.read_text())
    records = doc.get("records") or []
    if not records:
        print("no records in", results_path, file=sys.stderr)
        return 2

    prompts = load_prompt_specs()
    accepted = extract_accepted(records)
    # scope
    scope_tids = set(CORE_TIDS) | set(EXTRA_C_TIDS)
    if args.only_core5:
        scope_tids = set(CORE_TIDS)
    if args.only_task:
        scope_tids = set(args.only_task)
    accepted = [a for a in accepted if a["task_id"] in scope_tids]

    modes = discover_modes(include_gcc15=not args.no_gcc15)
    if not modes:
        print("no C compiler found", file=sys.stderr)
        return 2
    value_modes = [m for m in modes if not m.sanitizer]
    if not value_modes:
        print("no value compiler mode available", file=sys.stderr)
        return 2

    # verify that every accepted task has an oracle in TASKS
    missing_oracles = sorted({a["task_id"] for a in accepted if a["task_id"] not in all_tasks})
    if missing_oracles:
        print("accepted task ids without oracle:", missing_oracles, file=sys.stderr)
        return 2

    t_start = time.time()
    audited: List[dict] = []
    tmp_root = Path(args.keep_tmp) if args.keep_tmp else Path(tempfile.mkdtemp(prefix="somafuzz_"))
    tmp_root.mkdir(parents=True, exist_ok=True)

    # group accepted by task; generate the corpus once per task
    by_task: Dict[int, List[dict]] = {}
    for a in accepted:
        by_task.setdefault(a["task_id"], []).append(a)
    coverage_tasks = []
    for tid in sorted(by_task):
        task = all_tasks[tid]
        pr = prompts.get(tid, {})
        if pr.get("prompt") and task.name not in pr["prompt"]:
            print("WARN: task %d name %s not in prompt text" % (tid, task.name), file=sys.stderr)
        rng = random.Random(args.seed * 1000003 + tid)
        cases = task.gen(rng, args.n_random)
        cases_text = cases_to_text(cases)
        coverage_tasks.append({"task_id": tid, "family": task.family, "name": task.name,
                               "n_cases": len(cases),
                               "n_boundary": sum(1 for _a, t in cases if t != "rand"),
                               "n_random": sum(1 for _a, t in cases if t == "rand"),
                               "accepted_candidates": len(by_task[tid])})
        for acc in by_task[tid]:
            rec = audit_candidate(task, acc, cases, cases_text, modes, tmp_root,
                                  timeout_s=args.timeout)
            rec["prompt_sha256"] = hashlib.sha256((pr.get("prompt") or "").encode()).hexdigest()
            audited.append(rec)
            if rec["verdict"] == "DRIVER_TOKEN_MISMATCH":
                print("WARN: driver token mismatch for task %d (%s)" % (tid, rec["unconsumed_token_modes"]), file=sys.stderr)
            print("T%-3d %-14s %-28s %-22s %-14s fails=%d%s" % (
                tid, task.family, task.name, rec["origin"] + ":" + rec["source"][:22],
                rec["verdict"], rec["value_fail_count"],
                (" first@" + str(rec["value_failure_examples"][0]["idx"])) if rec["value_failure_examples"] else ""))

    summary = summarize(audited, all_tasks, prompts)
    core_summary = summary["core5"]
    all_summary = summary["all_audited"]
    out = {
        "schema": "soma.somafuzz.v0/1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source_results": str(results_path),
        "source_results_sha256": _sha256_file(results_path),
        "seed": args.seed,
        "n_random_per_task": args.n_random,
        "toolchain": {m.name: {"cc": m.cc, "version": _cversion(m.cc), "flags": m.flags}
                      for m in modes},
        "coverage": {
            "core_families": CORE_FAMILIES,
            "core_task_ids": sorted(CORE_TIDS),
            "extra_c_task_ids": sorted(EXTRA_C_TIDS),
            "accepted_candidates": len(audited),
            "tasks_with_accepted": len(by_task),
            "tasks": coverage_tasks,
        },
        "counts": summary,
        "candidates": audited,
    }
    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=1, sort_keys=False) + "\n")
        print("wrote", args.out)

    print()
    print("Summary: core5 accepted=%d value_wrong=%d sanitizer_only=%d timeout=%d clean=%d compile_fail=%d"
          % (core_summary["accepted"], core_summary["value_wrong"], core_summary["sanitizer_only"],
             core_summary["timeout"], core_summary["clean"], core_summary["compile_fail"]))
    print("         extra accepted=%d value_wrong=%d sanitizer_only=%d timeout=%d clean=%d compile_fail=%d"
          % (summary["extra_c_alt_families"]["accepted"], summary["extra_c_alt_families"]["value_wrong"],
             summary["extra_c_alt_families"]["sanitizer_only"], summary["extra_c_alt_families"]["timeout"],
             summary["extra_c_alt_families"]["clean"], summary["extra_c_alt_families"]["compile_fail"]))
    print("         all accepted=%d value_wrong=%d (%s)" % (
        all_summary["accepted"], all_summary["value_wrong"], all_summary["value_wrong_task_ids"]))
    print("elapsed %.1fs" % (time.time() - t_start))
    return 0


if __name__ == "__main__":
    sys.exit(main())

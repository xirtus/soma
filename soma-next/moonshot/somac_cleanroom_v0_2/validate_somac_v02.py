#!/usr/bin/env python3
"""CPU-only integrity / reference / oracle validation for SomaCleanroom v0.

This is NOT a candidate evaluation and produces NO capability claim.  It:
  * checks the task JSON schema and frozen field hashes;
  * compiles each reference plus two independent oracles as strict C99;
  * checks declared boundary vectors and seeded property cases against
    Python derivations, with the three C implementations cross-checked.

Only the Python standard library and the local C compiler are used.
"""

from __future__ import annotations

import argparse
import bisect
import ctypes
import hashlib
import json
import platform
import random
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path


HERE = Path(__file__).resolve().parent
TASKS_PATH = HERE / "somac_v02_tasks.json"
RESULTS_PATH = HERE / "somac_v02_validation_results.json"
PROTOCOL_PATH = HERE / "SOMACLEANROOM_V02_PROTOCOL.md"
DESIGN_PATH = HERE.parents[2] / "docs" / "soma-journal" / "SOMACLEANROOM_V0_2_DESIGN_2026-12-21.md"
FREEZE_PATH = HERE / "somac_v02_freeze.json"

CC_FLAGS = [
    "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", "-pedantic",
    "-fPIC", "-shared", "-fsanitize=undefined", "-fno-sanitize-recover=all",
]
INT32_MIN = -(1 << 31)
INT32_MAX = (1 << 31) - 1
UINT64_MAX = (1 << 64) - 1


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def canonical_json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


class Checker:
    def __init__(self) -> None:
        self.assertions = 0
        self.boundary = 0
        self.property = 0

    def eq(self, actual: object, expected: object, label: str) -> None:
        self.assertions += 1
        if actual != expected:
            raise AssertionError(f"{label}: got {actual!r}, expected {expected!r}")

    def same(self, values: list[object], expected: object, label: str) -> None:
        for index, value in enumerate(values):
            self.eq(value, expected, f"{label}[{index}]")

    def boundary_case(self) -> None:
        self.boundary += 1

    def property_case(self) -> None:
        self.property += 1


def task_rng(test_seed_hex: str, task_id: str) -> random.Random:
    raw = hashlib.sha256(f"somac-v0.2|{test_seed_hex}|{task_id}".encode("utf-8")).digest()
    return random.Random(int.from_bytes(raw[:16], "big"))


# ---------------------------------------------------------------------------
# Independent Python derivations used only to validate the C reference/oracles
# ---------------------------------------------------------------------------


def py_digit_sum(n: int, base: int) -> int:
    total = 0
    while n:
        total += n % base
        n //= base
    return total


PRIME_PREFIX = [0] * 200001


def _build_prime_prefix() -> None:
    sieve = bytearray(b"\x01") * 200001
    sieve[0:2] = b"\x00\x00"
    for candidate in range(2, 448):
        if sieve[candidate]:
            sieve[candidate * candidate:200001:candidate] = (
                b"\x00" * (((200000 - candidate * candidate) // candidate) + 1)
            )
    running = 0
    for n in range(200001):
        running += sieve[n]
        PRIME_PREFIX[n] = running


_build_prime_prefix()


def py_merge(intervals: list[list[int]]) -> list[list[int]]:
    ordered = sorted((int(a), int(b)) for a, b in intervals)
    out: list[list[int]] = []
    for a, b in ordered:
        if not out or a > out[-1][1]:
            out.append([a, b])
        elif b > out[-1][1]:
            out[-1][1] = b
    return out


def py_count_subarray_sum(values: list[int], target: int) -> int:
    count = 0
    for left in range(len(values)):
        total = 0
        for right in range(left, len(values)):
            total += values[right]
            if total == target:
                count += 1
    return count


def py_longest_valid_parentheses(s: str) -> int:
    best = 0
    for i in range(len(s)):
        balance = 0
        for j in range(i, len(s)):
            balance += 1 if s[j] == "(" else -1
            if balance < 0:
                break
            if balance == 0 and j - i + 1 > best:
                best = j - i + 1
    return best


def py_next_greater(values: list[int]) -> list[int]:
    out = []
    for i, value in enumerate(values):
        result = -1
        for j in range(i + 1, len(values)):
            if values[j] > value:
                result = j
                break
        out.append(result)
    return out


def py_min_path(grid: list[list[int]]) -> int:
    rows = len(grid)
    cols = len(grid[0])
    dp = [[0] * cols for _ in range(rows)]
    for r in range(rows):
        for c in range(cols):
            here = grid[r][c]
            if r == 0 and c == 0:
                dp[r][c] = here
            elif r == 0:
                dp[r][c] = dp[r][c - 1] + here
            elif c == 0:
                dp[r][c] = dp[r - 1][c] + here
            else:
                dp[r][c] = min(dp[r - 1][c], dp[r][c - 1]) + here
    return dp[-1][-1]


def py_schedule(jobs: list[list[int]]) -> int:
    ordered = sorted(jobs, key=lambda job: (job[1], job[0], job[2]))
    ends = [job[1] for job in ordered]
    dp = [0] * (len(ordered) + 1)
    for i, (start, _end, profit) in enumerate(ordered):
        k = bisect.bisect_right(ends, start, 0, i)
        dp[i + 1] = max(dp[i], dp[k] + profit)
    return dp[-1]


def py_edit_distance(a: bytes, b: bytes) -> int:
    previous = list(range(len(b) + 1))
    for i, byte_a in enumerate(a, 1):
        current = [i] + [0] * len(b)
        for j, byte_b in enumerate(b, 1):
            current[j] = min(
                previous[j] + 1,
                current[j - 1] + 1,
                previous[j - 1] + (byte_a != byte_b),
            )
        previous = current
    return previous[-1]


def py_inversions(values: list[int]) -> int:
    return sum(
        values[i] > values[j]
        for i in range(len(values))
        for j in range(i + 1, len(values))
    )


def py_lps(data: bytes) -> int:
    n = len(data)
    if n == 0:
        return 0
    dp = [[0] * n for _ in range(n)]
    for i in range(n):
        dp[i][i] = 1
    for length in range(2, n + 1):
        for i in range(n - length + 1):
            j = i + length - 1
            if data[i] == data[j]:
                dp[i][j] = 2 + (dp[i + 1][j - 1] if length > 2 else 0)
            else:
                dp[i][j] = max(dp[i + 1][j], dp[i][j - 1])
    return dp[0][-1]


def py_coin_change(coins: list[int], amount: int) -> int:
    unreachable = amount + 1
    dp = [unreachable] * (amount + 1)
    dp[0] = 0
    for total in range(1, amount + 1):
        for coin in coins:
            if coin <= total and dp[total - coin] != unreachable:
                dp[total] = min(dp[total], dp[total - coin] + 1)
    return -1 if dp[amount] == unreachable else dp[amount]


def py_count_bits(n: int) -> int:
    total = 0
    for bit in range(32):
        half = 1 << bit
        cycle = half << 1
        total += ((n + 1) // cycle) * half + max(0, (n + 1) % cycle - half)
    return total


def py_matrix_chain(dims: list[int], n: int) -> int:
    if n == 1:
        return 0
    dp = [[0] * n for _ in range(n)]
    for length in range(2, n + 1):
        for i in range(n - length + 1):
            j = i + length - 1
            dp[i][j] = min(
                dp[i][k] + dp[k + 1][j] + dims[i] * dims[k + 1] * dims[j + 1]
                for k in range(i, j)
            )
    return dp[0][n - 1]


def py_zero_matrix(rows: int, cols: int, values: list[int]) -> list[int]:
    if rows == 0 or cols == 0:
        return []
    zero_rows = [False] * rows
    zero_cols = [False] * cols
    for r in range(rows):
        for c in range(cols):
            if values[r * cols + c] == 0:
                zero_rows[r] = True
                zero_cols[c] = True
    out = list(values)
    for r in range(rows):
        for c in range(cols):
            if zero_rows[r] or zero_cols[c]:
                out[r * cols + c] = 0
    return out


def py_min_swaps(perm: list[int]) -> int:
    seen = [False] * len(perm)
    cycles = 0
    for i in range(len(perm)):
        if not seen[i]:
            cycles += 1
            cur = i
            while not seen[cur]:
                seen[cur] = True
                cur = perm[cur]
    return len(perm) - cycles


def py_max_product(values: list[int]) -> int:
    best = values[0]
    for left in range(len(values)):
        product = 1
        for right in range(left, len(values)):
            product *= values[right]
            best = max(best, product)
    return best


def c_int32_array(values: list[int]):
    return (ctypes.c_int32 * max(1, len(values)))(*values)


def c_int64_array(values: list[int]):
    return (ctypes.c_int64 * max(1, len(values)))(*values)


def c_byte_arg(data: bytes):
    if not data:
        return None, None
    array = (ctypes.c_ubyte * len(data))(*data)
    return array, ctypes.cast(array, ctypes.c_void_p)


# ---------------------------------------------------------------------------
# Per-task validation.  Each function receives the loaded C library, the task
# record and Checker.  Every generated input is cross-checked three ways.
# ---------------------------------------------------------------------------


def check_01(lib, task: dict, v: Checker) -> None:
    fns = [getattr(lib, task["reference_entry"]),
           getattr(lib, task["oracle_a_entry"]),
           getattr(lib, task["oracle_b_entry"])]
    for fn in fns:
        fn.argtypes = [ctypes.c_int64, ctypes.c_int32]
        fn.restype = ctypes.c_int32
    rng = task_rng(SEED_HEX, task["id"])
    for vector in task["boundary_vectors"]:
        v.boundary_case()
        value = vector["input"]["value"]
        modulus = vector["input"]["modulus"]
        derived = value % modulus
        v.eq(derived, vector["expected"], "floor_mod declared expectation")
        v.same([fn(value, modulus) for fn in fns], vector["expected"],
               "floor_mod boundary")
    rng = task_rng(SEED_HEX, task["id"])
    extremes = [-(1 << 63), -(1 << 63) + 1, INT32_MIN, -1, 0, 1, INT32_MAX,
                (1 << 63) - 1]
    for _ in range(250):
        v.property_case()
        modulus = rng.choice([1, 2, 3, 7, 2147483646, 2147483647])
        mode = rng.randrange(3)
        if mode == 0:
            value = rng.randint(-1_000_000, 1_000_000)
        elif mode == 1:
            value = rng.randint(-(1 << 63), (1 << 63) - 1)
        else:
            value = rng.choice(extremes)
        v.same([fn(value, modulus) for fn in fns], value % modulus, "floor_mod property")


def check_03(lib, task: dict, v: Checker) -> None:
    fns = [getattr(lib, task["reference_entry"]),
           getattr(lib, task["oracle_a_entry"]),
           getattr(lib, task["oracle_b_entry"])]
    for fn in fns:
        fn.argtypes = [ctypes.c_uint32]
        fn.restype = ctypes.c_uint32
    for vector in task["boundary_vectors"]:
        v.boundary_case()
        n = vector["input"]["n"]
        v.eq(PRIME_PREFIX[n], vector["expected"], "prime_count declared expectation")
        v.same([fn(n) for fn in fns], vector["expected"], "prime_count boundary")
    rng = task_rng(SEED_HEX, task["id"])
    for n in range(0, 301):
        v.property_case()
        v.same([fn(n) for fn in fns], PRIME_PREFIX[n], "prime_count small sweep")
    for _ in range(15):
        v.property_case()
        n = rng.randint(0, 200000)
        v.same([fn(n) for fn in fns], PRIME_PREFIX[n], "prime_count random")


def check_04(lib, task: dict, v: Checker) -> None:
    fns = [getattr(lib, task["reference_entry"]),
           getattr(lib, task["oracle_a_entry"]),
           getattr(lib, task["oracle_b_entry"])]
    for fn in fns:
        fn.argtypes = [ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
                       ctypes.c_size_t, ctypes.POINTER(ctypes.c_int32),
                       ctypes.POINTER(ctypes.c_int32)]
        fn.restype = ctypes.c_size_t

    def call(fn, intervals):
        n = len(intervals)
        if n == 0:
            got = fn(None, None, 0, None, None)
            return [] if got == 0 else "nonzero-empty"
        starts = c_int32_array([item[0] for item in intervals])
        ends = c_int32_array([item[1] for item in intervals])
        out_s = (ctypes.c_int32 * n)()
        out_e = (ctypes.c_int32 * n)()
        got = fn(starts, ends, n, out_s, out_e)
        return [[out_s[i], out_e[i]] for i in range(got)]

    for vector in task["boundary_vectors"]:
        v.boundary_case()
        intervals = vector["input"]["intervals"]
        derived = py_merge(intervals)
        v.eq(derived, vector["expected"], "merge declared expectation")
        v.same([call(fn, intervals) for fn in fns], vector["expected"], "merge boundary")
    rng = task_rng(SEED_HEX, task["id"])
    for _ in range(200):
        v.property_case()
        n = rng.randint(0, 20)
        intervals = []
        for _ in range(n):
            start = rng.randint(-30, 30)
            intervals.append([start, start + rng.randint(0, 15)])
        expected = py_merge(intervals)
        v.same([call(fn, intervals) for fn in fns], expected, "merge property")
    v.boundary_case()
    nested = [[-10, 100], *[[i, i] for i in range(0, 20)], [20, 120]]
    v.same([call(fn, nested) for fn in fns], py_merge(nested), "merge nested")
    v.boundary_case()
    wide = [[i * 2, i * 2 + 3] for i in range(128)]
    v.same([call(fn, wide) for fn in fns], py_merge(wide), "merge n=128")


def check_05(lib, task: dict, v: Checker) -> None:
    fns = [getattr(lib, task["reference_entry"]),
           getattr(lib, task["oracle_a_entry"]),
           getattr(lib, task["oracle_b_entry"])]
    for fn in fns:
        fn.argtypes = [ctypes.POINTER(ctypes.c_int32), ctypes.c_size_t, ctypes.c_int64]
        fn.restype = ctypes.c_uint64

    def call(fn, values, target):
        if not values:
            return fn(None, 0, target)
        array = c_int32_array(values)
        return fn(array, len(values), target)

    for vector in task["boundary_vectors"]:
        v.boundary_case()
        values = vector["input"]["a"]
        target = vector["input"]["target"]
        derived = py_count_subarray_sum(values, target)
        v.eq(derived, vector["expected"], "subarray declared expectation")
        v.same([call(fn, values, target) for fn in fns], vector["expected"],
               "subarray boundary")
    rng = task_rng(SEED_HEX, task["id"])
    for _ in range(200):
        v.property_case()
        n = rng.randint(0, 35)
        values = [rng.randint(-20, 20) for _ in range(n)]
        target = rng.randint(-60, 60)
        v.same([call(fn, values, target) for fn in fns],
               py_count_subarray_sum(values, target), "subarray property")
    v.boundary_case()
    v.same([call(fn, [0] * 512, 0) for fn in fns], 512 * 513 // 2, "subarray zeros n=512")
    v.boundary_case()
    v.same([call(fn, [INT32_MAX] * 512, 2 * INT32_MAX) for fn in fns], 511,
           "subarray int32 boundary")
    for values, target in [([INT32_MAX] * 512, 1 << 62),
                           ([INT32_MIN] * 512, -(1 << 62))]:
        v.boundary_case()
        v.same([call(fn, values, target) for fn in fns],
               py_count_subarray_sum(values, target), "subarray target bound")


def check_10(lib, task: dict, v: Checker) -> None:
    fns = [getattr(lib, task["reference_entry"]),
           getattr(lib, task["oracle_a_entry"]),
           getattr(lib, task["oracle_b_entry"])]
    for fn in fns:
        fn.argtypes = [ctypes.POINTER(ctypes.c_int32), ctypes.c_size_t, ctypes.c_size_t]
        fn.restype = ctypes.c_int64

    def call(fn, grid):
        rows = len(grid)
        cols = len(grid[0])
        flat = [value for row in grid for value in row]
        return fn(c_int32_array(flat), rows, cols)

    for vector in task["boundary_vectors"]:
        v.boundary_case()
        grid = vector["grid"]
        v.eq(py_min_path(grid), vector["expected"], "min path declared expectation")
        call_fns = fns if len(grid) <= 5 and len(grid[0]) <= 5 else fns[:2]
        v.same([call(fn, grid) for fn in call_fns], vector["expected"],
               "min path boundary")
    rng = task_rng(SEED_HEX, task["id"])
    for _ in range(150):
        v.property_case()
        rows = rng.randint(1, 8)
        cols = rng.randint(1, 8)
        grid = [[rng.randint(-20, 20) for _ in range(cols)] for _ in range(8)][:rows]
        call_fns = fns if rows <= 5 and cols <= 5 else fns[:2]
        v.same([call(fn, grid) for fn in call_fns], py_min_path(grid), "min path property")
    for rows, cols in [(1, 64), (64, 1), (64, 64)]:
        v.boundary_case()
        grid = [[rng.randint(-20, 20) for _ in range(cols)] for _ in range(rows)]
        v.same([call(fn, grid) for fn in fns[:2]], py_min_path(grid), "min path large")


def check_11(lib, task: dict, v: Checker) -> None:
    fns = [getattr(lib, task["reference_entry"]),
           getattr(lib, task["oracle_a_entry"]),
           getattr(lib, task["oracle_b_entry"])]
    for fn in fns:
        fn.argtypes = [ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64),
                       ctypes.POINTER(ctypes.c_int64), ctypes.c_size_t]
        fn.restype = ctypes.c_int64

    def call(fn, jobs):
        n = len(jobs)
        if n == 0:
            return fn(None, None, None, 0)
        starts = c_int64_array([job[0] for job in jobs])
        ends = c_int64_array([job[1] for job in jobs])
        profits = c_int64_array([job[2] for job in jobs])
        return fn(starts, ends, profits, n)

    for vector in task["boundary_vectors"]:
        v.boundary_case()
        jobs = vector["input"]["jobs"]
        v.eq(py_schedule(jobs), vector["expected"], "schedule declared expectation")
        v.same([call(fn, jobs) for fn in fns], vector["expected"], "schedule boundary")
    rng = task_rng(SEED_HEX, task["id"])
    for _ in range(150):
        v.property_case()
        n = rng.randint(0, 12)
        jobs = []
        for _ in range(n):
            start = rng.randint(-20, 30)
            jobs.append([start, start + rng.randint(1, 10), rng.randint(0, 30)])
        v.same([call(fn, jobs) for fn in fns], py_schedule(jobs), "schedule property")
    jobs = []
    for i in range(256):
        start = i * 3 + (i % 2)
        jobs.append([start, start + 4 + (i % 5), (i * 37) % 101])
    v.boundary_case()
    v.same([call(fn, jobs) for fn in (fns[0], fns[2])], py_schedule(jobs),
           "schedule n=256")


def check_12(lib, task: dict, v: Checker) -> None:
    fns = [getattr(lib, task["reference_entry"]),
           getattr(lib, task["oracle_a_entry"]),
           getattr(lib, task["oracle_b_entry"])]
    for fn in fns:
        fn.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t]
        fn.restype = ctypes.c_size_t

    def call(fn, a, b):
        arr_a, ptr_a = c_byte_arg(a)
        arr_b, ptr_b = c_byte_arg(b)
        value = fn(ptr_a, len(a), ptr_b, len(b))
        return value

    for vector in task["boundary_vectors"]:
        v.boundary_case()
        a = vector["input"]["a"].encode("utf-8")
        b = vector["input"]["b"].encode("utf-8")
        derived = py_edit_distance(a, b)
        v.eq(derived, vector["expected"], "edit declared expectation")
        call_fns = fns if len(a) <= 8 and len(b) <= 8 else fns[:2]
        v.same([call(fn, a, b) for fn in call_fns], vector["expected"], "edit boundary")
    rng = task_rng(SEED_HEX, task["id"])
    alphabet = [0, 97, 98, 255]
    for _ in range(250):
        v.property_case()
        a = bytes(rng.choice(alphabet) for _ in range(rng.randint(0, 25)))
        b = bytes(rng.choice(alphabet) for _ in range(rng.randint(0, 25)))
        derived = py_edit_distance(a, b)
        v.same([call(fn, a, b) for fn in fns[:2]], derived, "edit property")
        if len(a) <= 8 and len(b) <= 8:
            v.eq(call(fns[2], a, b), derived, "edit brute oracle property")
    a = rng.randbytes(128)
    b = rng.randbytes(128)
    v.boundary_case()
    v.same([call(fn, a, b) for fn in fns[:2]], py_edit_distance(a, b), "edit n=m=128")
    a = rng.randbytes(8)
    b = rng.randbytes(8)
    v.boundary_case()
    v.same([call(fn, a, b) for fn in fns], py_edit_distance(a, b), "edit oracle B limit")


def check_13(lib, task: dict, v: Checker) -> None:
    fns = [getattr(lib, task["reference_entry"]),
           getattr(lib, task["oracle_a_entry"]),
           getattr(lib, task["oracle_b_entry"])]
    for fn in fns:
        fn.argtypes = [ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64]
        fn.restype = ctypes.c_uint64

    for vector in task["boundary_vectors"]:
        v.boundary_case()
        base = vector["input"]["base"]
        exp = vector["input"]["exp"]
        mod = vector["input"]["mod"]
        v.eq(pow(base, exp, mod), vector["expected"], "pow_mod declared expectation")
        v.same([fn(base, exp, mod) for fn in fns], vector["expected"], "pow_mod boundary")
    rng = task_rng(SEED_HEX, task["id"])
    for index in range(250):
        v.property_case()
        base = rng.randrange(0, 1 << 64)
        mod = rng.randint(1, 1_000_000_000)
        exp = rng.randrange(0, 1 << 64) if index % 4 == 0 else rng.randint(0, 80)
        expected = pow(base, exp, mod)
        v.same([fn(base, exp, mod) for fn in fns[:2]], expected, "pow_mod property")
        if exp <= 10000:
            v.eq(fns[2](base, exp, mod), expected, "pow_mod oracle B property")
    for base, exp, mod in [(1, UINT64_MAX, 1_000_000_000),
                           (UINT64_MAX, UINT64_MAX, 1), (0, 1, 1)]:
        v.boundary_case()
        v.same([fn(base, exp, mod) for fn in fns[:2]], pow(base, exp, mod),
               "pow_mod uint64 boundary")


def check_14(lib, task: dict, v: Checker) -> None:
    fns = [getattr(lib, task["reference_entry"]),
           getattr(lib, task["oracle_a_entry"]),
           getattr(lib, task["oracle_b_entry"])]
    for fn in fns:
        fn.argtypes = [ctypes.POINTER(ctypes.c_int32), ctypes.c_size_t]
        fn.restype = ctypes.c_uint64

    def call(fn, values):
        if not values:
            return fn(None, 0)
        return fn(c_int32_array(values), len(values))

    for vector in task["boundary_vectors"]:
        v.boundary_case()
        values = vector["input"]["a"]
        v.eq(py_inversions(values), vector["expected"], "inversions declared expectation")
        v.same([call(fn, values) for fn in fns], vector["expected"], "inversions boundary")
    rng = task_rng(SEED_HEX, task["id"])
    for _ in range(250):
        v.property_case()
        values = [rng.randint(-10, 10) for _ in range(rng.randint(0, 60))]
        v.same([call(fn, values) for fn in fns], py_inversions(values), "inversions property")
    for values in [list(range(511, -1, -1)), [9] * 512, list(range(512))]:
        v.boundary_case()
        v.same([call(fn, values) for fn in fns], py_inversions(values), "inversions n=512")


def check_15(lib, task: dict, v: Checker) -> None:
    fns = [getattr(lib, task["reference_entry"]),
           getattr(lib, task["oracle_a_entry"]),
           getattr(lib, task["oracle_b_entry"])]
    for fn in fns:
        fn.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        fn.restype = ctypes.c_size_t

    def call(fn, data):
        arr, ptr = c_byte_arg(data)
        return fn(ptr, len(data))

    for vector in task["boundary_vectors"]:
        v.boundary_case()
        text = vector["input"]["s"]
        data = text.encode("ascii")
        v.eq(py_lps(data), vector["expected"], "lps declared expectation")
        v.same([call(fn, data) for fn in fns], vector["expected"], "lps boundary")
    rng = task_rng(SEED_HEX, task["id"])
    alphabet = [0, 97, 98, 255]
    for _ in range(250):
        v.property_case()
        n = rng.randint(0, 16)
        data = bytes(rng.choice(alphabet) for _ in range(n))
        v.same([call(fn, data) for fn in fns], py_lps(data), "lps property")
    for data in [b"a" * 128, (b"ab" * 64), bytes(range(128))]:
        v.boundary_case()
        v.same([call(fn, data) for fn in fns[:2]], py_lps(data), "lps n=128")


def check_16(lib, task: dict, v: Checker) -> None:
    fns = [getattr(lib, task["reference_entry"]),
           getattr(lib, task["oracle_a_entry"]),
           getattr(lib, task["oracle_b_entry"])]
    for fn in fns:
        fn.argtypes = [ctypes.POINTER(ctypes.c_int32), ctypes.c_size_t, ctypes.c_int32]
        fn.restype = ctypes.c_int32

    def call(fn, coins, amount):
        return fn(c_int32_array(coins), len(coins), amount)

    for vector in task["boundary_vectors"]:
        v.boundary_case()
        coins = vector["input"]["coins"]
        amount = vector["input"]["amount"]
        v.eq(py_coin_change(coins, amount), vector["expected"],
             "coin declared expectation")
        call_fns = fns if amount <= 20 else fns[:2]
        v.same([call(fn, coins, amount) for fn in call_fns], vector["expected"],
               "coin boundary")
    rng = task_rng(SEED_HEX, task["id"])
    for _ in range(250):
        v.property_case()
        n = rng.randint(1, 6)
        coins = [rng.randint(1, 25) for _ in range(n)]
        amount = rng.randint(0, 80)
        expected = py_coin_change(coins, amount)
        v.same([call(fn, coins, amount) for fn in fns[:2]], expected, "coin property")
        if amount <= 20:
            v.eq(fns[2](c_int32_array(coins), len(coins), amount), expected,
                 "coin oracle B property")
    for coins, amount in [([1], 100000), ([2, 3], 100000), ([100000], 1), ([2, 4, 6], 997)]:
        v.boundary_case()
        v.same([call(fn, coins, amount) for fn in fns[:2]],
               py_coin_change(coins, amount), "coin large boundary")


def check_count_bits(lib, task: dict, v: Checker) -> None:
    fns = [getattr(lib, task["reference_entry"]),
           getattr(lib, task["oracle_a_entry"]),
           getattr(lib, task["oracle_b_entry"])]
    for fn in fns:
        fn.argtypes = [ctypes.c_uint32]
        fn.restype = ctypes.c_uint64
    for vector in task["boundary_vectors"]:
        v.boundary_case()
        n = vector["input"]["n"]
        derived = py_count_bits(n)
        v.eq(derived, vector["expected"], "count_bits declared expectation")
        call_fns = fns if n <= 200000 else fns[:2]
        v.same([fn(n) for fn in call_fns], vector["expected"], "count_bits boundary")
    rng = task_rng(SEED_HEX, task["id"])
    for index in range(250):
        v.property_case()
        n = (rng.randint(0, 200000) if index % 5 == 0
             else rng.randrange(0, 1 << 32))
        expected = py_count_bits(n)
        v.same([fn(n) for fn in fns[:2]], expected, "count_bits property")
        if n <= 200000:
            v.eq(fns[2](n), expected, "count_bits brute oracle property")
    for n in [(1 << 31) - 1, 1 << 31]:
        v.boundary_case()
        v.same([fn(n) for fn in fns[:2]], py_count_bits(n), "count_bits high boundary")


def check_zero_matrix(lib, task: dict, v: Checker) -> None:
    fns = [getattr(lib, task["reference_entry"]),
           getattr(lib, task["oracle_a_entry"]),
           getattr(lib, task["oracle_b_entry"])]
    for fn in fns:
        fn.argtypes = [ctypes.POINTER(ctypes.c_int32), ctypes.c_size_t,
                       ctypes.c_size_t]
        fn.restype = None

    def call(fn, rows, cols, flat):
        if rows * cols == 0:
            fn(None, rows, cols)
            return []
        array = c_int32_array(flat)
        fn(array, rows, cols)
        return list(array[:rows * cols])

    for vector in task["boundary_vectors"]:
        v.boundary_case()
        inp = vector["input"]
        rows = inp["rows"]
        cols = inp["cols"]
        flat = [value for row in inp["matrix"] for value in row]
        expected_flat = [value for row in vector["expected"] for value in row]
        derived = py_zero_matrix(rows, cols, flat)
        v.eq(derived, expected_flat, "zero_matrix declared expectation")
        v.same([call(fn, rows, cols, flat) for fn in fns], expected_flat,
               "zero_matrix boundary")
    rng = task_rng(SEED_HEX, task["id"])
    for _ in range(200):
        v.property_case()
        rows = rng.randint(0, 8)
        cols = rng.randint(0, 8)
        flat = [rng.choice([-2, -1, 0, 0, 1, 2]) for _ in range(rows * cols)]
        expected = py_zero_matrix(rows, cols, flat)
        v.same([call(fn, rows, cols, flat) for fn in fns], expected,
               "zero_matrix property")
    for rows, cols, flat in [
        (3, 0, []), (0, 0, []), (64, 64, [0] * 4096),
        (64, 64, [1] * 4096), (1, 64, [0] + list(range(1, 64))),
    ]:
        v.boundary_case()
        v.same([call(fn, rows, cols, flat) for fn in fns],
               py_zero_matrix(rows, cols, flat), "zero_matrix large boundary")


def check_min_swaps(lib, task: dict, v: Checker) -> None:
    fns = [getattr(lib, task["reference_entry"]),
           getattr(lib, task["oracle_a_entry"]),
           getattr(lib, task["oracle_b_entry"])]
    for fn in fns:
        fn.argtypes = [ctypes.POINTER(ctypes.c_int32), ctypes.c_size_t]
        fn.restype = ctypes.c_size_t

    def call(fn, perm):
        if not perm:
            return fn(None, 0)
        return fn(c_int32_array(perm), len(perm))

    for vector in task["boundary_vectors"]:
        v.boundary_case()
        perm = vector["input"]["a"]
        derived = py_min_swaps(perm)
        v.eq(derived, vector["expected"], "min_swaps declared expectation")
        v.same([call(fn, perm) for fn in fns], vector["expected"],
               "min_swaps boundary")
    rng = task_rng(SEED_HEX, task["id"])
    for _ in range(200):
        v.property_case()
        n = rng.randint(0, 30)
        perm = list(range(n))
        rng.shuffle(perm)
        expected = py_min_swaps(perm)
        v.same([call(fn, perm) for fn in fns], expected, "min_swaps property")
    for perm in [list(range(128)), list(range(127, -1, -1))]:
        v.boundary_case()
        v.same([call(fn, perm) for fn in fns], py_min_swaps(perm),
               "min_swaps n=128 boundary")
    perm = list(range(128))
    rng.shuffle(perm)
    v.boundary_case()
    v.same([call(fn, perm) for fn in fns], py_min_swaps(perm),
           "min_swaps n=128 random boundary")


def check_max_product(lib, task: dict, v: Checker) -> None:
    fns = [getattr(lib, task["reference_entry"]),
           getattr(lib, task["oracle_a_entry"]),
           getattr(lib, task["oracle_b_entry"])]
    for fn in fns:
        fn.argtypes = [ctypes.POINTER(ctypes.c_int32), ctypes.c_size_t]
        fn.restype = ctypes.c_int64

    def call(fn, values):
        return fn(c_int32_array(values), len(values))

    for vector in task["boundary_vectors"]:
        v.boundary_case()
        values = vector["input"]["a"]
        derived = py_max_product(values)
        v.eq(derived, vector["expected"], "max_product declared expectation")
        v.same([call(fn, values) for fn in fns], vector["expected"],
               "max_product boundary")
    rng = task_rng(SEED_HEX, task["id"])
    for _ in range(200):
        v.property_case()
        n = rng.randint(1, 20)
        values = [rng.randint(-7, 7) for _ in range(n)]
        v.same([call(fn, values) for fn in fns], py_max_product(values),
               "max_product property")
    for values in [[-7] * 19, [-7] * 20, [0] + [-7] * 19,
                   [7, -7] * 10]:
        v.boundary_case()
        v.same([call(fn, values) for fn in fns], py_max_product(values),
               "max_product n=20 boundary")


def check_matrix_chain(lib, task: dict, v: Checker) -> None:
    fns = [getattr(lib, task["reference_entry"]),
           getattr(lib, task["oracle_a_entry"]),
           getattr(lib, task["oracle_b_entry"])]
    for fn in fns:
        fn.argtypes = [ctypes.POINTER(ctypes.c_int32), ctypes.c_size_t]
        fn.restype = ctypes.c_int64

    def call(fn, dims, n):
        return fn(c_int32_array(dims), n)

    for vector in task["boundary_vectors"]:
        v.boundary_case()
        dims = vector["input"]["dims"]
        n = vector["input"]["n"]
        derived = py_matrix_chain(dims, n)
        v.eq(derived, vector["expected"], "matrix_chain declared expectation")
        call_fns = fns if n <= 10 else fns[:2]
        v.same([call(fn, dims, n) for fn in call_fns], vector["expected"],
               "matrix_chain boundary")
    rng = task_rng(SEED_HEX, task["id"])
    for _ in range(200):
        v.property_case()
        n = rng.randint(1, 20)
        dims = [rng.randint(1, 50) for _ in range(n + 1)]
        expected = py_matrix_chain(dims, n)
        v.same([call(fn, dims, n) for fn in fns[:2]], expected,
               "matrix_chain property")
        if n <= 10:
            v.eq(call(fns[2], dims, n), expected, "matrix_chain brute property")
    for dims in ([2] * 65, [rng.randint(1, 1000) for _ in range(65)]):
        v.boundary_case()
        n = len(dims) - 1
        v.same([call(fn, dims, n) for fn in fns[:2]], py_matrix_chain(dims, n),
               "matrix_chain n=64 boundary")


CHECKS = {
    "scr_floor_mod_i32": check_01,
    "scr_count_bits_upto": check_count_bits,
    "scr_count_primes_leq": check_03,
    "scr_merge_intervals": check_04,
    "scr_count_subarray_sum": check_05,
    "scr_matrix_chain_min_ops": check_matrix_chain,
    "scr_zero_matrix": check_zero_matrix,
    "scr_min_swaps_perm": check_min_swaps,
    "scr_max_product_subarray": check_max_product,
    "scr_min_path_sum": check_10,
    "scr_schedule_max_profit": check_11,
    "scr_edit_distance": check_12,
    "scr_pow_mod_u64": check_13,
    "scr_count_inversions": check_14,
    "scr_lps_length": check_15,
    "scr_coin_change_min": check_16,
}


def schema_check(document: dict, v: Checker) -> None:
    v.eq(document.get("schema"), "somac-cleanroom-v0.2-tasks", "schema")
    v.eq(document.get("version"), "0.2.0", "version")
    v.eq(document.get("task_count"), 16, "task_count")
    v.eq(len(document["tasks"]), 16, "len(tasks)")
    ids = [task["id"] for task in document["tasks"]]
    v.eq(len(set(ids)), 16, "unique ids")
    for task in document["tasks"]:
        v.assertions += 6
        if not task["id"].startswith("scr_"):
            raise AssertionError("non-scr_ task id")
        for field in ("title", "signature", "prompt", "reference_solution",
                      "oracle_a", "oracle_b", "oracle_strategy", "property_family"):
            if not task[field].strip():
                raise AssertionError(f"empty {field} for {task['id']}")
        if task["reference_entry"] != task["id"]:
            raise AssertionError("reference entry mismatch")
        for field, entry in (("oracle_a", "oracle_a_entry"), ("oracle_b", "oracle_b_entry"),
                             ("reference_solution", "reference_entry")):
            if task[entry] not in task[field]:
                raise AssertionError(f"{entry} missing from source")
        for field in ("prompt", "reference_solution", "oracle_a", "oracle_b"):
            digest = sha256_bytes(task[field].encode("utf-8"))
            if task["hashes"][field + "_sha256"] != digest:
                raise AssertionError(f"hash mismatch {task['id']} {field}")
        if len(task["boundary_vectors"]) < 4:
            raise AssertionError("too few boundary vectors")
        v.eq(task["hashes"]["prompt_sha256"],
             sha256_bytes(task["prompt"].encode("utf-8")), "prompt hash")
        content = json.loads(json.dumps(task, sort_keys=True))
        v.eq(content["id"], task["id"], "roundtrip id")
        record_hash = hashlib.sha256(canonical_json(task).encode("utf-8")).hexdigest()
        declared = document["freeze"]["task_record_sha256"][task["id"]]
        v.eq(record_hash, declared, f"frozen record hash {task['id']}")
    retired = {item["id"] for item in document["retired_tasks_from_v0"]}
    if retired & set(ids):
        raise AssertionError("a retired v0 identity is still active")
    v.eq(len(retired), 5, "five retired identities")
    retired_v01 = {item["id"] for item in document["retired_tasks_from_v01"]}
    if retired_v01 & set(ids):
        raise AssertionError("a retired v0.1 identity is still active")
    v.eq(retired_v01, {"scr_histogram_max_rectangle"}, "v0.1 histogram retired")
    v.eq(document["v01_audit_resolutions"]["B-01"]["status"], "fixed", "B-01 fixed")
    v.eq(document["v01_audit_resolutions"]["N-01"]["status"],
         "fixed-by-removal", "N-01 fixed")
    overlap = document["overlap_audit"]
    v.eq(len(overlap["old_bank_files"]), 10, "overlap ten old bank files")
    v.eq(overlap["old_task_records"], 506, "overlap records")
    v.eq(overlap["old_distinct_prompts"], 391, "overlap distinct prompts")
    legacy = document["audit_resolutions"]["F-01"]["legacy_corrected_vector"]
    text = legacy["input"]["s"]
    k = legacy["input"]["k"] % len(text)
    v.eq(text[k:] + text[:k], legacy["expected"], "F-01 corrected rotate literal")
    v.eq(legacy["expected"], "efabcd", "F-01 audited value")


def main(argv: list[str] | None = None) -> int:
    global SEED_HEX
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-only", action="store_true",
                      help="run all checks without writing the results JSON (default)")
    mode.add_argument("--write-results", action="store_true",
                      help="write somac_v02_validation_results.json after the run")
    args = parser.parse_args(argv)
    started = datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    document = json.loads(TASKS_PATH.read_text(encoding="utf-8"))
    SEED_HEX = document["seed"]["test_rng_seed_hex"]
    validator = Checker()
    schema_check(document, validator)
    if FREEZE_PATH.exists():
        frozen = json.loads(FREEZE_PATH.read_text(encoding="utf-8"))
        validator.eq(frozen["task_record_sha256"],
                     document["freeze"]["task_record_sha256"],
                     "freeze file task-record map equals task JSON map")
        for relative, meta in frozen["files"].items():
            validator.eq(sha256_file(HERE.parents[2] / relative), meta["sha256"],
                         f"freeze file hash {relative}")
    cc_version = subprocess.run(["cc", "--version"], check=True, capture_output=True,
                                text=True).stdout.splitlines()[0]
    results = {
        "schema": "somac-cleanroom-v0.2-validation-results",
        "status": "RUNNING",
        "run_started_utc": started,
        "scope": "CPU-only schema, strict C99+UBSan compile, declared-expectation "
                 "checks, reference/oracle agreement, boundary/property tests",
        "not_a_capability_run": True,
        "check_only": not args.write_results,
        "uses_ubsan": True,
        "asserts_every_declared_expected": True,
        "task_json_sha256": sha256_file(TASKS_PATH),
        "freeze_sha256": sha256_file(FREEZE_PATH) if FREEZE_PATH.exists() else None,
        "validator_sha256": sha256_file(Path(__file__).resolve()),
        "protocol_sha256": sha256_file(PROTOCOL_PATH) if PROTOCOL_PATH.exists() else None,
        "design_sha256": sha256_file(DESIGN_PATH) if DESIGN_PATH.exists() else None,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "compiler_first_line": cc_version,
            "compile_flags": CC_FLAGS,
        },
        "rng_rule": "SHA-256('somac-v0.2|' + test_rng_seed_hex + '|' + task_id), first 16 bytes, big-endian",
        "test_rng_seed_hex": SEED_HEX,
        "task_count": len(document["tasks"]),
        "tasks": [],
        "totals": {},
        "limitations": [
            "This is a seed-design validation only. No candidate model or GPU was run.",
            "Python cross-checks are a third derivation for validation, not blind reviewers.",
            "Passing these tests does not establish benchmark validity, reviewer agreement, "
            "or any capability claim. Blind two-reviewer adjudication is future work.",
            "The executable oracle set is not yet declared valid by blind adjudication.",
        ],
    }
    overall_ok = True
    with tempfile.TemporaryDirectory(prefix="somac_v02_validate_") as tmp:
        temp = Path(tmp)
        for index, task in enumerate(document["tasks"]):
            task_id = task["id"]
            task_started = time.perf_counter()
            task_result = {"id": task_id, "status": "FAIL", "compile": {}}
            unit = "\n".join([task["reference_solution"], task["oracle_a"],
                              task["oracle_b"]])
            source = temp / f"{task_id}.c"
            library = temp / f"{task_id}.dylib" if sys.platform == "darwin" else temp / f"{task_id}.so"
            source.write_text(unit, encoding="utf-8")
            command = ["cc", *CC_FLAGS, str(source), "-o", str(library)]
            compiled = subprocess.run(command, capture_output=True, text=True)
            task_result["compile"] = {
                "returncode": compiled.returncode,
                "stderr_bytes": len(compiled.stderr.encode("utf-8")),
            }
            if compiled.returncode != 0:
                task_result["compile"]["stderr"] = compiled.stderr[-4000:]
                results["tasks"].append(task_result)
                overall_ok = False
                continue
            v = Checker()
            try:
                loaded = ctypes.CDLL(str(library))
                CHECKS[task_id](loaded, task, v)
                task_result.update({
                    "status": "PASS",
                    "exercised_boundary_cases": v.boundary,
                    "seeded_property_cases": v.property,
                    "value_assertions": v.assertions,
                    "elapsed_seconds": round(time.perf_counter() - task_started, 3),
                })
            except Exception as exc:  # report, never hide a seed defect
                overall_ok = False
                task_result.update({
                    "status": "FAIL",
                    "error": f"{type(exc).__name__}: {exc}",
                    "value_assertions": v.assertions,
                    "elapsed_seconds": round(time.perf_counter() - task_started, 3),
                })
            results["tasks"].append(task_result)
            print(f"{task_result['status']} {task_id}: "
                  f"boundary={v.boundary} property={v.property} checks={v.assertions}"
                  + (f" ERROR={task_result.get('error')}" if task_result["status"] != "PASS" else ""))
    results["totals"] = {
        "compile_units_passed": sum(1 for task in results["tasks"] if task["compile"]["returncode"] == 0),
        "tasks_passed": sum(1 for task in results["tasks"] if task["status"] == "PASS"),
        "exercised_boundary_cases": sum(task.get("exercised_boundary_cases", 0) for task in results["tasks"]),
        "seeded_property_cases": sum(task.get("seeded_property_cases", 0) for task in results["tasks"]),
        "value_assertions": sum(task.get("value_assertions", 0) for task in results["tasks"]),
        "schema_value_assertions": validator.assertions,
    }
    results["run_finished_utc"] = datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    results["status"] = "PASS_SEED_VALIDATION_ONLY_NO_CAPABILITY_CLAIM" if overall_ok else "FAIL"
    if args.write_results:
        RESULTS_PATH.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n",
                                encoding="utf-8")
        print(f"wrote {RESULTS_PATH}")
    else:
        print("check-only: results file not written")
    print(json.dumps(results["totals"], indent=2))
    print(results["status"])
    return 0 if overall_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

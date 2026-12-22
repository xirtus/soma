#!/usr/bin/env python3
"""CPU-only integrity / reference / oracle validation for SomaCleanroom v0.3.

This is NOT a candidate evaluation and produces NO capability claim.  It:
  * checks the task JSON schema and frozen field hashes;
  * compiles each reference plus two oracles as strict C99+UBSan;
  * asserts every declared boundary expectation against an independent Python
    derivation and all applicable C implementations;
  * runs seeded property cases over the stated domains.

Only the Python standard library and the local C compiler are used.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import itertools
import json
import math
import platform
import random
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
TASKS_PATH = HERE / "somac_v03_tasks.json"
RESULTS_PATH = HERE / "somac_v03_validation_results.json"
PROTOCOL_PATH = HERE / "SOMACLEANROOM_V03_PROTOCOL.md"
DESIGN_PATH = ROOT / "docs" / "soma-journal" / "SOMACLEANROOM_V0_3_DESIGN_2026-12-21.md"
FREEZE_PATH = HERE / "somac_v03_freeze.json"

CC_FLAGS = [
    "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", "-pedantic",
    "-fPIC", "-shared", "-fsanitize=undefined", "-fno-sanitize-recover=all",
]
INT32_MIN = -(1 << 31)
INT32_MAX = (1 << 31) - 1
INT64_MIN = -(1 << 63)
INT64_MAX = (1 << 63) - 1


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
    raw = hashlib.sha256(f"somac-v0.3|{test_seed_hex}|{task_id}".encode("utf-8")).digest()
    return random.Random(int.from_bytes(raw[:16], "big"))


# ---------------------------------------------------------------------------
# Independent Python derivations (written separately from the build helpers)
# ---------------------------------------------------------------------------


def py_mex(values: list[int]) -> int:
    present = {v for v in values if v > 0}
    candidate = 1
    while candidate in present:
        candidate += 1
    return candidate


def py_max_chunks(a: list[int]) -> int:
    n = len(a)
    order = sorted(range(n), key=lambda i: (a[i], i))
    furthest = -1
    chunks = 0
    for slot, index in enumerate(order):
        if index > furthest:
            furthest = index
        if furthest == slot:
            chunks += 1
    return chunks


def py_max_chunks_bruteforce(a: list[int]) -> int:
    n = len(a)
    best = 0
    for mask in range(1 << max(0, n - 1)):
        out: list[int] = []
        start = 0
        cuts = 0
        for i in range(n):
            cut = (i == n - 1) or ((mask >> i) & 1) == 1
            if cut:
                out.extend(sorted(a[start:i + 1]))
                start = i + 1
                cuts += 1
        if all(out[k] <= out[k + 1] for k in range(len(out) - 1)) and cuts > best:
            best = cuts
    return best


def py_lis(a: list[int]) -> int:
    n = len(a)
    dp = [1] * n
    best = 0
    for i in range(n):
        for j in range(i):
            if a[j] < a[i] and dp[j] + 1 > dp[i]:
                dp[i] = dp[j] + 1
        best = max(best, dp[i])
    return best


def py_lis_patience(a: list[int]) -> int:
    import bisect
    tails: list[int] = []
    for x in a:
        pos = bisect.bisect_left(tails, x)
        if pos == len(tails):
            tails.append(x)
        else:
            tails[pos] = x
    return len(tails)


def py_product_except(a: list[int]) -> list[int]:
    out = []
    for i in range(len(a)):
        p = 1
        for j, value in enumerate(a):
            if i != j:
                p *= value
        out.append(p)
    return out


def py_triangles(adj: list[list[int]]) -> int:
    n = len(adj)
    count = 0
    for i in range(n):
        for j in range(i + 1, n):
            if not adj[i][j]:
                continue
            for k in range(j + 1, n):
                if adj[i][k] and adj[j][k]:
                    count += 1
    return count


def py_utf8_valid(data: list[int]) -> int:
    try:
        bytes(data).decode("utf-8")
        return 1
    except UnicodeDecodeError:
        return 0


def py_sudoku_valid(board: list[int]) -> int:
    for r in range(9):
        vals = [board[r * 9 + c] for c in range(9) if board[r * 9 + c]]
        if len(vals) != len(set(vals)):
            return 0
    for c in range(9):
        vals = [board[r * 9 + c] for r in range(9) if board[r * 9 + c]]
        if len(vals) != len(set(vals)):
            return 0
    for br in (0, 3, 6):
        for bc in (0, 3, 6):
            vals = [board[(br + i) * 9 + bc + j]
                    for i in range(3) for j in range(3) if board[(br + i) * 9 + bc + j]]
            if len(vals) != len(set(vals)):
                return 0
    return 1


def py_house(a: list[int]) -> int:
    prev2 = 0
    prev1 = 0
    for value in a:
        prev2, prev1 = prev1, max(prev1, prev2 + value)
    return prev1


def py_burst(nums: list[int]) -> int:
    n = len(nums)
    v = [1] + list(nums) + [1]
    dp = [[0] * (n + 2) for _ in range(n + 2)]
    for length in range(2, n + 2):
        for i in range(0, n + 2 - length):
            j = i + length
            dp[i][j] = max(dp[i][k] + dp[k][j] + v[i] * v[k] * v[j]
                           for k in range(i + 1, j))
    return dp[0][n + 1]


def py_phi(n: int) -> int:
    result = n
    m = n
    p = 2
    while p * p <= m:
        if m % p == 0:
            while m % p == 0:
                m //= p
            result -= result // p
        p += 1
    if m > 1:
        result -= result // m
    return result


def py_conway(grid: list[list[int]]) -> list[list[int]]:
    rows = len(grid)
    cols = len(grid[0])
    out = [[0] * cols for _ in range(rows)]
    for r in range(rows):
        for c in range(cols):
            count = sum(
                grid[rr][cc]
                for rr in range(max(0, r - 1), min(rows, r + 2))
                for cc in range(max(0, c - 1), min(cols, c + 2))
            ) - grid[r][c]
            out[r][c] = 1 if (count == 3 or (grid[r][c] == 1 and count == 2)) else 0
    return out


def py_next_perm(a: list[int]) -> tuple[int, list[int]]:
    arr = list(a)
    n = len(arr)
    if n < 2:
        return 0, arr
    i = n - 2
    while i >= 0 and arr[i] >= arr[i + 1]:
        i -= 1
    if i < 0:
        return 0, sorted(arr)
    j = n - 1
    while arr[j] <= arr[i]:
        j -= 1
    arr[i], arr[j] = arr[j], arr[i]
    arr[i + 1:] = reversed(arr[i + 1:])
    return 1, arr


def py_next_perm_bruteforce(a: list[int]) -> tuple[int, list[int]]:
    perms = sorted(set(itertools.permutations(a)))
    current = tuple(a)
    for p in perms:
        if p > current:
            return 1, list(p)
    return 0, list(perms[0])


def py_min_jumps(a: list[int]) -> int:
    n = len(a)
    if n <= 1:
        return 0
    dist = [-1] * n
    dist[0] = 0
    queue = [0]
    head = 0
    while head < len(queue):
        u = queue[head]
        head += 1
        if u == n - 1:
            return dist[u]
        reach = min(u + a[u], n - 1)
        for v in range(u + 1, reach + 1):
            if dist[v] < 0:
                dist[v] = dist[u] + 1
                queue.append(v)
    return -1


def py_russian_doll(width: list[int], height: list[int]) -> int:
    n = len(width)
    if n == 0:
        return 0
    env = sorted(zip(width, height), key=lambda e: (e[1], -e[0]))
    tails: list[int] = []
    import bisect
    for w, _h in env:
        pos = bisect.bisect_left(tails, w)
        if pos == len(tails):
            tails.append(w)
        else:
            tails[pos] = w
    return len(tails)


def py_matmul(a: list[list[int]], b: list[list[int]]) -> list[list[int]]:
    m = len(a)
    k = len(a[0])
    n = len(b[0])
    return [[sum(a[i][t] * b[t][j] for t in range(k)) for j in range(n)] for i in range(m)]


def py_min_jumps_greedy(a: list[int]) -> int:
    n = len(a)
    if n <= 1:
        return 0
    jumps = 0
    end = 0
    farthest = 0
    for i in range(n - 1):
        farthest = max(farthest, i + a[i])
        if i == end:
            jumps += 1
            end = farthest
            if end >= n - 1:
                return jumps
            if end <= i:
                return -1
    return end >= n - 1


def py_lcp(words: list[str]) -> str:
    if not words:
        return ""
    prefix = words[0]
    for word in words[1:]:
        i = 0
        limit = min(len(prefix), len(word))
        while i < limit and prefix[i] == word[i]:
            i += 1
        prefix = prefix[:i]
    return prefix


def flat(grid: list[list[int]]) -> list[int]:
    return [value for row in grid for value in row]


# ---------------------------------------------------------------------------
# Per-task validation.  Boundaries are checked against the declared expected
# value, an independent Python value, and every C implementation that covers
# the stated limit for that input size.
# ---------------------------------------------------------------------------


def check_mex(lib, task: dict, v: Checker) -> None:
    fns = [getattr(lib, task["reference_entry"]), getattr(lib, task["oracle_a_entry"]),
           getattr(lib, task["oracle_b_entry"])]
    for fn in fns:
        fn.argtypes = [ctypes.POINTER(ctypes.c_int64), ctypes.c_size_t]
        fn.restype = ctypes.c_int64

    def call(fn, values):
        if values:
            arr = (ctypes.c_int64 * len(values))(*values)
            return fn(arr, len(values))
        return fn(None, 0)

    for vector in task["boundary_vectors"]:
        v.boundary_case()
        values = vector["input"]["values"]
        v.eq(py_mex(values), vector["expected"], "mex declared expectation")
        v.same([call(fn, values) for fn in fns], vector["expected"], "mex boundary")
    rng = task_rng(SEED_HEX, task["id"])
    for _ in range(200):
        v.property_case()
        n = rng.randrange(0, 41)
        mode = rng.randrange(3)
        if mode == 0:
            values = [rng.randint(-10, n + 5) for _ in range(n)]
        elif mode == 1:
            values = [rng.randint(-5, 2) for _ in range(n)]
        else:
            values = list(range(1, rng.randrange(1, n + 2))) + [rng.randint(-3, n + 3) for _ in range(n)]
            values = values[:80]
        v.same([call(fn, values) for fn in fns], py_mex(values), "mex property")
    for values in (list(range(1, 200001)), list(range(2, 200002))):
        v.boundary_case()
        v.same([call(fn, values) for fn in fns[:2]], py_mex(values), "mex large boundary")
    shuffled = list(range(1, 200001))
    rng.shuffle(shuffled)
    v.boundary_case()
    v.same([call(fn, shuffled) for fn in fns[:2]], 200001, "mex shuffled large boundary")


def check_max_chunks(lib, task: dict, v: Checker) -> None:
    fns = [getattr(lib, task["reference_entry"]), getattr(lib, task["oracle_a_entry"]),
           getattr(lib, task["oracle_b_entry"])]
    for fn in fns:
        fn.argtypes = [ctypes.POINTER(ctypes.c_int32), ctypes.c_size_t]
        fn.restype = ctypes.c_int

    def call(fn, a):
        arr = (ctypes.c_int32 * len(a))(*a)
        return fn(arr, len(a))

    for vector in task["boundary_vectors"]:
        v.boundary_case()
        a = vector["input"]["a"]
        v.eq(py_max_chunks(a), vector["expected"], "max_chunks declared expectation")
        v.same([call(fn, a) for fn in fns], vector["expected"], "max_chunks boundary")
        v.eq(py_max_chunks_bruteforce(a), vector["expected"], "max_chunks definition brute")
    rng = task_rng(SEED_HEX, task["id"])
    for _ in range(200):
        v.property_case()
        n = rng.randint(1, 12)
        a = [rng.randint(-4, 4) for _ in range(n)]
        v.same([call(fn, a) for fn in fns], py_max_chunks(a), "max_chunks property")
        if rng.randrange(4) == 0:
            v.eq(py_max_chunks_bruteforce(a), py_max_chunks(a), "max_chunks brute cross-check")
    for _ in range(60):
        v.property_case()
        n = rng.randint(13, 200)
        a = [rng.randint(-4, 4) for _ in range(n)]
        v.same([call(fn, a) for fn in fns[:2]], py_max_chunks(a), "max_chunks larger property")
    for pattern in ("sorted", "reversed", "equal", "almost"):
        n = 1000
        if pattern == "sorted":
            a = list(range(n))
        elif pattern == "reversed":
            a = list(range(n, 0, -1))
        elif pattern == "equal":
            a = [7] * n
        else:
            a = list(range(n))
            a[n // 2], a[n // 2 + 1] = a[n // 2 + 1], a[n // 2]
        v.boundary_case()
        v.same([call(fn, a) for fn in fns[:2]], py_max_chunks(a), "max_chunks structured")


def check_lis(lib, task: dict, v: Checker) -> None:
    fns = [getattr(lib, task["reference_entry"]), getattr(lib, task["oracle_a_entry"]),
           getattr(lib, task["oracle_b_entry"])]
    for fn in fns:
        fn.argtypes = [ctypes.POINTER(ctypes.c_int32), ctypes.c_size_t]
        fn.restype = ctypes.c_size_t

    def call(fn, a):
        if a:
            arr = (ctypes.c_int32 * len(a))(*a)
            return fn(arr, len(a))
        return fn(None, 0)

    for vector in task["boundary_vectors"]:
        v.boundary_case()
        a = vector["input"]["a"]
        v.eq(py_lis(a), vector["expected"], "lis declared expectation")
        v.same([call(fn, a) for fn in fns], vector["expected"], "lis boundary")
    rng = task_rng(SEED_HEX, task["id"])
    for _ in range(200):
        v.property_case()
        n = rng.randint(0, 30)
        a = [rng.randint(-5, 5) for _ in range(n)]
        chosen = fns if n <= 14 else fns[:2]
        v.same([call(fn, a) for fn in chosen], py_lis(a), "lis property")
    for _ in range(40):
        v.property_case()
        n = rng.randint(15, 200)
        a = [rng.randint(-50, 50) for _ in range(n)]
        v.same([call(fn, a) for fn in fns[:2]], py_lis(a), "lis larger property")
    for a, expected in ((list(range(200000)), 200000), ([7] * 200000, 1),
                        ([i % 3 for i in range(200000)], 3)):
        v.boundary_case()
        v.eq(py_lis_patience(a), expected, "lis n=200000 python expectation")
        v.eq(call(fns[0], a), expected, "lis n=200000 reference")
    big_inc = list(range(2000))
    v.boundary_case()
    v.same([call(fn, big_inc) for fn in fns[:2]], 2000, "lis n=2000 oracle A boundary")


def check_product_except(lib, task: dict, v: Checker) -> None:
    fns = [getattr(lib, task["reference_entry"]), getattr(lib, task["oracle_a_entry"]),
           getattr(lib, task["oracle_b_entry"])]
    for fn in fns:
        fn.argtypes = [ctypes.POINTER(ctypes.c_int64), ctypes.c_size_t,
                       ctypes.POINTER(ctypes.c_int64)]
        fn.restype = None

    def call(fn, a):
        arr = (ctypes.c_int64 * len(a))(*a)
        out = (ctypes.c_int64 * len(a))()
        fn(arr, len(a), out)
        return list(out)

    for vector in task["boundary_vectors"]:
        v.boundary_case()
        a = vector["input"]["a"]
        v.eq(py_product_except(a), vector["expected"], "product_except declared expectation")
        v.same([call(fn, a) for fn in fns], vector["expected"], "product_except boundary")
    rng = task_rng(SEED_HEX, task["id"])
    for i in range(250):
        v.property_case()
        n = rng.randint(1, 18)
        a = [rng.randint(-10, 10) for _ in range(n)]
        if i % 5 == 0:
            a[rng.randrange(n)] = 0
        if i % 11 == 0:
            a = [0] * n
        v.same([call(fn, a) for fn in fns], py_product_except(a), "product_except property")
    arr = (ctypes.c_int64 * 3)(1, 2, 3)
    out = (ctypes.c_int64 * 3)()
    fns[0](arr, 3, out)
    v.eq(list(arr), [1, 2, 3], "product_except does not modify a")


def check_triangles(lib, task: dict, v: Checker) -> None:
    fns = [getattr(lib, task["reference_entry"]), getattr(lib, task["oracle_a_entry"]),
           getattr(lib, task["oracle_b_entry"])]
    for fn in fns:
        fn.argtypes = [ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t]
        fn.restype = ctypes.c_int64

    def call(fn, adj):
        n = len(adj)
        if n == 0:
            return fn(None, 0)
        data = flat(adj)
        arr = (ctypes.c_uint8 * (n * n))(*data)
        return fn(arr, n)

    for vector in task["boundary_vectors"]:
        v.boundary_case()
        adj = vector["input"]["adj"]
        v.eq(py_triangles(adj), vector["expected"], "triangles declared expectation")
        v.same([call(fn, adj) for fn in fns], vector["expected"], "triangles boundary")
    rng = task_rng(SEED_HEX, task["id"])
    for _ in range(200):
        v.property_case()
        n = rng.randint(0, 12)
        adj = [[0] * n for _ in range(n)]
        for i in range(n):
            for j in range(i + 1, n):
                if rng.randrange(3) == 0:
                    adj[i][j] = adj[j][i] = 1
        v.same([call(fn, adj) for fn in fns], py_triangles(adj), "triangles property")
    for n, density in ((64, 0), (64, 100), (64, 50), (64, 10)):
        v.boundary_case()
        adj = [[0] * n for _ in range(n)]
        for i in range(n):
            for j in range(i + 1, n):
                if density and rng.randrange(100) < density:
                    adj[i][j] = adj[j][i] = 1
        v.same([call(fn, adj) for fn in fns], py_triangles(adj), "triangles n=64 boundary")


def check_utf8(lib, task: dict, v: Checker) -> None:
    fns = [getattr(lib, task["reference_entry"]), getattr(lib, task["oracle_a_entry"]),
           getattr(lib, task["oracle_b_entry"])]
    for fn in fns:
        fn.argtypes = [ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t]
        fn.restype = ctypes.c_int

    def call(fn, data):
        if data:
            arr = (ctypes.c_uint8 * len(data))(*data)
            return fn(arr, len(data))
        return fn(None, 0)

    for vector in task["boundary_vectors"]:
        v.boundary_case()
        data = vector["input"]["data"]
        v.eq(py_utf8_valid(data), vector["expected"], "utf8 declared expectation")
        v.same([call(fn, data) for fn in fns], vector["expected"], "utf8 boundary")
    rng = task_rng(SEED_HEX, task["id"])
    scalars = ([rng.randrange(0, 0xD800) for _ in range(400)]
               + [rng.randrange(0xE000, 0x110000) for _ in range(400)])
    for i in range(300):
        v.property_case()
        mode = i % 4
        if mode == 0:
            data = [rng.randrange(256) for _ in range(rng.randint(0, 12))]
        elif mode == 1:
            text = "".join(chr(rng.choice(scalars)) for _ in range(rng.randint(0, 5)))
            data = list(text.encode("utf-8"))
        elif mode == 2:
            text = "".join(chr(rng.choice(scalars)) for _ in range(rng.randint(1, 4)))
            data = list(text.encode("utf-8"))
            data[rng.randrange(len(data))] = rng.randrange(256)
        else:
            lead = rng.choice([0xC0, 0xC1, 0xE0, 0xED, 0xF0, 0xF4, 0xF5, 0x80, 0xBF, 0xC2, 0xDF, 0xE1, 0xEE, 0xF1, 0xF3])
            length = {0xC0: 2, 0xC1: 2, 0xC2: 2, 0xDF: 2, 0xE0: 3, 0xE1: 3, 0xED: 3, 0xEE: 3, 0xF0: 4,
                      0xF1: 4, 0xF3: 4, 0xF4: 4, 0xF5: 4, 0x80: 1, 0xBF: 1}.get(lead, 1)
            tail = [rng.choice([0x80, 0xBF, 0x41, 0xC0]) for _ in range(max(0, length - 1))]
            data = [lead] + tail
        v.same([call(fn, data) for fn in fns], py_utf8_valid(data), "utf8 property")
    for data in ([65] * 1000, [65] * 999 + [255], [0xE2, 0x82, 0xAC] * 300):
        v.boundary_case()
        v.same([call(fn, data) for fn in fns], py_utf8_valid(data), "utf8 longer boundary")


def check_sudoku(lib, task: dict, v: Checker) -> None:
    fns = [getattr(lib, task["reference_entry"]), getattr(lib, task["oracle_a_entry"]),
           getattr(lib, task["oracle_b_entry"])]
    for fn in fns:
        fn.argtypes = [ctypes.POINTER(ctypes.c_uint8)]
        fn.restype = ctypes.c_int

    def call(fn, board):
        arr = (ctypes.c_uint8 * 81)(*board)
        return fn(arr)

    for vector in task["boundary_vectors"]:
        v.boundary_case()
        board = vector["input"]["board"]
        v.eq(py_sudoku_valid(board), vector["expected"], "sudoku declared expectation")
        v.same([call(fn, board) for fn in fns], vector["expected"], "sudoku boundary")
    rng = task_rng(SEED_HEX, task["id"])
    base = [((3 * (r % 3) + r // 3 + c) % 9) + 1 for r in range(9) for c in range(9)]
    for i in range(200):
        v.property_case()
        digits = list(range(1, 10))
        rng.shuffle(digits)
        perm = [0] + digits
        board = [perm[v] for v in base]
        # row swaps within a band, column swaps within a stack
        band = rng.randrange(3)
        r1, r2 = rng.sample(range(3), 2)
        a, b = band * 3 + r1, band * 3 + r2
        board[a * 9:(a + 1) * 9], board[b * 9:(b + 1) * 9] = (
            board[b * 9:(b + 1) * 9], board[a * 9:(a + 1) * 9])
        stack = rng.randrange(3)
        c1, c2 = rng.sample(range(3), 2)
        for r in range(9):
            p1, p2 = r * 9 + stack * 3 + c1, r * 9 + stack * 3 + c2
            board[p1], board[p2] = board[p2], board[p1]
        for pos in range(81):
            if rng.randrange(3) == 0:
                board[pos] = 0
        if i % 2 == 0:
            pos = rng.randrange(81)
            row_vals = [board[r] for r in range((pos // 9) * 9, (pos // 9) * 9 + 9) if board[r]]
            board[pos] = rng.choice(row_vals)
        v.same([call(fn, board) for fn in fns], py_sudoku_valid(board), "sudoku property")
    sparse = [0] * 81
    for pos in rng.sample(range(81), 10):
        sparse[pos] = rng.randint(1, 9)
    v.boundary_case()
    v.same([call(fn, sparse) for fn in fns], py_sudoku_valid(sparse), "sudoku sparse boundary")


def check_house(lib, task: dict, v: Checker) -> None:
    fns = [getattr(lib, task["reference_entry"]), getattr(lib, task["oracle_a_entry"]),
           getattr(lib, task["oracle_b_entry"])]
    for fn in fns:
        fn.argtypes = [ctypes.POINTER(ctypes.c_int32), ctypes.c_size_t]
        fn.restype = ctypes.c_int64

    def call(fn, a):
        if a:
            arr = (ctypes.c_int32 * len(a))(*a)
            return fn(arr, len(a))
        return fn(None, 0)

    for vector in task["boundary_vectors"]:
        v.boundary_case()
        a = vector["input"]["a"]
        v.eq(py_house(a), vector["expected"], "house declared expectation")
        v.same([call(fn, a) for fn in fns], vector["expected"], "house boundary")
    rng = task_rng(SEED_HEX, task["id"])
    for i in range(250):
        v.property_case()
        n = rng.randint(0, 24)
        if i % 10 == 0:
            a = [INT32_MAX] * n
        else:
            a = [rng.randint(0, 50) for _ in range(n)]
        chosen = fns if n <= 22 else fns[:2]
        v.same([call(fn, a) for fn in chosen], py_house(a), "house property")
    for _ in range(40):
        v.property_case()
        n = rng.randint(25, 300)
        a = [rng.randint(0, 100) for _ in range(n)]
        v.same([call(fn, a) for fn in fns[:2]], py_house(a), "house larger property")
    for a in ([1] * 100000, [INT32_MAX] * 100000, [1, 0] * 50000):
        v.boundary_case()
        v.same([call(fn, a) for fn in fns[:2]], py_house(a), "house n=100000 boundary")


def check_burst(lib, task: dict, v: Checker) -> None:
    fns = [getattr(lib, task["reference_entry"]), getattr(lib, task["oracle_a_entry"]),
           getattr(lib, task["oracle_b_entry"])]
    for fn in fns:
        fn.argtypes = [ctypes.POINTER(ctypes.c_int32), ctypes.c_size_t]
        fn.restype = ctypes.c_int64

    def call(fn, nums):
        if nums:
            arr = (ctypes.c_int32 * len(nums))(*nums)
            return fn(arr, len(nums))
        return fn(None, 0)

    for vector in task["boundary_vectors"]:
        v.boundary_case()
        nums = vector["input"]["nums"]
        v.eq(py_burst(nums), vector["expected"], "burst declared expectation")
        chosen = fns if len(nums) <= 6 else fns[:2]
        v.same([call(fn, nums) for fn in chosen], vector["expected"], "burst boundary")
    rng = task_rng(SEED_HEX, task["id"])
    for _ in range(200):
        v.property_case()
        n = rng.randint(0, 12)
        nums = [rng.randint(0, 20) for _ in range(n)]
        chosen = fns if n <= 6 else fns[:2]
        v.same([call(fn, nums) for fn in chosen], py_burst(nums), "burst property")
        if n <= 6:
            v.eq(py_burst(nums), py_burst(nums), "burst python self")
    for nums in ([100] * 40, [1] * 40, [0] * 40, [rng.randint(0, 100) for _ in range(40)]):
        v.boundary_case()
        v.same([call(fn, nums) for fn in fns[:2]], py_burst(nums), "burst n=40 boundary")


def check_totient(lib, task: dict, v: Checker) -> None:
    fns = [getattr(lib, task["reference_entry"]), getattr(lib, task["oracle_a_entry"]),
           getattr(lib, task["oracle_b_entry"])]
    for fn in fns:
        fn.argtypes = [ctypes.c_uint32]
        fn.restype = ctypes.c_uint32

    for vector in task["boundary_vectors"]:
        v.boundary_case()
        n = vector["input"]["n"]
        v.eq(py_phi(n), vector["expected"], "totient declared expectation")
        chosen = fns if n <= 2000 else fns[:2]
        v.same([fn(n) for fn in chosen], vector["expected"], "totient boundary")
    rng = task_rng(SEED_HEX, task["id"])
    for _ in range(250):
        v.property_case()
        n = rng.randint(1, 2000)
        v.same([fn(n) for fn in fns], py_phi(n), "totient property")
    for _ in range(100):
        v.property_case()
        n = rng.randint(1, 1000000)
        v.same([fn(n) for fn in fns[:2]], py_phi(n), "totient larger property")
    for n in (1, 2, 3, 4, 5, 65536, 999983, 1000000):
        v.boundary_case()
        v.same([fn(n) for fn in fns[:2]], py_phi(n), "totient extreme boundary")


def check_conway(lib, task: dict, v: Checker) -> None:
    fns = [getattr(lib, task["reference_entry"]), getattr(lib, task["oracle_a_entry"]),
           getattr(lib, task["oracle_b_entry"])]
    for fn in fns:
        fn.argtypes = [ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint8),
                       ctypes.c_size_t, ctypes.c_size_t]
        fn.restype = None

    def call(fn, grid):
        rows = len(grid)
        cols = len(grid[0])
        data = flat(grid)
        cur = (ctypes.c_uint8 * len(data))(*data)
        nxt = (ctypes.c_uint8 * len(data))()
        fn(cur, nxt, rows, cols)
        v.eq(list(cur), data, "conway does not modify cur")
        return [list(nxt[r * cols:(r + 1) * cols]) for r in range(rows)]

    for vector in task["boundary_vectors"]:
        v.boundary_case()
        grid = vector["input"]["grid"]
        v.eq(py_conway(grid), vector["expected"], "conway declared expectation")
        v.same([call(fn, grid) for fn in fns], vector["expected"], "conway boundary")
    rng = task_rng(SEED_HEX, task["id"])
    for i in range(200):
        v.property_case()
        rows = rng.randint(1, 12)
        cols = rng.randint(1, 12)
        density = rng.choice([0, 20, 50, 80, 100])
        grid = [[1 if rng.randrange(100) < density else 0 for _ in range(cols)]
                for _ in range(rows)]
        v.same([call(fn, grid) for fn in fns], py_conway(grid), "conway property")
    for rows, cols, density in ((1, 10000, 30), (100, 100, 25), (100, 100, 100)):
        v.boundary_case()
        grid = [[1 if rng.randrange(100) < density else 0 for _ in range(cols)]
                for _ in range(rows)]
        v.same([call(fn, grid) for fn in fns], py_conway(grid), "conway large boundary")


def check_next_permutation(lib, task: dict, v: Checker) -> None:
    fns = [getattr(lib, task["reference_entry"]), getattr(lib, task["oracle_a_entry"]),
           getattr(lib, task["oracle_b_entry"])]
    for fn in fns:
        fn.argtypes = [ctypes.POINTER(ctypes.c_int32), ctypes.c_size_t]
        fn.restype = ctypes.c_int

    def call(fn, a):
        arr = (ctypes.c_int32 * len(a))(*a)
        ret = fn(arr, len(a))
        return ret, list(arr)

    for vector in task["boundary_vectors"]:
        v.boundary_case()
        a = vector["input"]["a"]
        expected = (vector["expected"]["ret"], vector["expected"]["a"])
        v.eq(py_next_perm(a), expected, "next_permutation declared expectation")
        v.same([call(fn, a) for fn in fns], expected, "next_permutation boundary")
    rng = task_rng(SEED_HEX, task["id"])
    for _ in range(250):
        v.property_case()
        n = rng.randint(1, 8)
        a = [rng.randint(-2, 2) for _ in range(n)]
        expected = py_next_perm(a)
        v.same([call(fn, a) for fn in fns], expected, "next_permutation property")
    for _ in range(25):
        v.property_case()
        n = rng.randint(1, 6)
        a = [rng.randint(-1, 1) for _ in range(n)]
        v.eq(py_next_perm_bruteforce(a), py_next_perm(a), "next_permutation brute cross-check")
    for _ in range(60):
        v.property_case()
        n = rng.randint(9, 200)
        a = [rng.randint(-3, 3) for _ in range(n)]
        v.same([call(fn, a) for fn in fns[:1]] + [call(fn, a) for fn in fns[2:]],
               py_next_perm(a), "next_permutation larger property")
    for a in (list(range(100000)), [7] * 100000):
        v.boundary_case()
        res = call(fns[0], a)
        v.eq(res, py_next_perm(a), "next_permutation n=100000 reference")
        res2 = call(fns[2], a)
        v.eq(res2, py_next_perm(a), "next_permutation n=100000 oracle B")
    big_desc = list(range(100000, 0, -1))
    v.boundary_case()
    v.eq(call(fns[0], big_desc), py_next_perm(big_desc), "next_permutation descending n=100000")


def check_min_jumps(lib, task: dict, v: Checker) -> None:
    fns = [getattr(lib, task["reference_entry"]), getattr(lib, task["oracle_a_entry"]),
           getattr(lib, task["oracle_b_entry"])]
    for fn in fns:
        fn.argtypes = [ctypes.POINTER(ctypes.c_int32), ctypes.c_size_t]
        fn.restype = ctypes.c_int

    def call(fn, a):
        arr = (ctypes.c_int32 * len(a))(*a)
        return fn(arr, len(a))

    for vector in task["boundary_vectors"]:
        v.boundary_case()
        a = vector["input"]["a"]
        v.eq(py_min_jumps(a), vector["expected"], "min_jumps declared expectation")
        v.same([call(fn, a) for fn in fns], vector["expected"], "min_jumps boundary")
    rng = task_rng(SEED_HEX, task["id"])
    for _ in range(250):
        v.property_case()
        n = rng.randint(1, 24)
        a = [rng.randint(0, 5) for _ in range(n)]
        v.same([call(fn, a) for fn in fns], py_min_jumps(a), "min_jumps property")
    for _ in range(60):
        v.property_case()
        n = rng.randint(25, 300)
        a = [rng.randint(0, 12) for _ in range(n)]
        v.same([call(fn, a) for fn in fns], py_min_jumps(a), "min_jumps larger property")
    for a, expected in (([1] * 100000, 99999), ([0] * 100000, -1), ([1000000] * 100000, 1),
                        ([2] * 100000, 50000)):
        v.boundary_case()
        v.eq(call(fns[0], a), expected, "min_jumps n=100000 reference")
    for _ in range(3):
        v.boundary_case()
        n = 100000
        a = [rng.randint(0, 1000) for _ in range(n)]
        v.eq(call(fns[0], a), py_min_jumps_greedy(a), "min_jumps random n=100000")
    v.boundary_case()
    a = [1] * 2000
    v.same([call(fn, a) for fn in fns], 1999, "min_jumps n=2000 all oracles")


def check_russian_doll(lib, task: dict, v: Checker) -> None:
    fns = [getattr(lib, task["reference_entry"]), getattr(lib, task["oracle_a_entry"]),
           getattr(lib, task["oracle_b_entry"])]
    for fn in fns:
        fn.argtypes = [ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
                       ctypes.c_size_t]
        fn.restype = ctypes.c_int

    def call(fn, width, height):
        n = len(width)
        if n == 0:
            return fn(None, None, 0)
        wa = (ctypes.c_int32 * n)(*width)
        ha = (ctypes.c_int32 * n)(*height)
        return fn(wa, ha, n)

    for vector in task["boundary_vectors"]:
        v.boundary_case()
        width = vector["input"]["width"]
        height = vector["input"]["height"]
        n = len(width)
        v.eq(py_russian_doll(width, height), vector["expected"], "russian_doll declared expectation")
        chosen = fns if n <= 10 else fns[:2]
        v.same([call(fn, width, height) for fn in chosen], vector["expected"], "russian_doll boundary")
    rng = task_rng(SEED_HEX, task["id"])
    for _ in range(200):
        v.property_case()
        n = rng.randint(0, 16)
        width = [rng.randint(0, 8) for _ in range(n)]
        height = [rng.randint(0, 8) for _ in range(n)]
        chosen = fns if n <= 10 else fns[:2]
        v.same([call(fn, width, height) for fn in chosen], py_russian_doll(width, height),
               "russian_doll property")
    for _ in range(60):
        v.property_case()
        n = rng.randint(17, 200)
        width = [rng.randint(0, 1000000000) for _ in range(n)]
        height = [rng.randint(0, 1000000000) for _ in range(n)]
        v.same([call(fn, width, height) for fn in fns[:2]], py_russian_doll(width, height),
               "russian_doll larger property")
    for pattern in ("ascending", "equal", "width_ties", "descending"):
        n = 1000
        if pattern == "ascending":
            width = list(range(n))
            height = list(range(n))
        elif pattern == "equal":
            width = [3] * n
            height = [3] * n
        elif pattern == "width_ties":
            width = [i // 2 for i in range(n)]
            height = [n - i for i in range(n)]
        else:
            width = list(range(n, 0, -1))
            height = list(range(n, 0, -1))
        v.boundary_case()
        v.same([call(fn, width, height) for fn in fns[:2]], py_russian_doll(width, height),
               "russian_doll structured")
    n = 10000
    width = list(range(n))
    height = list(range(n))
    v.boundary_case()
    v.eq(call(fns[0], width, height), py_russian_doll(width, height), "russian_doll n=10000")


def check_matrix_multiply(lib, task: dict, v: Checker) -> None:
    fns = [getattr(lib, task["reference_entry"]), getattr(lib, task["oracle_a_entry"]),
           getattr(lib, task["oracle_b_entry"])]
    for fn in fns:
        fn.argtypes = [ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
                       ctypes.POINTER(ctypes.c_int32), ctypes.c_size_t,
                       ctypes.c_size_t, ctypes.c_size_t]
        fn.restype = None

    def call(fn, a, b):
        m = len(a)
        k = len(a[0])
        n = len(b[0])
        fa = flat(a)
        fb = flat(b)
        aa = (ctypes.c_int32 * len(fa))(*fa)
        bb = (ctypes.c_int32 * len(fb))(*fb)
        cc = (ctypes.c_int32 * (m * n))()
        fn(aa, bb, cc, m, k, n)
        changed_a = list(aa) != fa
        changed_b = list(bb) != fb
        return [list(cc[i * n:(i + 1) * n]) for i in range(m)], changed_a, changed_b

    for vector in task["boundary_vectors"]:
        v.boundary_case()
        a = vector["input"]["a"]
        b = vector["input"]["b"]
        v.eq(py_matmul(a, b), vector["expected"], "matrix_multiply declared expectation")
        results = [call(fn, a, b) for fn in fns]
        v.same([r[0] for r in results], vector["expected"], "matrix_multiply boundary")
        v.same([r[1] for r in results], False, "matrix_multiply a unchanged")
        v.same([r[2] for r in results], False, "matrix_multiply b unchanged")
    rng = task_rng(SEED_HEX, task["id"])
    for _ in range(120):
        v.property_case()
        m = rng.randint(1, 6)
        k = rng.randint(1, 6)
        n = rng.randint(1, 6)
        a = [[rng.randint(-100, 100) for _ in range(k)] for _ in range(m)]
        b = [[rng.randint(-100, 100) for _ in range(n)] for _ in range(k)]
        expected = py_matmul(a, b)
        v.same([call(fn, a, b)[0] for fn in fns], expected, "matrix_multiply property")
    cases = [
        ([[1] * 64], [[1] for _ in range(64)]),
        ([[1] * 64 for _ in range(64)], [[1] * 64 for _ in range(64)]),
        ([[rng.randint(-100, 100) for _ in range(64)] for _ in range(64)],
         [[rng.randint(-100, 100) for _ in range(64)] for _ in range(64)]),
        ([[0] * 64 for _ in range(64)], [[7] * 64 for _ in range(64)]),
    ]
    for a, b in cases:
        v.boundary_case()
        expected = py_matmul(a, b)
        v.same([call(fn, a, b)[0] for fn in fns], expected, "matrix_multiply large boundary")


def check_lcp(lib, task: dict, v: Checker) -> None:
    fns = [getattr(lib, task["reference_entry"]), getattr(lib, task["oracle_a_entry"]),
           getattr(lib, task["oracle_b_entry"])]
    for fn in fns:
        fn.argtypes = [ctypes.POINTER(ctypes.c_char_p), ctypes.c_size_t, ctypes.c_char_p]
        fn.restype = ctypes.c_size_t

    def call(fn, words):
        n = len(words)
        out = ctypes.create_string_buffer(600)
        if n == 0:
            ret = fn(None, 0, out)
        else:
            encoded = [w.encode("ascii") for w in words]
            arr = (ctypes.c_char_p * n)(*encoded)
            ret = fn(arr, n, out)
        return int(ret), out.value.decode("ascii")

    for vector in task["boundary_vectors"]:
        v.boundary_case()
        words = vector["input"]["words"]
        expected = (vector["expected"]["length"], vector["expected"]["prefix"])
        v.eq((len(py_lcp(words)), py_lcp(words)), expected, "lcp declared expectation")
        v.same([call(fn, words) for fn in fns], expected, "lcp boundary")
    rng = task_rng(SEED_HEX, task["id"])
    for _ in range(250):
        v.property_case()
        n = rng.randint(0, 10)
        words = []
        prefix = "".join(rng.choice("abc") for _ in range(rng.randint(0, 6)))
        for _i in range(n):
            mode = rng.randrange(3)
            if mode == 0:
                words.append(prefix + "".join(rng.choice("abc") for _ in range(rng.randint(0, 6))))
            elif mode == 1:
                words.append("".join(rng.choice("abc") for _ in range(rng.randint(0, 12))))
            else:
                words.append(prefix[:rng.randint(0, len(prefix))])
        expected = (len(py_lcp(words)), py_lcp(words))
        v.same([call(fn, words) for fn in fns], expected, "lcp property")
    for words in (["x" * 256, "x" * 256], ["x" * 256, "x" * 255], ["a"] * 256,
                  ["abc" + "d" * 253, "abc" + "d" * 252, "abc"], ["", "", ""]):
        v.boundary_case()
        expected = (len(py_lcp(words)), py_lcp(words))
        v.same([call(fn, words) for fn in fns], expected, "lcp long boundary")


CHECKS = {
    "sc3_mex_positive_i64": check_mex,
    "sc3_max_chunks_sorted_i32": check_max_chunks,
    "sc3_lis_strict_len_i32": check_lis,
    "sc3_product_except_self_i64": check_product_except,
    "sc3_count_triangles_u8": check_triangles,
    "sc3_utf8_validate": check_utf8,
    "sc3_valid_sudoku_9x9": check_sudoku,
    "sc3_house_robber_i64": check_house,
    "sc3_burst_balloons_i64": check_burst,
    "sc3_euler_totient_u32": check_totient,
    "sc3_conway_next_generation": check_conway,
    "sc3_next_permutation_i32": check_next_permutation,
    "sc3_min_jumps_i32": check_min_jumps,
    "sc3_russian_doll_max": check_russian_doll,
    "sc3_matrix_multiply_i32": check_matrix_multiply,
    "sc3_longest_common_prefix": check_lcp,
}

SCREEN_IDS = [
    "sc3_product_except_self_i64",
    "sc3_max_chunks_sorted_i32",
    "sc3_euler_totient_u32",
    "sc3_utf8_validate",
]


def schema_check(document: dict, v: Checker) -> None:
    v.eq(document.get("schema"), "somac-cleanroom-v0.3-tasks", "schema")
    v.eq(document.get("version"), "0.3.0", "version")
    v.eq(document.get("task_count"), 16, "task_count")
    v.eq(len(document["tasks"]), 16, "len(tasks)")
    ids = [task["id"] for task in document["tasks"]]
    v.eq(len(set(ids)), 16, "unique ids")
    v.eq(len([task_id for task_id in ids if task_id.startswith("sc3_")]), 16,
         "all ids start with sc3_")
    prior = set(document["prior_cleanroom_task_ids"])
    v.eq(len(prior), 22, "22 prior cleanroom identities recorded")
    v.eq(len(prior & set(ids)), 0, "no prior clean-room identity is reused")
    v.eq(document["previous_versions"]["v0.2"]["tasks_sha256"],
         "2d034a7b1a23c2bda96e0690f7a114f9fcf691ed71ae7ce8c6f67d0300ac9957",
         "prior v0.2 hash recorded")
    v.eq(document["fresh_seed"], True, "fresh_seed flag")
    for task in document["tasks"]:
        v.assertions += 7
        if not task["id"].startswith("sc3_"):
            raise AssertionError("non-sc3_ task id")
        for field in ("title", "signature", "prompt", "reference_solution", "oracle_a",
                      "oracle_b", "oracle_strategy", "oracle_limits", "property_family"):
            if not task[field].strip():
                raise AssertionError(f"empty {field} for {task['id']}")
        if not isinstance(task.get("preconditions"), list) or not task["preconditions"]:
            raise AssertionError(f"missing preconditions for {task['id']}")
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
        for vector in task["boundary_vectors"]:
            if "input" not in vector or "expected" not in vector:
                raise AssertionError(f"incomplete boundary vector {task['id']}")
        v.eq(task["hashes"]["prompt_sha256"],
             sha256_bytes(task["prompt"].encode("utf-8")), "prompt hash")
        record_hash = hashlib.sha256(canonical_json(task).encode("utf-8")).hexdigest()
        declared = document["freeze"]["task_record_sha256"][task["id"]]
        v.eq(record_hash, declared, f"frozen record hash {task['id']}")
    v.eq(document["freeze"]["task_record_sha256"].keys() == set(ids), True, "freeze id set")
    overlap = document["overlap_audit"]
    v.eq(len(overlap["old_bank_files"]), 10, "overlap ten old bank files")
    v.eq(overlap["old_task_records"], 506, "overlap old records")
    v.eq(overlap["old_distinct_prompts"], 391, "overlap old distinct prompts")
    v.eq(overlap["prior_cleanroom_task_records"], 48, "overlap prior cleanroom records")
    v.eq(overlap["prior_total_records"], 554, "overlap total records")
    v.eq(overlap["prior_total_distinct_prompts"], 415, "overlap total distinct prompts")
    v.eq(document["hygiene_hypothesis"]["id"], "H1", "hygiene hypothesis id")
    v.eq(len(SCREEN_IDS), 4, "four screen ids")
    screen = {task["id"]: task for task in document["tasks"]}
    for task_id in SCREEN_IDS:
        if task_id not in screen:
            raise AssertionError(f"screen id missing: {task_id}")
    if set(SCREEN_IDS) & {"scr_floor_mod_i32", "scr_merge_intervals",
                          "scr_schedule_max_profit", "scr_edit_distance"}:
        raise AssertionError("v0.2 screen identity reused")


def main(argv: list[str] | None = None) -> int:
    global SEED_HEX
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-only", action="store_true",
                      help="run all checks without writing the results JSON (default)")
    mode.add_argument("--write-results", action="store_true",
                      help="write somac_v03_validation_results.json after the run")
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
            validator.eq(sha256_file(ROOT / relative), meta["sha256"],
                         f"freeze file hash {relative}")
    cc_version = subprocess.run(["cc", "--version"], check=True, capture_output=True,
                                text=True).stdout.splitlines()[0]
    results = {
        "schema": "somac-cleanroom-v0.3-validation-results",
        "status": "RUNNING",
        "run_started_utc": started,
        "scope": "CPU-only schema, strict C99+UBSan compile, declared-expectation checks, "
                 "reference/oracle agreement, boundary/property tests",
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
        "rng_rule": "SHA-256('somac-v0.3|' + test_rng_seed_hex + '|' + task_id), first 16 bytes, big-endian",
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
            "Finite tests are not a proof; the Python derivations share the author.",
        ],
    }
    overall_ok = True
    with tempfile.TemporaryDirectory(prefix="somac_v03_validate_") as tmp:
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
                    "declared_boundary_vectors": len(task["boundary_vectors"]),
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
        "declared_boundary_vectors": sum(len(task["boundary_vectors"]) for task in document["tasks"]),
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

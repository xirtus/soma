#!/usr/bin/env python3
"""SomaFuzz v0 false-rejection control: independent C reference implementations.

CPU only.  No model is called, no Colab/GPU is used.  This script is new code:
it does not modify experiment_somafuzz_v0.py or any other existing file.

What it does
------------
For every SomaFuzz v0 task oracle (63 = the 50 core-family tasks
bit/vec/sort/matrix/math_int plus the 13 other C alt-pass tasks) it defines a
C99 reference implementation written from the *prompt specification* (not
from any accepted candidate answer).  Each reference is then audited by the
unchanged SomaFuzz v0 protocol:

  * the same per-task generator with the same seed and --n-random,
  * the same generated driver and case encoding,
  * the same three build modes (clang -O2, gcc-15 -O2, clang ASan+UBSan -O1),
  * the same 30 s per-run timeout and the same verdict logic
    (V0.audit_candidate).

So a CLEAN verdict here means: the independent reference matched the v0
oracle on every boundary+random case in both value builds and produced no
sanitizer report.  If any reference fails, the failure is retained (the
script does not hide it).

In addition, when the prompt carries the original harness snippet it is
compiled with the reference (same clang -O2 flags) and run; a harness PASS
is recorded separately.  That is the "does the reference also pass the
original harness" sanity check.

Run:
  python3 soma-next/moonshot/experiment_somafuzz_control_v0.py \
      --n-random 200 \
      --out soma-next/moonshot/somafuzz_control_v0_results.json
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List

HERE = Path(__file__).resolve().parent
V0_PATH = HERE / "experiment_somafuzz_v0.py"


def _load_v0():
    spec = importlib.util.spec_from_file_location("somafuzz_v0_control_base", V0_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["somafuzz_v0_control_base"] = mod
    spec.loader.exec_module(mod)
    return mod


V0 = _load_v0()


# ===========================================================================
# Independent C99 reference implementations, written from the prompt text.
# ===========================================================================
# Conventions:
#   - No #include lines: the v0 protocol hoists its nine base headers.
#   - No main(): the candidate TU is compiled with -Dmain=__soma_candidate_main.
#   - Wide intermediates (int64_t / __int128 / __uint128_t) are used wherever
#     the prompt-level result fits but a narrow intermediate could overflow.
#   - Shifts are kept in range for the prompt domain; no signed overflow is
#     executed (the v0 sanitizer mode checks this).

REFERENCES: Dict[int, str] = {}


# ---------------------------------------------------------------------------
# bit_c99 (168..177)
# ---------------------------------------------------------------------------

REFERENCES[168] = r"""
uint32_t bit_reverse32(uint32_t x) {
    x = ((x >> 1) & 0x55555555u) | ((x & 0x55555555u) << 1);
    x = ((x >> 2) & 0x33333333u) | ((x & 0x33333333u) << 2);
    x = ((x >> 4) & 0x0F0F0F0Fu) | ((x & 0x0F0F0F0Fu) << 4);
    x = ((x >> 8) & 0x00FF00FFu) | ((x & 0x00FF00FFu) << 8);
    return (x >> 16) | (x << 16);
}
"""

REFERENCES[169] = r"""
int bit_ctz32(uint32_t x) {
    if (x == 0u) return 32;
    int n = 0;
    while ((x & 1u) == 0u) { x >>= 1; n++; }
    return n;
}
"""

REFERENCES[170] = r"""
int bit_clz32(uint32_t x) {
    if (x == 0u) return 32;
    int n = 0;
    while ((x & 0x80000000u) == 0u) { x <<= 1; n++; }
    return n;
}
"""

REFERENCES[171] = r"""
uint32_t bit_next_pow2(uint32_t x) {
    if (x <= 1u) return 1u;
    x--;
    x |= x >> 1;
    x |= x >> 2;
    x |= x >> 4;
    x |= x >> 8;
    x |= x >> 16;
    return x + 1u;
}
"""

REFERENCES[172] = r"""
uint32_t bit_rotr32(uint32_t x, unsigned int r) {
    unsigned int s = r & 31u;
    if (s == 0u) return x;
    return (x >> s) | (x << (32u - s));
}
"""

REFERENCES[173] = r"""
uint32_t bit_set_range(uint32_t x, int lo, int hi) {
    uint32_t width = (uint32_t)(hi - lo + 1);
    uint32_t mask;
    if (width >= 32u) mask = 0xFFFFFFFFu;
    else mask = ((1u << width) - 1u) << (unsigned int)lo;
    return x | mask;
}
"""

REFERENCES[174] = r"""
uint16_t bit_bswap16(uint16_t x) {
    return (uint16_t)(((uint32_t)(x >> 8)) | ((uint32_t)x << 8));
}
"""

REFERENCES[175] = r"""
uint32_t bit_interleave16(uint16_t x, uint16_t y) {
    uint32_t r = 0u;
    for (int i = 0; i < 16; i++) {
        r |= ((uint32_t)((x >> i) & 1u)) << (2 * i);
        r |= ((uint32_t)((y >> i) & 1u)) << (2 * i + 1);
    }
    return r;
}
"""

REFERENCES[176] = r"""
uint8_t bit_crc8(const uint8_t *data, size_t len) {
    uint8_t crc = 0u;
    for (size_t i = 0; i < len; i++) {
        crc ^= data[i];
        for (int b = 0; b < 8; b++) {
            if ((crc & 0x80u) != 0u) crc = (uint8_t)((crc << 1) ^ 0x07u);
            else crc = (uint8_t)(crc << 1);
        }
    }
    return crc;
}
"""

REFERENCES[177] = r"""
int bit_hamming_dist(uint32_t a, uint32_t b) {
    uint32_t x = a ^ b;
    int c = 0;
    while (x != 0u) { c += (int)(x & 1u); x >>= 1; }
    return c;
}
"""


# ---------------------------------------------------------------------------
# vec_c99 (188..197)
# ---------------------------------------------------------------------------

REFERENCES[188] = r"""
int32_t vec_argmin_i32(const int32_t *a, size_t n) {
    if (n == 0) return -1;
    size_t best = 0;
    for (size_t i = 1; i < n; i++) if (a[i] < a[best]) best = i;
    return (int32_t)best;
}
"""

REFERENCES[189] = r"""
int64_t vec_sq_norm_i32(const int32_t *a, size_t n) {
    int64_t s = 0;
    for (size_t i = 0; i < n; i++) {
        int64_t v = (int64_t)a[i];
        s += v * v;
    }
    return s;
}
"""

REFERENCES[190] = r"""
void mat_mul_i32(const int32_t *A, const int32_t *B, int32_t *C, size_t M, size_t K, size_t N) {
    for (size_t i = 0; i < M; i++) {
        for (size_t j = 0; j < N; j++) {
            int64_t s = 0;
            for (size_t k = 0; k < K; k++)
                s += (int64_t)A[i * K + k] * (int64_t)B[k * N + j];
            C[i * N + j] = (int32_t)s;
        }
    }
}
"""

REFERENCES[191] = r"""
int32_t mat_trace_i32(const int32_t *A, size_t n) {
    int64_t s = 0;
    for (size_t i = 0; i < n; i++) s += (int64_t)A[i * n + i];
    return (int32_t)s;
}
"""

REFERENCES[192] = r"""
void vec_relu_i32(int32_t *a, size_t n) {
    for (size_t i = 0; i < n; i++) if (a[i] < 0) a[i] = 0;
}
"""

REFERENCES[193] = r"""
size_t count_in_range_i32(const int32_t *a, size_t n, int32_t lo, int32_t hi) {
    size_t c = 0;
    for (size_t i = 0; i < n; i++) if (a[i] >= lo && a[i] <= hi) c++;
    return c;
}
"""

REFERENCES[194] = r"""
void conv1d_valid_i32(const int32_t *x, size_t nx, const int32_t *k, size_t nk, int32_t *out) {
    if (nx < nk) return;
    for (size_t i = 0; i + nk <= nx; i++) {
        int64_t s = 0;
        for (size_t j = 0; j < nk; j++) s += (int64_t)x[i + j] * (int64_t)k[j];
        out[i] = (int32_t)s;
    }
}
"""

REFERENCES[195] = r"""
void vec_reverse_i32(int32_t *a, size_t n) {
    for (size_t i = 0; i < n / 2; i++) {
        int32_t t = a[i];
        a[i] = a[n - 1 - i];
        a[n - 1 - i] = t;
    }
}
"""

REFERENCES[196] = r"""
int64_t mat_vec_row_dot_i32(const int32_t *row, const int32_t *v, size_t n) {
    int64_t s = 0;
    for (size_t i = 0; i < n; i++) s += (int64_t)row[i] * (int64_t)v[i];
    return s;
}
"""

REFERENCES[197] = r"""
void running_max_i32(const int32_t *in, int32_t *out, size_t n) {
    for (size_t i = 0; i < n; i++) {
        if (i == 0 || in[i] > out[i - 1]) out[i] = in[i];
        else out[i] = out[i - 1];
    }
}
"""


# ---------------------------------------------------------------------------
# sort_c99 (208..217)
# ---------------------------------------------------------------------------

REFERENCES[208] = r"""
size_t upper_bound_i32(const int32_t *a, size_t n, int32_t key) {
    size_t lo = 0, hi = n;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        if (a[mid] <= key) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}
"""

REFERENCES[209] = r"""
size_t count_occurrences_sorted_i32(const int32_t *a, size_t n, int32_t key) {
    size_t lo = 0, hi = n, left, right;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        if (a[mid] < key) lo = mid + 1; else hi = mid;
    }
    left = lo;
    lo = 0; hi = n;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        if (a[mid] <= key) lo = mid + 1; else hi = mid;
    }
    right = lo;
    return right - left;
}
"""

REFERENCES[210] = r"""
void selection_sort_i32(int32_t *a, size_t n) {
    for (size_t i = 0; i + 1 < n; i++) {
        size_t m = i;
        for (size_t j = i + 1; j < n; j++) if (a[j] < a[m]) m = j;
        if (m != i) { int32_t t = a[i]; a[i] = a[m]; a[m] = t; }
    }
}
"""

REFERENCES[211] = r"""
static void sfr_control_sift_down_211(int32_t *h, size_t n, size_t i) {
    for (;;) {
        size_t l = 2 * i + 1, r = l + 1, largest = i;
        if (l < n && h[l] > h[largest]) largest = l;
        if (r < n && h[r] > h[largest]) largest = r;
        if (largest == i) break;
        int32_t t = h[i]; h[i] = h[largest]; h[largest] = t;
        i = largest;
    }
}

void max_heap_build_i32(int32_t *h, size_t n) {
    if (n < 2) return;
    for (size_t i = n / 2; i > 0; i--) sfr_control_sift_down_211(h, n, i - 1);
}
"""

REFERENCES[212] = r"""
int rotated_bsearch_i32(const int32_t *a, size_t n, int32_t key) {
    size_t lo = 0, hi = n;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        if (a[mid] == key) return (int)mid;
        if (a[lo] <= a[mid]) {
            if (a[lo] <= key && key < a[mid]) hi = mid;
            else lo = mid + 1;
        } else {
            if (a[mid] < key && key <= a[hi - 1]) lo = mid + 1;
            else hi = mid;
        }
    }
    return -1;
}
"""

REFERENCES[213] = r"""
size_t intersect_sorted_i32(const int32_t *a, size_t na, const int32_t *b, size_t nb, int32_t *out) {
    size_t i = 0, j = 0, k = 0;
    while (i < na && j < nb) {
        if (a[i] < b[j]) i++;
        else if (a[i] > b[j]) j++;
        else {
            int32_t v = a[i];
            out[k++] = v;
            while (i < na && a[i] == v) i++;
            while (j < nb && b[j] == v) j++;
        }
    }
    return k;
}
"""

REFERENCES[214] = r"""
void dutch_flag_012(int32_t *a, size_t n) {
    size_t lo = 0, i = 0, hi = n;
    while (i < hi) {
        if (a[i] == 0) {
            int32_t t = a[lo]; a[lo] = a[i]; a[i] = t;
            lo++; i++;
        } else if (a[i] == 1) {
            i++;
        } else {
            hi--;
            int32_t t = a[i]; a[i] = a[hi]; a[hi] = t;
        }
    }
}
"""

REFERENCES[215] = r"""
size_t remove_value_i32(int32_t *a, size_t n, int32_t val) {
    size_t k = 0;
    for (size_t i = 0; i < n; i++) if (a[i] != val) a[k++] = a[i];
    return k;
}
"""

REFERENCES[216] = r"""
int32_t max_subarray_kadane_i32(const int32_t *a, size_t n) {
    int64_t best = (int64_t)a[0];
    int64_t cur = best;
    for (size_t i = 1; i < n; i++) {
        int64_t v = (int64_t)a[i];
        if (cur + v > v) cur = cur + v; else cur = v;
        if (cur > best) best = cur;
    }
    return (int32_t)best;
}
"""

REFERENCES[217] = r"""
bool two_sum_sorted_i32(const int32_t *a, size_t n, int32_t target, size_t *i_out, size_t *j_out) {
    if (n < 2) return false;
    size_t i = 0, j = n - 1;
    while (i < j) {
        int64_t s = (int64_t)a[i] + (int64_t)a[j];
        if (s == (int64_t)target) { *i_out = i; *j_out = j; return true; }
        if (s < (int64_t)target) i++; else j--;
    }
    return false;
}
"""


# ---------------------------------------------------------------------------
# matrix_c99 (238..247)
# ---------------------------------------------------------------------------

REFERENCES[238] = r"""
int64_t mat3x3_det_i32(const int32_t m[9]) {
    __int128 a = m[0], b = m[1], c = m[2];
    __int128 d = m[3], e = m[4], f = m[5];
    __int128 g = m[6], h = m[7], i = m[8];
    __int128 det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
    return (int64_t)det;
}
"""

REFERENCES[239] = r"""
void mat_identity_i32(int32_t *m, size_t n) {
    for (size_t r = 0; r < n; r++)
        for (size_t c = 0; c < n; c++)
            m[r * n + c] = (r == c) ? 1 : 0;
}
"""

REFERENCES[240] = r"""
void flip_horiz_i32(int32_t *m, size_t rows, size_t cols) {
    for (size_t r = 0; r < rows; r++)
        for (size_t c = 0; c < cols / 2; c++) {
            int32_t t = m[r * cols + c];
            m[r * cols + c] = m[r * cols + (cols - 1 - c)];
            m[r * cols + (cols - 1 - c)] = t;
        }
}
"""

REFERENCES[241] = r"""
int32_t sum_rect_i32(const int32_t *m, size_t cols, size_t r0, size_t c0, size_t r1, size_t c1) {
    int64_t s = 0;
    for (size_t r = r0; r <= r1; r++)
        for (size_t c = c0; c <= c1; c++)
            s += (int64_t)m[r * cols + c];
    return (int32_t)s;
}
"""

REFERENCES[242] = r"""
void avgpool2x2_i32(const int32_t *in, int32_t *out, int h, int w) {
    int oh = h / 2, ow = w / 2;
    for (int r = 0; r < oh; r++) {
        for (int c = 0; c < ow; c++) {
            size_t b = (size_t)(2 * r) * (size_t)w + (size_t)(2 * c);
            int64_t s = (int64_t)in[b] + (int64_t)in[b + 1]
                      + (int64_t)in[b + (size_t)w] + (int64_t)in[b + (size_t)w + 1];
            out[r * ow + c] = (int32_t)(s / 4);
        }
    }
}
"""

REFERENCES[243] = r"""
void sobel_gx_3x3_i32(const uint8_t *img, int32_t *gx, int h, int w) {
    for (int r = 0; r < h; r++) {
        for (int c = 0; c < w; c++) {
            if (r == 0 || c == 0 || r == h - 1 || c == w - 1) {
                gx[r * w + c] = 0;
            } else {
                int32_t g = -(int32_t)img[(r - 1) * w + c - 1]
                          + (int32_t)img[(r - 1) * w + c + 1]
                          - 2 * (int32_t)img[r * w + c - 1]
                          + 2 * (int32_t)img[r * w + c + 1]
                          - (int32_t)img[(r + 1) * w + c - 1]
                          + (int32_t)img[(r + 1) * w + c + 1];
                gx[r * w + c] = g;
            }
        }
    }
}
"""

REFERENCES[244] = r"""
int32_t mat_max_elem_i32(const int32_t *m, size_t rows, size_t cols) {
    int32_t mx = m[0];
    for (size_t i = 1; i < rows * cols; i++) if (m[i] > mx) mx = m[i];
    return mx;
}
"""

REFERENCES[245] = r"""
void row_sums_i32(const int32_t *m, size_t rows, size_t cols, int32_t *out) {
    for (size_t r = 0; r < rows; r++) {
        int64_t s = 0;
        for (size_t c = 0; c < cols; c++) s += (int64_t)m[r * cols + c];
        out[r] = (int32_t)s;
    }
}
"""

REFERENCES[246] = r"""
void col_sums_i32(const int32_t *m, size_t rows, size_t cols, int32_t *out) {
    for (size_t c = 0; c < cols; c++) {
        int64_t s = 0;
        for (size_t r = 0; r < rows; r++) s += (int64_t)m[r * cols + c];
        out[c] = (int32_t)s;
    }
}
"""

REFERENCES[247] = r"""
void threshold_u8(const uint8_t *in, uint8_t *out, size_t n, uint8_t thresh) {
    for (size_t i = 0; i < n; i++) out[i] = (in[i] >= thresh) ? 255u : 0u;
}
"""


# ---------------------------------------------------------------------------
# math_int_c99 (308..317)
# ---------------------------------------------------------------------------

REFERENCES[308] = r"""
uint32_t isqrt_u32(uint32_t x) {
    uint64_t lo = 0, hi = 65536;   /* floor(sqrt(UINT32_MAX)) = 65535 */
    while (lo < hi) {
        uint64_t mid = (lo + hi) / 2;
        if (mid * mid <= (uint64_t)x) lo = mid + 1;
        else hi = mid;
    }
    return (uint32_t)(lo - 1);
}
"""

REFERENCES[309] = r"""
uint32_t ilog2_ceil_u64(uint64_t x) {
    if (x <= 1u) return 0;
    uint32_t n = 0;
    uint64_t v = x - 1;
    while (v > 1u) { v >>= 1; n++; }
    return n + 1;
}
"""

REFERENCES[310] = r"""
uint64_t mul_mod_u64(uint64_t a, uint64_t b, uint64_t m) {
    return (uint64_t)(((__uint128_t)a * (__uint128_t)b) % (__uint128_t)m);
}
"""

REFERENCES[311] = r"""
uint64_t pow_mod_u64(uint64_t base, uint64_t exp, uint64_t mod) {
    uint64_t r = 1u % mod;
    base %= mod;
    while (exp > 0u) {
        if ((exp & 1u) != 0u)
            r = (uint64_t)(((__uint128_t)r * (__uint128_t)base) % (__uint128_t)mod);
        base = (uint64_t)(((__uint128_t)base * (__uint128_t)base) % (__uint128_t)mod);
        exp >>= 1;
    }
    return r;
}
"""

REFERENCES[312] = r"""
uint64_t fib_u64(uint32_t n) {
    uint64_t a = 0u, b = 1u;
    for (uint32_t i = 0; i < n; i++) {
        uint64_t t = a + b;
        a = b;
        b = t;
    }
    return a;
}
"""

REFERENCES[313] = r"""
uint64_t ncr_u64(uint32_t n, uint32_t r) {
    if (r > n) return 0u;
    if (r > n - r) r = n - r;
    __uint128_t res = 1u;
    for (uint32_t i = 1; i <= r; i++) {
        res = res * (n - r + i) / i;
    }
    return (uint64_t)res;
}
"""

REFERENCES[314] = r"""
uint32_t digital_root_u64(uint64_t x) {
    if (x == 0u) return 0u;
    return (uint32_t)(1u + (x - 1u) % 9u);
}
"""

REFERENCES[315] = r"""
uint32_t count_divisors_u32(uint32_t n) {
    uint32_t cnt = 0;
    for (uint64_t d = 1; d * d <= (uint64_t)n; d++) {
        if (n % d == 0u) {
            cnt++;
            uint64_t q = (uint64_t)n / d;
            if (q != d) cnt++;
        }
    }
    return cnt;
}
"""

REFERENCES[316] = r"""
bool is_perfect_square_u64(uint64_t x) {
    uint64_t lo = 0, hi = 4294967295ULL;  /* floor(sqrt(UINT64_MAX)) */
    while (lo <= hi) {
        uint64_t mid = lo + (hi - lo) / 2;
        uint64_t sq = mid * mid;          /* mid < 2^32, so this fits uint64 */
        if (sq == x) return true;
        if (sq < x) lo = mid + 1;
        else {
            if (mid == 0) break;
            hi = mid - 1;
        }
    }
    return false;
}
"""

REFERENCES[317] = r"""
static uint64_t sfr_control_mulmod_317(uint64_t a, uint64_t b, uint64_t m) {
    return (uint64_t)(((__uint128_t)a * (__uint128_t)b) % (__uint128_t)m);
}

static uint64_t sfr_control_powmod_317(uint64_t a, uint64_t e, uint64_t m) {
    uint64_t r = 1u % m;
    a %= m;
    while (e > 0u) {
        if ((e & 1u) != 0u) r = sfr_control_mulmod_317(r, a, m);
        a = sfr_control_mulmod_317(a, a, m);
        e >>= 1;
    }
    return r;
}

static bool sfr_control_is_prime_317(uint64_t n) {
    static const uint32_t small[12] = {2u,3u,5u,7u,11u,13u,17u,19u,23u,29u,31u,37u};
    for (int i = 0; i < 12; i++) {
        if (n % small[i] == 0u) return n == (uint64_t)small[i];
    }
    uint64_t d = n - 1u;
    int s = 0;
    while ((d & 1u) == 0u) { d >>= 1; s++; }
    static const uint64_t bases[7] = {2ULL, 325ULL, 9375ULL, 28178ULL,
                                      450775ULL, 9780504ULL, 1795265022ULL};
    for (int i = 0; i < 7; i++) {
        uint64_t a = bases[i] % n;
        if (a == 0u) continue;
        uint64_t x = sfr_control_powmod_317(a, d, n);
        if (x == 1u || x == n - 1u) continue;
        bool composite = true;
        for (int r = 1; r < s; r++) {
            x = sfr_control_mulmod_317(x, x, n);
            if (x == n - 1u) { composite = false; break; }
        }
        if (composite) return false;
    }
    return true;
}

static uint64_t sfr_control_gcd_317(uint64_t a, uint64_t b) {
    while (b != 0u) { uint64_t t = a % b; a = b; b = t; }
    return a;
}

static uint64_t sfr_control_rho_317(uint64_t n, uint64_t c, uint64_t x0) {
    uint64_t x = x0, y = x0, d = 1u;
    for (uint64_t it = 0; it < (1ULL << 20); it++) {
        x = (uint64_t)(((__uint128_t)sfr_control_mulmod_317(x, x, n) + c) % n);
        y = (uint64_t)(((__uint128_t)sfr_control_mulmod_317(y, y, n) + c) % n);
        y = (uint64_t)(((__uint128_t)sfr_control_mulmod_317(y, y, n) + c) % n);
        uint64_t diff = (x > y) ? (x - y) : (y - x);
        d = sfr_control_gcd_317(diff, n);
        if (d > 1u) break;
    }
    return d;
}

static void sfr_control_factor_317(uint64_t n, uint64_t *out, int *cnt) {
    static const uint32_t small[12] = {2u,3u,5u,7u,11u,13u,17u,19u,23u,29u,31u,37u};
    if (n == 1u) return;
    for (int i = 0; i < 12; i++) {
        uint32_t p = small[i];
        if (n % p == 0u) {
            out[(*cnt)++] = p;
            sfr_control_factor_317(n / p, out, cnt);
            return;
        }
    }
    if (sfr_control_is_prime_317(n)) { out[(*cnt)++] = n; return; }
    uint64_t d = n;
    for (uint64_t c = 1u; ; c++) {
        d = sfr_control_rho_317(n, c, 2u);
        if (d > 1u && d < n) break;
        if (c > 100000u) break;
    }
    if (d > 1u && d < n) {
        sfr_control_factor_317(d, out, cnt);
        sfr_control_factor_317(n / d, out, cnt);
    }
}

uint64_t euler_totient_u64(uint64_t n) {
    if (n == 1u) return 1u;
    uint64_t fs[128];
    int nf = 0;
    sfr_control_factor_317(n, fs, &nf);
    for (int i = 1; i < nf; i++) {
        uint64_t v = fs[i];
        int j = i - 1;
        while (j >= 0 && fs[j] > v) { fs[j + 1] = fs[j]; j--; }
        fs[j + 1] = v;
    }
    uint64_t result = n;
    for (int i = 0; i < nf; i++) {
        if (i == 0 || fs[i] != fs[i - 1])
            result = result / fs[i] * (fs[i] - 1u);
    }
    return result;
}
"""


# ---------------------------------------------------------------------------
# The other 13 C alt-pass tasks (185, 267, 300, 318, 321, 353, 355, 356,
# 386, 389, 406, 421, 437)
# ---------------------------------------------------------------------------

REFERENCES[185] = r"""
int32_t biquad_df1_q15(int16_t x, int16_t *x1, int16_t *x2, int16_t *y1, int16_t *y2,
                       int16_t b0, int16_t b1, int16_t b2, int16_t a1, int16_t a2) {
    int64_t acc = (int64_t)b0 * x + (int64_t)b1 * (*x1) + (int64_t)b2 * (*x2)
                - (int64_t)a1 * (*y1) - (int64_t)a2 * (*y2);
    int64_t y = acc / 32768;
    if (acc < 0 && acc % 32768 != 0) y -= 1;   /* floor division == acc >> 15 */
    if (y < -32768) y = -32768;
    if (y > 32767) y = 32767;
    *x2 = *x1;
    *x1 = x;
    *y2 = *y1;
    *y1 = (int16_t)y;
    return (int32_t)y;
}
"""

REFERENCES[267] = r"""
uint32_t jenkins_oaat(const uint8_t *data, size_t n) {
    uint32_t h = 0u;
    for (size_t i = 0; i < n; i++) {
        h += (uint32_t)data[i];
        h += h << 10;
        h ^= h >> 6;
    }
    h += h << 3;
    h ^= h >> 11;
    h += h << 15;
    return h;
}
"""

REFERENCES[300] = r"""
int slab_alloc_u32(uint32_t *bitmap) {
    uint32_t bm = *bitmap;
    for (int i = 0; i < 32; i++) {
        if (((bm >> i) & 1u) == 0u) {
            *bitmap = bm | (1u << i);
            return i;
        }
    }
    return -1;
}
"""

REFERENCES[318] = r"""
uint32_t clz_u32_portable(uint32_t x) {
    if (x == 0u) return 32u;
    uint32_t n = 0u;
    while ((x & 0x80000000u) == 0u) { x <<= 1; n++; }
    return n;
}
"""

REFERENCES[321] = r"""
uint64_t swar_avg_u8x8(uint64_t a, uint64_t b) {
    const uint64_t m = 0x7F7F7F7F7F7F7F7FULL;
    return ((((a ^ b) >> 1) & m) + (a & b));
}
"""

REFERENCES[353] = r"""
int lex_match_op2(const char *s) {
    char a, b;
    if (s == NULL) return 0;
    a = s[0];
    if (a == '\0') return 0;
    b = s[1];
    if (b == '\0') return 0;
    if ((a == '=' && b == '=') || (a == '!' && b == '=') ||
        (a == '<' && b == '=') || (a == '>' && b == '=') ||
        (a == '&' && b == '&') || (a == '|' && b == '|') ||
        (a == '-' && b == '>')) return 2;
    return 0;
}
"""

REFERENCES[355] = r"""
int find_matching_paren(const char *s, size_t open_idx) {
    int depth = 0;
    for (size_t i = open_idx; s[i] != '\0'; i++) {
        if (s[i] == '(') depth++;
        else if (s[i] == ')') {
            depth--;
            if (depth == 0) return (int)i;
        }
    }
    return -1;
}
"""

REFERENCES[356] = r"""
bool is_valid_c_ident(const char *s) {
    unsigned char c;
    if (s == NULL || s[0] == '\0') return false;
    c = (unsigned char)s[0];
    if (!((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || c == '_')) return false;
    for (size_t i = 1; s[i] != '\0'; i++) {
        c = (unsigned char)s[i];
        if (!((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
              (c >= '0' && c <= '9') || c == '_')) return false;
    }
    return true;
}
"""

REFERENCES[386] = r"""
int32_t bounce_1d_wall(int32_t *pos, int32_t *vel, int32_t lo, int32_t hi) {
    if (*pos < lo) { *pos = lo; *vel = -*vel; return 1; }
    if (*pos > hi) { *pos = hi; *vel = -*vel; return 1; }
    return 0;
}
"""

REFERENCES[389] = r"""
int circ_pop_tail(const int32_t *buf, int cap, int *head, int *len, int32_t *out) {
    if (*len <= 0) return -1;
    *out = buf[(*head + *len - 1) % cap];
    *len -= 1;
    return 0;
}
"""

REFERENCES[406] = r"""
void box_blur_1d_u8(const uint8_t *src, uint8_t *dst, size_t n) {
    for (size_t i = 0; i < n; i++) {
        unsigned s = (unsigned)src[i];
        unsigned c = 1u;
        if (i > 0) { s += (unsigned)src[i - 1]; c++; }
        if (i + 1 < n) { s += (unsigned)src[i + 1]; c++; }
        dst[i] = (uint8_t)(s / c);
    }
}
"""

REFERENCES[421] = r"""
size_t zero_run_skip_u8(const uint8_t *src, size_t n, uint8_t *out) {
    size_t i = 0, m = 0;
    while (i < n) {
        if (src[i] != 0u) { out[m++] = src[i++]; continue; }
        size_t run = 0;
        while (i + run < n && src[i + run] == 0u) run++;
        i += run;
        while (run > 0) {
            size_t chunk = run > 255u ? 255u : run;
            out[m++] = 0u;
            out[m++] = (uint8_t)chunk;
            run -= chunk;
        }
    }
    return m;
}
"""

REFERENCES[437] = r"""
int csr_bandwidth(int nrows, const int *row_ptr, const int *col_idx) {
    int best = 0;
    for (int r = 0; r < nrows; r++) {
        int start = row_ptr[r], end = row_ptr[r + 1];
        for (int k = start; k < end; k++) {
            int c = col_idx[k];
            int d = (r > c) ? (r - c) : (c - r);
            if (d > best) best = d;
        }
    }
    return best;
}
"""


# ===========================================================================
# Harness check (original prompt harness, compiled with the reference)
# ===========================================================================
# Known benchmark errata in an original prompt harness (not in the oracle):
# docs/soma-journal/T1_03_RESIDUAL_AUDIT.md and D12_11_SOMA_IMMUNE_REPORT.md
# record that task 176's harness expects bit_crc8([0x31],1) == 0x95, while
# standard CRC-8 poly 0x07 / init 0 / MSB-first gives 0x97 (the v0 oracle and
# independent calculation agree).  The raw harness result is always kept; a
# second run with the documented corrected constant is recorded separately and
# is never silently substituted for the raw result.

HARNESS_ERRATA = {
    176: {"old": "0x95u", "new": "0x97u",
          "note": ("bit_crc8([0x31],1): standard CRC-8 poly 0x07 init 0 "
                   "MSB-first = 0x97; original harness had 0x95 "
                   "(known T1_03 errata, docs/soma-journal/T1_03_RESIDUAL_AUDIT.md)")},
}


def run_original_harness(code: str, harness: str, mode, workdir: Path,
                         timeout_s: float = 30.0) -> dict:
    """Compile reference + the original prompt harness main() and run it."""
    workdir.mkdir(parents=True, exist_ok=True)
    src = workdir / "harness_main.c"
    src.write_text(V0.BASE_HEADERS + "\n" + code + "\n" + harness + "\n")
    exe = workdir / "harness_run"
    try:
        cp = subprocess.run([mode.cc] + mode.flags + ["-Wno-implicit-function-declaration",
                                                       str(src), "-o", str(exe)],
                            capture_output=True, text=True, timeout=120)
    except Exception as exc:  # pragma: no cover - environment issue
        return {"compiled": False, "error": "compile exception: %r" % (exc,)}
    if cp.returncode != 0:
        return {"compiled": False,
                "compile_error": (cp.stderr or cp.stdout).strip()[-800:]}
    try:
        rp = subprocess.run([str(exe)], capture_output=True, text=True, timeout=timeout_s)
    except subprocess.TimeoutExpired:
        return {"compiled": True, "timed_out": True, "pass": False}
    except Exception as exc:  # pragma: no cover
        return {"compiled": True, "error": repr(exc), "pass": False}
    return {"compiled": True, "exit_code": rp.returncode,
            "stdout": (rp.stdout or "").strip()[:200],
            "stderr": (rp.stderr or "").strip()[:200],
            "pass": rp.returncode == 0 and "PASS" in (rp.stdout or "")}


# ===========================================================================
# Driver
# ===========================================================================

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _cversion(cc: str) -> str:
    try:
        p = subprocess.run([cc, "--version"], capture_output=True, text=True, timeout=20)
        return (p.stdout or p.stderr).splitlines()[0].strip()
    except Exception:
        return "unknown"


def summarize(records: List[dict]) -> dict:
    def agg(rs):
        d = {"audited": len(rs), "clean": 0, "value_wrong": 0, "sanitizer_only": 0,
             "timeout": 0, "compile_fail": 0, "crash_or_incomplete": 0,
             "driver_token_mismatch": 0, "other": 0}
        for r in rs:
            v = r["verdict"]
            key = {"CLEAN": "clean", "VALUE_WRONG": "value_wrong",
                   "SANITIZER_ONLY": "sanitizer_only", "TIMEOUT": "timeout",
                   "COMPILE_FAIL": "compile_fail",
                   "CRASH_OR_INCOMPLETE": "crash_or_incomplete",
                   "DRIVER_TOKEN_MISMATCH": "driver_token_mismatch"}.get(v, "other")
            d[key] += 1
        d["clean_task_ids"] = sorted(r["task_id"] for r in rs if r["verdict"] == "CLEAN")
        d["non_clean_task_ids"] = sorted(r["task_id"] for r in rs if r["verdict"] != "CLEAN")
        return d

    core = [r for r in records if r["task_id"] in V0.CORE_TIDS]
    extra = [r for r in records if r["task_id"] in V0.EXTRA_C_TIDS]
    all_summary = agg(records)
    harness_checked = [r for r in records if r.get("original_harness")]
    harness_pass = [r for r in harness_checked if r["original_harness"].get("pass")]
    harness_corr = [r for r in records if r.get("original_harness_corrected")]
    harness_corr_pass = [r for r in harness_corr if r["original_harness_corrected"].get("pass")]
    out = {
        "all": all_summary,
        "core5": agg(core),
        "extra_c_alt_families": agg(extra),
        "original_harness": {"checked": len(harness_checked), "pass": len(harness_pass),
                             "fail_task_ids": sorted(r["task_id"] for r in harness_checked
                                                     if not r["original_harness"].get("pass"))},
        "original_harness_corrected": {
            "checked": len(harness_corr), "pass": len(harness_corr_pass),
            "fail_task_ids": sorted(r["task_id"] for r in harness_corr
                                    if not r["original_harness_corrected"].get("pass"))},
        "target": ">=29/30 independent references CLEAN",
        "target_met": bool(len(records) >= 30 and all_summary["clean"] >= 29),
        "target_met_all_clean": bool(len(records) >= 30 and all_summary["clean"] == len(records)),
    }
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=None, help="write control results JSON here")
    ap.add_argument("--n-random", type=int, default=200,
                    help="random cases per task (same as v0 default)")
    ap.add_argument("--seed", type=int, default=20261221,
                    help="same seed as v0 default")
    ap.add_argument("--only-core5", action="store_true",
                    help="only the 50 core-family references")
    ap.add_argument("--only-task", type=int, action="append", default=None,
                    help="restrict to a task id (repeatable)")
    ap.add_argument("--no-gcc15", action="store_true", help="skip the gcc-15 value build")
    ap.add_argument("--timeout", type=float, default=30.0,
                    help="per-run timeout seconds, same as v0 default")
    ap.add_argument("--keep-tmp", default=None)
    ap.add_argument("--no-harness", action="store_true",
                    help="skip the original prompt harness sanity check")
    args = ap.parse_args(argv)

    tasks = V0.build_all_tasks()
    prompts = V0.load_prompt_specs()
    tids = sorted(REFERENCES)
    if args.only_core5:
        tids = [t for t in tids if t in V0.CORE_TIDS]
    if args.only_task:
        tids = sorted(set(args.only_task))

    missing = [t for t in tids if t not in tasks]
    if missing:
        print("no v0 task for", missing, file=sys.stderr)
        return 2

    modes = V0.discover_modes(include_gcc15=not args.no_gcc15)
    if not modes:
        print("no C compiler found", file=sys.stderr)
        return 2
    value_modes = [m for m in modes if not m.sanitizer]
    if not value_modes:
        print("no value compiler mode available", file=sys.stderr)
        return 2

    t0 = time.time()
    tmp_root = Path(args.keep_tmp) if args.keep_tmp else Path(tempfile.mkdtemp(prefix="somafuzz_control_"))
    tmp_root.mkdir(parents=True, exist_ok=True)

    records: List[dict] = []
    harness_mode = value_modes[0]
    for tid in tids:
        task = tasks[tid]
        code = REFERENCES[tid]
        rng = random.Random(args.seed * 1000003 + tid)
        cases = task.gen(rng, args.n_random)
        cases_text = V0.cases_to_text(cases)
        accepted = {"task_id": tid, "family": task.family, "origin": "reference",
                    "source": "control.independent_c_reference", "text": code}
        rec = V0.audit_candidate(task, accepted, cases, cases_text, modes, tmp_root,
                                 timeout_s=args.timeout)
        rec["reference_sha256"] = hashlib.sha256(code.encode()).hexdigest()
        rec["reference_lines"] = len(code.strip().splitlines())

        pr = prompts.get(tid, {})
        harness = (pr.get("harness") or "").strip()
        if harness and not args.no_harness:
            hdir = tmp_root / ("harness_%d" % tid)
            rec["original_harness"] = run_original_harness(code, harness, harness_mode,
                                                           hdir, timeout_s=args.timeout)
            errata = HARNESS_ERRATA.get(tid)
            if errata and errata["old"] in harness:
                corrected = harness.replace(errata["old"], errata["new"])
                cdir = tmp_root / ("harness_%d_corrected" % tid)
                ch = run_original_harness(code, corrected, harness_mode, cdir,
                                           timeout_s=args.timeout)
                ch["errata"] = errata
                rec["original_harness_corrected"] = ch
            else:
                rec["original_harness_corrected"] = None
        else:
            rec["original_harness"] = None
            rec["original_harness_corrected"] = None
        rec["prompt_sha256"] = hashlib.sha256((pr.get("prompt") or "").encode()).hexdigest()
        records.append(rec)
        print("T%-3d %-14s %-28s %-16s fails=%d harness=%s" % (
            tid, task.family, task.name, rec["verdict"], rec["value_fail_count"],
            ("PASS" if (rec.get("original_harness") or {}).get("pass") else
             ("FAIL" if rec.get("original_harness") else "n/a"))))

    summary = summarize(records)
    out = {
        "schema": "soma.somafuzz.control.v0/1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "kind": "false-rejection control: independent C reference implementations",
        "v0_script": str(V0_PATH),
        "v0_script_sha256": sha256_file(V0_PATH),
        "control_script_sha256": sha256_file(Path(__file__).resolve()),
        "command": " ".join(["python3"] + sys.argv),
        "seed": args.seed,
        "n_random_per_task": args.n_random,
        "timeout_s": args.timeout,
        "toolchain": {m.name: {"cc": m.cc, "version": _cversion(m.cc), "flags": m.flags}
                      for m in modes},
        "scope": {
            "n_references": len(tids),
            "task_ids": tids,
            "core5_task_ids": sorted(t for t in tids if t in V0.CORE_TIDS),
            "extra_c_task_ids": sorted(t for t in tids if t in V0.EXTRA_C_TIDS),
            "n_core5": sum(1 for t in tids if t in V0.CORE_TIDS),
            "n_extra": sum(1 for t in tids if t in V0.EXTRA_C_TIDS),
            "total_v0_oracles": len(tasks),
        },
        "counts": summary,
        "harness_errata": HARNESS_ERRATA,
        "candidates": records,
    }
    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
        print("wrote", args.out)

    a = summary["all"]
    print()
    print("Summary: references=%d CLEAN=%d VALUE_WRONG=%d SANITIZER_ONLY=%d TIMEOUT=%d "
          "COMPILE_FAIL=%d CRASH_OR_INCOMPLETE=%d" % (
              a["audited"], a["clean"], a["value_wrong"], a["sanitizer_only"],
              a["timeout"], a["compile_fail"], a["crash_or_incomplete"]))
    print("core5: references=%d CLEAN=%d ; extra: references=%d CLEAN=%d" % (
        summary["core5"]["audited"], summary["core5"]["clean"],
        summary["extra_c_alt_families"]["audited"], summary["extra_c_alt_families"]["clean"]))
    print("original harness: %d/%d PASS" % (summary["original_harness"]["pass"],
                                             summary["original_harness"]["checked"]))
    print("errata-corrected harness: %d/%d PASS" % (
        summary["original_harness_corrected"]["pass"],
        summary["original_harness_corrected"]["checked"]))
    print("target >=29/30 CLEAN: %s" % summary["target_met"])
    print("elapsed %.1fs" % (time.time() - t0))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

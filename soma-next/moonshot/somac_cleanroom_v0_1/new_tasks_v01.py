"""Five replacement tasks for SomaCleanroom v0.1 (new problem identities)."""

from __future__ import annotations

import hashlib
import json


def sha_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def new_task(task_id, title, signature, prompt, reference, oracle_a, oracle_b,
             oracle_strategy, boundary_vectors, property_family, oracle_limits=""):
    task = {
        "id": task_id,
        "title": title,
        "signature": signature,
        "prompt": prompt.strip() + "\n",
        "reference_entry": task_id,
        "oracle_a_entry": task_id + "_oa",
        "oracle_b_entry": task_id + "_ob",
        "reference_solution": reference.strip() + "\n",
        "oracle_a": oracle_a.strip() + "\n",
        "oracle_b": oracle_b.strip() + "\n",
        "oracle_strategy": oracle_strategy,
        "oracle_limits": oracle_limits or "Both oracles cover the full stated precondition domain.",
        "boundary_vectors": boundary_vectors,
        "property_family": property_family,
    }
    task["hashes"] = {
        "prompt_sha256": sha_text(task["prompt"]),
        "reference_solution_sha256": sha_text(task["reference_solution"]),
        "oracle_a_sha256": sha_text(task["oracle_a"]),
        "oracle_b_sha256": sha_text(task["oracle_b"]),
    }
    return task


NEW_TASKS = []

NEW_TASKS.append(new_task(
    "scr_histogram_max_rectangle",
    "Largest rectangle in a nonnegative histogram",
    "int64_t scr_histogram_max_rectangle(const int32_t *heights, size_t n)",
    """
Write a C99 function named `scr_histogram_max_rectangle` with exactly this
signature:

    int64_t scr_histogram_max_rectangle(const int32_t *heights, size_t n);

Preconditions: `0 <= n <= 512`; when `n > 0`, `heights` points to `n`
nonnegative signed 32-bit bar heights, each in `[0, 100000]`. A candidate
rectangle chooses a nonempty contiguous range of bars and has width equal to
the number of bars in that range, times the minimum height in that range.
Return the largest such area as a signed 64-bit integer, or `0` if `n == 0`.
Do not modify the input. The width-times-height calculation must not overflow
`int64_t` under the stated bound.
""",
    r'''
#include <stddef.h>
#include <stdint.h>

int64_t scr_histogram_max_rectangle(const int32_t *heights, size_t n) {
    size_t stack[513];
    size_t top = 0U;
    int64_t best = 0;
    size_t i;
    for (i = 0U; i <= n; ++i) {
        int64_t current = i < n ? (int64_t)heights[i] : 0;
        while (top > 0U && (int64_t)heights[stack[top - 1U]] >= current) {
            int64_t height = (int64_t)heights[stack[--top]];
            size_t left = top > 0U ? stack[top - 1U] + 1U : 0U;
            int64_t area = height * (int64_t)(i - left);
            if (area > best) {
                best = area;
            }
        }
        stack[top++] = i;
    }
    return best;
}
''',
    r'''
#include <stddef.h>
#include <stdint.h>

int64_t scr_histogram_max_rectangle_oa(const int32_t *heights, size_t n) {
    int64_t best = 0;
    size_t left;
    for (left = 0U; left < n; ++left) {
        int64_t minimum = (int64_t)heights[left];
        size_t right;
        for (right = left; right < n; ++right) {
            int64_t area;
            if ((int64_t)heights[right] < minimum) {
                minimum = (int64_t)heights[right];
            }
            area = minimum * (int64_t)(right - left + 1U);
            if (area > best) {
                best = area;
            }
        }
    }
    return best;
}
''',
    r'''
#include <stddef.h>
#include <stdint.h>

static int64_t scr_histogram_max_rectangle_ob_rec(const int32_t *heights,
                                                   size_t lo, size_t hi) {
    size_t minimum_at;
    size_t i;
    int64_t best;
    int64_t left;
    int64_t right;
    if (lo >= hi) {
        return 0;
    }
    minimum_at = lo;
    for (i = lo + 1U; i < hi; ++i) {
        if (heights[i] < heights[minimum_at]) {
            minimum_at = i;
        }
    }
    best = (int64_t)heights[minimum_at] * (int64_t)(hi - lo);
    left = scr_histogram_max_rectangle_ob_rec(heights, lo, minimum_at);
    right = scr_histogram_max_rectangle_ob_rec(heights, minimum_at + 1U, hi);
    if (left > best) {
        best = left;
    }
    if (right > best) {
        best = right;
    }
    return best;
}

int64_t scr_histogram_max_rectangle_ob(const int32_t *heights, size_t n) {
    return scr_histogram_max_rectangle_ob_rec(heights, 0U, n);
}
''',
    "Reference uses a monotonic stack with a zero-height sentinel. Oracle A "
    "checks every interval and tracks its running minimum. Oracle B recursively "
    "splits at an index of minimum height and considers the full range plus "
    "both sides, an independent divide-and-conquer derivation.",
    [
        {"input": {"heights": []}, "expected": 0},
        {"input": {"heights": [2, 1, 5, 6, 2, 3]}, "expected": 10},
        {"input": {"heights": [1, 2, 3, 4, 5]}, "expected": 9},
        {"input": {"heights": [7]}, "expected": 7},
        {"input": {"heights": [0, 0]}, "expected": 0},
        {"input": {"heights": [5, 5, 5]}, "expected": 15},
    ],
    "For 200 seeded samples use n=0..30 and heights in 0..20; compare all "
    "three implementations to Python's independent interval-minimum area scan. "
    "Add n=512 all-maximum, monotone and all-zero boundaries.",
))

NEW_TASKS.append(new_task(
    "scr_count_bits_upto",
    "Total set bits in all integers from zero through n",
    "uint64_t scr_count_bits_upto(uint32_t n)",
    """
Write a C99 function named `scr_count_bits_upto` with exactly this signature:

    uint64_t scr_count_bits_upto(uint32_t n);

The full stated input domain is every `uint32_t n`. Return the total number of
set bits in the unsigned binary representations of all integers from `0`
through `n`, inclusive: `sum_{x=0}^{n} popcount(x)`. The result fits in
`uint64_t`; for example, `n = 3` yields `4` (popcounts 0, 1, 1, 2). Return
`0` for `n == 0`. Use only C99 integer arithmetic; no floating point.
""",
    r'''
#include <stdint.h>

uint64_t scr_count_bits_upto(uint32_t n) {
    uint64_t total = 0U;
    uint64_t count = (uint64_t)n + 1U;
    uint64_t half = 1U;
    unsigned bit;
    for (bit = 0U; bit < 32U; ++bit) {
        uint64_t cycle = half << 1;
        uint64_t remainder;
        total += (count / cycle) * half;
        remainder = count % cycle;
        if (remainder > half) {
            total += remainder - half;
        }
        half <<= 1;
    }
    return total;
}
''',
    r'''
#include <stdint.h>

uint64_t scr_count_bits_upto_oa(uint32_t n) {
    uint64_t remaining = (uint64_t)n;
    uint64_t total = 0U;
    while (remaining > 0U) {
        uint64_t power = 1U;
        uint64_t exponent = 0U;
        while (power <= remaining / 2U) {
            power *= 2U;
            ++exponent;
        }
        total += exponent * (power / 2U) + (remaining - power + 1U);
        remaining -= power;
    }
    return total;
}
''',
    r'''
#include <stdint.h>

uint64_t scr_count_bits_upto_ob(uint32_t n) {
    uint64_t total = 0U;
    uint32_t x = 0U;
    for (;;) {
        uint32_t y = x;
        while (y != 0U) {
            total += (uint64_t)(y & 1U);
            y >>= 1;
        }
        if (x == n) {
            break;
        }
        ++x;
    }
    return total;
}
''',
    "Reference counts one bit position at a time using the 0/1 cycle formula. "
    "Oracle A decreases n by the highest power of two (found by a loop) and "
    "adds the leading-bit block plus the remainder. Oracle B adds popcounts by "
    "brute force as an independent limited-domain oracle.",
    [
        {"input": {"n": 0}, "expected": 0},
        {"input": {"n": 1}, "expected": 1},
        {"input": {"n": 2}, "expected": 2},
        {"input": {"n": 3}, "expected": 4},
        {"input": {"n": 7}, "expected": 12},
        {"input": {"n": 10}, "expected": 17},
        {"input": {"n": 255}, "expected": 1024},
        {"input": {"n": 1000}, "expected": 4938},
        {"input": {"n": 4294967295}, "expected": 68719476736},
    ],
    "For 250 seeded samples use the full uint32 range, with every fifth n at "
    "most 200000 so oracle B is exercised; compare reference and both oracles "
    "with Python's independent 32-bit cycle count. Add power-of-two minus-one "
    "and uint32 maximum boundaries.",
    "Oracle B is brute-force popcount accumulation and is invoked only for "
    "n <= 200000; reference, oracle A and Python cover the full uint32 domain.",
))

NEW_TASKS.append(new_task(
    "scr_zero_matrix",
    "Zero every row and column containing an original matrix zero",
    "void scr_zero_matrix(int32_t *m, size_t rows, size_t cols)",
    """
Write a C99 function named `scr_zero_matrix` with exactly this signature:

    void scr_zero_matrix(int32_t *m, size_t rows, size_t cols);

Preconditions: `0 <= rows <= 64` and `0 <= cols <= 64`; if `rows * cols > 0`,
`m` points to `rows * cols` signed 32-bit entries in row-major order. If
either dimension is zero, return without dereferencing `m`.

For every cell whose value in the original matrix is zero, after the call all
entries in that cell's entire row and all entries in that cell's entire column
must be zero. The decision is based on the original matrix: zeroing caused by
one cell must not recursively mark additional rows or columns that contained
no original zero. Entries in no such row and no such column retain their
original values. Modify `m` in place and return nothing.
""",
    r'''
#include <stddef.h>
#include <stdint.h>

void scr_zero_matrix(int32_t *m, size_t rows, size_t cols) {
    unsigned char zero_rows[64];
    unsigned char zero_cols[64];
    size_t r;
    size_t c;
    if (rows == 0U || cols == 0U) {
        return;
    }
    for (r = 0U; r < rows; ++r) {
        zero_rows[r] = 0U;
    }
    for (c = 0U; c < cols; ++c) {
        zero_cols[c] = 0U;
    }
    for (r = 0U; r < rows; ++r) {
        for (c = 0U; c < cols; ++c) {
            if (m[r * cols + c] == 0) {
                zero_rows[r] = 1U;
                zero_cols[c] = 1U;
            }
        }
    }
    for (r = 0U; r < rows; ++r) {
        for (c = 0U; c < cols; ++c) {
            if (zero_rows[r] || zero_cols[c]) {
                m[r * cols + c] = 0;
            }
        }
    }
}
''',
    r'''
#include <stddef.h>
#include <stdint.h>

void scr_zero_matrix_oa(int32_t *m, size_t rows, size_t cols) {
    int32_t original[64][64];
    size_t r;
    size_t c;
    if (rows == 0U || cols == 0U) {
        return;
    }
    for (r = 0U; r < rows; ++r) {
        for (c = 0U; c < cols; ++c) {
            original[r][c] = m[r * cols + c];
        }
    }
    for (r = 0U; r < rows; ++r) {
        for (c = 0U; c < cols; ++c) {
            if (original[r][c] == 0) {
                size_t j;
                size_t i;
                for (j = 0U; j < cols; ++j) {
                    m[r * cols + j] = 0;
                }
                for (i = 0U; i < rows; ++i) {
                    m[i * cols + c] = 0;
                }
            }
        }
    }
}
''',
    r'''
#include <stddef.h>
#include <stdint.h>

void scr_zero_matrix_ob(int32_t *m, size_t rows, size_t cols) {
    size_t zero_row[4096];
    size_t zero_col[4096];
    size_t zero_count = 0U;
    size_t r;
    size_t c;
    size_t k;
    if (rows == 0U || cols == 0U) {
        return;
    }
    for (r = 0U; r < rows; ++r) {
        for (c = 0U; c < cols; ++c) {
            if (m[r * cols + c] == 0) {
                zero_row[zero_count] = r;
                zero_col[zero_count] = c;
                ++zero_count;
            }
        }
    }
    for (k = 0U; k < zero_count; ++k) {
        size_t j;
        size_t i;
        for (j = 0U; j < cols; ++j) {
            m[zero_row[k] * cols + j] = 0;
        }
        for (i = 0U; i < rows; ++i) {
            m[i * cols + zero_col[k]] = 0;
        }
    }
}
''',
    "Reference records boolean row and column flags from the original matrix "
    "and applies them. Oracle A snapshots the original matrix, then zeros each "
    "row and column for every original zero in the snapshot. Oracle B first "
    "records every zero coordinate, then paints those rows and columns. The "
    "three use different state and traversal strategies.",
    [
        {"input": {"rows": 3, "cols": 3,
                   "matrix": [[1, 1, 1], [1, 0, 1], [1, 1, 1]]},
         "expected": [[1, 0, 1], [0, 0, 0], [1, 0, 1]]},
        {"input": {"rows": 2, "cols": 3,
                   "matrix": [[0, 1, 2], [3, 4, 5]]},
         "expected": [[0, 0, 0], [0, 4, 5]]},
        {"input": {"rows": 2, "cols": 2,
                   "matrix": [[1, 2], [3, 4]]},
         "expected": [[1, 2], [3, 4]]},
        {"input": {"rows": 2, "cols": 2,
                   "matrix": [[0, 1], [2, 3]]},
         "expected": [[0, 0], [0, 3]]},
        {"input": {"rows": 2, "cols": 2,
                   "matrix": [[1, 0], [0, 1]]},
         "expected": [[0, 0], [0, 0]]},
        {"input": {"rows": 0, "cols": 3, "matrix": []}, "expected": []},
    ],
    "For 200 seeded samples use rows, cols in 0..8 and values from "
    "{-2,-1,0,0,1,2}; compare each implementation on a fresh copy with Python's "
    "flag-based expected matrix. Include 64x64, empty-dimension, all-zero, "
    "no-zero and cascading-zero boundaries.",
))

NEW_TASKS.append(new_task(
    "scr_min_swaps_perm",
    "Minimum arbitrary swaps to sort a permutation",
    "size_t scr_min_swaps_perm(const int32_t *a, size_t n)",
    """
Write a C99 function named `scr_min_swaps_perm` with exactly this signature:

    size_t scr_min_swaps_perm(const int32_t *a, size_t n);

Preconditions: `0 <= n <= 128`; when `n > 0`, `a` points to a permutation of
the integers `0, 1, ..., n - 1` (every value appears exactly once). A swap
exchanges the values at any two distinct positions. Return the minimum number
of such swaps needed to transform `a` into the nondecreasing array
`[0, 1, ..., n - 1]`. Return `0` for `n == 0` without dereferencing `a`. Do
not modify the input array.
""",
    r'''
#include <stddef.h>
#include <stdint.h>

size_t scr_min_swaps_perm(const int32_t *a, size_t n) {
    unsigned char seen[128];
    size_t i;
    size_t cycles = 0U;
    if (n == 0U) {
        return 0U;
    }
    for (i = 0U; i < n; ++i) {
        seen[i] = 0U;
    }
    for (i = 0U; i < n; ++i) {
        if (!seen[i]) {
            size_t current = i;
            ++cycles;
            while (!seen[current]) {
                seen[current] = 1U;
                current = (size_t)a[current];
            }
        }
    }
    return n - cycles;
}
''',
    r'''
#include <stddef.h>
#include <stdint.h>

size_t scr_min_swaps_perm_oa(const int32_t *a, size_t n) {
    int32_t work[128];
    size_t position[128];
    size_t swaps = 0U;
    size_t i;
    if (n == 0U) {
        return 0U;
    }
    for (i = 0U; i < n; ++i) {
        work[i] = a[i];
        position[(size_t)a[i]] = i;
    }
    for (i = 0U; i < n; ++i) {
        if (work[i] != (int32_t)i) {
            size_t j = position[i];
            int32_t displaced = work[i];
            work[i] = (int32_t)i;
            work[j] = displaced;
            position[i] = i;
            position[(size_t)displaced] = j;
            ++swaps;
        }
    }
    return swaps;
}
''',
    r'''
#include <stddef.h>
#include <stdint.h>

static size_t scr_min_swaps_perm_ob_find(size_t *parent, size_t x) {
    while (parent[x] != x) {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    return x;
}

size_t scr_min_swaps_perm_ob(const int32_t *a, size_t n) {
    size_t parent[128];
    size_t merges = 0U;
    size_t i;
    if (n == 0U) {
        return 0U;
    }
    for (i = 0U; i < n; ++i) {
        parent[i] = i;
    }
    for (i = 0U; i < n; ++i) {
        size_t x = scr_min_swaps_perm_ob_find(parent, i);
        size_t y = scr_min_swaps_perm_ob_find(parent, (size_t)a[i]);
        if (x != y) {
            parent[y] = x;
            ++merges;
        }
    }
    return merges;
}
''',
    "Reference traces permutation cycles and returns n minus the number of "
    "cycles. Oracle A copies the permutation and simulates placing each value "
    "with a position array. Oracle B uses DSU over index-to-value edges: the "
    "number of successful unions equals the minimum swap count.",
    [
        {"input": {"a": []}, "expected": 0},
        {"input": {"a": [0]}, "expected": 0},
        {"input": {"a": [1, 0]}, "expected": 1},
        {"input": {"a": [2, 0, 1]}, "expected": 2},
        {"input": {"a": [2, 1, 0]}, "expected": 1},
        {"input": {"a": [1, 2, 0, 3]}, "expected": 2},
        {"input": {"a": [1, 0, 3, 2]}, "expected": 2},
    ],
    "For 200 seeded samples use n=0..30 and shuffled permutations of the exact "
    "required domain; compare all three C implementations and Python's "
    "cycle-count expected value. Add sorted, reverse and 128-element random "
    "boundary permutations.",
))

NEW_TASKS.append(new_task(
    "scr_max_product_subarray",
    "Maximum nonempty contiguous subarray product with bounded factors",
    "int64_t scr_max_product_subarray(const int32_t *a, size_t n)",
    """
Write a C99 function named `scr_max_product_subarray` with exactly this
signature:

    int64_t scr_max_product_subarray(const int32_t *a, size_t n);

Preconditions: `1 <= n <= 20`, `a` points to `n` signed integers, and every
`a[i]` lies in `[-7, 7]`. Return the maximum product of all nonempty contiguous
subarrays of `a`. The factors are bounded so every such product, and every
intermediate product in a correct implementation, fits in signed 64-bit
arithmetic (the largest absolute product is `7^20`, below `INT64_MAX`). Do not
modify the input. A single element is a valid subarray; zero-valued subarrays
have product zero.
""",
    r'''
#include <stddef.h>
#include <stdint.h>

int64_t scr_max_product_subarray(const int32_t *a, size_t n) {
    int64_t high = (int64_t)a[0];
    int64_t low = (int64_t)a[0];
    int64_t best = (int64_t)a[0];
    size_t i;
    for (i = 1U; i < n; ++i) {
        int64_t x = (int64_t)a[i];
        int64_t p1 = high * x;
        int64_t p2 = low * x;
        int64_t new_high = x;
        int64_t new_low = x;
        if (p1 > new_high) {
            new_high = p1;
        }
        if (p2 > new_high) {
            new_high = p2;
        }
        if (p1 < new_low) {
            new_low = p1;
        }
        if (p2 < new_low) {
            new_low = p2;
        }
        high = new_high;
        low = new_low;
        if (high > best) {
            best = high;
        }
    }
    return best;
}
''',
    r'''
#include <stddef.h>
#include <stdint.h>

int64_t scr_max_product_subarray_oa(const int32_t *a, size_t n) {
    int64_t best = (int64_t)a[0];
    size_t left;
    for (left = 0U; left < n; ++left) {
        int64_t product = 1;
        size_t right;
        for (right = left; right < n; ++right) {
            product *= (int64_t)a[right];
            if (product > best) {
                best = product;
            }
        }
    }
    return best;
}
''',
    r'''
#include <stddef.h>
#include <stdint.h>

static int64_t scr_max_product_subarray_ob_cross(const int32_t *a, size_t lo,
                                                 size_t mid, size_t hi) {
    int64_t left_min = 0;
    int64_t left_max = 0;
    int64_t right_min = 0;
    int64_t right_max = 0;
    int64_t product = 1;
    int first = 1;
    size_t i;
    int64_t best;
    int64_t candidate;
    i = mid;
    while (i > lo) {
        --i;
        product *= (int64_t)a[i];
        if (first) {
            left_min = product;
            left_max = product;
            first = 0;
        } else {
            if (product < left_min) {
                left_min = product;
            }
            if (product > left_max) {
                left_max = product;
            }
        }
    }
    product = 1;
    first = 1;
    for (i = mid; i < hi; ++i) {
        product *= (int64_t)a[i];
        if (first) {
            right_min = product;
            right_max = product;
            first = 0;
        } else {
            if (product < right_min) {
                right_min = product;
            }
            if (product > right_max) {
                right_max = product;
            }
        }
    }
    best = left_max * right_max;
    candidate = left_max * right_min;
    if (candidate > best) {
        best = candidate;
    }
    candidate = left_min * right_max;
    if (candidate > best) {
        best = candidate;
    }
    candidate = left_min * right_min;
    if (candidate > best) {
        best = candidate;
    }
    return best;
}

static int64_t scr_max_product_subarray_ob_rec(const int32_t *a, size_t lo,
                                               size_t hi) {
    size_t mid;
    int64_t left;
    int64_t right;
    int64_t cross;
    int64_t best;
    if (hi - lo == 1U) {
        return (int64_t)a[lo];
    }
    mid = lo + (hi - lo) / 2U;
    left = scr_max_product_subarray_ob_rec(a, lo, mid);
    right = scr_max_product_subarray_ob_rec(a, mid, hi);
    cross = scr_max_product_subarray_ob_cross(a, lo, mid, hi);
    best = left > right ? left : right;
    if (cross > best) {
        best = cross;
    }
    return best;
}

int64_t scr_max_product_subarray_ob(const int32_t *a, size_t n) {
    return scr_max_product_subarray_ob_rec(a, 0U, n);
}
''',
    "Reference maintains the maximum and minimum product of a subarray ending "
    "at the previous position (Kadane-style). Oracle A enumerates every "
    "contiguous subarray and multiplies directly. Oracle B divides at mid, "
    "recurses on both halves, and combines min/max suffix products on the left "
    "with prefix products on the right.",
    [
        {"input": {"a": [2, 3, -2, 4]}, "expected": 6},
        {"input": {"a": [-2, 0, -1]}, "expected": 0},
        {"input": {"a": [-2, 3, -4]}, "expected": 24},
        {"input": {"a": [0, -2, 0]}, "expected": 0},
        {"input": {"a": [-2]}, "expected": -2},
        {"input": {"a": [1, -2, -3, 4]}, "expected": 24},
        {"input": {"a": [7] * 20}, "expected": 79792266297612001},
    ],
    "For 200 seeded samples use n=1..20 and values from -7..7, including many "
    "zeros and negatives; compare all three C implementations to Python's "
    "exhaustive subarray-product oracle. Add all-positive 7^20, all-zero, "
    "single-element and alternating-sign boundary arrays.",
))

#!/usr/bin/env python3
"""Build the frozen SomaCleanroom v0 task JSON from clean-room authoring text.

This file is part of the seed provenance.  It does not score any candidate and
does not read any Soma task bank, generator, result, or prior benchmark.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
CREATED_UTC = "2026-12-21T12:55:52Z"
AUTHORING_NONCE_HEX = "5b49ee0d255e62771e9e9ae3b3b468a1"
TEST_RNG_SEED_HEX = "25d1c77e6e66141ac864b012cfc89dd4"


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def task(
    task_id: str,
    title: str,
    signature: str,
    prompt: str,
    reference: str,
    oracle_a: str,
    oracle_b: str,
    oracle_strategy: str,
    boundary_vectors: list[dict],
    property_family: str,
    extra_oracle_limits: str = "",
) -> dict:
    record = {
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
        "oracle_limits": extra_oracle_limits
        or "Both oracles cover the full stated precondition domain.",
        "boundary_vectors": boundary_vectors,
        "property_family": property_family,
    }
    record["hashes"] = {
        "prompt_sha256": sha256_text(record["prompt"]),
        "reference_solution_sha256": sha256_text(record["reference_solution"]),
        "oracle_a_sha256": sha256_text(record["oracle_a"]),
        "oracle_b_sha256": sha256_text(record["oracle_b"]),
    }
    return record


TASKS = []

# ---------------------------------------------------------------------------
# 01 — signed floor-modulus
# ---------------------------------------------------------------------------
ref = r'''
#include <stdint.h>

int32_t scr_floor_mod_i32(int64_t value, int32_t modulus) {
    int64_t r = value % (int64_t)modulus;
    if (r < 0) {
        r += (int64_t)modulus;
    }
    return (int32_t)r;
}
'''
oa = r'''
#include <stdint.h>

int32_t scr_floor_mod_i32_oa(int64_t value, int32_t modulus) {
    int64_t m = (int64_t)modulus;
    return (int32_t)(((value % m) + m) % m);
}
'''
ob = r'''
#include <stdint.h>

int32_t scr_floor_mod_i32_ob(int64_t value, int32_t modulus) {
    uint64_t m;
    uint64_t magnitude;
    if (value >= 0) {
        return (int32_t)((uint64_t)value % (uint64_t)modulus);
    }
    m = (uint64_t)modulus;
    magnitude = (uint64_t)(-(value + 1));
    return (int32_t)(m - 1U - (magnitude % m));
}
'''
TASKS.append(task(
    "scr_floor_mod_i32",
    "Signed floor-modulus in canonical range",
    "int32_t scr_floor_mod_i32(int64_t value, int32_t modulus)",
    """
Write a C99 function named `scr_floor_mod_i32` with exactly this signature:

    int32_t scr_floor_mod_i32(int64_t value, int32_t modulus);

Precondition: `modulus > 0`. For every `int64_t value`, including `INT64_MIN`,
return the unique `r` with `0 <= r < modulus` such that `value - r` is an
integer multiple of `modulus`. The result is the nonnegative floor-modulus
(for example, `-1` modulo `7` is `6`, not `-1`). Do not use floating point.
Use well-defined C99 integer arithmetic only. Include every header you need.
""",
    ref,
    oa,
    ob,
    "Reference uses the C99 truncated remainder followed by one correction. "
    "Oracle A uses the branch-free double-modulus identity; oracle B uses a "
    "sign-magnitude identity that never negates INT64_MIN.",
    [
        {"input": {"value": 0, "modulus": 1}, "expected": 0},
        {"input": {"value": -1, "modulus": 7}, "expected": 6},
        {"input": {"value": -7, "modulus": 7}, "expected": 0},
        {"input": {"value": -9223372036854775808, "modulus": 3}, "expected": 1},
        {"input": {"value": 9223372036854775807, "modulus": 2147483647}, "expected": 1},
    ],
    "For 250 seeded samples, mix all-int32-range and modulus-sized signed "
    "values across moduli 1, 2, 3, 7, 2^31-2 and 2^31-1; compare reference "
    "and both oracles to Python's nonnegative remainder.",
))

# ---------------------------------------------------------------------------
# 02 — digit sum in a variable base
# ---------------------------------------------------------------------------
ref = r'''
#include <stdint.h>

uint64_t scr_digit_sum_base(uint64_t n, uint32_t base) {
    uint64_t sum = 0;
    do {
        sum += n % (uint64_t)base;
        n /= (uint64_t)base;
    } while (n != 0U);
    return sum;
}
'''
oa = r'''
#include <stdint.h>

uint64_t scr_digit_sum_base_oa(uint64_t n, uint32_t base) {
    uint64_t sum = 0;
    uint64_t place = 1;
    while (place <= n / (uint64_t)base) {
        place *= (uint64_t)base;
    }
    for (;;) {
        sum += n / place;
        n %= place;
        if (place == 1) {
            break;
        }
        place /= (uint64_t)base;
    }
    return sum;
}
'''
ob = r'''
#include <stdint.h>

static uint64_t scr_digit_sum_base_ob_rec(uint64_t n, uint64_t base) {
    if (n == 0U) {
        return 0U;
    }
    return n % base + scr_digit_sum_base_ob_rec(n / base, base);
}

uint64_t scr_digit_sum_base_ob(uint64_t n, uint32_t base) {
    return scr_digit_sum_base_ob_rec(n, (uint64_t)base);
}
'''
TASKS.append(task(
    "scr_digit_sum_base",
    "Sum of base-b digits",
    "uint64_t scr_digit_sum_base(uint64_t n, uint32_t base)",
    """
Write a C99 function named `scr_digit_sum_base` with exactly this signature:

    uint64_t scr_digit_sum_base(uint64_t n, uint32_t base);

Precondition: `2 <= base <= 36`. Write `n` in base `base` without leading
zeros and return the arithmetic sum of its digits. The representation of zero
is the single digit `0`, so the result for `n == 0` is `0`. Digits are values
in `[0, base-1]`, not ASCII characters. Use only integer arithmetic and C99
headers.
""",
    ref,
    oa,
    ob,
    "Reference divides repeatedly; oracle A locates the largest power of the "
    "base and extracts digits by place value; oracle B is a recursive digit "
    "recurrence.",
    [
        {"input": {"n": 0, "base": 2}, "expected": 0},
        {"input": {"n": 12345, "base": 10}, "expected": 15},
        {"input": {"n": 18446744073709551615, "base": 2}, "expected": 64},
        {"input": {"n": 255, "base": 16}, "expected": 30},
    ],
    "For 250 seeded samples, use bases 2..36 and n drawn from full uint64 "
    "range plus powers-of-base boundaries; compare all three functions to an "
    "independent Python digit loop.",
))

# ---------------------------------------------------------------------------
# 03 — prime counting
# ---------------------------------------------------------------------------
ref = r'''
#include <stdint.h>

uint32_t scr_count_primes_leq(uint32_t n) {
    unsigned char composite[200001];
    uint32_t i;
    uint32_t count = 0;
    if (n < 2U) {
        return 0U;
    }
    for (i = 0U; i <= n; ++i) {
        composite[i] = 0U;
    }
    for (i = 2U; i <= n / i; ++i) {
        if (!composite[i]) {
            uint32_t j;
            for (j = i * i; j <= n; j += i) {
                composite[j] = 1U;
            }
        }
    }
    for (i = 2U; i <= n; ++i) {
        if (!composite[i]) {
            ++count;
        }
    }
    return count;
}
'''
oa = r'''
#include <stdint.h>

uint32_t scr_count_primes_leq_oa(uint32_t n) {
    uint32_t x;
    uint32_t count = 0;
    for (x = 2U; x <= n; ++x) {
        uint32_t d;
        int prime = 1;
        for (d = 2U; d <= x / d; ++d) {
            if (x % d == 0U) {
                prime = 0;
                break;
            }
        }
        count += (uint32_t)prime;
    }
    return count;
}
'''
ob = r'''
#include <stdint.h>

static int scr_count_primes_leq_ob_is_prime(uint32_t x) {
    uint32_t d;
    if (x < 2U) {
        return 0;
    }
    if (x % 2U == 0U) {
        return x == 2U;
    }
    if (x % 3U == 0U) {
        return x == 3U;
    }
    for (d = 5U; d <= x / d; d += 6U) {
        if (x % d == 0U || x % (d + 2U) == 0U) {
            return 0;
        }
    }
    return 1;
}

uint32_t scr_count_primes_leq_ob(uint32_t n) {
    uint32_t x;
    uint32_t count = 0;
    for (x = 2U; x <= n; ++x) {
        count += (uint32_t)scr_count_primes_leq_ob_is_prime(x);
    }
    return count;
}
'''
TASKS.append(task(
    "scr_count_primes_leq",
    "Prime-counting function up to 200000",
    "uint32_t scr_count_primes_leq(uint32_t n)",
    """
Write a C99 function named `scr_count_primes_leq` with exactly this signature:

    uint32_t scr_count_primes_leq(uint32_t n);

Precondition: `0 <= n <= 200000`. Return the number of primes in `[2, n]`.
A prime is an integer greater than 1 with exactly two positive divisors.
In particular, return `0` for `n == 0` and `n == 1`, and return `1` for
`n == 2`. Use only C99.
""",
    ref,
    oa,
    ob,
    "Reference is a sieve of Eratosthenes. Oracle A tries every divisor up to "
    "sqrt(x); oracle B uses the 6k +/- 1 trial-division characterization.",
    [
        {"input": {"n": 0}, "expected": 0},
        {"input": {"n": 1}, "expected": 0},
        {"input": {"n": 2}, "expected": 1},
        {"input": {"n": 100}, "expected": 25},
        {"input": {"n": 100000}, "expected": 9592},
        {"input": {"n": 200000}, "expected": 17984},
    ],
    "Check every n in 0..300 plus 30 seeded n in 0..200000; compare the "
    "sieve reference and both trial-division oracles.",
))

# ---------------------------------------------------------------------------
# 04 — merge closed intervals
# ---------------------------------------------------------------------------
ref = r'''
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

typedef struct scr_merge_ref_item {
    int32_t start;
    int32_t end;
} scr_merge_ref_item;

static int scr_merge_ref_cmp(const void *pa, const void *pb) {
    const scr_merge_ref_item *a = (const scr_merge_ref_item *)pa;
    const scr_merge_ref_item *b = (const scr_merge_ref_item *)pb;
    if (a->start != b->start) {
        return a->start < b->start ? -1 : 1;
    }
    if (a->end != b->end) {
        return a->end < b->end ? -1 : 1;
    }
    return 0;
}

size_t scr_merge_intervals(const int32_t *start, const int32_t *end, size_t n,
                           int32_t *out_start, int32_t *out_end) {
    scr_merge_ref_item items[128];
    size_t i;
    size_t m = 0;
    if (n == 0U) {
        return 0U;
    }
    for (i = 0U; i < n; ++i) {
        items[i].start = start[i];
        items[i].end = end[i];
    }
    qsort(items, n, sizeof(items[0]), scr_merge_ref_cmp);
    for (i = 0U; i < n; ++i) {
        if (m == 0U || items[i].start > items[m - 1U].end) {
            items[m++] = items[i];
        } else if (items[i].end > items[m - 1U].end) {
            items[m - 1U].end = items[i].end;
        }
    }
    for (i = 0U; i < m; ++i) {
        out_start[i] = items[i].start;
        out_end[i] = items[i].end;
    }
    return m;
}
'''
oa = r'''
#include <stddef.h>
#include <stdint.h>

typedef struct scr_merge_oa_item {
    int32_t start;
    int32_t end;
} scr_merge_oa_item;

size_t scr_merge_intervals_oa(const int32_t *start, const int32_t *end, size_t n,
                              int32_t *out_start, int32_t *out_end) {
    scr_merge_oa_item items[128];
    size_t i;
    size_t m = 0;
    if (n == 0U) {
        return 0U;
    }
    for (i = 0U; i < n; ++i) {
        items[i].start = start[i];
        items[i].end = end[i];
    }
    for (i = 1U; i < n; ++i) {
        scr_merge_oa_item key = items[i];
        size_t j = i;
        while (j > 0U &&
               (items[j - 1U].start > key.start ||
                (items[j - 1U].start == key.start &&
                 items[j - 1U].end > key.end))) {
            items[j] = items[j - 1U];
            --j;
        }
        items[j] = key;
    }
    for (i = 0U; i < n; ++i) {
        if (m == 0U || items[i].start > items[m - 1U].end) {
            items[m++] = items[i];
        } else if (items[i].end > items[m - 1U].end) {
            items[m - 1U].end = items[i].end;
        }
    }
    for (i = 0U; i < m; ++i) {
        out_start[i] = items[i].start;
        out_end[i] = items[i].end;
    }
    return m;
}
'''
ob = r'''
#include <stddef.h>
#include <stdint.h>

size_t scr_merge_intervals_ob(const int32_t *start, const int32_t *end, size_t n,
                              int32_t *out_start, int32_t *out_end) {
    unsigned char used[128];
    size_t i;
    size_t step;
    size_t m = 0;
    if (n == 0U) {
        return 0U;
    }
    for (i = 0U; i < n; ++i) {
        used[i] = 0U;
    }
    for (step = 0U; step < n; ++step) {
        size_t best = 128U;
        for (i = 0U; i < n; ++i) {
            if (!used[i] &&
                (best == 128U || start[i] < start[best] ||
                 (start[i] == start[best] && end[i] < end[best]))) {
                best = i;
            }
        }
        used[best] = 1U;
        if (m == 0U || start[best] > out_end[m - 1U]) {
            out_start[m] = start[best];
            out_end[m] = end[best];
            ++m;
        } else if (end[best] > out_end[m - 1U]) {
            out_end[m - 1U] = end[best];
        }
    }
    return m;
}
'''
TASKS.append(task(
    "scr_merge_intervals",
    "Merge closed intervals in place into output arrays",
    "size_t scr_merge_intervals(const int32_t *start, const int32_t *end, size_t n, int32_t *out_start, int32_t *out_end)",
    """
Write a C99 function named `scr_merge_intervals` with exactly this signature:

    size_t scr_merge_intervals(const int32_t *start, const int32_t *end,
                               size_t n, int32_t *out_start, int32_t *out_end);

Preconditions: `n <= 128`; for each `i < n`, `start[i] <= end[i]`; the input
intervals are the closed intervals `[start[i], end[i]]` and may be in any
order. The two output arrays each have room for `n` elements and do not
overlap any input or each other. If `n == 0`, return `0` without dereferencing
any pointer.

Merge two intervals when they overlap or share an endpoint, i.e. when the next
start is at most the current merged end. Write the merged closed intervals to
the output arrays in strictly increasing order of start and return their
count. Keep an interval's endpoints as they are (this is not discretization:
`[1,1]` and `[2,2]` stay separate because 2 is greater than 1).
""",
    ref,
    oa,
    ob,
    "Reference and oracle A sort with qsort and insertion sort respectively, "
    "then sweep once. Oracle B repeatedly selects the least unused interval "
    "and merges directly, using no sort library.",
    [
        {"input": {"intervals": []}, "expected": []},
        {"input": {"intervals": [[1, 3], [2, 6], [8, 10], [15, 18]]},
         "expected": [[1, 6], [8, 10], [15, 18]]},
        {"input": {"intervals": [[5, 6], [1, 2], [2, 4]]},
         "expected": [[1, 4], [5, 6]]},
        {"input": {"intervals": [[1, 1], [2, 2]]}, "expected": [[1, 1], [2, 2]]},
    ],
    "For 200 seeded samples from n=0..20, generate intervals with starts "
    "-30..30 and nonnegative lengths; compare all functions to an interval-"
    "merge oracle written independently in Python. Also check n=0 with null "
    "pointers, duplicates, nesting, touching ends, and n=128.",
))

# ---------------------------------------------------------------------------
# 05 — count subarrays with a target sum
# ---------------------------------------------------------------------------
ref = r'''
#include <stddef.h>
#include <stdint.h>

uint64_t scr_count_subarray_sum(const int32_t *a, size_t n, int64_t target) {
    int64_t seen[513];
    int64_t prefix = 0;
    size_t seen_count = 1U;
    uint64_t answer = 0;
    size_t i;
    if (n == 0U) {
        return 0U;
    }
    seen[0] = 0;
    for (i = 0U; i < n; ++i) {
        int64_t wanted;
        size_t lo;
        size_t hi;
        size_t first;
        size_t insert_at;
        size_t j;
        prefix += (int64_t)a[i];
        wanted = prefix - target;
        lo = 0U;
        hi = seen_count;
        while (lo < hi) {
            size_t mid = lo + (hi - lo) / 2U;
            if (seen[mid] < wanted) {
                lo = mid + 1U;
            } else {
                hi = mid;
            }
        }
        first = lo;
        lo = 0U;
        hi = seen_count;
        while (lo < hi) {
            size_t mid = lo + (hi - lo) / 2U;
            if (seen[mid] <= wanted) {
                lo = mid + 1U;
            } else {
                hi = mid;
            }
        }
        answer += (uint64_t)(lo - first);
        lo = 0U;
        hi = seen_count;
        while (lo < hi) {
            size_t mid = lo + (hi - lo) / 2U;
            if (seen[mid] < prefix) {
                lo = mid + 1U;
            } else {
                hi = mid;
            }
        }
        insert_at = lo;
        for (j = seen_count; j > insert_at; --j) {
            seen[j] = seen[j - 1U];
        }
        seen[insert_at] = prefix;
        ++seen_count;
    }
    return answer;
}
'''
oa = r'''
#include <stddef.h>
#include <stdint.h>

uint64_t scr_count_subarray_sum_oa(const int32_t *a, size_t n, int64_t target) {
    uint64_t answer = 0;
    size_t left;
    for (left = 0U; left < n; ++left) {
        int64_t sum = 0;
        size_t right;
        for (right = left; right < n; ++right) {
            sum += (int64_t)a[right];
            if (sum == target) {
                ++answer;
            }
        }
    }
    return answer;
}
'''
ob = r'''
#include <stddef.h>
#include <stdint.h>

typedef struct scr_count_subarray_sum_map_entry {
    int64_t key;
    uint64_t count;
    unsigned char used;
} scr_count_subarray_sum_map_entry;

static size_t scr_count_subarray_sum_hash(int64_t key) {
    uint64_t z = (uint64_t)key;
    z ^= z >> 33;
    z *= UINT64_C(0xff51afd7ed558ccd);
    z ^= z >> 33;
    return (size_t)z & 1023U;
}

uint64_t scr_count_subarray_sum_ob(const int32_t *a, size_t n, int64_t target) {
    scr_count_subarray_sum_map_entry table[1024];
    int64_t prefix = 0;
    uint64_t answer = 0;
    size_t i;
    size_t slot;
    for (i = 0U; i < 1024U; ++i) {
        table[i].used = 0U;
    }
    prefix = 0;
    slot = scr_count_subarray_sum_hash(prefix);
    while (table[slot].used) {
        slot = (slot + 1U) & 1023U;
    }
    table[slot].used = 1U;
    table[slot].key = prefix;
    table[slot].count = 1U;
    for (i = 0U; i < n; ++i) {
        int64_t wanted;
        prefix += (int64_t)a[i];
        wanted = prefix - target;
        slot = scr_count_subarray_sum_hash(wanted);
        while (table[slot].used && table[slot].key != wanted) {
            slot = (slot + 1U) & 1023U;
        }
        if (table[slot].used) {
            answer += table[slot].count;
        }
        slot = scr_count_subarray_sum_hash(prefix);
        while (table[slot].used && table[slot].key != prefix) {
            slot = (slot + 1U) & 1023U;
        }
        if (!table[slot].used) {
            table[slot].used = 1U;
            table[slot].key = prefix;
            table[slot].count = 0U;
        }
        ++table[slot].count;
    }
    return answer;
}
'''
TASKS.append(task(
    "scr_count_subarray_sum",
    "Count nonempty subarrays with a target sum",
    "uint64_t scr_count_subarray_sum(const int32_t *a, size_t n, int64_t target)",
    """
Write a C99 function named `scr_count_subarray_sum` with exactly this signature:

    uint64_t scr_count_subarray_sum(const int32_t *a, size_t n, int64_t target);

Preconditions: `n <= 512`; `a` is NULL only when `n == 0`; when `n > 0`, `a`
points to `n` signed 32-bit integers. Return the number of nonempty contiguous
subarrays `a[l..r]` whose sum equals `target`. A subarray is identified by its
inclusive endpoints; a one-element subarray counts when that element equals
`target`. The count fits in `uint64_t`. Handle `n == 0` without dereferencing
`a` and return `0`.
""",
    ref,
    oa,
    ob,
    "Reference keeps a sorted list of all previous prefix sums and binary-"
    "searches the equal block for prefix-target. Oracle A is direct O(n^2) "
    "enumeration by start; oracle B is an independent open-addressed hash-"
    "table enumeration of prefix pairs while scanning once.",
    [
        {"input": {"a": [], "target": 0}, "expected": 0},
        {"input": {"a": [1, -1, 1, -1], "target": 0}, "expected": 4},
        {"input": {"a": [0, 0, 0], "target": 0}, "expected": 6},
        {"input": {"a": [3, 4, 5], "target": 9}, "expected": 1},
        {"input": {"a": [1, 2, 3], "target": 99}, "expected": 0},
    ],
    "For 200 seeded samples n=0..35, draw a[i] from -20..20 and target from "
    "-60..60; compare all functions and Python double-prefix enumeration. "
    "Also test n=512 all zeros and all INT32_MAX with a two-element target.",
))

# ---------------------------------------------------------------------------
# 06 — kth smallest order statistic
# ---------------------------------------------------------------------------
ref = r'''
#include <stddef.h>
#include <stdint.h>

static int32_t scr_select_kth_smallest_ref(int32_t *v, long lo, long hi, long k) {
    int32_t pivot = v[lo + (hi - lo) / 2];
    long lt = lo;
    long i = lo;
    long gt = hi;
    while (i <= gt) {
        if (v[i] < pivot) {
            int32_t t = v[i];
            v[i] = v[lt];
            v[lt] = t;
            ++lt;
            ++i;
        } else if (v[i] > pivot) {
            int32_t t = v[i];
            v[i] = v[gt];
            v[gt] = t;
            --gt;
        } else {
            ++i;
        }
    }
    if (k < lt) {
        return scr_select_kth_smallest_ref(v, lo, lt - 1, k);
    }
    if (k <= gt) {
        return pivot;
    }
    return scr_select_kth_smallest_ref(v, gt + 1, hi, k);
}

int32_t scr_select_kth_smallest(const int32_t *a, size_t n, size_t k) {
    int32_t work[256];
    size_t i;
    for (i = 0U; i < n; ++i) {
        work[i] = a[i];
    }
    return scr_select_kth_smallest_ref(work, 0L, (long)n - 1L, (long)k);
}
'''
oa = r'''
#include <stddef.h>
#include <stdint.h>

int32_t scr_select_kth_smallest_oa(const int32_t *a, size_t n, size_t k) {
    int32_t work[256];
    size_t i;
    for (i = 0U; i < n; ++i) {
        work[i] = a[i];
    }
    for (i = 1U; i < n; ++i) {
        int32_t key = work[i];
        size_t j = i;
        while (j > 0U && work[j - 1U] > key) {
            work[j] = work[j - 1U];
            --j;
        }
        work[j] = key;
    }
    return work[k];
}
'''
ob = r'''
#include <stddef.h>
#include <stdint.h>

int32_t scr_select_kth_smallest_ob(const int32_t *a, size_t n, size_t k) {
    size_t i;
    for (i = 0U; i < n; ++i) {
        size_t less = 0U;
        size_t equal = 0U;
        size_t j;
        for (j = 0U; j < n; ++j) {
            if (a[j] < a[i]) {
                ++less;
            } else if (a[j] == a[i]) {
                ++equal;
            }
        }
        if (k >= less && k < less + equal) {
            return a[i];
        }
    }
    return a[0];
}
'''
TASKS.append(task(
    "scr_select_kth_smallest",
    "Zero-based kth smallest with duplicates",
    "int32_t scr_select_kth_smallest(const int32_t *a, size_t n, size_t k)",
    """
Write a C99 function named `scr_select_kth_smallest` with exactly this
signature:

    int32_t scr_select_kth_smallest(const int32_t *a, size_t n, size_t k);

Preconditions: `1 <= n <= 256`, `0 <= k < n`, and `a` points to `n` signed
32-bit integers. Order the values as a multiset (duplicates retain their
positions); return the value at zero-based index `k` in nondecreasing order.
For example, for `a = {5, 1, 3, 3}` the `k = 1` answer is `3`. Do not modify
the input array; using a local copy is allowed. The call must be valid for
every `int32_t` value inside the array.
""",
    ref,
    oa,
    ob,
    "Reference copies the array and uses three-way quickselect. Oracle A "
    "copies and insertion-sorts; oracle B ranks each distinct candidate by "
    "counting smaller and equal values without sorting.",
    [
        {"input": {"a": [5, 1, 3, 3], "k": 1}, "expected": 3},
        {"input": {"a": [1, 2, 3, 4, 5], "k": 0}, "expected": 1},
        {"input": {"a": [1, 2, 3, 4, 5], "k": 4}, "expected": 5},
        {"input": {"a": [7, 7, 7], "k": 2}, "expected": 7},
        {"input": {"a": [-2147483648, 2147483647], "k": 0}, "expected": -2147483648},
    ],
    "For 250 seeded samples use n=1..50 with many duplicated and extreme "
    "values; for each random valid k compare reference and both oracles to "
    "Python's sorted(a)[k]. Add n=256 boundary draws and already-sorted or "
    "reverse-sorted arrays.",
))

# ---------------------------------------------------------------------------
# 07 — longest valid parentheses substring
# ---------------------------------------------------------------------------
ref = r'''
#include <stddef.h>
#include <string.h>

size_t scr_longest_valid_parentheses(const char *s) {
    long stack[4097];
    long top = 0;
    size_t best = 0U;
    size_t i;
    size_t n = strlen(s);
    stack[0] = -1L;
    for (i = 0U; i < n; ++i) {
        if (s[i] == '(') {
            stack[++top] = (long)i;
        } else {
            size_t length;
            if (top > 0L) {
                --top;
            } else {
                stack[0] = (long)i;
            }
            length = i - (size_t)stack[top];
            if (length > best) {
                best = length;
            }
        }
    }
    return best;
}
'''
oa = r'''
#include <stddef.h>
#include <string.h>

size_t scr_longest_valid_parentheses_oa(const char *s) {
    size_t n = strlen(s);
    size_t open = 0U;
    size_t close = 0U;
    size_t best = 0U;
    size_t i;
    for (i = 0U; i < n; ++i) {
        if (s[i] == '(') {
            ++open;
        } else {
            ++close;
        }
        if (open == close) {
            size_t length = 2U * close;
            if (length > best) {
                best = length;
            }
        } else if (close > open) {
            open = 0U;
            close = 0U;
        }
    }
    open = 0U;
    close = 0U;
    for (i = n; i > 0U; --i) {
        if (s[i - 1U] == ')') {
            ++close;
        } else {
            ++open;
        }
        if (open == close) {
            size_t length = 2U * open;
            if (length > best) {
                best = length;
            }
        } else if (open > close) {
            open = 0U;
            close = 0U;
        }
    }
    return best;
}
'''
ob = r'''
#include <stddef.h>
#include <string.h>

size_t scr_longest_valid_parentheses_ob(const char *s) {
    size_t dp[4097];
    size_t n = strlen(s);
    size_t best = 0U;
    size_t i;
    dp[0] = 0U;
    for (i = 1U; i <= n; ++i) {
        dp[i] = 0U;
        if (s[i - 1U] == ')') {
            if (i >= 2U && s[i - 2U] == '(') {
                dp[i] = dp[i - 2U] + 2U;
            } else if (dp[i - 1U] > 0U) {
                size_t inner = dp[i - 1U];
                if (i >= inner + 2U) {
                    size_t k = i - inner - 2U;
                    if (s[k] == '(') {
                        dp[i] = inner + 2U + dp[k];
                    }
                }
            }
            if (dp[i] > best) {
                best = dp[i];
            }
        }
    }
    return best;
}
'''
TASKS.append(task(
    "scr_longest_valid_parentheses",
    "Longest well-formed parentheses substring",
    "size_t scr_longest_valid_parentheses(const char *s)",
    """
Write a C99 function named `scr_longest_valid_parentheses` with exactly this
signature:

    size_t scr_longest_valid_parentheses(const char *s);

Precondition: `s` is a non-NULL NUL-terminated string whose characters are
only `'('` and `')'`, and its length is at most 4096. Return the length of its
longest contiguous substring that is a valid parentheses sequence. A valid
sequence is well-balanced: scanning it never has more closing than opening
parentheses, and the final balance is zero. Return `0` when no nonempty valid
substring exists. Only the pair `(` `)` is involved; other bracket kinds do
not occur.
""",
    ref,
    oa,
    ob,
    "Reference uses the last-unmatched-index stack algorithm. Oracle A uses "
    "the two directional balance-counter sweeps; oracle B uses the standard "
    "longest-valid-parentheses-ending-at-i dynamic recurrence.",
    [
        {"input": {"s": ""}, "expected": 0},
        {"input": {"s": "(()"}, "expected": 2},
        {"input": {"s": ")()())"}, "expected": 4},
        {"input": {"s": "()(())"}, "expected": 6},
        {"input": {"s": "()(()"}, "expected": 2},
    ],
    "For 250 seeded samples of length 0..30 over '(' and ')', compare all "
    "three functions with Python's independent start/end balance scan. Add "
    "all-'(' and all-')' cases and a 4096-character balanced boundary.",
))

# ---------------------------------------------------------------------------
# 08 — next strictly greater element index
# ---------------------------------------------------------------------------
ref = r'''
#include <stddef.h>
#include <stdint.h>

void scr_next_greater_index(const int32_t *a, size_t n, int32_t *out) {
    size_t stack[256];
    size_t top = 0U;
    size_t i;
    for (i = n; i > 0U; --i) {
        size_t index = i - 1U;
        while (top > 0U && a[stack[top - 1U]] <= a[index]) {
            --top;
        }
        out[index] = top > 0U ? (int32_t)stack[top - 1U] : -1;
        stack[top++] = index;
    }
}
'''
oa = r'''
#include <stddef.h>
#include <stdint.h>

void scr_next_greater_index_oa(const int32_t *a, size_t n, int32_t *out) {
    size_t i;
    for (i = 0U; i < n; ++i) {
        size_t j;
        out[i] = -1;
        for (j = i + 1U; j < n; ++j) {
            if (a[j] > a[i]) {
                out[i] = (int32_t)j;
                break;
            }
        }
    }
}
'''
ob = r'''
#include <stddef.h>
#include <stdint.h>

void scr_next_greater_index_ob(const int32_t *a, size_t n, int32_t *out) {
    int32_t stack[256];
    size_t top = 0U;
    size_t i;
    for (i = 0U; i < n; ++i) {
        out[i] = -1;
        while (top > 0U && a[stack[top - 1U]] < a[i]) {
            out[stack[top - 1U]] = (int32_t)i;
            --top;
        }
        stack[top++] = (int32_t)i;
    }
}
'''
TASKS.append(task(
    "scr_next_greater_index",
    "Next strictly greater element to the right",
    "void scr_next_greater_index(const int32_t *a, size_t n, int32_t *out)",
    """
Write a C99 function named `scr_next_greater_index` with exactly this signature:

    void scr_next_greater_index(const int32_t *a, size_t n, int32_t *out);

Preconditions: `n <= 256`; when `n > 0`, `a` points to `n` signed 32-bit
integers and `out` points to a distinct array of `n` signed 32-bit integers.
For every `i`, set `out[i]` to the smallest index `j > i` with
`a[j] > a[i]`, or to `-1` if no such `j` exists. The comparison is strict, so
equal values are skipped. All indices fit in `int32_t`. If `n == 0`, do not
dereference either pointer. Do not modify the input array.
""",
    ref,
    oa,
    ob,
    "Reference scans right-to-left with a decreasing monotonic stack. Oracle "
    "A checks every later index directly; oracle B scans left-to-right and "
    "resolves pending positions with a stack of unresolved smaller indices.",
    [
        {"input": {"a": [2, 1, 3]}, "expected": [2, 2, -1]},
        {"input": {"a": [3, 1, 2]}, "expected": [-1, 2, -1]},
        {"input": {"a": [2, 2, 3]}, "expected": [2, 2, -1]},
        {"input": {"a": [5, 4, 3, 2, 1]}, "expected": [-1, -1, -1, -1, -1]},
    ],
    "For 250 seeded samples use n=0..40 with values -8..8 to exercise ties; "
    "compare all functions to a Python nested-loop oracle. Include empty "
    "null-pointer calls, monotone arrays, duplicates, and n=256 boundaries.",
))

# ---------------------------------------------------------------------------
# 09 — byte-array left rotation
# ---------------------------------------------------------------------------
ref = r'''
#include <stddef.h>

static void scr_rotate_left_bytes_ref_rev(char *s, size_t lo, size_t hi) {
    while (lo + 1U < hi) {
        char t = s[lo];
        s[lo] = s[hi - 1U];
        s[hi - 1U] = t;
        ++lo;
        --hi;
    }
}

void scr_rotate_left_bytes(char *s, size_t n, size_t k) {
    if (n == 0U) {
        return;
    }
    k %= n;
    if (k == 0U) {
        return;
    }
    scr_rotate_left_bytes_ref_rev(s, 0U, n);
    scr_rotate_left_bytes_ref_rev(s, 0U, n - k);
    scr_rotate_left_bytes_ref_rev(s, n - k, n);
}
'''
oa = r'''
#include <stddef.h>
#include <string.h>

void scr_rotate_left_bytes_oa(char *s, size_t n, size_t k) {
    unsigned char tmp[1024];
    size_t i;
    if (n == 0U) {
        return;
    }
    k %= n;
    for (i = 0U; i < n; ++i) {
        tmp[i] = (unsigned char)s[(i + k) % n];
    }
    memcpy(s, tmp, n);
}
'''
ob = r'''
#include <stddef.h>

static size_t scr_rotate_left_bytes_ob_gcd(size_t a, size_t b) {
    while (b != 0U) {
        size_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

void scr_rotate_left_bytes_ob(char *s, size_t n, size_t k) {
    size_t groups;
    size_t start;
    if (n == 0U) {
        return;
    }
    k %= n;
    if (k == 0U) {
        return;
    }
    groups = scr_rotate_left_bytes_ob_gcd(n, k);
    for (start = 0U; start < groups; ++start) {
        char carry = s[start];
        size_t current = start;
        for (;;) {
            size_t next = current + k;
            if (next >= n) {
                next -= n;
            }
            if (next == start) {
                break;
            }
            s[current] = s[next];
            current = next;
        }
        s[current] = carry;
    }
}
'''
TASKS.append(task(
    "scr_rotate_left_bytes",
    "In-place left rotation of arbitrary bytes",
    "void scr_rotate_left_bytes(char *s, size_t n, size_t k)",
    """
Write a C99 function named `scr_rotate_left_bytes` with exactly this signature:

    void scr_rotate_left_bytes(char *s, size_t n, size_t k);

Preconditions: `s` points to a writable buffer of exactly `n` bytes when
`n > 0`; `n <= 1024`; the bytes may have any value, including zero, and need
not be text or NUL-terminated. Rotate the buffer left by `k` positions in
place, where positions are taken modulo `n`. After the call, for every
`0 <= i < n`, the byte at index `i` is the old byte at `(i + k) mod n`.
If `n == 0`, do not dereference `s`; if `k` is a multiple of `n`, leave the
buffer unchanged. Do not allocate externally.
""",
    ref,
    oa,
    ob,
    "Reference uses three in-place reversals. Oracle A uses an index-shifted "
    "temporary buffer; oracle B uses the cycle-leader juggling algorithm with "
    "gcd(n, k) independent cycles.",
    [
        {"input": {"s": "abcde", "k": 2}, "expected": "cdeab"},
        {"input": {"s": "abcdef", "k": 0}, "expected": "abcdef"},
        {"input": {"s": "abcdef", "k": 100}, "expected": "cdefab"},
        {"input": {"s": "", "k": 7}, "expected": ""},
    ],
    "For 300 seeded samples of n=0..40 and k from 0..4n, rotate arbitrary "
    "bytes 0..255 and compare all functions and Python's slicing-derived "
    "left rotation. Test k=n, k=n+1, GCD=1, composite GCD, and n=1024.",
))

# ---------------------------------------------------------------------------
# 10 — minimum path sum in a grid
# ---------------------------------------------------------------------------
ref = r'''
#include <stddef.h>
#include <stdint.h>

int64_t scr_min_path_sum(const int32_t *grid, size_t rows, size_t cols) {
    int64_t dp[64][64];
    size_t r;
    size_t c;
    for (r = 0U; r < rows; ++r) {
        for (c = 0U; c < cols; ++c) {
            int64_t here = (int64_t)grid[r * cols + c];
            if (r == 0U && c == 0U) {
                dp[r][c] = here;
            } else if (r == 0U) {
                dp[r][c] = dp[r][c - 1U] + here;
            } else if (c == 0U) {
                dp[r][c] = dp[r - 1U][c] + here;
            } else {
                int64_t best = dp[r - 1U][c] < dp[r][c - 1U]
                                   ? dp[r - 1U][c]
                                   : dp[r][c - 1U];
                dp[r][c] = best + here;
            }
        }
    }
    return dp[rows - 1U][cols - 1U];
}
'''
oa = r'''
#include <stddef.h>
#include <stdint.h>

static int64_t scr_min_path_sum_oa_rec(const int32_t *grid, size_t rows,
                                       size_t cols, size_t r, size_t c,
                                       int64_t memo[64][64],
                                       unsigned char seen[64][64]) {
    int64_t best;
    if (r == rows - 1U && c == cols - 1U) {
        return (int64_t)grid[r * cols + c];
    }
    if (seen[r][c]) {
        return memo[r][c];
    }
    if (r + 1U < rows) {
        best = scr_min_path_sum_oa_rec(grid, rows, cols, r + 1U, c, memo, seen);
        if (c + 1U < cols) {
            int64_t right = scr_min_path_sum_oa_rec(grid, rows, cols, r,
                                                    c + 1U, memo, seen);
            if (right < best) {
                best = right;
            }
        }
    } else {
        best = scr_min_path_sum_oa_rec(grid, rows, cols, r, c + 1U, memo, seen);
    }
    seen[r][c] = 1U;
    memo[r][c] = best + (int64_t)grid[r * cols + c];
    return memo[r][c];
}

int64_t scr_min_path_sum_oa(const int32_t *grid, size_t rows, size_t cols) {
    int64_t memo[64][64];
    unsigned char seen[64][64];
    size_t r;
    size_t c;
    for (r = 0U; r < 64U; ++r) {
        for (c = 0U; c < 64U; ++c) {
            memo[r][c] = 0;
            seen[r][c] = 0U;
        }
    }
    return scr_min_path_sum_oa_rec(grid, rows, cols, 0U, 0U, memo, seen);
}
'''
ob = r'''
#include <stddef.h>
#include <stdint.h>

static int64_t scr_min_path_sum_ob_rec(const int32_t *grid, size_t rows,
                                       size_t cols, size_t r, size_t c) {
    int64_t here = (int64_t)grid[r * cols + c];
    if (r == rows - 1U && c == cols - 1U) {
        return here;
    }
    if (r + 1U == rows) {
        return here + scr_min_path_sum_ob_rec(grid, rows, cols, r, c + 1U);
    }
    if (c + 1U == cols) {
        return here + scr_min_path_sum_ob_rec(grid, rows, cols, r + 1U, c);
    }
    {
        int64_t down = scr_min_path_sum_ob_rec(grid, rows, cols, r + 1U, c);
        int64_t right = scr_min_path_sum_ob_rec(grid, rows, cols, r, c + 1U);
        return here + (down < right ? down : right);
    }
}

int64_t scr_min_path_sum_ob(const int32_t *grid, size_t rows, size_t cols) {
    return scr_min_path_sum_ob_rec(grid, rows, cols, 0U, 0U);
}
'''
TASKS.append(task(
    "scr_min_path_sum",
    "Minimum-weight right/down grid path",
    "int64_t scr_min_path_sum(const int32_t *grid, size_t rows, size_t cols)",
    """
Write a C99 function named `scr_min_path_sum` with exactly this signature:

    int64_t scr_min_path_sum(const int32_t *grid, size_t rows, size_t cols);

Preconditions: `1 <= rows <= 64`, `1 <= cols <= 64`, and `grid` is a
row-major `rows * cols` array of signed 32-bit integers. A path starts at
`(0, 0)`, ends at `(rows - 1, cols - 1)`, and at every step moves either one
cell down or one cell right. Its weight is the sum of every cell it visits,
including both endpoints. Return the minimum possible path weight. Grid
values may be negative. Use a signed 64-bit accumulator so the sum is exact.
""",
    ref,
    oa,
    ob,
    "Reference fills a forward two-dimensional DP table. Oracle A uses "
    "top-down memoized recursion over down/right moves. Oracle B literally "
    "enumerates every path recursively without memoization (used only on "
    "small grids).",
    [
        {"grid": [[5]], "expected": 5},
        {"grid": [[1, 2, 3], [4, 5, 6]], "expected": 12},
        {"grid": [[1, 3, 1], [1, 5, 1], [4, 2, 1]], "expected": 7},
        {"grid": [[-1, -2, -3]], "expected": -6},
    ],
    "For 150 seeded samples use rows, cols in 1..8 and values -20..20; "
    "compare reference, oracle A, Python's independent DP, and oracle B when "
    "both dimensions are at most 5. Add 1x64, 64x1, 64x64, all-negative, and "
    "all-same-value boundaries.",
    "Oracle B is an exhaustive path enumerator valid for rows, cols <= 5; "
    "reference, oracle A and Python cover the full stated domain.",
))

# ---------------------------------------------------------------------------
# 11 — weighted interval scheduling
# ---------------------------------------------------------------------------
ref = r'''
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

typedef struct scr_schedule_ref_job {
    int64_t start;
    int64_t end;
    int64_t profit;
} scr_schedule_ref_job;

static int scr_schedule_ref_cmp(const void *pa, const void *pb) {
    const scr_schedule_ref_job *a = (const scr_schedule_ref_job *)pa;
    const scr_schedule_ref_job *b = (const scr_schedule_ref_job *)pb;
    if (a->end != b->end) {
        return a->end < b->end ? -1 : 1;
    }
    if (a->start != b->start) {
        return a->start < b->start ? -1 : 1;
    }
    if (a->profit != b->profit) {
        return a->profit < b->profit ? -1 : 1;
    }
    return 0;
}

int64_t scr_schedule_max_profit(const int64_t *start, const int64_t *end,
                                const int64_t *profit, size_t n) {
    scr_schedule_ref_job jobs[256];
    int64_t dp[257];
    size_t i;
    if (n == 0U) {
        return 0;
    }
    for (i = 0U; i < n; ++i) {
        jobs[i].start = start[i];
        jobs[i].end = end[i];
        jobs[i].profit = profit[i];
    }
    qsort(jobs, n, sizeof(jobs[0]), scr_schedule_ref_cmp);
    dp[0] = 0;
    for (i = 0U; i < n; ++i) {
        size_t lo = 0U;
        size_t hi = i;
        int64_t take;
        while (lo < hi) {
            size_t mid = lo + (hi - lo) / 2U;
            if (jobs[mid].end <= jobs[i].start) {
                lo = mid + 1U;
            } else {
                hi = mid;
            }
        }
        take = jobs[i].profit + dp[lo];
        dp[i + 1U] = dp[i] > take ? dp[i] : take;
    }
    return dp[n];
}
'''
oa = r'''
#include <stddef.h>
#include <stdint.h>

static int64_t scr_schedule_max_profit_oa_rec(
    const int64_t *start, const int64_t *end, const int64_t *profit, size_t n,
    size_t i, size_t *chosen, size_t chosen_count, int64_t current_profit) {
    int64_t best;
    int compatible = 1;
    size_t k;
    if (i == n) {
        return current_profit;
    }
    best = scr_schedule_max_profit_oa_rec(start, end, profit, n, i + 1U,
                                          chosen, chosen_count, current_profit);
    for (k = 0U; k < chosen_count; ++k) {
        size_t j = chosen[k];
        if (!(end[i] <= start[j] || end[j] <= start[i])) {
            compatible = 0;
            break;
        }
    }
    if (compatible) {
        int64_t with_it;
        chosen[chosen_count] = i;
        with_it = scr_schedule_max_profit_oa_rec(
            start, end, profit, n, i + 1U, chosen, chosen_count + 1U,
            current_profit + profit[i]);
        if (with_it > best) {
            best = with_it;
        }
    }
    return best;
}

int64_t scr_schedule_max_profit_oa(const int64_t *start, const int64_t *end,
                                   const int64_t *profit, size_t n) {
    size_t chosen[256];
    return scr_schedule_max_profit_oa_rec(start, end, profit, n, 0U, chosen,
                                          0U, 0);
}
'''
ob = r'''
#include <stddef.h>
#include <stdint.h>

typedef struct scr_schedule_ob_job {
    int64_t start;
    int64_t end;
    int64_t profit;
} scr_schedule_ob_job;

int64_t scr_schedule_max_profit_ob(const int64_t *start, const int64_t *end,
                                   const int64_t *profit, size_t n) {
    scr_schedule_ob_job jobs[256];
    int64_t dp[257];
    size_t i;
    if (n == 0U) {
        return 0;
    }
    for (i = 0U; i < n; ++i) {
        jobs[i].start = start[i];
        jobs[i].end = end[i];
        jobs[i].profit = profit[i];
    }
    for (i = 1U; i < n; ++i) {
        scr_schedule_ob_job key = jobs[i];
        size_t j = i;
        while (j > 0U &&
               (jobs[j - 1U].end > key.end ||
                (jobs[j - 1U].end == key.end &&
                 jobs[j - 1U].start > key.start))) {
            jobs[j] = jobs[j - 1U];
            --j;
        }
        jobs[j] = key;
    }
    dp[0] = 0;
    for (i = 0U; i < n; ++i) {
        size_t lo = 0U;
        size_t hi = i;
        int64_t take;
        while (lo < hi) {
            size_t mid = lo + (hi - lo) / 2U;
            if (jobs[mid].end <= jobs[i].start) {
                lo = mid + 1U;
            } else {
                hi = mid;
            }
        }
        take = jobs[i].profit + dp[lo];
        dp[i + 1U] = dp[i] > take ? dp[i] : take;
    }
    return dp[n];
}
'''
TASKS.append(task(
    "scr_schedule_max_profit",
    "Maximum-profit nonoverlapping half-open interval schedule",
    "int64_t scr_schedule_max_profit(const int64_t *start, const int64_t *end, const int64_t *profit, size_t n)",
    """
Write a C99 function named `scr_schedule_max_profit` with exactly this
signature:

    int64_t scr_schedule_max_profit(const int64_t *start, const int64_t *end,
                                    const int64_t *profit, size_t n);

Preconditions: `n <= 256`. When `n > 0`, the three arrays point to `n`
elements, each job satisfies `start[i] < end[i]` and `profit[i] >= 0`, and the
jobs may be listed in any order. Job `i` occupies the half-open interval
`[start[i], end[i])`; two jobs may both be chosen exactly when their
half-open intervals are disjoint. In particular, one job may start at the
same instant another ends. Choose a subset of pairwise compatible jobs.
Return the maximum sum of their profits. Choosing no jobs is allowed and has
profit `0`. If `n == 0`, return `0` without dereferencing any pointer.
""",
    ref,
    oa,
    ob,
    "Reference sorts by end and uses iterative DP with binary search. Oracle "
    "A exhaustively tries every compatible subset by recursion. Oracle B uses "
    "an independent insertion-sorted DP implementation of the same end-time "
    "recurrence with linear-compatible prefix search by binary search.",
    [
        {"input": {"jobs": [[1, 3, 5], [2, 4, 6], [3, 5, 4]]}, "expected": 9},
        {"input": {"jobs": []}, "expected": 0},
        {"input": {"jobs": [[0, 2, 10], [2, 3, 1]]}, "expected": 11},
        {"input": {"jobs": [[5, 8, 7], [0, 10, 20], [1, 4, 8]]}, "expected": 20},
    ],
    "For 150 seeded samples use n=0..12, integer start/end in -20..30 with "
    "start < end, and profit 0..30; compare reference and both oracles to a "
    "Python exhaustive-subset result. Add n=256 random boundary and zero-"
    "profit cases; for large cases compare reference and oracle B to Python "
    "DP only.",
    "Oracle A is exponential and is invoked only for n <= 18; reference, "
    "oracle B and Python cover the full stated domain.",
))

# ---------------------------------------------------------------------------
# 12 — Levenshtein edit distance
# ---------------------------------------------------------------------------
ref = r'''
#include <stddef.h>

size_t scr_edit_distance(const char *a, size_t n, const char *b, size_t m) {
    size_t prev[129];
    size_t cur[129];
    size_t i;
    size_t j;
    for (j = 0U; j <= m; ++j) {
        prev[j] = j;
    }
    for (i = 1U; i <= n; ++i) {
        cur[0] = i;
        for (j = 1U; j <= m; ++j) {
            size_t del = prev[j] + 1U;
            size_t ins = cur[j - 1U] + 1U;
            size_t sub = prev[j - 1U] +
                         ((unsigned char)a[i - 1U] ==
                                  (unsigned char)b[j - 1U]
                              ? 0U
                              : 1U);
            size_t best = del < ins ? del : ins;
            if (sub < best) {
                best = sub;
            }
            cur[j] = best;
        }
        for (j = 0U; j <= m; ++j) {
            prev[j] = cur[j];
        }
    }
    return prev[m];
}
'''
oa = r'''
#include <stddef.h>

static size_t scr_edit_distance_oa_rec(const char *a, size_t n, const char *b,
                                       size_t m, size_t i, size_t j,
                                       int memo[129][129]) {
    size_t best;
    if (i == 0U) {
        return j;
    }
    if (j == 0U) {
        return i;
    }
    if (memo[i][j] >= 0) {
        return (size_t)memo[i][j];
    }
    best = scr_edit_distance_oa_rec(a, n, b, m, i - 1U, j - 1U, memo) +
           ((unsigned char)a[i - 1U] == (unsigned char)b[j - 1U] ? 0U : 1U);
    {
        size_t del = scr_edit_distance_oa_rec(a, n, b, m, i - 1U, j, memo) + 1U;
        size_t ins = scr_edit_distance_oa_rec(a, n, b, m, i, j - 1U, memo) + 1U;
        if (del < best) {
            best = del;
        }
        if (ins < best) {
            best = ins;
        }
    }
    memo[i][j] = (int)best;
    return best;
}

size_t scr_edit_distance_oa(const char *a, size_t n, const char *b, size_t m) {
    int memo[129][129];
    size_t i;
    size_t j;
    for (i = 0U; i <= n; ++i) {
        for (j = 0U; j <= m; ++j) {
            memo[i][j] = -1;
        }
    }
    return scr_edit_distance_oa_rec(a, n, b, m, n, m, memo);
}
'''
ob = r'''
#include <stddef.h>

size_t scr_edit_distance_ob(const char *a, size_t n, const char *b, size_t m) {
    size_t dp[129][129];
    size_t i;
    size_t j;
    for (i = 0U; i <= n; ++i) {
        dp[i][0] = i;
    }
    for (j = 0U; j <= m; ++j) {
        dp[0][j] = j;
    }
    for (i = 1U; i <= n; ++i) {
        for (j = 1U; j <= m; ++j) {
            size_t del = dp[i - 1U][j] + 1U;
            size_t ins = dp[i][j - 1U] + 1U;
            size_t sub = dp[i - 1U][j - 1U] +
                         ((unsigned char)a[i - 1U] ==
                                  (unsigned char)b[j - 1U]
                              ? 0U
                              : 1U);
            size_t best = del < ins ? del : ins;
            if (sub < best) {
                best = sub;
            }
            dp[i][j] = best;
        }
    }
    return dp[n][m];
}
'''
TASKS.append(task(
    "scr_edit_distance",
    "Levenshtein edit distance over explicit-length byte strings",
    "size_t scr_edit_distance(const char *a, size_t n, const char *b, size_t m)",
    """
Write a C99 function named `scr_edit_distance` with exactly this signature:

    size_t scr_edit_distance(const char *a, size_t n,
                             const char *b, size_t m);

Preconditions: `n <= 128`, `m <= 128`; a pointer is NULL only when its length
is zero. The buffers contain exactly `n` and `m` bytes (they may contain NUL
bytes and need not be NUL-terminated). Return the Levenshtein edit distance
between the byte strings: the minimum number of single-byte insertions,
deletions, and substitutions needed to turn `a` into `b`, with each operation
cost 1. Compare bytes as unsigned character values. If both lengths are zero,
return 0.
""",
    ref,
    oa,
    ob,
    "Reference uses a two-row bottom-up Wagner-Fischer DP. Oracle A is a "
    "top-down memoized recursion. Oracle B fills the full two-dimensional "
    "DP table in the opposite memory layout.",
    [
        {"input": {"a": "", "b": ""}, "expected": 0},
        {"input": {"a": "kitten", "b": "sitting"}, "expected": 3},
        {"input": {"a": "sunday", "b": "saturday"}, "expected": 3},
        {"input": {"a": "abc", "b": ""}, "expected": 3},
        {"input": {"a": "a" + chr(0) + "b", "b": "a" + chr(0) + "c"}, "expected": 1},
    ],
    "For 250 seeded samples use n,m=0..25 and bytes from {0, 97, 98, 255}; "
    "compare all functions to a Python Levenshtein DP. Also compare 128x128 "
    "boundary samples and explicitly NUL-containing byte vectors.",
))

# ---------------------------------------------------------------------------
# 13 — modular exponentiation
# ---------------------------------------------------------------------------
ref = r'''
#include <stdint.h>

uint64_t scr_pow_mod_u64(uint64_t base, uint64_t exp, uint64_t mod) {
    uint64_t result = 1U % mod;
    base %= mod;
    while (exp > 0U) {
        if ((exp & 1U) != 0U) {
            result = (result * base) % mod;
        }
        base = (base * base) % mod;
        exp >>= 1;
    }
    return result;
}
'''
oa = r'''
#include <stdint.h>

static uint64_t scr_pow_mod_u64_oa_rec(uint64_t base, uint64_t exp,
                                       uint64_t mod) {
    if (exp == 0U) {
        return 1U % mod;
    }
    if ((exp & 1U) != 0U) {
        return (base * scr_pow_mod_u64_oa_rec(base, exp - 1U, mod)) % mod;
    }
    return scr_pow_mod_u64_oa_rec((base * base) % mod, exp / 2U, mod);
}

uint64_t scr_pow_mod_u64_oa(uint64_t base, uint64_t exp, uint64_t mod) {
    return scr_pow_mod_u64_oa_rec(base % mod, exp, mod);
}
'''
ob = r'''
#include <stdint.h>

uint64_t scr_pow_mod_u64_ob(uint64_t base, uint64_t exp, uint64_t mod) {
    uint64_t result = 1U % mod;
    uint64_t i;
    base %= mod;
    for (i = 0U; i < exp; ++i) {
        result = (result * base) % mod;
    }
    return result;
}
'''
TASKS.append(task(
    "scr_pow_mod_u64",
    "Modular exponentiation with a bounded-safe modulus",
    "uint64_t scr_pow_mod_u64(uint64_t base, uint64_t exp, uint64_t mod)",
    """
Write a C99 function named `scr_pow_mod_u64` with exactly this signature:

    uint64_t scr_pow_mod_u64(uint64_t base, uint64_t exp, uint64_t mod);

Preconditions: `1 <= mod <= 1000000000`; `base` and `exp` are arbitrary
`uint64_t` values. Return `(base^exp) mod mod`, where exponent 0 is defined
to produce `1 mod mod` (so the result is 0 when `mod == 1`). Use C99 integer
arithmetic only; the given modulus bound makes every intermediate product fit
in `uint64_t`. Do not use the floating-point `pow` function.
""",
    ref,
    oa,
    ob,
    "Reference is iterative binary exponentiation. Oracle A is a recursive "
    "exponent-halving identity. Oracle B is direct repeated multiplication, "
    "an independent brute-force oracle limited to small exponents.",
    [
        {"input": {"base": 2, "exp": 10, "mod": 1000}, "expected": 24},
        {"input": {"base": 5, "exp": 0, "mod": 13}, "expected": 1},
        {"input": {"base": 0, "exp": 0, "mod": 1}, "expected": 0},
        {"input": {"base": 10, "exp": 3, "mod": 7}, "expected": 6},
        {"input": {"base": 18446744073709551615, "exp": 2, "mod": 1000000000},
         "expected": 349108225},
    ],
    "For 250 seeded samples use random base/exp/mod with mod in "
    "[1,1000000000] and exp in 0..80; compare all three functions to Python's "
    "three-argument pow. Compare reference and oracle A for exp up to "
    "UINT64_MAX, mod=1, base=0, and modulus-boundary values.",
    "Oracle B is direct repeated multiplication and is invoked only for "
    "exp <= 10000; reference, oracle A and Python cover the full domain.",
))

# ---------------------------------------------------------------------------
# 14 — inversion count
# ---------------------------------------------------------------------------
ref = r'''
#include <stddef.h>
#include <stdint.h>

static uint64_t scr_count_inversions_ref_sort(int32_t *a, int32_t *tmp,
                                               size_t left, size_t right) {
    size_t mid;
    size_t i;
    size_t j;
    size_t k;
    uint64_t count;
    if (right - left < 2U) {
        return 0U;
    }
    mid = left + (right - left) / 2U;
    count = scr_count_inversions_ref_sort(a, tmp, left, mid) +
            scr_count_inversions_ref_sort(a, tmp, mid, right);
    i = left;
    j = mid;
    k = left;
    while (i < mid && j < right) {
        if (a[i] <= a[j]) {
            tmp[k++] = a[i++];
        } else {
            tmp[k++] = a[j++];
            count += (uint64_t)(mid - i);
        }
    }
    while (i < mid) {
        tmp[k++] = a[i++];
    }
    while (j < right) {
        tmp[k++] = a[j++];
    }
    for (i = left; i < right; ++i) {
        a[i] = tmp[i];
    }
    return count;
}

uint64_t scr_count_inversions(const int32_t *a, size_t n) {
    int32_t work[512];
    int32_t tmp[512];
    size_t i;
    if (n < 2U) {
        return 0U;
    }
    for (i = 0U; i < n; ++i) {
        work[i] = a[i];
    }
    return scr_count_inversions_ref_sort(work, tmp, 0U, n);
}
'''
oa = r'''
#include <stddef.h>
#include <stdint.h>

uint64_t scr_count_inversions_oa(const int32_t *a, size_t n) {
    uint64_t count = 0U;
    size_t i;
    size_t j;
    for (i = 0U; i < n; ++i) {
        for (j = i + 1U; j < n; ++j) {
            if (a[i] > a[j]) {
                ++count;
            }
        }
    }
    return count;
}
'''
ob = r'''
#include <stddef.h>
#include <stdint.h>

static size_t scr_count_inversions_ob_lower(const int32_t *sorted, size_t n,
                                            int32_t value) {
    size_t lo = 0U;
    size_t hi = n;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2U;
        if (sorted[mid] < value) {
            lo = mid + 1U;
        } else {
            hi = mid;
        }
    }
    return lo;
}

uint64_t scr_count_inversions_ob(const int32_t *a, size_t n) {
    int32_t sorted[512];
    uint32_t bit[513];
    uint64_t answer = 0U;
    size_t i;
    for (i = 0U; i < n; ++i) {
        sorted[i] = a[i];
    }
    for (i = 1U; i < n; ++i) {
        int32_t key = sorted[i];
        size_t j = i;
        while (j > 0U && sorted[j - 1U] > key) {
            sorted[j] = sorted[j - 1U];
            --j;
        }
        sorted[j] = key;
    }
    for (i = 0U; i <= n; ++i) {
        bit[i] = 0U;
    }
    for (i = 0U; i < n; ++i) {
        size_t index = scr_count_inversions_ob_lower(sorted, n, a[i]) + 1U;
        uint32_t leq_prior = 0U;
        size_t k = index;
        while (k > 0U) {
            leq_prior += bit[k];
            k -= k & (~k + 1U);
        }
        answer += (uint64_t)i - (uint64_t)leq_prior;
        k = index;
        while (k <= n) {
            ++bit[k];
            k += k & (~k + 1U);
        }
    }
    return answer;
}
'''
TASKS.append(task(
    "scr_count_inversions",
    "Strict inversion count with stable handling of equals",
    "uint64_t scr_count_inversions(const int32_t *a, size_t n)",
    """
Write a C99 function named `scr_count_inversions` with exactly this signature:

    uint64_t scr_count_inversions(const int32_t *a, size_t n);

Preconditions: `n <= 512`; `a` points to `n` signed 32-bit integers. An
inversion is a pair of indices `0 <= i < j < n` with `a[i] > a[j]` (strict
inequality). Return the number of such pairs. Equal values do not form an
inversion. If `n < 2`, return `0` without dereferencing `a`. Do not modify
the input array.
""",
    ref,
    oa,
    ob,
    "Reference is a merge-sort inversion count on a local copy. Oracle A is "
    "the O(n^2) definitional pair scan; oracle B uses coordinate compression "
    "and a Fenwick tree counting prior values greater than the current one.",
    [
        {"input": {"a": [2, 4, 1, 3, 5]}, "expected": 3},
        {"input": {"a": [2, 2, 2]}, "expected": 0},
        {"input": {"a": [5, 4, 3, 2, 1]}, "expected": 10},
        {"input": {"a": [2147483647, -2147483648, 0]}, "expected": 2},
        {"input": {"a": []}, "expected": 0},
    ],
    "For 250 seeded samples use n=0..60 with values -10..10, many ties; "
    "compare all functions to Python's double-loop count. Add n=512 reverse-"
    "sorted, all-equal, and random boundary cases.",
))

# ---------------------------------------------------------------------------
# 15 — longest palindromic subsequence
# ---------------------------------------------------------------------------
ref = r'''
#include <stddef.h>
#include <stdint.h>

size_t scr_lps_length(const char *s, size_t n) {
    uint16_t dp[128][128];
    size_t len;
    size_t i;
    if (n == 0U) {
        return 0U;
    }
    for (i = 0U; i < n; ++i) {
        dp[i][i] = 1U;
    }
    for (len = 2U; len <= n; ++len) {
        for (i = 0U; i + len <= n; ++i) {
            size_t j = i + len - 1U;
            if ((unsigned char)s[i] == (unsigned char)s[j]) {
                dp[i][j] = (uint16_t)(2U + (len == 2U ? 0U : dp[i + 1U][j - 1U]));
            } else {
                dp[i][j] = dp[i + 1U][j] > dp[i][j - 1U]
                               ? dp[i + 1U][j]
                               : dp[i][j - 1U];
            }
        }
    }
    return (size_t)dp[0][n - 1U];
}
'''
oa = r'''
#include <stddef.h>

size_t scr_lps_length_oa(const char *s, size_t n) {
    uint16_t prev[129];
    uint16_t cur[129];
    size_t i;
    size_t j;
    for (j = 0U; j <= n; ++j) {
        prev[j] = 0U;
    }
    for (i = 1U; i <= n; ++i) {
        cur[0] = 0U;
        for (j = 1U; j <= n; ++j) {
            if ((unsigned char)s[i - 1U] == (unsigned char)s[n - j]) {
                cur[j] = (uint16_t)(prev[j - 1U] + 1U);
            } else {
                cur[j] = prev[j] > cur[j - 1U] ? prev[j] : cur[j - 1U];
            }
        }
        for (j = 0U; j <= n; ++j) {
            prev[j] = cur[j];
        }
    }
    return (size_t)prev[n];
}
'''
ob = r'''
#include <stddef.h>
#include <stdint.h>

size_t scr_lps_length_ob(const char *s, size_t n) {
    uint32_t mask;
    uint32_t limit = (uint32_t)1U << (unsigned)n;
    size_t best = 0U;
    char picked[20];
    for (mask = 1U; mask < limit; ++mask) {
        size_t length = 0U;
        size_t i;
        size_t left;
        size_t right;
        int palindrome = 1;
        for (i = 0U; i < n; ++i) {
            if (((mask >> (unsigned)i) & 1U) != 0U) {
                picked[length++] = s[i];
            }
        }
        if (length <= best) {
            continue;
        }
        left = 0U;
        right = length - 1U;
        while (left < right) {
            if ((unsigned char)picked[left] != (unsigned char)picked[right]) {
                palindrome = 0;
                break;
            }
            ++left;
            --right;
        }
        if (palindrome) {
            best = length;
        }
    }
    return best;
}
'''
TASKS.append(task(
    "scr_lps_length",
    "Longest palindromic subsequence over explicit byte lengths",
    "size_t scr_lps_length(const char *s, size_t n)",
    """
Write a C99 function named `scr_lps_length` with exactly this signature:

    size_t scr_lps_length(const char *s, size_t n);

Preconditions: `0 <= n <= 128`; `s` points to exactly `n` bytes when `n > 0`
and may be NULL when `n == 0`. The bytes may include NUL and any other byte
values; the buffer need not be NUL-terminated. Return the length of the
longest palindromic subsequence of `s`. A subsequence is obtained by deleting
zero or more bytes without changing the relative order of the remaining
bytes; a palindrome reads the same forwards and backwards. Return `0` for
`n == 0`. Do not modify the input.
""",
    ref,
    oa,
    ob,
    "Reference uses interval DP. Oracle A is the independent LCS(s, "
    "reverse(s)) dynamic program. Oracle B literally enumerates every "
    "subsequence bitmask and checks whether it is a palindrome (small n only).",
    [
        {"input": {"s": "", "n": 0}, "expected": 0},
        {"input": {"s": "bbbab"}, "expected": 4},
        {"input": {"s": "cbbd"}, "expected": 2},
        {"input": {"s": "abcde"}, "expected": 1},
        {"input": {"s": "aaaaa"}, "expected": 5},
    ],
    "For 250 seeded samples use n=0..16 and bytes from {0, 97, 98, 255}; "
    "compare all functions to Python's interval DP. Add n=128 same-byte, "
    "two-symbol, repeated-pattern and explicit-NUL cases; compare reference "
    "and oracle A there.",
    "Oracle B enumerates all subsequences and is invoked only for n <= 18; "
    "reference, oracle A and Python cover the full stated domain.",
))

# ---------------------------------------------------------------------------
# 16 — minimum coin change
# ---------------------------------------------------------------------------
ref = r'''
#include <stddef.h>
#include <stdint.h>

int32_t scr_coin_change_min(const int32_t *coins, size_t n, int32_t amount) {
    int32_t dp[100001];
    int32_t i;
    size_t j;
    int32_t unreachable;
    if (amount == 0) {
        return 0;
    }
    unreachable = amount + 1;
    for (i = 0; i <= amount; ++i) {
        dp[i] = unreachable;
    }
    dp[0] = 0;
    for (i = 1; i <= amount; ++i) {
        for (j = 0U; j < n; ++j) {
            int32_t coin = coins[j];
            if (coin <= i && dp[i - coin] != unreachable) {
                int32_t candidate = dp[i - coin] + 1;
                if (candidate < dp[i]) {
                    dp[i] = candidate;
                }
            }
        }
    }
    return dp[amount] == unreachable ? -1 : dp[amount];
}
'''
oa = r'''
#include <stddef.h>
#include <stdint.h>

int32_t scr_coin_change_min_oa(const int32_t *coins, size_t n, int32_t amount) {
    int32_t distance[100001];
    int32_t queue[100001];
    size_t head = 0U;
    size_t tail = 0U;
    int32_t value;
    int32_t i;
    for (i = 0; i <= amount; ++i) {
        distance[i] = -1;
    }
    distance[0] = 0;
    queue[tail++] = 0;
    while (head < tail) {
        size_t j;
        value = queue[head++];
        if (value == amount) {
            return distance[value];
        }
        for (j = 0U; j < n; ++j) {
            int32_t next = value + coins[j];
            if (next <= amount && distance[next] == -1) {
                distance[next] = distance[value] + 1;
                queue[tail++] = next;
            }
        }
    }
    return -1;
}
'''
ob = r'''
#include <stddef.h>
#include <stdint.h>

static int32_t scr_coin_change_min_ob_rec(const int32_t *coins, size_t n,
                                           int32_t remaining) {
    int32_t best = -1;
    size_t j;
    if (remaining == 0) {
        return 0;
    }
    for (j = 0U; j < n; ++j) {
        if (coins[j] <= remaining) {
            int32_t sub = scr_coin_change_min_ob_rec(coins, n,
                                                     remaining - coins[j]);
            if (sub >= 0 && (best < 0 || sub + 1 < best)) {
                best = sub + 1;
            }
        }
    }
    return best;
}

int32_t scr_coin_change_min_ob(const int32_t *coins, size_t n, int32_t amount) {
    return scr_coin_change_min_ob_rec(coins, n, amount);
}
'''
TASKS.append(task(
    "scr_coin_change_min",
    "Minimum number of unlimited coins for exact amount",
    "int32_t scr_coin_change_min(const int32_t *coins, size_t n, int32_t amount)",
    """
Write a C99 function named `scr_coin_change_min` with exactly this signature:

    int32_t scr_coin_change_min(const int32_t *coins, size_t n,
                                int32_t amount);

Preconditions: `1 <= n <= 64`, `0 <= amount <= 100000`, and each `coins[j]`
is in `[1, 100000]`. Coin denominations may repeat and there is an unlimited
supply of each kind. Return the minimum number of coins whose values sum
exactly to `amount`. Return `0` when `amount == 0`, and return `-1` when the
amount cannot be formed. Do not use floating point.
""",
    ref,
    oa,
    ob,
    "Reference is bottom-up amount DP. Oracle A is breadth-first search over "
    "amounts with unit-cost coin edges. Oracle B is an exhaustive recursive "
    "search over all sequences of coins (small amounts only).",
    [
        {"input": {"coins": [1, 2, 5], "amount": 11}, "expected": 3},
        {"input": {"coins": [2, 4], "amount": 3}, "expected": -1},
        {"input": {"coins": [7], "amount": 0}, "expected": 0},
        {"input": {"coins": [3, 5, 7], "amount": 14}, "expected": 2},
        {"input": {"coins": [6, 9, 20], "amount": 43}, "expected": -1},
    ],
    "For 250 seeded samples use n=1..6, coins in 1..25, amount in 0..80; "
    "compare all functions to Python's bottom-up DP. Add amount=100000 with "
    "coin 1, unreachable high amounts, duplicate coins, and exact-coin "
    "boundaries.",
    "Oracle B is exponential recursion and is invoked only for amount <= 20; "
    "reference, oracle A and Python cover the full stated domain.",
))


assert len(TASKS) == 16, len(TASKS)
assert len({t["id"] for t in TASKS}) == len(TASKS)
assert all(t["id"].startswith("scr_") for t in TASKS)


def canonical_json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


TASK_RECORD_HASHES = {
    t["id"]: hashlib.sha256(canonical_json(t).encode("utf-8")).hexdigest()
    for t in TASKS
}


def main() -> None:
    document = {
        "schema": "somac-cleanroom-v0-tasks",
        "version": "0.1.0",
        "status": "FROZEN-SEED-ONLY; reference/oracle validation is not a capability claim",
        "authoring": {
            "agent_role": "cleanroom-benchmark-builder",
            "agent_id": "somac-cleanroom-v0-author",
            "declared_model": "deepseek-flash",
            "task_source": "standard textbook algorithms and data structures, "
              "freshly worded and freshly implemented for this seed",
            "permitted_reads": [
                "docs/soma-journal/SOMA_CLAIM_LEDGER_FROZEN_2026-12-21.md",
                "docs/soma-journal/SOMA_CLOSEOUT_2026-12-21.md",
            ],
            "clean_room_attestation": (
                "Authored in a fresh delegated context. The author read only the "
                "two permitted close-out files before writing and did not open any "
                "existing Soma task bank, prompt-spec generator, prior experiment "
                "result, or previous benchmark. No candidate model, GPU, or "
                "capability trial was run while creating this seed."
            ),
            "scoring_eligibility_rule": (
                "The future measured agent/model must differ from the declared "
                "author provenance (agent_id and declared_model) and must not be "
                "the author agent instance. The lead must record that check before "
                "scoring; otherwise the seed cannot support a reopened claim."
            ),
        },
        "seed": {
            "authoring_nonce_hex": AUTHORING_NONCE_HEX,
            "test_rng_seed_hex": TEST_RNG_SEED_HEX,
            "created_utc": CREATED_UTC,
            "task_order": "frozen list order, 1..16",
            "test_rng_rule": (
                "For each task id, seed = first 16 bytes of SHA-256("
                "\"somac-v0|\" + test_rng_seed_hex + \"|\" + task_id); use Python "
                "random.Random(seed). Validation consumes the PRNG in listed task "
                "order. See validate_somac_v0.py."
            ),
        },
        "freeze": {
            "rule": "All authoring text is complete before validation; the canonical "
              "task-record hashes and artifact hashes are recorded in "
              "somac_v0_freeze.json before the first validation run.",
            "task_record_sha256": TASK_RECORD_HASHES,
        },
        "task_count": len(TASKS),
        "tasks": TASKS,
        "claim_limits": [
            "No model, GPU, capability, or candidate trial was run.",
            "Reference/oracle agreement is design validation, not an "
            "independently adjudicated capability result.",
            "No SomaFuzz gate is used and no oracle-clean label is asserted.",
            "No capability claim is made; fresh blind adjudication and replication "
            "are still required under SOMACLEANROOM_V0_PROTOCOL.md.",
        ],
    }
    raw = json.dumps(document, indent=2, ensure_ascii=False) + "\n"
    destination = HERE / "somac_v0_tasks.json"
    destination.write_text(raw, encoding="utf-8")
    print(f"wrote {destination} ({len(raw.encode('utf-8'))} bytes, {len(TASKS)} tasks)")
    for task_id, digest in TASK_RECORD_HASHES.items():
        print(f"{digest}  {task_id}")


if __name__ == "__main__":
    main()

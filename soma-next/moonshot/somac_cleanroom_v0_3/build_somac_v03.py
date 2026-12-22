#!/usr/bin/env python3
"""Build the fresh SomaCleanroom v0.3 seed (new sc3_ identities only).

Reads no previous clean-room task JSON: all 16 prompts, references, oracles,
boundary vectors and property families are authored here from scratch.  The
old-bank / prior-cleanroom overlap check is a separate, later script.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CREATED_UTC = "2026-12-21T17:25:38Z"
AUTHORING_NONCE_HEX = "37cc3fac673b86a340c8ba2342497efe"
TEST_RNG_SEED_HEX = "573196c53efc762b65faebb4c722d573"

# ---------------------------------------------------------------------------
# C sources (reference, oracle A, oracle B) for the 16 new tasks
# ---------------------------------------------------------------------------

T01_REF = r'''
#include <stddef.h>
#include <stdint.h>

int64_t sc3_mex_positive_i64(const int64_t *values, size_t n) {
    uint64_t seen[3127];
    size_t words = (n + 2U + 63U) / 64U;
    size_t i;
    for (i = 0U; i < words; ++i) {
        seen[i] = 0U;
    }
    for (i = 0U; i < n; ++i) {
        int64_t v = values[i];
        if (v >= 1 && (uint64_t)v <= (uint64_t)n + 1U) {
            size_t u = (size_t)v;
            seen[u >> 6] |= (uint64_t)1 << (u & 63U);
        }
    }
    for (i = 1U; i <= n + 1U; ++i) {
        if ((seen[i >> 6] & ((uint64_t)1 << (i & 63U))) == 0U) {
            return (int64_t)i;
        }
    }
    return (int64_t)(n + 1U);
}
'''

T01_OA = r'''
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

int64_t sc3_mex_positive_i64_oa(const int64_t *values, size_t n) {
    unsigned char *present = (unsigned char *)calloc(n + 2U, sizeof(unsigned char));
    size_t i;
    int64_t answer = (int64_t)(n + 1U);
    if (present == NULL) {
        return 1;
    }
    for (i = 0U; i < n; ++i) {
        int64_t v = values[i];
        if (v >= 1 && (uint64_t)v <= (uint64_t)n + 1U) {
            present[(size_t)v] = 1U;
        }
    }
    for (i = 1U; i <= n + 1U; ++i) {
        if (present[i] == 0U) {
            answer = (int64_t)i;
            break;
        }
    }
    free(present);
    return answer;
}
'''

T01_OB = r'''
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

static int sc3_mex_positive_i64_ob_cmp(const void *left, const void *right) {
    int64_t a = *(const int64_t *)left;
    int64_t b = *(const int64_t *)right;
    return (a > b) - (a < b);
}

int64_t sc3_mex_positive_i64_ob(const int64_t *values, size_t n) {
    int64_t *copy;
    size_t i;
    int64_t candidate = 1;
    if (n == 0U) {
        return 1;
    }
    copy = (int64_t *)malloc(n * sizeof(int64_t));
    if (copy == NULL) {
        return 1;
    }
    for (i = 0U; i < n; ++i) {
        copy[i] = values[i];
    }
    qsort(copy, n, sizeof(int64_t), sc3_mex_positive_i64_ob_cmp);
    for (i = 0U; i < n; ++i) {
        if (copy[i] == candidate) {
            ++candidate;
        } else if (copy[i] > candidate) {
            break;
        }
    }
    free(copy);
    return candidate;
}
'''

T02_REF = r'''
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

typedef struct {
    int32_t value;
    size_t index;
} sc3_max_chunks_sorted_i32_pair;

static int sc3_max_chunks_sorted_i32_ref_cmp(const void *left, const void *right) {
    const sc3_max_chunks_sorted_i32_pair *a =
        (const sc3_max_chunks_sorted_i32_pair *)left;
    const sc3_max_chunks_sorted_i32_pair *b =
        (const sc3_max_chunks_sorted_i32_pair *)right;
    if (a->value != b->value) {
        return (a->value > b->value) - (a->value < b->value);
    }
    return (a->index > b->index) - (a->index < b->index);
}

int sc3_max_chunks_sorted_i32(const int32_t *a, size_t n) {
    sc3_max_chunks_sorted_i32_pair *pairs;
    size_t i;
    size_t furthest = 0U;
    int chunks = 0;
    pairs = (sc3_max_chunks_sorted_i32_pair *)malloc(n * sizeof(*pairs));
    if (pairs == NULL) {
        return 0;
    }
    for (i = 0U; i < n; ++i) {
        pairs[i].value = a[i];
        pairs[i].index = i;
    }
    qsort(pairs, n, sizeof(*pairs), sc3_max_chunks_sorted_i32_ref_cmp);
    for (i = 0U; i < n; ++i) {
        if (pairs[i].index > furthest) {
            furthest = pairs[i].index;
        }
        if (furthest == i) {
            ++chunks;
        }
    }
    free(pairs);
    return chunks;
}
'''

T02_OA = r'''
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

static int sc3_max_chunks_sorted_i32_oa_cmp(const void *left, const void *right) {
    int32_t a = *(const int32_t *)left;
    int32_t b = *(const int32_t *)right;
    return (a > b) - (a < b);
}

static size_t sc3_max_chunks_sorted_i32_oa_lower(const int32_t *sorted, size_t n,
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

int sc3_max_chunks_sorted_i32_oa(const int32_t *a, size_t n) {
    int32_t *sorted;
    int32_t *balance;
    size_t i;
    int chunks = 0;
    int nonzero = 0;
    sorted = (int32_t *)malloc(n * sizeof(int32_t));
    balance = (int32_t *)calloc(n, sizeof(int32_t));
    if (sorted == NULL || balance == NULL) {
        free(sorted);
        free(balance);
        return 0;
    }
    for (i = 0U; i < n; ++i) {
        sorted[i] = a[i];
    }
    qsort(sorted, n, sizeof(int32_t), sc3_max_chunks_sorted_i32_oa_cmp);
    for (i = 0U; i < n; ++i) {
        size_t r1 = sc3_max_chunks_sorted_i32_oa_lower(sorted, n, a[i]);
        size_t r2 = sc3_max_chunks_sorted_i32_oa_lower(sorted, n, sorted[i]);
        int before;
        before = balance[r1];
        balance[r1] = before + 1;
        if (before == 0 && balance[r1] != 0) {
            ++nonzero;
        } else if (before != 0 && balance[r1] == 0) {
            --nonzero;
        }
        before = balance[r2];
        balance[r2] = before - 1;
        if (before == 0 && balance[r2] != 0) {
            ++nonzero;
        } else if (before != 0 && balance[r2] == 0) {
            --nonzero;
        }
        if (nonzero == 0) {
            ++chunks;
        }
    }
    free(sorted);
    free(balance);
    return chunks;
}
'''

T02_OB = r'''
#include <stddef.h>
#include <stdint.h>

static int sc3_max_chunks_sorted_i32_ob_valid(const int32_t *a, size_t n,
                                              unsigned long mask) {
    int32_t out[12];
    size_t start = 0U;
    size_t i;
    size_t pos = 0U;
    for (i = 0U; i < n; ++i) {
        int cut = (i + 1U == n) || ((mask & (1UL << i)) != 0UL);
        if (cut) {
            size_t len = i - start + 1U;
            size_t x;
            for (x = 0U; x < len; ++x) {
                out[pos + x] = a[start + x];
            }
            for (x = 1U; x < len; ++x) {
                int32_t key = out[pos + x];
                size_t y = x;
                while (y > 0U && out[pos + y - 1U] > key) {
                    out[pos + y] = out[pos + y - 1U];
                    --y;
                }
                out[pos + y] = key;
            }
            pos += len;
            start = i + 1U;
        }
    }
    for (i = 1U; i < n; ++i) {
        if (out[i - 1U] > out[i]) {
            return 0;
        }
    }
    return 1;
}

int sc3_max_chunks_sorted_i32_ob(const int32_t *a, size_t n) {
    unsigned long limit;
    unsigned long mask;
    int best = 1;
    if (n > 12U) {
        return -1;
    }
    if (n == 0U) {
        return 0;
    }
    limit = 1UL << (n - 1U);
    for (mask = 0UL; mask < limit; ++mask) {
        int bits = 0;
        unsigned long m = mask;
        while (m != 0UL) {
            m &= m - 1UL;
            ++bits;
        }
        if (bits + 1 <= best) {
            continue;
        }
        if (sc3_max_chunks_sorted_i32_ob_valid(a, n, mask)) {
            best = bits + 1;
        }
    }
    return best;
}
'''

T03_REF = r'''
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

size_t sc3_lis_strict_len_i32(const int32_t *a, size_t n) {
    int32_t *tails;
    size_t length = 0U;
    size_t i;
    tails = (int32_t *)malloc((n == 0U ? 1U : n) * sizeof(int32_t));
    if (tails == NULL) {
        return 0U;
    }
    for (i = 0U; i < n; ++i) {
        int32_t x = a[i];
        size_t lo = 0U;
        size_t hi = length;
        while (lo < hi) {
            size_t mid = lo + (hi - lo) / 2U;
            if (tails[mid] < x) {
                lo = mid + 1U;
            } else {
                hi = mid;
            }
        }
        tails[lo] = x;
        if (lo == length) {
            ++length;
        }
    }
    free(tails);
    return length;
}
'''

T03_OA = r'''
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

size_t sc3_lis_strict_len_i32_oa(const int32_t *a, size_t n) {
    size_t *dp;
    size_t i;
    size_t j;
    size_t best = 0U;
    if (n == 0U) {
        return 0U;
    }
    dp = (size_t *)malloc(n * sizeof(size_t));
    if (dp == NULL) {
        return 0U;
    }
    for (i = 0U; i < n; ++i) {
        dp[i] = 1U;
        for (j = 0U; j < i; ++j) {
            if (a[j] < a[i] && dp[j] + 1U > dp[i]) {
                dp[i] = dp[j] + 1U;
            }
        }
        if (dp[i] > best) {
            best = dp[i];
        }
    }
    free(dp);
    return best;
}
'''

T03_OB = r'''
#include <stddef.h>
#include <stdint.h>

static size_t sc3_lis_strict_len_i32_ob_dfs(const int32_t *a, size_t n,
                                            size_t pos, int has_last,
                                            int32_t last) {
    size_t best;
    size_t included;
    if (pos == n) {
        return 0U;
    }
    best = sc3_lis_strict_len_i32_ob_dfs(a, n, pos + 1U, has_last, last);
    if (!has_last || a[pos] > last) {
        included = 1U + sc3_lis_strict_len_i32_ob_dfs(a, n, pos + 1U, 1, a[pos]);
        if (included > best) {
            best = included;
        }
    }
    return best;
}

size_t sc3_lis_strict_len_i32_ob(const int32_t *a, size_t n) {
    if (n > 14U) {
        return 0U;
    }
    return sc3_lis_strict_len_i32_ob_dfs(a, n, 0U, 0, 0);
}
'''

T04_REF = r'''
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

void sc3_product_except_self_i64(const int64_t *a, size_t n, int64_t *out) {
    int64_t *prefix;
    int64_t suffix = 1;
    size_t i;
    if (n == 0U) {
        return;
    }
    prefix = (int64_t *)malloc(n * sizeof(int64_t));
    if (prefix == NULL) {
        return;
    }
    prefix[0] = 1;
    for (i = 1U; i < n; ++i) {
        prefix[i] = prefix[i - 1U] * a[i - 1U];
    }
    for (i = n; i > 0U; --i) {
        out[i - 1U] = prefix[i - 1U] * suffix;
        suffix *= a[i - 1U];
    }
    free(prefix);
}
'''

T04_OA = r'''
#include <stddef.h>
#include <stdint.h>

void sc3_product_except_self_i64_oa(const int64_t *a, size_t n, int64_t *out) {
    size_t i;
    size_t j;
    for (i = 0U; i < n; ++i) {
        int64_t product = 1;
        for (j = 0U; j < n; ++j) {
            if (j != i) {
                product *= a[j];
            }
        }
        out[i] = product;
    }
}
'''

T04_OB = r'''
#include <stddef.h>
#include <stdint.h>

void sc3_product_except_self_i64_ob(const int64_t *a, size_t n, int64_t *out) {
    size_t i;
    size_t zeros = 0U;
    int64_t nonzero_product = 1;
    for (i = 0U; i < n; ++i) {
        if (a[i] == 0) {
            ++zeros;
        } else {
            nonzero_product *= a[i];
        }
    }
    if (zeros == 0U) {
        for (i = 0U; i < n; ++i) {
            out[i] = nonzero_product / a[i];
        }
    } else if (zeros == 1U) {
        for (i = 0U; i < n; ++i) {
            out[i] = (a[i] == 0) ? nonzero_product : 0;
        }
    } else {
        for (i = 0U; i < n; ++i) {
            out[i] = 0;
        }
    }
}
'''

T05_REF = r'''
#include <stddef.h>
#include <stdint.h>

int64_t sc3_count_triangles_u8(const uint8_t *adj, size_t n) {
    size_t i;
    size_t j;
    size_t k;
    int64_t count = 0;
    for (i = 0U; i < n; ++i) {
        for (j = i + 1U; j < n; ++j) {
            if (adj[i * n + j] == 0U) {
                continue;
            }
            for (k = j + 1U; k < n; ++k) {
                if (adj[i * n + k] != 0U && adj[j * n + k] != 0U) {
                    ++count;
                }
            }
        }
    }
    return count;
}
'''

T05_OA = r'''
#include <stddef.h>
#include <stdint.h>

int64_t sc3_count_triangles_u8_oa(const uint8_t *adj, size_t n) {
    size_t u;
    size_t v;
    size_t w;
    int64_t total = 0;
    for (u = 0U; u < n; ++u) {
        for (v = u + 1U; v < n; ++v) {
            if (adj[u * n + v] == 0U) {
                continue;
            }
            for (w = 0U; w < n; ++w) {
                if (w != u && w != v && adj[u * n + w] != 0U
                    && adj[v * n + w] != 0U) {
                    ++total;
                }
            }
        }
    }
    return total / 3;
}
'''

T05_OB = r'''
#include <stddef.h>
#include <stdint.h>

int64_t sc3_count_triangles_u8_ob(const uint8_t *adj, size_t n) {
    uint64_t rows[64];
    size_t i;
    size_t j;
    int64_t total = 0;
    if (n > 64U) {
        return -1;
    }
    for (i = 0U; i < n; ++i) {
        uint64_t mask = 0U;
        for (j = 0U; j < n; ++j) {
            if (adj[i * n + j] != 0U) {
                mask |= (uint64_t)1 << j;
            }
        }
        rows[i] = mask;
    }
    for (i = 0U; i + 1U < n; ++i) {
        for (j = i + 1U; j < n; ++j) {
            uint64_t common;
            if (adj[i * n + j] == 0U) {
                continue;
            }
            common = rows[i] & rows[j];
            if (j + 1U < n) {
                common &= ((~(uint64_t)0) << (j + 1U));
            } else {
                common = 0U;
            }
            while (common != 0U) {
                common &= common - 1U;
                ++total;
            }
        }
    }
    return total;
}
'''

T06_REF = r'''
#include <stddef.h>
#include <stdint.h>

int sc3_utf8_validate(const uint8_t *data, size_t n) {
    size_t i = 0U;
    while (i < n) {
        uint8_t c = data[i];
        if (c <= 0x7FU) {
            ++i;
            continue;
        }
        if (c >= 0xC2U && c <= 0xDFU) {
            if (i + 1U >= n) {
                return 0;
            }
            if (data[i + 1U] < 0x80U || data[i + 1U] > 0xBFU) {
                return 0;
            }
            i += 2U;
            continue;
        }
        if (c >= 0xE0U && c <= 0xEFU) {
            if (i + 2U >= n) {
                return 0;
            }
            if (data[i + 1U] < 0x80U || data[i + 1U] > 0xBFU) {
                return 0;
            }
            if (data[i + 2U] < 0x80U || data[i + 2U] > 0xBFU) {
                return 0;
            }
            if (c == 0xE0U && data[i + 1U] < 0xA0U) {
                return 0;
            }
            if (c == 0xEDU && data[i + 1U] > 0x9FU) {
                return 0;
            }
            i += 3U;
            continue;
        }
        if (c >= 0xF0U && c <= 0xF4U) {
            if (i + 3U >= n) {
                return 0;
            }
            if (data[i + 1U] < 0x80U || data[i + 1U] > 0xBFU) {
                return 0;
            }
            if (data[i + 2U] < 0x80U || data[i + 2U] > 0xBFU) {
                return 0;
            }
            if (data[i + 3U] < 0x80U || data[i + 3U] > 0xBFU) {
                return 0;
            }
            if (c == 0xF0U && data[i + 1U] < 0x90U) {
                return 0;
            }
            if (c == 0xF4U && data[i + 1U] > 0x8FU) {
                return 0;
            }
            i += 4U;
            continue;
        }
        return 0;
    }
    return 1;
}
'''

T06_OA = r'''
#include <stddef.h>
#include <stdint.h>

int sc3_utf8_validate_oa(const uint8_t *data, size_t n) {
    size_t i = 0U;
    while (i < n) {
        uint8_t c = data[i];
        size_t len;
        uint32_t cp;
        uint32_t minimum;
        size_t j;
        if (c < 0x80U) {
            ++i;
            continue;
        }
        if ((c & 0xE0U) == 0xC0U) {
            len = 2U;
            cp = (uint32_t)(c & 0x1FU);
            minimum = 0x80U;
        } else if ((c & 0xF0U) == 0xE0U) {
            len = 3U;
            cp = (uint32_t)(c & 0x0FU);
            minimum = 0x800U;
        } else if ((c & 0xF8U) == 0xF0U) {
            len = 4U;
            cp = (uint32_t)(c & 0x07U);
            minimum = 0x10000U;
        } else {
            return 0;
        }
        if (n - i < len) {
            return 0;
        }
        for (j = 1U; j < len; ++j) {
            uint8_t d = data[i + j];
            if ((d & 0xC0U) != 0x80U) {
                return 0;
            }
            cp = (cp << 6) | (uint32_t)(d & 0x3FU);
        }
        if (cp < minimum) {
            return 0;
        }
        if (cp > 0x10FFFFU) {
            return 0;
        }
        if (cp >= 0xD800U && cp <= 0xDFFFU) {
            return 0;
        }
        i += len;
    }
    return 1;
}
'''

T06_OB = r'''
#include <stddef.h>
#include <stdint.h>

int sc3_utf8_validate_ob(const uint8_t *data, size_t n) {
    size_t i = 0U;
    while (i < n) {
        uint8_t c = data[i];
        size_t need = 0U;
        uint8_t low = 0x80U;
        uint8_t high = 0xBFU;
        size_t t;
        if (c < 0x80U) {
            ++i;
            continue;
        }
        if (c >= 0xC2U && c <= 0xDFU) {
            need = 1U;
        } else if (c == 0xE0U) {
            need = 2U;
            low = 0xA0U;
        } else if ((c >= 0xE1U && c <= 0xECU) || c == 0xEEU || c == 0xEFU) {
            need = 2U;
        } else if (c == 0xEDU) {
            need = 2U;
            high = 0x9FU;
        } else if (c == 0xF0U) {
            need = 3U;
            low = 0x90U;
        } else if (c >= 0xF1U && c <= 0xF3U) {
            need = 3U;
        } else if (c == 0xF4U) {
            need = 3U;
            high = 0x8FU;
        } else {
            return 0;
        }
        if (need >= n - i) {
            return 0;
        }
        if (data[i + 1U] < low || data[i + 1U] > high) {
            return 0;
        }
        for (t = 2U; t <= need; ++t) {
            if (data[i + t] < 0x80U || data[i + t] > 0xBFU) {
                return 0;
            }
        }
        i += need + 1U;
    }
    return 1;
}
'''

T07_REF = r'''
#include <stddef.h>
#include <stdint.h>

int sc3_valid_sudoku_9x9(const uint8_t *board) {
    size_t r;
    size_t c;
    size_t br;
    size_t bc;
    for (r = 0U; r < 9U; ++r) {
        unsigned int seen = 0U;
        for (c = 0U; c < 9U; ++c) {
            unsigned int v = (unsigned int)board[r * 9U + c];
            unsigned int bit;
            if (v == 0U) {
                continue;
            }
            if (v > 9U) {
                return 0;
            }
            bit = 1U << v;
            if ((seen & bit) != 0U) {
                return 0;
            }
            seen |= bit;
        }
    }
    for (c = 0U; c < 9U; ++c) {
        unsigned int seen = 0U;
        for (r = 0U; r < 9U; ++r) {
            unsigned int v = (unsigned int)board[r * 9U + c];
            unsigned int bit;
            if (v == 0U) {
                continue;
            }
            bit = 1U << v;
            if ((seen & bit) != 0U) {
                return 0;
            }
            seen |= bit;
        }
    }
    for (br = 0U; br < 9U; br += 3U) {
        for (bc = 0U; bc < 9U; bc += 3U) {
            unsigned int seen = 0U;
            for (r = br; r < br + 3U; ++r) {
                for (c = bc; c < bc + 3U; ++c) {
                    unsigned int v = (unsigned int)board[r * 9U + c];
                    unsigned int bit;
                    if (v == 0U) {
                        continue;
                    }
                    bit = 1U << v;
                    if ((seen & bit) != 0U) {
                        return 0;
                    }
                    seen |= bit;
                }
            }
        }
    }
    return 1;
}
'''

T07_OA = r'''
#include <stddef.h>
#include <stdint.h>

int sc3_valid_sudoku_9x9_oa(const uint8_t *board) {
    size_t r;
    size_t c;
    for (r = 0U; r < 9U; ++r) {
        for (c = 0U; c < 9U; ++c) {
            unsigned int v = (unsigned int)board[r * 9U + c];
            size_t c2;
            size_t r2;
            size_t r3;
            size_t c3;
            if (v == 0U) {
                continue;
            }
            if (v > 9U) {
                return 0;
            }
            for (c2 = c + 1U; c2 < 9U; ++c2) {
                if ((unsigned int)board[r * 9U + c2] == v) {
                    return 0;
                }
            }
            for (r2 = r + 1U; r2 < 9U; ++r2) {
                if ((unsigned int)board[r2 * 9U + c] == v) {
                    return 0;
                }
            }
            for (r3 = (r / 3U) * 3U; r3 < (r / 3U) * 3U + 3U; ++r3) {
                for (c3 = (c / 3U) * 3U; c3 < (c / 3U) * 3U + 3U; ++c3) {
                    if (r3 * 9U + c3 > r * 9U + c
                        && (unsigned int)board[r3 * 9U + c3] == v) {
                        return 0;
                    }
                }
            }
        }
    }
    return 1;
}
'''

T07_OB = r'''
#include <stddef.h>
#include <stdint.h>

int sc3_valid_sudoku_9x9_ob(const uint8_t *board) {
    uint16_t used[27];
    size_t i;
    for (i = 0U; i < 27U; ++i) {
        used[i] = 0U;
    }
    for (i = 0U; i < 81U; ++i) {
        unsigned int v = (unsigned int)board[i];
        size_t r = i / 9U;
        size_t c = i % 9U;
        size_t box = 18U + (r / 3U) * 3U + (c / 3U);
        uint16_t bit;
        if (v == 0U) {
            continue;
        }
        if (v > 9U) {
            return 0;
        }
        bit = (uint16_t)(1U << v);
        if ((used[r] & bit) != 0U) {
            return 0;
        }
        if ((used[9U + c] & bit) != 0U) {
            return 0;
        }
        if ((used[box] & bit) != 0U) {
            return 0;
        }
        used[r] = (uint16_t)(used[r] | bit);
        used[9U + c] = (uint16_t)(used[9U + c] | bit);
        used[box] = (uint16_t)(used[box] | bit);
    }
    return 1;
}
'''

T08_REF = r'''
#include <stddef.h>
#include <stdint.h>

int64_t sc3_house_robber_i64(const int32_t *a, size_t n) {
    int64_t prev2 = 0;
    int64_t prev1 = 0;
    size_t i;
    for (i = 0U; i < n; ++i) {
        int64_t take = prev2 + (int64_t)a[i];
        int64_t skip = prev1;
        int64_t best = take > skip ? take : skip;
        prev2 = prev1;
        prev1 = best;
    }
    return prev1;
}
'''

T08_OA = r'''
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

int64_t sc3_house_robber_i64_oa(const int32_t *a, size_t n) {
    int64_t *dp;
    size_t i;
    int64_t answer;
    if (n == 0U) {
        return 0;
    }
    dp = (int64_t *)malloc((n + 1U) * sizeof(int64_t));
    if (dp == NULL) {
        return 0;
    }
    dp[0] = 0;
    dp[1] = (int64_t)a[0];
    for (i = 2U; i <= n; ++i) {
        int64_t take = dp[i - 2U] + (int64_t)a[i - 1U];
        int64_t skip = dp[i - 1U];
        dp[i] = take > skip ? take : skip;
    }
    answer = dp[n];
    free(dp);
    return answer;
}
'''

T08_OB = r'''
#include <stddef.h>
#include <stdint.h>

static int64_t sc3_house_robber_i64_ob_rec(const int32_t *a, size_t n, size_t i) {
    int64_t skip;
    int64_t take;
    if (i >= n) {
        return 0;
    }
    skip = sc3_house_robber_i64_ob_rec(a, n, i + 1U);
    take = (int64_t)a[i] + sc3_house_robber_i64_ob_rec(a, n, i + 2U);
    return skip > take ? skip : take;
}

int64_t sc3_house_robber_i64_ob(const int32_t *a, size_t n) {
    if (n > 22U) {
        return -1;
    }
    return sc3_house_robber_i64_ob_rec(a, n, 0U);
}
'''

T09_REF = r'''
#include <stddef.h>
#include <stdint.h>

int64_t sc3_burst_balloons_i64(const int32_t *nums, size_t n) {
    int64_t v[42];
    int64_t dp[42][42];
    size_t i;
    size_t len;
    size_t k;
    if (n > 40U) {
        return 0;
    }
    if (n == 0U) {
        return 0;
    }
    v[0] = 1;
    for (i = 0U; i < n; ++i) {
        v[i + 1U] = (int64_t)nums[i];
    }
    v[n + 1U] = 1;
    for (i = 0U; i <= n + 1U; ++i) {
        size_t j;
        for (j = 0U; j <= n + 1U; ++j) {
            dp[i][j] = 0;
        }
    }
    for (len = 2U; len <= n + 1U; ++len) {
        for (i = 0U; i + len <= n + 1U; ++i) {
            size_t j = i + len;
            int64_t best = 0;
            for (k = i + 1U; k < j; ++k) {
                int64_t candidate = dp[i][k] + dp[k][j] + v[i] * v[k] * v[j];
                if (candidate > best) {
                    best = candidate;
                }
            }
            dp[i][j] = best;
        }
    }
    return dp[0][n + 1U];
}
'''

T09_OA = r'''
#include <stddef.h>
#include <stdint.h>

static int64_t sc3_burst_balloons_i64_oa_rec(const int64_t *v, size_t i, size_t j,
                                             int64_t memo[42][42],
                                             unsigned char seen[42][42]) {
    int64_t best = 0;
    size_t k;
    if (j <= i + 1U) {
        return 0;
    }
    if (seen[i][j] != 0U) {
        return memo[i][j];
    }
    for (k = i + 1U; k < j; ++k) {
        int64_t candidate = sc3_burst_balloons_i64_oa_rec(v, i, k, memo, seen)
                            + sc3_burst_balloons_i64_oa_rec(v, k, j, memo, seen)
                            + v[i] * v[k] * v[j];
        if (candidate > best) {
            best = candidate;
        }
    }
    seen[i][j] = 1U;
    memo[i][j] = best;
    return best;
}

int64_t sc3_burst_balloons_i64_oa(const int32_t *nums, size_t n) {
    int64_t v[42];
    int64_t memo[42][42];
    unsigned char seen[42][42];
    size_t i;
    size_t j;
    if (n > 40U) {
        return 0;
    }
    v[0] = 1;
    for (i = 0U; i < n; ++i) {
        v[i + 1U] = (int64_t)nums[i];
    }
    v[n + 1U] = 1;
    for (i = 0U; i < 42U; ++i) {
        for (j = 0U; j < 42U; ++j) {
            memo[i][j] = 0;
            seen[i][j] = 0U;
        }
    }
    return sc3_burst_balloons_i64_oa_rec(v, 0U, n + 1U, memo, seen);
}
'''

T09_OB = r'''
#include <stddef.h>
#include <stdint.h>

static int64_t sc3_burst_balloons_i64_ob_sim(const int32_t *nums, size_t n,
                                             const size_t *order) {
    int64_t cur[41];
    unsigned char removed[41];
    int64_t total = 0;
    size_t i;
    size_t t;
    cur[0] = 1;
    for (i = 0U; i < n; ++i) {
        cur[i + 1U] = (int64_t)nums[i];
    }
    cur[n + 1U] = 1;
    for (i = 0U; i <= n + 1U; ++i) {
        removed[i] = 0U;
    }
    for (t = 0U; t < n; ++t) {
        size_t pos = order[t] + 1U;
        size_t left = pos - 1U;
        size_t right = pos + 1U;
        while (removed[left] != 0U) {
            --left;
        }
        while (removed[right] != 0U) {
            ++right;
        }
        total += cur[left] * cur[pos] * cur[right];
        removed[pos] = 1U;
    }
    return total;
}

static void sc3_burst_balloons_i64_ob_perm(const int32_t *nums, size_t n,
                                           size_t depth, size_t *order,
                                           unsigned char *used, int64_t *best) {
    size_t i;
    if (depth == n) {
        int64_t value = sc3_burst_balloons_i64_ob_sim(nums, n, order);
        if (value > *best) {
            *best = value;
        }
        return;
    }
    for (i = 0U; i < n; ++i) {
        if (used[i] == 0U) {
            used[i] = 1U;
            order[depth] = i;
            sc3_burst_balloons_i64_ob_perm(nums, n, depth + 1U, order, used, best);
            used[i] = 0U;
        }
    }
}

int64_t sc3_burst_balloons_i64_ob(const int32_t *nums, size_t n) {
    size_t order[6];
    unsigned char used[6];
    size_t i;
    int64_t best = 0;
    if (n > 6U) {
        return -1;
    }
    for (i = 0U; i < n; ++i) {
        used[i] = 0U;
    }
    sc3_burst_balloons_i64_ob_perm(nums, n, 0U, order, used, &best);
    return best;
}
'''

T10_REF = r'''
#include <stddef.h>
#include <stdint.h>

uint32_t sc3_euler_totient_u32(uint32_t n) {
    uint32_t result = n;
    uint32_t m = n;
    uint32_t p;
    for (p = 2U; (uint64_t)p * (uint64_t)p <= (uint64_t)m; ++p) {
        if (m % p == 0U) {
            while (m % p == 0U) {
                m /= p;
            }
            result -= result / p;
        }
    }
    if (m > 1U) {
        result -= result / m;
    }
    return result;
}
'''

T10_OA = r'''
#include <stddef.h>
#include <stdint.h>

#define SC3_TOTIENT_LIMIT 1000000U

uint32_t sc3_euler_totient_u32_oa(uint32_t n) {
    static uint32_t phi[SC3_TOTIENT_LIMIT + 1U];
    static unsigned char built = 0U;
    uint32_t i;
    uint32_t j;
    if (built == 0U) {
        for (i = 0U; i <= SC3_TOTIENT_LIMIT; ++i) {
            phi[i] = i;
        }
        for (i = 2U; i <= SC3_TOTIENT_LIMIT; ++i) {
            if (phi[i] == i) {
                for (j = i; j <= SC3_TOTIENT_LIMIT; j += i) {
                    phi[j] -= phi[j] / i;
                }
            }
        }
        built = 1U;
    }
    if (n > SC3_TOTIENT_LIMIT) {
        return 0U;
    }
    return phi[n];
}
'''

T10_OB = r'''
#include <stddef.h>
#include <stdint.h>

static uint32_t sc3_euler_totient_u32_ob_gcd(uint32_t a, uint32_t b) {
    while (b != 0U) {
        uint32_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

uint32_t sc3_euler_totient_u32_ob(uint32_t n) {
    uint32_t k;
    uint32_t count = 0U;
    if (n > 2000U) {
        return 0U;
    }
    for (k = 1U; k <= n; ++k) {
        if (sc3_euler_totient_u32_ob_gcd(k, n) == 1U) {
            ++count;
        }
    }
    return count;
}
'''

T11_REF = r'''
#include <stddef.h>
#include <stdint.h>

void sc3_conway_next_generation(const uint8_t *cur, uint8_t *next,
                                size_t rows, size_t cols) {
    size_t r;
    size_t c;
    for (r = 0U; r < rows; ++r) {
        for (c = 0U; c < cols; ++c) {
            int count = 0;
            int dr;
            int dc;
            for (dr = -1; dr <= 1; ++dr) {
                for (dc = -1; dc <= 1; ++dc) {
                    int rr;
                    int cc;
                    if (dr == 0 && dc == 0) {
                        continue;
                    }
                    rr = (int)r + dr;
                    cc = (int)c + dc;
                    if (rr >= 0 && cc >= 0 && (size_t)rr < rows
                        && (size_t)cc < cols) {
                        count += (int)cur[(size_t)rr * cols + (size_t)cc];
                    }
                }
            }
            if (cur[r * cols + c] != 0U) {
                next[r * cols + c] = (count == 2 || count == 3) ? 1U : 0U;
            } else {
                next[r * cols + c] = (count == 3) ? 1U : 0U;
            }
        }
    }
}
'''

T11_OA = r'''
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

void sc3_conway_next_generation_oa(const uint8_t *cur, uint8_t *next,
                                   size_t rows, size_t cols) {
    size_t w = cols + 2U;
    size_t h = rows + 2U;
    uint8_t *pad = (uint8_t *)calloc(w * h, sizeof(uint8_t));
    size_t r;
    size_t c;
    size_t dr;
    size_t dc;
    if (pad == NULL) {
        return;
    }
    for (r = 0U; r < rows; ++r) {
        for (c = 0U; c < cols; ++c) {
            pad[(r + 1U) * w + (c + 1U)] = cur[r * cols + c];
        }
    }
    for (r = 0U; r < rows; ++r) {
        for (c = 0U; c < cols; ++c) {
            int count = 0;
            for (dr = 0U; dr < 3U; ++dr) {
                for (dc = 0U; dc < 3U; ++dc) {
                    count += (int)pad[(r + dr) * w + (c + dc)];
                }
            }
            count -= (int)pad[(r + 1U) * w + (c + 1U)];
            if (pad[(r + 1U) * w + (c + 1U)] != 0U) {
                next[r * cols + c] = (count == 2 || count == 3) ? 1U : 0U;
            } else {
                next[r * cols + c] = (count == 3) ? 1U : 0U;
            }
        }
    }
    free(pad);
}
'''

T11_OB = r'''
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

void sc3_conway_next_generation_ob(const uint8_t *cur, uint8_t *next,
                                   size_t rows, size_t cols) {
    uint8_t *counts = (uint8_t *)calloc(rows * cols, sizeof(uint8_t));
    size_t r;
    size_t c;
    size_t i;
    if (counts == NULL) {
        return;
    }
    for (r = 0U; r < rows; ++r) {
        for (c = 0U; c < cols; ++c) {
            int dr;
            int dc;
            if (cur[r * cols + c] == 0U) {
                continue;
            }
            for (dr = -1; dr <= 1; ++dr) {
                for (dc = -1; dc <= 1; ++dc) {
                    int rr;
                    int cc;
                    if (dr == 0 && dc == 0) {
                        continue;
                    }
                    rr = (int)r + dr;
                    cc = (int)c + dc;
                    if (rr >= 0 && cc >= 0 && (size_t)rr < rows
                        && (size_t)cc < cols) {
                        ++counts[(size_t)rr * cols + (size_t)cc];
                    }
                }
            }
        }
    }
    for (i = 0U; i < rows * cols; ++i) {
        int count = (int)counts[i];
        if (cur[i] != 0U) {
            next[i] = (count == 2 || count == 3) ? 1U : 0U;
        } else {
            next[i] = (count == 3) ? 1U : 0U;
        }
    }
    free(counts);
}
'''

T12_REF = r'''
#include <stddef.h>
#include <stdint.h>

int sc3_next_permutation_i32(int32_t *a, size_t n) {
    size_t pivot;
    size_t i;
    size_t j;
    size_t l;
    size_t r;
    if (n < 2U) {
        return 0;
    }
    pivot = n;
    while (pivot > 1U && a[pivot - 2U] >= a[pivot - 1U]) {
        --pivot;
    }
    if (pivot == 1U) {
        for (l = 0U, r = n - 1U; l < r; ++l, --r) {
            int32_t tmp = a[l];
            a[l] = a[r];
            a[r] = tmp;
        }
        return 0;
    }
    i = pivot - 2U;
    j = n - 1U;
    while (a[j] <= a[i]) {
        --j;
    }
    {
        int32_t tmp = a[i];
        a[i] = a[j];
        a[j] = tmp;
    }
    for (l = i + 1U, r = n - 1U; l < r; ++l, --r) {
        int32_t tmp = a[l];
        a[l] = a[r];
        a[r] = tmp;
    }
    return 1;
}
'''

T12_OA = r'''
#include <stddef.h>
#include <stdint.h>

static int sc3_next_permutation_i32_oa_less(const int32_t *a, const int32_t *b,
                                             size_t n) {
    size_t i;
    for (i = 0U; i < n; ++i) {
        if (a[i] != b[i]) {
            return a[i] < b[i];
        }
    }
    return 0;
}

static void sc3_next_permutation_i32_oa_eval(const int32_t *work, size_t n,
                                             const int32_t *original,
                                             int *has_best, int32_t *best,
                                             int *has_min, int32_t *minimum) {
    size_t i;
    int is_original = 1;
    int is_less_than_min;
    for (i = 0U; i < n; ++i) {
        if (work[i] != original[i]) {
            is_original = 0;
            break;
        }
    }
    is_less_than_min = (!*has_min) || sc3_next_permutation_i32_oa_less(work, minimum, n);
    if (is_less_than_min) {
        for (i = 0U; i < n; ++i) {
            minimum[i] = work[i];
        }
        *has_min = 1;
    }
    if (is_original) {
        return;
    }
    if (!sc3_next_permutation_i32_oa_less(original, work, n)) {
        return;
    }
    if (!*has_best || sc3_next_permutation_i32_oa_less(work, best, n)) {
        for (i = 0U; i < n; ++i) {
            best[i] = work[i];
        }
        *has_best = 1;
    }
}

static void sc3_next_permutation_i32_oa_heap(size_t k, int32_t *work, size_t n,
                                             const int32_t *original,
                                             int *has_best, int32_t *best,
                                             int *has_min, int32_t *minimum) {
    size_t i;
    if (k == 1U) {
        sc3_next_permutation_i32_oa_eval(work, n, original, has_best, best,
                                         has_min, minimum);
        return;
    }
    for (i = 0U; i < k - 1U; ++i) {
        sc3_next_permutation_i32_oa_heap(k - 1U, work, n, original, has_best,
                                         best, has_min, minimum);
        if (k % 2U == 0U) {
            int32_t tmp = work[i];
            work[i] = work[k - 1U];
            work[k - 1U] = tmp;
        } else {
            int32_t tmp = work[0];
            work[0] = work[k - 1U];
            work[k - 1U] = tmp;
        }
    }
    sc3_next_permutation_i32_oa_heap(k - 1U, work, n, original, has_best, best,
                                     has_min, minimum);
}

int sc3_next_permutation_i32_oa(int32_t *a, size_t n) {
    int32_t original[8];
    int32_t work[8];
    int32_t best[8];
    int32_t minimum[8];
    size_t i;
    int has_best = 0;
    int has_min = 0;
    if (n > 8U) {
        return -1;
    }
    for (i = 0U; i < n; ++i) {
        original[i] = a[i];
        work[i] = a[i];
    }
    if (n == 0U) {
        return 0;
    }
    sc3_next_permutation_i32_oa_heap(n, work, n, original, &has_best, best,
                                     &has_min, minimum);
    if (has_best) {
        for (i = 0U; i < n; ++i) {
            a[i] = best[i];
        }
        return 1;
    }
    for (i = 0U; i < n; ++i) {
        a[i] = minimum[i];
    }
    return 0;
}
'''

T12_OB = r'''
#include <stddef.h>
#include <stdint.h>

int sc3_next_permutation_i32_ob(int32_t *a, size_t n) {
    size_t i;
    size_t j;
    size_t k;
    if (n < 2U) {
        return 0;
    }
    i = n - 1U;
    while (i > 0U && a[i - 1U] >= a[i]) {
        --i;
    }
    if (i == 0U) {
        for (k = 1U; k < n; ++k) {
            int32_t key = a[k];
            size_t t = k;
            while (t > 0U && a[t - 1U] > key) {
                a[t] = a[t - 1U];
                --t;
            }
            a[t] = key;
        }
        return 0;
    }
    j = n - 1U;
    while (a[j] <= a[i - 1U]) {
        --j;
    }
    {
        int32_t tmp = a[i - 1U];
        a[i - 1U] = a[j];
        a[j] = tmp;
    }
    for (k = i + 1U; k < n; ++k) {
        int32_t key = a[k];
        size_t t = k;
        while (t > i && a[t - 1U] > key) {
            a[t] = a[t - 1U];
            --t;
        }
        a[t] = key;
    }
    return 1;
}
'''

T13_REF = r'''
#include <stddef.h>
#include <stdint.h>

int sc3_min_jumps_i32(const int32_t *a, size_t n) {
    size_t i;
    size_t current_end = 0U;
    size_t farthest = 0U;
    int jumps = 0;
    if (n <= 1U) {
        return 0;
    }
    for (i = 0U; i < n - 1U; ++i) {
        size_t reach = i + (size_t)a[i];
        if (reach > n - 1U) {
            reach = n - 1U;
        }
        if (reach > farthest) {
            farthest = reach;
        }
        if (i == current_end) {
            ++jumps;
            current_end = farthest;
            if (current_end >= n - 1U) {
                return jumps;
            }
            if (current_end <= i) {
                return -1;
            }
        }
    }
    return current_end >= n - 1U ? jumps : -1;
}
'''

T13_OA = r'''
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

int sc3_min_jumps_i32_oa(const int32_t *a, size_t n) {
    int *dist;
    size_t *queue;
    size_t head = 0U;
    size_t tail = 0U;
    size_t i;
    if (n <= 1U) {
        return 0;
    }
    dist = (int *)malloc(n * sizeof(int));
    queue = (size_t *)malloc(n * sizeof(size_t));
    if (dist == NULL || queue == NULL) {
        free(dist);
        free(queue);
        return -1;
    }
    for (i = 0U; i < n; ++i) {
        dist[i] = -1;
    }
    dist[0] = 0;
    queue[tail++] = 0U;
    while (head < tail) {
        size_t u = queue[head++];
        size_t reach;
        size_t v;
        if (u == n - 1U) {
            int answer = dist[u];
            free(dist);
            free(queue);
            return answer;
        }
        reach = u + (size_t)a[u];
        if (reach > n - 1U) {
            reach = n - 1U;
        }
        for (v = u + 1U; v <= reach; ++v) {
            if (dist[v] < 0) {
                dist[v] = dist[u] + 1;
                queue[tail++] = v;
            }
        }
    }
    free(dist);
    free(queue);
    return -1;
}
'''

T13_OB = r'''
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

int sc3_min_jumps_i32_ob(const int32_t *a, size_t n) {
    int *dp;
    size_t i;
    size_t j;
    int answer;
    const int unreachable = 1000000000;
    if (n <= 1U) {
        return 0;
    }
    if (n > 2000U) {
        return -1;
    }
    dp = (int *)malloc(n * sizeof(int));
    if (dp == NULL) {
        return -1;
    }
    dp[n - 1U] = 0;
    for (i = n - 1U; i > 0U; --i) {
        size_t at = i - 1U;
        size_t reach = at + (size_t)a[at];
        int best = unreachable;
        if (reach > n - 1U) {
            reach = n - 1U;
        }
        for (j = at + 1U; j <= reach; ++j) {
            if (dp[j] < best) {
                best = dp[j];
            }
        }
        dp[at] = (best < unreachable) ? best + 1 : unreachable;
    }
    answer = dp[0];
    free(dp);
    return answer >= unreachable ? -1 : answer;
}
'''

T14_REF = r'''
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

typedef struct {
    int32_t width;
    int32_t height;
} sc3_russian_doll_max_env;

static int sc3_russian_doll_max_cmp(const void *left, const void *right) {
    const sc3_russian_doll_max_env *a =
        (const sc3_russian_doll_max_env *)left;
    const sc3_russian_doll_max_env *b =
        (const sc3_russian_doll_max_env *)right;
    if (a->width != b->width) {
        return (a->width > b->width) - (a->width < b->width);
    }
    return (a->height < b->height) - (a->height > b->height);
}

int sc3_russian_doll_max(const int32_t *width, const int32_t *height, size_t n) {
    sc3_russian_doll_max_env *env;
    int32_t *tails;
    size_t i;
    size_t length = 0U;
    if (n == 0U) {
        return 0;
    }
    env = (sc3_russian_doll_max_env *)malloc(n * sizeof(*env));
    tails = (int32_t *)malloc(n * sizeof(int32_t));
    if (env == NULL || tails == NULL) {
        free(env);
        free(tails);
        return 0;
    }
    for (i = 0U; i < n; ++i) {
        env[i].width = width[i];
        env[i].height = height[i];
    }
    qsort(env, n, sizeof(*env), sc3_russian_doll_max_cmp);
    for (i = 0U; i < n; ++i) {
        int32_t x = env[i].height;
        size_t lo = 0U;
        size_t hi = length;
        while (lo < hi) {
            size_t mid = lo + (hi - lo) / 2U;
            if (tails[mid] < x) {
                lo = mid + 1U;
            } else {
                hi = mid;
            }
        }
        tails[lo] = x;
        if (lo == length) {
            ++length;
        }
    }
    free(env);
    free(tails);
    return (int)length;
}
'''

T14_OA = r'''
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

typedef struct {
    int32_t width;
    int32_t height;
} sc3_russian_doll_max_oa_env;

static int sc3_russian_doll_max_oa_cmp(const void *left, const void *right) {
    const sc3_russian_doll_max_oa_env *a =
        (const sc3_russian_doll_max_oa_env *)left;
    const sc3_russian_doll_max_oa_env *b =
        (const sc3_russian_doll_max_oa_env *)right;
    if (a->width != b->width) {
        return (a->width > b->width) - (a->width < b->width);
    }
    return (a->height > b->height) - (a->height < b->height);
}

int sc3_russian_doll_max_oa(const int32_t *width, const int32_t *height, size_t n) {
    sc3_russian_doll_max_oa_env *env;
    int *dp;
    size_t i;
    size_t j;
    int answer = 0;
    if (n == 0U) {
        return 0;
    }
    if (n > 2000U) {
        return -1;
    }
    env = (sc3_russian_doll_max_oa_env *)malloc(n * sizeof(*env));
    dp = (int *)malloc(n * sizeof(int));
    if (env == NULL || dp == NULL) {
        free(env);
        free(dp);
        return 0;
    }
    for (i = 0U; i < n; ++i) {
        env[i].width = width[i];
        env[i].height = height[i];
    }
    qsort(env, n, sizeof(*env), sc3_russian_doll_max_oa_cmp);
    for (i = 0U; i < n; ++i) {
        dp[i] = 1;
        for (j = 0U; j < i; ++j) {
            if (env[j].width < env[i].width && env[j].height < env[i].height
                && dp[j] + 1 > dp[i]) {
                dp[i] = dp[j] + 1;
            }
        }
        if (dp[i] > answer) {
            answer = dp[i];
        }
    }
    free(env);
    free(dp);
    return answer;
}
'''

T14_OB = r'''
#include <stddef.h>
#include <stdint.h>

static int sc3_russian_doll_max_ob_dfs(const int32_t *width,
                                       const int32_t *height, size_t n,
                                       size_t from) {
    int best = 0;
    size_t j;
    for (j = 0U; j < n; ++j) {
        if (width[j] < width[from] && height[j] < height[from]) {
            int candidate = sc3_russian_doll_max_ob_dfs(width, height, n, j);
            if (candidate > best) {
                best = candidate;
            }
        }
    }
    return 1 + best;
}

int sc3_russian_doll_max_ob(const int32_t *width, const int32_t *height, size_t n) {
    int best = 0;
    size_t i;
    if (n > 10U) {
        return -1;
    }
    for (i = 0U; i < n; ++i) {
        int candidate = sc3_russian_doll_max_ob_dfs(width, height, n, i);
        if (candidate > best) {
            best = candidate;
        }
    }
    return best;
}
'''

T15_REF = r'''
#include <stddef.h>
#include <stdint.h>

void sc3_matrix_multiply_i32(const int32_t *a, const int32_t *b, int32_t *c,
                             size_t m, size_t k, size_t n) {
    size_t i;
    size_t j;
    size_t t;
    for (i = 0U; i < m; ++i) {
        for (j = 0U; j < n; ++j) {
            int64_t sum = 0;
            for (t = 0U; t < k; ++t) {
                sum += (int64_t)a[i * k + t] * (int64_t)b[t * n + j];
            }
            c[i * n + j] = (int32_t)sum;
        }
    }
}
'''

T15_OA = r'''
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

void sc3_matrix_multiply_i32_oa(const int32_t *a, const int32_t *b, int32_t *c,
                                size_t m, size_t k, size_t n) {
    int64_t *acc = (int64_t *)calloc(m * n, sizeof(int64_t));
    size_t i;
    size_t t;
    size_t j;
    if (acc == NULL) {
        return;
    }
    for (i = 0U; i < m; ++i) {
        for (t = 0U; t < k; ++t) {
            for (j = 0U; j < n; ++j) {
                acc[i * n + j] += (int64_t)a[i * k + t] * (int64_t)b[t * n + j];
            }
        }
    }
    for (i = 0U; i < m * n; ++i) {
        c[i] = (int32_t)acc[i];
    }
    free(acc);
}
'''

T15_OB = r'''
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

void sc3_matrix_multiply_i32_ob(const int32_t *a, const int32_t *b, int32_t *c,
                                size_t m, size_t k, size_t n) {
    int32_t *bt = (int32_t *)malloc(k * n * sizeof(int32_t));
    size_t i;
    size_t j;
    size_t t;
    if (bt == NULL) {
        return;
    }
    for (t = 0U; t < k; ++t) {
        for (j = 0U; j < n; ++j) {
            bt[j * k + t] = b[t * n + j];
        }
    }
    for (j = 0U; j < n; ++j) {
        for (i = 0U; i < m; ++i) {
            int64_t sum = 0;
            for (t = 0U; t < k; ++t) {
                sum += (int64_t)a[i * k + t] * (int64_t)bt[j * k + t];
            }
            c[i * n + j] = (int32_t)sum;
        }
    }
    free(bt);
}
'''

T16_REF = r'''
#include <stddef.h>

size_t sc3_longest_common_prefix(const char *const *words, size_t n, char *out) {
    size_t length = 0U;
    size_t i;
    size_t j;
    if (n == 0U) {
        out[0] = '\0';
        return 0U;
    }
    while (words[0][length] != '\0') {
        ++length;
    }
    for (i = 1U; i < n && length > 0U; ++i) {
        j = 0U;
        while (j < length && words[i][j] != '\0'
               && words[i][j] == words[0][j]) {
            ++j;
        }
        length = j;
    }
    for (j = 0U; j < length; ++j) {
        out[j] = words[0][j];
    }
    out[length] = '\0';
    return length;
}
'''

T16_OA = r'''
#include <stddef.h>

size_t sc3_longest_common_prefix_oa(const char *const *words, size_t n, char *out) {
    size_t min_length;
    size_t i;
    size_t j;
    if (n == 0U) {
        out[0] = '\0';
        return 0U;
    }
    min_length = 0U;
    while (words[0][min_length] != '\0') {
        ++min_length;
    }
    for (i = 1U; i < n; ++i) {
        size_t length = 0U;
        while (words[i][length] != '\0') {
            ++length;
        }
        if (length < min_length) {
            min_length = length;
        }
    }
    for (j = 0U; j < min_length; ++j) {
        for (i = 1U; i < n; ++i) {
            if (words[i][j] != words[0][j]) {
                out[j] = '\0';
                return j;
            }
        }
        out[j] = words[0][j];
    }
    out[min_length] = '\0';
    return min_length;
}
'''

T16_OB = r'''
#include <stddef.h>

static int sc3_longest_common_prefix_ob_share(const char *const *words, size_t n,
                                               size_t length) {
    size_t i;
    size_t j;
    for (i = 1U; i < n; ++i) {
        for (j = 0U; j < length; ++j) {
            if (words[i][j] != words[0][j]) {
                return 0;
            }
        }
    }
    return 1;
}

size_t sc3_longest_common_prefix_ob(const char *const *words, size_t n, char *out) {
    size_t min_length;
    size_t i;
    size_t lo;
    size_t hi;
    size_t j;
    if (n == 0U) {
        out[0] = '\0';
        return 0U;
    }
    min_length = 0U;
    while (words[0][min_length] != '\0') {
        ++min_length;
    }
    for (i = 1U; i < n; ++i) {
        size_t length = 0U;
        while (words[i][length] != '\0') {
            ++length;
        }
        if (length < min_length) {
            min_length = length;
        }
    }
    lo = 0U;
    hi = min_length;
    while (lo < hi) {
        size_t mid = lo + (hi - lo + 1U) / 2U;
        if (sc3_longest_common_prefix_ob_share(words, n, mid)) {
            lo = mid;
        } else {
            hi = mid - 1U;
        }
    }
    for (j = 0U; j < lo; ++j) {
        out[j] = words[0][j];
    }
    out[lo] = '\0';
    return lo;
}
'''

# ---------------------------------------------------------------------------
# Task records: prompt, signature, preconditions, boundary vectors, family
# ---------------------------------------------------------------------------

def adj_from_edges(n, edges):
    m = [[0] * n for _ in range(n)]
    for u, v in edges:
        m[u][v] = 1
        m[v][u] = 1
    return m


K64 = adj_from_edges(64, [(i, j) for i in range(64) for j in range(i + 1, 64)])
SUDOKU_BASE = [((3 * (r % 3) + r // 3 + c) % 9) + 1 for r in range(9) for c in range(9)]


def sudoku_with(changes, base=None):
    out = list(base if base is not None else [0] * 81)
    for index, value in changes.items():
        out[index] = value
    return out


SUDOKU_PARTIAL = list(SUDOKU_BASE)
for _i in range(0, 81, 3):
    SUDOKU_PARTIAL[_i] = 0


def conway(grid):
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
            if grid[r][c]:
                out[r][c] = 1 if count in (2, 3) else 0
            else:
                out[r][c] = 1 if count == 3 else 0
    return out


CONWAY_BLINKER = [[0, 0, 0], [1, 1, 1], [0, 0, 0]]
CONWAY_BLOCK = [[1, 1], [1, 1]]
CONWAY_GLIDER = [[0, 1, 0, 0, 0], [0, 0, 1, 0, 0], [1, 1, 1, 0, 0],
                 [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]]
CONWAY_CHECKER = [[(r + c) % 2 for c in range(4)] for r in range(4)]


def mv(value):
    return {"input": {"value": value}, "expected": value}


TASKS = [
    {
        "id": "sc3_mex_positive_i64",
        "title": "Smallest missing positive integer in an int64 array (new sc3 identity)",
        "signature": "int64_t sc3_mex_positive_i64(const int64_t *values, size_t n)",
        "preconditions": ["0 <= n <= 200000", "values has n int64 elements when n > 0 and may be NULL when n == 0",
                          "answer is always in [1, n + 1]"],
        "prompt": (
            "Write a C99 function named `sc3_mex_positive_i64` with exactly this signature:\n\n"
            "    int64_t sc3_mex_positive_i64(const int64_t *values, size_t n);\n\n"
            "Preconditions: `0 <= n <= 200000`; `values` points to `n` signed 64-bit integers when\n"
            "`n > 0` and may be NULL when `n == 0`. Return the smallest positive integer that does\n"
            "not occur among the `n` values. The answer is always in `[1, n + 1]`; values that are\n"
            "not positive, or that exceed `n + 1`, cannot change which integer in that range is\n"
            "missing. Do not modify `values`. Include every standard header you use.\n"
        ),
        "reference_entry": "sc3_mex_positive_i64",
        "oracle_a_entry": "sc3_mex_positive_i64_oa",
        "oracle_b_entry": "sc3_mex_positive_i64_ob",
        "reference_solution": T01_REF.strip() + "\n",
        "oracle_a": T01_OA.strip() + "\n",
        "oracle_b": T01_OB.strip() + "\n",
        "oracle_strategy": (
            "Reference marks values in a bitset and scans upward; oracle A uses a calloc'd byte "
            "array of length n+2; oracle B copies and qsort's all values then walks the sorted "
            "prefix looking for the first gap. Three different data structures / orders."
        ),
        "oracle_limits": "All three cover the stated domain (n <= 200000).",
        "boundary_vectors": [
            {"input": {"values": []}, "expected": 1},
            {"input": {"values": [1]}, "expected": 2},
            {"input": {"values": [-5, 0]}, "expected": 1},
            {"input": {"values": [2]}, "expected": 1},
            {"input": {"values": [1, 2, 4]}, "expected": 3},
            {"input": {"values": [1, 2, 3, 4]}, "expected": 5},
            {"input": {"values": [1, 1, 1, 1]}, "expected": 2},
            {"input": {"values": [-9223372036854775808, 9223372036854775807, 0, 1]}, "expected": 2},
            {"input": {"values": [3, 2]}, "expected": 1},
            {"input": {"values": [2, 3, 4]}, "expected": 1},
            {"input": {"values": [5, 6, 7, 8, 9]}, "expected": 1},
        ],
        "property_family": (
            "For 200 seeded samples use n in 0..40 and values drawn from -10..n+5 (duplicates and "
            "negatives included); compare reference, oracle A, oracle B and Python's set-based mex. "
            "Add a constructed n=200000 boundary with values 1..200000 (answer 200001) and a shuffled "
            "large sample; those large calls use reference and oracle A only."
        ),
    },
    {
        "id": "sc3_max_chunks_sorted_i32",
        "title": "Maximum number of chunks whose individual sorts make the whole array sorted",
        "signature": "int sc3_max_chunks_sorted_i32(const int32_t *a, size_t n)",
        "preconditions": ["1 <= n <= 100000", "a has n int32 elements; duplicates allowed"],
        "prompt": (
            "Write a C99 function named `sc3_max_chunks_sorted_i32` with exactly this signature:\n\n"
            "    int sc3_max_chunks_sorted_i32(const int32_t *a, size_t n);\n\n"
            "Preconditions: `1 <= n <= 100000`; `a` points to `n` signed 32-bit integers (duplicates\n"
            "are allowed).\n\n"
            "A partition into chunks chooses cut positions `0 = c0 < c1 < ... < ck = n`. It is valid\n"
            "if sorting each chunk `a[c_i .. c_{i+1}-1]` individually in nondecreasing order and then\n"
            "concatenating the chunks in their original order produces a nondecreasing sequence of\n"
            "all `n` values. Return the maximum number of chunks `k` over all valid partitions. A\n"
            "single chunk containing the whole array is always valid. Do not modify `a`.\n"
        ),
        "reference_entry": "sc3_max_chunks_sorted_i32",
        "oracle_a_entry": "sc3_max_chunks_sorted_i32_oa",
        "oracle_b_entry": "sc3_max_chunks_sorted_i32_ob",
        "reference_solution": T02_REF.strip() + "\n",
        "oracle_a": T02_OA.strip() + "\n",
        "oracle_b": T02_OB.strip() + "\n",
        "oracle_strategy": (
            "Reference sorts (value, original index) pairs and counts positions where the running "
            "maximum original index equals the slot. Oracle A compares the prefix multiset with the "
            "globally sorted prefix using per-rank balances. Oracle B enumerates every partition by "
            "bitmask for n <= 12, insertion-sorts each chunk and checks the concatenation."
        ),
        "oracle_limits": "Oracle B is exhaustive only for n <= 12; reference and oracle A cover all n <= 100000.",
        "boundary_vectors": [
            {"input": {"a": [0]}, "expected": 1},
            {"input": {"a": [1, 0]}, "expected": 1},
            {"input": {"a": [0, 1]}, "expected": 2},
            {"input": {"a": [2, 1, 3, 4]}, "expected": 3},
            {"input": {"a": [4, 3, 2, 1]}, "expected": 1},
            {"input": {"a": [1, 1, 0, 2]}, "expected": 2},
            {"input": {"a": [0, 0, 0]}, "expected": 3},
            {"input": {"a": [2, 0, 1]}, "expected": 1},
            {"input": {"a": [3, 1, 2, 0]}, "expected": 1},
            {"input": {"a": [-1, 0, -1, 1]}, "expected": 3},
            {"input": {"a": [2, 2, 2, 2, 2]}, "expected": 5},
            {"input": {"a": [1, 2, 3, 4, 5]}, "expected": 5},
        ],
        "property_family": (
            "For 200 seeded samples use n in 1..12 with values from -4..4 (heavy duplicates); "
            "compare the declared partition definition's exhaustive Python check against all three C "
            "functions. Add 60 larger random n in 13..200 comparing reference, oracle A and Python's "
            "prefix-multiset check, plus sorted/reversed/nearly sorted stress cases."
        ),
    },
    {
        "id": "sc3_lis_strict_len_i32",
        "title": "Length of a longest strictly increasing subsequence",
        "signature": "size_t sc3_lis_strict_len_i32(const int32_t *a, size_t n)",
        "preconditions": ["0 <= n <= 200000", "a has n int32 elements when n > 0; may be NULL when n == 0"],
        "prompt": (
            "Write a C99 function named `sc3_lis_strict_len_i32` with exactly this signature:\n\n"
            "    size_t sc3_lis_strict_len_i32(const int32_t *a, size_t n);\n\n"
            "Preconditions: `0 <= n <= 200000`; `a` points to `n` signed 32-bit integers when\n"
            "`n > 0` and may be NULL when `n == 0`. Return the length of a longest strictly\n"
            "increasing subsequence of `a`: the largest `k` for which there are indices\n"
            "`i1 < i2 < ... < ik` with `a[i1] < a[i2] < ... < a[ik]`. Return 0 when `n == 0`.\n"
            "Do not modify `a`.\n"
        ),
        "reference_entry": "sc3_lis_strict_len_i32",
        "oracle_a_entry": "sc3_lis_strict_len_i32_oa",
        "oracle_b_entry": "sc3_lis_strict_len_i32_ob",
        "reference_solution": T03_REF.strip() + "\n",
        "oracle_a": T03_OA.strip() + "\n",
        "oracle_b": T03_OB.strip() + "\n",
        "oracle_strategy": (
            "Reference is patience sorting (binary-searched tail array) in O(n log n). Oracle A is "
            "the O(n^2) forward dp. Oracle B is a memo-free include/skip search over predicates for "
            "n <= 14, genuinely exhaustive."
        ),
        "oracle_limits": "Oracle A is O(n^2) and used for n <= 2000 in the validator; oracle B is exhaustive for n <= 14. Reference covers full n <= 200000.",
        "boundary_vectors": [
            {"input": {"a": []}, "expected": 0},
            {"input": {"a": [5]}, "expected": 1},
            {"input": {"a": [2, 1]}, "expected": 1},
            {"input": {"a": [1, 2, 3]}, "expected": 3},
            {"input": {"a": [3, 2, 1]}, "expected": 1},
            {"input": {"a": [1, 1, 2]}, "expected": 2},
            {"input": {"a": [1, 3, 2, 4]}, "expected": 3},
            {"input": {"a": [10, 9, 2, 5, 3, 7, 101, 18]}, "expected": 4},
            {"input": {"a": [0, 0, 0]}, "expected": 1},
            {"input": {"a": [-2147483648, 2147483647]}, "expected": 2},
            {"input": {"a": [5, 1, 5, 2, 3]}, "expected": 3},
            {"input": {"a": [2, 2, 2]}, "expected": 1},
        ],
        "property_family": (
            "For 200 seeded samples use n in 0..30 with values in -5..5 and compare reference, "
            "oracle A, oracle B and a Python O(n^2) dp. Add 40 n in 15..200 cases for reference and "
            "oracle A only, and three n=200000 cases (strictly increasing, constant, alternating) "
            "against Python."
        ),
    },
    {
        "id": "sc3_product_except_self_i64",
        "title": "Product of all other elements for every position",
        "signature": "void sc3_product_except_self_i64(const int64_t *a, size_t n, int64_t *out)",
        "preconditions": ["1 <= n <= 18", "every a[i] in [-10, 10]", "out has n int64 elements and does not overlap a"],
        "prompt": (
            "Write a C99 function named `sc3_product_except_self_i64` with exactly this signature:\n\n"
            "    void sc3_product_except_self_i64(const int64_t *a, size_t n, int64_t *out);\n\n"
            "Preconditions: `1 <= n <= 18`; every `a[i]` lies in `[-10, 10]`; `out` points to `n`\n"
            "writable `int64_t` elements and does not overlap `a`. For every index `i`, set `out[i]`\n"
            "to the product of all `a[j]` with `j != i`. For `n == 1` the product over an empty set\n"
            "is 1, so set `out[0] = 1`. Under the preconditions every such product fits in `int64_t`.\n"
            "Do not modify `a`.\n"
        ),
        "reference_entry": "sc3_product_except_self_i64",
        "oracle_a_entry": "sc3_product_except_self_i64_oa",
        "oracle_b_entry": "sc3_product_except_self_i64_ob",
        "reference_solution": T04_REF.strip() + "\n",
        "oracle_a": T04_OA.strip() + "\n",
        "oracle_b": T04_OB.strip() + "\n",
        "oracle_strategy": (
            "Reference builds prefix products and a running suffix product. Oracle A computes each "
            "output with an ordinary O(n^2) double loop. Oracle B counts zero entries and divides "
            "the product of the non-zero entries (exact division, zero-aware special cases)."
        ),
        "oracle_limits": "All three cover the stated domain.",
        "boundary_vectors": [
            {"input": {"a": [7]}, "expected": [1]},
            {"input": {"a": [1, 2, 3, 4]}, "expected": [24, 12, 8, 6]},
            {"input": {"a": [0, 1, 2]}, "expected": [2, 0, 0]},
            {"input": {"a": [0, 0]}, "expected": [0, 0]},
            {"input": {"a": [-1, 1, 0, -3, 3]}, "expected": [0, 0, 9, 0, 0]},
            {"input": {"a": [-2, -3, 4]}, "expected": [-12, -8, 6]},
            {"input": {"a": [1, -1]}, "expected": [-1, 1]},
            {"input": {"a": [5, 0, -2, 0, 3]}, "expected": [0, 0, 0, 0, 0]},
            {"input": {"a": [10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10]},
             "expected": [100000000000000000] * 18},
            {"input": {"a": [0]}, "expected": [1]},
        ],
        "property_family": (
            "For 250 seeded samples use n in 1..18 and a[i] in [-10, 10], also forcing one zero, two "
            "zeros and the all-zero case; compare all three C implementations and Python's explicit "
            "product-over-others. Add the n=18 all-10 boundary. Validate that a is unmodified."
        ),
    },
    {
        "id": "sc3_count_triangles_u8",
        "title": "Count triangles in an undirected adjacency matrix",
        "signature": "int64_t sc3_count_triangles_u8(const uint8_t *adj, size_t n)",
        "preconditions": ["0 <= n <= 64", "adj is n x n row-major symmetric 0/1 with zero diagonal (NULL allowed when n == 0)"],
        "prompt": (
            "Write a C99 function named `sc3_count_triangles_u8` with exactly this signature:\n\n"
            "    int64_t sc3_count_triangles_u8(const uint8_t *adj, size_t n);\n\n"
            "Preconditions: `0 <= n <= 64`; `adj` points to an `n x n` row-major matrix when `n > 0`\n"
            "and may be NULL when `n == 0`. The matrix is symmetric, every entry is 0 or 1, and the\n"
            "diagonal is zero: `adj[u * n + v] != 0` means that undirected vertices `u` and `v` are\n"
            "adjacent. Return the number of unordered triples `{u, v, w}` of distinct vertices\n"
            "(`u < v < w`) in which all three pairs are adjacent. Do not modify `adj`.\n"
        ),
        "reference_entry": "sc3_count_triangles_u8",
        "oracle_a_entry": "sc3_count_triangles_u8_oa",
        "oracle_b_entry": "sc3_count_triangles_u8_ob",
        "reference_solution": T05_REF.strip() + "\n",
        "oracle_a": T05_OA.strip() + "\n",
        "oracle_b": T05_OB.strip() + "\n",
        "oracle_strategy": (
            "Reference is the i<j<k triple loop. Oracle A sums common neighbours over ordered edge "
            "pairs and divides by 3 (each triangle counted once per vertex). Oracle B starts from the "
            "matrix rows as 64-bit masks and intersects row masks, excluding positions <= j."
        ),
        "oracle_limits": "All three cover n <= 64.",
        "boundary_vectors": [
            {"input": {"adj": []}, "expected": 0},
            {"input": {"adj": [[0]]}, "expected": 0},
            {"input": {"adj": adj_from_edges(2, [(0, 1)])}, "expected": 0},
            {"input": {"adj": adj_from_edges(3, [(0, 1), (0, 2), (1, 2)])}, "expected": 1},
            {"input": {"adj": adj_from_edges(4, [(i, j) for i in range(4) for j in range(i + 1, 4)])}, "expected": 4},
            {"input": {"adj": adj_from_edges(4, [(0, 1), (1, 2), (2, 3)])}, "expected": 0},
            {"input": {"adj": adj_from_edges(5, [(0, 1), (0, 2), (1, 2), (2, 3), (2, 4), (3, 4)])}, "expected": 2},
            {"input": {"adj": adj_from_edges(6, [(0, 1), (0, 2), (1, 2), (0, 3), (1, 3), (2, 3), (3, 4), (4, 5), (3, 5)])}, "expected": 5},
            {"input": {"adj": K64}, "expected": 41664},
        ],
        "property_family": (
            "For 200 seeded samples use n in 0..12 and an independent edge probability, then "
            "symmetrize and clear the diagonal; compare all three C functions with a Python triple "
            "enumeration. Add the 64-vertex empty, complete and random graphs (checks only reference "
            "and oracle A for the complete masks where oracle B is also exercised since n == 64)."
        ),
    },
    {
        "id": "sc3_utf8_validate",
        "title": "Strict UTF-8 well-formedness check for one byte sequence",
        "signature": "int sc3_utf8_validate(const uint8_t *data, size_t n)",
        "preconditions": ["0 <= n", "data has n bytes when n > 0 and may be NULL when n == 0",
                          "accepts exactly shortest-form UTF-8 scalar values excluding surrogates"],
        "prompt": (
            "Write a C99 function named `sc3_utf8_validate` with exactly this signature:\n\n"
            "    int sc3_utf8_validate(const uint8_t *data, size_t n);\n\n"
            "Preconditions: `0 <= n`; `data` points to `n` bytes when `n > 0` and may be NULL when\n"
            "`n == 0`. Return 1 if `data[0..n-1]` is a well-formed UTF-8 byte sequence, and 0\n"
            "otherwise. An empty sequence is well-formed. Valid byte forms are exactly: a single\n"
            "byte 00..7F; C2..DF followed by one 80..BF byte; E0 followed by A0..BF then 80..BF;\n"
            "E1..EC or EE..EF followed by two 80..BF bytes; ED followed by 80..9F then 80..BF; F0\n"
            "followed by 90..BF then two 80..BF bytes; F1..F3 followed by three 80..BF bytes; F4\n"
            "followed by 80..8F then two 80..BF bytes. No other sequence is valid: this rejects\n"
            "overlong forms, surrogates, code points above U+10FFFF, stray continuation bytes and\n"
            "truncated sequences. Do not modify `data`.\n"
        ),
        "reference_entry": "sc3_utf8_validate",
        "oracle_a_entry": "sc3_utf8_validate_oa",
        "oracle_b_entry": "sc3_utf8_validate_ob",
        "reference_solution": T06_REF.strip() + "\n",
        "oracle_a": T06_OA.strip() + "\n",
        "oracle_b": T06_OB.strip() + "\n",
        "oracle_strategy": (
            "Reference checks the allowed byte ranges directly per sequence length. Oracle A decodes "
            "the code point arithmetically and validates minimum, maximum and surrogate range. "
            "Oracle B is a byte-at-a-time state machine that derives the continuation count and the "
            "permitted first-continuation interval from each lead byte."
        ),
        "oracle_limits": "All three cover the full stated byte domain.",
        "boundary_vectors": [
            {"input": {"data": []}, "expected": 1},
            {"input": {"data": [65]}, "expected": 1},
            {"input": {"data": [194, 169]}, "expected": 1},
            {"input": {"data": [226, 130, 172]}, "expected": 1},
            {"input": {"data": [240, 159, 152, 128]}, "expected": 1},
            {"input": {"data": [192, 175]}, "expected": 0},
            {"input": {"data": [224, 128, 175]}, "expected": 0},
            {"input": {"data": [237, 160, 128]}, "expected": 0},
            {"input": {"data": [244, 144, 128, 128]}, "expected": 0},
            {"input": {"data": [226, 130]}, "expected": 0},
            {"input": {"data": [128]}, "expected": 0},
            {"input": {"data": [255]}, "expected": 0},
            {"input": {"data": [240, 130, 130, 172]}, "expected": 0},
            {"input": {"data": [224, 160, 128]}, "expected": 1},
            {"input": {"data": [237, 159, 191]}, "expected": 1},
            {"input": {"data": [244, 143, 191, 191]}, "expected": 1},
            {"input": {"data": [240, 144, 128, 128]}, "expected": 1},
            {"input": {"data": [65, 194, 169, 10]}, "expected": 1},
            {"input": {"data": [194]}, "expected": 0},
            {"input": {"data": [237, 191, 191]}, "expected": 0},
            {"input": {"data": [225, 128, 192]}, "expected": 0},
            {"input": {"data": [245, 128, 128, 128]}, "expected": 0},
            {"input": {"data": [194, 194]}, "expected": 0},
        ],
        "property_family": (
            "For 300 seeded samples mix random byte strings of length 0..12 with valid scalar values "
            "encoded by Python, valid strings with one byte mutated, and boundary lead bytes "
            "(C0,C1,E0,ED,F0,F4,F5,FF). Compare all three C functions with Python bytes.decode('utf-8') "
            "acceptance. Include a 1000-byte valid all-ASCII string and one with invalid byte near "
            "the end."
        ),
    },
    {
        "id": "sc3_valid_sudoku_9x9",
        "title": "Validity of a partially filled 9x9 Sudoku board",
        "signature": "int sc3_valid_sudoku_9x9(const uint8_t *board)",
        "preconditions": ["board has 81 row-major uint8 entries in 0..9", "0 means empty", "returns 1 iff no duplicate non-zero in any row, column or 3x3 box"],
        "prompt": (
            "Write a C99 function named `sc3_valid_sudoku_9x9` with exactly this signature:\n\n"
            "    int sc3_valid_sudoku_9x9(const uint8_t *board);\n\n"
            "`board` points to 81 row-major `uint8_t` entries of a 9 x 9 Sudoku grid. Each entry\n"
            "lies in 0..9, where 0 marks an empty cell. Return 1 if there is no duplicate non-zero\n"
            "value in any row, any column, or any of the nine 3 x 3 boxes (boxes are grouped by\n"
            "row / 3 and column / 3); otherwise return 0. An incomplete board can be valid. Do not\n"
            "modify `board`.\n"
        ),
        "reference_entry": "sc3_valid_sudoku_9x9",
        "oracle_a_entry": "sc3_valid_sudoku_9x9_oa",
        "oracle_b_entry": "sc3_valid_sudoku_9x9_ob",
        "reference_solution": T07_REF.strip() + "\n",
        "oracle_a": T07_OA.strip() + "\n",
        "oracle_b": T07_OB.strip() + "\n",
        "oracle_strategy": (
            "Reference scans rows, columns and boxes with fresh bitmasks. Oracle A compares every "
            "non-zero cell against later cells in its row, column and box. Oracle B does one pass "
            "with 27 shared bitmask slots (9 rows, 9 columns, 9 boxes)."
        ),
        "oracle_limits": "All three cover the stated board domain.",
        "boundary_vectors": [
            {"input": {"board": SUDOKU_BASE}, "expected": 1},
            {"input": {"board": [0] * 81}, "expected": 1},
            {"input": {"board": SUDOKU_PARTIAL}, "expected": 1},
            {"input": {"board": sudoku_with({0: 5, 1: 5})}, "expected": 0},
            {"input": {"board": sudoku_with({0: 5, 9: 5})}, "expected": 0},
            {"input": {"board": sudoku_with({0: 5, 10: 5})}, "expected": 0},
            {"input": {"board": sudoku_with({0: SUDOKU_BASE[1]}, SUDOKU_BASE)}, "expected": 0},
        ],
        "property_family": (
            "For 200 seeded samples build valid boards from a solved grid by digit permutations, "
            "within-band row swaps and within-stack column swaps, blank a random subset, then with "
            "probability 1/2 insert one conflicting non-zero; compare all three C functions with a "
            "Python set-based checker. Add sparse random legal-value boards."
        ),
    },
    {
        "id": "sc3_house_robber_i64",
        "title": "Maximum non-adjacent subset sum over an array",
        "signature": "int64_t sc3_house_robber_i64(const int32_t *a, size_t n)",
        "preconditions": ["0 <= n <= 100000", "a has n int32 elements when n > 0 and all a[i] >= 0"],
        "prompt": (
            "Write a C99 function named `sc3_house_robber_i64` with exactly this signature:\n\n"
            "    int64_t sc3_house_robber_i64(const int32_t *a, size_t n);\n\n"
            "Preconditions: `0 <= n <= 100000`; `a` points to `n` signed 32-bit integers when\n"
            "`n > 0` and may be NULL when `n == 0`; every `a[i] >= 0`. Choose a subset of indices\n"
            "with no two chosen indices consecutive (no i and i+1 both chosen) and maximize the sum\n"
            "of the chosen `a[i]`. Return the maximum sum; return 0 when `n == 0`. Do not modify `a`.\n"
        ),
        "reference_entry": "sc3_house_robber_i64",
        "oracle_a_entry": "sc3_house_robber_i64_oa",
        "oracle_b_entry": "sc3_house_robber_i64_ob",
        "reference_solution": T08_REF.strip() + "\n",
        "oracle_a": T08_OA.strip() + "\n",
        "oracle_b": T08_OB.strip() + "\n",
        "oracle_strategy": (
            "Reference is the two-variable rolling dp. Oracle A is a full dp array with explicit "
            "base cases. Oracle B is a memo-free recursive include/skip search (n <= 22 only)."
        ),
        "oracle_limits": "Oracle B is exponential and used for n <= 22; reference and oracle A cover all n <= 100000.",
        "boundary_vectors": [
            {"input": {"a": []}, "expected": 0},
            {"input": {"a": [5]}, "expected": 5},
            {"input": {"a": [2, 7, 9, 3, 1]}, "expected": 12},
            {"input": {"a": [1, 2, 3, 1]}, "expected": 4},
            {"input": {"a": [0, 0, 0]}, "expected": 0},
            {"input": {"a": [10, 0, 10]}, "expected": 20},
            {"input": {"a": [2, 1, 1, 2]}, "expected": 4},
            {"input": {"a": [5, 5, 5, 5]}, "expected": 10},
            {"input": {"a": [0]}, "expected": 0},
            {"input": {"a": [2147483647, 2147483647]}, "expected": 2147483647},
            {"input": {"a": [2147483647, 0, 2147483647]}, "expected": 4294967294},
            {"input": {"a": [2, 1, 1, 2, 3]}, "expected": 6},
            {"input": {"a": [1, 2, 3, 4, 5]}, "expected": 9},
        ],
        "property_family": (
            "For 250 seeded samples use n in 0..24 and values in 0..50, and include all-INT32_MAX "
            "small cases; compare reference, oracle A, oracle B (n <= 22) and a Python dp. Add "
            "n=100000 cases (all 1, all INT32_MAX, alternating) comparing reference with Python."
        ),
    },
    {
        "id": "sc3_burst_balloons_i64",
        "title": "Maximum coins from bursting all balloons in some order",
        "signature": "int64_t sc3_burst_balloons_i64(const int32_t *nums, size_t n)",
        "preconditions": ["0 <= n <= 40", "0 <= nums[i] <= 100", "out-of-range neighbours count as value 1"],
        "prompt": (
            "Write a C99 function named `sc3_burst_balloons_i64` with exactly this signature:\n\n"
            "    int64_t sc3_burst_balloons_i64(const int32_t *nums, size_t n);\n\n"
            "Preconditions: `0 <= n <= 40`; `nums` points to `n` signed integers in `[0, 100]` when\n"
            "`n > 0` (it may be NULL when `n == 0`). Consider `n` balloons with the given values.\n"
            "In one move, choose a remaining balloon and burst it; the gain is the product of that\n"
            "balloon's value, the value of its nearest still present left neighbour, and the value\n"
            "of its nearest still present right neighbour. If a neighbour does not exist, use the\n"
            "value 1. After the burst that balloon is removed and its neighbours become adjacent.\n"
            "Continue until every balloon is burst. Return the maximum total gain over all burst\n"
            "orders; return 0 for `n == 0`. Do not modify `nums`.\n"
        ),
        "reference_entry": "sc3_burst_balloons_i64",
        "oracle_a_entry": "sc3_burst_balloons_i64_oa",
        "oracle_b_entry": "sc3_burst_balloons_i64_ob",
        "reference_solution": T09_REF.strip() + "\n",
        "oracle_a": T09_OA.strip() + "\n",
        "oracle_b": T09_OB.strip() + "\n",
        "oracle_strategy": (
            "Reference is bottom-up interval dp over a padded array. Oracle A is the same split "
            "recurrence top-down with memo and seen tables. Oracle B simulates every burst order "
            "(all n! index permutations) explicitly for n <= 6, so it does not use the recurrence."
        ),
        "oracle_limits": "Oracle B is factorial and used for n <= 6; reference and oracle A cover n <= 40.",
        "boundary_vectors": [
            {"input": {"nums": []}, "expected": 0},
            {"input": {"nums": [5]}, "expected": 5},
            {"input": {"nums": [3, 1, 5, 8]}, "expected": 167},
            {"input": {"nums": [1, 5]}, "expected": 10},
            {"input": {"nums": [0]}, "expected": 0},
            {"input": {"nums": [0, 0]}, "expected": 0},
            {"input": {"nums": [100, 100]}, "expected": 10100},
            {"input": {"nums": [1, 2, 3]}, "expected": 12},
            {"input": {"nums": [2, 4]}, "expected": 12},
            {"input": {"nums": [0, 0, 0]}, "expected": 0},
            {"input": {"nums": [100]}, "expected": 100},
            {"input": {"nums": [7, 9, 8, 0, 7, 1, 6, 8]}, "expected": 1970},
            {"input": {"nums": [100] * 40}, "expected": 38010100},
            {"input": {"nums": [1] * 40}, "expected": 40},
        ],
        "property_family": (
            "For 200 seeded samples use n in 0..12 and values in 0..20, compare reference, oracle A "
            "and Python's interval dp; use oracle B when n <= 6. Add n=40 all-100, all-1 and random "
            "cases (reference and oracle A), plus exhaustive-order cross-checks for n <= 6."
        ),
    },
    {
        "id": "sc3_euler_totient_u32",
        "title": "Euler totient phi(n) for n up to one million",
        "signature": "uint32_t sc3_euler_totient_u32(uint32_t n)",
        "preconditions": ["1 <= n <= 1000000", "phi(1) = 1"],
        "prompt": (
            "Write a C99 function named `sc3_euler_totient_u32` with exactly this signature:\n\n"
            "    uint32_t sc3_euler_totient_u32(uint32_t n);\n\n"
            "Preconditions: `1 <= n <= 1000000`. Return Euler's totient phi(n): the number of\n"
            "integers `k` with `1 <= k <= n` such that the greatest common divisor of `k` and `n`\n"
            "is 1. For example phi(1) = 1 and phi(6) = 2.\n"
        ),
        "reference_entry": "sc3_euler_totient_u32",
        "oracle_a_entry": "sc3_euler_totient_u32_oa",
        "oracle_b_entry": "sc3_euler_totient_u32_ob",
        "reference_solution": T10_REF.strip() + "\n",
        "oracle_a": T10_OA.strip() + "\n",
        "oracle_b": T10_OB.strip() + "\n",
        "oracle_strategy": (
            "Reference factorizes by trial division and applies result -= result/p for each distinct "
            "prime factor. Oracle A lazily builds a full phi sieve up to 1,000,000 once and returns "
            "phi[n]. Oracle B counts k in 1..n with gcd(k,n)==1 directly for n <= 2000."
        ),
        "oracle_limits": "Oracle B is O(n log n) and limited to n <= 2000; oracle A builds a 4 MB static sieve on first use. Reference covers the full domain.",
        "boundary_vectors": [
            {"input": {"n": 1}, "expected": 1},
            {"input": {"n": 2}, "expected": 1},
            {"input": {"n": 6}, "expected": 2},
            {"input": {"n": 9}, "expected": 6},
            {"input": {"n": 12}, "expected": 4},
            {"input": {"n": 36}, "expected": 12},
            {"input": {"n": 97}, "expected": 96},
            {"input": {"n": 999983}, "expected": 999982},
            {"input": {"n": 1000000}, "expected": 400000},
            {"input": {"n": 999999}, "expected": 466560},
            {"input": {"n": 524288}, "expected": 262144},
            {"input": {"n": 510510}, "expected": 92160},
            {"input": {"n": 720720}, "expected": 138240},
        ],
        "property_family": (
            "For 250 seeded samples use n in 1..2000 (compare all three C functions with a Python "
            "gcd count) plus 100 samples n in 1..1000000 compared against reference, oracle A and a "
            "Python factorization. Add the n=1,2, powers of two, prime and 1,000,000 boundaries."
        ),
    },
    {
        "id": "sc3_conway_next_generation",
        "title": "One simultaneous step of Conway's Game of Life on a finite grid",
        "signature": "void sc3_conway_next_generation(const uint8_t *cur, uint8_t *next, size_t rows, size_t cols)",
        "preconditions": ["rows >= 1, cols >= 1, rows * cols <= 10000", "cur and next have rows*cols uint8 bytes (0/1) and do not overlap"],
        "prompt": (
            "Write a C99 function named `sc3_conway_next_generation` with exactly this signature:\n\n"
            "    void sc3_conway_next_generation(const uint8_t *cur, uint8_t *next,\n"
            "                                    size_t rows, size_t cols);\n\n"
            "Preconditions: `rows >= 1`, `cols >= 1`, `rows * cols <= 10000`; `cur` and `next`\n"
            "each point to `rows * cols` bytes in row-major order, each 0 (dead) or 1 (alive), and\n"
            "the two buffers do not overlap. For every cell count the alive cells among its eight\n"
            "neighbours (horizontal, vertical and diagonal) that lie inside the grid; cells outside\n"
            "the grid are dead. In `next`, a live cell stays alive exactly when that count is 2 or\n"
            "3, and a dead cell becomes alive exactly when that count is 3; every other cell is\n"
            "dead. Write all `rows * cols` entries of `next`. Do not modify `cur`.\n"
        ),
        "reference_entry": "sc3_conway_next_generation",
        "oracle_a_entry": "sc3_conway_next_generation_oa",
        "oracle_b_entry": "sc3_conway_next_generation_ob",
        "reference_solution": T11_REF.strip() + "\n",
        "oracle_a": T11_OA.strip() + "\n",
        "oracle_b": T11_OB.strip() + "\n",
        "oracle_strategy": (
            "Reference gathers the eight neighbours with explicit bounds checks per cell. Oracle A "
            "copies the board into a calloc'd padded border and sums a 3x3 window minus the centre. "
            "Oracle B scatters: every live cell increments counters of its in-grid neighbours, then "
            "the transition is applied from the count array."
        ),
        "oracle_limits": "All three cover the stated domain.",
        "boundary_vectors": [
            {"input": {"grid": [[1]]}, "expected": conway([[1]])},
            {"input": {"grid": [[0]]}, "expected": conway([[0]])},
            {"input": {"grid": [[1, 1]]}, "expected": conway([[1, 1]])},
            {"input": {"grid": CONWAY_BLINKER}, "expected": conway(CONWAY_BLINKER)},
            {"input": {"grid": CONWAY_BLOCK}, "expected": conway(CONWAY_BLOCK)},
            {"input": {"grid": [[1, 1, 1, 0, 0]]}, "expected": conway([[1, 1, 1, 0, 0]])},
            {"input": {"grid": [[0, 0, 0, 0, 0]]}, "expected": conway([[0, 0, 0, 0, 0]])},
            {"input": {"grid": [[0, 0, 0], [0, 1, 0], [0, 0, 0]]}, "expected": conway([[0, 0, 0], [0, 1, 0], [0, 0, 0]])},
            {"input": {"grid": CONWAY_CHECKER}, "expected": conway(CONWAY_CHECKER)},
            {"input": {"grid": CONWAY_GLIDER}, "expected": conway(CONWAY_GLIDER)},
        ],
        "property_family": (
            "For 200 seeded samples use random rows/cols in 1..12 with independent live probability "
            "1/4, plus densities 0 and 1 and all three gliders on a 6x6 torus-free grid; compare all "
            "three C functions with Python's 3x3 loop. Add 1x10000 and 100x100 random boundaries "
            "(reference and oracle A; oracle B also supports them)."
        ),
    },
    {
        "id": "sc3_next_permutation_i32",
        "title": "Lexicographically next permutation of a multiset in place",
        "signature": "int sc3_next_permutation_i32(int32_t *a, size_t n)",
        "preconditions": ["1 <= n <= 100000", "a has n int32 elements; duplicates allowed"],
        "prompt": (
            "Write a C99 function named `sc3_next_permutation_i32` with exactly this signature:\n\n"
            "    int sc3_next_permutation_i32(int32_t *a, size_t n);\n\n"
            "Preconditions: `1 <= n <= 100000`; `a` points to `n` signed 32-bit integers. A\n"
            "permutation here is any rearrangement of this multiset of `n` values (the values are\n"
            "not necessarily distinct). Rearrange `a` in place into the lexicographically next\n"
            "permutation: the smallest arrangement of the same multiset that is strictly greater\n"
            "than the current arrangement when compared element by element from index 0, with\n"
            "smaller `int32_t` values considered smaller. If such an arrangement exists, write it\n"
            "into `a` and return 1. Otherwise write the lexicographically smallest arrangement\n"
            "(nondecreasing order) into `a` and return 0. Return 0 for `n == 1` (the only\n"
            "arrangement is both first and last).\n"
        ),
        "reference_entry": "sc3_next_permutation_i32",
        "oracle_a_entry": "sc3_next_permutation_i32_oa",
        "oracle_b_entry": "sc3_next_permutation_i32_ob",
        "reference_solution": T12_REF.strip() + "\n",
        "oracle_a": T12_OA.strip() + "\n",
        "oracle_b": T12_OB.strip() + "\n",
        "oracle_strategy": (
            "Reference is the standard rightmost-pivot scan, swap with the rightmost larger value, "
            "then reverse the suffix. Oracle A uses Heap's algorithm to enumerate every permutation "
            "for n <= 8, tracking the minimum arrangement and the smallest greater one. Oracle B "
            "finds the pivot, swaps and then insertion-sorts the suffix instead of reversing it."
        ),
        "oracle_limits": "Oracle A is exhaustive only for n <= 8; reference and oracle B cover n <= 100000.",
        "boundary_vectors": [
            {"input": {"a": [1, 2, 3]}, "expected": {"ret": 1, "a": [1, 3, 2]}},
            {"input": {"a": [1, 3, 2]}, "expected": {"ret": 1, "a": [2, 1, 3]}},
            {"input": {"a": [3, 2, 1]}, "expected": {"ret": 0, "a": [1, 2, 3]}},
            {"input": {"a": [1, 1, 2]}, "expected": {"ret": 1, "a": [1, 2, 1]}},
            {"input": {"a": [1, 2, 1]}, "expected": {"ret": 1, "a": [2, 1, 1]}},
            {"input": {"a": [2, 1, 1]}, "expected": {"ret": 0, "a": [1, 1, 2]}},
            {"input": {"a": [5]}, "expected": {"ret": 0, "a": [5]}},
            {"input": {"a": [1, 1, 1]}, "expected": {"ret": 0, "a": [1, 1, 1]}},
            {"input": {"a": [1, 2, 3, 4, 5]}, "expected": {"ret": 1, "a": [1, 2, 3, 5, 4]}},
            {"input": {"a": [5, 4, 3, 2, 1]}, "expected": {"ret": 0, "a": [1, 2, 3, 4, 5]}},
            {"input": {"a": [2, 2, 3, 1]}, "expected": {"ret": 1, "a": [2, 3, 1, 2]}},
            {"input": {"a": [-1, 0, -1]}, "expected": {"ret": 1, "a": [0, -1, -1]}},
            {"input": {"a": [1, 2, 3, 4]}, "expected": {"ret": 1, "a": [1, 2, 4, 3]}},
            {"input": {"a": [1, 1, 2, 2]}, "expected": {"ret": 1, "a": [1, 2, 1, 2]}},
            {"input": {"a": [2, 1, 3, 3]}, "expected": {"ret": 1, "a": [2, 3, 1, 3]}},
        ],
        "property_family": (
            "For 250 seeded samples use n in 1..8 and values from a small alphabet (duplicates "
            "common); compare reference, oracle A, oracle B with an exhaustive Python "
            "itertools.permutations successor. Add 60 n in 9..200 random cases against reference, "
            "oracle B and a Python successor, plus descending, ascending and all-equal boundaries."
        ),
    },
    {
        "id": "sc3_min_jumps_i32",
        "title": "Minimum jumps to the last index with per-position reach",
        "signature": "int sc3_min_jumps_i32(const int32_t *a, size_t n)",
        "preconditions": ["1 <= n <= 100000", "0 <= a[i] <= 1000000", "jump from i to any j in (i, min(i+a[i], n-1)]"],
        "prompt": (
            "Write a C99 function named `sc3_min_jumps_i32` with exactly this signature:\n\n"
            "    int sc3_min_jumps_i32(const int32_t *a, size_t n);\n\n"
            "Preconditions: `1 <= n <= 100000`; `a` points to `n` signed 32-bit integers with\n"
            "`0 <= a[i] <= 1000000`. Starting at index 0 you may jump from index `i` to any index\n"
            "`j` with `i < j <= min(i + a[i], n - 1)`. Return the minimum number of jumps needed to\n"
            "reach index `n - 1`, or `-1` if it is unreachable. For `n == 1` the answer is 0. Do not\n"
            "modify `a`.\n"
        ),
        "reference_entry": "sc3_min_jumps_i32",
        "oracle_a_entry": "sc3_min_jumps_i32_oa",
        "oracle_b_entry": "sc3_min_jumps_i32_ob",
        "reference_solution": T13_REF.strip() + "\n",
        "oracle_a": T13_OA.strip() + "\n",
        "oracle_b": T13_OB.strip() + "\n",
        "oracle_strategy": (
            "Reference is the O(n) greedy frontier/layer scan. Oracle A is a queue BFS that relaxes "
            "all out-neighbours and records distances. Oracle B is backward dp from the last index, "
            "trying every reachable successor (O(n^2), n <= 2000 only)."
        ),
        "oracle_limits": "Oracles A and B are O(n^2) and used only for n <= 2000; reference covers n <= 100000.",
        "boundary_vectors": [
            {"input": {"a": [0]}, "expected": 0},
            {"input": {"a": [2, 3, 1, 1, 4]}, "expected": 2},
            {"input": {"a": [2, 3, 0, 1, 4]}, "expected": 2},
            {"input": {"a": [3, 2, 1, 0, 4]}, "expected": -1},
            {"input": {"a": [1, 1, 1, 1]}, "expected": 3},
            {"input": {"a": [0, 1]}, "expected": -1},
            {"input": {"a": [5, 0, 0, 0, 0, 0]}, "expected": 1},
            {"input": {"a": [1, 2, 3, 4, 5]}, "expected": 3},
            {"input": {"a": [0, 0]}, "expected": -1},
            {"input": {"a": [2, 0, 0, 1]}, "expected": -1},
            {"input": {"a": [1, 1, 0, 1]}, "expected": -1},
            {"input": {"a": [1, 0, 0]}, "expected": -1},
            {"input": {"a": [2, 0, 0, 0]}, "expected": -1},
            {"input": {"a": [1, 2]}, "expected": 1},
            {"input": {"a": [3, 0, 0, 0, 0]}, "expected": -1},
        ],
        "property_family": (
            "For 250 seeded samples use n in 1..24 with values drawn 0..5 (many unreachable cases), "
            "compare reference, oracle A, oracle B with a Python BFS. Add 60 n in 25..300 random "
            "cases (reference and oracle A only for n > 2000 is not reached here) plus n=100000 "
            "all-ones (99999) and a random sparse large case."
        ),
    },
    {
        "id": "sc3_russian_doll_max",
        "title": "Maximum strictly nested envelope chain",
        "signature": "int sc3_russian_doll_max(const int32_t *width, const int32_t *height, size_t n)",
        "preconditions": ["0 <= n <= 10000", "width/height have n signed ints in [0, 1000000000] when n > 0", "both comparisons strict"],
        "prompt": (
            "Write a C99 function named `sc3_russian_doll_max` with exactly this signature:\n\n"
            "    int sc3_russian_doll_max(const int32_t *width, const int32_t *height, size_t n);\n\n"
            "Preconditions: `0 <= n <= 10000`; when `n > 0`, `width` and `height` point to `n`\n"
            "signed integers each in `[0, 1000000000]`. Envelope `i` fits inside envelope `j`\n"
            "exactly when `width[j] > width[i]` and `height[j] > height[i]` (both comparisons\n"
            "strict). Return the largest number of envelopes that can be arranged in a nested chain\n"
            "(each envelope fits inside the next). Envelopes may be reordered; return 0 for\n"
            "`n == 0`. Do not modify the arrays.\n"
        ),
        "reference_entry": "sc3_russian_doll_max",
        "oracle_a_entry": "sc3_russian_doll_max_oa",
        "oracle_b_entry": "sc3_russian_doll_max_ob",
        "reference_solution": T14_REF.strip() + "\n",
        "oracle_a": T14_OA.strip() + "\n",
        "oracle_b": T14_OB.strip() + "\n",
        "oracle_strategy": (
            "Reference sorts by width ascending with height descending for ties, then runs a "
            "patience-sort strict LIS over heights. Oracle A sorts by width then height ascending "
            "and runs an O(n^2) strict 2-D dp. Oracle B is a memo-free depth-first search over all "
            "strictly-smaller envelopes for n <= 10."
        ),
        "oracle_limits": "Oracle A is O(n^2) and used for n <= 2000; oracle B is exponential and used for n <= 10. Reference covers n <= 10000.",
        "boundary_vectors": [
            {"input": {"width": [], "height": []}, "expected": 0},
            {"input": {"width": [5, 6, 6, 2], "height": [4, 4, 7, 3]}, "expected": 3},
            {"input": {"width": [1, 1, 1], "height": [1, 1, 1]}, "expected": 1},
            {"input": {"width": [1, 2, 3], "height": [2, 3, 4]}, "expected": 3},
            {"input": {"width": [4, 4, 5], "height": [5, 6, 6]}, "expected": 2},
            {"input": {"width": [2, 5, 6, 3], "height": [3, 4, 7, 3]}, "expected": 3},
            {"input": {"width": [1], "height": [1]}, "expected": 1},
            {"input": {"width": [3, 3, 3], "height": [5, 4, 3]}, "expected": 1},
            {"input": {"width": [10, 9, 8, 7], "height": [10, 9, 8, 7]}, "expected": 4},
            {"input": {"width": [1, 2, 2, 3], "height": [1, 2, 2, 4]}, "expected": 3},
        ],
        "property_family": (
            "For 200 seeded samples use n in 0..16 with widths/heights in 0..8 (many ties), compare "
            "reference, oracle A, oracle B (n <= 10) and a Python LIS. Add 60 n in 17..200 random "
            "cases for reference and oracle A only, plus sorted ascending, all-equal and equal-width "
            "descending-height boundaries."
        ),
    },
    {
        "id": "sc3_matrix_multiply_i32",
        "title": "Exact int32 matrix multiplication of bounded entries",
        "signature": "void sc3_matrix_multiply_i32(const int32_t *a, const int32_t *b, int32_t *c, size_t m, size_t k, size_t n)",
        "preconditions": ["1 <= m, k, n <= 64", "a (m x k), b (k x n), c (m x n) row-major int32", "entries of a,b in [-100,100]; c does not overlap a or b"],
        "prompt": (
            "Write a C99 function named `sc3_matrix_multiply_i32` with exactly this signature:\n\n"
            "    void sc3_matrix_multiply_i32(const int32_t *a, const int32_t *b, int32_t *c,\n"
            "                                 size_t m, size_t k, size_t n);\n\n"
            "Preconditions: `1 <= m, k, n <= 64`; `a` is an `m x k` matrix, `b` is a `k x n` matrix\n"
            "and `c` is an `m x n` matrix, all in row-major order; every entry of `a` and `b` lies\n"
            "in `[-100, 100]`; `c` does not overlap `a` or `b`. Set `c` to the exact matrix product:\n"
            "`c[i * n + j] = sum over t of a[i * k + t] * b[t * n + j]`. Under these bounds every\n"
            "entry fits in `int32_t`; compute the sum without signed overflow before storing the\n"
            "result. Do not modify `a` or `b`.\n"
        ),
        "reference_entry": "sc3_matrix_multiply_i32",
        "oracle_a_entry": "sc3_matrix_multiply_i32_oa",
        "oracle_b_entry": "sc3_matrix_multiply_i32_ob",
        "reference_solution": T15_REF.strip() + "\n",
        "oracle_a": T15_OA.strip() + "\n",
        "oracle_b": T15_OB.strip() + "\n",
        "oracle_strategy": (
            "Reference uses the i-j-t dot-product order with an int64 accumulator. Oracle A "
            "allocates an int64 accumulator matrix and uses the i-t-j outer-product order. Oracle "
            "B transposes b and evaluates each dot product from the transposed copy (j-i-t order)."
        ),
        "oracle_limits": "All three cover the stated domain.",
        "boundary_vectors": [
            {"input": {"a": [[2]], "b": [[3]]}, "expected": [[6]]},
            {"input": {"a": [[1, 2, 3]], "b": [[4], [5], [6]]}, "expected": [[32]]},
            {"input": {"a": [[1], [2], [3]], "b": [[4, 5, 6]]}, "expected": [[4, 5, 6], [8, 10, 12], [12, 15, 18]]},
            {"input": {"a": [[1, 2], [3, 4]], "b": [[5, 6], [7, 8]]}, "expected": [[19, 22], [43, 50]]},
            {"input": {"a": [[1, 0], [0, 1]], "b": [[-2, 3], [5, -7]]}, "expected": [[-2, 3], [5, -7]]},
            {"input": {"a": [[0, 0, 0], [0, 0, 0]], "b": [[1, 2], [3, 4], [5, 6]]}, "expected": [[0, 0], [0, 0]]},
            {"input": {"a": [[1, 2, 3], [4, 5, 6]], "b": [[7, 8], [9, 10], [11, 12]]}, "expected": [[58, 64], [139, 154]]},
            {"input": {"a": [[1, -2, 3, 0], [0, 4, -1, 2]], "b": [[3, 1], [0, -2], [1, 5], [4, -3]]}, "expected": [[6, 20], [7, -19]]},
            {"input": {"a": [[-100, 100], [100, -100]], "b": [[100, -100], [-100, 100]]}, "expected": [[-20000, 20000], [20000, -20000]]},
        ],
        "property_family": (
            "For 120 seeded samples use random m,k,n in 1..6 and entries in -100..100; compare all "
            "three C functions with a Python triple-loop product. Add rectangular 1x64*64x1, "
            "64x64*64x64 all-1, zero matrices and a few random full-size cases; verify inputs are "
            "unchanged and c was written."
        ),
    },
    {
        "id": "sc3_longest_common_prefix",
        "title": "Longest common prefix of an array of NUL-terminated strings",
        "signature": "size_t sc3_longest_common_prefix(const char *const *words, size_t n, char *out)",
        "preconditions": ["0 <= n <= 256", "each word is NUL-terminated, length <= 256, no embedded NUL", "out has at least 257 writable bytes"],
        "prompt": (
            "Write a C99 function named `sc3_longest_common_prefix` with exactly this signature:\n\n"
            "    size_t sc3_longest_common_prefix(const char *const *words, size_t n, char *out);\n\n"
            "Preconditions: `0 <= n <= 256`; `words` points to `n` NUL-terminated C strings when\n"
            "`n > 0` (it may be NULL when `n == 0`); every string has length at most 256 and\n"
            "contains no embedded NUL; `out` points to at least 257 writable bytes. Write to `out`\n"
            "the longest common prefix of all `n` strings followed by a NUL terminator, and return\n"
            "its length in bytes. For `n == 0` write the empty string and return 0. The common\n"
            "prefix may be empty. Do not modify `words`.\n"
        ),
        "reference_entry": "sc3_longest_common_prefix",
        "oracle_a_entry": "sc3_longest_common_prefix_oa",
        "oracle_b_entry": "sc3_longest_common_prefix_ob",
        "reference_solution": T16_REF.strip() + "\n",
        "oracle_a": T16_OA.strip() + "\n",
        "oracle_b": T16_OB.strip() + "\n",
        "oracle_strategy": (
            "Reference shortens a prefix of the first word while comparing later words. Oracle A "
            "finds the minimum word length and scans positions until the first word pair differs. "
            "Oracle B binary-searches the largest prefix length shared by every word."
        ),
        "oracle_limits": "All three cover the stated domain (n <= 256, word length <= 256).",
        "boundary_vectors": [
            {"input": {"words": []}, "expected": {"length": 0, "prefix": ""}},
            {"input": {"words": ["flower", "flow", "flight"]}, "expected": {"length": 2, "prefix": "fl"}},
            {"input": {"words": ["dog", "racecar", "car"]}, "expected": {"length": 0, "prefix": ""}},
            {"input": {"words": ["single"]}, "expected": {"length": 6, "prefix": "single"}},
            {"input": {"words": ["a", "a"]}, "expected": {"length": 1, "prefix": "a"}},
            {"input": {"words": ["", "abc"]}, "expected": {"length": 0, "prefix": ""}},
            {"input": {"words": ["abc", "ab", "a"]}, "expected": {"length": 1, "prefix": "a"}},
            {"input": {"words": ["same", "same", "same"]}, "expected": {"length": 4, "prefix": "same"}},
            {"input": {"words": ["ab", "ab", "ab", "abc"]}, "expected": {"length": 2, "prefix": "ab"}},
            {"input": {"words": ["prefix", "pre", "pref"]}, "expected": {"length": 3, "prefix": "pre"}},
            {"input": {"words": ["a"]}, "expected": {"length": 1, "prefix": "a"}},
            {"input": {"words": ["x" * 256, "x" * 256]}, "expected": {"length": 256, "prefix": "x" * 256}},
            {"input": {"words": ["abc", "ab", "abcd"]}, "expected": {"length": 2, "prefix": "ab"}},
            {"input": {"words": ["aaa", "aa", "a"]}, "expected": {"length": 1, "prefix": "a"}},
        ],
        "property_family": (
            "For 250 seeded samples use n in 0..10 and random lowercase words with lengths 0..12, "
            "including shared prefixes; compare all three C functions and Python's commonprefix. "
            "Add a 256-byte common prefix, 256 single-character words, empty-word cases and a "
            "random alphabet with many ties."
        ),
    },
]


# ---------------------------------------------------------------------------
# Build the frozen task document
# ---------------------------------------------------------------------------

PRIOR_CLEANROOM_TASK_IDS = [
    "scr_coin_change_min", "scr_count_bits_upto", "scr_count_inversions",
    "scr_count_primes_leq", "scr_count_subarray_sum", "scr_digit_sum_base",
    "scr_edit_distance", "scr_floor_mod_i32", "scr_histogram_max_rectangle",
    "scr_longest_valid_parentheses", "scr_lps_length", "scr_matrix_chain_min_ops",
    "scr_max_product_subarray", "scr_merge_intervals", "scr_min_path_sum",
    "scr_min_swaps_perm", "scr_next_greater_index", "scr_pow_mod_u64",
    "scr_rotate_left_bytes", "scr_schedule_max_profit", "scr_select_kth_smallest",
    "scr_zero_matrix",
]


def sha_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def refresh_hashes(task: dict) -> None:
    task["hashes"] = {
        "prompt_sha256": sha_text(task["prompt"]),
        "reference_solution_sha256": sha_text(task["reference_solution"]),
        "oracle_a_sha256": sha_text(task["oracle_a"]),
        "oracle_b_sha256": sha_text(task["oracle_b"]),
    }


def main() -> None:
    assert len(TASKS) == 16, len(TASKS)
    ids = [task["id"] for task in TASKS]
    assert len(set(ids)) == 16
    assert all(task_id.startswith("sc3_") for task_id in ids)
    assert not (set(ids) & set(PRIOR_CLEANROOM_TASK_IDS))
    for task in TASKS:
        refresh_hashes(task)
        assert len(task["boundary_vectors"]) >= 4
    task_hashes = {
        task["id"]: hashlib.sha256(canonical(task).encode("utf-8")).hexdigest()
        for task in TASKS
    }
    document = {
        "schema": "somac-cleanroom-v0.3-tasks",
        "version": "0.3.0",
        "status": (
            "FROZEN-SEED-ONLY; fresh 16-task sc3_ seed for the C-hygiene hypothesis; no "
            "candidate/model/GPU run; no capability claim"
        ),
        "fresh_seed": True,
        "supersedes_note": (
            "No prior task identity is reused or reworded. v0, v0.1 and v0.2 remain immutable; "
            "v0.3 is a new directory with a new sc3_ prefix, a new author identity/context, a new "
            "nonce, new validation RNG seed and a new freeze."
        ),
        "authoring": {
            "agent_role": "cleanroom-benchmark-builder",
            "agent_id": "somac-cleanroom-v0.3-fresh-author",
            "author_context": (
                "new delegated subagent context 'cleanroom-v03-builder', separate from the "
                "v0/v0.1/v0.2 authoring context"
            ),
            "declared_model": "deepseek-flash",
            "source_basis": [
                "the two close-out files and consolidated handoff state (quality bar only)",
                "the v0.1/v0.2 design, audit, audit-response and audit-result documents (quality bar only)",
                "the SOMA_CLEANROOM_V0_3_HYGIENE_DRAFT_2026-12-21.md hypothesis draft",
                "the v0.2 task JSON/validator/protocol/anchor/overlap files for schema shape",
                "the ten old Soma task-bank JSON files and the prior clean-room task JSONs, read solely for the directed full overlap check",
                "the v0.2 failure analysis and replication result (post-hoc hypothesis context only; no candidate answer text)",
            ],
            "clean_room_attestation": (
                "New author identity and context. All 16 prompts, signatures, references, "
                "oracles, boundary vectors and property families were authored from scratch: none "
                "is copied or adapted from v0, v0.1, v0.2 or the old task banks. Reading was limited "
                "to the closeout/audit/design state for the quality bar, the v0.2 seed files for "
                "schema shape, and prior task banks for the required overlap check. No prompt-spec "
                "generator, candidate answer, candidate output, harness result or reviewer verdict "
                "was read. No candidate model, GPU, or capability trial was run."
            ),
        },
        "seed": {
            "authoring_nonce_hex": AUTHORING_NONCE_HEX,
            "test_rng_seed_hex": TEST_RNG_SEED_HEX,
            "created_utc": CREATED_UTC,
            "task_order": "frozen list order, 1..16",
            "test_rng_rule": (
                "For each task id, seed = first 16 bytes of SHA-256(\"somac-v0.3|\" + "
                "test_rng_seed_hex + \"|\" + task_id), interpreted big-endian; use Python "
                "random.Random(seed)."
            ),
        },
        "hygiene_hypothesis": {
            "id": "H1",
            "status": "UNRUN hypothesis only; the v0.2 7B greedy 8/16 is unreplicated and cannot be used as evidence",
            "text": (
                "A small C-hygiene preflight rubric (strict C99 compile contract with needed "
                "headers, no writes through const pointers, initialized state, boundary/wrap "
                "checks) may reduce strict-compile and uninitialized-state failures."
            ),
            "arms": {
                "A": "plain prompt (baseline), frozen settings",
                "B": "same prompt plus the frozen hygiene checklist or operator strict-compile preflight, frozen settings",
            },
            "claim_rule": (
                "Both arms pass the fixed new 4-task cheap-kill (>=3/4); on the full 16, B must "
                "exceed A by >=4/16 with no losses on items both arms answered correctly; any "
                "cheap-kill <3/4 or no lift is KILL; before any claim a fresh replication is "
                "required; no prompt re-tuning after outcomes and no candidate shopping."
            ),
            "open_before_prereg": [
                "exact hygiene checklist wording (prompt-side vs operator-side)",
                "arms, settings, candidate identity and reviewers are NOT registered here",
                "a fresh G0 one-shot check is required; the frozen ledger says G0 STOP",
            ],
        },
        "prior_cleanroom_task_ids": PRIOR_CLEANROOM_TASK_IDS,
        "prior_cleanroom_task_banks": [
            "soma-next/moonshot/somac_cleanroom_v0/somac_v0_tasks.json",
            "soma-next/moonshot/somac_cleanroom_v0_1/somac_v01_tasks.json",
            "soma-next/moonshot/somac_cleanroom_v0_2/somac_v02_tasks.json",
        ],
        "previous_versions": {
            "v0": {"tasks_sha256": "e52893245bd6d2e43bd54d77307e850c733d0a0d2754a3fa8c424cd8e4921a36", "audit_verdict": "SEED_AUDIT_FAIL"},
            "v0.1": {"tasks_sha256": "f9146b70f5e560f9f2e61662b80abe8be68e8bd344358e88537ccfbf7b18b22d", "audit_verdict": "SEED_AUDIT_FAIL"},
            "v0.2": {"tasks_sha256": "2d034a7b1a23c2bda96e0690f7a114f9fcf691ed71ae7ce8c6f67d0300ac9957", "audit_verdict": "SEED_AUDIT_PASS_WITH_CAVEATS"},
        },
        "overlap_audit": {
            "status": "required-before-scoring; v0.3 report generated separately by somac_v03_overlap_check.py",
            "old_bank_files": [
                "succession_v0_tasks.json", "succession_v01_tasks.json",
                "succession_v02_tasks.json", "cl02_fresh_tasks.json",
                "cc_graph_fresh_tasks.json", "somaboundary_v0_tasks.json",
                "somawitness_v0_trial_tasks.json", "somawitness_v0_1_trial_tasks.json",
                "somasynth_v0_1_fresh_tasks.json", "somasynth_v0_2_tasks.json",
            ],
            "old_task_records": 506,
            "old_distinct_prompts": 391,
            "prior_cleanroom_task_records": 48,
            "prior_cleanroom_distinct_prompts": 24,
            "prior_total_records": 554,
            "prior_total_distinct_prompts": 415,
            "report_artifacts": [
                "somac_v03_overlap_check.py",
                "somac_v03_overlap_check.json",
                "somac_v03_overlap_check.md",
            ],
            "scope": "all 16 active v0.3 tasks against the ten old banks plus v0, v0.1 and v0.2 task JSONs",
            "cannot_prove_semantic_novelty": (
                "the report classifies retrieved nearest old tasks by author review; a fresh "
                "independent audit must repeat it"
            ),
        },
        "freeze": {"task_record_sha256": task_hashes},
        "task_count": len(TASKS),
        "tasks": TASKS,
        "claim_limits": [
            "No model, GPU, capability, or candidate trial was run.",
            "Reference/oracle validation is design validation, not blind adjudication or a capability result.",
            "No SomaFuzz gate is used and no oracle-clean label is asserted.",
            "G0 remains STOP: no positive claim passes the frozen ledger; this seed does not authorize a run.",
            "H1 is an untested post-hoc hypothesis; the v0.2 7B greedy result is unreplicated.",
            "The fixed cheap-kill screen is newly chosen for v0.3 and has never been run; its 4 tasks are not v0.2 screen tasks.",
        ],
    }
    raw = json.dumps(document, indent=2, ensure_ascii=False) + "\n"
    out = HERE / "somac_v03_tasks.json"
    out.write_text(raw, encoding="utf-8")
    print(f"wrote {out} ({len(raw.encode('utf-8'))} bytes, {len(TASKS)} tasks)")
    for task in TASKS:
        print(task["hashes"]["prompt_sha256"][:16], task_hashes[task["id"]], task["id"])


if __name__ == "__main__":
    main()

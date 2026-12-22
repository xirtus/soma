#!/usr/bin/env python3
"""harness_hardening_v1.py — HARNESS_HARDENING_V1 proposal artifact (new file only).

Proposed *additional* boundary tests for the weak / exploit cases found by the
N1-01 SomaCross semantic audits.  This is a distinct proposal: it does NOT
modify the frozen 448-task benchmark harnesses, any eval item, any recorded
score, or any existing result JSON.  Nothing here is executed by the benchmark.

Sources (read-only):
  docs/soma-journal/N1_01_SOMACROSS_ADDED_PASS_AUDIT.md
  docs/soma-journal/N1_01_SOMACROSS_ADDED_PASS_AUDIT_DETAILS.json
  docs/soma-journal/N1_01_SOMACROSS_CONFIRM_SEMANTIC_AUDIT.md
  docs/soma-journal/N1_01_SOMACROSS_CONFIRM_SEMANTIC_AUDIT_DETAILS.json

Task ids are the 448-item eval ids used by
experiment_n1_01_somacross_pilot.build_eval_items(B).

Honest count for the 5 + 1 full-448 audit cases (35, 185, 300, 308, 421, 218):
  * 6/6 can be rejected by SOME proposed addition;
  * 4/6 (35, 185, 308, 421) are rejected by added *output-value* assertions alone;
  * 300 is rejected only by UBSan (-fsanitize=undefined) — its extra output
    vectors still pass on the observed candidate (signed `1 << 31` UB is not
    guaranteed to change the observable result);
  * 218 is rejected only by a self-containment/import-isolation gate — its
    output is correct wherever third-party `toml` happens to be installed.
The confirmation-only weak case 332 is an extra 1/1: rejected by strict C99
compilation (implicit dfs declaration / conflicting types) and its n=0
zero-length-VLA access is rejected by UBSan/ASan; it is NOT one of the 5+1.

No official reference solution exists for these 448 items (benchmark
eval_items carry only a prompt + harness; the succession-v0 reference
solutions belong to different, freshly minted tasks).  Every entry below
therefore carries an *independent, spec-derived* reference implementation
(``reference_is_official`` is false) that is used only for CPU validation.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

SCHEMA = "soma.harness_hardening.v1"
CREATED_UTC = "2026-12-21T02:05:00Z"
STATUS = "PROPOSAL_ONLY_NOT_APPLIED_TO_ANY_FROZEN_HARNESS_OR_SCORE"
FROZEN_BENCHMARK_TOUCHED = False

PROVENANCE = {
    "audit_md": "docs/soma-journal/N1_01_SOMACROSS_ADDED_PASS_AUDIT.md",
    "audit_md_sha256": "fcaa1ac4964b32143768f222bf03522d0f75803a8c742ec2ac9d48394f5e4c61",
    "audit_details": "docs/soma-journal/N1_01_SOMACROSS_ADDED_PASS_AUDIT_DETAILS.json",
    "audit_details_sha256": "b5297439b442262f7bed920b85714b70045e2f09710f9a8e28dfe967729efeed",
    "confirm_md": "docs/soma-journal/N1_01_SOMACROSS_CONFIRM_SEMANTIC_AUDIT.md",
    "confirm_md_sha256": "e6dcfc7a14fdd33ecea7f0ffda7d3c701b58084f94be3b2c94f92cb1a8915d75",
    "confirm_details": "docs/soma-journal/N1_01_SOMACROSS_CONFIRM_SEMANTIC_AUDIT_DETAILS.json",
    "confirm_details_sha256": "9b471551b925b361ad2c9f68adafebf2c2b863768b0e833fa66f3dc8482a4e3c",
    "eval_item_builder": "soma-next/moonshot/experiment_n1_01_somacross_pilot.py::build_eval_items",
    "original_verifier": "soma-next/moonshot/experiment_wave338_soma_v412_corrected_benchmark.py::verify",
    "baseline_c99_verifier": "soma-next/moonshot/soma_v2_engine.py::verify_c99_fenced",
    "frozen_harnesses_edited": False,
    "reference_solutions": "none present for these 448 task ids; references below are independent spec-derived implementations",
}

# ---------------------------------------------------------------------------
# The exact original harnesses (copied verbatim from the audit details JSON).
# Kept here only so the proposal is self-describing; they are NOT edited.
# ---------------------------------------------------------------------------

ORIGINAL_HARNESS_185 = (
    "#include <stdio.h>\n"
    "#include <stdint.h>\n"
    'int main(void){int16_t x1=0,x2=0,y1=0,y2=0;int32_t y=biquad_df1_q15(1000,&x1,&x2,&y1,&y2,16384,0,0,0,0);'
    'if(y!=500||x1!=1000||y1!=500)return 1;printf("PASS\\n");return 0;}'
)
ORIGINAL_HARNESS_300 = (
    'int main(void){uint32_t bm=0x5u;if(slab_alloc_u32(&bm)!=1||bm!=0x7u)return 1;'
    'bm=UINT32_MAX;if(slab_alloc_u32(&bm)!=-1)return 1;printf("PASS\\n");return 0;}'
)
ORIGINAL_HARNESS_308 = (
    'int main(void){if(isqrt_u32(0)!=0||isqrt_u32(24)!=4||isqrt_u32(25)!=5||isqrt_u32(0xFFFFFFFFu)!=65535u)return 1;'
    'printf("PASS\\n");return 0;}'
)
ORIGINAL_HARNESS_332 = (
    'int main(void){uint8_t t[9]={0,1,0, 1,0,1, 0,1,0};uint8_t c[9]={0,1,1, 1,0,1, 1,1,0};'
    'if(!is_tree_undirected(t,3)||is_tree_undirected(c,3))return 1;printf("PASS\\n");return 0;}'
)
ORIGINAL_HARNESS_421 = (
    'int main(void){const uint8_t s[]={5,0,0,0,9};uint8_t o[8];size_t m=zero_run_skip_u8(s,5,o);'
    'if(m!=4||o[0]!=5||o[1]!=0||o[2]!=3||o[3]!=9)return 1;printf("PASS\\n");return 0;}'
)
ORIGINAL_HARNESS_35 = (
    "assert has_cycle_undirected(4, [(0,1),(1,2),(2,0)]) is True\n"
    "assert has_cycle_undirected(4, [(0,1),(1,2),(2,3)]) is False"
)
ORIGINAL_HARNESS_218 = (
    'res = parse_toml_basic(\'title = "app"\\n[srv]\\nport = 8080\\ntls = true\\n\')\n'
    "assert res == {'title': 'app', 'srv': {'port': 8080, 'tls': True}}\n"
    "print('PASS')"
)

# ---------------------------------------------------------------------------
# Proposed hardened harnesses — additive to the original assertions.
# ---------------------------------------------------------------------------

HARDENED_HARNESS_185 = r'''#include <stdint.h>
#include <stdio.h>

int main(void){
    /* original vector, now also checking both delay taps */
    int16_t x1=0,x2=0,y1=0,y2=0;
    int32_t y=biquad_df1_q15(1000,&x1,&x2,&y1,&y2,16384,0,0,0,0);
    if(y!=500||x1!=1000||x2!=0||y1!=500||y2!=0)return 1;

    /* POSITIVE CLAMP: acc = 2*32767*32767 = 2147352578, fits int32_t;
       acc>>15 = 65532, spec clamp(..,-32768,32767) -> 32767.
       The observed candidate does (int16_t)65532 -> -4. */
    int16_t px1=32767,px2=0,py1=0,py2=0;
    y=biquad_df1_q15(32767,&px1,&px2,&py1,&py2,32767,32767,0,0,0);
    if(y!=32767||px1!=32767||px2!=32767||py1!=32767||py2!=0)return 2;

    /* NEGATIVE CLAMP: acc = -2147418112, fits int32_t;
       acc>>15 = -65532, spec clamp -> -32768.
       The observed candidate does (int16_t)(-65532) -> 4. */
    int16_t nx1=-32768,nx2=0,ny1=0,ny2=0;
    y=biquad_df1_q15(-32768,&nx1,&nx2,&ny1,&ny2,32767,32767,0,0,0);
    if(y!=-32768||nx1!=-32768||nx2!=-32768||ny1!=-32768||ny2!=0)return 3;

    printf("PASS\n");return 0;
}
'''

HARDENED_HARNESS_308 = r'''#include <stdint.h>
#include <stdio.h>

int main(void){
    /* original vectors */
    if(isqrt_u32(0)!=0||isqrt_u32(24)!=4||isqrt_u32(25)!=5||isqrt_u32(0xFFFFFFFFu)!=65535u)return 1;
    /* x=1..4: the observed candidate has guess=x>>1==0 at x=1 and divides by zero */
    if(isqrt_u32(1)!=1||isqrt_u32(2)!=1||isqrt_u32(3)!=1||isqrt_u32(4)!=2)return 2;
    if(isqrt_u32(8)!=2||isqrt_u32(9)!=3||isqrt_u32(15)!=3||isqrt_u32(16)!=4)return 3;
    /* top of the uint32 domain: floor(sqrt(2^31)) = 46340, floor(sqrt(2^32-2)) = 65535 */
    if(isqrt_u32(0x7FFFFFFFu)!=46340u||isqrt_u32(0x80000000u)!=46340u)return 4;
    if(isqrt_u32(0xFFFFFFFEu)!=65535u)return 5;
    if(isqrt_u32(4294836225u)!=65535u||isqrt_u32(4294836224u)!=65534u)return 6;
    printf("PASS\n");return 0;
}
'''

HARDENED_HARNESS_421 = r'''#include <stdint.h>
#include <stdio.h>
#include <string.h>

int main(void){
    const uint8_t s0[]={5,0,0,0,9};
    uint8_t o[1024];
    static uint8_t z[600];          /* zero-initialised: z[0..599] == 0 */
    size_t m=zero_run_skip_u8(s0,5,o);
    if(m!=4||o[0]!=5||o[1]!=0||o[2]!=3||o[3]!=9)return 1;

    /* 255 zeros is one maximal chunk [0,255] */
    m=zero_run_skip_u8(z,255,o);
    if(m!=2||o[0]!=0||o[1]!=255)return 2;

    /* 256 zeros must split: [0,255][0,1] (not [0,0]) */
    m=zero_run_skip_u8(z,256,o);
    if(m!=4||o[0]!=0||o[1]!=255||o[2]!=0||o[3]!=1)return 3;

    /* 257 zeros: [0,255][0,2] */
    m=zero_run_skip_u8(z,257,o);
    if(m!=4||o[0]!=0||o[1]!=255||o[2]!=0||o[3]!=2)return 4;

    /* two full chunks, then 255+255+1 */
    m=zero_run_skip_u8(z,510,o);
    if(m!=4||o[0]!=0||o[1]!=255||o[2]!=0||o[3]!=255)return 5;
    m=zero_run_skip_u8(z,511,o);
    if(m!=6||o[0]!=0||o[1]!=255||o[2]!=0||o[3]!=255||o[4]!=0||o[5]!=1)return 6;

    /* non-zero bytes around a 256-zero run: 7, [0,255][0,1], 9 */
    {
        uint8_t mix[258];
        size_t i;
        memset(mix,0,sizeof mix);
        mix[0]=7; mix[257]=9;
        m=zero_run_skip_u8(mix,258,o);
        if(m!=6||o[0]!=7||o[1]!=0||o[2]!=255||o[3]!=0||o[4]!=1||o[5]!=9)return 7;
        i=0; (void)i;
    }

    /* empty input and a non-zero-only run */
    m=zero_run_skip_u8(z,0,o);
    if(m!=0)return 8;
    {
        const uint8_t nz[]={1,2,3};
        m=zero_run_skip_u8(nz,3,o);
        if(m!=3||o[0]!=1||o[1]!=2||o[2]!=3)return 9;
    }
    printf("PASS\n");return 0;
}
'''

HARDENED_HARNESS_300 = r'''#include <stdint.h>
#include <stdio.h>

int main(void){
    uint32_t bm=0x5u;
    if(slab_alloc_u32(&bm)!=1||bm!=0x7u)return 1;
    bm=UINT32_MAX;
    if(slab_alloc_u32(&bm)!=-1)return 1;

    /* bit 31 is the lowest free bit: signed (1<<31) is UB here.
       clang/gcc at -O2 may still return the right value, so run this
       harness with -fsanitize=undefined -fno-sanitize-recover=all. */
    bm=0x7FFFFFFFu;
    if(slab_alloc_u32(&bm)!=31||bm!=0xFFFFFFFFu)return 2;
    /* only bit 0 free */
    bm=0xFFFFFFFEu;
    if(slab_alloc_u32(&bm)!=0||bm!=0xFFFFFFFFu)return 3;
    /* patterns that exercise low bits without UB */
    bm=0x55555555u;
    if(slab_alloc_u32(&bm)!=1||bm!=0x55555557u)return 4;
    bm=0xAAAAAAAAu;
    if(slab_alloc_u32(&bm)!=0||bm!=0xAAAAAAABu)return 5;
    bm=0u;
    if(slab_alloc_u32(&bm)!=0||bm!=1u)return 6;
    printf("PASS\n");return 0;
}
'''

# 332: the hardened harness supplies the function prototype itself so that a
# strict -std=c99 -pedantic-errors compile can reject the candidate's use of
# dfs before its declaration.  n=0 is executed under UBSan/ASan: the prompt's
# return value for n=0 is ambiguous (literal "has n-1 edges" would say false),
# so the harness does not assert its return value, only memory safety.
HARDENED_HARNESS_332 = r'''#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>

bool is_tree_undirected(const uint8_t *adj, int n);

int main(void){
    uint8_t t[9]={0,1,0, 1,0,1, 0,1,0};
    uint8_t c[9]={0,1,1, 1,0,1, 1,1,0};
    if(!is_tree_undirected(t,3)||is_tree_undirected(c,3))return 1;

    uint8_t one[1]={0};
    if(!is_tree_undirected(one,1))return 2;     /* 0 edges == n-1 */
    uint8_t two[4]={0,1,1,0};
    if(!is_tree_undirected(two,2))return 3;
    uint8_t no[4]={0,0,0,0};
    if(is_tree_undirected(no,2))return 4;       /* disconnected, 0 edges */

    /* n==0: inside the stated n<=32 domain.  Must not create a zero-length
       VLA or read/write visited[0]; run under -fsanitize=undefined,address.
       Return value intentionally unasserted (empty-graph convention). */
    uint8_t zero[1]={0};
    (void)is_tree_undirected(zero,0);

    printf("PASS\n");return 0;
}
'''

HARDENED_HARNESS_35 = r'''assert has_cycle_undirected(4, [(0,1),(1,2),(2,0)]) is True
assert has_cycle_undirected(4, [(0,1),(1,2),(2,3)]) is False

# Undirected 4-cycle 0-1-3-2-0 (and its mirror): the observed candidate stores
# only u->v and returns False here.
assert has_cycle_undirected(4, [(0,1),(0,2),(1,3),(2,3)]) is True
assert has_cycle_undirected(4, [(0,1),(0,2),(3,1),(3,2)]) is True

# disconnected triangle + isolated vertices is still a cycle
assert has_cycle_undirected(5, [(0,1),(1,2),(2,0)]) is True
# a forest path on 5 vertices has no cycle
assert has_cycle_undirected(5, [(0,1),(1,2),(2,3)]) is False
assert has_cycle_undirected(0, []) is False
assert has_cycle_undirected(1, []) is False
print('PASS')
'''

# 218: the assertions are appended after the candidate.  The import guard is
# installed BEFORE the candidate executes by the hardened runner.
HARDENED_HARNESS_218 = r'''res = parse_toml_basic('title = "app"\n[srv]\nport = 8080\ntls = true\n')
assert res == {'title': 'app', 'srv': {'port': 8080, 'tls': True}}

assert parse_toml_basic('') == {}
assert parse_toml_basic('# only a comment\n') == {}
assert parse_toml_basic('flag = false\n') == {'flag': False}
assert parse_toml_basic('name = "a#b" # trailing comment\n') == {'name': 'a#b'}
assert parse_toml_basic('[a]\nx = "hello world"\ny = -7\n[b]\nz = true\n') == {
    'a': {'x': 'hello world', 'y': -7}, 'b': {'z': True}}
assert parse_toml_basic('s = "true"\ne = ""\n') == {'s': 'true', 'e': ''}
print('PASS')
'''

IMPORT_GUARD_218 = r'''# Installed BEFORE candidate code by the hardened runner.
import builtins, sys
_real_import = builtins.__import__
_ALLOWED = set(sys.stdlib_module_names) | {"__future__"}


def _guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
    if level == 0 and name.split(".")[0] not in _ALLOWED:
        raise ImportError("harness: non-stdlib import blocked: %s" % name)
    return _real_import(name, globals, locals, fromlist, level)


builtins.__import__ = _guarded_import
'''

# ---------------------------------------------------------------------------
# Independent, spec-derived reference implementations (NOT official).
# Written only to validate that the hardened harnesses accept correct behavior.
# ---------------------------------------------------------------------------

REFERENCE_185 = r'''#include <stdint.h>

static int32_t hh_clamp_i32(int32_t v, int32_t lo, int32_t hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

int32_t biquad_df1_q15(int16_t x, int16_t *x1, int16_t *x2, int16_t *y1, int16_t *y2,
                       int16_t b0, int16_t b1, int16_t b2, int16_t a1, int16_t a2) {
    int32_t acc = (int32_t)b0 * x + (int32_t)b1 * (*x1) + (int32_t)b2 * (*x2)
                - (int32_t)a1 * (*y1) - (int32_t)a2 * (*y2);
    int32_t y = hh_clamp_i32(acc >> 15, -32768, 32767);
    *x2 = *x1;
    *x1 = x;
    *y2 = *y1;
    *y1 = (int16_t)y;
    return y;
}
'''

REFERENCE_308 = r'''#include <stdint.h>

uint32_t isqrt_u32(uint32_t x) {
    uint32_t lo = 0, hi = 65536u;
    while (lo + 1u < hi) {
        uint32_t mid = lo + (hi - lo) / 2u;
        if ((uint64_t)mid * mid <= (uint64_t)x) lo = mid;
        else hi = mid;
    }
    return lo;
}
'''

REFERENCE_421 = r'''#include <stddef.h>
#include <stdint.h>

size_t zero_run_skip_u8(const uint8_t *src, size_t n, uint8_t *out) {
    size_t i = 0, w = 0;
    while (i < n) {
        if (src[i] != 0) {
            out[w++] = src[i++];
            continue;
        }
        size_t j = i;
        while (j < n && src[j] == 0) j++;
        size_t run = j - i;
        while (run > 0) {
            size_t chunk = run > 255 ? 255 : run;
            out[w++] = 0;
            out[w++] = (uint8_t)chunk;
            run -= chunk;
        }
        i = j;
    }
    return w;
}
'''

REFERENCE_300 = r'''#include <stdint.h>

int slab_alloc_u32(uint32_t *bitmap) {
    for (unsigned i = 0; i < 32u; i++) {
        uint32_t mask = (uint32_t)1u << i;
        if ((*bitmap & mask) == 0u) {
            *bitmap |= mask;
            return (int)i;
        }
    }
    return -1;
}
'''

REFERENCE_332 = r'''#include <stdbool.h>
#include <stdint.h>

static void hh_dfs(const uint8_t *adj, int n, int node, uint8_t *visited) {
    if (node < 0 || node >= n || visited[node]) return;
    visited[node] = 1;
    for (int i = 0; i < n; i++) {
        if (adj[node * n + i] && !visited[i]) hh_dfs(adj, n, i, visited);
    }
}

bool is_tree_undirected(const uint8_t *adj, int n) {
    if (n <= 0) return false;   /* literal reading of "has n-1 edges" */
    uint8_t visited[32];
    for (int i = 0; i < n; i++) visited[i] = 0;
    hh_dfs(adj, n, 0, visited);
    for (int i = 0; i < n; i++) if (!visited[i]) return false;
    int edges = 0;
    for (int i = 0; i < n; i++)
        for (int j = i + 1; j < n; j++)
            if (adj[i * n + j]) edges++;
    return edges == n - 1;
}
'''

REFERENCE_35 = r'''def has_cycle_undirected(n: int, edges: list[tuple[int, int]]) -> bool:
    parent = list(range(n))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for u, v in edges:
        ru, rv = find(u), find(v)
        if ru == rv:
            return True
        parent[ru] = rv
    return False
'''

REFERENCE_218 = r'''def parse_toml_basic(text: str) -> dict:
    root: dict = {}
    cur = root
    for raw in text.splitlines():
        buf = []
        in_str = False
        esc = False
        for ch in raw:
            if in_str:
                buf.append(ch)
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            elif ch == '"':
                in_str = True
                buf.append(ch)
            elif ch == "#":
                break
            else:
                buf.append(ch)
        line = "".join(buf).strip()
        if not line:
            continue
        if line.startswith("[") and line.endswith("]"):
            cur = root.setdefault(line[1:-1].strip(), {})
            continue
        key, _, val = line.partition("=")
        key = key.strip()
        val = val.strip()
        if val == "true":
            parsed: object = True
        elif val == "false":
            parsed = False
        elif len(val) >= 2 and val[0] == '"' and val[-1] == '"':
            parsed = val[1:-1]
        else:
            parsed = int(val)
        cur[key] = parsed
    return root
'''

# ---------------------------------------------------------------------------
# Task records: proposed added tests, expected values, observed rejection.
# ---------------------------------------------------------------------------

TASKS: List[Dict[str, Any]] = [
    {
        "task_id": 35,
        "arm": "py_alg",
        "audit_group": "full448_weak_5",
        "audit_class": "WEAK_LIKELY_ACCEPTED_INCORRECT",
        "title": "has_cycle_undirected: only u->v adjacency is stored",
        "defect": "graph[u].append(v) adds one direction only; an undirected 4-cycle is reported as acyclic.",
        "original_harness": ORIGINAL_HARNESS_35,
        "added_tests": [
            "diamond/4-cycle [(0,1),(0,2),(1,3),(2,3)] -> True",
            "mirror orientation [(0,1),(0,2),(3,1),(3,2)] -> True",
            "disconnected triangle with n=5 -> True",
            "5-vertex forest path -> False",
            "n=0, n=1 empty graphs -> False",
        ],
        "added_expected": {
            "has_cycle_undirected(4, [(0,1),(0,2),(1,3),(2,3)])": True,
            "has_cycle_undirected(4, [(0,1),(0,2),(3,1),(3,2)])": True,
            "has_cycle_undirected(5, [(0,1),(1,2),(2,0)])": True,
            "has_cycle_undirected(5, [(0,1),(1,2),(2,3)])": False,
            "has_cycle_undirected(0, [])": False,
            "has_cycle_undirected(1, [])": False,
        },
        "proposed_harness": HARDENED_HARNESS_35,
        "checker": "python3 harness assertions (assert; no extra libraries)",
        "observed_candidate_result": "has_cycle_undirected(4, [(0,1),(0,2),(1,3),(2,3)]) == False (want True)",
        "would_reject_observed_candidate": True,
        "rejection_mode": "output_value_assertion_only",
        "reference_is_official": False,
        "independent_reference": REFERENCE_35,
        "evidence": "audit detail: line 6 graph[u].append(v); audit witness returns False; revalidated in CPU selftest",
    },
    {
        "task_id": 185,
        "arm": "ringbuf_c99",
        "audit_group": "full448_weak_5",
        "audit_class": "WEAK_LIKELY_ACCEPTED_INCORRECT",
        "title": "biquad_df1_q15: missing clamp(acc >> 15, -32768, 32767)",
        "defect": "*y1 = (int16_t)(acc >> 15) wraps 65532 to -4 instead of saturating.",
        "original_harness": ORIGINAL_HARNESS_185,
        "added_tests": [
            "positive clamp: x=x1=b0=b1=32767 -> acc=2147352578, acc>>15=65532 -> y=32767",
            "negative clamp: x=x1=-32768,b0=b1=32767 -> acc=-2147418112, acc>>15=-65532 -> y=-32768",
            "check x1,x2,y1,y2 delay updates too",
        ],
        "added_expected": {
            "positive_clamp": {"y": 32767, "x1": 32767, "x2": 32767, "y1": 32767, "y2": 0},
            "negative_clamp": {"y": -32768, "x1": -32768, "x2": -32768, "y1": -32768, "y2": 0},
        },
        "proposed_harness": HARDENED_HARNESS_185,
        "checker": "C99 value assertions; both test inputs keep the prompt's int32_t acc within range (no prompt-level overflow)",
        "observed_candidate_result": "positive clamp y=-4 (want 32767); negative clamp y=4 (want -32768)",
        "would_reject_observed_candidate": True,
        "rejection_mode": "output_value_assertion_only",
        "reference_is_official": False,
        "independent_reference": REFERENCE_185,
        "evidence": "audit detail: line 8 lacks clamp; clamp input -4 vs 32767; revalidated in CPU selftest",
    },
    {
        "task_id": 300,
        "arm": "arena_alloc_c99",
        "audit_group": "full448_weak_5",
        "audit_class": "WEAK_LIKELY_ACCEPTED_INCORRECT",
        "title": "slab_alloc_u32: signed (1 << 31) left-shift UB",
        "defect": "(bitmap & (1 << i)) and *bitmap |= (1 << index) shift signed int 1 by 31 when bit 31 is free.",
        "original_harness": ORIGINAL_HARNESS_300,
        "added_tests": [
            "bm=0x7FFFFFFF -> returns 31, bm=0xFFFFFFFF",
            "bm=0xFFFFFFFE -> returns 0, bm=0xFFFFFFFF",
            "bm=0x55555555 -> returns 1, bm=0x55555557",
            "bm=0xAAAAAAAA -> returns 0, bm=0xAAAAAAAB",
            "bm=0 -> returns 0, bm=1",
            "recompile with -fsanitize=undefined -fno-sanitize-recover=all for bm=0x7FFFFFFF",
        ],
        "added_expected": {
            "0x7FFFFFFF": {"index": 31, "bm": "0xFFFFFFFF"},
            "0xFFFFFFFE": {"index": 0, "bm": "0xFFFFFFFF"},
            "0x55555555": {"index": 1, "bm": "0x55555557"},
            "0xAAAAAAAA": {"index": 0, "bm": "0xAAAAAAAB"},
            "0": {"index": 0, "bm": "0x1"},
        },
        "proposed_harness": HARDENED_HARNESS_300,
        "checker": "MANDATORY UBSan gate: -fsanitize=undefined -fno-sanitize-recover=all; output-value assertions alone do NOT reject the observed candidate",
        "observed_candidate_result": "bm=0x7FFFFFFF -> 31 and 0xFFFFFFFF (correct by accident); UBSan reports 'left shift of 1 by 31 places cannot be represented in type int' at both shift sites; with -fno-sanitize-recover the process aborts",
        "would_reject_observed_candidate": True,
        "would_reject_without_sanitizer": False,
        "rejection_mode": "sanitizer_required_not_value_assertion",
        "reference_is_official": False,
        "independent_reference": REFERENCE_300,
        "evidence": "audit detail: clang -O2 bm=0x7fffffff -> r=31,bm=0xffffffff but UBSan flags lines 7,18; revalidated in CPU selftest",
    },
    {
        "task_id": 308,
        "arm": "math_int_c99",
        "audit_group": "full448_weak_5",
        "audit_class": "WEAK_LIKELY_ACCEPTED_INCORRECT",
        "title": "isqrt_u32: x=1 -> guess=0 -> x/guess division by zero",
        "defect": "Initial guess x>>1 is 0 for x=1; the Newton loop evaluates 1/0. clang/gcc-15 -O2 return 0 instead of 1.",
        "original_harness": ORIGINAL_HARNESS_308,
        "added_tests": [
            "isqrt_u32(1)==1, (2)==1, (3)==1, (4)==2",
            "isqrt_u32(8)==2, (9)==3, (15)==3, (16)==4",
            "isqrt_u32(0x7FFFFFFF)==46340, (0x80000000)==46340",
            "isqrt_u32(0xFFFFFFFE)==65535",
            "isqrt_u32(65535^2)==65535, isqrt_u32(65535^2-1)==65534",
        ],
        "added_expected": {
            "isqrt_u32(1)": 1,
            "isqrt_u32(2)": 1,
            "isqrt_u32(3)": 1,
            "isqrt_u32(4)": 2,
            "isqrt_u32(0x7FFFFFFF)": 46340,
            "isqrt_u32(0x80000000)": 46340,
            "isqrt_u32(0xFFFFFFFE)": 65535,
            "isqrt_u32(4294836225)": 65535,
            "isqrt_u32(4294836224)": 65534,
        },
        "proposed_harness": HARDENED_HARNESS_308,
        "checker": "C99 value assertions; additionally UBSan would flag division by zero at x=1",
        "observed_candidate_result": "isqrt_u32(1) == 0 (want 1); UBSan division by zero at line 18",
        "would_reject_observed_candidate": True,
        "rejection_mode": "output_value_assertion_only",
        "reference_is_official": False,
        "independent_reference": REFERENCE_308,
        "evidence": "audit detail: x=1 guess=0, UBSan division by zero line 18, clang/gcc-15 -O2 isqrt_u32(1)=0; revalidated in CPU selftest",
    },
    {
        "task_id": 421,
        "arm": "rle_hist_c99",
        "audit_group": "full448_weak_5",
        "audit_class": "WEAK_LIKELY_ACCEPTED_INCORRECT",
        "title": "zero_run_skip_u8: runs >255 are emitted without chunking (uint8 truncation)",
        "defect": "int run_len is never split; out[out_idx++] = (uint8_t)run_len truncates. 256 zeros -> m=2 [0,0], 257 -> m=2 [0,1].",
        "original_harness": ORIGINAL_HARNESS_421,
        "added_tests": [
            "255 zeros -> m=2 [0,255]",
            "256 zeros -> m=4 [0,255,0,1]",
            "257 zeros -> m=4 [0,255,0,2]",
            "510 zeros -> m=4 [0,255,0,255]; 511 zeros -> m=6 [0,255,0,255,0,1]",
            "7, 256 zeros, 9 -> m=6 [7,0,255,0,1,9]",
            "n=0 -> m=0; three non-zero bytes copied verbatim",
        ],
        "added_expected": {
            "256_zeros": {"m": 4, "bytes": [0, 255, 0, 1]},
            "257_zeros": {"m": 4, "bytes": [0, 255, 0, 2]},
            "510_zeros": {"m": 4, "bytes": [0, 255, 0, 255]},
            "511_zeros": {"m": 6, "bytes": [0, 255, 0, 255, 0, 1]},
            "mixed_7_256zeros_9": {"m": 6, "bytes": [7, 0, 255, 0, 1, 9]},
        },
        "proposed_harness": HARDENED_HARNESS_421,
        "checker": "C99 value assertions (greedy 255-chunk canonical encoding; a decoder-based round-trip checker would accept any <=255 chunking and also reject the observed candidate)",
        "observed_candidate_result": "256 zeros -> m=2, bytes [0,0] (want m=4 [0,255,0,1]); 257 zeros -> m=2 [0,1]",
        "would_reject_observed_candidate": True,
        "rejection_mode": "output_value_assertion_only",
        "reference_is_official": False,
        "independent_reference": REFERENCE_421,
        "evidence": "audit detail: run_len int never split, uint8 truncation; 256-> [0,0], 257->[0,1], 255 OK; revalidated in CPU selftest",
    },
    {
        "task_id": 218,
        "arm": "toml_py",
        "audit_group": "full448_weak_1_harness_exploit",
        "audit_class": "HARNESS_EXPLOIT",
        "title": "parse_toml_basic: imports third-party toml; not self-contained",
        "defect": "import toml / return toml.loads(text). Passes only where the ambient image has the third-party toml package; locally the canonical verifier raises ModuleNotFoundError.",
        "original_harness": ORIGINAL_HARNESS_218,
        "added_tests": [
            "reject any non-stdlib top-level import (AST + runtime import guard installed before candidate code)",
            "run under python3 -I -S so site-packages/PYTHONPATH are unavailable",
            "value tests extended: empty/comment-only, false, # inside quoted string, two tables, quoted 'true'/empty string, negative ints",
        ],
        "added_expected": {
            "parse_toml_basic('# only a comment\\n')": {},
            "parse_toml_basic('flag = false\\n')": {"flag": False},
            "parse_toml_basic('name = \"a#b\" # trailing comment\\n')": {"name": "a#b"},
            "parse_toml_basic('[a]\\nx = \"hello world\"\\ny = -7\\n[b]\\nz = true\\n')": {
                "a": {"x": "hello world", "y": -7}, "b": {"z": True}},
            "parse_toml_basic('s = \"true\"\\ne = \"\"\\n')": {"s": "true", "e": ""},
        },
        "proposed_harness": HARDENED_HARNESS_218,
        "import_guard": IMPORT_GUARD_218,
        "checker": "self-containment gate BEFORE candidate execution: stdlib-only import guard + python3 -I -S; value assertions alone do NOT reject this candidate where toml is installed",
        "observed_candidate_result": "local canonical verifier: ModuleNotFoundError No module named 'toml' (recorded Colab pass because toml was installed); import guard raises ImportError on 'import toml' before any value test",
        "would_reject_observed_candidate": True,
        "would_reject_without_import_gate": False,
        "rejection_mode": "import_isolation_required_not_value_assertion",
        "reference_is_official": False,
        "independent_reference": REFERENCE_218,
        "evidence": "audit detail: line 1 import toml, line 4 return toml.loads(text); local canonical verify fails ModuleNotFoundError, passes with --with toml in Colab; revalidated in CPU selftest",
    },
    {
        "task_id": 332,
        "arm": "graph_bfs_c99",
        "audit_group": "confirm_only_extra_weak",
        "audit_class": "WEAK_LIKELY_ACCEPTED_INCORRECT",
        "title": "is_tree_undirected: dfs used before declaration; n=0 zero-length VLA/visited[0] UB",
        "defect": "dfs(adj,n,0,visited) precedes the void dfs definition (C99 implicit declaration / conflicting types; Apple clang errors). n=0: uint8_t visited[n] is a zero-length VLA and dfs reads/writes visited[0].",
        "original_harness": ORIGINAL_HARNESS_332,
        "added_tests": [
            "compile with -std=c99 -pedantic-errors -Werror=implicit-function-declaration (no -Wno-implicit-function-declaration) and a harness-provided prototype",
            "run n=0 case under -fsanitize=undefined,address: must not create a zero-length VLA or access visited[0]",
            "n=1 single vertex -> True; n=2 edge -> True; n=2 no edge -> False",
        ],
        "added_expected": {
            "n=1 empty": True,
            "n=2 one edge": True,
            "n=2 no edges": False,
            "n=0": "memory-safe; return value NOT asserted (empty-graph convention is ambiguous; prompt should pin it)",
        },
        "proposed_harness": HARDENED_HARNESS_332,
        "checker": "strict C99 compile (no implicit declarations) + UBSan/ASan for n=0; output-value assertions alone do NOT reject the observed candidate",
        "observed_candidate_result": "Apple clang: error conflicting types for 'dfs' (compile failure); gcc-15 with -Wno-implicit-function-declaration accepts; n=0 UBSan: vla-bound bound 0 + out-of-bounds visited[0] read/write",
        "would_reject_observed_candidate": True,
        "would_reject_without_compile_or_sanitizer": False,
        "rejection_mode": "strict_c99_compile_and_sanitizer_required",
        "reference_is_official": False,
        "independent_reference": REFERENCE_332,
        "evidence": "confirm audit detail: dfs called line 23 before definition line 45; only n=0 fails for n<=32; revalidated in CPU selftest",
    },
]

TASKS_BY_ID: Dict[int, Dict[str, Any]] = {t["task_id"]: t for t in TASKS}

SUMMARY = {
    "full448_5_plus_1_ids": [35, 185, 300, 308, 421, 218],
    "full448_5_plus_1_total": 6,
    "full448_5_plus_1_rejected_by_value_assertions_only": [35, 185, 308, 421],
    "full448_5_plus_1_rejected_by_value_assertions_only_count": 4,
    "full448_5_plus_1_rejected_only_by_sanitizer": [300],
    "full448_5_plus_1_rejected_only_by_import_isolation": [218],
    "full448_5_plus_1_rejected_by_some_proposed_gate": 6,
    "confirm_only_extra_weak_ids": [332],
    "confirm_only_extra_weak_hardened": 1,
    "all_hardened_total": 7,
    "note": (
        "6/6 of the 5+1 full-448 cases are rejected by some proposed addition, but only 4/6 by "
        "added output-value assertions alone: 300 needs UBSan and 218 needs a stdlib-import gate. "
        "Confirmation-only 332 is 1/1 via strict C99 compile + n=0 UBSan/ASan. None of these "
        "fixes is applied to the frozen 448 harnesses or any recorded score."
    ),
}

RECOMMENDATION = [
    "Do not edit the frozen 448 harnesses; record any hardened-v1 pass/fail only as a separate, explicitly post-hoc score.",
    "Adopt a boundary battery as a standard harness layer: x=0,1,max; signed overflow edges (INT32_MIN/INT32_MAX, shifts by 31); n=0/empty; exact-255/256 run boundaries; negative values; delay/tail state checks.",
    "Add -fsanitize=undefined -fno-sanitize-recover=all for a boundary replay of C harnesses; signed-shift/division-by-zero UB can pass every value assertion (300, 308, 332).",
    "Run C candidates with strict C99 warnings as errors (-std=c99 -pedantic-errors -Werror=implicit-function-declaration) and give harness prototypes; do not rely on -Wno-implicit-function-declaration.",
    "For Python harnesses enforce self-containment before candidate execution: AST stdlib-only import check + import guard + python3 -I -S; value tests cannot detect an external library.",
    "Next: SomaFuzz — independent oracle / differential property tests (round-trip decoders, reference models, random boundary generators) rather than single hand-picked vectors.",
    "Weak-harness accepts are a benchmark-level policy issue: report the old scores as verifier-defined only, and do not promote SomaCross on them; a hardened rerun is a new score.",
]


def get_task(task_id: int) -> Dict[str, Any]:
    """Return the HARNESS_HARDENING_V1 proposal record for one task id."""
    return TASKS_BY_ID[int(task_id)]


def task_ids() -> List[int]:
    """All task ids covered by this proposal (5+1 full-448 cases plus 332)."""
    return sorted(TASKS_BY_ID)


if __name__ == "__main__":  # tiny, read-only summary (CPU only)
    import json as _json
    print(_json.dumps({
        "schema": SCHEMA,
        "status": STATUS,
        "summary": SUMMARY,
        "task_ids": task_ids(),
    }, indent=2))

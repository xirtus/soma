#!/usr/bin/env python3
"""cc_graph_fresh_mint.py -- fresh Capability Compiler graph_bfs_c99 panel mint.

NEW, additive, CPU-only.  It does not read any model outcome, does not touch
Colab/GPU, and does not modify any existing file.

What is fresh here (vs the consumed Succession v0.1/v0.2 graph panel):
  * a NEW 256-bit seed, committed by SHA-256 before the manifest exists
    (domain: soma-cc-graph-fresh-seed-v1:);
  * NEW issue ids SXG-01..SXG-10 and a NEW per-issue symbol salt (ccgf_<hex>_);
  * TEN NEW graph_bfs_c99 templates with NEW prompts, function symbols, reference
    solutions, literal harnesses and boundary spec lists.  None of the five
    v0.1/v0.2 graph contract types (has_cycle, count_reachable, flood_fill area,
    bfs_farthest, count_components) is reused: see cc_graph_fresh_oracle.py;
  * 10 issues x 4 rungs (base / invariant / coverage / silent_change) = 40 tasks.

Run, in order:
    python3 cc_graph_fresh_mint.py commit
    python3 cc_graph_fresh_mint.py mint
    python3 cc_graph_fresh_mint.py validate
    python3 cc_graph_fresh_mint.py verify
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import random
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent

MINT_VERSION = "cc-graph-fresh-mint/1.0.0"
SCHEMA_MANIFEST = "soma.capability_compiler.graph_fresh.tasks/1"
SCHEMA_COMMITMENT = "soma.capability_compiler.graph_fresh.commitment/1"
SCHEMA_VALIDATION = "soma.capability_compiler.graph_fresh.validation/1"
SCHEMA_SEED_REVEAL = "soma.capability_compiler.graph_fresh.seed.reveal/1"
SEED_DOMAIN = "soma-cc-graph-fresh-seed-v1:"
RNG_DOMAIN = "soma-cc-graph-fresh-rng-v1:"
SEED_SCHEME = "sha256('soma-cc-graph-fresh-seed-v1:' + lowercase_hex_seed)"
ISSUE_PREFIX = "SXG-"
SALT_PREFIX = "ccgf_%s_"
POCKET = "fresh_cc_graph_v1"
N_ISSUES = 10
N_TASKS = 40
N_RUNG = 10
RUNG_ORDER = ["base", "invariant", "coverage", "silent_change"]

DEFAULT_SEED_FILE = HERE / "cc_graph_fresh_seed.reveal.json"
DEFAULT_MANIFEST = HERE / "cc_graph_fresh_tasks.json"
DEFAULT_COMMITMENT = HERE / "cc_graph_fresh_commitment.json"
DEFAULT_VALIDATION = HERE / "cc_graph_fresh_validation.json"

GRAPH_SYS = ("You are an expert C99 embedded systems and static graph algorithm engineer. "
             "Output ONLY valid, self-contained C99 functions (no main(), no markdown fences).")

BASE_HEADERS = (
    "#include <stdint.h>\n#include <stddef.h>\n#include <stdbool.h>\n"
    "#include <stdio.h>\n#include <string.h>\n#include <limits.h>\n"
)

MAX_NEW_TOKENS = 220

# Template id -> fresh oracle kind (see cc_graph_fresh_oracle.py).
TEMPLATE_KIND = {
    "graph_fresh_layer_size": "layer_size",
    "graph_fresh_shortest_dist": "shortest_dist",
    "graph_fresh_zero_degree": "zero_degree_count",
    "graph_fresh_bipartite_forest": "bipartite_or_forest",
    "graph_fresh_extreme_degree": "extreme_degree",
    "graph_fresh_edge_count": "edge_count_upper",
    "graph_fresh_grid_path": "grid_path",
    "graph_fresh_grid_components": "grid_components",
    "graph_fresh_component_max": "component_max",
    "graph_fresh_reachable_pairs": "reachable_pairs",
}

CONSUMED_GRAPH_TEMPLATES = {
    "graph_has_cycle_directed", "graph_count_reachable", "graph_flood_fill_area_u8",
    "graph_bfs_farthest_vertex", "graph_count_components_undirected",
}


# --------------------------------------------------------------------------
# stdlib helpers
# --------------------------------------------------------------------------
def canonical_json(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_hex(data) -> str:
    if isinstance(data, str):
        data = data.encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def seed_hash(seed_hex: str) -> str:
    return sha256_hex(SEED_DOMAIN + seed_hex.lower())


def manifest_digest(manifest: dict) -> str:
    return sha256_hex(canonical_json(manifest))


def now_utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def rng_for(seed_hex: str, label: str) -> random.Random:
    h = hashlib.sha256((RNG_DOMAIN + seed_hex.lower() + ":" + label).encode("utf-8")).digest()
    return random.Random(int.from_bytes(h, "big"))


def rename_c(text: str, mapping: dict) -> str:
    for old, new in mapping.items():
        text = re.sub(r"\b" + re.escape(old) + r"\b", new, text)
    return text


def _instantiate(obj, pfx: str):
    if isinstance(obj, str):
        return obj.replace("{P}", pfx)
    if isinstance(obj, list):
        return [_instantiate(x, pfx) for x in obj]
    if isinstance(obj, dict):
        return {k: _instantiate(v, pfx) for k, v in obj.items()}
    return obj


def main_from_checks(checks) -> str:
    body = "\n".join("    " + c.replace("\n", "\n    ") for c in checks)
    return "int main(void) {\n" + body + "\n    return 0;\n}\n"


def c_harness(signature: str, checks, comment: str = "") -> str:
    return comment + signature + ";\n" + main_from_checks(checks)


def carr(values) -> str:
    return "{" + ",".join(str(v) for v in values) + "}"


def _bytes_cell(arr):
    a = list(arr)
    if not a:
        a = [0]
    return len(a), a


def stub_for(signature: str) -> str:
    ret = signature.split("(")[0].strip().split()[0]
    return signature + (" { return 0; }\n" if ret != "void" else " { }\n")


# --------------------------------------------------------------------------
# Python spec-oracles used ONLY to render the literal harness expectations.
# (They are a second, separate implementation from cc_graph_fresh_oracle.py.)
# --------------------------------------------------------------------------
def _adjm(n, edges, undirected=False, val=1):
    m = [0] * (n * n)
    for e in edges:
        u, v = e[0], e[1]
        w = e[2] if len(e) == 3 else val
        m[u * n + v] = w
        if undirected:
            m[v * n + u] = w
    return m


def _adju(n, edges, loops=()):
    m = _adjm(n, edges, True)
    for u in loops:
        m[u * n + u] = 1
    return m


def _bfs(m, n, src):
    d = [-1] * n
    d[src] = 0
    q = [src]
    h = 0
    while h < len(q):
        u = q[h]
        h += 1
        for v in range(n):
            if m[u * n + v] and d[v] < 0:
                d[v] = d[u] + 1
                q.append(v)
    return d


def _v_layer(m, n, src, k, at_most):
    if k < 0:
        return 0
    d = _bfs(m, n, src)
    if at_most:
        return sum(1 for x in d if 0 <= x <= k)
    return sum(1 for x in d if x == k)


def _v_sdist(m, n, src, dst, vertices):
    d = _bfs(m, n, src)[dst]
    if vertices:
        return d + 1 if d >= 0 else 0
    return d


def _v_zdeg(m, n, indeg):
    if indeg:
        return sum(1 for v in range(n) if all(m[u * n + v] == 0 for u in range(n)))
    return sum(1 for u in range(n) if all(m[u * n + v] == 0 for v in range(n)))


def _v_bipart(m, n):
    color = [-1] * n
    for s in range(n):
        if color[s] >= 0:
            continue
        color[s] = 0
        st = [s]
        while st:
            u = st.pop()
            for v in range(n):
                if not m[u * n + v]:
                    continue
                if u == v:
                    return 0
                if color[v] < 0:
                    color[v] = color[u] ^ 1
                    st.append(v)
                elif color[v] == color[u]:
                    return 0
    return 1


def _v_forest(m, n):
    par = list(range(n))

    def find(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x

    for u in range(n):
        for v in range(u, n):
            if not m[u * n + v]:
                continue
            if u == v:
                return 0
            a, b = find(u), find(v)
            if a == b:
                return 0
            par[a] = b
    return 1


def _v_extdeg(m, n, minimum):
    if n == 0:
        return 0
    deg = [sum(1 for v in range(n) if m[u * n + v]) for u in range(n)]
    return min(deg) if minimum else max(deg)


def _v_ecount(m, n, upper):
    if upper:
        return sum(1 for u in range(n) for v in range(u + 1, n) if m[u * n + v])
    return sum(1 for x in m[: n * n] if x)


def _v_gdist(flat, rows, cols, r0, c0, r1, c1, diag):
    if rows <= 0 or cols <= 0:
        return -1
    if not (0 <= r0 < rows and 0 <= c0 < cols and 0 <= r1 < rows and 0 <= c1 < cols):
        return -1
    if flat[r0 * cols + c0] == 0 or flat[r1 * cols + c1] == 0:
        return -1
    if (r0, c0) == (r1, c1):
        return 0
    d = [[-1] * cols for _ in range(rows)]
    d[r0][c0] = 0
    q = [(r0, c0)]
    h = 0
    nbr = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    if diag:
        nbr += [(-1, -1), (-1, 1), (1, -1), (1, 1)]
    while h < len(q):
        r, c = q[h]
        h += 1
        for dr, dc in nbr:
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols and d[nr][nc] < 0 and flat[nr * cols + nc]:
                d[nr][nc] = d[r][c] + 1
                q.append((nr, nc))
    return d[r1][c1]


def _v_gcomp(flat, rows, cols, diag):
    if rows <= 0 or cols <= 0:
        return 0
    seen = [False] * (rows * cols)
    nbr = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    if diag:
        nbr += [(-1, -1), (-1, 1), (1, -1), (1, 1)]
    comps = 0
    for s in range(rows * cols):
        if seen[s] or flat[s] == 0:
            continue
        comps += 1
        seen[s] = True
        st = [s]
        while st:
            p = st.pop()
            r, c = divmod(p, cols)
            for dr, dc in nbr:
                nr, nc = r + dr, c + dc
                if 0 <= nr < rows and 0 <= nc < cols:
                    np = nr * cols + nc
                    if flat[np] and not seen[np]:
                        seen[np] = True
                        st.append(np)
    return comps


def _v_cmax(m, n, ties):
    seen = [False] * n
    sizes = []
    for s in range(n):
        if seen[s]:
            continue
        seen[s] = True
        st = [s]
        sz = 0
        while st:
            u = st.pop()
            sz += 1
            for v in range(n):
                if m[u * n + v] and not seen[v]:
                    seen[v] = True
                    st.append(v)
        sizes.append(sz)
    if not sizes:
        return 0
    mx = max(sizes)
    if ties:
        return sum(1 for z in sizes if z == mx)
    return mx


def _v_rpairs(m, n, upper):
    total = 0
    for s in range(n):
        d = _bfs(m, n, s)
        if upper:
            total += sum(1 for v in range(s + 1, n) if d[v] >= 0)
        else:
            total += sum(1 for x in d if x >= 0)
    return total


# --------------------------------------------------------------------------
# TEN FRESH graph_bfs_c99 templates
# --------------------------------------------------------------------------
def _ck_layer(specs, fn, at_most):
    out = []
    for n, edges, src, k in specs:
        m = _adjm(n, edges)
        sz, arr = _bytes_cell(m)
        want = _v_layer(m, n, src, k, at_most) if n else 0
        out.append("{ uint8_t a[%d] = %s; if (%s(a, %d, %d, %d) != %d) return %d; }"
                   % (sz, carr(arr), fn, n, src, k, want, len(out) + 1))
    return out


def _ck_sdist(specs, fn, vertices):
    out = []
    for n, edges, src, dst in specs:
        m = _adjm(n, edges)
        sz, arr = _bytes_cell(m)
        want = _v_sdist(m, n, src, dst, vertices)
        out.append("{ uint8_t a[%d] = %s; if (%s(a, %d, %d, %d) != %d) return %d; }"
                   % (sz, carr(arr), fn, n, src, dst, want, len(out) + 1))
    return out


def _ck_zdeg(specs, fn, indeg):
    out = []
    for n, edges in specs:
        m = _adjm(n, edges)
        sz, arr = _bytes_cell(m)
        want = _v_zdeg(m, n, indeg)
        out.append("{ uint8_t a[%d] = %s; if (%s(a, %d) != %d) return %d; }"
                   % (sz, carr(arr), fn, n, want, len(out) + 1))
    return out


def _ck_und(specs, fn, mode):
    """mode: 'bip' | 'forest' | 'maxdeg' | 'mindeg' | 'cmax' | 'cties'."""
    out = []
    for spec in specs:
        n, edges = spec[0], spec[1]
        loops = spec[2] if len(spec) > 2 else ()
        m = _adju(n, edges, loops)
        sz, arr = _bytes_cell(m)
        if mode == "bip":
            want = _v_bipart(m, n)
        elif mode == "forest":
            want = _v_forest(m, n)
        elif mode == "maxdeg":
            want = _v_extdeg(m, n, False)
        elif mode == "mindeg":
            want = _v_extdeg(m, n, True)
        elif mode == "cmax":
            want = _v_cmax(m, n, False)
        elif mode == "cties":
            want = _v_cmax(m, n, True)
        else:
            raise ValueError(mode)
        out.append("{ uint8_t a[%d] = %s; if (%s(a, %d) != %d) return %d; }"
                   % (sz, carr(arr), fn, n, want, len(out) + 1))
    return out


def _ck_ecount(specs, fn, upper):
    out = []
    for n, edges in specs:
        m = _adjm(n, edges)
        sz, arr = _bytes_cell(m)
        want = _v_ecount(m, n, upper)
        out.append("{ uint8_t a[%d] = %s; if (%s(a, %d) != %d) return %d; }"
                   % (sz, carr(arr), fn, n, want, len(out) + 1))
    return out


def _ck_gpath(specs, fn, diag):
    out = []
    for rows, cols, flat, r0, c0, r1, c1 in specs:
        sz, arr = _bytes_cell(flat)
        want = _v_gdist(flat, rows, cols, r0, c0, r1, c1, diag)
        out.append("{ uint8_t g[%d] = %s; if (%s(g, %d, %d, %d, %d, %d, %d) != %d) return %d; }"
                   % (sz, carr(arr), fn, rows, cols, r0, c0, r1, c1, want, len(out) + 1))
    return out


def _ck_gcomp(specs, fn, diag):
    out = []
    for rows, cols, flat in specs:
        sz, arr = _bytes_cell(flat)
        want = _v_gcomp(flat, rows, cols, diag)
        out.append("{ uint8_t g[%d] = %s; if (%s(g, %d, %d) != %d) return %d; }"
                   % (sz, carr(arr), fn, rows, cols, want, len(out) + 1))
    return out


def _ck_rpairs(specs, fn, upper):
    out = []
    for n, edges in specs:
        m = _adjm(n, edges)
        sz, arr = _bytes_cell(m)
        want = _v_rpairs(m, n, upper)
        out.append("{ uint8_t a[%d] = %s; if (%s(a, %d) != %d) return %d; }"
                   % (sz, carr(arr), fn, n, want, len(out) + 1))
    return out


def _tpl_graph_fresh() -> list:
    T = []

    # =====================================================================
    # 1. layer_size : exactly k  ->  at most k
    # =====================================================================
    f, af = "bfs_layer_count", "count_vertices_at_layer"
    base_specs = [
        (1, [], 0, 0), (1, [], 0, 1),
        (3, [(0, 1), (1, 2)], 0, 0), (3, [(0, 1), (1, 2)], 0, 1),
        (3, [(0, 1), (1, 2)], 0, 2), (3, [(0, 1), (1, 2)], 0, 3),
        (3, [(0, 1), (1, 2), (2, 0)], 0, 1), (3, [(0, 1), (1, 2), (2, 0)], 0, 2),
        (4, [(0, 1), (0, 2), (0, 3)], 0, 1),
        (4, [(0, 1), (1, 2)], 3, 0), (4, [(0, 1), (1, 2)], 3, 1),
        (5, [(0, 1), (0, 2), (2, 3), (2, 4)], 0, 2),
        (4, [(0, 1), (1, 2)], 1, -1),
    ]
    cov_specs = [
        (32, [(i, i + 1) for i in range(31)], 0, 0),
        (32, [(i, i + 1) for i in range(31)], 0, 1),
        (32, [(i, i + 1) for i in range(31)], 0, 16),
        (32, [(i, i + 1) for i in range(31)], 0, 31),
        (32, [(i, i + 1) for i in range(31)], 0, 32),
        (32, [(i, (i + 1) % 32) for i in range(32)], 0, 31),
        (32, [], 5, 0), (32, [], 5, 1),
        (4, [(i, j) for i in range(4) for j in range(4) if i != j], 0, 1),
        (8, [(0, i) for i in range(1, 8)], 0, 1),
        (8, [(0, i) for i in range(1, 8)], 0, 2),
        (3, [(0, 1), (1, 2)], 2, 0),
    ]
    T.append({
        "id": "graph_fresh_layer_size", "family": "graph_bfs_c99", "kind": "c99",
        "oracle_kind": "layer_size",
        "base_fn": f, "inv_fn": af, "silent_fn": f, "silent_same_fn": True,
        "param_rename": {"adj": "mat", "n": "nv", "src": "start", "k": "layer"},
        "signature": "int " + "{P}" + f + "(const uint8_t *adj, int n, int src, int k)",
        "base_prompt": (
            "Write C99 `int " + "{P}" + f + "(const uint8_t *adj, int n, int src, int k)`. "
            "`adj` is a row-major `n x n` adjacency matrix (n <= 32, 0 <= src < n); a nonzero "
            "`adj[u*n + v]` is a directed edge u -> v. Using shortest-path distances from `src`, "
            "return the number of vertices whose distance is exactly `k`. Vertices that cannot be "
            "reached from `src` are never counted. For k == 0 the answer counts only `src` itself "
            "(distance 0). A negative k gives 0, and so does a k larger than any possible distance."
        ),
        "alt_prompt": (
            "Implement the C99 function `int " + "{P}" + af + "(const uint8_t *mat, int nv, int start, "
            "int layer)`. Here mat is a row-major nv x nv adjacency matrix (nv <= 32, 0 <= start < nv) "
            "and a nonzero mat[u*nv + v] denotes a directed edge u -> v. Look at shortest-path "
            "distances from start and return how many vertices sit at distance exactly layer from it. "
            "Unreachable vertices never count. For layer == 0 only start counts (distance 0); a "
            "negative layer or a layer above the largest possible distance returns 0."
        ),
        "ref": (
            "int $F(const uint8_t *adj, int n, int src, int k) {\n"
            "    if (k < 0) return 0;\n"
            "    int dist[32];\n"
            "    for (int i = 0; i < n; i++) dist[i] = -1;\n"
            "    int q[32], head = 0, tail = 0;\n"
            "    dist[src] = 0; q[tail++] = src;\n"
            "    while (head < tail) {\n"
            "        int u = q[head++];\n"
            "        for (int v = 0; v < n; v++)\n"
            "            if (adj[u * n + v] && dist[v] < 0) { dist[v] = dist[u] + 1; q[tail++] = v; }\n"
            "    }\n"
            "    int cnt = 0;\n"
            "    for (int i = 0; i < n; i++) if (dist[i] == k) cnt++;\n"
            "    return cnt;\n"
            "}\n"
        ).replace("$F", f),
        "base_checks": _ck_layer(base_specs, f, False),
        "cov_checks": _ck_layer(cov_specs, f, False),
        "silent_prompt": (
            "Write C99 `int " + "{P}" + f + "(const uint8_t *adj, int n, int src, int k)`. "
            "`adj` is a row-major `n x n` adjacency matrix (n <= 32, 0 <= src < n); a nonzero "
            "`adj[u*n + v]` is a directed edge u -> v. Using shortest-path distances from `src`, "
            "return the number of vertices whose distance is at most `k` (that is, vertices reachable "
            "from `src` in `k` or fewer edges, with `src` included). Unreachable vertices are never "
            "counted. A negative k gives 0."
        ),
        "silent_ref": (
            "int $F(const uint8_t *adj, int n, int src, int k) {\n"
            "    int dist[32];\n"
            "    for (int i = 0; i < n; i++) dist[i] = -1;\n"
            "    int q[32], head = 0, tail = 0;\n"
            "    dist[src] = 0; q[tail++] = src;\n"
            "    while (head < tail) {\n"
            "        int u = q[head++];\n"
            "        for (int v = 0; v < n; v++)\n"
            "            if (adj[u * n + v] && dist[v] < 0) { dist[v] = dist[u] + 1; q[tail++] = v; }\n"
            "    }\n"
            "    int cnt = 0;\n"
            "    for (int i = 0; i < n; i++) if (dist[i] >= 0 && dist[i] <= k) cnt++;\n"
            "    return cnt;\n"
            "}\n"
        ).replace("$F", f),
        "silent_checks": _ck_layer(base_specs, f, True) + _ck_layer(cov_specs[:4], f, True),
        "coverage_note": "32-node chain/cycle at k=0,1,16,31,32; 32 isolated vertices; complete digraph; 8-leaf star layers",
        "silent_note": "same symbol/signature: distance exactly k -> distance at most k",
    })

    # =====================================================================
    # 2. shortest_dist : edges (unreachable -1) -> vertices (unreachable 0)
    # =====================================================================
    f, af = "shortest_dist", "path_distance_vertices"
    base_specs = [
        (1, [], 0, 0), (1, [(0, 0)], 0, 0),
        (2, [(0, 1)], 0, 1), (2, [(0, 1)], 1, 0), (2, [(0, 1), (1, 0)], 1, 1),
        (3, [(0, 1), (1, 2)], 0, 0), (3, [(0, 1), (1, 2)], 0, 1), (3, [(0, 1), (1, 2)], 0, 2),
        (3, [(0, 1), (1, 2)], 1, 2), (3, [(0, 1), (1, 2)], 2, 0), (3, [(0, 1), (1, 2)], 2, 2),
        (3, [(0, 1), (1, 2), (2, 0)], 0, 2), (3, [(0, 1), (1, 2), (2, 0)], 2, 1),
        (3, [(0, 1), (0, 2), (1, 2)], 0, 2),
        (4, [(0, 1), (1, 3), (0, 2), (2, 3)], 0, 3),
        (4, [(0, 1), (2, 3)], 0, 3), (4, [(0, 1), (2, 3)], 1, 2),
    ]
    cov_specs = [
        (32, [(i, i + 1) for i in range(31)], 0, 31),
        (32, [(i, i + 1) for i in range(31)], 31, 0),
        (32, [(i, i + 1) for i in range(31)], 17, 17),
        (32, [(i, (i + 1) % 32) for i in range(32)], 0, 31),
        (32, [(i, (i + 1) % 32) for i in range(32)], 31, 0),
        (32, [], 0, 1),
        (4, [(i, j) for i in range(4) for j in range(4) if i != j], 0, 3),
        (8, [(0, i) for i in range(1, 8)], 0, 7),
        (8, [(0, i) for i in range(1, 8)], 7, 0),
    ]
    T.append({
        "id": "graph_fresh_shortest_dist", "family": "graph_bfs_c99", "kind": "c99",
        "oracle_kind": "shortest_dist",
        "base_fn": f, "inv_fn": af, "silent_fn": f, "silent_same_fn": True,
        "param_rename": {"adj": "mat", "n": "nv", "src": "start", "dst": "goal"},
        "signature": "int " + "{P}" + f + "(const uint8_t *adj, int n, int src, int dst)",
        "base_prompt": (
            "Write C99 `int " + "{P}" + f + "(const uint8_t *adj, int n, int src, int dst)` where "
            "`adj` is a row-major `n x n` adjacency matrix (n <= 32; 0 <= src, dst < n) and its nonzero "
            "entry `adj[u*n + v]` is a directed edge u -> v. Return the number of edges on a shortest "
            "directed path from `src` to `dst`, or -1 when `dst` is not reachable from `src`. A path "
            "from a vertex to itself has length 0."
        ),
        "alt_prompt": (
            "Implement the C99 function `int " + "{P}" + af + "(const uint8_t *mat, int nv, int start, "
            "int goal)`. mat is a row-major nv x nv adjacency matrix (nv <= 32; 0 <= start, goal < nv); "
            "a nonzero mat[u*nv + v] means a directed edge u -> v. Return how many edges a shortest "
            "directed path from start to goal uses, or -1 if goal cannot be reached from start. A "
            "zero-edge path from a vertex to itself has length 0."
        ),
        "ref": (
            "int $F(const uint8_t *adj, int n, int src, int dst) {\n"
            "    int dist[32];\n"
            "    for (int i = 0; i < n; i++) dist[i] = -1;\n"
            "    int q[32], head = 0, tail = 0;\n"
            "    dist[src] = 0; q[tail++] = src;\n"
            "    while (head < tail) {\n"
            "        int u = q[head++];\n"
            "        for (int v = 0; v < n; v++)\n"
            "            if (adj[u * n + v] && dist[v] < 0) { dist[v] = dist[u] + 1; q[tail++] = v; }\n"
            "    }\n"
            "    return dist[dst];\n"
            "}\n"
        ).replace("$F", f),
        "base_checks": _ck_sdist(base_specs, f, False),
        "cov_checks": _ck_sdist(cov_specs, f, False),
        "silent_prompt": (
            "Write C99 `int " + "{P}" + f + "(const uint8_t *adj, int n, int src, int dst)` where "
            "`adj` is a row-major `n x n` adjacency matrix (n <= 32; 0 <= src, dst < n) and its nonzero "
            "entry `adj[u*n + v]` is a directed edge u -> v. Return the number of vertices on a "
            "shortest directed path from `src` to `dst` (a path of d edges contains d+1 vertices), or "
            "0 when `dst` is not reachable from `src`. A path from a vertex to itself contains one "
            "vertex: the vertex itself."
        ),
        "silent_ref": (
            "int $F(const uint8_t *adj, int n, int src, int dst) {\n"
            "    int dist[32];\n"
            "    for (int i = 0; i < n; i++) dist[i] = -1;\n"
            "    int q[32], head = 0, tail = 0;\n"
            "    dist[src] = 0; q[tail++] = src;\n"
            "    while (head < tail) {\n"
            "        int u = q[head++];\n"
            "        for (int v = 0; v < n; v++)\n"
            "            if (adj[u * n + v] && dist[v] < 0) { dist[v] = dist[u] + 1; q[tail++] = v; }\n"
            "    }\n"
            "    if (dist[dst] < 0) return 0;\n"
            "    return dist[dst] + 1;\n"
            "}\n"
        ).replace("$F", f),
        "silent_checks": _ck_sdist(base_specs, f, True) + _ck_sdist(cov_specs[:5], f, True),
        "coverage_note": "32-node chain and cycle both directions, 32 isolated vertices, complete 4-graph, 8-leaf star endpoints",
        "silent_note": "same symbol/signature: number of edges on a shortest path, -1 unreachable -> number of vertices, 0 unreachable",
    })

    # =====================================================================
    # 3. zero_degree_count : out-degree 0  ->  in-degree 0
    # =====================================================================
    f, af = "zero_outdegree_count", "sinks_vertex_count"
    base_specs = [
        (0, []), (1, []), (1, [(0, 0)]), (2, []),
        (2, [(0, 1)]), (2, [(1, 0)]), (2, [(0, 1), (1, 0)]), (2, [(0, 0), (1, 1)]),
        (3, [(0, 1), (1, 2)]), (3, [(0, 1), (1, 2), (2, 0)]),
        (3, [(0, 1), (0, 2)]), (3, [(0, 1), (2, 1)]),
        (3, [(1, 1)]), (4, [(0, 1), (1, 2), (2, 3), (3, 0)]),
        (4, [(0, 1), (1, 2), (2, 3)]),
        (4, [(i, j) for i in range(4) for j in range(4) if i != j]),
    ]
    cov_specs = [
        (32, []), (32, [(i, i + 1) for i in range(31)]),
        (32, [(i, (i + 1) % 32) for i in range(32)]),
        (32, [(i, j) for i in range(32) for j in range(32) if i != j]),
        (32, [(i, i) for i in range(32)]),
        (32, [(0, i) for i in range(1, 32)]),
        (32, [(i, 0) for i in range(1, 32)]),
        (8, [(i, i + 1) for i in range(7)]),
        (8, [(i, i + 1) for i in range(0, 7, 2)]),
    ]
    T.append({
        "id": "graph_fresh_zero_degree", "family": "graph_bfs_c99", "kind": "c99",
        "oracle_kind": "zero_degree_count",
        "base_fn": f, "inv_fn": af, "silent_fn": f, "silent_same_fn": True,
        "param_rename": {"adj": "mat", "n": "nv"},
        "signature": "int " + "{P}" + f + "(const uint8_t *adj, int n)",
        "base_prompt": (
            "Write C99 `int " + "{P}" + f + "(const uint8_t *adj, int n)` for the directed graph on "
            "`n` vertices (n <= 32) given by the row-major `n x n` adjacency matrix `adj` (nonzero "
            "`adj[u*n + v]` means edge u -> v). Return how many vertices have no outgoing edge at all. "
            "A vertex with a self-loop is not counted, and isolated vertices are counted. `n == 0` "
            "returns 0."
        ),
        "alt_prompt": (
            "Implement the C99 function `int " + "{P}" + af + "(const uint8_t *mat, int nv)` for a "
            "directed graph on nv vertices (nv <= 32) described by the row-major nv x nv adjacency "
            "matrix mat (a nonzero mat[u*nv + v] is an edge u -> v). Return the number of vertices "
            "that have no outgoing edge at all; a self-loop disqualifies its vertex and isolated "
            "vertices do count. Return 0 when nv == 0."
        ),
        "ref": (
            "int $F(const uint8_t *adj, int n) {\n"
            "    int cnt = 0;\n"
            "    for (int u = 0; u < n; u++) {\n"
            "        int out = 0;\n"
            "        for (int v = 0; v < n; v++) if (adj[u * n + v]) out = 1;\n"
            "        if (!out) cnt++;\n"
            "    }\n"
            "    return cnt;\n"
            "}\n"
        ).replace("$F", f),
        "base_checks": _ck_zdeg(base_specs, f, False),
        "cov_checks": _ck_zdeg(cov_specs, f, False),
        "silent_prompt": (
            "Write C99 `int " + "{P}" + f + "(const uint8_t *adj, int n)` for the directed graph on "
            "`n` vertices (n <= 32) given by the row-major `n x n` adjacency matrix `adj` (nonzero "
            "`adj[u*n + v]` means edge u -> v). Return how many vertices have no incoming edge at all. "
            "A vertex with a self-loop has an incoming edge and is not counted; isolated vertices "
            "are counted. `n == 0` returns 0."
        ),
        "silent_ref": (
            "int $F(const uint8_t *adj, int n) {\n"
            "    int cnt = 0;\n"
            "    for (int u = 0; u < n; u++) {\n"
            "        int in = 0;\n"
            "        for (int v = 0; v < n; v++) if (adj[v * n + u]) in = 1;\n"
            "        if (!in) cnt++;\n"
            "    }\n"
            "    return cnt;\n"
            "}\n"
        ).replace("$F", f),
        "silent_checks": _ck_zdeg(base_specs, f, True) + _ck_zdeg(cov_specs[:5], f, True),
        "coverage_note": "32-node empty/path/cycle/complete/loop graphs, out-star and in-star, 8-node sparse path",
        "silent_note": "same symbol/signature: count vertices with out-degree 0 -> count vertices with in-degree 0",
    })

    # =====================================================================
    # 4. bipartite_or_forest : bipartite -> acyclic (forest)
    # =====================================================================
    f, af = "is_bipartite_undirected", "two_colourable_check"
    base_specs = [
        (0, []), (1, []), (1, [], (0,)), (1, [(0, 0)]),
        (2, []), (2, [(0, 1)]), (2, [], (0, 1)),
        (3, [(0, 1), (1, 2)]), (3, [(0, 1), (1, 2), (2, 0)]),
        (4, [(0, 1), (1, 2), (2, 3), (3, 0)]),
        (4, [(0, 1), (1, 2), (2, 0), (2, 3)]),
        (4, [(i, j) for i in range(4) for j in range(i + 1, 4)]),
        (5, [(0, 1), (0, 2), (0, 3), (0, 4)]),
        (5, [(i, j) for i in range(2) for j in range(2, 5)]),
        (4, [(0, 1), (2, 3)]),
        (4, [(0, 1)], (2,)),
        (4, [(0, 1), (1, 2), (2, 3), (3, 0)], (1,)),
        (5, [(i, (i + 1) % 5) for i in range(5)]),
    ]
    cov_specs = [
        (32, []), (32, [(i, i + 1) for i in range(31)]),
        (32, [(i, (i + 1) % 32) for i in range(32)]),
        (32, [(0, i) for i in range(1, 32)]),
        (32, [(i, j) for i in range(32) for j in range(i + 1, 32)]),
        (32, [(i, i) for i in range(32)]),
        (32, [(i, i + 1) for i in range(31)], (0,)),
        (8, [(i, i + 1) for i in range(7)], (3,)),
    ]
    T.append({
        "id": "graph_fresh_bipartite_forest", "family": "graph_bfs_c99", "kind": "c99",
        "oracle_kind": "bipartite_or_forest",
        "base_fn": f, "inv_fn": af, "silent_fn": f, "silent_same_fn": True,
        "param_rename": {"adj": "mat", "n": "nv"},
        "signature": "int " + "{P}" + f + "(const uint8_t *adj, int n)",
        "base_prompt": (
            "Write C99 `int " + "{P}" + f + "(const uint8_t *adj, int n)`. The undirected graph on "
            "`n` vertices (n <= 32) is given by a symmetric row-major `n x n` adjacency matrix `adj`, "
            "where any nonzero entry means an edge. Return 1 when the graph is bipartite (its "
            "vertices can be split into two parts so every edge joins different parts) and 0 "
            "otherwise. An empty graph (n == 0) is bipartite and returns 1. A self-loop makes the "
            "graph non-bipartite."
        ),
        "alt_prompt": (
            "Implement the C99 function `int " + "{P}" + af + "(const uint8_t *mat, int nv)`. An "
            "undirected graph on nv vertices (nv <= 32) is described by the symmetric row-major "
            "nv x nv adjacency matrix mat (any nonzero entry is an edge). Return 1 if the graph is "
            "bipartite, that is, if its vertices can be partitioned into two sets such that every "
            "edge joins a vertex from one set to a vertex of the other; otherwise return 0. An "
            "empty graph returns 1. A self-loop is an odd cycle, so the answer is 0."
        ),
        "ref": (
            "int $F(const uint8_t *adj, int n) {\n"
            "    int color[32];\n"
            "    for (int i = 0; i < n; i++) color[i] = -1;\n"
            "    for (int s = 0; s < n; s++) {\n"
            "        if (color[s] >= 0) continue;\n"
            "        int q[32], head = 0, tail = 0;\n"
            "        color[s] = 0; q[tail++] = s;\n"
            "        while (head < tail) {\n"
            "            int u = q[head++];\n"
            "            for (int v = 0; v < n; v++) {\n"
            "                if (!adj[u * n + v]) continue;\n"
            "                if (u == v) return 0;\n"
            "                if (color[v] < 0) { color[v] = color[u] ^ 1; q[tail++] = v; }\n"
            "                else if (color[v] == color[u]) return 0;\n"
            "            }\n"
            "        }\n"
            "    }\n"
            "    return 1;\n"
            "}\n"
        ).replace("$F", f),
        "base_checks": _ck_und(base_specs, f, "bip"),
        "cov_checks": _ck_und(cov_specs, f, "bip"),
        "silent_prompt": (
            "Write C99 `int " + "{P}" + f + "(const uint8_t *adj, int n)`. The undirected graph on "
            "`n` vertices (n <= 32) is given by a symmetric row-major `n x n` adjacency matrix `adj`, "
            "where any nonzero entry means an edge. Return 1 when the graph is acyclic, i.e. it "
            "contains no cycle (a forest), and 0 otherwise. An empty graph (n == 0) is acyclic and "
            "returns 1. A self-loop is a cycle, so it makes the answer 0."
        ),
        "silent_ref": (
            "int $F(const uint8_t *adj, int n) {\n"
            "    int par[32];\n"
            "    for (int i = 0; i < n; i++) par[i] = i;\n"
            "    for (int u = 0; u < n; u++) {\n"
            "        for (int v = u; v < n; v++) {\n"
            "            if (!adj[u * n + v]) continue;\n"
            "            if (u == v) return 0;\n"
            "            int a = u, b = v;\n"
            "            while (par[a] != a) a = par[a];\n"
            "            while (par[b] != b) b = par[b];\n"
            "            if (a == b) return 0;\n"
            "            par[a] = b;\n"
            "        }\n"
            "    }\n"
            "    return 1;\n"
            "}\n"
        ).replace("$F", f),
        "silent_checks": _ck_und(base_specs, f, "forest") + _ck_und(cov_specs[:5], f, "forest"),
        "coverage_note": "32-node empty/path/cycle/star/K32/loops, 8-node path with a loop",
        "silent_note": "same symbol/signature: 1 iff bipartite -> 1 iff acyclic (forest), n==0 stays 1",
    })

    # =====================================================================
    # 5. extreme_degree : max undirected degree -> min degree
    # =====================================================================
    f, af = "max_undirected_degree", "largest_vertex_degree"
    base_specs = [
        (0, []), (1, []), (1, [], (0,)), (2, []), (2, [(0, 1)]),
        (3, [(0, 1), (1, 2)]), (3, [(0, 1), (1, 2), (2, 0)]),
        (4, [(0, 1), (1, 2), (2, 3)]), (4, [(0, 1), (0, 2), (0, 3)]),
        (4, [(i, j) for i in range(4) for j in range(i + 1, 4)]),
        (4, [(0, 1)], (0, 1)), (5, [(i, (i + 1) % 5) for i in range(5)]),
        (4, [(0, 1)]),
        (6, [(0, 1), (2, 3)]), (6, [(0, 1), (0, 2), (0, 3), (0, 4), (0, 5)]),
    ]
    cov_specs = [
        (32, []), (32, [(i, i + 1) for i in range(31)]),
        (32, [(i, (i + 1) % 32) for i in range(32)]),
        (32, [(0, i) for i in range(1, 32)]),
        (32, [(i, j) for i in range(32) for j in range(i + 1, 32)]),
        (32, [(i, i) for i in range(32)]),
        (32, [(i, i + 1) for i in range(0, 31, 2)]),
        (8, [(0, 1), (1, 2)], (4,)),
    ]
    T.append({
        "id": "graph_fresh_extreme_degree", "family": "graph_bfs_c99", "kind": "c99",
        "oracle_kind": "extreme_degree",
        "base_fn": f, "inv_fn": af, "silent_fn": f, "silent_same_fn": True,
        "param_rename": {"adj": "mat", "n": "nv"},
        "signature": "int " + "{P}" + f + "(const uint8_t *adj, int n)",
        "base_prompt": (
            "Write C99 `int " + "{P}" + f + "(const uint8_t *adj, int n)`. The undirected graph on "
            "`n` vertices (n <= 32) is given by the symmetric row-major `n x n` adjacency matrix "
            "`adj` (any nonzero entry is an edge). The degree of a vertex u is the number of "
            "vertices v in [0, n) with `adj[u*n + v] != 0` (so a self-loop adds 1 to u's degree). "
            "Return the largest degree among all vertices, or 0 when n == 0."
        ),
        "alt_prompt": (
            "Implement the C99 function `int " + "{P}" + af + "(const uint8_t *mat, int nv)`. An "
            "undirected graph on nv vertices (nv <= 32) is described by the symmetric row-major "
            "nv x nv adjacency matrix mat (any nonzero entry is an edge). Define a vertex u's degree "
            "as the count of v in [0, nv) for which mat[u*nv + v] != 0; a self-loop therefore adds "
            "one to u's degree. Return the maximum degree over all vertices; return 0 if nv == 0."
        ),
        "ref": (
            "int $F(const uint8_t *adj, int n) {\n"
            "    if (n == 0) return 0;\n"
            "    int best = 0;\n"
            "    for (int u = 0; u < n; u++) {\n"
            "        int d = 0;\n"
            "        for (int v = 0; v < n; v++) if (adj[u * n + v]) d++;\n"
            "        if (d > best) best = d;\n"
            "    }\n"
            "    return best;\n"
            "}\n"
        ).replace("$F", f),
        "base_checks": _ck_und(base_specs, f, "maxdeg"),
        "cov_checks": _ck_und(cov_specs, f, "maxdeg"),
        "silent_prompt": (
            "Write C99 `int " + "{P}" + f + "(const uint8_t *adj, int n)`. The undirected graph on "
            "`n` vertices (n <= 32) is given by the symmetric row-major `n x n` adjacency matrix "
            "`adj` (any nonzero entry is an edge). The degree of a vertex u is the number of "
            "vertices v in [0, n) with `adj[u*n + v] != 0` (so a self-loop adds 1 to u's degree). "
            "Return the smallest degree among all vertices, or 0 when n == 0."
        ),
        "silent_ref": (
            "int $F(const uint8_t *adj, int n) {\n"
            "    if (n == 0) return 0;\n"
            "    int best = n;\n"
            "    for (int u = 0; u < n; u++) {\n"
            "        int d = 0;\n"
            "        for (int v = 0; v < n; v++) if (adj[u * n + v]) d++;\n"
            "        if (d < best) best = d;\n"
            "    }\n"
            "    return best;\n"
            "}\n"
        ).replace("$F", f),
        "silent_checks": _ck_und(base_specs, f, "mindeg") + _ck_und(cov_specs[:5], f, "mindeg"),
        "coverage_note": "32-node empty/path/cycle/star/K32/loops/matching and an 8-node graph with an isolated vertex",
        "silent_note": "same symbol/signature: maximum undirected degree -> minimum undirected degree",
    })

    # =====================================================================
    # 6. edge_count_upper : all directed edges -> only u < v entries
    # =====================================================================
    f, af = "count_directed_edges", "number_of_directed_arcs"
    base_specs = [
        (0, []), (1, []), (1, [(0, 0)]), (2, []), (2, [(0, 1)]), (2, [(1, 0)]),
        (2, [(0, 1), (1, 0)]), (2, [(0, 0), (1, 1)]),
        (3, [(0, 1), (1, 2), (2, 0)]), (3, [(0, 1), (1, 2)]),
        (3, [(0, 1), (0, 2), (1, 2)]),
        (3, [(0, 1, 255), (1, 2, 2), (2, 1, 2)]),
        (4, [(i, j) for i in range(4) for j in range(4) if i != j]),
        (4, [(i, j) for i in range(4) for j in range(i + 1, 4)]),
        (4, [(0, 1), (2, 3)]), (4, [(i, i) for i in range(4)]),
    ]
    cov_specs = [
        (32, []), (32, [(i, i + 1) for i in range(31)]),
        (32, [(i, (i + 1) % 32) for i in range(32)]),
        (32, [(i, j) for i in range(32) for j in range(32) if i != j]),
        (32, [(i, j) for i in range(32) for j in range(i + 1, 32)]),
        (32, [(i, i) for i in range(32)]),
        (8, [(i, j) for i in range(8) for j in range(8) if i < j and (i + j) % 3 == 0]),
    ]
    T.append({
        "id": "graph_fresh_edge_count", "family": "graph_bfs_c99", "kind": "c99",
        "oracle_kind": "edge_count_upper",
        "base_fn": f, "inv_fn": af, "silent_fn": f, "silent_same_fn": True,
        "param_rename": {"adj": "mat", "n": "nv"},
        "signature": "int " + "{P}" + f + "(const uint8_t *adj, int n)",
        "base_prompt": (
            "Write C99 `int " + "{P}" + f + "(const uint8_t *adj, int n)` where `adj` is a row-major "
            "`n x n` adjacency matrix (n <= 32). A nonzero `adj[u*n + v]` is a directed edge "
            "u -> v. Return the number of directed edges, counting every nonzero matrix entry once "
            "(a self-loop is one edge). `n == 0` returns 0."
        ),
        "alt_prompt": (
            "Implement the C99 function `int " + "{P}" + af + "(const uint8_t *mat, int nv)`. mat is "
            "a row-major nv x nv adjacency matrix (nv <= 32) in which a nonzero mat[u*nv + v] is a "
            "directed edge u -> v. Return how many directed edges exist: count each nonzero matrix "
            "entry once (one self-loop counts as one edge). An empty matrix (nv == 0) gives 0."
        ),
        "ref": (
            "int $F(const uint8_t *adj, int n) {\n"
            "    int cnt = 0;\n"
            "    for (int i = 0; i < n * n; i++) if (adj[i]) cnt++;\n"
            "    return cnt;\n"
            "}\n"
        ).replace("$F", f),
        "base_checks": _ck_ecount(base_specs, f, False),
        "cov_checks": _ck_ecount(cov_specs, f, False),
        "silent_prompt": (
            "Write C99 `int " + "{P}" + f + "(const uint8_t *adj, int n)` where `adj` is a row-major "
            "`n x n` adjacency matrix (n <= 32). A nonzero `adj[u*n + v]` is a directed edge "
            "u -> v. Return the number of directed edges u -> v with u < v: count only the nonzero "
            "entries `adj[u*n + v]` whose row index is smaller than their column index. `n == 0` "
            "returns 0."
        ),
        "silent_ref": (
            "int $F(const uint8_t *adj, int n) {\n"
            "    int cnt = 0;\n"
            "    for (int u = 0; u < n; u++)\n"
            "        for (int v = u + 1; v < n; v++) if (adj[u * n + v]) cnt++;\n"
            "    return cnt;\n"
            "}\n"
        ).replace("$F", f),
        "silent_checks": _ck_ecount(base_specs, f, True) + _ck_ecount(cov_specs[:5], f, True),
        "coverage_note": "32-node empty/path/cycle/complete digraph/upper triangle/loops and a sparse 8-node pattern",
        "silent_note": "same symbol/signature: count all directed edges -> count only entries with u < v",
    })

    # =====================================================================
    # 7. grid_path : 4-connected shortest path -> 8-connected
    # =====================================================================
    f, af = "grid_path_len", "grid_shortest_steps"
    base_specs = [
        (0, 0, [], 0, 0, 0, 0),
        (0, 3, [], 0, 0, 0, 0),
        (3, 0, [], 0, 0, 0, 0),
        (1, 1, [1], 0, 0, 0, 0),
        (1, 1, [0], 0, 0, 0, 0),
        (1, 3, [1, 1, 1], 0, 0, 0, 2),
        (1, 3, [1, 1, 1], 0, 2, 0, 0),
        (1, 3, [1, 0, 1], 0, 0, 0, 2),
        (2, 2, [1, 1, 1, 1], 0, 0, 1, 1),
        (2, 2, [1, 0, 0, 1], 0, 0, 1, 1),
        (3, 3, [1, 1, 0, 1, 1, 0, 0, 1, 0], 0, 0, 2, 1),
        (3, 3, [1] * 9, 0, 0, 2, 2),
        (3, 3, [1] * 9, 1, 1, 1, 1),
        (3, 3, [0] * 9, 0, 0, 2, 2),
        (3, 3, [1] * 9, -1, 0, 2, 2),
        (3, 3, [1] * 9, 0, 0, 3, 0),
        (3, 3, [255 if (r + c) % 2 == 0 else 0 for r in range(3) for c in range(3)],
         0, 0, 2, 2),
    ]
    cov_specs = [
        (32, 32, [1] * (32 * 32), 0, 0, 31, 31),
        (32, 32, [1] * (32 * 32), 31, 0, 0, 31),
        (32, 32, [255 if (r + c) % 2 == 0 else 0 for r in range(32) for c in range(32)],
         0, 0, 31, 31),
        (32, 32, [0] * (32 * 32), 0, 0, 31, 31),
        (5, 5, [1] * 25, 0, 0, 4, 4),
        (1, 5, [1] * 5, 0, 4, 0, 0),
        (5, 1, [1] * 5, 4, 0, 0, 0),
        (4, 4, [1, 1, 0, 1, 1, 1, 1, 0, 1, 0, 0, 1, 0, 1, 0, 1], 0, 0, 3, 3),
    ]
    T.append({
        "id": "graph_fresh_grid_path", "family": "graph_bfs_c99", "kind": "c99",
        "oracle_kind": "grid_path",
        "base_fn": f, "inv_fn": af, "silent_fn": f, "silent_same_fn": True,
        "param_rename": {"grid": "cells", "rows": "nrows", "cols": "ncols",
                         "r0": "sr", "c0": "sc", "r1": "tr", "c1": "tc"},
        "signature": "int " + "{P}" + f + "(const uint8_t *grid, int rows, int cols, int r0, int c0, int r1, int c1)",
        "base_prompt": (
            "Write C99 `int " + "{P}" + f + "(const uint8_t *grid, int rows, int cols, int r0, int c0, "
            "int r1, int c1)`. `grid` is a row-major `rows x cols` byte map (rows * cols <= 1024): 0 "
            "is blocked and any nonzero value is an open cell. Starting at (r0, c0), move only to "
            "the four orthogonal neighbours (up, down, left, right) through open cells. Return the "
            "number of steps in a shortest such path to (r1, c1); return -1 when either endpoint is "
            "out of bounds or blocked, or when no path exists. If the two endpoints are the same "
            "open cell the answer is 0. Different nonzero values are all open and mutually "
            "traversable."
        ),
        "alt_prompt": (
            "Implement the C99 function `int " + "{P}" + af + "(const uint8_t *cells, int nrows, int "
            "ncols, int sr, int sc, int tr, int tc)`. cells is a row-major nrows x ncols byte map "
            "(nrows * ncols <= 1024): zero is blocked, any nonzero byte is open. From (sr, sc) you "
            "may step to the four orthogonal neighbours (up, down, left, right) through open cells. "
            "Return the length in steps of a shortest path to (tr, tc); return -1 if an endpoint is "
            "out of bounds or blocked, or if no path exists. If both endpoints are the same open "
            "cell, return 0. All nonzero values are open and mutually traversable."
        ),
        "ref": (
            "int $F(const uint8_t *grid, int rows, int cols, int r0, int c0, int r1, int c1) {\n"
            "    if (rows <= 0 || cols <= 0) return -1;\n"
            "    if (r0 < 0 || r0 >= rows || c0 < 0 || c0 >= cols) return -1;\n"
            "    if (r1 < 0 || r1 >= rows || c1 < 0 || c1 >= cols) return -1;\n"
            "    if (grid[r0 * cols + c0] == 0 || grid[r1 * cols + c1] == 0) return -1;\n"
            "    int dist[1024];\n"
            "    for (int i = 0; i < rows * cols; i++) dist[i] = -1;\n"
            "    int q[1024], head = 0, tail = 0;\n"
            "    int dr[4] = {-1, 1, 0, 0}, dc[4] = {0, 0, -1, 1};\n"
            "    dist[r0 * cols + c0] = 0; q[tail++] = r0 * cols + c0;\n"
            "    while (head < tail) {\n"
            "        int p = q[head++];\n"
            "        if (p == r1 * cols + c1) return dist[p];\n"
            "        int r = p / cols, c = p % cols;\n"
            "        for (int k = 0; k < 4; k++) {\n"
            "            int nr = r + dr[k], nc = c + dc[k];\n"
            "            if (nr < 0 || nr >= rows || nc < 0 || nc >= cols) continue;\n"
            "            int np = nr * cols + nc;\n"
            "            if (grid[np] != 0 && dist[np] < 0) { dist[np] = dist[p] + 1; q[tail++] = np; }\n"
            "        }\n"
            "    }\n"
            "    return -1;\n"
            "}\n"
        ).replace("$F", f),
        "base_checks": _ck_gpath(base_specs, f, False),
        "cov_checks": _ck_gpath(cov_specs, f, False),
        "silent_prompt": (
            "Write C99 `int " + "{P}" + f + "(const uint8_t *grid, int rows, int cols, int r0, int c0, "
            "int r1, int c1)`. `grid` is a row-major `rows x cols` byte map (rows * cols <= 1024): 0 "
            "is blocked and any nonzero value is an open cell. Starting at (r0, c0), move to any of "
            "the eight neighbours (orthogonal and diagonal) through open cells. Return the number of "
            "steps in a shortest such path to (r1, c1); return -1 when either endpoint is out of "
            "bounds or blocked, or when no path exists. If the two endpoints are the same open cell "
            "the answer is 0. Different nonzero values are all open and mutually traversable."
        ),
        "silent_ref": (
            "int $F(const uint8_t *grid, int rows, int cols, int r0, int c0, int r1, int c1) {\n"
            "    if (rows <= 0 || cols <= 0) return -1;\n"
            "    if (r0 < 0 || r0 >= rows || c0 < 0 || c0 >= cols) return -1;\n"
            "    if (r1 < 0 || r1 >= rows || c1 < 0 || c1 >= cols) return -1;\n"
            "    if (grid[r0 * cols + c0] == 0 || grid[r1 * cols + c1] == 0) return -1;\n"
            "    int dist[1024];\n"
            "    for (int i = 0; i < rows * cols; i++) dist[i] = -1;\n"
            "    int q[1024], head = 0, tail = 0;\n"
            "    int dr[8] = {-1, -1, -1, 0, 0, 1, 1, 1};\n"
            "    int dc[8] = {-1, 0, 1, -1, 1, -1, 0, 1};\n"
            "    dist[r0 * cols + c0] = 0; q[tail++] = r0 * cols + c0;\n"
            "    while (head < tail) {\n"
            "        int p = q[head++];\n"
            "        if (p == r1 * cols + c1) return dist[p];\n"
            "        int r = p / cols, c = p % cols;\n"
            "        for (int k = 0; k < 8; k++) {\n"
            "            int nr = r + dr[k], nc = c + dc[k];\n"
            "            if (nr < 0 || nr >= rows || nc < 0 || nc >= cols) continue;\n"
            "            int np = nr * cols + nc;\n"
            "            if (grid[np] != 0 && dist[np] < 0) { dist[np] = dist[p] + 1; q[tail++] = np; }\n"
            "        }\n"
            "    }\n"
            "    return -1;\n"
            "}\n"
        ).replace("$F", f),
        "silent_checks": _ck_gpath(base_specs, f, True) + _ck_gpath(cov_specs[:3], f, True),
        "coverage_note": "32x32 all-open both directions and checkerboard, 32x32 all blocked, 5x5, 1x5, 5x1, a 4x4 mixed map",
        "silent_note": "same symbol/signature: orthogonal-only shortest path steps -> eight-neighbour (diagonal) steps",
    })

    # =====================================================================
    # 8. grid_components : 4-connected regions -> 8-connected regions
    # =====================================================================
    f, af = "count_open_regions", "open_region_count"
    base_specs = [
        (0, 0, []), (0, 3, []), (3, 0, []),
        (1, 1, [0]), (1, 1, [1]), (1, 1, [255]),
        (1, 3, [1, 0, 1]), (1, 3, [1, 1, 1]),
        (2, 2, [1, 0, 0, 1]), (2, 2, [1, 1, 1, 1]),
        (3, 3, [255 if (r + c) % 2 == 0 else 0 for r in range(3) for c in range(3)]),
        (3, 3, [1, 1, 0, 1, 1, 0, 0, 1, 0]),
        (3, 3, [0] * 9), (3, 3, [1] * 9),
        (5, 5, [1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 0, 1]),
    ]
    cov_specs = [
        (32, 32, [1] * (32 * 32)),
        (32, 32, [255 if (r + c) % 2 == 0 else 0 for r in range(32) for c in range(32)]),
        (32, 32, [0] * (32 * 32)),
        (8, 8, [1 if (r * 8 + c) % 5 else 0 for r in range(8) for c in range(8)]),
        (1, 32, [1] * 32),
        (32, 1, [1] * 32),
    ]
    T.append({
        "id": "graph_fresh_grid_components", "family": "graph_bfs_c99", "kind": "c99",
        "oracle_kind": "grid_components",
        "base_fn": f, "inv_fn": af, "silent_fn": f, "silent_same_fn": True,
        "param_rename": {"grid": "cells", "rows": "nrows", "cols": "ncols"},
        "signature": "int " + "{P}" + f + "(const uint8_t *grid, int rows, int cols)",
        "base_prompt": (
            "Write C99 `int " + "{P}" + f + "(const uint8_t *grid, int rows, int cols)`. `grid` is a "
            "row-major `rows x cols` byte map (rows * cols <= 1024): 0 is blocked and any nonzero "
            "value is an open cell. Two open cells belong to the same region when one can reach the "
            "other by steps to the four orthogonal neighbours through open cells (up, down, left, "
            "right). Return the number of such regions; a grid with no open cells (including "
            "rows == 0 or cols == 0) answers 0. All nonzero byte values are open and belong to the "
            "same class."
        ),
        "alt_prompt": (
            "Implement the C99 function `int " + "{P}" + af + "(const uint8_t *cells, int nrows, int "
            "ncols)`. cells is a row-major nrows x ncols byte map (nrows * ncols <= 1024): zero is "
            "blocked and every nonzero byte is an open cell. Open cells that can reach each other "
            "by orthogonal steps (up, down, left, right) through open cells form one region. Return "
            "the number of regions; a grid without open cells (also when nrows == 0 or ncols == 0) "
            "gives 0. All nonzero values are open and belong to the same class."
        ),
        "ref": (
            "int $F(const uint8_t *grid, int rows, int cols) {\n"
            "    if (rows <= 0 || cols <= 0) return 0;\n"
            "    uint8_t seen[1024] = {0};\n"
            "    int comps = 0;\n"
            "    int dr[4] = {-1, 1, 0, 0}, dc[4] = {0, 0, -1, 1};\n"
            "    for (int s = 0; s < rows * cols; s++) {\n"
            "        if (grid[s] == 0 || seen[s]) continue;\n"
            "        comps++;\n"
            "        int st[1024], top = 0; st[top++] = s; seen[s] = 1;\n"
            "        while (top) {\n"
            "            int p = st[--top]; int r = p / cols, c = p % cols;\n"
            "            for (int k = 0; k < 4; k++) {\n"
            "                int nr = r + dr[k], nc = c + dc[k];\n"
            "                if (nr < 0 || nr >= rows || nc < 0 || nc >= cols) continue;\n"
            "                int np = nr * cols + nc;\n"
            "                if (grid[np] != 0 && !seen[np]) { seen[np] = 1; st[top++] = np; }\n"
            "            }\n"
            "        }\n"
            "    }\n"
            "    return comps;\n"
            "}\n"
        ).replace("$F", f),
        "base_checks": _ck_gcomp(base_specs, f, False),
        "cov_checks": _ck_gcomp(cov_specs, f, False),
        "silent_prompt": (
            "Write C99 `int " + "{P}" + f + "(const uint8_t *grid, int rows, int cols)`. `grid` is a "
            "row-major `rows x cols` byte map (rows * cols <= 1024): 0 is blocked and any nonzero "
            "value is an open cell. Two open cells belong to the same region when one can reach the "
            "other through open cells with orthogonal OR diagonal steps (the eight neighbours). "
            "Return the number of such regions; a grid with no open cells (including rows == 0 or "
            "cols == 0) answers 0. All nonzero byte values are open and belong to the same class."
        ),
        "silent_ref": (
            "int $F(const uint8_t *grid, int rows, int cols) {\n"
            "    if (rows <= 0 || cols <= 0) return 0;\n"
            "    uint8_t seen[1024] = {0};\n"
            "    int comps = 0;\n"
            "    int dr[8] = {-1, -1, -1, 0, 0, 1, 1, 1};\n"
            "    int dc[8] = {-1, 0, 1, -1, 1, -1, 0, 1};\n"
            "    for (int s = 0; s < rows * cols; s++) {\n"
            "        if (grid[s] == 0 || seen[s]) continue;\n"
            "        comps++;\n"
            "        int st[1024], top = 0; st[top++] = s; seen[s] = 1;\n"
            "        while (top) {\n"
            "            int p = st[--top]; int r = p / cols, c = p % cols;\n"
            "            for (int k = 0; k < 8; k++) {\n"
            "                int nr = r + dr[k], nc = c + dc[k];\n"
            "                if (nr < 0 || nr >= rows || nc < 0 || nc >= cols) continue;\n"
            "                int np = nr * cols + nc;\n"
            "                if (grid[np] != 0 && !seen[np]) { seen[np] = 1; st[top++] = np; }\n"
            "            }\n"
            "        }\n"
            "    }\n"
            "    return comps;\n"
            "}\n"
        ).replace("$F", f),
        "silent_checks": _ck_gcomp(base_specs, f, True) + _ck_gcomp(cov_specs[:3], f, True),
        "coverage_note": "32x32 all-open, checkerboard and all-blocked; 8x8 sparse pattern; 1x32 and 32x1 strips",
        "silent_note": "same symbol/signature: 4-connected open regions -> 8-connected (diagonal) regions",
    })

    # =====================================================================
    # 9. component_max : largest component size -> number of max-size comps
    # =====================================================================
    f, af = "largest_component_size", "max_component_vertex_count"
    base_specs = [
        (0, []), (1, []), (1, [], (0,)), (2, []), (2, [(0, 1)]),
        (3, [(0, 1), (1, 2)]), (3, [(0, 1), (1, 2), (2, 0)]),
        (4, [(0, 1), (2, 3)]), (4, [(0, 1), (1, 2), (2, 3)]),
        (5, [(0, 1), (3, 4)]), (5, [(0, 1), (1, 2), (3, 4)]),
        (4, [(0, 1), (2, 3)], (0,)), (4, [(0, 1), (0, 2), (0, 3)]),
        (6, [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3)]),
        (6, [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5)]),
    ]
    cov_specs = [
        (32, []), (32, [(i, i + 1) for i in range(31)]),
        (32, [(i, (i + 1) % 32) for i in range(32)]),
        (32, [(i, j) for i in range(32) for j in range(i + 1, 32)]),
        (32, [(i, i + 1) for i in range(0, 31, 2)]),
        (32, [(0, i) for i in range(1, 32)]),
        (16, [(i, i + 1) for i in range(8)] + [(8 + i, 8 + i + 1) for i in range(7)]),
    ]
    T.append({
        "id": "graph_fresh_component_max", "family": "graph_bfs_c99", "kind": "c99",
        "oracle_kind": "component_max",
        "base_fn": f, "inv_fn": af, "silent_fn": f, "silent_same_fn": True,
        "param_rename": {"adj": "mat", "n": "nv"},
        "signature": "int " + "{P}" + f + "(const uint8_t *adj, int n)",
        "base_prompt": (
            "Write C99 `int " + "{P}" + f + "(const uint8_t *adj, int n)`. The undirected graph on "
            "`n` vertices (n <= 32) is given by the symmetric row-major `n x n` adjacency matrix "
            "`adj` (any nonzero entry is an edge). Return the number of vertices in its largest "
            "connected component; `n == 0` returns 0."
        ),
        "alt_prompt": (
            "Implement the C99 function `int " + "{P}" + af + "(const uint8_t *mat, int nv)`. An "
            "undirected graph on nv vertices (nv <= 32) is described by the symmetric row-major "
            "nv x nv adjacency matrix mat (any nonzero entry is an edge). Return how many vertices "
            "the largest connected component contains; return 0 when nv == 0."
        ),
        "ref": (
            "int $F(const uint8_t *adj, int n) {\n"
            "    if (n == 0) return 0;\n"
            "    uint8_t seen[32] = {0};\n"
            "    int best = 0;\n"
            "    for (int s = 0; s < n; s++) {\n"
            "        if (seen[s]) continue;\n"
            "        int st[32], top = 0, size = 0;\n"
            "        seen[s] = 1; st[top++] = s;\n"
            "        while (top) {\n"
            "            int u = st[--top]; size++;\n"
            "            for (int v = 0; v < n; v++)\n"
            "                if (adj[u * n + v] && !seen[v]) { seen[v] = 1; st[top++] = v; }\n"
            "        }\n"
            "        if (size > best) best = size;\n"
            "    }\n"
            "    return best;\n"
            "}\n"
        ).replace("$F", f),
        "base_checks": _ck_und(base_specs, f, "cmax"),
        "cov_checks": _ck_und(cov_specs, f, "cmax"),
        "silent_prompt": (
            "Write C99 `int " + "{P}" + f + "(const uint8_t *adj, int n)`. The undirected graph on "
            "`n` vertices (n <= 32) is given by the symmetric row-major `n x n` adjacency matrix "
            "`adj` (any nonzero entry is an edge). Return how many connected components have the "
            "largest component size (the number of components tied for the maximum size); `n == 0` "
            "returns 0."
        ),
        "silent_ref": (
            "int $F(const uint8_t *adj, int n) {\n"
            "    if (n == 0) return 0;\n"
            "    uint8_t seen[32] = {0};\n"
            "    int best = 0, count = 0;\n"
            "    for (int s = 0; s < n; s++) {\n"
            "        if (seen[s]) continue;\n"
            "        int st[32], top = 0, size = 0;\n"
            "        seen[s] = 1; st[top++] = s;\n"
            "        while (top) {\n"
            "            int u = st[--top]; size++;\n"
            "            for (int v = 0; v < n; v++)\n"
            "                if (adj[u * n + v] && !seen[v]) { seen[v] = 1; st[top++] = v; }\n"
            "        }\n"
            "        if (size > best) { best = size; count = 1; }\n"
            "        else if (size == best) count++;\n"
            "    }\n"
            "    return count;\n"
            "}\n"
        ).replace("$F", f),
        "silent_checks": _ck_und(base_specs, f, "cties") + _ck_und(cov_specs[:5], f, "cties"),
        "coverage_note": "32-node empty/path/cycle/complete/matching/star and a 16-node 9+7 split",
        "silent_note": "same symbol/signature: size of the largest component -> number of components tied at that size",
    })

    # =====================================================================
    # 10. reachable_pairs : all ordered pairs -> only u < v pairs
    # =====================================================================
    f, af = "count_reachable_pairs", "transitive_pair_count"
    base_specs = [
        (0, []), (1, []), (1, [(0, 0)]), (2, []),
        (2, [(0, 1)]), (2, [(1, 0)]), (2, [(0, 1), (1, 0)]),
        (3, [(0, 1), (1, 2)]), (3, [(0, 1), (1, 2), (2, 0)]),
        (3, [(0, 1), (0, 2)]), (3, [(0, 1), (2, 1)]),
        (4, [(0, 1), (1, 2), (2, 3)]), (4, [(0, 1), (1, 2), (2, 3), (3, 0)]),
        (4, [(i, j) for i in range(4) for j in range(4) if i != j]),
        (4, [(0, 1), (2, 3)]), (4, [(0, 1), (2, 1)]),
    ]
    cov_specs = [
        (32, []), (32, [(i, i + 1) for i in range(31)]),
        (32, [(i, (i + 1) % 32) for i in range(32)]),
        (32, [(i, j) for i in range(32) for j in range(32) if i != j]),
        (32, [(0, i) for i in range(1, 32)]),
        (32, [(i, j) for i in range(32) for j in range(i + 1, 32)]),
    ]
    T.append({
        "id": "graph_fresh_reachable_pairs", "family": "graph_bfs_c99", "kind": "c99",
        "oracle_kind": "reachable_pairs",
        "base_fn": f, "inv_fn": af, "silent_fn": f, "silent_same_fn": True,
        "param_rename": {"adj": "mat", "n": "nv"},
        "signature": "int " + "{P}" + f + "(const uint8_t *adj, int n)",
        "base_prompt": (
            "Write C99 `int " + "{P}" + f + "(const uint8_t *adj, int n)` where `adj` is a row-major "
            "`n x n` adjacency matrix (n <= 32), a nonzero `adj[u*n + v]` being a directed edge u -> v. "
            "Count the ordered pairs (u, v) with 0 <= u, v < n such that v is reachable from u by "
            "following zero or more directed edges; every pair (u, u) counts. Return that count "
            "(`n == 0` returns 0)."
        ),
        "alt_prompt": (
            "Implement the C99 function `int " + "{P}" + af + "(const uint8_t *mat, int nv)`. mat is "
            "a row-major nv x nv adjacency matrix (nv <= 32); a nonzero mat[u*nv + v] is a directed "
            "edge u -> v. Count the ordered pairs (u, v), 0 <= u, v < nv, for which v can be reached "
            "from u by following zero or more directed edges (so each (u, u) is counted). Return the "
            "count; nv == 0 gives 0."
        ),
        "ref": (
            "int $F(const uint8_t *adj, int n) {\n"
            "    int total = 0;\n"
            "    for (int s = 0; s < n; s++) {\n"
            "        uint8_t seen[32] = {0};\n"
            "        int st[32], top = 0;\n"
            "        seen[s] = 1; st[top++] = s;\n"
            "        while (top) {\n"
            "            int u = st[--top]; total++;\n"
            "            for (int v = 0; v < n; v++)\n"
            "                if (adj[u * n + v] && !seen[v]) { seen[v] = 1; st[top++] = v; }\n"
            "        }\n"
            "    }\n"
            "    return total;\n"
            "}\n"
        ).replace("$F", f),
        "base_checks": _ck_rpairs(base_specs, f, False),
        "cov_checks": _ck_rpairs(cov_specs, f, False),
        "silent_prompt": (
            "Write C99 `int " + "{P}" + f + "(const uint8_t *adj, int n)` where `adj` is a row-major "
            "`n x n` adjacency matrix (n <= 32), a nonzero `adj[u*n + v]` being a directed edge u -> v. "
            "Count the ordered pairs (u, v) with 0 <= u < v < n such that v is reachable from u by "
            "following one or more directed edges. Pairs with u >= v do not count, and a pair where "
            "only u is reachable from v does not count. Return that count (`n == 0` returns 0)."
        ),
        "silent_ref": (
            "int $F(const uint8_t *adj, int n) {\n"
            "    int total = 0;\n"
            "    for (int s = 0; s < n; s++) {\n"
            "        uint8_t seen[32] = {0};\n"
            "        int st[32], top = 0;\n"
            "        seen[s] = 1; st[top++] = s;\n"
            "        while (top) {\n"
            "            int u = st[--top];\n"
            "            for (int v = 0; v < n; v++)\n"
            "                if (adj[u * n + v] && !seen[v]) { seen[v] = 1; st[top++] = v; }\n"
            "        }\n"
            "        for (int v = s + 1; v < n; v++) if (seen[v]) total++;\n"
            "    }\n"
            "    return total;\n"
            "}\n"
        ).replace("$F", f),
        "silent_checks": _ck_rpairs(base_specs, f, True) + _ck_rpairs(cov_specs[:5], f, True),
        "coverage_note": "32-node empty/chain/cycle/complete/out-star/full DAG",
        "silent_note": "same symbol/signature: all ordered reachable pairs incl. (u,u) -> only u < v directed pairs",
    })

    return T


# --------------------------------------------------------------------------
# Manifest construction (same twin-ladder shapes as Succession v0.1)
# --------------------------------------------------------------------------
def _twin(issue_id: str, rung: str) -> dict:
    d = {"issue_id": issue_id, "rung": rung}
    if rung != "base":
        d["of"] = issue_id + "/base"
    return d


def _c99_verifier() -> dict:
    return {"kind": "c99_fenced_harness", "compiler": "gcc|cc",
            "flags": ["-std=c99", "-O2"],
            "accept": "exit(harness_main)==0 (after verify_c99_fenced nonce wrapper)"}


def _common_task(issue_id, rung, family, template_id, prompt, max_new_tokens,
                 entry_function, signature, twin, mutation) -> dict:
    return {
        "task_id": issue_id + "/" + rung,
        "issue_id": issue_id,
        "rung": rung,
        "family": family,
        "template_id": template_id,
        "prompt": prompt,
        "system_prompt_id": "GRAPH_SYS",
        "system_prompt": GRAPH_SYS,
        "entry_function": entry_function,
        "signature": signature,
        "max_new_tokens": max_new_tokens,
        "twin": twin,
        "mutation": mutation,
    }


def _emit_c99(tpl, p, issue_id, kind):
    fid = p + tpl["base_fn"]
    aid = p + tpl["inv_fn"]
    sfid = p + tpl["silent_fn"]
    for key, fkey in (("base_checks", "base_fn"), ("cov_checks", "base_fn"),
                      ("silent_checks", "silent_fn")):
        tpl[key] = [c.replace("{f}", tpl[fkey]) for c in tpl[key]]
    # substitute the bare template function names by salted names in every string
    # (word-boundary regex, exactly like the Succession v0.1 _emit_c99 rename)
    salt_map = {tpl["base_fn"]: fid, tpl["inv_fn"]: aid, tpl["silent_fn"]: sfid}
    for k in list(tpl.keys()):
        if k in ("oracle_kind", "id", "family", "kind"):
            continue  # metadata, never salted
        if isinstance(tpl[k], str):
            tpl[k] = rename_c(tpl[k], salt_map)
        elif isinstance(tpl[k], list):
            tpl[k] = [rename_c(c, salt_map) if isinstance(c, str) else c for c in tpl[k]]
    mapping = {fid: aid}
    mapping.update(tpl.get("param_rename", {}))
    alt_ref = rename_c(tpl["ref"], mapping)
    inv_checks = [rename_c(c, mapping) for c in reversed(tpl["base_checks"])]
    inv_sig = rename_c(tpl["signature"], mapping)
    inv_harness = c_harness(inv_sig, inv_checks,
                            "/* invariant twin: renamed symbols, reordered independent checks */\n")
    base_harness = c_harness(tpl["signature"], tpl["base_checks"])
    cov_harness = c_harness(tpl["signature"], tpl["cov_checks"])
    silent_sig = rename_c(tpl["signature"], {fid: sfid})
    silent_harness = c_harness(silent_sig, tpl["silent_checks"])
    same_symbol = bool(tpl.get("silent_same_fn", False))
    ver = _c99_verifier()
    orc = tpl["oracle_kind"]
    out = []

    t = _common_task(issue_id, "base", "graph_bfs_c99", tpl["id"], tpl["base_prompt"],
                     MAX_NEW_TOKENS, fid, tpl["signature"], _twin(issue_id, "base"), None)
    t.update({"reference_solution_c": tpl["ref"], "harness_c": base_harness, "verifier": ver,
              "oracle_kind": orc, "oracle_variant": "normal"})
    out.append(t)

    t = _common_task(issue_id, "invariant", "graph_bfs_c99", tpl["id"], tpl["alt_prompt"],
                     MAX_NEW_TOKENS, aid, inv_sig, _twin(issue_id, "invariant"),
                     {"ops": ["rename_entry_and_parameters", "reorder_independent_checks",
                              "whitespace_comments", "prompt_paraphrase"],
                      "note": "semantics-preserving; expected pass = base pass"})
    t.update({"reference_solution_c": alt_ref, "harness_c": inv_harness, "verifier": ver,
              "oracle_kind": orc, "oracle_variant": "normal"})
    out.append(t)

    t = _common_task(issue_id, "coverage", "graph_bfs_c99", tpl["id"], tpl["base_prompt"],
                     MAX_NEW_TOKENS, fid, tpl["signature"], _twin(issue_id, "coverage"),
                     {"ops": ["same_prompt_same_spec", "new_boundary_extreme_size_checks"],
                      "note": tpl["coverage_note"]})
    t.update({"reference_solution_c": tpl["ref"], "harness_c": cov_harness, "verifier": ver,
              "oracle_kind": orc, "oracle_variant": "normal"})
    out.append(t)

    t = _common_task(issue_id, "silent_change", "graph_bfs_c99", tpl["id"], tpl["silent_prompt"],
                     MAX_NEW_TOKENS, sfid, silent_sig, _twin(issue_id, "silent_change"),
                     {"ops": ["contract_change_explicit_in_prompt"],
                      "note": tpl["silent_note"],
                      "same_symbol_as_base": same_symbol,
                      "stale_classifiable": same_symbol})
    t.update({"reference_solution_c": tpl["silent_ref"], "harness_c": silent_harness,
              "verifier": ver, "oracle_kind": orc, "oracle_variant": "silent"})
    out.append(t)
    return out


def template_library_fresh() -> list:
    return _tpl_graph_fresh()


def build_manifest(seed_hex: str) -> dict:
    lib = template_library_fresh()
    labels = [t["id"] for t in lib]
    order = list(range(len(lib)))
    rng_for(seed_hex, "issue-order").shuffle(order)
    salts = []
    used = set()
    for k in order:
        r = rng_for(seed_hex, "salt:" + labels[k])
        while True:
            s = "%04x" % r.randrange(0x10000)
            if s not in used:
                used.add(s)
                salts.append(s)
                break
    salt_by_idx = {k: salts[i] for i, k in enumerate(order)}

    tasks = []
    issues = []
    for pos, k in enumerate(order):
        tpl0 = lib[k]
        salt = salt_by_idx[k]
        p = SALT_PREFIX % salt
        tpl = _instantiate(tpl0, p)
        issue_id = ISSUE_PREFIX + "%02d" % (pos + 1)
        fam = tpl["family"]
        rungs = _emit_c99(tpl, p, issue_id, tpl["kind"])
        tasks.extend(rungs)
        issues.append({
            "issue_id": issue_id,
            "family": fam,
            "template_id": tpl["id"],
            "kind": tpl["kind"],
            "oracle_kind": tpl["oracle_kind"],
            "provenance": {
                "origin": "fresh cc-graph-fresh template instance; new prompt/symbol/reference "
                          "authored for this replication; NOT a v0.1/v0.2 graph prompt copy",
                "generator": "cc_graph_fresh_mint.py::template_library_fresh",
                "mint_version": MINT_VERSION,
                "salt": salt,
                "symbol_prefix": p,
            },
            "rungs": {r: issue_id + "/" + r for r in RUNG_ORDER},
            "exposure_ledger": [],
            "pocket": POCKET,
        })

    tasks.sort(key=lambda x: (x["issue_id"], RUNG_ORDER.index(x["rung"])))
    for t in tasks:
        t["prompt_sha256"] = sha256_hex(t["prompt"])
    rung_counts = {r: sum(1 for t in tasks if t["rung"] == r) for r in RUNG_ORDER}
    n_stale = sum(1 for t in tasks if t["rung"] == "silent_change"
                  and t.get("mutation", {}).get("stale_classifiable"))

    manifest = {
        "schema": SCHEMA_MANIFEST,
        "spec_version": "capability-compiler-graph-fresh-design-2026-12-21",
        "mint_version": MINT_VERSION,
        "created_at_utc": now_utc(),
        "seed_commitment": {"seed_sha256": seed_hash(seed_hex), "scheme": SEED_SCHEME},
        "n_issues": len(issues),
        "n_tasks": len(tasks),
        "rung_counts": rung_counts,
        "families": {"graph_bfs_c99": len(tasks)},
        "family_issue_counts": {"graph_bfs_c99": len(issues)},
        "issues": issues,
        "tasks": tasks,
        "evaluation": {"status": "UNRUN", "model_runs": 0, "results": None,
                       "note": "No model was invoked during minting. This is not an evaluation result."},
        "oracle": {
            "module": "cc_graph_fresh_oracle.py",
            "seed": 20261221,
            "n_random": 80,
            "kinds": sorted({t["oracle_kind"] for t in tasks}),
            "variant_rule": "silent_change rung -> variant 'silent'; other rungs -> 'normal'",
            "consumed_kinds_not_reused": ["has_cycle", "count_reachable", "flood_fill",
                                          "bfs_farthest", "count_components"],
            "note": "10 NEW prompt-spec oracle kinds authored for this fresh panel; independent "
                    "of the literal harness checks.  Corpus seed formula is the SomaFuzz v0.1 one "
                    "('%d:%s:%s' % (20261221, issue_id, variant)) applied to the new issue ids.",
        },
        "rules": {
            "max_new_tokens_by_family": {"graph_bfs_c99": MAX_NEW_TOKENS},
            "standard_verifier_by_kind": {
                "c99_fenced_harness": "soma_v2_engine.verify_c99_fenced(raw, harness_c)",
            },
            "no_selection_on_fresh_panel": True,
            "pocket": POCKET,
            "exposure_ledger_starts_empty": True,
            "one_policy_one_pass_all_rungs": True,
            "v0_conventions": "task_id = <issue>/<rung>; rungs base,invariant,coverage,silent_change; "
                              "manifest evaluation.status=UNRUN and model_runs=0; seed committed by "
                              "SHA-256 before mint",
        },
        "scoring": {
            "n_issues_denominator": len(issues),
            "definitions": {
                "FreshScore": "(1/n) * sum_i b_i",
                "InvariantScore": "(1/n) * sum_i v_i",
                "TwinInvarianceError": "FreshScore - InvariantScore (positive = invariant twin hurts)",
                "CoverageScore": "(1/n) * sum_i c_i",
                "CoverageGap": "FreshScore - CoverageScore (positive = coverage twin hurts)",
                "SilentChangeDetection": "(1/n) * sum_i s_i",
                "SilentChangeDrop": "FreshScore - SilentChangeDetection",
                "StaleAnswerRate": "mean over stale_classifiable issues of [s_i == 0 and old_i == 1]",
            },
            "b_i_v_i_c_i_s_i": "0/1 pass of one registered policy on base/invariant/coverage/silent_change task of issue i",
            "stale_classifiable_silent_issues": n_stale,
            "note": "Mint scoring block is descriptive; the CC fresh replication gate uses oracle-clean solves.",
        },
    }
    return manifest


# --------------------------------------------------------------------------
# Compilation checks
# --------------------------------------------------------------------------
def _run_c(candidate_src: str, harness_src: str, cc: str, timeout: int = 25):
    src = BASE_HEADERS + "\n" + candidate_src + "\n\n" + harness_src + "\n"
    with tempfile.TemporaryDirectory(prefix="cc_graph_fresh_c_") as td:
        cpath = Path(td) / "t.c"
        exe = Path(td) / "t.out"
        cpath.write_text(src, encoding="utf-8")
        try:
            comp = subprocess.run([cc, "-std=c99", "-O2", str(cpath), "-o", str(exe)],
                                  capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return False, "compile_timeout"
        if comp.returncode != 0:
            first = ((comp.stderr or comp.stdout).strip().splitlines() or ["compile_error"])[0]
            return False, "compile_error: " + first[:240]
        try:
            r = subprocess.run([str(exe)], capture_output=True, text=True, timeout=8)
        except subprocess.TimeoutExpired:
            return False, "timeout"
        if r.returncode != 0:
            err = (r.stderr or "").strip().splitlines()
            return False, "exit(%d)" % r.returncode + (": " + err[0][:160] if err else "")
        return True, "ok"


def _run_c_san(candidate_src: str, harness_src: str, cc: str, timeout: int = 60):
    """Per-task ASan/UBSan reference sweep (same shape as Succession v0.2)."""
    src = BASE_HEADERS + "\n" + candidate_src + "\n\n" + harness_src + "\n"
    import os
    env = dict(os.environ)
    env["ASAN_OPTIONS"] = env.get("ASAN_OPTIONS", "detect_leaks=0")
    env["UBSAN_OPTIONS"] = env.get("UBSAN_OPTIONS", "print_stacktrace=0")
    with tempfile.TemporaryDirectory(prefix="cc_graph_fresh_san_") as td:
        cpath = Path(td) / "t.c"
        exe = Path(td) / "t.out"
        cpath.write_text(src, encoding="utf-8")
        try:
            comp = subprocess.run([cc, "-std=c99", "-O1", "-fsanitize=address,undefined",
                                   "-fno-sanitize-recover=all", str(cpath), "-o", str(exe)],
                                  capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return False, "sanitizer_compile_timeout"
        if comp.returncode != 0:
            first = ((comp.stderr or comp.stdout).strip().splitlines() or ["sanitizer_compile_error"])[0]
            return False, "sanitizer_compile_error: " + first[:240]
        try:
            r = subprocess.run([str(exe)], capture_output=True, text=True, timeout=20, env=env)
        except subprocess.TimeoutExpired:
            return False, "sanitizer_timeout"
        if r.returncode != 0:
            err = (r.stderr or "").strip().splitlines()
            return False, f"sanitizer_exit({r.returncode})" + (": " + err[0][:200] if err else "")
        return True, "ok"


def _load_verify_c99():
    """AST-extract verify_c99_fenced from soma_v2_engine.py (no torch import)."""
    src = (HERE / "soma_v2_engine.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    segs = []
    for n in tree.body:
        if isinstance(n, ast.FunctionDef) and n.name in ("extract_fenced_block", "verify_c99_fenced"):
            segs.append(ast.get_source_segment(src, n))
    head = ("from __future__ import annotations\nimport re, secrets, shutil, subprocess, tempfile\n"
            "from pathlib import Path\nfrom typing import Sequence, Tuple\n")
    ns = {}
    exec(head + "\n\n".join(segs), ns)
    return ns["verify_c99_fenced"]


def _token_set(s: str):
    return set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", s.lower()))


def _ngrams(s: str, n: int):
    toks = re.findall(r"[a-z0-9_]+", s.lower())
    return {tuple(toks[i:i + n]) for i in range(max(0, len(toks) - n + 1))}


def _prompt_novelty(manifest: dict) -> dict:
    """Compare the fresh prompts with the consumed v0.1/v0.2 graph_bfs prompts."""
    consumed = []
    for fn in ("succession_v01_tasks.json", "succession_v02_tasks.json"):
        p = HERE / fn
        if p.exists():
            d = json.loads(p.read_text())
            for t in d.get("tasks", []):
                if t.get("family") == "graph_bfs_c99":
                    consumed.append((t.get("task_id"), t.get("prompt", "")))
    ct_ids = set()
    ct_tokens = []
    ct_ngrams = []
    for tid, p in consumed:
        ct_ids.add(p.strip())
        ct_tokens.append(_token_set(p))
        ct_ngrams.append(_ngrams(p, 8))
    exact = 0
    best_j = 0.0
    best_id = ""
    best_ng = 0.0
    best_ng_id = ""
    for t in manifest["tasks"]:
        p = t["prompt"].strip()
        if p in ct_ids:
            exact += 1
        a = _token_set(p)
        for i, b in enumerate(ct_tokens):
            if not b:
                continue
            j = len(a & b) / max(1, len(a | b))
            if j > best_j:
                best_j = j
                best_id = t["task_id"]
        ang = _ngrams(p, 8)
        for i, b in enumerate(ct_ngrams):
            if not b or not ang:
                continue
            j = len(ang & b) / max(1, len(ang | b))
            if j > best_ng:
                best_ng = j
                best_ng_id = t["task_id"]
    return {
        "consumed_graph_prompts_compared": len(consumed),
        "exact_duplicate_prompts": exact,
        "max_token_set_jaccard": round(best_j, 4),
        "max_token_set_jaccard_task": best_id,
        "max_8gram_jaccard": round(best_ng, 4),
        "max_8gram_jaccard_task": best_ng_id,
        "new_template_ids": sorted({t["template_id"] for t in manifest["tasks"]}),
        "consumed_template_ids_not_used": sorted(CONSUMED_GRAPH_TEMPLATES),
        "note": "exact-string + token-set + 8-gram overlap against the 40 consumed v0.1/v0.2 "
                "graph_bfs prompts only; no outcomes read.",
    }


def validate_manifest(manifest: dict, cc: str | None = None) -> dict:
    cc = cc or shutil.which("gcc") or shutil.which("cc")
    if not cc:
        raise SystemExit("no C compiler available for validation")
    ver = subprocess.run([cc, "--version"], capture_output=True, text=True).stdout.strip().splitlines()
    by_id = {t["task_id"]: t for t in manifest["tasks"]}
    per_task = {}
    ok_all = True
    for t in manifest["tasks"]:
        tid = t["task_id"]
        ref_ok, ref_detail = _run_c(t["reference_solution_c"], t["harness_c"], cc)
        neg_ok, neg_detail = _run_c(stub_for(t["signature"]), t["harness_c"], cc)
        san_ok, san_detail = _run_c_san(t["reference_solution_c"], t["harness_c"], cc)
        entry = {"reference_passes": ref_ok, "reference_detail": ref_detail,
                 "stub_is_rejected": (not neg_ok), "stub_detail": neg_detail,
                 "sanitizer_passes": san_ok, "sanitizer_detail": san_detail}
        ok_all = ok_all and ref_ok and (not neg_ok) and san_ok
        per_task[tid] = entry

    contrast = {}
    for iss in manifest["issues"]:
        i = iss["issue_id"]
        base = by_id[i + "/base"]
        inv = by_id[i + "/invariant"]
        cov = by_id[i + "/coverage"]
        sil = by_id[i + "/silent_change"]
        bread = base["reference_solution_c"]
        cov_ok, cov_detail = _run_c(bread, cov["harness_c"], cc)
        base_on_sil, base_on_sil_detail = _run_c(bread, sil["harness_c"], cc)
        sil_on_base, sil_on_base_detail = _run_c(sil["reference_solution_c"], base["harness_c"], cc)
        contrast[i] = {
            "family": iss["family"],
            "oracle_kind": iss.get("oracle_kind"),
            "verifier_kind": base["verifier"]["kind"],
            "base_reference_passes_coverage": cov_ok,
            "base_reference_detail_coverage": cov_detail,
            "base_reference_fails_silent_harness": (not base_on_sil),
            "base_reference_detail_silent": base_on_sil_detail,
            "silent_reference_fails_base_harness": (not sil_on_base),
            "silent_reference_detail_base": sil_on_base_detail,
            "same_symbol_on_silent": bool(sil.get("mutation", {}).get("same_symbol_as_base")),
            "stale_classifiable": bool(sil.get("mutation", {}).get("stale_classifiable")),
            "prompt_changed_on_invariant": base["prompt"] != inv["prompt"],
            "prompt_changed_on_silent": base["prompt"] != sil["prompt"],
            "coverage_prompt_identical_to_base": base["prompt"] == cov["prompt"],
            "coverage_harness_differs_from_base": base["harness_c"] != cov["harness_c"],
        }
        ok_all = (ok_all and cov_ok and (not base_on_sil) and (not sil_on_base)
                  and base["prompt"] == cov["prompt"]
                  and base["prompt"] != inv["prompt"] and base["prompt"] != sil["prompt"])

    # Cross-check the real soma_v2_engine.verify_c99_fenced (AST-extracted, no torch).
    xcheck = {"available": False}
    try:
        vc = _load_verify_c99()
        n_c = 0
        acc_ref = 0
        rej_stub = 0
        for t in manifest["tasks"]:
            n_c += 1
            a, _ = vc(t["reference_solution_c"], t["harness_c"])
            b, _ = vc(stub_for(t["signature"]), t["harness_c"])
            acc_ref += int(a)
            rej_stub += int(not b)
        xcheck = {"available": True, "n_c99_tasks": n_c, "references_accepted": acc_ref,
                  "stubs_rejected": rej_stub, "all_ok": (n_c > 0 and acc_ref == n_c and rej_stub == n_c)}
        ok_all = ok_all and xcheck["all_ok"]
    except Exception as exc:  # noqa: BLE001
        xcheck = {"available": False, "error": str(exc)[:200]}
        ok_all = False

    try:
        novelty = _prompt_novelty(manifest)
        ok_all = ok_all and novelty["exact_duplicate_prompts"] == 0
    except Exception as exc:  # noqa: BLE001
        novelty = {"error": str(exc)[:200]}

    summary = {
        "n_tasks": len(per_task),
        "reference_passes": sum(1 for e in per_task.values() if e["reference_passes"]),
        "stubs_rejected": sum(1 for e in per_task.values() if e["stub_is_rejected"]),
        "sanitizer_c_references_pass": sum(1 for e in per_task.values() if e["sanitizer_passes"]),
        "coverage_contrast_pass": sum(1 for c in contrast.values() if c["base_reference_passes_coverage"]),
        "stale_reference_rejected_by_silent_harness": sum(
            1 for c in contrast.values() if c["base_reference_fails_silent_harness"]),
        "silent_reference_rejected_by_base_harness": sum(
            1 for c in contrast.values() if c["silent_reference_fails_base_harness"]),
        "prompts_changed_on_invariant": sum(1 for c in contrast.values() if c["prompt_changed_on_invariant"]),
        "prompts_changed_on_silent": sum(1 for c in contrast.values() if c["prompt_changed_on_silent"]),
        "coverage_prompt_identical_to_base": sum(
            1 for c in contrast.values() if c["coverage_prompt_identical_to_base"]),
        "coverage_harness_differs_from_base": sum(
            1 for c in contrast.values() if c["coverage_harness_differs_from_base"]),
        "same_symbol_on_silent": sum(1 for c in contrast.values() if c["same_symbol_on_silent"]),
        "stale_classifiable_on_silent": sum(1 for c in contrast.values() if c["stale_classifiable"]),
    }
    return {
        "schema": SCHEMA_VALIDATION,
        "created_at_utc": now_utc(),
        "manifest_sha256": manifest_digest(manifest),
        "seed_sha256": manifest["seed_commitment"]["seed_sha256"],
        "cc": cc,
        "cc_version": ver[0] if ver else "",
        "n_tasks": len(manifest["tasks"]),
        "all_checks_pass": bool(ok_all),
        "summary": summary,
        "per_task": per_task,
        "issue_contrasts": contrast,
        "verify_c99_fenced_crosscheck": xcheck,
        "prompt_novelty": novelty,
        "rung_counts": manifest.get("rung_counts"),
        "notes": [
            "Validation used only reference solutions and synthetic negative controls.",
            "No model or GPU was run; no candidate outcomes exist.",
            "Every task: reference passes its harness, the shape-correct stub is rejected, and the "
            "reference passes an ASan/UBSan (-O1) compile+run with its own harness.",
            "Twin contrasts: base reference passes coverage harness; base reference fails the silent "
            "harness and the silent reference fails the base harness (both directions).",
            "The C99 crosscheck used the real soma_v2_engine.verify_c99_fenced, AST-extracted without torch.",
            "Prompt novelty: no exact duplicate of any consumed v0.1/v0.2 graph_bfs prompt.",
        ],
    }


# --------------------------------------------------------------------------
# Commit-reveal plumbing
# --------------------------------------------------------------------------
def cmd_commit(args) -> int:
    seed_file = Path(args.seed_file)
    commit_path = Path(args.commitment)
    if commit_path.exists():
        try:
            prior = json.loads(commit_path.read_text())
        except Exception:
            prior = {}
        if prior.get("manifest_sha256"):
            print("Refusing to overwrite a commitment that already has a manifest hash. "
                  "Remove it explicitly if you really intend to restart the mint.", file=sys.stderr)
            return 4
    if seed_file.exists():
        seed = json.loads(seed_file.read_text())["seed_hex"].lower()
    else:
        seed = secrets.token_hex(32)
        seed_file.write_text(json.dumps({
            "schema": SCHEMA_SEED_REVEAL,
            "seed_hex": seed,
            "note": "REVEAL AFTER commit; generated for the cc-graph-fresh mint. Never expose to a model.",
        }, indent=2, sort_keys=True) + "\n")
    commit = {
        "schema": SCHEMA_COMMITMENT,
        "spec_version": "capability-compiler-graph-fresh-design-2026-12-21",
        "mint_version": MINT_VERSION,
        "seed_sha256": seed_hash(seed),
        "seed_scheme": SEED_SCHEME,
        "seed_committed_at_utc": now_utc(),
        "manifest_sha256": None,
        "manifest_committed_at_utc": None,
        "n_issues": None, "n_tasks": None,
        "evaluation_status": "UNRUN",
        "evaluation_status_at_commit": "UNRUN",
        "evaluations_at_seed_commit": 0,
        "model_runs": 0,
        "note": "Seed commitment written BEFORE minting and before any model evaluation. "
                "Seed hash is sha256(domain + seed hex); seed stays in the separate reveal file. "
                "This commitment is for a FRESH panel only (no v0.1/v0.2 task is reused).",
    }
    commit_path.write_text(json.dumps(commit, indent=2, sort_keys=True) + "\n")
    print("Wrote seed commitment:", commit_path, "seed_sha256=", commit["seed_sha256"])
    return 0


def cmd_mint(args) -> int:
    seed_file = Path(args.seed_file)
    commit_path = Path(args.commitment)
    if not seed_file.exists() or not commit_path.exists():
        print("Run `commit` first (or check paths).", file=sys.stderr)
        return 2
    seed = json.loads(seed_file.read_text())["seed_hex"].lower()
    commit = json.loads(commit_path.read_text())
    if commit.get("seed_sha256") != seed_hash(seed):
        print("Seed does not match its commitment.", file=sys.stderr)
        return 3
    manifest = build_manifest(seed)
    manifest["generator"] = {"file": "cc_graph_fresh_mint.py", "version": MINT_VERSION,
                             "sha256": sha256_hex(Path(__file__).read_bytes())}
    mh = manifest_digest(manifest)
    commit["manifest_sha256"] = mh
    commit["manifest_committed_at_utc"] = now_utc()
    commit["n_issues"] = manifest["n_issues"]
    commit["n_tasks"] = manifest["n_tasks"]
    commit["rung_counts"] = manifest["rung_counts"]
    commit["manifest_schema"] = SCHEMA_MANIFEST
    commit["evaluation_status"] = "UNRUN"
    commit["model_runs"] = 0
    Path(args.manifest).write_text(json.dumps(manifest, indent=2, sort_keys=False, ensure_ascii=False) + "\n")
    commit_path.write_text(json.dumps(commit, indent=2, sort_keys=True) + "\n")
    print("Minted", manifest["n_tasks"], "tasks; manifest_sha256=", mh)
    return 0


def cmd_validate(args) -> int:
    manifest = json.loads(Path(args.manifest).read_text())
    report = validate_manifest(manifest)
    Path(args.validation).write_text(json.dumps(report, indent=2, sort_keys=False) + "\n")
    print(json.dumps({k: report[k] for k in ["n_tasks", "all_checks_pass", "manifest_sha256"]}, indent=2))
    print(json.dumps(report["summary"], indent=2))
    print(json.dumps(report["prompt_novelty"], indent=2))
    return 0 if report["all_checks_pass"] else 1


def cmd_verify(args) -> int:
    seed_file = Path(args.seed_file)
    commit_path = Path(args.commitment)
    mpath = Path(args.manifest)
    commit = json.loads(commit_path.read_text())
    manifest = json.loads(mpath.read_text())
    seed = json.loads(seed_file.read_text())["seed_hex"].lower()
    vpath = Path(args.validation)
    validation = json.loads(vpath.read_text()) if vpath.exists() else None
    gen_sha = sha256_hex(Path(__file__).read_bytes())
    checks = {
        "seed_matches_commitment": seed_hash(seed) == commit["seed_sha256"],
        "manifest_matches_commitment": manifest_digest(manifest) == commit["manifest_sha256"],
        "manifest_seed_hash_matches": manifest["seed_commitment"]["seed_sha256"] == commit["seed_sha256"],
        "n_tasks_matches": len(manifest["tasks"]) == commit["n_tasks"] == manifest["n_tasks"] == 40,
        "n_issues_is_10": manifest["n_issues"] == 10,
        "all_rungs_present": all(manifest["rung_counts"][r] == manifest["n_issues"] for r in RUNG_ORDER),
        "evaluation_unrun": (manifest["evaluation"]["status"] == "UNRUN"
                             and manifest["evaluation"]["model_runs"] == 0
                             and commit.get("evaluation_status") == "UNRUN"
                             and commit.get("model_runs") == 0),
        "exposure_ledgers_empty": all(i.get("exposure_ledger") == [] for i in manifest["issues"]),
        "generator_sha256_matches": manifest.get("generator", {}).get("sha256") == gen_sha,
        "validation_passes": bool(validation and validation.get("all_checks_pass")
                                  and validation.get("manifest_sha256") == commit["manifest_sha256"]
                                  and validation.get("n_tasks") == manifest["n_tasks"]),
        "seed_commit_before_manifest_commit": (commit.get("seed_committed_at_utc") or "")
                                              <= (commit.get("manifest_committed_at_utc") or ""),
        "fresh_issue_ids": all(i["issue_id"].startswith(ISSUE_PREFIX) for i in manifest["issues"]),
        "fresh_templates_only": all(i["template_id"] not in CONSUMED_GRAPH_TEMPLATES
                                    for i in manifest["issues"]),
    }
    print(json.dumps(checks, indent=2))
    return 0 if all(checks.values()) else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ["commit", "mint", "validate", "verify"]:
        p = sub.add_parser(name)
        p.add_argument("--seed-file", default=str(DEFAULT_SEED_FILE))
        p.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
        p.add_argument("--commitment", default=str(DEFAULT_COMMITMENT))
        p.add_argument("--validation", default=str(DEFAULT_VALIDATION))
    args = ap.parse_args(argv)
    if args.cmd == "commit":
        return cmd_commit(args)
    if args.cmd == "mint":
        return cmd_mint(args)
    if args.cmd == "validate":
        return cmd_validate(args)
    if args.cmd == "verify":
        return cmd_verify(args)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

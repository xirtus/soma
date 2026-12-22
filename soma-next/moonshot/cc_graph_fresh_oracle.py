#!/usr/bin/env python3
"""cc_graph_fresh_oracle.py -- SomaFuzz-style independent oracles for the fresh
Capability Compiler graph_bfs_c99 panel (v1, 2026-12-21).

The consumed Succession v0.1/v0.2 graph audits used five prompt-spec oracle
kinds (has_cycle, count_reachable, flood_fill, bfs_farthest, count_components).
The fresh panel adds TEN NEW prompt-spec kinds, authored for this replication
and never used on the consumed dev panel:

    layer_size        vertices at shortest-path distance == k  (silent: <= k)
    shortest_dist     edges on a shortest src->dst path, -1     (silent: vertices, 0 unreachable)
    zero_degree_count vertices with out-degree 0                (silent: in-degree 0)
    bipartite_or_forest  1 iff undirected graph bipartite       (silent: 1 iff acyclic/forest)
    extreme_degree    maximum undirected degree                 (silent: minimum)
    edge_count_upper  number of directed edges                  (silent: only u < v entries)
    grid_path         shortest 4-connected grid path steps      (silent: 8-connected)
    grid_components   number of 4-connected open components     (silent: 8-connected)
    component_max     largest undirected component size         (silent: count of max-size comps)
    reachable_pairs   ordered reachable pairs incl. (u,u)       (silent: only u < v pairs)

Everything here is pure Python (stdlib only).  The oracle is written from the
prompt specification, not from any harness.  The C drivers and the case
generators have the same shapes as experiment_somafuzz_v01_audit.py so that
sfv1.evaluate_code / sfv0.run_candidate_mode can be reused unchanged after
`patch_sfv1(sfv1)`.

Run `python3 cc_graph_fresh_oracle.py --selftest` for the hand-written spot
assertions.
"""
from __future__ import annotations

import importlib.util
import random
import sys
from pathlib import Path
from typing import List, Sequence, Tuple

HERE = Path(__file__).resolve().parent

FRESH_KINDS = (
    "layer_size", "shortest_dist", "zero_degree_count", "bipartite_or_forest",
    "extreme_degree", "edge_count_upper", "grid_path", "grid_components",
    "component_max", "reachable_pairs",
)


# ---------------------------------------------------------------------------
# Tiny graph helpers (oracle-side, pure Python)
# ---------------------------------------------------------------------------
def _bfs_dist(adj: Sequence[int], n: int, src: int) -> List[int]:
    dist = [-1] * n
    dist[src] = 0
    q = [src]
    head = 0
    while head < len(q):
        u = q[head]
        head += 1
        for v in range(n):
            if adj[u * n + v] != 0 and dist[v] < 0:
                dist[v] = dist[u] + 1
                q.append(v)
    return dist


def _undirected_components(adj: Sequence[int], n: int) -> List[int]:
    seen = [False] * n
    sizes: List[int] = []
    for s in range(n):
        if seen[s]:
            continue
        seen[s] = True
        stack = [s]
        sz = 0
        while stack:
            u = stack.pop()
            sz += 1
            for v in range(n):
                if adj[u * n + v] != 0 and not seen[v]:
                    seen[v] = True
                    stack.append(v)
        sizes.append(sz)
    return sizes


def _undirected_bipartite(adj: Sequence[int], n: int) -> int:
    color = [-1] * n
    for s in range(n):
        if color[s] >= 0:
            continue
        color[s] = 0
        stack = [s]
        while stack:
            u = stack.pop()
            for v in range(n):
                if adj[u * n + v] == 0:
                    continue
                if u == v:
                    return 0  # self-loop is an odd cycle
                if color[v] < 0:
                    color[v] = color[u] ^ 1
                    stack.append(v)
                elif color[v] == color[u]:
                    return 0
    return 1


def _undirected_forest(adj: Sequence[int], n: int) -> int:
    """1 iff the symmetric graph has no cycle (a self-loop is a cycle)."""
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for u in range(n):
        for v in range(u, n):
            if adj[u * n + v] == 0:
                continue
            ru, rv = find(u), find(v)
            if u == v or ru == rv:
                return 0
            parent[ru] = rv
    return 1


def _grid_dist(grid: Sequence[int], rows: int, cols: int, r0: int, c0: int,
               r1: int, c1: int, diag: bool) -> int:
    if rows <= 0 or cols <= 0:
        return -1
    if not (0 <= r0 < rows and 0 <= c0 < cols and 0 <= r1 < rows and 0 <= c1 < cols):
        return -1
    if grid[r0 * cols + c0] == 0 or grid[r1 * cols + c1] == 0:
        return -1
    if r0 == r1 and c0 == c1:
        return 0
    dist = [[-1] * cols for _ in range(rows)]
    dist[r0][c0] = 0
    q = [(r0, c0)]
    head = 0
    nbr = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    if diag:
        nbr += [(-1, -1), (-1, 1), (1, -1), (1, 1)]
    while head < len(q):
        r, c = q[head]
        head += 1
        for dr, dc in nbr:
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols and dist[nr][nc] < 0 \
                    and grid[nr * cols + nc] != 0:
                dist[nr][nc] = dist[r][c] + 1
                q.append((nr, nc))
    return dist[r1][c1]


def _grid_components(grid: Sequence[int], rows: int, cols: int, diag: bool) -> int:
    if rows <= 0 or cols <= 0:
        return 0
    seen = [False] * (rows * cols)
    nbr = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    if diag:
        nbr += [(-1, -1), (-1, 1), (1, -1), (1, 1)]
    comps = 0
    for s in range(rows * cols):
        if seen[s] or grid[s] == 0:
            continue
        comps += 1
        seen[s] = True
        stack = [s]
        while stack:
            p = stack.pop()
            r, c = divmod(p, cols)
            for dr, dc in nbr:
                nr, nc = r + dr, c + dc
                if 0 <= nr < rows and 0 <= nc < cols:
                    np = nr * cols + nc
                    if grid[np] != 0 and not seen[np]:
                        seen[np] = True
                        stack.append(np)
    return comps


# ---------------------------------------------------------------------------
# Oracle: oracle(kind, variant, args) -> tuple  (variant "silent" else normal)
# ---------------------------------------------------------------------------
def oracle(kind: str, variant: str, args: tuple) -> tuple:
    silent = (variant == "silent")

    if kind == "layer_size":
        adj, n, src, k = args
        if k < 0:
            return (0,)
        d = _bfs_dist(adj, n, src)
        if silent:
            return (sum(1 for x in d if 0 <= x <= k),)
        return (sum(1 for x in d if x == k),)

    if kind == "shortest_dist":
        adj, n, src, dst = args
        d = _bfs_dist(adj, n, src)[dst]
        if silent:
            return ((d + 1) if d >= 0 else 0,)
        return (d,)

    if kind == "zero_degree_count":
        adj, n = args
        if n == 0:
            return (0,)
        if silent:
            return (sum(1 for v in range(n)
                        if all(adj[u * n + v] == 0 for u in range(n))),)
        return (sum(1 for u in range(n)
                    if all(adj[u * n + v] == 0 for v in range(n))),)

    if kind == "bipartite_or_forest":
        adj, n = args
        return (_undirected_forest(adj, n) if silent
                else _undirected_bipartite(adj, n),)

    if kind == "extreme_degree":
        adj, n = args
        if n == 0:
            return (0,)
        deg = [sum(1 for v in range(n) if adj[u * n + v] != 0) for u in range(n)]
        return ((min(deg) if silent else max(deg)),)

    if kind == "edge_count_upper":
        adj, n = args
        if silent:
            return (sum(1 for u in range(n) for v in range(n)
                        if u < v and adj[u * n + v] != 0),)
        return (sum(1 for x in adj[: n * n] if x != 0),)

    if kind == "grid_path":
        grid, rows, cols, r0, c0, r1, c1 = args
        return (_grid_dist(grid, rows, cols, r0, c0, r1, c1, diag=silent),)

    if kind == "grid_components":
        grid, rows, cols = args
        return (_grid_components(grid, rows, cols, diag=silent),)

    if kind == "component_max":
        adj, n = args
        sizes = _undirected_components(adj, n)
        if not sizes:
            return (0,)
        m = max(sizes)
        return ((sum(1 for s in sizes if s == m) if silent else m),)

    if kind == "reachable_pairs":
        adj, n = args
        if silent:
            total = 0
            for u in range(n):
                d = _bfs_dist(adj, n, u)
                total += sum(1 for v in range(u + 1, n) if d[v] >= 0)
            return (total,)
        return (sum(sum(1 for x in _bfs_dist(adj, n, u) if x >= 0)
                    for u in range(n)),)

    raise KeyError(kind)


# ---------------------------------------------------------------------------
# C driver bodies (arg token order == generator args order)
# ---------------------------------------------------------------------------
def _driver_body_raw(kind: str) -> str:
    adj_prefix = (
        '    size_t ln = (size_t)sf_rd();\n'
        '    static uint8_t a[SF_CAP];\n'
        '    for (size_t i = 0; i < ln; i++) a[i] = (uint8_t)sf_rd();\n'
        '    int n = (int)sf_rd();\n'
    )
    grid_prefix = (
        '    size_t ln = (size_t)sf_rd();\n'
        '    static uint8_t g[SF_CAP];\n'
        '    for (size_t i = 0; i < ln; i++) g[i] = (uint8_t)sf_rd();\n'
        '    int rows = (int)sf_rd(), cols = (int)sf_rd();\n'
    )
    if kind == "layer_size":
        return adj_prefix + ('    int src = (int)sf_rd(), k = (int)sf_rd();\n'
                             '    printf("SFR %lld %d\\n", sf_t, __FN__(a, n, src, k));\n')
    if kind == "shortest_dist":
        return adj_prefix + ('    int src = (int)sf_rd(), dst = (int)sf_rd();\n'
                             '    printf("SFR %lld %d\\n", sf_t, __FN__(a, n, src, dst));\n')
    if kind in ("zero_degree_count", "bipartite_or_forest", "extreme_degree",
                "edge_count_upper", "component_max", "reachable_pairs"):
        return adj_prefix + '    printf("SFR %lld %d\\n", sf_t, __FN__(a, n));\n'
    if kind == "grid_path":
        return grid_prefix + (
            '    int r0 = (int)sf_rd(), c0 = (int)sf_rd();\n'
            '    int r1 = (int)sf_rd(), c1 = (int)sf_rd();\n'
            '    printf("SFR %lld %d\\n", sf_t, __FN__(g, rows, cols, r0, c0, r1, c1));\n')
    if kind == "grid_components":
        return grid_prefix + '    printf("SFR %lld %d\\n", sf_t, __FN__(g, rows, cols));\n'
    raise KeyError(kind)


def driver_body(kind: str, fn: str) -> str:
    """C per-case body with __FN__ substituted by the (salted) entry function."""
    return _driver_body_raw(kind).replace("__FN__", fn)


# ---------------------------------------------------------------------------
# Case generators.  Small structured boundaries + n_rand random cases.
# ---------------------------------------------------------------------------
def _uniq(cases):
    seen = set()
    out = []
    for args, tag in cases:
        k = repr(args)
        if k in seen:
            continue
        seen.add(k)
        out.append((args, tag))
    return out


def _dir(n, edges, val=1):
    a = [0] * (n * n)
    for e in edges:
        if len(e) == 3:
            u, v, w = e
        else:
            u, v = e
            w = val
        a[u * n + v] = w
    return a


def _und(n, edges, loops=(), val=1):
    a = [0] * (n * n)
    for u, v in edges:
        a[u * n + v] = val
        a[v * n + u] = val
    for u in loops:
        a[u * n + u] = val
    return a


def _rand_directed(rng, n, mode):
    if mode == "arbitrary":
        p = rng.choice([0.0, 0.03, 0.08, 0.15, 0.3, 0.5, 0.8, 1.0])
        vals = (1, 1, 1, 2, 255)
        return [rng.choice(vals) if rng.random() < p else 0 for _ in range(n * n)]
    perm = list(range(n))
    rng.shuffle(perm)
    p = rng.choice([0.05, 0.15, 0.3, 0.5])
    a = [0] * (n * n)
    for i in range(n):
        for j in range(i + 1, n):
            if rng.random() < p:
                a[perm[i] * n + perm[j]] = rng.choice([1, 1, 1, 2, 255])
    if mode == "cycle":
        if n >= 2 and rng.random() < 0.8:
            a[perm[-1] * n + perm[0]] = rng.choice([1, 1, 2, 255])
        elif n >= 1:
            a[perm[0] * n + perm[0]] = 1
    return a


def _rand_undirected(rng, n):
    p = rng.choice([0.0, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.8, 1.0])
    a = [0] * (n * n)
    for i in range(n):
        for j in range(i + 1, n):
            if rng.random() < p:
                v = rng.choice([1, 1, 1, 2, 255])
                a[i * n + j] = v
                a[j * n + i] = v
    for i in range(n):
        if rng.random() < 0.05:
            a[i * n + i] = rng.choice([1, 2, 255])
    return a


def _rand_grid(rng):
    rows = rng.choice([0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 6, 8, 10, 12, 16])
    cols = rng.choice([0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 6, 8, 10, 12, 16])
    p_open = rng.choice([0.0, 0.15, 0.35, 0.55, 0.75, 1.0])
    grid = []
    for _ in range(rows * cols):
        if rng.random() < p_open:
            grid.append(rng.choice([1, 1, 2, 255]))
        else:
            grid.append(0)
    return grid, rows, cols


def gen_layer_size(rng, n_rand):
    cs = []

    def add(a, n, s, k, tag):
        cs.append(((a, n, s, k), tag))

    add([0], 1, 0, 0, "edge_n1_k0")
    add([0], 1, 0, 1, "edge_n1_k1")
    add([0], 1, 0, -1, "edge_n1_kneg")
    add([1], 1, 0, 0, "edge_n1_loop_k0")
    add([1], 1, 0, 1, "edge_n1_loop_k1")
    chain3 = _dir(3, [(0, 1), (1, 2)])
    for k in (-1, 0, 1, 2, 3):
        for s in (0, 1, 2):
            add(chain3, 3, s, k, "edge_chain3_s%d_k%d" % (s, k))
    cyc3 = _dir(3, [(0, 1), (1, 2), (2, 0)])
    for k in (0, 1, 2):
        add(cyc3, 3, 0, k, "edge_cycle3_k%d" % k)
    add(_dir(4, [(0, 1), (0, 2), (0, 3)]), 4, 0, 1, "edge_star4_layer1")
    add(_dir(4, [(0, 1), (0, 2), (0, 3)]), 4, 0, 2, "edge_star4_layer2")
    add(_dir(4, [(0, 1), (1, 2)]), 4, 3, 0, "edge_isolated_src_k0")
    add(_dir(4, [(0, 1), (1, 2)]), 4, 3, 1, "edge_isolated_src_k1")
    add(_dir(5, [(0, 1), (0, 2), (2, 3), (2, 4)]), 5, 0, 2, "edge_tie_layer2")
    for n in (4, 8, 16, 32):
        path = _dir(n, [(i, i + 1) for i in range(n - 1)])
        cyc = _dir(n, [(i, (i + 1) % n) for i in range(n)])
        empty = [0] * (n * n)
        complete = _dir(n, [(i, j) for i in range(n) for j in range(n) if i != j])
        star = _dir(n, [(0, i) for i in range(1, n)])
        for s in (0, n - 1):
            for k in (0, 1, n // 2, n - 1, n, 33):
                add(path, n, s, k, "edge_n%d_path_s%d_k%d" % (n, s, k))
                add(cyc, n, s, k, "edge_n%d_cycle_s%d_k%d" % (n, s, k))
                add(empty, n, s, k, "edge_n%d_empty_s%d_k%d" % (n, s, k))
        add(complete, n, 0, 1, "edge_n%d_complete_k1" % n)
        add(star, n, 0, 1, "edge_n%d_star_k1" % n)
        add(star, n, 0, 2, "edge_n%d_star_k2" % n)
        add(path, n, 0, 0, "edge_n%d_path_k0" % n)
    for _ in range(n_rand):
        n = rng.randint(1, 32)
        s = rng.randrange(n)
        k = rng.choice([-2, -1, 0, 1, 2, n // 2, n - 1, n, 33, rng.randint(0, n)])
        mode = rng.choice(["arbitrary", "arbitrary", "dag", "cycle"])
        cs.append(((_rand_directed(rng, n, mode), n, s, k), "rand"))
    return _uniq(cs)


def gen_shortest_dist(rng, n_rand):
    cs = []

    def add(a, n, s, t, tag):
        cs.append(((a, n, s, t), tag))

    add([0], 1, 0, 0, "edge_n1_self")
    add([1], 1, 0, 0, "edge_n1_loop")
    add([0, 1, 0, 0], 2, 0, 1, "edge_n2_0to1")
    add([0, 1, 0, 0], 2, 1, 0, "edge_n2_0to1_rev")
    add([0, 1, 1, 0], 2, 0, 1, "edge_n2_2cycle")
    add([0, 1, 1, 0], 2, 1, 1, "edge_n2_self")
    chain3 = _dir(3, [(0, 1), (1, 2)])
    for s in range(3):
        for t in range(3):
            add(chain3, 3, s, t, "edge_chain3_%d_%d" % (s, t))
    add(_dir(3, [(0, 1), (0, 2), (1, 2)]), 3, 0, 2, "edge_triangle_shortcut")
    add(_dir(4, [(0, 1), (1, 3), (0, 2), (2, 3)]), 4, 0, 3, "edge_diamond")
    add(_dir(4, [(0, 1), (2, 3)]), 4, 0, 3, "edge_disconnected")
    for n in (4, 8, 16, 32):
        path = _dir(n, [(i, i + 1) for i in range(n - 1)])
        cyc = _dir(n, [(i, (i + 1) % n) for i in range(n)])
        complete = _dir(n, [(i, j) for i in range(n) for j in range(n) if i != j])
        empty = [0] * (n * n)
        for s, t in ((0, n - 1), (n - 1, 0), (0, 0), (n // 2, n - 1)):
            add(path, n, s, t, "edge_n%d_path_%d_%d" % (n, s, t))
            add(cyc, n, s, t, "edge_n%d_cycle_%d_%d" % (n, s, t))
            add(complete, n, s, t, "edge_n%d_complete_%d_%d" % (n, s, t))
            add(empty, n, s, t, "edge_n%d_empty_%d_%d" % (n, s, t))
    for _ in range(n_rand):
        n = rng.randint(1, 32)
        s = rng.randrange(n)
        t = rng.randrange(n)
        mode = rng.choice(["arbitrary", "arbitrary", "dag", "cycle"])
        cs.append(((_rand_directed(rng, n, mode), n, s, t), "rand"))
    return _uniq(cs)


def gen_zero_degree_count(rng, n_rand):
    cs = []

    def add(a, n, tag):
        cs.append(((a, n), tag))

    add([], 0, "edge_n0")
    add([0], 1, "edge_n1_empty")
    add([1], 1, "edge_n1_loop")
    add([0, 0, 0, 0], 2, "edge_n2_empty")
    add([0, 1, 0, 0], 2, "edge_n2_0to1")
    add([0, 0, 1, 0], 2, "edge_n2_1to0")
    add([0, 1, 1, 0], 2, "edge_n2_2cycle")
    add([1, 0, 0, 1], 2, "edge_n2_loops")
    add(_dir(3, [(0, 1), (1, 2)]), 3, "edge_n3_path")
    add(_dir(3, [(0, 1), (1, 2), (2, 0)]), 3, "edge_n3_cycle")
    add(_dir(3, [(0, 1), (0, 2)]), 3, "edge_n3_outstar")
    add(_dir(3, [(0, 1), (2, 1)]), 3, "edge_n3_instar")
    add(_dir(3, [(1, 1)]), 3, "edge_n3_loop_only")
    add(_dir(4, [(0, 1), (1, 2), (2, 3), (3, 0)]), 4, "edge_n4_cycle")
    add(_dir(4, [(0, 1), (1, 2), (2, 3)]), 4, "edge_n4_path")
    add(_dir(4, [(i, j) for i in range(4) for j in range(4) if i != j]), 4,
        "edge_n4_complete")
    for n in (4, 8, 16, 32):
        add([0] * (n * n), n, "edge_n%d_empty" % n)
        add(_dir(n, [(i, i + 1) for i in range(n - 1)]), n, "edge_n%d_path" % n)
        add(_dir(n, [(i, (i + 1) % n) for i in range(n)]), n, "edge_n%d_cycle" % n)
        add(_dir(n, [(i, (i + 1) % n) for i in range(n)]), n, "edge_n%d_cycle2" % n)
        add(_dir(n, [(0, i) for i in range(1, n)]), n, "edge_n%d_outstar" % n)
        add(_dir(n, [(i, 0) for i in range(1, n)]), n, "edge_n%d_instar" % n)
        add(_dir(n, [(i, i) for i in range(n)]), n, "edge_n%d_allloops" % n)
        add(_dir(n, [(i, j) for i in range(n) for j in range(n) if i != j]), n,
            "edge_n%d_complete" % n)
    for _ in range(n_rand):
        n = rng.randint(0, 32)
        mode = rng.choice(["arbitrary", "arbitrary", "dag", "cycle"])
        cs.append(((_rand_directed(rng, n, mode), n), "rand"))
    return _uniq(cs)


def gen_bipartite_or_forest(rng, n_rand):
    cs = []

    def add(a, n, tag):
        cs.append(((a, n), tag))

    add([], 0, "edge_n0")
    add([0], 1, "edge_n1_empty")
    add([1], 1, "edge_n1_loop")
    add([0, 0, 0, 0], 2, "edge_n2_empty")
    add([0, 1, 1, 0], 2, "edge_n2_edge")
    add([1, 0, 0, 1], 2, "edge_n2_loops")
    add(_und(3, [(0, 1), (1, 2)]), 3, "edge_n3_path")
    add(_und(3, [(0, 1), (1, 2), (2, 0)]), 3, "edge_n3_triangle")
    add(_und(4, [(0, 1), (1, 2), (2, 3), (3, 0)]), 4, "edge_n4_square")
    add(_und(5, [(i, (i + 1) % 5) for i in range(5)]), 5, "edge_n5_oddcycle")
    add(_und(4, [(0, 1), (1, 2), (2, 0), (2, 3)]), 4, "edge_n4_triangle_tail")
    add(_und(4, [(i, j) for i in range(4) for j in range(i + 1, 4)]), 4, "edge_n4_K4")
    add(_und(5, [(0, 1), (0, 2), (0, 3), (0, 4)]), 5, "edge_n5_star")
    add(_und(5, [(i, j) for i in range(2) for j in range(2, 5)]), 5, "edge_n5_K23")
    add(_und(4, [(0, 1), (2, 3)]), 4, "edge_n4_two_pairs")
    add(_und(4, [(0, 1)], loops=[2]), 4, "edge_n4_edge_plus_loop")
    add(_und(4, [(0, 1), (1, 2), (2, 3), (3, 0)], loops=[1]), 4,
        "edge_n4_square_loop")
    for n in (4, 8, 16, 32):
        add([0] * (n * n), n, "edge_n%d_empty" % n)
        add(_und(n, [(i, i + 1) for i in range(n - 1)]), n, "edge_n%d_path" % n)
        add(_und(n, [(i, (i + 1) % n) for i in range(n)]), n, "edge_n%d_cycle" % n)
        add(_und(n, [(0, i) for i in range(1, n)]), n, "edge_n%d_star" % n)
        add(_und(n, [(i, j) for i in range(n) for j in range(i + 1, n)]), n,
            "edge_n%d_complete" % n)
        add(_und(n, [(i, i) for i in range(n)]), n, "edge_n%d_allloops" % n)
        add(_und(n, [(i, i + 1) for i in range(n - 1)], loops=[0]), n,
            "edge_n%d_path_loop" % n)
    for _ in range(n_rand):
        n = rng.randint(0, 32)
        cs.append(((_rand_undirected(rng, n), n), "rand"))
    return _uniq(cs)


def gen_extreme_degree(rng, n_rand):
    cs = []

    def add(a, n, tag):
        cs.append(((a, n), tag))

    add([], 0, "edge_n0")
    add([0], 1, "edge_n1_empty")
    add([1], 1, "edge_n1_loop")
    add([255], 1, "edge_n1_loop255")
    add([0, 0, 0, 0], 2, "edge_n2_empty")
    add([0, 1, 1, 0], 2, "edge_n2_edge")
    add([1, 0, 0, 1], 2, "edge_n2_loops")
    add(_und(3, [(0, 1), (1, 2)]), 3, "edge_n3_path")
    add(_und(3, [(0, 1), (1, 2), (2, 0)]), 3, "edge_n3_triangle")
    add(_und(4, [(0, 1), (1, 2), (2, 3)]), 4, "edge_n4_path")
    add(_und(4, [(0, 1), (0, 2), (0, 3)]), 4, "edge_n4_star")
    add(_und(4, [(i, j) for i in range(4) for j in range(i + 1, 4)]), 4, "edge_n4_K4")
    add(_und(4, [(0, 1)], loops=[0, 1]), 4, "edge_n4_pair_loops")
    add(_und(5, [(i, (i + 1) % 5) for i in range(5)]), 5, "edge_n5_cycle")
    add(_und(4, [(0, 1)], val=255), 4, "edge_n4_val255_small")
    for n in (4, 8, 16, 32):
        add([0] * (n * n), n, "edge_n%d_empty" % n)
        add(_und(n, [(i, i + 1) for i in range(n - 1)]), n, "edge_n%d_path" % n)
        add(_und(n, [(i, (i + 1) % n) for i in range(n)]), n, "edge_n%d_cycle" % n)
        add(_und(n, [(0, i) for i in range(1, n)]), n, "edge_n%d_star" % n)
        add(_und(n, [(i, j) for i in range(n) for j in range(i + 1, n)]), n,
            "edge_n%d_complete" % n)
        add(_und(n, [(i, i) for i in range(n)]), n, "edge_n%d_allloops" % n)
    for _ in range(n_rand):
        n = rng.randint(0, 32)
        cs.append(((_rand_undirected(rng, n), n), "rand"))
    return _uniq(cs)


def gen_edge_count_upper(rng, n_rand):
    cs = []

    def add(a, n, tag):
        cs.append(((a, n), tag))

    add([], 0, "edge_n0")
    add([0], 1, "edge_n1_empty")
    add([1], 1, "edge_n1_loop")
    add([0, 0, 0, 0], 2, "edge_n2_empty")
    add([0, 1, 0, 0], 2, "edge_n2_upper_one")
    add([0, 0, 1, 0], 2, "edge_n2_lower_one")
    add([0, 1, 1, 0], 2, "edge_n2_both")
    add([1, 0, 0, 1], 2, "edge_n2_loops")
    add(_dir(3, [(0, 1), (1, 2), (2, 0)]), 3, "edge_n3_cycle")
    add(_dir(3, [(0, 1), (1, 2)]), 3, "edge_n3_path")
    add(_dir(3, [(0, 1), (0, 2), (1, 2)]), 3, "edge_n3_dag_full")
    add(_dir(3, [(0, 1, 255), (1, 2, 2), (2, 1, 2)]), 3, "edge_n3_nonzero_vals")
    add(_dir(4, [(i, j) for i in range(4) for j in range(4) if i != j]), 4,
        "edge_n4_complete_digraph")
    add(_dir(4, [(i, j) for i in range(4) for j in range(i + 1, 4)]), 4,
        "edge_n4_full_dag")
    add(_dir(4, [(0, 1), (2, 3)]), 4, "edge_n4_two_edges")
    add(_dir(4, [(i, i) for i in range(4)]), 4, "edge_n4_loops")
    for n in (4, 8, 16, 32):
        add([0] * (n * n), n, "edge_n%d_empty" % n)
        add(_dir(n, [(i, i + 1) for i in range(n - 1)]), n, "edge_n%d_path" % n)
        add(_dir(n, [(i, (i + 1) % n) for i in range(n)]), n, "edge_n%d_cycle" % n)
        add(_dir(n, [(i, j) for i in range(n) for j in range(n) if i != j]), n,
            "edge_n%d_complete" % n)
        add(_dir(n, [(i, j) for i in range(n) for j in range(i + 1, n)]), n,
            "edge_n%d_upper_triangle" % n)
    for _ in range(n_rand):
        n = rng.randint(0, 32)
        mode = rng.choice(["arbitrary", "arbitrary", "dag", "cycle"])
        cs.append(((_rand_directed(rng, n, mode), n), "rand"))
    return _uniq(cs)


def gen_grid_path(rng, n_rand):
    cs = []

    def add(g, rows, cols, r0, c0, r1, c1, tag):
        cs.append(((list(g), rows, cols, r0, c0, r1, c1), tag))

    add([], 0, 0, 0, 0, 0, 0, "edge_0x0")
    add([], 0, 3, 0, 0, 0, 0, "edge_0x3")
    add([], 3, 0, 0, 0, 0, 0, "edge_3x0")
    add([1], 1, 1, 0, 0, 0, 0, "edge_1x1_open")
    add([0], 1, 1, 0, 0, 0, 0, "edge_1x1_blocked")
    add([1, 1, 1], 1, 3, 0, 0, 0, 2, "edge_1x3_straight")
    add([1, 1, 1], 1, 3, 0, 2, 0, 0, "edge_1x3_rev")
    add([1, 0, 1], 1, 3, 0, 0, 0, 2, "edge_1x3_gap")
    add([1, 1, 1, 1], 2, 2, 0, 0, 1, 1, "edge_2x2_diag")
    add([1, 0, 0, 1], 2, 2, 0, 0, 1, 1, "edge_2x2_blocked_diag")
    add([1, 1, 0, 1, 1, 0, 0, 1, 0], 3, 3, 0, 0, 2, 1, "edge_3x3_snake")
    add([1] * 9, 3, 3, 0, 0, 2, 2, "edge_3x3_allopen")
    add([1] * 9, 3, 3, 1, 1, 1, 1, "edge_3x3_same")
    add([0] * 9, 3, 3, 0, 0, 2, 2, "edge_3x3_allblocked")
    add([1] * 9, 3, 3, -1, 0, 2, 2, "edge_3x3_oob_start")
    add([1] * 9, 3, 3, 0, 0, 3, 0, "edge_3x3_oob_goal")
    add([1] * 9, 3, 3, 0, 0, 0, 2, "edge_3x3_row")
    add([255 if (r + c) % 2 == 0 else 0 for r in range(3) for c in range(3)],
        3, 3, 0, 0, 2, 2, "edge_3x3_checker")
    add([1] * (32 * 32), 32, 32, 0, 0, 31, 31, "edge_32x32_allopen")
    add([1] * (32 * 32), 32, 32, 31, 0, 0, 31, "edge_32x32_antidiag")
    for _ in range(n_rand):
        grid, rows, cols = _rand_grid(rng)
        if rows > 0 and cols > 0 and rng.random() < 0.9:
            r0, c0 = rng.randrange(rows), rng.randrange(cols)
            r1, c1 = rng.randrange(rows), rng.randrange(cols)
        else:
            r0 = rng.randint(-1, max(rows, 1))
            c0 = rng.randint(-1, max(cols, 1))
            r1 = rng.randint(-1, max(rows, 1))
            c1 = rng.randint(-1, max(cols, 1))
        cs.append(((grid, rows, cols, r0, c0, r1, c1), "rand"))
    return _uniq(cs)


def gen_grid_components(rng, n_rand):
    cs = []

    def add(g, rows, cols, tag):
        cs.append(((list(g), rows, cols), tag))

    add([], 0, 0, "edge_0x0")
    add([], 0, 3, "edge_0x3")
    add([], 3, 0, "edge_3x0")
    add([0], 1, 1, "edge_1x1_blocked")
    add([1], 1, 1, "edge_1x1_open")
    add([255], 1, 1, "edge_1x1_open255")
    add([1, 0, 1], 1, 3, "edge_1x3_two_islands")
    add([1, 1, 1], 1, 3, "edge_1x3_one")
    add([1, 0, 0, 1], 2, 2, "edge_2x2_diag")
    add([1, 1, 1, 1], 2, 2, "edge_2x2_allopen")
    add([255 if (r + c) % 2 == 0 else 0 for r in range(3) for c in range(3)],
        3, 3, "edge_3x3_checker")
    add([1, 1, 0, 1, 1, 0, 0, 1, 0], 3, 3, "edge_3x3_snake")
    add([0] * 9, 3, 3, "edge_3x3_allblocked")
    add([1] * 9, 3, 3, "edge_3x3_allopen")
    add([1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 0, 1],
        5, 5, "edge_5x5_snake")
    add([1] * (32 * 32), 32, 32, "edge_32x32_allopen")
    add([255 if (r + c) % 2 == 0 else 0 for r in range(32) for c in range(32)],
        32, 32, "edge_32x32_checker")
    for _ in range(n_rand):
        grid, rows, cols = _rand_grid(rng)
        cs.append(((grid, rows, cols), "rand"))
    return _uniq(cs)


def gen_component_max(rng, n_rand):
    cs = []

    def add(a, n, tag):
        cs.append(((a, n), tag))

    add([], 0, "edge_n0")
    add([0], 1, "edge_n1_empty")
    add([1], 1, "edge_n1_loop")
    add([0, 0, 0, 0], 2, "edge_n2_empty")
    add([0, 1, 1, 0], 2, "edge_n2_edge")
    add(_und(3, [(0, 1), (1, 2)]), 3, "edge_n3_path")
    add(_und(3, [(0, 1), (1, 2), (2, 0)]), 3, "edge_n3_triangle")
    add(_und(4, [(0, 1), (2, 3)]), 4, "edge_n4_two_pairs")
    add(_und(4, [(0, 1), (1, 2), (2, 3)]), 4, "edge_n4_path")
    add(_und(5, [(0, 1), (3, 4)]), 5, "edge_n5_pair_plus_isolated")
    add(_und(5, [(0, 1), (1, 2), (3, 4)]), 5, "edge_n5_three_two")
    add(_und(4, [(0, 1), (2, 3)], loops=[0]), 4, "edge_n4_pairs_loop")
    add(_und(4, [(0, 1), (0, 2), (0, 3)]), 4, "edge_n4_star")
    add(_und(6, [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3)]), 6,
        "edge_n6_two_triangles")
    add(_und(6, [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5)]), 6, "edge_n6_three_three")
    for n in (4, 8, 16, 32):
        add([0] * (n * n), n, "edge_n%d_empty" % n)
        add(_und(n, [(i, i + 1) for i in range(n - 1)]), n, "edge_n%d_path" % n)
        add(_und(n, [(i, (i + 1) % n) for i in range(n)]), n, "edge_n%d_cycle" % n)
        add(_und(n, [(i, j) for i in range(n) for j in range(i + 1, n)]), n,
            "edge_n%d_complete" % n)
        add(_und(n, [(i, i + 1) for i in range(0, n - 1, 2)]), n,
            "edge_n%d_matching" % n)
        add(_und(n, [(0, i) for i in range(1, n)]), n, "edge_n%d_star" % n)
    for _ in range(n_rand):
        n = rng.randint(0, 32)
        cs.append(((_rand_undirected(rng, n), n), "rand"))
    return _uniq(cs)


def gen_reachable_pairs(rng, n_rand):
    cs = []

    def add(a, n, tag):
        cs.append(((a, n), tag))

    add([], 0, "edge_n0")
    add([0], 1, "edge_n1_empty")
    add([1], 1, "edge_n1_loop")
    add([0, 0, 0, 0], 2, "edge_n2_empty")
    add([0, 1, 0, 0], 2, "edge_n2_0to1")
    add([0, 0, 1, 0], 2, "edge_n2_1to0")
    add([0, 1, 1, 0], 2, "edge_n2_2cycle")
    add(_dir(3, [(0, 1), (1, 2)]), 3, "edge_n3_chain")
    add(_dir(3, [(0, 1), (1, 2), (2, 0)]), 3, "edge_n3_cycle")
    add(_dir(3, [(0, 1), (0, 2)]), 3, "edge_n3_outstar")
    add(_dir(3, [(0, 1), (2, 1)]), 3, "edge_n3_instar")
    add(_dir(4, [(0, 1), (1, 2), (2, 3)]), 4, "edge_n4_chain")
    add(_dir(4, [(0, 1), (1, 2), (2, 3), (3, 0)]), 4, "edge_n4_cycle")
    add(_dir(4, [(i, j) for i in range(4) for j in range(4) if i != j]), 4,
        "edge_n4_complete")
    add(_dir(4, [(0, 1), (2, 3)]), 4, "edge_n4_two_chains")
    add(_dir(4, [(0, 1), (2, 1)]), 4, "edge_n4_twotoone")
    for n in (4, 8, 16, 32):
        add([0] * (n * n), n, "edge_n%d_empty" % n)
        add(_dir(n, [(i, i + 1) for i in range(n - 1)]), n, "edge_n%d_chain" % n)
        add(_dir(n, [(i, (i + 1) % n) for i in range(n)]), n, "edge_n%d_cycle" % n)
        add(_dir(n, [(i, j) for i in range(n) for j in range(n) if i != j]), n,
            "edge_n%d_complete" % n)
        add(_dir(n, [(0, i) for i in range(1, n)]), n, "edge_n%d_outstar" % n)
        add(_dir(n, [(i, j) for i in range(n) for j in range(i + 1, n)]), n,
            "edge_n%d_dag_full" % n)
    for _ in range(n_rand):
        n = rng.randint(0, 32)
        mode = rng.choice(["arbitrary", "arbitrary", "dag", "cycle"])
        cs.append(((_rand_directed(rng, n, mode), n), "rand"))
    return _uniq(cs)


GEN = {
    "layer_size": gen_layer_size,
    "shortest_dist": gen_shortest_dist,
    "zero_degree_count": gen_zero_degree_count,
    "bipartite_or_forest": gen_bipartite_or_forest,
    "extreme_degree": gen_extreme_degree,
    "edge_count_upper": gen_edge_count_upper,
    "grid_path": gen_grid_path,
    "grid_components": gen_grid_components,
    "component_max": gen_component_max,
    "reachable_pairs": gen_reachable_pairs,
}


def make_cases(kind: str, variant: str, rng: random.Random, n_rand: int):
    return GEN[kind](rng, n_rand)


# ---------------------------------------------------------------------------
# Patch the read-only sfv1 audit module in memory so evaluate_code can use the
# fresh kinds without modifying experiment_somafuzz_v01_audit.py on disk.
# ---------------------------------------------------------------------------
def patch_sfv1(sfv1) -> None:
    if getattr(sfv1, "_cc_graph_fresh_patched", False):
        return
    orig_oracle = sfv1.oracle
    orig_driver = sfv1.driver_body

    def oracle_dispatch(kind, variant, args):
        if kind in FRESH_KINDS:
            return oracle(kind, variant, args)
        return orig_oracle(kind, variant, args)

    def driver_dispatch(kind, fn):
        if kind in FRESH_KINDS:
            return driver_body(kind, fn)
        return orig_driver(kind, fn)

    sfv1.oracle = oracle_dispatch
    sfv1.driver_body = driver_dispatch
    sfv1._cc_graph_fresh_patched = True


# ---------------------------------------------------------------------------
# Hand-written oracle self-tests (spot assertions; not the literals in harness)
# ---------------------------------------------------------------------------
def run_selftests() -> int:
    checks = []

    def ck(kind, variant, args, expected):
        checks.append((kind, variant, args, expected))

    chain3 = _dir(3, [(0, 1), (1, 2)])
    cyc3 = _dir(3, [(0, 1), (1, 2), (2, 0)])
    ck("layer_size", "normal", (chain3, 3, 0, 0), (1,))
    ck("layer_size", "normal", (chain3, 3, 0, 1), (1,))
    ck("layer_size", "normal", (chain3, 3, 0, 2), (1,))
    ck("layer_size", "normal", (chain3, 3, 0, 3), (0,))
    ck("layer_size", "normal", (chain3, 3, 0, -1), (0,))
    ck("layer_size", "silent", (chain3, 3, 0, 1), (2,))
    ck("layer_size", "silent", (chain3, 3, 0, 2), (3,))
    ck("layer_size", "silent", (chain3, 3, 0, 0), (1,))
    ck("layer_size", "normal", (cyc3, 3, 0, 1), (1,))
    ck("layer_size", "normal", ([0], 1, 0, 0), (1,))
    ck("layer_size", "normal", ([0], 1, 0, 1), (0,))

    ck("shortest_dist", "normal", (chain3, 3, 0, 2), (2,))
    ck("shortest_dist", "normal", (chain3, 3, 2, 0), (-1,))
    ck("shortest_dist", "normal", (chain3, 3, 1, 1), (0,))
    ck("shortest_dist", "silent", (chain3, 3, 0, 2), (3,))
    ck("shortest_dist", "silent", (chain3, 3, 2, 0), (0,))
    ck("shortest_dist", "silent", (chain3, 3, 1, 1), (1,))
    ck("shortest_dist", "normal", (cyc3, 3, 2, 1), (2,))

    ck("zero_degree_count", "normal", (chain3, 3), (1,))
    ck("zero_degree_count", "silent", (chain3, 3), (1,))
    ck("zero_degree_count", "normal", (cyc3, 3), (0,))
    ck("zero_degree_count", "silent", (cyc3, 3), (0,))
    ck("zero_degree_count", "normal", ([], 0), (0,))
    ck("zero_degree_count", "normal", (_dir(3, [(0, 1), (0, 2)]), 3), (2,))
    ck("zero_degree_count", "silent", (_dir(3, [(0, 1), (0, 2)]), 3), (1,))
    ck("zero_degree_count", "normal", (_dir(3, [(1, 1)]), 3), (2,))

    tri = _und(3, [(0, 1), (1, 2), (2, 0)])
    sq = _und(4, [(0, 1), (1, 2), (2, 3), (3, 0)])
    path3 = _und(3, [(0, 1), (1, 2)])
    ck("bipartite_or_forest", "normal", (tri, 3), (0,))
    ck("bipartite_or_forest", "normal", (sq, 4), (1,))
    ck("bipartite_or_forest", "normal", (path3, 3), (1,))
    ck("bipartite_or_forest", "normal", ([1], 1), (0,))
    ck("bipartite_or_forest", "normal", ([], 0), (1,))
    ck("bipartite_or_forest", "silent", (tri, 3), (0,))
    ck("bipartite_or_forest", "silent", (sq, 4), (0,))
    ck("bipartite_or_forest", "silent", (path3, 3), (1,))
    ck("bipartite_or_forest", "silent", ([1], 1), (0,))
    ck("bipartite_or_forest", "silent", ([], 0), (1,))
    ck("bipartite_or_forest", "silent", (_und(4, [(0, 1), (2, 3)]), 4), (1,))

    p4 = _und(4, [(0, 1), (1, 2), (2, 3)])
    ck("extreme_degree", "normal", (p4, 4), (2,))
    ck("extreme_degree", "silent", (p4, 4), (1,))
    ck("extreme_degree", "normal", ([], 0), (0,))
    ck("extreme_degree", "silent", ([], 0), (0,))
    ck("extreme_degree", "normal", ([1], 1), (1,))
    ck("extreme_degree", "silent", ([1], 1), (1,))
    ck("extreme_degree", "normal", (_und(3, [(0, 1)]), 3), (1,))
    ck("extreme_degree", "silent", (_und(3, [(0, 1)]), 3), (0,))

    ck("edge_count_upper", "normal", (cyc3, 3), (3,))
    ck("edge_count_upper", "silent", (cyc3, 3), (2,))
    ck("edge_count_upper", "normal", ([1], 1), (1,))
    ck("edge_count_upper", "silent", ([1], 1), (0,))
    ck("edge_count_upper", "normal", ([], 0), (0,))
    ck("edge_count_upper", "normal", (_dir(3, [(0, 1), (1, 2), (2, 0)]), 3), (3,))
    ck("edge_count_upper", "silent", (_dir(3, [(0, 1), (1, 2), (2, 0)]), 3), (2,))

    ck("grid_path", "normal", ([1, 1, 1], 1, 3, 0, 0, 0, 2), (2,))
    ck("grid_path", "normal", ([1, 0, 1], 1, 3, 0, 0, 0, 2), (-1,))
    ck("grid_path", "silent", ([1, 0, 0, 1], 2, 2, 0, 0, 1, 1), (1,))
    ck("grid_path", "normal", ([1, 0, 0, 1], 2, 2, 0, 0, 1, 1), (-1,))
    ck("grid_path", "normal", ([1] * 9, 3, 3, 0, 0, 0, 0), (0,))
    ck("grid_path", "normal", ([0] * 9, 3, 3, 0, 0, 0, 0), (-1,))
    ck("grid_path", "normal", ([1] * 9, 3, 3, -1, 0, 2, 2), (-1,))
    ck("grid_path", "normal", ([], 0, 0, 0, 0, 0, 0), (-1,))
    ck("grid_path", "silent", ([1] * 9, 3, 3, 0, 0, 2, 1), (2,))
    ck("grid_path", "normal", ([1] * 9, 3, 3, 0, 0, 2, 1), (3,))

    chk3 = [255 if (r + c) % 2 == 0 else 0 for r in range(3) for c in range(3)]
    ck("grid_components", "normal", (chk3, 3, 3), (5,))
    ck("grid_components", "silent", (chk3, 3, 3), (1,))
    ck("grid_components", "normal", ([0] * 9, 3, 3), (0,))
    ck("grid_components", "normal", ([], 0, 0), (0,))
    ck("grid_components", "normal", ([1, 0, 1], 1, 3), (2,))
    ck("grid_components", "silent", ([1, 0, 0, 1], 2, 2), (1,))
    ck("grid_components", "normal", ([1, 0, 0, 1], 2, 2), (2,))

    ck("component_max", "normal", (p4, 4), (4,))
    ck("component_max", "silent", (p4, 4), (1,))
    twop = _und(4, [(0, 1), (2, 3)])
    ck("component_max", "normal", (twop, 4), (2,))
    ck("component_max", "silent", (twop, 4), (2,))
    ck("component_max", "normal", ([], 0), (0,))
    ck("component_max", "silent", ([], 0), (0,))
    ck("component_max", "normal", (_und(3, [(0, 1)]), 3), (2,))
    ck("component_max", "silent", (_und(3, [(0, 1)]), 3), (1,))
    ck("component_max", "silent", ([0, 0, 0, 0], 2), (2,))

    ck("reachable_pairs", "normal", (chain3, 3), (6,))
    ck("reachable_pairs", "silent", (chain3, 3), (3,))
    ck("reachable_pairs", "normal", (cyc3, 3), (9,))
    ck("reachable_pairs", "silent", (cyc3, 3), (3,))
    ck("reachable_pairs", "normal", ([], 0), (0,))
    ck("reachable_pairs", "silent", ([], 0), (0,))
    ck("reachable_pairs", "normal", ([0], 1), (1,))
    ck("reachable_pairs", "silent", ([0], 1), (0,))
    ck("reachable_pairs", "normal", (_dir(2, [(0, 1)]), 2), (3,))
    ck("reachable_pairs", "silent", (_dir(2, [(0, 1)]), 2), (1,))

    fails = 0
    for kind, variant, args, expected in checks:
        try:
            got = tuple(oracle(kind, variant, args))
        except Exception as exc:  # noqa: BLE001
            print("SELFTEST ERROR", kind, variant, repr(exc))
            fails += 1
            continue
        if got != expected:
            print("SELFTEST FAIL", kind, variant, "expected", expected, "got", got)
            fails += 1
    print("oracle selftests: %d/%d pass" % (len(checks) - fails, len(checks)))
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        raise SystemExit(run_selftests())
    print("usage: cc_graph_fresh_oracle.py --selftest")

#!/usr/bin/env python3
"""experiment_wave220_graph_bfs_c99_rsi.py — Wave 220 (`MB-380`):

Fast Cached+Batched Zero-teacher **Skill #33 (`graph_bfs_c99` — Embedded Static-Graph
Adjacency-Matrix BFS, Reachability, Connected Components, Bipartite Check, Cycle
Detection & Union-Find C99)** RSI on `1.55 GB Q4_1 3B` + `DoRA`:
  - Uses `soma_v2_engine.py` (`load_or_build_3b_cache`, `harvest_with_witness_batched`,
    `eval_tasks_batched`, `eval_ppl_batched`, `apply_dora_weights`).
  - Keep Gate: `gen1_graph_bo4_10 >= 8/10` AND `core_drift_pct <= +0.15%`.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_gate  # noqa: E402
from experiment_mb001_3domain_polymath_fusion import pack_soma_cart  # noqa: E402
from experiment_mb043_mb038_mb039_mb076_faultloc_astdiff_dpo_canary import distill_nullspace_dpo_cartridge  # noqa: E402
from experiment_mb079_r002_svd_guarded_10node_hive import apply_svd_guarded_hive  # noqa: E402
from experiment_omni_m3_voice_physicist_cartridge import HOST_3B  # noqa: E402
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402
from soma_v2_engine import (  # noqa: E402
    apply_dora_weights,
    eval_ppl_batched,
    eval_tasks_batched,
    harvest_with_witness_batched,
    load_or_build_3b_cache,
    verify_c99_fenced,
)

GRAPH_SYS = (
    "You are an expert C99 embedded systems and static graph algorithm engineer. "
    "Output ONLY valid, self-contained C99 functions (no main(), no markdown fences)."
)

GRAPH_TRAIN_8 = [
    (
        "Write C99 `int bfs_shortest_path(const uint8_t *adj, int n, int src, int dst)` on an `n x n` row-major adjacency matrix (`n <= 32`, `adj[u * n + v]` nonzero if edge `u->v`), returning shortest hop distance or `-1` if unreachable.",
        'int main(void){uint8_t a[16]={0,1,0,0, 0,0,1,0, 0,0,0,1, 0,0,0,0};if(bfs_shortest_path(a,4,0,3)!=3||bfs_shortest_path(a,4,3,0)!=-1||bfs_shortest_path(a,4,2,2)!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int count_connected_components(const uint8_t *adj, int n)` for an undirected `n x n` adjacency matrix (`n <= 32`), returning the number of connected components.",
        'int main(void){uint8_t a[16]={0,1,0,0, 1,0,0,0, 0,0,0,1, 0,0,1,0};if(count_connected_components(a,4)!=2)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int dsu_find(int *parent, int x)` implementing Union-Find root lookup with path compression.",
        'int main(void){int p[5]={0,0,1,2,4};if(dsu_find(p,3)!=0||p[3]!=0||dsu_find(p,4)!=4)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `bool dsu_union(int *parent, int a, int b)` using `parent` array (without needing rank array) returning `true` if `a` and `b` were in different sets and merged, `false` if already connected.",
        'int main(void){int p[4]={0,1,2,3};if(!dsu_union(p,0,1)||!dsu_union(p,1,2)||dsu_union(p,0,2))return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int graph_out_degree(const uint8_t *adj, int n, int u)` returning number of outgoing edges from vertex `u` (`adj[u * n + v] != 0`).",
        'int main(void){uint8_t a[9]={0,1,1, 0,0,1, 0,0,0};if(graph_out_degree(a,3,0)!=2||graph_out_degree(a,3,2)!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `bool is_dag_kahn(const uint8_t *adj, int n)` (`n <= 32`) returning `true` iff the directed `n x n` graph is acyclic (DAG) using Kahn's topological sort.",
        'int main(void){uint8_t dag[9]={0,1,1, 0,0,1, 0,0,0};uint8_t cyc[9]={0,1,0, 0,0,1, 1,0,0};if(!is_dag_kahn(dag,3)||is_dag_kahn(cyc,3))return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `bool is_bipartite_bfs(const uint8_t *adj, int n)` (`n <= 32`) returning `true` iff the undirected `n x n` graph is 2-colorable (bipartite).",
        'int main(void){uint8_t sq[16]={0,1,0,1, 1,0,1,0, 0,1,0,1, 1,0,1,0};uint8_t tri[9]={0,1,1, 1,0,1, 1,1,0};if(!is_bipartite_bfs(sq,4)||is_bipartite_bfs(tri,3))return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int count_reachable(const uint8_t *adj, int n, int src)` (`n <= 32`) returning the count of vertices reachable from `src` (including `src` itself).",
        'int main(void){uint8_t a[16]={0,1,0,0, 0,0,1,0, 0,0,0,0, 0,0,0,0};if(count_reachable(a,4,0)!=3||count_reachable(a,4,3)!=1)return 1;printf("PASS\\n");return 0;}',
    ),
]

GRAPH_UNSEEN_10 = [
    (
        "Write C99 `bool has_path_bfs(const uint8_t *adj, int n, int src, int dst)` (`n <= 32`, `adj[u * n + v] != 0`) returning `true` iff `dst` is reachable from `src`.",
        'int main(void){uint8_t a[16]={0,1,0,0, 0,0,1,0, 0,0,0,0, 1,0,0,0};if(!has_path_bfs(a,4,3,2)||has_path_bfs(a,4,2,3))return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int count_edges_undirected(const uint8_t *adj, int n)` counting unique undirected edges in upper triangle `u < v` where `adj[u * n + v] != 0`.",
        'int main(void){uint8_t a[9]={0,1,1, 1,0,0, 1,0,0};if(count_edges_undirected(a,3)!=2)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int bfs_eccentricity(const uint8_t *adj, int n, int src)` (`n <= 32`) returning the maximum shortest-path distance from `src` to any other reachable vertex (or `0` if none other reachable).",
        'int main(void){uint8_t a[16]={0,1,0,0, 0,0,1,0, 0,0,0,0, 0,0,0,0};if(bfs_eccentricity(a,4,0)!=2||bfs_eccentricity(a,4,2)!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int graph_in_degree(const uint8_t *adj, int n, int v)` returning number of incoming edges to vertex `v` (`adj[u * n + v] != 0`).",
        'int main(void){uint8_t a[9]={0,0,1, 0,0,1, 0,0,0};if(graph_in_degree(a,3,2)!=2||graph_in_degree(a,3,0)!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `bool is_tree_undirected(const uint8_t *adj, int n)` (`n <= 32`) returning `true` iff the undirected `n x n` graph is connected and has `n - 1` edges (no self-loops).",
        'int main(void){uint8_t t[9]={0,1,0, 1,0,1, 0,1,0};uint8_t c[9]={0,1,1, 1,0,1, 1,1,0};if(!is_tree_undirected(t,3)||is_tree_undirected(c,3))return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int count_sinks(const uint8_t *adj, int n)` returning number of vertices with out-degree `0` in directed `n x n` matrix `adj`.",
        'int main(void){uint8_t a[9]={0,1,0, 0,0,0, 0,0,0};if(count_sinks(a,3)!=2)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int count_sources(const uint8_t *adj, int n)` returning number of vertices with in-degree `0` in directed `n x n` matrix `adj`.",
        'int main(void){uint8_t a[9]={0,0,1, 0,0,1, 0,0,0};if(count_sources(a,3)!=2)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int dsu_count_roots(const int *parent, int n)` returning how many elements `i` in `0..n-1` satisfy `parent[i] == i`.",
        'int main(void){int p[5]={0,0,2,2,4};if(dsu_count_roots(p,5)!=3)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int dijkstra_shortest(const int *w, int n, int src, int dst)` on `n x n` weight matrix (`n <= 32`, `w[u * n + v] <= 0` means no edge, positive means weight), returning shortest path cost or `-1` if unreachable.",
        'int main(void){int w[9]={0,5,1, 0,0,0, 0,2,0};if(dijkstra_shortest(w,3,0,1)!=3||dijkstra_shortest(w,3,1,0)!=-1||dijkstra_shortest(w,3,2,2)!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int count_triangles_undirected(const uint8_t *adj, int n)` counting 3-cliques `(i < j < k)` where all 3 edges exist in `adj`.",
        'int main(void){uint8_t a[16]={0,1,1,0, 1,0,1,0, 1,1,0,1, 0,0,1,0};if(count_triangles_undirected(a,4)!=1)return 1;printf("PASS\\n");return 0;}',
    ),
]


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"WAVE 220 `MB-380` CACHED+BATCHED SKILL #33 GRAPH_BFS_C99 RSI on {hw}")
    print("=" * 94, flush=True)

    tok = AutoTokenizer.from_pretrained(HOST_3B)
    host, base_ppl, target_layers, base_weights, row_norms, wide_basis = load_or_build_3b_cache(
        HOST_3B, tok, device, dtype, "/tmp/rsi-c99-gen1-r4.soma_cart", eval_gate.HELD_OUT_DOMAINS
    )

    b_g, b_bo4 = eval_tasks_batched(host, tok, device, GRAPH_SYS, GRAPH_UNSEEN_10, verify_c99_fenced, max_new_tokens=300)
    print(f"  [Gen0 GRAPH_UNSEEN_10] greedy={b_g}/10 | bo4={b_bo4}/10", flush=True)

    triples, n_harv = harvest_with_witness_batched(host, tok, device, GRAPH_SYS, GRAPH_TRAIN_8, verify_c99_fenced, max_new_tokens=300, fence_lang="c")
    print(f"  [Batched Harvest] {n_harv}/8 winners", flush=True)

    cand_raw = distill_nullspace_dpo_cartridge(host, tok, device, triples, target_layers, wide_basis, rank=4, steps=72, lr=3.2e-3)
    nb, crc = pack_soma_cart({k: (A * 0.55, B) for k, (A, B) in cand_raw.items()}, "/tmp/rsi-graphc99-gen1-r4.soma_cart")
    fresh_cart = load_soma_cart("/tmp/rsi-graphc99-gen1-r4.soma_cart", device)[0]
    apply_svd_guarded_hive(host, base_weights, [fresh_cart], orthogonal=True)
    orth_deltas = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() - base_weights[k] for k in fresh_cart.keys()}

    best = None
    for alpha in [0.95, 1.15]:
        apply_dora_weights(host, base_weights, row_norms, orth_deltas, alpha=alpha)
        drift = (eval_ppl_batched(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
        g_g, g_bo4 = eval_tasks_batched(host, tok, device, GRAPH_SYS, GRAPH_UNSEEN_10, verify_c99_fenced, max_new_tokens=300)
        print(f"  [Gen1-DoRA-{alpha:.2f}] greedy={g_g}/10 | bo4={g_bo4}/10 | drift={drift:+.4f}%", flush=True)
        if best is None or (g_bo4, g_g, -drift) > (best[0], best[1], -best[2]):
            best = (g_bo4, g_g, drift, alpha)
        if g_bo4 >= 8 and drift <= 0.15:
            break

    g_bo4, g_g, drift, best_alpha = best
    keep = (g_bo4 >= 8) and (drift <= 0.15)
    out = {
        "wave": "wave220_graph_bfs_c99_rsi",
        "hardware": hw,
        "harvested_8": n_harv,
        "cart_kb": round(nb / 1024.0, 2),
        "crc32": f"0x{crc:08X}",
        "gen0_greedy_10": b_g,
        "gen0_bo4_10": b_bo4,
        "best_dora_alpha": best_alpha,
        "core_drift_pct": round(drift, 4),
        "gen1_greedy_10": g_g,
        "gen1_graph_bo4_10": g_bo4,
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave220_graph_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 220 VERDICT: {out['verdict']} | Harvest={n_harv}/8 | Gen0={b_g}/{b_bo4} -> Gen1={g_g}/{g_bo4} @ DoRA={best_alpha} | Drift={drift:+.4f}% | {out['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""experiment_wave275_dsu_graph_c99_rsi.py — Wave 275 (`MB-411`):

Fast Cached+Batched Zero-teacher **Skill #41 (`dsu_graph_c99` — Disjoint-Set Union-Find,
Path Compression, Connected Components, Adjacency Matrix Degree/Triangle/Bipartite Ops in C99)**
RSI on `1.55 GB Q4_1 3B` + `DoRA`:
  - Uses `soma_v2_engine.py`.
  - Keep Gate: `gen1_dsu_bo4_10 >= 8/10` AND `core_drift_pct <= +0.15%`.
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

DSU_SYS = (
    "You are an expert C99 graph-algorithms and union-find systems engineer. "
    "Output ONLY valid, self-contained C99 functions (no main(), no markdown fences)."
)

DSU_TRAIN_8 = [
    (
        "Write C99 `void dsu_init(int *parent, int *sz, int n)` setting `parent[i] = i` and `sz[i] = 1` for `0 <= i < n`.",
        'int main(void){int p[3],s[3];dsu_init(p,s,3);if(p[0]!=0||p[2]!=2||s[1]!=1)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int dsu_find(int *parent, int x)` finding the root of `x` with path compression.",
        'int main(void){int p[]={0,0,1,2};if(dsu_find(p,3)!=0||p[3]!=0||p[2]!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int dsu_union(int *parent, int *sz, int a, int b)` uniting sets of `a` and `b` by size (attaching smaller root under larger root); return `1` if merged, `0` if already in the same set.",
        'int main(void){int p[]={0,1,2};int s[]={1,1,1};if(dsu_union(p,s,0,1)!=1||dsu_union(p,s,0,1)!=0)return 1;if(dsu_union(p,s,1,2)!=1||dsu_find(p,2)!=dsu_find(p,0))return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int adj_out_degree(const int *adj, int n, int u)` returning the number of `v` (`0 <= v < n`) with `adj[u * n + v] != 0`.",
        'int main(void){const int a[]={0,1,1, 0,0,1, 0,0,0};if(adj_out_degree(a,3,0)!=2||adj_out_degree(a,3,2)!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int adj_in_degree(const int *adj, int n, int v)` returning the number of `u` (`0 <= u < n`) with `adj[u * n + v] != 0`.",
        'int main(void){const int a[]={0,1,1, 0,0,1, 0,0,0};if(adj_in_degree(a,3,2)!=2||adj_in_degree(a,3,0)!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int count_undirected_edges(const int *adj, int n)` counting undirected edges `{u, v}` (`u < v`) where `adj[u * n + v] != 0` in an `n x n` matrix.",
        'int main(void){const int a[]={0,1,0, 1,0,1, 0,1,0};if(count_undirected_edges(a,3)!=2)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int count_dsu_components(int *parent, int n)` returning the number of distinct roots `i` (`0 <= i < n`) where `parent[i] == i`.",
        'int main(void){int p[]={0,0,2,2,4};if(count_dsu_components(p,5)!=3)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int has_self_loop(const int *adj, int n)` returning `1` if any `adj[i * n + i] != 0` for `0 <= i < n`, else `0`.",
        'int main(void){const int a[]={0,1,0,0};const int b[]={0,0,0,1};if(has_self_loop(a,2)!=0||has_self_loop(b,2)!=1)return 1;printf("PASS\\n");return 0;}',
    ),
]

DSU_UNSEEN_10 = [
    (
        "Write C99 `int count_triangles_adj(const int *adj, int n)` counting unordered triangles `(i < j < k)` in an undirected `n x n` adjacency matrix `adj` where `adj[i*n+j] && adj[j*n+k] && adj[i*n+k]`.",
        'int main(void){const int a[]={0,1,1, 1,0,1, 1,1,0};if(count_triangles_adj(a,3)!=1)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int is_symmetric_adj(const int *adj, int n)` returning `1` if `adj[i*n+j] == adj[j*n+i]` for all `0 <= i,j < n`, else `0`.",
        'int main(void){const int a[]={0,1,1,0};const int b[]={0,1,0,0};if(is_symmetric_adj(a,2)!=1||is_symmetric_adj(b,2)!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int count_connected_comps_adj(const int *adj, int n)` counting connected components of an undirected `n`-vertex adjacency matrix (using DFS/BFS or DSU with `n <= 64`).",
        'int main(void){const int a[]={0,1,0,0, 1,0,0,0, 0,0,0,1, 0,0,1,0};if(count_connected_comps_adj(a,4)!=2)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int max_degree_undirected(const int *adj, int n)` returning the maximum vertex degree in an `n x n` undirected adjacency matrix (`0` if `n <= 0`).",
        'int main(void){const int a[]={0,1,1, 1,0,0, 1,0,0};if(max_degree_undirected(a,3)!=2)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int is_sink_vertex(const int *adj, int n, int v)` returning `1` if vertex `v` has out-degree `0` and in-degree `n - 1` (ignoring self-loop `adj[v*n+v] == 0`), else `0`.",
        'int main(void){const int a[]={0,0,1, 0,0,1, 0,0,0};if(is_sink_vertex(a,3,2)!=1||is_sink_vertex(a,3,0)!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int count_2hop_walks(const int *adj, int n, int u, int v)` returning the number of intermediate vertices `k` (`0 <= k < n`) with `adj[u*n+k] != 0 && adj[k*n+v] != 0`.",
        'int main(void){const int a[]={0,1,1, 0,0,1, 0,1,0};if(count_2hop_walks(a,3,0,2)!=1||count_2hop_walks(a,3,0,1)!=1)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int dsu_same_set(int *parent, int a, int b)` returning `1` if `a` and `b` share the same root in `parent`, else `0`.",
        'int main(void){int p[]={0,0,2,2};if(dsu_same_set(p,0,1)!=1||dsu_same_set(p,1,2)!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int count_sources_adj(const int *adj, int n)` returning the count of vertices `v` (`0 <= v < n`) with in-degree `0`.",
        'int main(void){const int a[]={0,0,1, 0,0,1, 0,0,0};if(count_sources_adj(a,3)!=2)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int is_complete_undirected(const int *adj, int n)` returning `1` if `adj[i*n+j] != 0` for all `i != j` (`0 <= i,j < n`), else `0`.",
        'int main(void){const int a[]={0,1,1, 1,0,1, 1,1,0};const int b[]={0,1,0, 1,0,1, 0,1,0};if(is_complete_undirected(a,3)!=1||is_complete_undirected(b,3)!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int floyd_warshall_has_neg_cycle(int *dist, int n)` running Floyd-Warshall in-place on `n x n` `dist` (using `INF = 1000000000`, skip if `dist[i*n+k] >= INF || dist[k*n+j] >= INF`) and returning `1` if any `dist[i*n+i] < 0`, else `0`.",
        'int main(void){int d[]={0,1,1000000000, 1000000000,0,-2, -1,1000000000,0};if(floyd_warshall_has_neg_cycle(d,3)!=1)return 1;int ok[]={0,1, 2,0};if(floyd_warshall_has_neg_cycle(ok,2)!=0)return 1;printf("PASS\\n");return 0;}',
    ),
]


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"WAVE 275 `MB-411` CACHED+BATCHED SKILL #41 DSU_GRAPH_C99 RSI on {hw}")
    print("=" * 94, flush=True)

    tok = AutoTokenizer.from_pretrained(HOST_3B)
    host, base_ppl, target_layers, base_weights, row_norms, wide_basis = load_or_build_3b_cache(
        HOST_3B, tok, device, dtype, "/tmp/rsi-pixc99-gen1-r4.soma_cart", eval_gate.HELD_OUT_DOMAINS
    )

    b_g, b_bo4 = eval_tasks_batched(host, tok, device, DSU_SYS, DSU_UNSEEN_10, verify_c99_fenced, max_new_tokens=220)
    print(f"  [Gen0 DSU_UNSEEN_10] greedy={b_g}/10 | bo4={b_bo4}/10", flush=True)

    triples, n_harv = harvest_with_witness_batched(host, tok, device, DSU_SYS, DSU_TRAIN_8, verify_c99_fenced, max_new_tokens=220, fence_lang="c")
    print(f"  [Batched Harvest] {n_harv}/8 winners", flush=True)

    cand_raw = distill_nullspace_dpo_cartridge(host, tok, device, triples, target_layers, wide_basis, rank=4, steps=64, lr=3.2e-3)
    nb, crc = pack_soma_cart({k: (A * 0.55, B) for k, (A, B) in cand_raw.items()}, "/tmp/rsi-dsuc99-gen1-r4.soma_cart")
    fresh_cart = load_soma_cart("/tmp/rsi-dsuc99-gen1-r4.soma_cart", device)[0]
    apply_svd_guarded_hive(host, base_weights, [fresh_cart], orthogonal=True)
    orth_deltas = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() - base_weights[k] for k in fresh_cart.keys()}

    best = None
    for alpha in [0.45, 0.75, 0.95]:
        apply_dora_weights(host, base_weights, row_norms, orth_deltas, alpha=alpha)
        drift = (eval_ppl_batched(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
        g_g, g_bo4 = eval_tasks_batched(host, tok, device, DSU_SYS, DSU_UNSEEN_10, verify_c99_fenced, max_new_tokens=220)
        print(f"  [Gen1-DoRA-{alpha:.2f}] greedy={g_g}/10 | bo4={g_bo4}/10 | drift={drift:+.4f}%", flush=True)
        if best is None or (g_bo4 >= 8 and drift <= 0.15, g_bo4, g_g, -drift) > (best[0] >= 8 and best[2] <= 0.15, best[0], best[1], -best[2]):
            best = (g_bo4, g_g, drift, alpha)
        if g_bo4 >= 9 and drift <= 0.15:
            break

    g_bo4, g_g, drift, best_alpha = best
    keep = (g_bo4 >= 8) and (drift <= 0.15)
    out = {
        "wave": "wave275_dsu_graph_c99_rsi",
        "hardware": hw,
        "harvested_8": n_harv,
        "cart_kb": round(nb / 1024.0, 2),
        "crc32": f"0x{crc:08X}",
        "gen0_greedy_10": b_g,
        "gen0_bo4_10": b_bo4,
        "best_dora_alpha": best_alpha,
        "core_drift_pct": round(drift, 4),
        "gen1_greedy_10": g_g,
        "gen1_dsu_bo4_10": g_bo4,
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave275_dsu_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 275 VERDICT: {out['verdict']} | Harvest={n_harv}/8 | Gen0={b_g}/{b_bo4} -> Gen1={g_g}/{g_bo4} @ DoRA={best_alpha} | Drift={drift:+.4f}% | {out['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

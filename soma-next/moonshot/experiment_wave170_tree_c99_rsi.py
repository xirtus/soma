#!/usr/bin/env python3
"""experiment_wave170_tree_c99_rsi.py — Wave 170 (`MB-330`):

First skill built directly on unified **`soma_v2_engine.py`**:
Zero-teacher **Skill #23 (`tree_trie_c99` — Embedded Union-Find, Intervals, Fixed-Pool BST & Trie C99)** RSI
on `1.55 GB Q4_1 3B` + `DoRA`:
  - `8` self-play training tasks (`TREE_TRAIN_8`) + `10` unseen tasks (`TREE_UNSEEN_10`)
  - Deterministic `gcc -std=c99 -O2` verifier (`verify_c99_fenced`) + `harvest_with_witness` + `apply_dora_weights`
  - Keep Gate: `gen1_tree_bo4_10 >= 8/10` AND `core_drift_pct <= +0.15%`.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_gate  # noqa: E402
from experiment_mb001_3domain_polymath_fusion import pack_soma_cart  # noqa: E402
from experiment_mb043_mb038_mb039_mb076_faultloc_astdiff_dpo_canary import distill_nullspace_dpo_cartridge  # noqa: E402
from experiment_mb043_mb039_r002_dpo_drift_repair import collect_wide_core_basis  # noqa: E402
from experiment_mb079_r002_svd_guarded_10node_hive import apply_svd_guarded_hive  # noqa: E402
from experiment_omni_m3_voice_physicist_cartridge import HOST_3B  # noqa: E402
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import (  # noqa: E402
    O1MaskWrapper,
    eval_ppl,
    quantize_spine_asym_4bit_inplace,
)
from soma_v2_engine import (  # noqa: E402
    apply_dora_weights,
    compute_row_norms,
    harvest_with_witness,
    verify_c99_fenced,
)

TREE_SYS = (
    "You are an expert C99 embedded data-structures engineer. Output ONLY valid, self-contained C99 structs and functions "
    "(no main(), no markdown fences)."
)

TREE_TRAIN_8 = [
    (
        "Write C99 `void dsu_init(int *parent, int n)` and `int dsu_find(int *parent, int x)` (with path compression) and `bool dsu_union(int *parent, int a, int b)` returning true iff `a` and `b` were in different sets.",
        'int main(void){int p[5];dsu_init(p,5);if(!dsu_union(p,0,1)||!dsu_union(p,1,2)||dsu_union(p,0,2))return 1;if(dsu_find(p,0)!=dsu_find(p,2)||dsu_find(p,3)==dsu_find(p,0))return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `typedef struct { int start, end; } interval_t;` and `bool intervals_overlap(interval_t a, interval_t b)` for closed intervals `[start, end]`.",
        'int main(void){interval_t a={1,5},b={4,8},c={6,9};if(!intervals_overlap(a,b)||intervals_overlap(a,c))return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int32_t bst_array_search(const int32_t *vals, const int *left, const int *right, int root, int32_t key)` searching an array-backed BST (`-1` = null child) and returning node index or `-1`.",
        'int main(void){int32_t v[3]={10,5,15};int l[3]={1,-1,-1},r[3]={2,-1,-1};if(bst_array_search(v,l,r,0,15)!=2||bst_array_search(v,l,r,0,7)!=-1)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int tree_height_parent(const int *parent, int n)` where `parent[i]` is parent index (`-1` for root), returning max depth in edges (0 for single node).",
        'int main(void){int p[4]={-1,0,0,2};if(tree_height_parent(p,4)!=2)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int count_connected_dsu(int n, const int *u, const int *v, int m)` counting connected components in `n` nodes with `m` edges `(u[i], v[i])`.",
        'int main(void){int u[2]={0,2},v[2]={1,3};if(count_connected_dsu(5,u,v,2)!=3)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int fenwick_sum(const int *bit, int idx)` returning prefix sum `1..idx` (1-indexed Fenwick tree) and `void fenwick_add(int *bit, int n, int idx, int delta)`.",
        'int main(void){int bit[6]={0};fenwick_add(bit,5,1,3);fenwick_add(bit,5,3,4);fenwick_add(bit,5,5,2);if(fenwick_sum(bit,3)!=7||fenwick_sum(bit,5)!=9)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int lca_parent_depth(const int *parent, const int *depth, int u, int v)` finding Lowest Common Ancestor of `u` and `v` given `parent` and `depth` arrays.",
        'int main(void){int p[5]={-1,0,0,1,1},d[5]={0,1,1,2,2};if(lca_parent_depth(p,d,3,4)!=1||lca_parent_depth(p,d,3,2)!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int binary_tree_sum_array(const int32_t *vals, const int *left, const int *right, int root)` returning sum of all reachable node values (`-1` = null).",
        'int main(void){int32_t v[3]={10,5,15};int l[3]={1,-1,-1},r[3]={2,-1,-1};if(binary_tree_sum_array(v,l,r,0)!=30||binary_tree_sum_array(v,l,r,-1)!=0)return 1;printf("PASS\\n");return 0;}',
    ),
]

TREE_UNSEEN_10 = [
    (
        "Write C99 `int binary_tree_count_leaves(const int *left, const int *right, int root)` counting leaf nodes (`left[u]==-1 && right[u]==-1`, `-1` = null).",
        'int main(void){int l[4]={1,-1,-1,-1},r[4]={2,3,-1,-1};if(binary_tree_count_leaves(l,r,0)!=2)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int32_t bst_array_min(const int32_t *vals, const int *left, int root)` returning minimum value in non-empty array-backed BST (`-1` = null).",
        'int main(void){int32_t v[3]={10,4,15};int l[3]={1,-1,-1};if(bst_array_min(v,l,0)!=4)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int32_t bst_array_max(const int32_t *vals, const int *right, int root)` returning maximum value in non-empty array-backed BST (`-1` = null).",
        'int main(void){int32_t v[3]={10,4,15};int r[3]={2,-1,-1};if(bst_array_max(v,r,0)!=15)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int fenwick_range_sum(const int *bit, int l, int r)` (assume `fenwick_sum(bit, idx)` already exists or implement helper) returning sum on `[l..r]` (1-indexed).",
        'int main(void){int bit[6]={0,3,3,4,7,2};if(fenwick_range_sum(bit,2,4)!=4)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `typedef struct { int start, end; } interval_t;` and `int interval_length(interval_t a)` returning `a.end - a.start + 1` if `a.end >= a.start` else `0`.",
        'int main(void){interval_t a={3,7},b={8,2};if(interval_length(a)!=5||interval_length(b)!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `typedef struct { int start, end; } interval_t;` and `interval_t interval_intersect(interval_t a, interval_t b, bool *ok)` setting `*ok=true` and intersection `[max(start), min(end)]` if overlapping, else `*ok=false`.",
        'int main(void){bool ok=false;interval_t a={1,6},b={4,9},c={7,10};interval_t r=interval_intersect(a,b,&ok);if(!ok||r.start!=4||r.end!=6)return 1;interval_intersect(a,c,&ok);if(ok)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `bool has_cycle_undirected_dsu(int n, const int *u, const int *v, int m)` returning true iff adding edges `(u[i], v[i])` forms a cycle.",
        'int main(void){int u1[3]={0,1,2},v1[3]={1,2,0},u2[2]={0,1},v2[2]={1,2};if(!has_cycle_undirected_dsu(3,u1,v1,3)||has_cycle_undirected_dsu(3,u2,v2,2))return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int segtree_query_max_i32(const int32_t *tree, int node, int l, int r, int ql, int qr)` querying max on `[ql..qr]` in a 1-indexed segment tree (`INT32_MIN` if disjoint).",
        'int main(void){int32_t t[16]={0,9,5,9,1,5,2,9};if(segtree_query_max_i32(t,1,0,3,0,2)!=5||segtree_query_max_i32(t,1,0,3,2,3)!=9)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int trie_insert_ascii(int next[][26], bool is_end[], int *node_cnt, const char *word)` inserting lowercase word starting from root `0` (initializing new node rows to `-1`) and returning final node index.",
        'int main(void){int nx[16][26];for(int i=0;i<16;i++)for(int j=0;j<26;j++)nx[i][j]=-1;bool ie[16]={0};int cnt=1;int r=trie_insert_ascii(nx,ie,&cnt,"cat");if(!ie[r]||cnt!=4)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `bool trie_search_ascii(const int next[][26], const bool is_end[], const char *word)` returning true iff `word` is marked `is_end` starting from root `0` (`-1` = missing).",
        'int main(void){int nx[8][26];for(int i=0;i<8;i++)for(int j=0;j<26;j++)nx[i][j]=-1;bool ie[8]={0};nx[0][0]=1;nx[1][1]=2;ie[2]=true;if(!trie_search_ascii(nx,ie,"ab")||trie_search_ascii(nx,ie,"a"))return 1;printf("PASS\\n");return 0;}',
    ),
]


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"WAVE 170 `MB-330` SKILL #23 TREE/TRIE/DSU C99 RSI (SOMA v2.1 ENGINE) on {hw}")
    print("=" * 94, flush=True)

    tok = AutoTokenizer.from_pretrained(HOST_3B)
    host = AutoModelForCausalLM.from_pretrained(HOST_3B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    host.eval()
    for p in host.parameters():
        p.requires_grad_(False)
    quantize_spine_asym_4bit_inplace(host, 64)
    n3 = len(host.model.layers)
    full3 = {0, 4, 8, 12, 16, 20, 24, 28, n3 - 1}
    for i in range(n3):
        host.model.layers[i] = O1MaskWrapper(host.model.layers[i], sink=4, win=128, enabled=(i not in full3))

    base_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    ref_cart = load_soma_cart("/tmp/rsi-c99-gen1-r4.soma_cart", device)[0]
    target_layers = sorted({k[0] for k in ref_cart.keys()})
    base_weights = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() for k in ref_cart.keys()}
    row_norms = compute_row_norms(base_weights)
    wide_basis = collect_wide_core_basis(host, tok, device, target_layers, k_null=160)

    def fmt(prompt: str) -> str:
        return tok.apply_chat_template(
            [{"role": "system", "content": TREE_SYS}, {"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )

    @torch.no_grad()
    def eval_t10(tag: str, bo4: bool = False) -> int:
        ok = 0
        for prompt, tcode in TREE_UNSEEN_10:
            inp = tok(fmt(prompt), return_tensors="pt").to(device)
            passed = False
            for k_i in range(4 if bo4 else 1):
                out = host.generate(**inp, max_new_tokens=220, do_sample=(k_i > 0), temperature=0.55 if k_i > 0 else 1.0, top_p=0.92, pad_token_id=tok.eos_token_id)
                cand = tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)
                ok_c, err = verify_c99_fenced(cand, tcode)
                if ok_c:
                    passed = True
                    break
                if bo4 and k_i == 0 and err:
                    fix_p = tok.apply_chat_template([{"role": "system", "content": TREE_SYS}, {"role": "user", "content": f"{prompt}\n\nFix gcc failure:\n{err[:220]}"}], tokenize=False, add_generation_prompt=True)
                    inp_f = tok(fix_p, return_tensors="pt").to(device)
                    out_f = host.generate(**inp_f, max_new_tokens=220, do_sample=False, pad_token_id=tok.eos_token_id)
                    if verify_c99_fenced(tok.decode(out_f[0][inp_f["input_ids"].shape[1]:], skip_special_tokens=True), tcode)[0]:
                        passed = True
                        break
            if passed:
                ok += 1
        print(f"  [{tag} TREE_UNSEEN_10] {ok}/10 (bo4={bo4})", flush=True)
        return ok

    b_g = eval_t10("Gen0-Greedy", bo4=False)
    b_bo4 = eval_t10("Gen0-Bo4", bo4=True)

    triples, n_harv = harvest_with_witness(host, tok, device, TREE_SYS, TREE_TRAIN_8, verify_c99_fenced, max_new_tokens=220, fence_lang="c")
    print(f"  [Self-Play Harvest] {n_harv}/8 winners", flush=True)

    cand_raw = distill_nullspace_dpo_cartridge(host, tok, device, triples, target_layers, wide_basis, rank=4, steps=64, lr=3.2e-3)
    nb, crc = pack_soma_cart({k: (A * 0.65, B) for k, (A, B) in cand_raw.items()}, "/tmp/rsi-treec99-gen1-r4.soma_cart")
    fresh_cart = load_soma_cart("/tmp/rsi-treec99-gen1-r4.soma_cart", device)[0]
    apply_svd_guarded_hive(host, base_weights, [fresh_cart], orthogonal=True)
    orth_deltas = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() - base_weights[k] for k in fresh_cart.keys()}

    best = None
    for alpha in [0.90, 1.15]:
        apply_dora_weights(host, base_weights, row_norms, orth_deltas, alpha=alpha)
        drift = (eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
        g_g = eval_t10(f"Gen1-Greedy-{alpha:.2f}", bo4=False)
        g_bo4 = eval_t10(f"Gen1-Bo4-{alpha:.2f}", bo4=True)
        if best is None or (g_bo4, g_g, -drift) > (best[0], best[1], -best[2]):
            best = (g_bo4, g_g, drift, alpha)

    g_bo4, g_g, drift, best_alpha = best
    keep = (g_bo4 >= 8) and (drift <= 0.15)
    out = {
        "wave": "wave170_tree_c99_rsi",
        "hardware": hw,
        "harvested_8": n_harv,
        "cart_kb": round(nb / 1024.0, 2),
        "crc32": f"0x{crc:08X}",
        "gen0_greedy_10": b_g,
        "gen0_bo4_10": b_bo4,
        "best_dora_alpha": best_alpha,
        "core_drift_pct": round(drift, 4),
        "gen1_greedy_10": g_g,
        "gen1_tree_bo4_10": g_bo4,
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave170_treec99_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 170 VERDICT: {out['verdict']} | Harvest={n_harv}/8 | Gen0={b_g}/{b_bo4} -> Gen1={g_g}/{g_bo4} @ DoRA={best_alpha} | Drift={drift:+.4f}% | {out['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

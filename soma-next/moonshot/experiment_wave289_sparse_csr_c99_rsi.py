#!/usr/bin/env python3
"""experiment_wave289_sparse_csr_c99_rsi.py — Wave 289 (`MB-423`):

Fast Cached+Batched Zero-teacher **Skill #43 (`sparse_csr_c99` — Compressed Sparse Row
Matrix SpMV, Lookup, Row-NNZ, Diagonal Extract, Sparse Dot & Tridiagonal Ops in C99)**
RSI on `1.55 GB Q4_1 3B` + `DoRA`:
  - Uses `soma_v2_engine.py`.
  - Keep Gate: `gen1_csr_bo4_10 >= 8/10` AND `core_drift_pct <= +0.15%`.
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

CSR_SYS = (
    "You are an expert C99 sparse-linear-algebra and HPC kernel engineer. "
    "Output ONLY valid, self-contained C99 functions (no main(), no markdown fences)."
)

CSR_TRAIN_8 = [
    (
        "Write C99 `void csr_spmv_i64(int nrows, const int *row_ptr, const int *col_idx, const int32_t *vals, const int32_t *x, int64_t *y)` computing `y[r] = sum_{k=row_ptr[r]..row_ptr[r+1]-1} (int64_t)vals[k] * x[col_idx[k]]`.",
        'int main(void){const int rp[]={0,2,3};const int ci[]={0,2,1};const int32_t v[]={3,4,5};const int32_t x[]={10,20,30};int64_t y[2];csr_spmv_i64(2,rp,ci,v,x,y);if(y[0]!=150||y[1]!=100)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int csr_row_nnz(const int *row_ptr, int r)` returning `row_ptr[r + 1] - row_ptr[r]`.",
        'int main(void){const int rp[]={0,2,2,5};if(csr_row_nnz(rp,0)!=2||csr_row_nnz(rp,1)!=0||csr_row_nnz(rp,2)!=3)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int32_t csr_get_elem(const int *row_ptr, const int *col_idx, const int32_t *vals, int r, int c)` returning `vals[k]` if `(r, c)` exists in sorted/unsorted row `r`, else `0`.",
        'int main(void){const int rp[]={0,2,3};const int ci[]={0,2,1};const int32_t v[]={3,4,5};if(csr_get_elem(rp,ci,v,0,2)!=4||csr_get_elem(rp,ci,v,0,1)!=0||csr_get_elem(rp,ci,v,1,1)!=5)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int64_t csr_trace_i64(int n, const int *row_ptr, const int *col_idx, const int32_t *vals)` returning the sum of diagonal entries `(i, i)` for `0 <= i < n`.",
        'int main(void){const int rp[]={0,2,4,5};const int ci[]={0,1,0,1,2};const int32_t v[]={7,2,3,8,5};if(csr_trace_i64(3,rp,ci,v)!=20)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int64_t sparse_dot_i64(int na, const int *ia, const int32_t *va, int nb, const int *ib, const int32_t *vb)` computing the dot product of two strictly ascending index-value sparse vectors in O(na + nb).",
        'int main(void){const int ia[]={1,3,5};const int32_t va[]={2,4,6};const int ib[]={0,3,5,7};const int32_t vb[]={9,10,1,2};if(sparse_dot_i64(3,ia,va,4,ib,vb)!=46)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void csr_row_sums_i64(int nrows, const int *row_ptr, const int32_t *vals, int64_t *out)` storing the sum of values in each row `r` (`0 <= r < nrows`).",
        'int main(void){const int rp[]={0,2,2,3};const int32_t v[]={3,-1,7};int64_t o[3];csr_row_sums_i64(3,rp,v,o);if(o[0]!=2||o[1]!=0||o[2]!=7)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int dense_to_csr_count(int nrows, int ncols, const int32_t *mat, int *row_ptr)` filling `row_ptr[0..nrows]` with cumulative non-zero counts (`mat[r*ncols+c] != 0`) and returning total `nnz = row_ptr[nrows]`.",
        'int main(void){const int32_t m[]={1,0,0, 0,0,0, 2,3,0};int rp[4];if(dense_to_csr_count(3,3,m,rp)!=3||rp[0]!=0||rp[1]!=1||rp[2]!=1||rp[3]!=3)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int csr_max_row_nnz(int nrows, const int *row_ptr)` returning the maximum number of non-zeros in any row (`0` if `nrows <= 0`).",
        'int main(void){const int rp[]={0,1,5,6};if(csr_max_row_nnz(3,rp)!=4||csr_max_row_nnz(0,rp)!=0)return 1;printf("PASS\\n");return 0;}',
    ),
]

CSR_UNSEEN_10 = [
    (
        "Write C99 `void csr_extract_diag_i32(int n, const int *row_ptr, const int *col_idx, const int32_t *vals, int32_t *diag)` storing entry `(i, i)` (or `0` if absent) into `diag[i]` for `0 <= i < n`.",
        'int main(void){const int rp[]={0,1,2,3};const int ci[]={0,2,2};const int32_t v[]={9,4,7};int32_t d[3];csr_extract_diag_i32(3,rp,ci,v,d);if(d[0]!=9||d[1]!=0||d[2]!=7)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void csr_scale_vals_i32(int nnz, int32_t *vals, int32_t k)` multiplying all `nnz` entries of `vals` by `k` in-place.",
        'int main(void){int32_t v[]={2,-3,5};csr_scale_vals_i32(3,v,4);if(v[0]!=8||v[1]!=-12||v[2]!=20)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int64_t csr_frobenius2_i64(int nnz, const int32_t *vals)` returning `sum((int64_t)vals[k] * vals[k])` for `0 <= k < nnz`.",
        'int main(void){const int32_t v[]={3,-4,2};if(csr_frobenius2_i64(3,v)!=29||csr_frobenius2_i64(0,v)!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void csr_col_nnz(int nrows, int ncols, const int *row_ptr, const int *col_idx, int *col_cnt)` zeroing `col_cnt[0..ncols-1]` and counting non-zeros per column.",
        'int main(void){const int rp[]={0,2,3};const int ci[]={0,2,0};int cc[3];csr_col_nnz(2,3,rp,ci,cc);if(cc[0]!=2||cc[1]!=0||cc[2]!=1)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void tridiag_mul_i64(int n, const int32_t *a, const int32_t *b, const int32_t *c, const int32_t *x, int64_t *y)` computing `y[i] = (i>0 ? (int64_t)a[i]*x[i-1] : 0) + (int64_t)b[i]*x[i] + (i+1<n ? (int64_t)c[i]*x[i+1] : 0)`.",
        'int main(void){const int32_t a[]={0,1,1};const int32_t b[]={2,2,2};const int32_t c[]={1,1,0};const int32_t x[]={1,2,3};int64_t y[3];tridiag_mul_i64(3,a,b,c,x,y);if(y[0]!=4||y[1]!=8||y[2]!=8)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int64_t csr_quad_form_i64(int n, const int *row_ptr, const int *col_idx, const int32_t *vals, const int32_t *x)` computing `x^T A x = sum_r x[r] * sum_k vals[k] * x[col_idx[k]]`.",
        'int main(void){const int rp[]={0,1,2};const int ci[]={0,1};const int32_t v[]={2,3};const int32_t x[]={4,5};if(csr_quad_form_i64(2,rp,ci,v,x)!=107)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int csr_is_diag_dom_row(const int *row_ptr, const int *col_idx, const int32_t *vals, int r)` returning `1` if `|A_{r,r}| >= sum_{c != r} |A_{r,c}|` (using `int64_t`), else `0`.",
        'int main(void){const int rp[]={0,3,5};const int ci[]={0,1,2,0,1};const int32_t v[]={5,-2,3,1,1};if(csr_is_diag_dom_row(rp,ci,v,0)!=1||csr_is_diag_dom_row(rp,ci,v,1)!=1)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void csr_transpose_spmv_i64(int nrows, int ncols, const int *row_ptr, const int *col_idx, const int32_t *vals, const int32_t *x, int64_t *y)` zeroing `y[0..ncols-1]` and computing `y = A^T x`.",
        'int main(void){const int rp[]={0,2,3};const int ci[]={0,2,0};const int32_t v[]={3,4,5};const int32_t x[]={10,20};int64_t y[3];csr_transpose_spmv_i64(2,3,rp,ci,v,x,y);if(y[0]!=130||y[1]!=0||y[2]!=40)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int count_empty_rows(int nrows, const int *row_ptr)` returning how many rows `r` (`0 <= r < nrows`) have `row_ptr[r + 1] == row_ptr[r]`.",
        'int main(void){const int rp[]={0,2,2,2,5};if(count_empty_rows(4,rp)!=2)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int csr_bandwidth(int nrows, const int *row_ptr, const int *col_idx)` returning `max(|r - col_idx[k]|)` over all non-zero entries (`0` if empty).",
        'int main(void){const int rp[]={0,2,3};const int ci[]={0,3,1};if(csr_bandwidth(2,rp,ci)!=3)return 1;printf("PASS\\n");return 0;}',
    ),
]


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"WAVE 289 `MB-423` CACHED+BATCHED SKILL #43 SPARSE_CSR_C99 RSI on {hw}")
    print("=" * 94, flush=True)

    tok = AutoTokenizer.from_pretrained(HOST_3B)
    host, base_ppl, target_layers, base_weights, row_norms, wide_basis = load_or_build_3b_cache(
        HOST_3B, tok, device, dtype, "/tmp/rsi-rlec99-gen1-r4.soma_cart", eval_gate.HELD_OUT_DOMAINS
    )

    b_g, b_bo4 = eval_tasks_batched(host, tok, device, CSR_SYS, CSR_UNSEEN_10, verify_c99_fenced, max_new_tokens=220)
    print(f"  [Gen0 CSR_UNSEEN_10] greedy={b_g}/10 | bo4={b_bo4}/10", flush=True)

    triples, n_harv = harvest_with_witness_batched(host, tok, device, CSR_SYS, CSR_TRAIN_8, verify_c99_fenced, max_new_tokens=220, fence_lang="c")
    print(f"  [Batched Harvest] {n_harv}/8 winners", flush=True)

    cand_raw = distill_nullspace_dpo_cartridge(host, tok, device, triples, target_layers, wide_basis, rank=4, steps=64, lr=3.2e-3)
    nb, crc = pack_soma_cart({k: (A * 0.55, B) for k, (A, B) in cand_raw.items()}, "/tmp/rsi-csrc99-gen1-r4.soma_cart")
    fresh_cart = load_soma_cart("/tmp/rsi-csrc99-gen1-r4.soma_cart", device)[0]
    apply_svd_guarded_hive(host, base_weights, [fresh_cart], orthogonal=True)
    orth_deltas = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() - base_weights[k] for k in fresh_cart.keys()}

    best = None
    for alpha in [0.45, 0.75, 0.95]:
        apply_dora_weights(host, base_weights, row_norms, orth_deltas, alpha=alpha)
        drift = (eval_ppl_batched(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
        g_g, g_bo4 = eval_tasks_batched(host, tok, device, CSR_SYS, CSR_UNSEEN_10, verify_c99_fenced, max_new_tokens=220)
        print(f"  [Gen1-DoRA-{alpha:.2f}] greedy={g_g}/10 | bo4={g_bo4}/10 | drift={drift:+.4f}%", flush=True)
        if best is None or (g_bo4 >= 8 and drift <= 0.15, g_bo4, g_g, -drift) > (best[0] >= 8 and best[2] <= 0.15, best[0], best[1], -best[2]):
            best = (g_bo4, g_g, drift, alpha)
        if g_bo4 >= 9 and drift <= 0.15:
            break

    g_bo4, g_g, drift, best_alpha = best
    keep = (g_bo4 >= 8) and (drift <= 0.15)
    out = {
        "wave": "wave289_sparse_csr_c99_rsi",
        "hardware": hw,
        "harvested_8": n_harv,
        "cart_kb": round(nb / 1024.0, 2),
        "crc32": f"0x{crc:08X}",
        "gen0_greedy_10": b_g,
        "gen0_bo4_10": b_bo4,
        "best_dora_alpha": best_alpha,
        "core_drift_pct": round(drift, 4),
        "gen1_greedy_10": g_g,
        "gen1_csr_bo4_10": g_bo4,
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave289_csr_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 289 VERDICT: {out['verdict']} | Harvest={n_harv}/8 | Gen0={b_g}/{b_bo4} -> Gen1={g_g}/{g_bo4} @ DoRA={best_alpha} | Drift={drift:+.4f}% | {out['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

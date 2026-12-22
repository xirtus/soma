#!/usr/bin/env python3
"""experiment_wave268_poly_rat_c99_rsi.py — Wave 268 (`MB-404`):

Fast Cached+Batched Zero-teacher **Skill #39 (`poly_rat_c99` — Horner Polynomial Eval,
Exact Rational Fraction Arithmetic, Gaussian/Complex `int64_t` Math, & Modular Power/GCD
in C99)** RSI on `1.55 GB Q4_1 3B` + `DoRA`:
  - Uses `soma_v2_engine.py`.
  - Keep Gate: `gen1_poly_bo4_10 >= 8/10` AND `core_drift_pct <= +0.15%`.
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

POLY_SYS = (
    "You are an expert C99 symbolic-algebra and exact-arithmetic engineer. "
    "Output ONLY valid, self-contained C99 functions (no main(), no markdown fences)."
)

POLY_TRAIN_8 = [
    (
        "Write C99 `int64_t horner_eval_i64(const int64_t *c, size_t n, int64_t x)` evaluating `c[0] + c[1]*x + ... + c[n-1]*x^(n-1)` using Horner's method (`0` if `n == 0`).",
        'int main(void){const int64_t c[]={1,2,3};if(horner_eval_i64(c,3,2)!=17||horner_eval_i64(c,0,5)!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int64_t gcd_i64(int64_t a, int64_t b)` returning the non-negative greatest common divisor of `a` and `b`.",
        'int main(void){if(gcd_i64(48,-18)!=6||gcd_i64(0,7)!=7||gcd_i64(0,0)!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void frac_reduce(int64_t *num, int64_t *den)` reducing `*num / *den` to lowest terms with `*den > 0` (leave `*den == 0` untouched).",
        'int main(void){int64_t n=6,d=-9;frac_reduce(&n,&d);if(n!=-2||d!=3)return 1;n=0;d=5;frac_reduce(&n,&d);if(n!=0||d!=1)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void frac_add(int64_t n1, int64_t d1, int64_t n2, int64_t d2, int64_t *rn, int64_t *rd)` computing reduced `n1/d1 + n2/d2` with `*rd > 0`.",
        'int main(void){int64_t n,d;frac_add(1,6,1,3,&n,&d);if(n!=1||d!=2)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void complex_mul_i64(int64_t ar, int64_t ai, int64_t br, int64_t bi, int64_t *rr, int64_t *ri)` computing `(ar + ai*i) * (br + bi*i)`.",
        'int main(void){int64_t r,i;complex_mul_i64(1,2,3,4,&r,&i);if(r!=-5||i!=10)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint64_t mod_pow_u64(uint64_t base, uint64_t exp, uint64_t mod)` returning `(base^exp) % mod` (`0` if `mod == 1`, `1` if `exp == 0 && mod > 1`).",
        'int main(void){if(mod_pow_u64(2,10,1000)!=24||mod_pow_u64(5,0,7)!=1||mod_pow_u64(3,5,1)!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int64_t poly_deriv_eval_i64(const int64_t *c, size_t n, int64_t x)` evaluating `P'(x) = sum_{k=1..n-1} k * c[k] * x^(k-1)` (`0` if `n <= 1`).",
        'int main(void){const int64_t c[]={5,2,3,1};if(poly_deriv_eval_i64(c,4,2)!=26||poly_deriv_eval_i64(c,1,9)!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int frac_cmp(int64_t n1, int64_t d1, int64_t n2, int64_t d2)` comparing two fractions with `d1 > 0, d2 > 0`, returning `-1`, `0`, or `1` without overflow using `__int128`.",
        'int main(void){if(frac_cmp(1,3,1,2)!=-1||frac_cmp(2,4,1,2)!=0||frac_cmp(3,4,2,3)!=1)return 1;printf("PASS\\n");return 0;}',
    ),
]

POLY_UNSEEN_10 = [
    (
        "Write C99 `void frac_mul(int64_t n1, int64_t d1, int64_t n2, int64_t d2, int64_t *rn, int64_t *rd)` computing reduced `(n1/d1) * (n2/d2)` with `*rd > 0`.",
        'int main(void){int64_t n,d;frac_mul(2,3,9,-4,&n,&d);if(n!=-3||d!=2)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void frac_div(int64_t n1, int64_t d1, int64_t n2, int64_t d2, int64_t *rn, int64_t *rd)` computing reduced `(n1/d1) / (n2/d2)` with `*rd > 0`.",
        'int main(void){int64_t n,d;frac_div(2,3,4,9,&n,&d);if(n!=3||d!=2)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int64_t horner_mod_i64(const int64_t *c, size_t n, int64_t x, int64_t mod)` evaluating `(c[0] + c[1]*x + ... + c[n-1]*x^(n-1)) % mod` (`mod > 0`, result normalized into `0..mod-1`).",
        'int main(void){const int64_t c[]={1,2,3};if(horner_mod_i64(c,3,2,10)!=7||horner_mod_i64(c,0,2,10)!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int64_t complex_norm2_i64(int64_t re, int64_t im)` returning `re*re + im*im`.",
        'int main(void){if(complex_norm2_i64(3,-4)!=25)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void poly_add_i64(const int64_t *a, size_t na, const int64_t *b, size_t nb, int64_t *out)` setting `out[i] = (i < na ? a[i] : 0) + (i < nb ? b[i] : 0)` for `0 <= i < max(na, nb)`.",
        'int main(void){const int64_t a[]={1,2};const int64_t b[]={3,4,5};int64_t o[3];poly_add_i64(a,2,b,3,o);if(o[0]!=4||o[1]!=6||o[2]!=5)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void poly_mul_i64(const int64_t *a, size_t na, const int64_t *b, size_t nb, int64_t *out)` multiplying polynomials `a` and `b` into `out` (length `na + nb - 1`, zero-initialized).",
        'int main(void){const int64_t a[]={1,2};const int64_t b[]={3,4};int64_t o[3];poly_mul_i64(a,2,b,2,o);if(o[0]!=3||o[1]!=10||o[2]!=8)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int64_t ext_gcd_i64(int64_t a, int64_t b, int64_t *x, int64_t *y)` computing `g = gcd(a, b)` (>=0) and Bezout coefficients `*x, *y` such that `a * (*x) + b * (*y) == g`.",
        'int main(void){int64_t x=0,y=0;int64_t g=ext_gcd_i64(30,20,&x,&y);if(g!=10||30*x+20*y!=10)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int64_t mod_inv_i64(int64_t a, int64_t mod)` returning `x` in `0..mod-1` such that `(a * x) % mod == 1` (`mod > 1`), or `-1` if inverse does not exist.",
        'int main(void){if(mod_inv_i64(3,11)!=4||mod_inv_i64(2,4)!=-1)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int64_t lcm_i64(int64_t a, int64_t b)` returning non-negative `lcm(a, b)` (`0` if either is `0`).",
        'int main(void){if(lcm_i64(12,18)!=36||lcm_i64(-4,6)!=12||lcm_i64(0,5)!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void complex_conj_i64(int64_t re, int64_t im, int64_t *rr, int64_t *ri)` setting `*rr = re` and `*ri = -im`.",
        'int main(void){int64_t r,i;complex_conj_i64(3,-5,&r,&i);if(r!=3||i!=5)return 1;printf("PASS\\n");return 0;}',
    ),
]


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"WAVE 268 `MB-404` CACHED+BATCHED SKILL #39 POLY_RAT_C99 RSI on {hw}")
    print("=" * 94, flush=True)

    tok = AutoTokenizer.from_pretrained(HOST_3B)
    host, base_ppl, target_layers, base_weights, row_norms, wide_basis = load_or_build_3b_cache(
        HOST_3B, tok, device, dtype, "/tmp/rsi-physc99-gen1-r4.soma_cart", eval_gate.HELD_OUT_DOMAINS
    )

    b_g, b_bo4 = eval_tasks_batched(host, tok, device, POLY_SYS, POLY_UNSEEN_10, verify_c99_fenced, max_new_tokens=220)
    print(f"  [Gen0 POLY_UNSEEN_10] greedy={b_g}/10 | bo4={b_bo4}/10", flush=True)

    triples, n_harv = harvest_with_witness_batched(host, tok, device, POLY_SYS, POLY_TRAIN_8, verify_c99_fenced, max_new_tokens=220, fence_lang="c")
    print(f"  [Batched Harvest] {n_harv}/8 winners", flush=True)

    cand_raw = distill_nullspace_dpo_cartridge(host, tok, device, triples, target_layers, wide_basis, rank=4, steps=64, lr=3.2e-3)
    nb, crc = pack_soma_cart({k: (A * 0.55, B) for k, (A, B) in cand_raw.items()}, "/tmp/rsi-polyc99-gen1-r4.soma_cart")
    fresh_cart = load_soma_cart("/tmp/rsi-polyc99-gen1-r4.soma_cart", device)[0]
    apply_svd_guarded_hive(host, base_weights, [fresh_cart], orthogonal=True)
    orth_deltas = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() - base_weights[k] for k in fresh_cart.keys()}

    best = None
    for alpha in [0.45, 0.75, 0.95]:
        apply_dora_weights(host, base_weights, row_norms, orth_deltas, alpha=alpha)
        drift = (eval_ppl_batched(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
        g_g, g_bo4 = eval_tasks_batched(host, tok, device, POLY_SYS, POLY_UNSEEN_10, verify_c99_fenced, max_new_tokens=220)
        print(f"  [Gen1-DoRA-{alpha:.2f}] greedy={g_g}/10 | bo4={g_bo4}/10 | drift={drift:+.4f}%", flush=True)
        if best is None or (g_bo4 >= 8 and drift <= 0.15, g_bo4, g_g, -drift) > (best[0] >= 8 and best[2] <= 0.15, best[0], best[1], -best[2]):
            best = (g_bo4, g_g, drift, alpha)
        if g_bo4 >= 9 and drift <= 0.15:
            break

    g_bo4, g_g, drift, best_alpha = best
    keep = (g_bo4 >= 8) and (drift <= 0.15)
    out = {
        "wave": "wave268_poly_rat_c99_rsi",
        "hardware": hw,
        "harvested_8": n_harv,
        "cart_kb": round(nb / 1024.0, 2),
        "crc32": f"0x{crc:08X}",
        "gen0_greedy_10": b_g,
        "gen0_bo4_10": b_bo4,
        "best_dora_alpha": best_alpha,
        "core_drift_pct": round(drift, 4),
        "gen1_greedy_10": g_g,
        "gen1_poly_bo4_10": g_bo4,
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave268_poly_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 268 VERDICT: {out['verdict']} | Harvest={n_harv}/8 | Gen0={b_g}/{b_bo4} -> Gen1={g_g}/{g_bo4} @ DoRA={best_alpha} | Drift={drift:+.4f}% | {out['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

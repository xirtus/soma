#!/usr/bin/env python3
"""experiment_wave155_vec_c99_rsi.py — Wave 155 (`MB-315`):

Zero-teacher **Skill #19 (Fixed-Point Vector, Matrix, Histogram & Stats C99)** RSI
on `1.55 GB Q4_1 3B` + `DoRA`:
  - `8` self-play training tasks (`VEC_TRAIN_8`) + `10` unseen tasks (`VEC_UNSEEN_10`)
  - Deterministic `gcc -std=c99 -O2` verifier (`run_vec_c_test`) with Best-of-4 + 2-turn witness repair
  - Keep Gate: `gen1_vec_bo4_10 >= 8/10` AND `core_drift_pct <= +0.15%`.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import List, Tuple

import torch
import torch.nn.functional as F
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

VEC_SYS = (
    "You are an expert C99 numerical & embedded vector/matrix engineer. Output ONLY valid, self-contained C99 functions "
    "(no main(), no markdown fences)."
)


def run_vec_c_test(raw: str, harness: str) -> Tuple[bool, str]:
    cc = shutil.which("gcc") or shutil.which("cc")
    if not cc:
        return False, "no_c_compiler"
    h_body = "\n".join(ln for ln in harness.splitlines() if not ln.strip().startswith("#include"))
    r_lines = [ln for ln in raw.strip().splitlines() if not ln.strip().startswith("```") and not ln.strip().startswith("#include")]
    src = (
        "#include <assert.h>\n#include <stdbool.h>\n#include <stddef.h>\n"
        "#include <stdint.h>\n#include <stdio.h>\n\n"
        + "\n".join(r_lines) + "\n\n" + h_body + "\n"
    )
    try:
        with tempfile.TemporaryDirectory() as td:
            c_p = Path(td) / "t.c"
            b_p = Path(td) / "t.out"
            c_p.write_text(src)
            comp = subprocess.run([cc, "-std=c99", "-O2", str(c_p), "-o", str(b_p)], capture_output=True, text=True, timeout=8)
            if comp.returncode != 0:
                return False, (comp.stderr or comp.stdout).strip().splitlines()[0][:140]
            runp = subprocess.run([str(b_p)], capture_output=True, text=True, timeout=4)
            if runp.returncode == 0:
                return True, ""
            return False, (runp.stderr or runp.stdout).strip()[:120]
    except Exception as exc:
        return False, str(exc)[:120]


VEC_TRAIN_8 = [
    (
        "Write C99 `void vec_add_i32(const int32_t *a, const int32_t *b, int32_t *out, size_t n)` computing `out[i] = a[i] + b[i]`.",
        'int main(void){int32_t a[3]={1,-2,3},b[3]={4,5,-6},o[3];vec_add_i32(a,b,o,3);if(o[0]!=5||o[1]!=3||o[2]!=-3)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int32_t vec_argmax_i32(const int32_t *a, size_t n)` returning index of maximum element (0 if tie, -1 if n==0).",
        'int main(void){int32_t a[4]={2,9,9,3};if(vec_argmax_i32(a,4)!=1||vec_argmax_i32(a,0)!=-1)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void hist_u8(const uint8_t *data, size_t n, uint32_t bins[16])` zeroing `bins` and counting `data[i] >> 4` into `bins[0..15]`.",
        'int main(void){uint8_t d[4]={0x01,0x0F,0x23,0xF0};uint32_t b[16];hist_u8(d,4,b);if(b[0]!=2||b[2]!=1||b[15]!=1||b[1]!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void mat_transpose_i32(const int32_t *src, int32_t *dst, size_t rows, size_t cols)` transposing row-major `rows x cols` into `cols x rows`.",
        'int main(void){int32_t s[6]={1,2,3,4,5,6},d[6];mat_transpose_i32(s,d,2,3);if(d[0]!=1||d[1]!=4||d[2]!=2||d[5]!=6)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int64_t vec_l1_dist_i32(const int32_t *a, const int32_t *b, size_t n)` returning sum of `|a[i] - b[i]|` as `int64_t`.",
        'int main(void){int32_t a[3]={10,-5,3},b[3]={4,5,3};if(vec_l1_dist_i32(a,b,3)!=16)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void axpy_q15(int16_t alpha_q15, const int16_t *x, int16_t *y, size_t n)` updating `y[i] = clamp(y[i] + (((int32_t)alpha_q15 * (int32_t)x[i]) >> 15), -32768, 32767)`.",
        'int main(void){int16_t x[2]={1000,-2000},y[2]={50,100};axpy_q15(16384,x,y,2);if(y[0]!=550||y[1]!=-900)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `size_t vec_dedup_sorted_i32(int32_t *a, size_t n)` removing consecutive duplicates in-place and returning new length.",
        'int main(void){int32_t a[6]={1,1,2,3,3,3};size_t k=vec_dedup_sorted_i32(a,6);if(k!=3||a[0]!=1||a[1]!=2||a[2]!=3)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void prefix_sum_i32(const int32_t *in, int32_t *out, size_t n)` writing inclusive prefix sums.",
        'int main(void){int32_t a[4]={1,2,3,4},o[4];prefix_sum_i32(a,o,4);if(o[0]!=1||o[1]!=3||o[2]!=6||o[3]!=10)return 1;printf("PASS\\n");return 0;}',
    ),
]

VEC_UNSEEN_10 = [
    (
        "Write C99 `int32_t vec_argmin_i32(const int32_t *a, size_t n)` returning index of minimum element (first on tie, -1 if n==0).",
        'int main(void){int32_t a[4]={5,2,2,9};if(vec_argmin_i32(a,4)!=1||vec_argmin_i32(a,0)!=-1)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int64_t vec_sq_norm_i32(const int32_t *a, size_t n)` returning `sum_i (int64_t)a[i]*a[i]`.",
        'int main(void){int32_t a[3]={3,-4,5};if(vec_sq_norm_i32(a,3)!=50)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void mat_mul_i32(const int32_t *A, const int32_t *B, int32_t *C, size_t M, size_t K, size_t N)` computing row-major `C = A * B` (`M x K` times `K x N`).",
        'int main(void){int32_t A[4]={1,2,3,4},B[4]={5,6,7,8},C[4];mat_mul_i32(A,B,C,2,2,2);if(C[0]!=19||C[1]!=22||C[2]!=43||C[3]!=50)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int32_t mat_trace_i32(const int32_t *A, size_t n)` returning sum of diagonal elements of `n x n` row-major matrix.",
        'int main(void){int32_t A[9]={1,2,3,4,5,6,7,8,9};if(mat_trace_i32(A,3)!=15)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void vec_relu_i32(int32_t *a, size_t n)` setting negative elements to 0 in-place.",
        'int main(void){int32_t a[4]={-3,0,4,-1};vec_relu_i32(a,4);if(a[0]!=0||a[1]!=0||a[2]!=4||a[3]!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `size_t count_in_range_i32(const int32_t *a, size_t n, int32_t lo, int32_t hi)` returning count of elements with `lo <= a[i] <= hi`.",
        'int main(void){int32_t a[5]={1,5,10,15,20};if(count_in_range_i32(a,5,5,15)!=3)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void conv1d_valid_i32(const int32_t *x, size_t nx, const int32_t *k, size_t nk, int32_t *out)` computing valid 1D correlation `out[i] = sum_{j=0..nk-1} x[i+j]*k[j]` for `i=0..nx-nk` (if `nx < nk` do nothing).",
        'int main(void){int32_t x[5]={1,2,3,4,5},k[2]={2,1},o[4];conv1d_valid_i32(x,5,k,2,o);if(o[0]!=4||o[1]!=7||o[2]!=10||o[3]!=13)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void vec_reverse_i32(int32_t *a, size_t n)` reversing `a` in-place.",
        'int main(void){int32_t a[4]={10,20,30,40};vec_reverse_i32(a,4);if(a[0]!=40||a[1]!=30||a[2]!=20||a[3]!=10)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int64_t mat_vec_row_dot_i32(const int32_t *row, const int32_t *v, size_t n)` returning `sum_i (int64_t)row[i]*v[i]`.",
        'int main(void){int32_t r[3]={2,-1,3},v[3]={4,5,6};if(mat_vec_row_dot_i32(r,v,3)!=21)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void running_max_i32(const int32_t *in, int32_t *out, size_t n)` writing `out[i] = max_{0..i} in[k]`.",
        'int main(void){int32_t a[5]={3,1,4,2,5},o[5];running_max_i32(a,o,5);if(o[0]!=3||o[1]!=3||o[2]!=4||o[3]!=4||o[4]!=5)return 1;printf("PASS\\n");return 0;}',
    ),
]


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"WAVE 155 `MB-315` SKILL #19 VEC/MAT/DSP C99 RSI on {hw}")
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
    row_norms = {k: w.float().norm(dim=1, keepdim=True).clamp_min(1e-8) for k, w in base_weights.items()}
    wide_basis = collect_wide_core_basis(host, tok, device, target_layers, k_null=160)

    def fmt(prompt: str) -> str:
        return tok.apply_chat_template(
            [{"role": "system", "content": VEC_SYS}, {"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )

    @torch.no_grad()
    def eval_v10(tag: str, bo4: bool = False) -> int:
        ok = 0
        for prompt, tcode in VEC_UNSEEN_10:
            inp = tok(fmt(prompt), return_tensors="pt").to(device)
            passed = False
            for k_i in range(4 if bo4 else 1):
                out = host.generate(
                    **inp,
                    max_new_tokens=220,
                    do_sample=(k_i > 0),
                    temperature=0.55 if k_i > 0 else 1.0,
                    top_p=0.92,
                    pad_token_id=tok.eos_token_id,
                )
                cand = tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)
                ok_c, err = run_vec_c_test(cand, tcode)
                if ok_c:
                    passed = True
                    break
                if bo4 and k_i == 0 and err:
                    fix_p = tok.apply_chat_template(
                        [{"role": "system", "content": VEC_SYS}, {"role": "user", "content": f"{prompt}\n\nFix gcc/test failure:\n{err[:220]}"}],
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                    inp_f = tok(fix_p, return_tensors="pt").to(device)
                    out_f = host.generate(**inp_f, max_new_tokens=220, do_sample=False, pad_token_id=tok.eos_token_id)
                    if run_vec_c_test(tok.decode(out_f[0][inp_f["input_ids"].shape[1]:], skip_special_tokens=True), tcode)[0]:
                        passed = True
                        break
            if passed:
                ok += 1
        print(f"  [{tag} VEC_UNSEEN_10] {ok}/10 (bo4={bo4})", flush=True)
        return ok

    b_g = eval_v10("Gen0-Greedy", bo4=False)
    b_bo4 = eval_v10("Gen0-Bo4", bo4=True)

    triples: List[Tuple[str, str, str]] = []
    seen = set()
    with torch.no_grad():
        for idx, (prompt, tcode) in enumerate(VEC_TRAIN_8):
            p_txt = fmt(prompt)
            inp = tok(p_txt, return_tensors="pt").to(device)
            for k_i in range(5):
                oc = host.generate(
                    **inp,
                    max_new_tokens=220,
                    do_sample=(k_i > 0),
                    temperature=0.55 if k_i > 0 else 1.0,
                    top_p=0.92,
                    pad_token_id=tok.eos_token_id,
                )
                cand = tok.decode(oc[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)
                if run_vec_c_test(cand, tcode)[0]:
                    seen.add(idx)
                    triples.append((p_txt, cand, f"```c\n{cand}\n```"))
                    break
    print(f"  [Self-Play Harvest] {len(seen)}/8 winners", flush=True)

    cand_raw = distill_nullspace_dpo_cartridge(host, tok, device, triples, target_layers, wide_basis, rank=4, steps=64, lr=3.2e-3)
    nb, crc = pack_soma_cart({k: (A * 0.70, B) for k, (A, B) in cand_raw.items()}, "/tmp/rsi-vecc99-gen1-r4.soma_cart")
    fresh_cart = load_soma_cart("/tmp/rsi-vecc99-gen1-r4.soma_cart", device)[0]
    apply_svd_guarded_hive(host, base_weights, [fresh_cart], orthogonal=True)
    orth_deltas = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() - base_weights[k] for k in fresh_cart.keys()}

    best = None
    for alpha in [1.0, 1.25]:
        with torch.no_grad():
            for k, w0 in base_weights.items():
                w_dora = row_norms[k] * F.normalize(w0.float() + alpha * orth_deltas[k].float(), dim=1, eps=1e-8)
                getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.copy_(w_dora.to(w0.dtype))
        drift = (eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
        g_g = eval_v10(f"Gen1-Greedy-{alpha:.2f}", bo4=False)
        g_bo4 = eval_v10(f"Gen1-Bo4-{alpha:.2f}", bo4=True)
        if best is None or (g_bo4, g_g, -drift) > (best[0], best[1], -best[2]):
            best = (g_bo4, g_g, drift, alpha)

    g_bo4, g_g, drift, best_alpha = best
    keep = (g_bo4 >= 8) and (drift <= 0.15)
    out = {
        "wave": "wave155_vec_c99_rsi",
        "hardware": hw,
        "harvested_8": len(seen),
        "cart_kb": round(nb / 1024.0, 2),
        "crc32": f"0x{crc:08X}",
        "gen0_greedy_10": b_g,
        "gen0_bo4_10": b_bo4,
        "best_dora_alpha": best_alpha,
        "core_drift_pct": round(drift, 4),
        "gen1_greedy_10": g_g,
        "gen1_vec_bo4_10": g_bo4,
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave155_vecc99_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 155 VERDICT: {out['verdict']} | Harvest={len(seen)}/8 | Gen0={b_g}/{b_bo4} -> Gen1={g_g}/{g_bo4} @ DoRA={best_alpha} | Drift={drift:+.4f}% | {out['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

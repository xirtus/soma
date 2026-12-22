#!/usr/bin/env python3
"""experiment_wave95_numeric_dsp_c99_rsi.py — Wave 95 Colab Local Fast RSI Breakthrough:

Tests **MB-255 (Zero-Teacher Numerical / Linear-Algebra & DSP C99 RSI on `1.55 GB Q4_1 3B`)**:
  - Uses deterministic `gcc -std=c99 -O2 -lm` compilation + `assert` harnesses (`0` markdown fences, `0` prose)
    to self-play `NUM_TRAIN_8` -> `/tmp/rsi-numc-gen1-r4.soma_cart` (`124 KB`).
  - Evaluates on `NUM_UNSEEN_10` (dot product, L2 norm, argmax, Horner polynomial eval, linear lerp,
    moving average, trapezoid integral, variance, cosine similarity, matrix-vector multiply).
  - Keep Gate: `num_unseen_10 >= 8/10 (80%+)` AND `core_drift_pct <= +0.15%`!
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import List, Optional, Tuple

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

NUM_SYS = "Write ONLY the requested C99 numerical function(s) (using `double`/`int`/`size_t`, no main, no #include, no markdown fences, no explanations)."

NUM_TRAIN_8: List[Tuple[str, str]] = [
    ("Write `double dot_prod(const double *a, const double *b, size_t n)` returning the dot product of `a` and `b`.", "int main(void){ double a[]={1,2,3}, b[]={4,5,6}; assert(fabs(dot_prod(a,b,3)-32.0)<1e-9); return 0; }"),
    ("Write `double mean_arr(const double *a, size_t n)` returning the arithmetic mean (`0.0` if `n==0`).", "int main(void){ double a[]={2,4,6}; assert(fabs(mean_arr(a,3)-4.0)<1e-9); assert(mean_arr(a,0)==0.0); return 0; }"),
    ("Write `double clamp_d(double x, double lo, double hi)` clamping `x` into `[lo, hi]`.", "int main(void){ assert(clamp_d(5.0,0.0,3.0)==3.0 && clamp_d(-1.0,0.0,3.0)==0.0); return 0; }"),
    ("Write `double lerp(double a, double b, double t)` returning linear interpolation `a + t * (b - a)`.", "int main(void){ assert(fabs(lerp(10.0, 20.0, 0.25)-12.5)<1e-9); return 0; }"),
    ("Write `size_t argmax_d(const double *a, size_t n)` returning index of maximum element (assume `n >= 1`).", "int main(void){ double a[]={1.5, 9.2, 3.4}; assert(argmax_d(a,3)==1); return 0; }"),
    ("Write `void vec_scale(double *a, size_t n, double s)` multiplying each element of `a` in-place by `s`.", "int main(void){ double a[]={2.0,-3.0}; vec_scale(a,2,2.5); assert(fabs(a[0]-5.0)<1e-9 && fabs(a[1]+7.5)<1e-9); return 0; }"),
    ("Write `double sq_norm(const double *a, size_t n)` returning sum of squares of `a`.", "int main(void){ double a[]={3.0,4.0}; assert(fabs(sq_norm(a,2)-25.0)<1e-9); return 0; }"),
    ("Write `double relu_d(double x)` returning `x > 0.0 ? x : 0.0`.", "int main(void){ assert(relu_d(-2.5)==0.0 && relu_d(3.5)==3.5); return 0; }"),
]

NUM_UNSEEN_10: List[Tuple[str, str]] = [
    ("Write `double l2_norm(const double *a, size_t n)` returning Euclidean norm `sqrt(sum(a[i]^2))`.", "int main(void){ double a[]={3.0,4.0}; assert(fabs(l2_norm(a,2)-5.0)<1e-9); return 0; }"),
    ("Write `double horner(const double *c, size_t n, double x)` evaluating `c[0] + c[1]*x + ... + c[n-1]*x^(n-1)` using Horner's method (`0.0` if `n==0`).", "int main(void){ double c[]={1.0,2.0,3.0}; assert(fabs(horner(c,3,2.0)-17.0)<1e-9); return 0; }"),
    ("Write `double cosine_sim(const double *a, const double *b, size_t n)` returning cosine similarity (`0.0` if either norm is 0).", "int main(void){ double a[]={1,0}, b[]={1,1}; assert(fabs(cosine_sim(a,b,2)-1.0/sqrt(2.0))<1e-6); return 0; }"),
    ("Write `double variance_d(const double *a, size_t n)` returning population variance `sum((a[i]-mean)^2)/n` (`0.0` if `n==0`).", "int main(void){ double a[]={2,4,4,4,5,5,7,9}; assert(fabs(variance_d(a,8)-4.0)<1e-9); return 0; }"),
    ("Write `double trapz_uniform(const double *y, size_t n, double dx)` integrating uniformly spaced samples via trapezoidal rule (`0.0` if `n < 2`).", "int main(void){ double y[]={0.0,1.0,2.0}; assert(fabs(trapz_uniform(y,3,1.0)-2.0)<1e-9); return 0; }"),
    ("Write `void matvec(const double *A, const double *x, double *y, size_t rows, size_t cols)` computing `y = A * x` (row-major `A`).", "int main(void){ double A[]={1,2,3,4}, x[]={5,6}, y[2]={0}; matvec(A,x,y,2,2); assert(fabs(y[0]-17.0)<1e-9 && fabs(y[1]-39.0)<1e-9); return 0; }"),
    ("Write `void moving_avg(const double *x, double *out, size_t n, size_t w)` where `out[i]` (`0 <= i <= n-w`) is the mean of `x[i..i+w-1]`.", "int main(void){ double x[]={1,2,3,4,5}, out[3]={0}; moving_avg(x,out,5,3); assert(fabs(out[0]-2.0)<1e-9 && fabs(out[2]-4.0)<1e-9); return 0; }"),
    ("Write `double poly_deriv_at(const double *c, size_t n, double x)` evaluating the derivative of `c[0] + c[1]*x + ... + c[n-1]*x^(n-1)` at `x`.", "int main(void){ double c[]={5.0,2.0,3.0}; assert(fabs(poly_deriv_at(c,3,2.0)-14.0)<1e-9); return 0; }"),
    ("Write `double sigmoid_d(double x)` returning `1.0 / (1.0 + exp(-x))`.", "int main(void){ assert(fabs(sigmoid_d(0.0)-0.5)<1e-9); return 0; }"),
    ("Write `double l1_dist(const double *a, const double *b, size_t n)` returning `sum(|a[i] - b[i]|)`.", "int main(void){ double a[]={1.0,-2.0}, b[]={4.0,1.0}; assert(fabs(l1_dist(a,b,2)-6.0)<1e-9); return 0; }"),
]


def run_num_c_test(raw_code: str, harness: str, allow_strip: bool = False) -> Tuple[bool, str]:
    txt = raw_code.strip()
    if not txt:
        return False, "empty"
    if "```" in txt:
        if not allow_strip:
            return False, "markdown_fence"
        txt = "\n".join(ln for ln in txt.splitlines() if not ln.strip().startswith("```")).strip()
    src = f"#include <stdio.h>\n#include <stdlib.h>\n#include <stddef.h>\n#include <stdint.h>\n#include <math.h>\n#include <assert.h>\n\n{txt}\n\n{harness}\n"
    try:
        with tempfile.TemporaryDirectory() as td:
            c_p = Path(td) / "t.c"
            b_p = Path(td) / "t"
            c_p.write_text(src)
            comp = subprocess.run(["gcc", "-std=c99", "-O2", str(c_p), "-lm", "-o", str(b_p)], capture_output=True, text=True, timeout=6)
            if comp.returncode != 0:
                return False, comp.stderr.strip()[:120]
            runp = subprocess.run([str(b_p)], capture_output=True, text=True, timeout=4)
            if runp.returncode == 0:
                return True, ""
            return False, (runp.stderr or runp.stdout).strip()[:120]
    except Exception as exc:
        return False, str(exc)[:120]


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    here = Path(__file__).resolve().parent
    print("=" * 94)
    print(f"WAVE 95 `MB-255` ZERO-TEACHER NUMERICAL & DSP C99 (`-lm`) RSI on {hw}")
    print("=" * 94, flush=True)

    tok = AutoTokenizer.from_pretrained(HOST_3B)
    host = AutoModelForCausalLM.from_pretrained(HOST_3B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    host.eval()
    for p in host.parameters():
        p.requires_grad_(False)
    quantize_spine_asym_4bit_inplace(host, 64)
    n_layers = len(host.model.layers)
    full_set = {0, 4, 8, 12, 16, 20, 24, 28, n_layers - 1}
    for i in range(n_layers):
        host.model.layers[i] = O1MaskWrapper(host.model.layers[i], sink=4, win=128, enabled=(i not in full_set))

    base_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    c_game = load_soma_cart(str(here / "soma-game-v1-ecs-14b-r4.soma_cart"), device)[0]
    target_layers = sorted({k[0] for k in c_game.keys()})
    base_weights = {
        key: getattr(host.model.layers[key[0]].layer.self_attn, key[1]).weight.detach().clone()
        for key in c_game.keys()
    }
    wide_basis = collect_wide_core_basis(host, tok, device, target_layers, k_null=160)

    def fmt(usr_p: str) -> str:
        return tok.apply_chat_template([{"role": "system", "content": NUM_SYS}, {"role": "user", "content": usr_p}], tokenize=False, add_generation_prompt=True)

    @torch.no_grad()
    def eval_n10(tag: str) -> int:
        ok = 0
        for prompt, harn in NUM_UNSEEN_10:
            inp = tok(fmt(prompt), return_tensors="pt").to(device)
            out = host.generate(**inp, max_new_tokens=160, do_sample=False, pad_token_id=tok.eos_token_id)
            if run_num_c_test(tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True), harn)[0]:
                ok += 1
        print(f"  [{tag} NUM_UNSEEN_10] {ok}/10 ({ok*10:.0f}%)", flush=True)
        return ok

    b_n = eval_n10("Gen0")
    triples: List[Tuple[str, str, str]] = []
    seen = set()
    with torch.no_grad():
        for idx, (prompt, harn) in enumerate(NUM_TRAIN_8):
            p_txt = fmt(prompt)
            inp = tok(p_txt, return_tensors="pt").to(device)
            og = host.generate(**inp, max_new_tokens=160, do_sample=False, pad_token_id=tok.eos_token_id)
            rg = tok.decode(og[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            ok, err = run_num_c_test(rg, harn)
            neg = f"```c\n{rg}\n```" if ok else rg
            win: Optional[str] = rg if ok else None
            if win is None:
                id_p = tok(fmt(f"{prompt}\n// gcc error: {err}\n// Output ONLY raw C99 code with zero markdown fences."), return_tensors="pt").to(device)
                for k_i in range(4):
                    si = id_p if k_i == 0 else inp
                    oc = host.generate(**si, max_new_tokens=160, do_sample=(k_i > 0), temperature=0.72 if k_i > 0 else 1.0, top_p=0.92, pad_token_id=tok.eos_token_id)
                    cand = "\n".join(ln for ln in tok.decode(oc[0][si["input_ids"].shape[1]:], skip_special_tokens=True).splitlines() if not ln.strip().startswith("```")).strip()
                    if run_num_c_test(cand, harn)[0]:
                        win = cand
                        break
            if win is not None:
                seen.add(idx)
                triples.append((p_txt, win, neg))
                if "```" not in neg:
                    triples.append((p_txt, win, f"```c\n{win}\n```"))

    cand_raw = distill_nullspace_dpo_cartridge(host, tok, device, triples, target_layers, wide_basis, rank=4, steps=64, lr=3.2e-3)
    nb, crc = pack_soma_cart({k: (A * 0.60, B) for k, (A, B) in cand_raw.items()}, "/tmp/rsi-numc-gen1-r4.soma_cart")
    apply_svd_guarded_hive(host, base_weights, [load_soma_cart("/tmp/rsi-numc-gen1-r4.soma_cart", device)[0]], orthogonal=True)

    drift = (eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
    a_n = eval_n10("Gen1")
    keep = (a_n >= 8) and (drift <= 0.15)
    out = {
        "wave": "wave95_numeric_dsp_c99_rsi",
        "hardware": hw,
        "harvested_8": len(seen),
        "cart_kb": round(nb / 1024.0, 2),
        "crc32": f"0x{crc:08X}",
        "core_drift_pct": round(drift, 4),
        "gen0_num_unseen_10": b_n,
        "gen1_num_unseen_10": a_n,
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave95_numc_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 95 VERDICT: {out['verdict']} | Harvest={len(seen)}/8 | NumC={b_n}/10 -> {a_n}/10 | Drift={drift:+.4f}% | {out['elapsed_s']:.2f}s", flush=True)


if __name__ == "__main__":
    main()

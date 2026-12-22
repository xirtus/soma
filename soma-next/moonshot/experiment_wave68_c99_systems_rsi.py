#!/usr/bin/env python3
"""experiment_wave68_c99_systems_rsi.py — Wave 68 Colab Local Fast RSI Breakthrough:

Tests **MB-228 (Zero-Teacher C99 Systems Programming `gcc` RSI on `1.55 GB Q4_1 3B`, `0` Human Labels!)**:
  - Uses deterministic `gcc -std=c99 -O2` compilation + `assert` test execution (`0` markdown fences,
    `0` prose) to self-play `C_TRAIN_8` -> `/tmp/rsi-c99-gen1-r4.soma_cart` (`124 KB`).
  - Evaluates on `C_UNSEEN_10` (bit-ops, pointer reverse, ring-buffer index, endian swap, popcount,
    atoi, binary search, GCD, strlen, parity).
  - Keep Gate: `c99_unseen_10 >= 8/10 (80%+)` AND `core_drift_pct <= +0.15%`!
"""
from __future__ import annotations

import json
import shutil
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

C_SYS = "Write ONLY the requested C99 function(s) (no main, no #include, no markdown fences, no explanations)."

C_TRAIN_8: List[Tuple[str, str]] = [
    ("Write `int add_clamp(int a, int b, int hi)` returning `a + b` clamped at most `hi`.",
     "int main(void){ assert(add_clamp(3,4,10)==7); assert(add_clamp(8,5,10)==10); return 0; }"),
    ("Write `unsigned int set_bit(unsigned int x, int k)` setting bit `k` (0-based) to 1.",
     "int main(void){ assert(set_bit(0u, 3)==8u); assert(set_bit(5u, 1)==7u); return 0; }"),
    ("Write `int is_pow2(unsigned int x)` returning 1 if `x` is a positive power of 2, else 0.",
     "int main(void){ assert(is_pow2(1u)==1); assert(is_pow2(16u)==1); assert(is_pow2(0u)==0); assert(is_pow2(6u)==0); return 0; }"),
    ("Write `int sum_arr(const int *a, int n)` returning the sum of `n` elements.",
     "int main(void){ int x[]={1,2,3,4}; assert(sum_arr(x,4)==10); assert(sum_arr(x,0)==0); return 0; }"),
    ("Write `void swap_int(int *a, int *b)` swapping two integers.",
     "int main(void){ int x=5, y=9; swap_int(&x,&y); assert(x==9 && y==5); return 0; }"),
    ("Write `int max_arr(const int *a, int n)` returning the max element (assume n >= 1).",
     "int main(void){ int x[]={-5,-1,-9}; assert(max_arr(x,3)==-1); return 0; }"),
    ("Write `size_t my_strlen(const char *s)` returning the length of NUL-terminated string `s`.",
     'int main(void){ assert(my_strlen("hello")==5); assert(my_strlen("")==0); return 0; }'),
    ("Write `unsigned int clear_bit(unsigned int x, int k)` clearing bit `k` to 0.",
     "int main(void){ assert(clear_bit(7u, 1)==5u); return 0; }"),
]

C_UNSEEN_10: List[Tuple[str, str]] = [
    ("Write `int popcount_u32(uint32_t x)` returning the number of 1-bits in `x`.",
     "int main(void){ assert(popcount_u32(0u)==0); assert(popcount_u32(0xF0F0u)==8); assert(popcount_u32(0xFFFFFFFFu)==32); return 0; }"),
    ("Write `uint32_t bswap32(uint32_t x)` reversing the 4 bytes of `x`.",
     "int main(void){ assert(bswap32(0x12345678u)==0x78563412u); return 0; }"),
    ("Write `void reverse_arr(int *a, int n)` reversing `a[0..n-1]` in place.",
     "int main(void){ int x[]={1,2,3,4,5}; reverse_arr(x,5); assert(x[0]==5 && x[1]==4 && x[4]==1); return 0; }"),
    ("Write `size_t ring_write_pos(size_t head, size_t len, size_t cap)` returning `(head + len) % cap`.",
     "int main(void){ assert(ring_write_pos(6, 4, 8)==2); assert(ring_write_pos(1, 2, 8)==3); return 0; }"),
    ("Write `int bsearch_i32(const int *a, int n, int target)` returning index of `target` in sorted `a` or -1.",
     "int main(void){ int x[]={1,3,5,7,9}; assert(bsearch_i32(x,5,7)==3); assert(bsearch_i32(x,5,4)==-1); assert(bsearch_i32(x,0,1)==-1); return 0; }"),
    ("Write `unsigned int gcd_u32(unsigned int a, unsigned int b)` computing greatest common divisor.",
     "int main(void){ assert(gcd_u32(48u, 18u)==6u); assert(gcd_u32(7u, 0u)==7u); return 0; }"),
    ("Write `int parity_u32(uint32_t x)` returning 1 if `x` has an odd number of 1-bits, else 0.",
     "int main(void){ assert(parity_u32(0u)==0); assert(parity_u32(7u)==1); assert(parity_u32(3u)==0); return 0; }"),
    ("Write `int my_strcmp(const char *a, const char *b)` returning <0, 0, or >0 like standard `strcmp`.",
     'int main(void){ assert(my_strcmp("abc","abc")==0); assert(my_strcmp("ab","ac")<0); assert(my_strcmp("b","a")>0); return 0; }'),
    ("Write `uint32_t rotl32(uint32_t x, int r)` rotating `x` left by `r` bits (`0 <= r < 32`).",
     "int main(void){ assert(rotl32(0x80000001u, 1)==3u); assert(rotl32(0x12345678u, 0)==0x12345678u); return 0; }"),
    ("Write `int clamp_i32(int x, int lo, int hi)` clamping `x` to `[lo, hi]`.",
     "int main(void){ assert(clamp_i32(5,0,10)==5); assert(clamp_i32(-3,0,10)==0); assert(clamp_i32(15,0,10)==10); return 0; }"),
]


def run_c_test(raw: str, harness: str) -> Tuple[bool, str]:
    if "```" in raw:
        return False, "markdown_fence_violation"
    cc = shutil.which("gcc") or shutil.which("cc")
    if not cc:
        return False, "no_c_compiler"
    src = "#include <assert.h>\n#include <stddef.h>\n#include <stdint.h>\n\n" + raw.strip() + "\n\n" + harness + "\n"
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


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    here = Path(__file__).resolve().parent
    print("=" * 94)
    print(f"WAVE 68 `MB-228` ZERO-TEACHER C99 SYSTEMS (`gcc`) RSI on {hw}")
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
        return tok.apply_chat_template([{"role": "system", "content": C_SYS}, {"role": "user", "content": usr_p}], tokenize=False, add_generation_prompt=True)

    @torch.no_grad()
    def eval_c10(tag: str) -> int:
        ok = 0
        for prompt, harn in C_UNSEEN_10:
            inp = tok(fmt(prompt), return_tensors="pt").to(device)
            out = host.generate(**inp, max_new_tokens=160, do_sample=False, pad_token_id=tok.eos_token_id)
            if run_c_test(tok.decode(out[0][inp["input_ids"].shape[1] :], skip_special_tokens=True), harn)[0]:
                ok += 1
        print(f"  [{tag} C99_UNSEEN_10] {ok}/10 ({ok*10:.0f}%)", flush=True)
        return ok

    b_c = eval_c10("Gen0")
    triples: List[Tuple[str, str, str]] = []
    seen = set()
    with torch.no_grad():
        for idx, (prompt, harn) in enumerate(C_TRAIN_8):
            p_txt = fmt(prompt)
            inp = tok(p_txt, return_tensors="pt").to(device)
            og = host.generate(**inp, max_new_tokens=160, do_sample=False, pad_token_id=tok.eos_token_id)
            rg = tok.decode(og[0][inp["input_ids"].shape[1] :], skip_special_tokens=True).strip()
            ok, err = run_c_test(rg, harn)
            neg = f"```c\n{rg}\n```" if ok else rg
            win: Optional[str] = rg if ok else None
            if win is None:
                id_p = tok(fmt(f"{prompt}\n// gcc error: {err}\n// Output ONLY raw C99 code with zero markdown fences."), return_tensors="pt").to(device)
                for k_i in range(4):
                    si = id_p if k_i == 0 else inp
                    oc = host.generate(**si, max_new_tokens=160, do_sample=(k_i > 0), temperature=0.72 if k_i > 0 else 1.0, top_p=0.92, pad_token_id=tok.eos_token_id)
                    cand = "\n".join(ln for ln in tok.decode(oc[0][si["input_ids"].shape[1] :], skip_special_tokens=True).splitlines() if not ln.strip().startswith("```")).strip()
                    if run_c_test(cand, harn)[0]:
                        win = cand
                        break
            if win is not None:
                seen.add(idx)
                triples.append((p_txt, win, neg))
                if "```" not in neg:
                    triples.append((p_txt, win, f"```c\n{win}\n```"))

    cand_raw = distill_nullspace_dpo_cartridge(host, tok, device, triples, target_layers, wide_basis, rank=4, steps=64, lr=3.2e-3)
    nb, crc = pack_soma_cart({k: (A * 0.72, B) for k, (A, B) in cand_raw.items()}, "/tmp/rsi-c99-gen1-r4.soma_cart")
    apply_svd_guarded_hive(host, base_weights, [load_soma_cart("/tmp/rsi-c99-gen1-r4.soma_cart", device)[0]], orthogonal=True)

    drift = (eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
    a_c = eval_c10("Gen1")
    keep = (a_c >= 8) and (drift <= 0.15)
    out = {
        "wave": "wave68_c99_systems_rsi",
        "hardware": hw,
        "harvested_8": len(seen),
        "cart_kb": round(nb / 1024.0, 2),
        "crc32": f"0x{crc:08X}",
        "base_c99_10": b_c,
        "after_c99_10": a_c,
        "core_drift_pct": round(drift, 4),
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave68_c99_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 68 VERDICT: {out['verdict']} | C99={b_c}->{a_c}/10 | Drift={drift:+.4f}% | {out['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()

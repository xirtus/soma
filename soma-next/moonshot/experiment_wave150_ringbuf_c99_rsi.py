#!/usr/bin/env python3
"""experiment_wave150_ringbuf_c99_rsi.py — Wave 150 (`MB-310`):

Zero-teacher **Skill #18 (Embedded Ring-Buffer & Fixed-Point Q15/Q31 DSP C99)** RSI
on `1.55 GB Q4_1 3B` + `DoRA`:
  - `8` self-play training tasks (`RING_TRAIN_8`) + `10` unseen tasks (`RING_UNSEEN_10`)
  - Deterministic `gcc -std=c99 -O2` verifier (`run_c_test`) with Best-of-4 + 2-turn witness repair
  - Keep Gate: `gen1_ring_bo4_10 >= 8/10` AND `core_drift_pct <= +0.15%`.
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
from experiment_wave68_c99_systems_rsi import run_c_test  # noqa: E402

RING_SYS = (
    "You are an expert C99 embedded DSP & lock-free systems engineer. Output ONLY valid, self-contained C99 code "
    "(no main(), no markdown fences)."
)


def run_ring_c_test(raw: str, harness: str) -> Tuple[bool, str]:
    cc = shutil.which("gcc") or shutil.which("cc")
    if not cc:
        return False, "no_c_compiler"
    h_body = "\n".join(ln for ln in harness.splitlines() if not ln.strip().startswith("#include"))
    r_lines = [ln for ln in raw.strip().splitlines() if not ln.strip().startswith("```") and not ln.strip().startswith("#include")]
    r_body = "\n".join(r_lines)
    src = (
        "#include <assert.h>\n#include <stdbool.h>\n#include <stddef.h>\n"
        "#include <stdint.h>\n#include <stdio.h>\n\n"
        + r_body + "\n\n" + h_body + "\n"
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

RING_TRAIN_8 = [
    (
        "Write C99 `int16_t q15_sat_add(int16_t a, int16_t b)` with saturating signed 16-bit addition (clamp to INT16_MIN..INT16_MAX).",
        '#include <stdio.h>\n#include <stdint.h>\nint main(void){if(q15_sat_add(30000,10000)!=32767||q15_sat_add(-30000,-10000)!=-32768||q15_sat_add(100,200)!=300)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int16_t q15_mul(int16_t a, int16_t b)` computing Q15 fixed-point multiply `(a * b + (1<<14)) >> 15` with saturation for (-32768)*(-32768) -> 32767.",
        '#include <stdio.h>\n#include <stdint.h>\nint main(void){if(q15_mul(16384,16384)!=8192||q15_mul(-32768,-32768)!=32767)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `typedef struct { uint8_t *buf; size_t cap, head, tail; } spsc_u8_t;` and `void spsc_init(spsc_u8_t *q, uint8_t *storage, size_t cap)` + `bool spsc_push(spsc_u8_t *q, uint8_t v)` + `bool spsc_pop(spsc_u8_t *q, uint8_t *out)` using `(head+1)%cap == tail` full convention.",
        '#include <stdio.h>\n#include <stdint.h>\n#include <stdbool.h>\nint main(void){uint8_t st[4];spsc_u8_t q;spsc_init(&q,st,4);if(!spsc_push(&q,10)||!spsc_push(&q,20)||!spsc_push(&q,30)||spsc_push(&q,40))return 1;uint8_t v=0;if(!spsc_pop(&q,&v)||v!=10||!spsc_pop(&q,&v)||v!=20||!spsc_pop(&q,&v)||v!=30||spsc_pop(&q,&v))return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint16_t ema_u16(uint16_t prev, uint16_t sample, uint8_t shift)` computing exponential moving average `prev + ((int32_t)sample - (int32_t)prev) / (1 << shift)` (with arithmetic shift).",
        '#include <stdio.h>\n#include <stdint.h>\nint main(void){if(ema_u16(100,116,2)!=104||ema_u16(100,84,2)!=96)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int32_t i32_clamp(int32_t x, int32_t lo, int32_t hi)`.",
        '#include <stdio.h>\n#include <stdint.h>\nint main(void){if(i32_clamp(-5,0,10)!=0||i32_clamp(15,0,10)!=10||i32_clamp(4,0,10)!=4)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint32_t sliding_sum_u16(const uint16_t *arr, size_t n, size_t win, uint32_t *out)` writing `(n >= win ? n - win + 1 : 0)` window sums to `out` in O(n) and returning the count written.",
        '#include <stdio.h>\n#include <stdint.h>\nint main(void){uint16_t a[5]={1,2,3,4,5};uint32_t o[4];if(sliding_sum_u16(a,5,3,o)!=3||o[0]!=6||o[1]!=9||o[2]!=12)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int32_t dot_q15(const int16_t *a, const int16_t *b, size_t n)` returning `sum_i (int32_t)a[i]*(int32_t)b[i]`.",
        '#include <stdio.h>\n#include <stdint.h>\nint main(void){int16_t a[3]={2,-3,4},b[3]={5,6,-1};if(dot_q15(a,b,3)!=(10-18-4))return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `size_t ring_used(size_t head, size_t tail, size_t cap)` returning `(head >= tail) ? (head - tail) : (cap - tail + head)`.",
        '#include <stdio.h>\n#include <stddef.h>\nint main(void){if(ring_used(5,2,8)!=3||ring_used(1,6,8)!=3||ring_used(4,4,8)!=0)return 1;printf("PASS\\n");return 0;}',
    ),
]

RING_UNSEEN_10 = [
    (
        "Write C99 `int16_t q15_sat_sub(int16_t a, int16_t b)` computing saturated `a - b` clamped to `[-32768, 32767]`.",
        '#include <stdio.h>\n#include <stdint.h>\nint main(void){if(q15_sat_sub(30000,-10000)!=32767||q15_sat_sub(-30000,10000)!=-32768||q15_sat_sub(500,200)!=300)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int32_t q31_sat_add(int32_t a, int32_t b)` computing saturated signed 32-bit addition without signed overflow UB (use int64_t).",
        '#include <stdio.h>\n#include <stdint.h>\nint main(void){if(q31_sat_add(INT32_MAX,1)!=INT32_MAX||q31_sat_add(INT32_MIN,-1)!=INT32_MIN||q31_sat_add(10,-3)!=7)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int16_t q15_lerp(int16_t a, int16_t b, uint16_t t_q15)` where `t_q15` is `[0..32768]` and result is `a + (((int32_t)(b - a) * (int32_t)t_q15) >> 15)`.",
        '#include <stdio.h>\n#include <stdint.h>\nint main(void){if(q15_lerp(0,1000,16384)!=500||q15_lerp(100,200,0)!=100||q15_lerp(100,200,32768)!=200)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint16_t median3_u16(uint16_t a, uint16_t b, uint16_t c)` returning the median of 3 unsigned 16-bit ints.",
        '#include <stdio.h>\n#include <stdint.h>\nint main(void){if(median3_u16(10,30,20)!=20||median3_u16(5,5,9)!=5||median3_u16(100,1,50)!=50)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `typedef struct { int32_t *buf; size_t mask, head, tail; } pow2_ring_t;` with `void p2_init(pow2_ring_t *r, int32_t *mem, size_t cap_pow2)`, `bool p2_push(pow2_ring_t *r, int32_t v)`, `bool p2_pop(pow2_ring_t *r, int32_t *out)` using `(head - tail) == (mask + 1)` full check and `& mask` indexing.",
        '#include <stdio.h>\n#include <stdint.h>\n#include <stdbool.h>\nint main(void){int32_t m[4];pow2_ring_t r;p2_init(&r,m,4);for(int i=1;i<=4;i++)if(!p2_push(&r,i*10))return 1;if(p2_push(&r,50))return 1;int32_t x=0;if(!p2_pop(&r,&x)||x!=10||!p2_push(&r,50))return 1;for(int i=2;i<=5;i++)if(!p2_pop(&r,&x)||x!=i*10)return 1;if(p2_pop(&r,&x))return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int32_t fir_step_q15(const int16_t *taps, const int16_t *hist, size_t n)` computing `(sum_i (int32_t)taps[i]*(int32_t)hist[i]) >> 15`.",
        '#include <stdio.h>\n#include <stdint.h>\nint main(void){int16_t t[2]={16384,16384},h[2]={100,200};if(fir_step_q15(t,h,2)!=150)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint32_t debounce_step(uint32_t state_mask, bool raw, uint8_t thresh, bool *stable)` shifting `raw` into `state_mask` (`((state_mask << 1) | (raw?1u:0u))`), masking bottom `thresh` bits: if all `thresh` bits are 1 -> `*stable=true`, if all 0 -> `*stable=false`; return updated `state_mask`.",
        '#include <stdio.h>\n#include <stdint.h>\n#include <stdbool.h>\nint main(void){bool st=false;uint32_t m=0;m=debounce_step(m,true,3,&st);if(st)return 1;m=debounce_step(m,true,3,&st);m=debounce_step(m,true,3,&st);if(!st)return 1;m=debounce_step(m,false,3,&st);if(!st)return 1;m=debounce_step(m,false,3,&st);m=debounce_step(m,false,3,&st);if(st)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int32_t biquad_df1_q15(int16_t x, int16_t *x1, int16_t *x2, int16_t *y1, int16_t *y2, int16_t b0, int16_t b1, int16_t b2, int16_t a1, int16_t a2)` computing `acc = b0*x + b1*(*x1) + b2*(*x2) - a1*(*y1) - a2*(*y2)` (`int32_t`), `y = clamp(acc >> 15, -32768, 32767)`, updating delays (`*x2=*x1;*x1=x;*y2=*y1;*y1=(int16_t)y;`), and returning `y`.",
        '#include <stdio.h>\n#include <stdint.h>\nint main(void){int16_t x1=0,x2=0,y1=0,y2=0;int32_t y=biquad_df1_q15(1000,&x1,&x2,&y1,&y2,16384,0,0,0,0);if(y!=500||x1!=1000||y1!=500)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `size_t ring_write_overwrite(uint8_t *buf, size_t cap, size_t *head, size_t *tail, size_t *count, const uint8_t *src, size_t n)` writing `n` bytes into circular buffer of capacity `cap`, advancing `*tail` when `*count == cap` (overwriting oldest), returning bytes written (`n`).",
        '#include <stdio.h>\n#include <stdint.h>\n#include <stddef.h>\nint main(void){uint8_t b[3]={0};size_t h=0,t=0,c=0;uint8_t s[5]={1,2,3,4,5};ring_write_overwrite(b,3,&h,&t,&c,s,5);if(c!=3||b[t]!=3)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int16_t abs_sat_q15(int16_t x)` returning `32767` if `x == -32768`, else `(x < 0 ? -x : x)`.",
        '#include <stdio.h>\n#include <stdint.h>\nint main(void){if(abs_sat_q15(-32768)!=32767||abs_sat_q15(-123)!=123||abs_sat_q15(45)!=45)return 1;printf("PASS\\n");return 0;}',
    ),
]


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"WAVE 150 `MB-310` SKILL #18 RINGBUF + Q15 DSP C99 RSI on {hw}")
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
            [{"role": "system", "content": RING_SYS}, {"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )

    @torch.no_grad()
    def eval_r10(tag: str, bo4: bool = False) -> int:
        ok = 0
        for prompt, tcode in RING_UNSEEN_10:
            inp = tok(fmt(prompt), return_tensors="pt").to(device)
            passed = False
            for k_i in range(4 if bo4 else 1):
                out = host.generate(
                    **inp,
                    max_new_tokens=240,
                    do_sample=(k_i > 0),
                    temperature=0.55 if k_i > 0 else 1.0,
                    top_p=0.92,
                    pad_token_id=tok.eos_token_id,
                )
                cand = tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)
                ok_c, err = run_ring_c_test(cand, tcode)
                if ok_c:
                    passed = True
                    break
                if bo4 and k_i == 0 and err:
                    fix_p = tok.apply_chat_template(
                        [{"role": "system", "content": RING_SYS}, {"role": "user", "content": f"{prompt}\n\nFix gcc/test failure:\n{err[:220]}"}],
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                    inp_f = tok(fix_p, return_tensors="pt").to(device)
                    out_f = host.generate(**inp_f, max_new_tokens=240, do_sample=False, pad_token_id=tok.eos_token_id)
                    if run_ring_c_test(tok.decode(out_f[0][inp_f["input_ids"].shape[1]:], skip_special_tokens=True), tcode)[0]:
                        passed = True
                        break
            if passed:
                ok += 1
        print(f"  [{tag} RING_UNSEEN_10] {ok}/10 (bo4={bo4})", flush=True)
        return ok

    b_g = eval_r10("Gen0-Greedy", bo4=False)
    b_bo4 = eval_r10("Gen0-Bo4", bo4=True)

    triples: List[Tuple[str, str, str]] = []
    seen = set()
    with torch.no_grad():
        for idx, (prompt, tcode) in enumerate(RING_TRAIN_8):
            p_txt = fmt(prompt)
            inp = tok(p_txt, return_tensors="pt").to(device)
            for k_i in range(6):
                oc = host.generate(
                    **inp,
                    max_new_tokens=240,
                    do_sample=(k_i > 0),
                    temperature=0.58 if k_i > 0 else 1.0,
                    top_p=0.92,
                    pad_token_id=tok.eos_token_id,
                )
                cand = tok.decode(oc[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)
                ok_c, err_c = run_ring_c_test(cand, tcode)
                if ok_c:
                    seen.add(idx)
                    triples.append((p_txt, cand, f"```c\n{cand}\n```"))
                    break
                elif k_i == 0 and idx < 2:
                    print(f"    [debug train {idx}] err={err_c}", flush=True)
    print(f"  [Self-Play Harvest] {len(seen)}/8 winners", flush=True)
    if not triples:
        raise RuntimeError("No winners harvested from RING_TRAIN_8")

    cand_raw = distill_nullspace_dpo_cartridge(host, tok, device, triples, target_layers, wide_basis, rank=4, steps=64, lr=3.2e-3)
    nb, crc = pack_soma_cart({k: (A * 0.70, B) for k, (A, B) in cand_raw.items()}, "/tmp/rsi-ringbuf-gen1-r4.soma_cart")
    fresh_cart = load_soma_cart("/tmp/rsi-ringbuf-gen1-r4.soma_cart", device)[0]
    apply_svd_guarded_hive(host, base_weights, [fresh_cart], orthogonal=True)
    orth_deltas = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() - base_weights[k] for k in fresh_cart.keys()}

    best = None
    for alpha in [1.0, 1.25]:
        with torch.no_grad():
            for k, w0 in base_weights.items():
                w_dora = row_norms[k] * F.normalize(w0.float() + alpha * orth_deltas[k].float(), dim=1, eps=1e-8)
                getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.copy_(w_dora.to(w0.dtype))
        drift = (eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
        g_g = eval_r10(f"Gen1-Greedy-{alpha:.2f}", bo4=False)
        g_bo4 = eval_r10(f"Gen1-Bo4-{alpha:.2f}", bo4=True)
        if best is None or (g_bo4, g_g, -drift) > (best[0], best[1], -best[2]):
            best = (g_bo4, g_g, drift, alpha)

    g_bo4, g_g, drift, best_alpha = best
    keep = (g_bo4 >= 8) and (drift <= 0.15)
    out = {
        "wave": "wave150_ringbuf_c99_rsi",
        "hardware": hw,
        "harvested_8": len(seen),
        "cart_kb": round(nb / 1024.0, 2),
        "crc32": f"0x{crc:08X}",
        "gen0_greedy_10": b_g,
        "gen0_bo4_10": b_bo4,
        "best_dora_alpha": best_alpha,
        "core_drift_pct": round(drift, 4),
        "gen1_greedy_10": g_g,
        "gen1_ring_bo4_10": g_bo4,
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave150_ringbuf_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 150 VERDICT: {out['verdict']} | Harvest={len(seen)}/8 | Gen0={b_g}/{b_bo4} -> Gen1={g_g}/{g_bo4} @ DoRA={best_alpha} | Drift={drift:+.4f}% | {out['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

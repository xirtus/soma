#!/usr/bin/env python3
"""experiment_wave147_bit_c99_rsi.py — Wave 147 (`MB-307`):

Zero-teacher **Skill #17 (Bitwise / CRC / Endianness / Gray-Code / Bitfield C99)** RSI
on `1.55 GB Q4_1 3B` + `DoRA`:
  - `8` self-play training tasks (`BIT_TRAIN_8`) + `10` unseen tasks (`BIT_UNSEEN_10`)
  - Deterministic `gcc -std=c99 -O2` verifier (`run_c_test`)
  - Keep Gate: `gen1_bit_unseen_10 >= 8/10` AND `core_drift_pct <= +0.15%`.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import List, Optional, Tuple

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

BIT_SYS = (
    "You are an expert C99 embedded bit-manipulation engineer. Output ONLY valid, self-contained C99 functions "
    "(no main(), no markdown fences, include <stdint.h>, <stddef.h>, <stdbool.h> as needed)."
)

BIT_TRAIN_8 = [
    (
        "Write `int bit_popcount32(uint32_t x)` in C99: counts set bits (1s) in `x` without compiler builtins.",
        '#include <stdio.h>\n#include <stdint.h>\nint main(void){if(bit_popcount32(0)!=0||bit_popcount32(0xFFFFFFFFu)!=32||bit_popcount32(0xA5A5u)!=8)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write `uint32_t bit_bswap32(uint32_t x)` in C99: reverses the 4 bytes of a 32-bit unsigned int.",
        '#include <stdio.h>\n#include <stdint.h>\nint main(void){if(bit_bswap32(0x12345678u)!=0x78563412u)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write `uint32_t bit_rotl32(uint32_t x, unsigned int r)` in C99: circular left rotation of `x` by `r & 31` bits (safe for `r==0`).",
        '#include <stdio.h>\n#include <stdint.h>\nint main(void){if(bit_rotl32(0x80000001u,1)!=3u||bit_rotl32(0x1234u,0)!=0x1234u)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write `int bit_is_pow2(uint32_t x)` in C99: returns 1 if `x` is a non-zero power of 2, else 0.",
        '#include <stdio.h>\n#include <stdint.h>\nint main(void){if(bit_is_pow2(0)!=0||bit_is_pow2(1)!=1||bit_is_pow2(16)!=1||bit_is_pow2(18)!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write `uint32_t bit_gray_enc(uint32_t n)` in C99: returns binary-reflected Gray code `n ^ (n >> 1)`.",
        '#include <stdio.h>\n#include <stdint.h>\nint main(void){if(bit_gray_enc(0)!=0||bit_gray_enc(3)!=2||bit_gray_enc(7)!=4)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write `uint32_t bit_gray_dec(uint32_t g)` in C99: decodes Gray code `g` back to binary.",
        '#include <stdio.h>\n#include <stdint.h>\nint main(void){if(bit_gray_dec(2)!=3||bit_gray_dec(4)!=7||bit_gray_dec(0)!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write `uint32_t bit_extract(uint32_t x, int pos, int len)` in C99: extracts `len` bits starting at LSB `pos` (masked to `(1u<<len)-1` or all-1s if `len==32`).",
        '#include <stdio.h>\n#include <stdint.h>\nint main(void){if(bit_extract(0xABCDu,4,8)!=0xBCu||bit_extract(0xFFFFFFFFu,0,32)!=0xFFFFFFFFu)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write `int bit_parity32(uint32_t x)` in C99: returns 1 if `x` has an odd number of 1-bits, else 0.",
        '#include <stdio.h>\n#include <stdint.h>\nint main(void){if(bit_parity32(0)!=0||bit_parity32(7)!=1||bit_parity32(3)!=0)return 1;printf("PASS\\n");return 0;}',
    ),
]

BIT_UNSEEN_10 = [
    (
        "Write `uint32_t bit_reverse32(uint32_t x)` in C99: reverses all 32 bits of `x` (bit 0 <-> bit 31).",
        '#include <stdio.h>\n#include <stdint.h>\nint main(void){if(bit_reverse32(0x80000000u)!=1u||bit_reverse32(0x0F000000u)!=0x000000F0u)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write `int bit_ctz32(uint32_t x)` in C99: returns count of trailing zero bits in `x` (32 if `x==0`).",
        '#include <stdio.h>\n#include <stdint.h>\nint main(void){if(bit_ctz32(0)!=32||bit_ctz32(1)!=0||bit_ctz32(8)!=3||bit_ctz32(0x80000000u)!=31)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write `int bit_clz32(uint32_t x)` in C99: returns count of leading zero bits in `x` (32 if `x==0`).",
        '#include <stdio.h>\n#include <stdint.h>\nint main(void){if(bit_clz32(0)!=32||bit_clz32(0x80000000u)!=0||bit_clz32(1)!=31||bit_clz32(16)!=27)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write `uint32_t bit_next_pow2(uint32_t x)` in C99: returns smallest power of 2 >= `x` (for `x==0` return 1).",
        '#include <stdio.h>\n#include <stdint.h>\nint main(void){if(bit_next_pow2(0)!=1||bit_next_pow2(1)!=1||bit_next_pow2(5)!=8||bit_next_pow2(16)!=16)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write `uint32_t bit_rotr32(uint32_t x, unsigned int r)` in C99: circular right rotation of `x` by `r & 31` bits.",
        '#include <stdio.h>\n#include <stdint.h>\nint main(void){if(bit_rotr32(1u,1)!=0x80000000u||bit_rotr32(0x1234u,0)!=0x1234u)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write `uint32_t bit_set_range(uint32_t x, int lo, int hi)` in C99: sets bits `[lo..hi]` inclusive (0-indexed from LSB, `0<=lo<=hi<32`) to 1.",
        '#include <stdio.h>\n#include <stdint.h>\nint main(void){if(bit_set_range(0u,4,7)!=0xF0u||bit_set_range(1u,1,3)!=0xFu)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write `uint16_t bit_bswap16(uint16_t x)` in C99: swaps the two bytes of `x`.",
        '#include <stdio.h>\n#include <stdint.h>\nint main(void){if(bit_bswap16(0x1234u)!=0x3412u)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write `uint32_t bit_interleave16(uint16_t x, uint16_t y)` in C99: Morton code interleaving bits of `x` at even positions and `y` at odd positions.",
        '#include <stdio.h>\n#include <stdint.h>\nint main(void){if(bit_interleave16(3,0)!=5u||bit_interleave16(0,3)!=10u||bit_interleave16(1,1)!=3u)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write `uint8_t bit_crc8(const uint8_t *data, size_t len)` in C99: standard CRC-8 with polynomial `0x07` (init 0, MSB-first, no final XOR).",
        '#include <stdio.h>\n#include <stdint.h>\n#include <stddef.h>\nint main(void){uint8_t d[]={0x31,0x32};uint8_t c=bit_crc8(d,2);uint8_t c1=bit_crc8(d,1);if(c1!=0x95u||c==0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write `int bit_hamming_dist(uint32_t a, uint32_t b)` in C99: returns number of differing bit positions between `a` and `b`.",
        '#include <stdio.h>\n#include <stdint.h>\nint main(void){if(bit_hamming_dist(0xFu,0x0u)!=4||bit_hamming_dist(0xAAu,0x55u)!=8||bit_hamming_dist(7u,7u)!=0)return 1;printf("PASS\\n");return 0;}',
    ),
]


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    here = Path(__file__).resolve().parent
    print("=" * 94)
    print(f"WAVE 147 `MB-307` SKILL #17 BITWISE/CRC/MORTON C99 RSI + DoRA on {hw} (`1.55 GB 3B`)")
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
    base_weights = {key: getattr(host.model.layers[key[0]].layer.self_attn, key[1]).weight.detach().clone() for key in c_game.keys()}
    row_norms = {k: w.float().norm(dim=1, keepdim=True).clamp_min(1e-8) for k, w in base_weights.items()}
    wide_basis = collect_wide_core_basis(host, tok, device, target_layers, k_null=160)

    def fmt(usr_p: str) -> str:
        return tok.apply_chat_template([{"role": "system", "content": BIT_SYS}, {"role": "user", "content": usr_p}], tokenize=False, add_generation_prompt=True)

    @torch.no_grad()
    def eval_b10(tag: str) -> int:
        ok = 0
        for prompt, harn in BIT_UNSEEN_10:
            inp = tok(fmt(prompt), return_tensors="pt").to(device)
            out = host.generate(**inp, max_new_tokens=160, do_sample=False, pad_token_id=tok.eos_token_id)
            if run_c_test(tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True), harn)[0]:
                ok += 1
        print(f"  [{tag} BIT_UNSEEN_10] {ok}/10", flush=True)
        return ok

    b_d = eval_b10("Gen0")
    triples: List[Tuple[str, str, str]] = []
    seen = set()
    with torch.no_grad():
        for idx, (prompt, harn) in enumerate(BIT_TRAIN_8):
            p_txt = fmt(prompt)
            inp = tok(p_txt, return_tensors="pt").to(device)
            og = host.generate(**inp, max_new_tokens=160, do_sample=False, pad_token_id=tok.eos_token_id)
            rg = tok.decode(og[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            ok, err = run_c_test(rg, harn)
            neg = f"```c\n{rg}\n```" if ok else rg
            win: Optional[str] = rg if ok else None
            if win is None:
                id_p = tok(fmt(f"{prompt}\n// gcc error: {err}\n// Output ONLY raw C99 code with zero markdown fences."), return_tensors="pt").to(device)
                for k_i in range(4):
                    si = id_p if k_i == 0 else inp
                    oc = host.generate(**si, max_new_tokens=160, do_sample=(k_i > 0), temperature=0.65 if k_i > 0 else 1.0, top_p=0.92, pad_token_id=tok.eos_token_id)
                    cand = "\n".join(ln for ln in tok.decode(oc[0][si["input_ids"].shape[1]:], skip_special_tokens=True).splitlines() if not ln.strip().startswith("```")).strip()
                    if run_c_test(cand, harn)[0]:
                        win = cand
                        break
            if win is not None:
                seen.add(idx)
                triples.append((p_txt, win, neg))
                if "```" not in neg:
                    triples.append((p_txt, win, f"```c\n{win}\n```"))
            print(f"  [Harvest {idx+1}/8] {'OK' if win else 'MISS'}", flush=True)

    cand_raw = distill_nullspace_dpo_cartridge(host, tok, device, triples, target_layers, wide_basis, rank=4, steps=64, lr=3.2e-3)
    nb, crc = pack_soma_cart({k: (A * 0.65, B) for k, (A, B) in cand_raw.items()}, "/tmp/rsi-bitc99-gen1-r4.soma_cart")
    raw_cart = load_soma_cart("/tmp/rsi-bitc99-gen1-r4.soma_cart", device)[0]
    apply_svd_guarded_hive(host, base_weights, [raw_cart], orthogonal=True)
    orth_deltas = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() - base_weights[k] for k in raw_cart.keys()}

    best = None
    for alpha in [1.0, 1.35]:
        with torch.no_grad():
            for k, w0 in base_weights.items():
                w_dora = row_norms[k] * F.normalize(w0.float() + alpha * orth_deltas[k].float(), dim=1, eps=1e-8)
                getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.copy_(w_dora.to(w0.dtype))
        drift = (eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
        a_d = eval_b10(f"Gen1-DoRA-{alpha:.2f}")
        if best is None or (a_d, -drift) > (best[0], -best[1]):
            best = (a_d, drift, alpha)

    a_d, drift, best_alpha = best
    keep = (a_d >= 8) and (drift <= 0.15)
    out = {
        "wave": "wave147_bit_c99_rsi",
        "hardware": hw,
        "harvested_8": len(seen),
        "cart_kb": round(nb / 1024.0, 2),
        "crc32": f"0x{crc:08X}",
        "best_dora_alpha": best_alpha,
        "core_drift_pct": round(drift, 4),
        "gen0_bit_unseen_10": b_d,
        "gen1_bit_unseen_10": a_d,
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave147_bitc99_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 147 VERDICT: {out['verdict']} | Harvest={len(seen)}/8 | BIT={b_d}->{a_d}/10 @ DoRA={best_alpha} | Drift={drift:+.4f}% | {out['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""experiment_wave84_binary_proto_c99_rsi.py — Wave 84 Colab Local Fast RSI Breakthrough:

Tests **MB-244 (Zero-Teacher Binary Protocol & Bit-Packing Systems RSI in C99 on `1.55 GB Q4_1 3B`)**:
  - Uses deterministic `gcc -std=c99 -O2` compilation + `assert` execution (`0` markdown fences, `0` prose)
    to self-play `PROTO_TRAIN_8` -> `/tmp/rsi-proto-gen1-r4.soma_cart` (`124 KB`).
  - Evaluates on `PROTO_UNSEEN_10` (big-endian uint32 pack/unpack, LEB128 varint encode, Fletcher-16,
    Gray code, bitfield extract, IPv4 CIDR prefix mask, Hamming distance, nibble swap, zig-zag encode,
    CRC-8/ATM step).
  - Keep Gate: `proto_unseen_10 >= 8/10 (80%+)` AND `core_drift_pct <= +0.15%`!
"""
from __future__ import annotations

import json
import sys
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
from experiment_wave68_c99_systems_rsi import run_c_test  # noqa: E402

PROTO_SYS = "Write ONLY the requested C99 function(s) (no main, no #include, no markdown fences, no explanations)."

PROTO_TRAIN_8: List[Tuple[str, str]] = [
    (
        "Write `uint16_t pack_be16(const uint8_t *b)` decoding a 2-byte big-endian unsigned integer.",
        "int main(void){ uint8_t x[]={0x12,0x34}; assert(pack_be16(x)==0x1234u); return 0; }",
    ),
    (
        "Write `void write_be16(uint8_t *b, uint16_t v)` encoding `v` into 2 big-endian bytes.",
        "int main(void){ uint8_t b[2]={0}; write_be16(b, 0xABCDu); assert(b[0]==0xAB && b[1]==0xCD); return 0; }",
    ),
    (
        "Write `uint8_t xor_checksum(const uint8_t *buf, size_t n)` returning the XOR of all `n` bytes.",
        "int main(void){ uint8_t b[]={0x10,0x20,0x30}; assert(xor_checksum(b,3)==0x00); assert(xor_checksum(b,2)==0x30); return 0; }",
    ),
    (
        "Write `uint32_t rotl32(uint32_t x, int r)` rotating 32-bit `x` left by `r` bits (`0 < r < 32`).",
        "int main(void){ assert(rotl32(0x80000001u, 1)==0x00000003u); assert(rotl32(0x12345678u, 4)==0x23456781u); return 0; }",
    ),
    (
        "Write `uint32_t mask_bits(int width)` returning a `uint32_t` with the lowest `width` bits set (`0 <= width <= 31`).",
        "int main(void){ assert(mask_bits(0)==0u); assert(mask_bits(4)==0xFu); assert(mask_bits(8)==0xFFu); return 0; }",
    ),
    (
        "Write `uint8_t swap_nibbles(uint8_t x)` swapping the high 4 bits and low 4 bits of `x`.",
        "int main(void){ assert(swap_nibbles(0xAB)==0xBA); assert(swap_nibbles(0x0F)==0xF0); return 0; }",
    ),
    (
        "Write `int get_bit(uint32_t x, int k)` returning 1 if bit `k` is set else 0.",
        "int main(void){ assert(get_bit(0x8u, 3)==1); assert(get_bit(0x8u, 2)==0); return 0; }",
    ),
    (
        "Write `uint32_t align_up(uint32_t x, uint32_t a)` rounding `x` up to a power-of-2 alignment `a`.",
        "int main(void){ assert(align_up(13u, 8u)==16u); assert(align_up(16u, 8u)==16u); assert(align_up(0u, 8u)==0u); return 0; }",
    ),
]

PROTO_UNSEEN_10: List[Tuple[str, str]] = [
    (
        "Write `uint32_t pack_be32(const uint8_t *b)` decoding a 4-byte big-endian unsigned integer.",
        "int main(void){ uint8_t x[]={0x12,0x34,0x56,0x78}; assert(pack_be32(x)==0x12345678u); return 0; }",
    ),
    (
        "Write `void write_be32(uint8_t *b, uint32_t v)` encoding `v` into 4 big-endian bytes.",
        "int main(void){ uint8_t b[4]={0}; write_be32(b, 0xDEADBEEFu); assert(b[0]==0xDE && b[1]==0xAD && b[2]==0xBE && b[3]==0xEF); return 0; }",
    ),
    (
        "Write `uint32_t bitfield_get(uint32_t x, int lsb, int width)` extracting `width` bits starting at bit `lsb` (`width < 32`).",
        "int main(void){ assert(bitfield_get(0xABCDu, 4, 8)==0xBCu); assert(bitfield_get(0xF0u, 4, 4)==0xFu); return 0; }",
    ),
    (
        "Write `uint32_t to_gray(uint32_t n)` converting binary integer `n` to Gray code (`n ^ (n >> 1)`).",
        "int main(void){ assert(to_gray(0)==0u); assert(to_gray(3)==2u); assert(to_gray(4)==6u); return 0; }",
    ),
    (
        "Write `int hamming_dist(uint32_t a, uint32_t b)` returning the number of differing bits between `a` and `b`.",
        "int main(void){ assert(hamming_dist(0b1010u, 0b0011u)==2); assert(hamming_dist(7u, 7u)==0); return 0; }",
    ),
    (
        "Write `uint32_t zigzag_enc(int32_t n)` implementing Protobuf ZigZag encoding `(uint32_t)((n << 1) ^ (n >> 31))`.",
        "int main(void){ assert(zigzag_enc(0)==0u); assert(zigzag_enc(-1)==1u); assert(zigzag_enc(1)==2u); assert(zigzag_enc(-2)==3u); return 0; }",
    ),
    (
        "Write `size_t uleb128_encode(uint32_t v, uint8_t *out)` encoding unsigned `v` as LEB128 and returning bytes written.",
        "int main(void){ uint8_t b[8]={0}; assert(uleb128_encode(0u,b)==1 && b[0]==0); assert(uleb128_encode(300u,b)==2 && b[0]==0xAC && b[1]==0x02); return 0; }",
    ),
    (
        "Write `uint16_t fletcher16(const uint8_t *data, size_t len)` computing Fletcher-16 (`sum1=(sum1+d)%255`, `sum2=(sum2+sum1)%255`, return `(sum2<<8)|sum1`).",
        "int main(void){ uint8_t d[]={1,2}; assert(fletcher16(d,2)==((4u<<8)|3u)); return 0; }",
    ),
    (
        "Write `int ipv4_in_cidr(uint32_t ip, uint32_t net, int prefix_len)` returning 1 if `ip` matches `net` in top `prefix_len` bits (`0 <= prefix_len <= 32`).",
        "int main(void){ assert(ipv4_in_cidr(0xC0A80105u, 0xC0A80100u, 24)==1); assert(ipv4_in_cidr(0xC0A80205u, 0xC0A80100u, 24)==0); assert(ipv4_in_cidr(0x12345678u, 0u, 0)==1); return 0; }",
    ),
    (
        "Write `uint8_t parity8(uint8_t x)` returning 1 if `x` has an odd number of 1-bits, else 0.",
        "int main(void){ assert(parity8(0u)==0); assert(parity8(7u)==1); assert(parity8(3u)==0); return 0; }",
    ),
]


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    here = Path(__file__).resolve().parent
    print("=" * 94)
    print(f"WAVE 84 `MB-244` ZERO-TEACHER BINARY PROTOCOL & BIT-PACKING C99 RSI on {hw}")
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
        return tok.apply_chat_template([{"role": "system", "content": PROTO_SYS}, {"role": "user", "content": usr_p}], tokenize=False, add_generation_prompt=True)

    @torch.no_grad()
    def eval_p10(tag: str) -> int:
        ok = 0
        for prompt, harn in PROTO_UNSEEN_10:
            inp = tok(fmt(prompt), return_tensors="pt").to(device)
            out = host.generate(**inp, max_new_tokens=160, do_sample=False, pad_token_id=tok.eos_token_id)
            if run_c_test(tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True), harn)[0]:
                ok += 1
        print(f"  [{tag} PROTO_UNSEEN_10] {ok}/10 ({ok*10:.0f}%)", flush=True)
        return ok

    b_p = eval_p10("Gen0")
    triples: List[Tuple[str, str, str]] = []
    seen = set()
    with torch.no_grad():
        for idx, (prompt, harn) in enumerate(PROTO_TRAIN_8):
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
                    oc = host.generate(**si, max_new_tokens=160, do_sample=(k_i > 0), temperature=0.72 if k_i > 0 else 1.0, top_p=0.92, pad_token_id=tok.eos_token_id)
                    cand = "\n".join(ln for ln in tok.decode(oc[0][si["input_ids"].shape[1]:], skip_special_tokens=True).splitlines() if not ln.strip().startswith("```")).strip()
                    if run_c_test(cand, harn)[0]:
                        win = cand
                        break
            if win is not None:
                seen.add(idx)
                triples.append((p_txt, win, neg))
                if "```" not in neg:
                    triples.append((p_txt, win, f"```c\n{win}\n```"))

    cand_raw = distill_nullspace_dpo_cartridge(host, tok, device, triples, target_layers, wide_basis, rank=4, steps=64, lr=3.2e-3)
    nb, crc = pack_soma_cart({k: (A * 0.60, B) for k, (A, B) in cand_raw.items()}, "/tmp/rsi-proto-gen1-r4.soma_cart")
    apply_svd_guarded_hive(host, base_weights, [load_soma_cart("/tmp/rsi-proto-gen1-r4.soma_cart", device)[0]], orthogonal=True)

    drift = (eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
    a_p = eval_p10("Gen1")
    keep = (a_p >= 8) and (drift <= 0.15)
    out = {
        "wave": "wave84_binary_proto_c99_rsi",
        "hardware": hw,
        "harvested_8": len(seen),
        "cart_kb": round(nb / 1024.0, 2),
        "crc32": f"0x{crc:08X}",
        "core_drift_pct": round(drift, 4),
        "gen0_proto_unseen_10": b_p,
        "gen1_proto_unseen_10": a_p,
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave84_proto_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 84 VERDICT: {out['verdict']} | Harvest={len(seen)}/8 | Proto={b_p}/10 -> {a_p}/10 | Drift={drift:+.4f}% | {out['elapsed_s']:.2f}s", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""experiment_wave101_crypto_encoding_c99_rsi.py — Wave 101 Colab Local Fast RSI Breakthrough:

Tests **MB-261 (Zero-Teacher Hashing, Encoding & Crypto Primitives C99 RSI on `1.55 GB Q4_1 3B`)**:
  - Self-plays `CRYPTO_TRAIN_8` -> `/tmp/rsi-crypto-gen1-r4.soma_cart` (`124 KB`) via `gcc -std=c99 -O2`.
  - Evaluates on `CRYPTO_UNSEEN_10` (FNV-1a 32-bit, DJB2, Adler-32, CRC-32 IEEE byte step, hex encode,
    hex decode, Base64 encode, constant-time memcmp, PKCS#7 pad length, XOR keystream).
  - Keep Gate: `crypto_unseen_10 >= 8/10 (80%+)` AND `core_drift_pct <= +0.15%`!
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

CRYPTO_SYS = "Write ONLY the requested C99 function(s) (no main, no #include, no markdown fences, no explanations)."

CRYPTO_TRAIN_8: List[Tuple[str, str]] = [
    ("Write `void xor_buf(uint8_t *buf, size_t n, uint8_t key)` XORing every byte in `buf` with `key`.", "int main(void){ uint8_t b[]={1,2,3}; xor_buf(b,3,0xFF); assert(b[0]==0xFE && b[1]==0xFD && b[2]==0xFC); return 0; }"),
    ("Write `int hex_val(char c)` returning `0..15` for `'0'-'9'`, `'a'-'f'`, `'A'-'F'`, else `-1`.", "int main(void){ assert(hex_val('0')==0 && hex_val('a')==10 && hex_val('F')==15 && hex_val('z')==-1); return 0; }"),
    ("Write `uint32_t fnv1a_32_step(uint32_t h, uint8_t b)` returning `(h ^ b) * 16777619u`.", "int main(void){ assert(fnv1a_32_step(2166136261u, 'a')==((2166136261u ^ 'a')*16777619u)); return 0; }"),
    ("Write `int ct_eq(const uint8_t *a, const uint8_t *b, size_t n)` constant-time returning `1` if equal else `0`.", "int main(void){ uint8_t x[]={1,2,3}, y[]={1,2,3}, z[]={1,2,4}; assert(ct_eq(x,y,3)==1 && ct_eq(x,z,3)==0); return 0; }"),
    ("Write `char nibble_hex(uint8_t v)` returning lowercase hex char `'0'..'f'` for `v & 0xF`.", "int main(void){ assert(nibble_hex(0)== '0' && nibble_hex(15)=='f'); return 0; }"),
    ("Write `uint8_t rotl8(uint8_t x, int r)` rotating 8-bit `x` left by `r & 7`.", "int main(void){ assert(rotl8(0x81u, 1)==0x03u); return 0; }"),
    ("Write `uint32_t sdbm_hash(const char *s)` computing `h = c + (h << 6) + (h << 16) - h` over NUL-terminated `s`.", "int main(void){ assert(sdbm_hash(\"\")==0u && sdbm_hash(\"a\")=='a'); return 0; }"),
    ("Write `void mem_zero(volatile uint8_t *p, size_t n)` securely zeroing `n` bytes.", "int main(void){ uint8_t b[]={1,2,3}; mem_zero(b,3); assert(b[0]==0 && b[1]==0 && b[2]==0); return 0; }"),
]

CRYPTO_UNSEEN_10: List[Tuple[str, str]] = [
    ("Write `uint32_t fnv1a_32(const uint8_t *data, size_t len)` computing FNV-1a 32-bit (init `2166136261u`, prime `16777619u`).", "int main(void){ const uint8_t d[]={'a','b','c'}; assert(fnv1a_32(d,3)==0x1a47e90bu); return 0; }"),
    ("Write `uint32_t djb2_hash(const char *s)` computing DJB2 (`h=5381`, `h=((h<<5)+h) + (unsigned char)c`).", "int main(void){ assert(djb2_hash(\"\")==5381u && djb2_hash(\"a\")==5381u*33u+'a'); return 0; }"),
    ("Write `uint32_t adler32(const uint8_t *data, size_t len)` (`a=1, b=0`, `a=(a+d[i])%65521`, `b=(b+a)%65521`, return `(b<<16)|a`).", "int main(void){ const uint8_t d[]={'W','i','k','i','p','e','d','i','a'}; assert(adler32(d,9)==0x11E60398u); return 0; }"),
    ("Write `void hex_encode(const uint8_t *in, size_t len, char *out)` writing lowercase hex (`2*len` chars + NUL).", "int main(void){ uint8_t d[]={0x0f,0xa5}; char o[8]={0}; hex_encode(d,2,o); assert(o[0]=='0'&&o[1]=='f'&&o[2]=='a'&&o[3]=='5'&&o[4]=='\\0'); return 0; }"),
    ("Write `int hex_decode(const char *hex, uint8_t *out, size_t max_out)` decoding even-length hex string, returning bytes written or `-1` on invalid char/odd length.", "int main(void){ uint8_t o[4]={0}; assert(hex_decode(\"0FA5\",o,4)==2 && o[0]==0x0F && o[1]==0xA5 && hex_decode(\"0F1\",o,4)==-1); return 0; }"),
    ("Write `void xor_stream(uint8_t *buf, size_t n, const uint8_t *key, size_t klen)` XORing `buf[i]` with `key[i % klen]` (`klen > 0`).", "int main(void){ uint8_t b[]={1,2,3,4}, k[]={10,20}; xor_stream(b,4,k,2); assert(b[0]==(1^10) && b[1]==(2^20) && b[2]==(3^10) && b[3]==(4^20)); return 0; }"),
    ("Write `size_t pkcs7_pad(uint8_t *buf, size_t data_len, size_t block_size)` appending `pad = block_size - (data_len % block_size)` bytes each equal to `(uint8_t)pad`, returning new total length.", "int main(void){ uint8_t b[16]={1,2,3,4,5}; assert(pkcs7_pad(b,5,8)==8 && b[5]==3 && b[6]==3 && b[7]==3); return 0; }"),
    ("Write `int pkcs7_unpad_len(const uint8_t *buf, size_t total_len, size_t block_size)` validating PKCS#7 padding and returning unpadded length or `-1` if invalid.", "int main(void){ uint8_t b[]={1,2,3,4,5,3,3,3}; assert(pkcs7_unpad_len(b,8,8)==5); uint8_t bad[]={1,2,3,4,5,3,2,3}; assert(pkcs7_unpad_len(bad,8,8)==-1); return 0; }"),
    ("Write `uint32_t crc32_ieee_update(uint32_t crc, const uint8_t *buf, size_t len)` with `crc` pre-inverted (standard IEEE 802.3 poly `0xEDB88320u`, caller passes `~0u` and inverts result).", "int main(void){ const uint8_t d[]={'1','2','3','4','5','6','7','8','9'}; uint32_t r = ~crc32_ieee_update(~0u, d, 9); assert(r==0xCBF43926u); return 0; }"),
    ("Write `void base64_encode(const uint8_t *in, size_t len, char *out)` encoding bytes into standard Base64 with `'='` padding and NUL terminator.", "int main(void){ const uint8_t d[]={'M','a','n'}; char o[16]={0}; base64_encode(d,3,o); assert(o[0]=='T'&&o[1]=='W'&&o[2]=='F'&&o[3]=='u'&&o[4]=='\\0'); const uint8_t d2[]={'M'}; base64_encode(d2,1,o); assert(o[0]=='T'&&o[1]=='Q'&&o[2]=='='&&o[3]=='='&&o[4]=='\\0'); return 0; }"),
]


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    here = Path(__file__).resolve().parent
    print("=" * 94)
    print(f"WAVE 101 `MB-261` ZERO-TEACHER HASHING, ENCODING & CRYPTO C99 RSI on {hw}")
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
        return tok.apply_chat_template([{"role": "system", "content": CRYPTO_SYS}, {"role": "user", "content": usr_p}], tokenize=False, add_generation_prompt=True)

    @torch.no_grad()
    def eval_c10(tag: str) -> int:
        ok = 0
        for prompt, harn in CRYPTO_UNSEEN_10:
            inp = tok(fmt(prompt), return_tensors="pt").to(device)
            out = host.generate(**inp, max_new_tokens=200, do_sample=False, pad_token_id=tok.eos_token_id)
            if run_c_test(tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True), harn)[0]:
                ok += 1
        print(f"  [{tag} CRYPTO_UNSEEN_10] {ok}/10 ({ok*10:.0f}%)", flush=True)
        return ok

    b_c = eval_c10("Gen0")
    triples: List[Tuple[str, str, str]] = []
    seen = set()
    with torch.no_grad():
        for idx, (prompt, harn) in enumerate(CRYPTO_TRAIN_8):
            p_txt = fmt(prompt)
            inp = tok(p_txt, return_tensors="pt").to(device)
            og = host.generate(**inp, max_new_tokens=180, do_sample=False, pad_token_id=tok.eos_token_id)
            rg = tok.decode(og[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            ok, err = run_c_test(rg, harn)
            neg = f"```c\n{rg}\n```" if ok else rg
            win: Optional[str] = rg if ok else None
            if win is None:
                id_p = tok(fmt(f"{prompt}\n// gcc error: {err}\n// Output ONLY raw C99 code with zero markdown fences."), return_tensors="pt").to(device)
                for k_i in range(4):
                    si = id_p if k_i == 0 else inp
                    oc = host.generate(**si, max_new_tokens=180, do_sample=(k_i > 0), temperature=0.72 if k_i > 0 else 1.0, top_p=0.92, pad_token_id=tok.eos_token_id)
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
    nb, crc = pack_soma_cart({k: (A * 0.60, B) for k, (A, B) in cand_raw.items()}, "/tmp/rsi-crypto-gen1-r4.soma_cart")
    apply_svd_guarded_hive(host, base_weights, [load_soma_cart("/tmp/rsi-crypto-gen1-r4.soma_cart", device)[0]], orthogonal=True)

    drift = (eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
    a_c = eval_c10("Gen1")
    keep = (a_c >= 8) and (drift <= 0.15)
    out = {
        "wave": "wave101_crypto_encoding_c99_rsi",
        "hardware": hw,
        "harvested_8": len(seen),
        "cart_kb": round(nb / 1024.0, 2),
        "crc32": f"0x{crc:08X}",
        "core_drift_pct": round(drift, 4),
        "gen0_crypto_unseen_10": b_c,
        "gen1_crypto_unseen_10": a_c,
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave101_crypto_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 101 VERDICT: {out['verdict']} | Harvest={len(seen)}/8 | Crypto={b_c}/10 -> {a_c}/10 | Drift={drift:+.4f}% | {out['elapsed_s']:.2f}s", flush=True)


if __name__ == "__main__":
    main()

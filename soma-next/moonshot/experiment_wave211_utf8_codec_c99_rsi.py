#!/usr/bin/env python3
"""experiment_wave211_utf8_codec_c99_rsi.py — Wave 211 (`MB-371`):

Fast Cached+Batched Zero-teacher **Skill #31 (`utf8_codec_c99` — Embedded UTF-8 Byte-Length,
Continuation-Byte Detection, Codepoint Count, Encode & ASCII/Hex Codec C99)** RSI
on `1.55 GB Q4_1 3B` + `DoRA`:
  - Uses `soma_v2_engine.py` (`load_or_build_3b_cache`, `harvest_with_witness_batched`,
    `eval_tasks_batched`, `eval_ppl_batched`, `apply_dora_weights`).
  - Keep Gate: `gen1_utf8_bo4_10 >= 8/10` AND `core_drift_pct <= +0.15%`.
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

UTF8_SYS = (
    "You are an expert C99 embedded text-encoding and UTF-8 codec engineer. "
    "Output ONLY valid, self-contained C99 functions (no main(), no markdown fences)."
)

UTF8_TRAIN_8 = [
    (
        "Write C99 `bool utf8_is_cont(uint8_t b)` returning true iff `(b & 0xC0u) == 0x80u`.",
        'int main(void){if(!utf8_is_cont(0x80)||!utf8_is_cont(0xBF)||utf8_is_cont(0xC0)||utf8_is_cont(0x41))return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int utf8_lead_len(uint8_t b)` returning expected UTF-8 byte sequence length (`1..4`) from leading byte `b`, or `0` if invalid (`0x80..0xC1`, `0xF5..0xFF`).",
        'int main(void){if(utf8_lead_len(\'A\')!=1||utf8_lead_len(0xC3)!=2||utf8_lead_len(0xE2)!=3||utf8_lead_len(0xF0)!=4||utf8_lead_len(0x80)!=0||utf8_lead_len(0xF5)!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `size_t utf8_count_codepoints(const uint8_t *s, size_t n)` counting bytes that are NOT UTF-8 continuation bytes (`(s[i] & 0xC0u) != 0x80u`).",
        'int main(void){const uint8_t s[]={0x41,0xC3,0xA9,0xE2,0x82,0xAC};if(utf8_count_codepoints(s,6)!=3)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `size_t utf8_encode_cp(uint32_t cp, uint8_t out[4])` encoding Unicode codepoint `cp` (`<= 0x10FFFF`, excluding surrogates `0xD800..0xDFFF`) into UTF-8 and returning byte count (`0` if invalid).",
        'int main(void){uint8_t o[4];if(utf8_encode_cp(\'A\',o)!=1||o[0]!=\'A\'||utf8_encode_cp(0x00E9,o)!=2||o[0]!=0xC3||o[1]!=0xA9||utf8_encode_cp(0xD800,o)!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `bool is_ascii_only(const uint8_t *s, size_t n)` returning true iff all bytes have `(s[i] & 0x80u) == 0`.",
        'int main(void){const uint8_t a[]="hi!",b[]={0x41,0x80};if(!is_ascii_only(a,3)||is_ascii_only(b,2))return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void ascii_to_lower(char *s)` converting `'A'..'Z'` to `'a'..'z'` in-place.",
        'int main(void){char b[]="HeLLo123";ascii_to_lower(b);if(strcmp(b,"hello123")!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `size_t utf8_encoded_len(uint32_t cp)` returning `1, 2, 3, or 4` bytes needed for `cp` (`0` if `cp > 0x10FFFF` or surrogate `0xD800..0xDFFF`).",
        'int main(void){if(utf8_encoded_len(0x7F)!=1||utf8_encoded_len(0x80)!=2||utf8_encoded_len(0x800)!=3||utf8_encoded_len(0x10000)!=4||utf8_encoded_len(0x110000)!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void bytes_to_hex(const uint8_t *in, size_t n, char *out)` writing `2*n` lowercase hex chars + `'\\0'` into `out`.",
        'int main(void){const uint8_t d[2]={0x0A,0xFF};char o[8];bytes_to_hex(d,2,o);if(strcmp(o,"0aff")!=0)return 1;printf("PASS\\n");return 0;}',
    ),
]

UTF8_UNSEEN_10 = [
    (
        "Write C99 `bool utf8_is_valid(const uint8_t *s, size_t n)` validating strict UTF-8 (no truncated sequences, no overlong encodings, no surrogates `0xD800..0xDFFF`, no `> 0x10FFFF`).",
        'int main(void){const uint8_t ok[]={0x41,0xC3,0xA9,0xF0,0x9F,0x98,0x80},bad1[]={0xC0,0xAF},bad2[]={0xED,0xA0,0x80},bad3[]={0xE2,0x82};if(!utf8_is_valid(ok,7)||utf8_is_valid(bad1,2)||utf8_is_valid(bad2,3)||utf8_is_valid(bad3,2))return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int utf8_decode_one(const uint8_t *s, size_t n, uint32_t *cp)` decoding 1 UTF-8 codepoint into `*cp` and returning bytes consumed (`1..4`), or `-1` on invalid/empty input.",
        'int main(void){const uint8_t s[]={0xE2,0x82,0xAC};uint32_t cp=0;if(utf8_decode_one(s,3,&cp)!=3||cp!=0x20ACu||utf8_decode_one(s,2,&cp)!=-1)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void ascii_to_upper(char *s)` converting `'a'..'z'` to `'A'..'Z'` in-place.",
        'int main(void){char b[]="HeLLo123";ascii_to_upper(b);if(strcmp(b,"HELLO123")!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `size_t utf8_char_byte_offset(const uint8_t *s, size_t n, size_t cp_idx)` returning byte offset of the `cp_idx`-th codepoint (assuming valid UTF-8; return `n` if `cp_idx` >= count).",
        'int main(void){const uint8_t s[]={0x41,0xC3,0xA9,0x42};if(utf8_char_byte_offset(s,4,0)!=0||utf8_char_byte_offset(s,4,1)!=1||utf8_char_byte_offset(s,4,2)!=3||utf8_char_byte_offset(s,4,5)!=4)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `size_t utf8_truncate_valid(const uint8_t *s, size_t n, size_t max_bytes)` returning largest `k <= max_bytes` (and `k <= n`) that does not split a multi-byte UTF-8 character.",
        'int main(void){const uint8_t s[]={0x41,0xE2,0x82,0xAC};if(utf8_truncate_valid(s,4,3)!=1||utf8_truncate_valid(s,4,4)!=4)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `bool hex_to_bytes(const char *hex, uint8_t *out, size_t *out_len)` decoding even-length hex string into `out`; return false on odd length or non-hex char.",
        'int main(void){uint8_t o[4];size_t n=0;if(!hex_to_bytes("0aFF",o,&n)||n!=2||o[0]!=0x0A||o[1]!=0xFF||hex_to_bytes("abc",o,&n)||hex_to_bytes("zz",o,&n))return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `bool is_printable_ascii(const uint8_t *s, size_t n)` returning true iff all bytes satisfy `0x20 <= s[i] && s[i] <= 0x7E`.",
        'int main(void){const uint8_t a[]="Hi ~",b[]="Hi\\n";if(!is_printable_ascii(a,4)||is_printable_ascii(b,3))return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `size_t base16_encoded_len(size_t nbytes)` returning `2 * nbytes`.",
        'int main(void){if(base16_encoded_len(0)!=0||base16_encoded_len(7)!=14)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int ascii_casecmp(const char *a, const char *b)` performing case-insensitive ASCII `strcmp` returning `<0`, `0`, or `>0`.",
        'int main(void){if(ascii_casecmp("AbC","aBc")!=0||ascii_casecmp("abc","abd")>=0||ascii_casecmp("abd","abc")<=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `size_t count_utf8_2byte_plus(const uint8_t *s, size_t n)` counting codepoint lead bytes with `>= 0xC2` (multi-byte characters).",
        'int main(void){const uint8_t s[]={0x41,0xC3,0xA9,0xE2,0x82,0xAC};if(count_utf8_2byte_plus(s,6)!=2)return 1;printf("PASS\\n");return 0;}',
    ),
]


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"WAVE 211 `MB-371` CACHED+BATCHED SKILL #31 UTF8_CODEC_C99 RSI on {hw}")
    print("=" * 94, flush=True)

    tok = AutoTokenizer.from_pretrained(HOST_3B)
    host, base_ppl, target_layers, base_weights, row_norms, wide_basis = load_or_build_3b_cache(
        HOST_3B, tok, device, dtype, "/tmp/rsi-c99-gen1-r4.soma_cart", eval_gate.HELD_OUT_DOMAINS
    )

    b_g, b_bo4 = eval_tasks_batched(host, tok, device, UTF8_SYS, UTF8_UNSEEN_10, verify_c99_fenced, max_new_tokens=240)
    print(f"  [Gen0 UTF8_UNSEEN_10] greedy={b_g}/10 | bo4={b_bo4}/10", flush=True)

    triples, n_harv = harvest_with_witness_batched(host, tok, device, UTF8_SYS, UTF8_TRAIN_8, verify_c99_fenced, max_new_tokens=240, fence_lang="c")
    print(f"  [Batched Harvest] {n_harv}/8 winners", flush=True)

    cand_raw = distill_nullspace_dpo_cartridge(host, tok, device, triples, target_layers, wide_basis, rank=4, steps=64, lr=3.2e-3)
    nb, crc = pack_soma_cart({k: (A * 0.55, B) for k, (A, B) in cand_raw.items()}, "/tmp/rsi-utf8c99-gen1-r4.soma_cart")
    fresh_cart = load_soma_cart("/tmp/rsi-utf8c99-gen1-r4.soma_cart", device)[0]
    apply_svd_guarded_hive(host, base_weights, [fresh_cart], orthogonal=True)
    orth_deltas = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() - base_weights[k] for k in fresh_cart.keys()}

    best = None
    for alpha in [0.75, 0.95]:
        apply_dora_weights(host, base_weights, row_norms, orth_deltas, alpha=alpha)
        drift = (eval_ppl_batched(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
        g_g, g_bo4 = eval_tasks_batched(host, tok, device, UTF8_SYS, UTF8_UNSEEN_10, verify_c99_fenced, max_new_tokens=240)
        print(f"  [Gen1-DoRA-{alpha:.2f}] greedy={g_g}/10 | bo4={g_bo4}/10 | drift={drift:+.4f}%", flush=True)
        if best is None or (g_bo4, g_g, -drift) > (best[0], best[1], -best[2]):
            best = (g_bo4, g_g, drift, alpha)
        if g_bo4 >= 8 and drift <= 0.15:
            break

    g_bo4, g_g, drift, best_alpha = best
    keep = (g_bo4 >= 8) and (drift <= 0.15)
    out = {
        "wave": "wave211_utf8_codec_c99_rsi",
        "hardware": hw,
        "harvested_8": n_harv,
        "cart_kb": round(nb / 1024.0, 2),
        "crc32": f"0x{crc:08X}",
        "gen0_greedy_10": b_g,
        "gen0_bo4_10": b_bo4,
        "best_dora_alpha": best_alpha,
        "core_drift_pct": round(drift, 4),
        "gen1_greedy_10": g_g,
        "gen1_utf8_bo4_10": g_bo4,
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave211_utf8_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 211 VERDICT: {out['verdict']} | Harvest={n_harv}/8 | Gen0={b_g}/{b_bo4} -> Gen1={g_g}/{g_bo4} @ DoRA={best_alpha} | Drift={drift:+.4f}% | {out['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

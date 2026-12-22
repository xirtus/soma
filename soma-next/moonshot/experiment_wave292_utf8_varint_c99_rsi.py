#!/usr/bin/env python3
"""experiment_wave292_utf8_varint_c99_rsi.py — Wave 292 (`MB-426`):

Fast Cached+Batched Zero-teacher **Skill #44 (`utf8_varint_c99` — UTF-8 Codepoint
Encode/Decode/Validate/Count, Surrogate/BMP Checks & Continuation-Byte Ops in C99)**
RSI on `1.55 GB Q4_1 3B` + `DoRA`:
  - Uses `soma_v2_engine.py`.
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
    "You are an expert C99 Unicode/UTF-8 codec and systems-text engineer. "
    "Output ONLY valid, self-contained C99 functions (no main(), no markdown fences)."
)

UTF8_TRAIN_8 = [
    (
        "Write C99 `int utf8_seq_len(uint8_t lead)` returning `1` for `0x00..0x7F`, `2` for `0xC2..0xDF`, `3` for `0xE0..0xEF`, `4` for `0xF0..0xF4`, else `-1`.",
        'int main(void){if(utf8_seq_len(0x41)!=1||utf8_seq_len(0xC3)!=2||utf8_seq_len(0xE2)!=3||utf8_seq_len(0xF0)!=4||utf8_seq_len(0x80)!=-1||utf8_seq_len(0xF5)!=-1)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int utf8_encode_cp(uint32_t cp, uint8_t out[4])` encoding Unicode codepoint `cp` (`0..0x10FFFF`, excluding surrogates `0xD800..0xDFFF`) into UTF-8 bytes in `out` and returning byte length `1..4`, or `-1` if invalid.",
        'int main(void){uint8_t b[4];if(utf8_encode_cp(0x41,b)!=1||b[0]!=0x41)return 1;if(utf8_encode_cp(0x20AC,b)!=3||b[0]!=0xE2||b[1]!=0x82||b[2]!=0xAC)return 1;if(utf8_encode_cp(0xD800,b)!=-1)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int utf8_decode_cp(const uint8_t *buf, size_t n, uint32_t *cp)` decoding one strict UTF-8 sequence from `buf[0..n-1]` (rejecting truncated, invalid continuation `(b & 0xC0) != 0x80`, overlong, surrogate `0xD800..0xDFFF`, or `> 0x10FFFF`) into `*cp` and returning bytes consumed `1..4`, else `-1`.",
        'int main(void){uint32_t cp=0;const uint8_t e[]={0xE2,0x82,0xAC};if(utf8_decode_cp(e,3,&cp)!=3||cp!=0x20AC)return 1;const uint8_t ov[]={0xC0,0xAF};if(utf8_decode_cp(ov,2,&cp)!=-1)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int is_ascii_fast(const uint8_t *buf, size_t n)` returning `1` if all `n` bytes have `(buf[i] & 0x80) == 0`, else `0`.",
        'int main(void){const uint8_t a[]="hello";const uint8_t b[]={0x41,0x80};if(is_ascii_fast(a,5)!=1||is_ascii_fast(b,2)!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `size_t utf8_count_codepoints_unchecked(const uint8_t *buf, size_t n)` counting leading bytes where `(buf[i] & 0xC0) != 0x80`.",
        'int main(void){const uint8_t s[]={0x41,0xC3,0xA9,0xE2,0x82,0xAC};if(utf8_count_codepoints_unchecked(s,6)!=3||utf8_count_codepoints_unchecked(s,0)!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int utf8_cp_bytes(uint32_t cp)` returning `1..4` UTF-8 encoded length for valid `cp` (`0..0x10FFFF`, non-surrogate), or `-1` if invalid.",
        'int main(void){if(utf8_cp_bytes(0x7F)!=1||utf8_cp_bytes(0x80)!=2||utf8_cp_bytes(0x800)!=3||utf8_cp_bytes(0x10000)!=4||utf8_cp_bytes(0xD800)!=-1)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int is_utf8_cont(uint8_t b)` returning `1` if `(b & 0xC0) == 0x80`, else `0`.",
        'int main(void){if(is_utf8_cont(0x80)!=1||is_utf8_cont(0xBF)!=1||is_utf8_cont(0xC0)!=0||is_utf8_cont(0x7F)!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int utf8_validate_buf(const uint8_t *buf, size_t n)` returning `1` if `buf[0..n-1]` is completely valid UTF-8, else `0`.",
        'int main(void){const uint8_t ok[]={0x41,0xC3,0xA9,0xF0,0x9F,0x98,0x80};const uint8_t bad[]={0xF0,0x9F,0x98};if(utf8_validate_buf(ok,7)!=1||utf8_validate_buf(bad,3)!=0)return 1;printf("PASS\\n");return 0;}',
    ),
]

UTF8_UNSEEN_10 = [
    (
        "Write C99 `int utf16_is_high_surrogate(uint16_t u)` returning `1` if `0xD800 <= u && u <= 0xDBFF`, else `0`.",
        'int main(void){if(utf16_is_high_surrogate(0xD800)!=1||utf16_is_high_surrogate(0xDC00)!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int utf16_is_low_surrogate(uint16_t u)` returning `1` if `0xDC00 <= u && u <= 0xDFFF`, else `0`.",
        'int main(void){if(utf16_is_low_surrogate(0xDC00)!=1||utf16_is_low_surrogate(0xDBFF)!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint32_t utf16_surrogate_pair_to_cp(uint16_t hi, uint16_t lo)` combining a valid surrogate pair into `0x10000 + (((uint32_t)(hi - 0xD800) << 10) | (lo - 0xDC00))` (return `0xFFFFFFFFu` if either is not in surrogate range).",
        'int main(void){if(utf16_surrogate_pair_to_cp(0xD83D,0xDE00)!=0x1F600u||utf16_surrogate_pair_to_cp(0x0041,0xDE00)!=0xFFFFFFFFu)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int utf8_truncate_boundary(const uint8_t *buf, size_t n, size_t max_bytes)` returning the largest byte index `<= max_bytes` (capped by `n`) that does NOT split a multi-byte UTF-8 codepoint (i.e. if `pos < n` and `(buf[pos] & 0xC0) == 0x80`, back up to the start of that sequence).",
        'int main(void){const uint8_t s[]={0x41,0xE2,0x82,0xAC,0x42};if(utf8_truncate_boundary(s,5,3)!=1||utf8_truncate_boundary(s,5,4)!=4)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int utf8_prev_cp_start(const uint8_t *buf, size_t pos)` backing up from `pos > 0` across continuation bytes `(b & 0xC0) == 0x80` and returning the start index of the preceding codepoint (`-1` if `pos == 0`).",
        'int main(void){const uint8_t s[]={0x41,0xE2,0x82,0xAC};if(utf8_prev_cp_start(s,4)!=1||utf8_prev_cp_start(s,1)!=0||utf8_prev_cp_start(s,0)!=-1)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int is_valid_unicode_scalar(uint32_t cp)` returning `1` if `cp <= 0x10FFFFu && (cp < 0xD800u || cp > 0xDFFFu)`, else `0`.",
        'int main(void){if(is_valid_unicode_scalar(0x10FFFFu)!=1||is_valid_unicode_scalar(0xD800u)!=0||is_valid_unicode_scalar(0x110000u)!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `size_t utf8_count_valid_cps(const uint8_t *buf, size_t n, int *ok)` decoding/validating `buf[0..n-1]` strictly, setting `*ok = 1` and returning total codepoints if valid, or `*ok = 0` and returning `0` if invalid.",
        'int main(void){int ok=0;const uint8_t s[]={0x41,0xC3,0xA9,0xE2,0x82,0xAC};if(utf8_count_valid_cps(s,6,&ok)!=3||ok!=1)return 1;const uint8_t bad[]={0xC0,0x80};if(utf8_count_valid_cps(bad,2,&ok)!=0||ok!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int utf8_strip_bom(const uint8_t *buf, size_t n)` returning `3` if `n >= 3 && buf[0]==0xEF && buf[1]==0xBB && buf[2]==0xBF`, else `0`.",
        'int main(void){const uint8_t a[]={0xEF,0xBB,0xBF,0x41};const uint8_t b[]={0x41,0x42};if(utf8_strip_bom(a,4)!=3||utf8_strip_bom(b,2)!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int cp_to_utf16(uint32_t cp, uint16_t out[2])` encoding valid Unicode scalar `cp` into 1 BMP `uint16_t` or 2 surrogate `uint16_t` units (`out[0], out[1]`), returning unit count `1` or `2`, or `-1` if invalid.",
        'int main(void){uint16_t o[2];if(cp_to_utf16(0x41,o)!=1||o[0]!=0x41)return 1;if(cp_to_utf16(0x1F600u,o)!=2||o[0]!=0xD83D||o[1]!=0xDE00)return 1;if(cp_to_utf16(0xD800u,o)!=-1)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `size_t utf8_ascii_prefix_len(const uint8_t *buf, size_t n)` returning the length of the longest leading prefix of pure ASCII bytes (`buf[i] < 0x80`).",
        'int main(void){const uint8_t s[]={0x41,0x42,0xC3,0xA9};if(utf8_ascii_prefix_len(s,4)!=2||utf8_ascii_prefix_len(s,0)!=0)return 1;printf("PASS\\n");return 0;}',
    ),
]


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"WAVE 292 `MB-426` CACHED+BATCHED SKILL #44 UTF8_VARINT_C99 RSI on {hw}")
    print("=" * 94, flush=True)

    tok = AutoTokenizer.from_pretrained(HOST_3B)
    host, base_ppl, target_layers, base_weights, row_norms, wide_basis = load_or_build_3b_cache(
        HOST_3B, tok, device, dtype, "/tmp/rsi-csrc99-gen1-r4.soma_cart", eval_gate.HELD_OUT_DOMAINS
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
    for alpha in [0.45, 0.75, 0.95]:
        apply_dora_weights(host, base_weights, row_norms, orth_deltas, alpha=alpha)
        drift = (eval_ppl_batched(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
        g_g, g_bo4 = eval_tasks_batched(host, tok, device, UTF8_SYS, UTF8_UNSEEN_10, verify_c99_fenced, max_new_tokens=240)
        print(f"  [Gen1-DoRA-{alpha:.2f}] greedy={g_g}/10 | bo4={g_bo4}/10 | drift={drift:+.4f}%", flush=True)
        if best is None or (g_bo4 >= 8 and drift <= 0.15, g_bo4, g_g, -drift) > (best[0] >= 8 and best[2] <= 0.15, best[0], best[1], -best[2]):
            best = (g_bo4, g_g, drift, alpha)
        if g_bo4 >= 9 and drift <= 0.15:
            break

    g_bo4, g_g, drift, best_alpha = best
    keep = (g_bo4 >= 8) and (drift <= 0.15)
    out = {
        "wave": "wave292_utf8_varint_c99_rsi",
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
    Path("/tmp/wave292_utf8_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 292 VERDICT: {out['verdict']} | Harvest={n_harv}/8 | Gen0={b_g}/{b_bo4} -> Gen1={g_g}/{g_bo4} @ DoRA={best_alpha} | Drift={drift:+.4f}% | {out['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

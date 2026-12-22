#!/usr/bin/env python3
"""experiment_wave258_table_fsm_c99_rsi.py — Wave 258 (`MB-394`):

Fast Cached+Batched Zero-teacher **Skill #37 (`table_fsm_c99` — Embedded Table-Driven
State Machines, Protocol Frame Decoders, Debounce/Watchdog Counters & LUT C99)**
RSI on `1.55 GB Q4_1 3B` + `DoRA`:
  - Uses `soma_v2_engine.py`.
  - Keep Gate: `gen1_fsm_bo4_10 >= 8/10` AND `core_drift_pct <= +0.15%`.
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

FSM_SYS = (
    "You are an expert C99 embedded systems and protocol state-machine engineer. "
    "Output ONLY valid, self-contained C99 functions (no main(), no markdown fences)."
)

FSM_TRAIN_8 = [
    (
        "Write C99 `int fsm_step_lut(const int *table, int n_events, int state, int event)` returning `table[state * n_events + event]` if `state >= 0 && event >= 0 && event < n_events`, else `-1`.",
        'int main(void){const int t[6]={1,0,2,1,0,2};if(fsm_step_lut(t,2,0,0)!=1||fsm_step_lut(t,2,1,0)!=2||fsm_step_lut(t,2,0,2)!=-1)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int debounce_update(int *cnt, int *stable, int raw_bit, int thresh)` incrementing `*cnt` up to `thresh` when `raw_bit != *stable`, resetting `*cnt = 0` when `raw_bit == *stable`, and flipping `*stable = raw_bit; *cnt = 0` once `*cnt >= thresh`. Return `*stable`.",
        'int main(void){int c=0,s=0;if(debounce_update(&c,&s,1,3)!=0||debounce_update(&c,&s,1,3)!=0||debounce_update(&c,&s,1,3)!=1)return 1;if(debounce_update(&c,&s,0,3)!=1||debounce_update(&c,&s,1,3)!=1||c!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int find_sync_pair(const uint8_t *buf, size_t n, uint8_t b0, uint8_t b1)` returning the first index `i` (`0 <= i + 1 < n`) where `buf[i] == b0 && buf[i + 1] == b1`, or `-1` if not found.",
        'int main(void){const uint8_t b[]={0x11,0xAA,0x55,0x22};if(find_sync_pair(b,4,0xAA,0x55)!=1||find_sync_pair(b,4,0x55,0xAA)!=-1)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint8_t xor_checksum_u8(const uint8_t *buf, size_t n)` returning the XOR of all `n` bytes in `buf` (0 if `n == 0`).",
        'int main(void){const uint8_t b[]={0x12,0x34,0x12};if(xor_checksum_u8(b,3)!=0x34||xor_checksum_u8(b,0)!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int slip_count_encoded(const uint8_t *src, size_t n)` returning the encoded byte length of `src` under SLIP framing (0xC0 -> 2 bytes, 0xDB -> 2 bytes, any other byte -> 1 byte), plus 1 for the trailing 0xC0 END byte.",
        'int main(void){const uint8_t b[]={0x01,0xC0,0xDB,0x02};if(slip_count_encoded(b,4)!=7||slip_count_encoded(b,0)!=1)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int watchdog_tick(int *rem, int kick)` setting `*rem = kick` when `kick > 0`, otherwise decrementing `*rem` by 1 if `*rem > 0`; return `1` if `*rem == 0` (expired), else `0`.",
        'int main(void){int r=2;if(watchdog_tick(&r,0)!=0||r!=1||watchdog_tick(&r,0)!=1||r!=0)return 1;if(watchdog_tick(&r,3)!=0||r!=3)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint32_t lut_interp_u32(const uint32_t *lut, size_t n, uint32_t x, uint32_t step)` linearly interpolating `lut[i]` and `lut[i+1]` where `i = x / step` and remainder `r = x % step`, clamping at `lut[n-1]` if `i + 1 >= n`.",
        'int main(void){const uint32_t l[]={0,100,300};if(lut_interp_u32(l,3,5,10)!=50||lut_interp_u32(l,3,15,10)!=200||lut_interp_u32(l,3,99,10)!=300)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int run_fsm_seq(const int *table, int n_events, int init_state, const int *events, size_t n)` stepping `state = table[state * n_events + events[i]]` for each event; return `-1` immediately if any `state < 0` or `events[i] < 0 || events[i] >= n_events`, else final `state`.",
        'int main(void){const int t[6]={1,0,2,1,0,2};const int ev[]={0,0,1};if(run_fsm_seq(t,2,0,ev,3)!=2)return 1;const int bad[]={0,5};if(run_fsm_seq(t,2,0,bad,2)!=-1)return 1;printf("PASS\\n");return 0;}',
    ),
]

FSM_UNSEEN_10 = [
    (
        "Write C99 `int parse_tlv_len(const uint8_t *buf, size_t n, uint8_t target_tag)` scanning sequential TLV records `[tag:1][len:1][val:len]` until `buf + n`; return `len` of the first matching `target_tag` if the full value fits within `n`, else `-1`.",
        'int main(void){const uint8_t b[]={1,2,9,9, 2,3,7,8,9};if(parse_tlv_len(b,9,2)!=3||parse_tlv_len(b,8,2)!=-1||parse_tlv_len(b,9,5)!=-1)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int cobs_encode_len(const uint8_t *src, size_t n)` returning the exact COBS encoded byte count (without trailing 0 delimiter) for `n` bytes: start with 1 overhead byte, add 1 per input byte, and add 1 extra overhead byte whenever 254 consecutive non-zero bytes occur (resetting run count on 0x00 or after 254 non-zeros).",
        'int main(void){const uint8_t a[]={1,2,3};const uint8_t z[]={0,0};if(cobs_encode_len(a,3)!=4||cobs_encode_len(z,2)!=3||cobs_encode_len(a,0)!=1)return 1;uint8_t big[255];for(int i=0;i<255;i++)big[i]=1;if(cobs_encode_len(big,254)!=255||cobs_encode_len(big,255)!=257)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int mealy_step(const int *next_state, const int *out_table, int n_events, int *state, int event)` updating `*state = next_state[(*state)*n_events + event]` and returning `out_table[old_state*n_events + event]`, or returning `-1` without modifying `*state` if `*state < 0 || event < 0 || event >= n_events`.",
        'int main(void){const int ns[]={1,0, 1,0};const int ot[]={10,20, 30,40};int s=0;if(mealy_step(ns,ot,2,&s,0)!=10||s!=1)return 1;if(mealy_step(ns,ot,2,&s,1)!=40||s!=0)return 1;if(mealy_step(ns,ot,2,&s,9)!=-1||s!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int frame_validate_hdr(const uint8_t *buf, size_t n)` validating a frame `[0xAA][0x55][len][payload...][xor_chk]` where `len` is payload length (`n == (size_t)len + 4`) and `xor_chk` equals the XOR of bytes `buf[2 .. 2 + len]`. Return `len` if valid, else `-1`.",
        'int main(void){const uint8_t ok[]={0xAA,0x55,2,0x10,0x20,2^0x10^0x20};const uint8_t bad[]={0xAA,0x55,2,0x10,0x20,0x00};if(frame_validate_hdr(ok,6)!=2||frame_validate_hdr(bad,6)!=-1||frame_validate_hdr(ok,5)!=-1)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int edge_detect_u32(uint32_t *prev, uint32_t cur, uint32_t *rising, uint32_t *falling)` setting `*rising = (~(*prev)) & cur`, `*falling = (*prev) & (~cur)`, updating `*prev = cur`, and returning `1` if `(*rising | *falling) != 0`, else `0`.",
        'int main(void){uint32_t p=0x03,r=0,f=0;if(edge_detect_u32(&p,0x06,&r,&f)!=1||r!=0x04||f!=0x01||p!=0x06)return 1;if(edge_detect_u32(&p,0x06,&r,&f)!=0||r!=0||f!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int ring_counter_step(int *idx, int mod)` advancing `*idx = (*idx + 1) % mod` (if `mod <= 0` return `-1`; if `*idx < 0 || *idx >= mod` wrap safely) and returning the new `*idx`.",
        'int main(void){int i=2;if(ring_counter_step(&i,3)!=0||ring_counter_step(&i,3)!=1||ring_counter_step(&i,0)!=-1)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int gray_lut_decode(uint8_t g)` converting an 8-bit Gray code `g` back to binary `uint8_t` (iteratively `g ^= g >> 4; g ^= g >> 2; g ^= g >> 1;`) and returning it as `int`.",
        'int main(void){if(gray_lut_decode(0)!=0||gray_lut_decode(3)!=2||gray_lut_decode(6)!=4||gray_lut_decode(0x80)!=0xFF)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int hysteresis_band(int state, int val, int low_th, int high_th)` returning `1` if `val >= high_th`, `0` if `val <= low_th`, and preserving `state` (clamped to `0`/`1`) when `low_th < val < high_th`.",
        'int main(void){if(hysteresis_band(0,15,10,20)!=0||hysteresis_band(1,15,10,20)!=1||hysteresis_band(0,20,10,20)!=1||hysteresis_band(1,10,10,20)!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int bcd_to_bin(uint8_t bcd)` converting a packed 2-digit BCD byte `(hi_nibble * 10 + lo_nibble)` to binary `0..99`, or returning `-1` if either nibble is `> 9`.",
        'int main(void){if(bcd_to_bin(0x42)!=42||bcd_to_bin(0x99)!=99||bcd_to_bin(0x00)!=0||bcd_to_bin(0xA1)!=-1||bcd_to_bin(0x1F)!=-1)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int hamming74_syndrome(uint8_t code7)` computing the 3-bit syndrome `s1 = p1^d1^d2^d4`, `s2 = p2^d1^d3^d4`, `s3 = p3^d2^d3^d4` over 1-indexed bits `b1..b7` in `code7 & 0x7F` (`b_k = (code7 >> (k - 1)) & 1`) and returning `(s3 << 2) | (s2 << 1) | s1` (0 if valid, 1..7 error position).",
        'int main(void){if(hamming74_syndrome(0)!=0||hamming74_syndrome(0x7F)!=0)return 1;if(hamming74_syndrome(0x7F ^ (1<<4))!=5)return 1;printf("PASS\\n");return 0;}',
    ),
]


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"WAVE 258 `MB-394` CACHED+BATCHED SKILL #37 TABLE_FSM_C99 RSI on {hw}")
    print("=" * 94, flush=True)

    tok = AutoTokenizer.from_pretrained(HOST_3B)
    host, base_ppl, target_layers, base_weights, row_norms, wide_basis = load_or_build_3b_cache(
        HOST_3B, tok, device, dtype, "/tmp/rsi-pidc99-gen1-r4.soma_cart", eval_gate.HELD_OUT_DOMAINS
    )

    b_g, b_bo4 = eval_tasks_batched(host, tok, device, FSM_SYS, FSM_UNSEEN_10, verify_c99_fenced, max_new_tokens=220)
    print(f"  [Gen0 FSM_UNSEEN_10] greedy={b_g}/10 | bo4={b_bo4}/10", flush=True)

    triples, n_harv = harvest_with_witness_batched(host, tok, device, FSM_SYS, FSM_TRAIN_8, verify_c99_fenced, max_new_tokens=220, fence_lang="c")
    print(f"  [Batched Harvest] {n_harv}/8 winners", flush=True)

    cand_raw = distill_nullspace_dpo_cartridge(host, tok, device, triples, target_layers, wide_basis, rank=4, steps=64, lr=3.2e-3)
    nb, crc = pack_soma_cart({k: (A * 0.55, B) for k, (A, B) in cand_raw.items()}, "/tmp/rsi-fsmc99-gen1-r4.soma_cart")
    fresh_cart = load_soma_cart("/tmp/rsi-fsmc99-gen1-r4.soma_cart", device)[0]
    apply_svd_guarded_hive(host, base_weights, [fresh_cart], orthogonal=True)
    orth_deltas = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() - base_weights[k] for k in fresh_cart.keys()}

    best = None
    for alpha in [0.75, 0.95]:
        apply_dora_weights(host, base_weights, row_norms, orth_deltas, alpha=alpha)
        drift = (eval_ppl_batched(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
        g_g, g_bo4 = eval_tasks_batched(host, tok, device, FSM_SYS, FSM_UNSEEN_10, verify_c99_fenced, max_new_tokens=220)
        print(f"  [Gen1-DoRA-{alpha:.2f}] greedy={g_g}/10 | bo4={g_bo4}/10 | drift={drift:+.4f}%", flush=True)
        if best is None or (g_bo4, g_g, -drift) > (best[0], best[1], -best[2]):
            best = (g_bo4, g_g, drift, alpha)
        if g_bo4 >= 8 and drift <= 0.15:
            break

    g_bo4, g_g, drift, best_alpha = best
    keep = (g_bo4 >= 8) and (drift <= 0.15)
    out = {
        "wave": "wave258_table_fsm_c99_rsi",
        "hardware": hw,
        "harvested_8": n_harv,
        "cart_kb": round(nb / 1024.0, 2),
        "crc32": f"0x{crc:08X}",
        "gen0_greedy_10": b_g,
        "gen0_bo4_10": b_bo4,
        "best_dora_alpha": best_alpha,
        "core_drift_pct": round(drift, 4),
        "gen1_greedy_10": g_g,
        "gen1_fsm_bo4_10": g_bo4,
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave258_fsm_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 258 VERDICT: {out['verdict']} | Harvest={n_harv}/8 | Gen0={b_g}/{b_bo4} -> Gen1={g_g}/{g_bo4} @ DoRA={best_alpha} | Drift={drift:+.4f}% | {out['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

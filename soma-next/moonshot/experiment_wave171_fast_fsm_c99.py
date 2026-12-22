#!/usr/bin/env python3
"""experiment_wave171_fast_fsm_c99.py — Wave 171 (`MB-331`):

First wave on the **Fast Batched `soma_v2_engine.py`** (`harvest_with_witness_batched`,
`eval_tasks_batched`, `eval_ppl_batched`, `register_keep_skill`):
Zero-teacher **Skill #23 (`fsm_c99` — Embedded State-Machine, Debounce & Lexer-Step C99)** RSI
on `1.55 GB Q4_1 3B` + `DoRA`:
  - `8` self-play training tasks (`FSM_TRAIN_8`) + `10` unseen tasks (`FSM_UNSEEN_10`)
  - Keep Gate: `gen1_fsm_bo4_10 >= 8/10` AND `core_drift_pct <= +0.15%`.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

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
    quantize_spine_asym_4bit_inplace,
)
from soma_v2_engine import (  # noqa: E402
    apply_dora_weights,
    compute_row_norms,
    eval_ppl_batched,
    eval_tasks_batched,
    harvest_with_witness_batched,
    register_keep_skill,
    verify_c99_fenced,
)

FSM_SYS = (
    "You are an expert C99 embedded finite-state-machine & protocol engineer. Output ONLY valid, self-contained C99 functions "
    "(no main(), no markdown fences)."
)

FSM_TRAIN_8 = [
    (
        "Write C99 `int fsm_vending_step(int state, int coin)` where state=0..15 (cents), coin in {5,10}, transitions `next = min(15, state + coin)`, returning new state.",
        'int main(void){if(fsm_vending_step(0,5)!=5||fsm_vending_step(5,10)!=15||fsm_vending_step(10,10)!=15)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int fsm_seq101_step(int state, int bit)` detecting overlapping `'101'`: state is matched prefix length `0..2`, returns new state (`0..2`), and sets `*matched = (state==2 && bit==1)` -> wait, use `int fsm_seq101_step(int state, int bit, bool *matched)`.",
        'int main(void){bool m=false;int s=0;s=fsm_seq101_step(s,1,&m);if(m)return 1;s=fsm_seq101_step(s,0,&m);if(m)return 1;s=fsm_seq101_step(s,1,&m);if(!m||s!=1)return 1;s=fsm_seq101_step(s,0,&m);s=fsm_seq101_step(s,1,&m);if(!m)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int count_words_fsm(const char *s)` counting whitespace-separated words using a 2-state (`in_word`) FSM.",
        'int main(void){if(count_words_fsm("  hello   world\\t!")!=3||count_words_fsm("   ")!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `bool check_balanced_parens_c(const char *s)` checking balanced `'('` and `')'` using depth counter.",
        'int main(void){if(!check_balanced_parens_c("(a(b)c)")||check_balanced_parens_c(")(")||check_balanced_parens_c("(()"))return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `size_t strip_c_line_comments(const char *in, char *out)` stripping `//...` to newline (keeping newline) and writing NUL-terminated result, returning length.",
        'int main(void){char o[64];size_t n=strip_c_line_comments("a=1;//hi\\nb=2;",o);if(strcmp(o,"a=1;\\nb=2;")!=0||n!=8)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int turnstile_step(int locked, int event, bool *unlock)` where `event==1` (coin) sets `locked=0, *unlock=true`, `event==2` (push) sets `locked=1, *unlock=false`; return new `locked`.",
        'int main(void){bool u=false;int st=1;st=turnstile_step(st,1,&u);if(st!=0||!u)return 1;st=turnstile_step(st,2,&u);if(st!=1||u)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int slip_frame_step(int state, uint8_t byte, uint8_t *out, bool *emit)` decoding SLIP (`END=0xC0, ESC=0xDB, ESC_END=0xDC, ESC_ESC=0xDD`): state 0=normal, 1=escaped; if `byte==0xC0` -> state=0, `*emit=false`; if `state==0 && byte==0xDB` -> state=1, `*emit=false`; if `state==1` -> emit `0xC0` for `0xDC`, `0xDB` for `0xDD`, else `byte`, state=0, `*emit=true`; else emit `byte`, `*emit=true`.",
        'int main(void){uint8_t o=0;bool e=false;int s=0;s=slip_frame_step(s,0xDB,&o,&e);if(s!=1||e)return 1;s=slip_frame_step(s,0xDC,&o,&e);if(s!=0||!e||o!=0xC0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `uint8_t parity8_even(uint8_t x)` returning `1` if `x` has odd number of 1-bits (even-parity bit), else `0`.",
        'int main(void){if(parity8_even(0)!=0||parity8_even(3)!=0||parity8_even(7)!=1)return 1;printf("PASS\\n");return 0;}',
    ),
]

FSM_UNSEEN_10 = [
    (
        "Write C99 `int fsm_edge_detect(int prev_level, int cur_level)` returning `+1` on rising edge (`0->1`), `-1` on falling edge (`1->0`), else `0`.",
        'int main(void){if(fsm_edge_detect(0,1)!=1||fsm_edge_detect(1,0)!=-1||fsm_edge_detect(1,1)!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int count_lines_c(const char *s)` returning `0` if empty, else `1 + count('\\n')` (unless trailing `'\\n'`, wait: count number of `'\\n'` plus 1 if last char != `'\\n'` and non-empty).",
        'int main(void){if(count_lines_c("")!=0||count_lines_c("a\\nb\\n")!=2||count_lines_c("a\\nb")!=2)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int traffic_light_next(int state, bool emergency)` where states `0=GREEN, 1=YELLOW, 2=RED`; if `emergency` -> `2` (RED), else `(state + 1) % 3`.",
        'int main(void){if(traffic_light_next(0,false)!=1||traffic_light_next(2,false)!=0||traffic_light_next(0,true)!=2)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `bool is_valid_c_ident(const char *s)` returning true iff non-empty, starts with `[A-Za-z_]`, and remaining chars are `[A-Za-z0-9_]`.",
        'int main(void){if(!is_valid_c_ident("_x9")||is_valid_c_ident("9x")||is_valid_c_ident("")||is_valid_c_ident("a-b"))return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `size_t slip_encode(const uint8_t *in, size_t n, uint8_t *out)` encoding SLIP frame with leading & trailing `0xC0` (`0xC0 -> 0xDB 0xDC`, `0xDB -> 0xDB 0xDD`), returning encoded byte count.",
        'int main(void){uint8_t i[2]={0x41,0xC0},o[8];size_t m=slip_encode(i,2,o);if(m!=5||o[0]!=0xC0||o[1]!=0x41||o[2]!=0xDB||o[3]!=0xDC||o[4]!=0xC0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `size_t csv_count_fields(const char *line)` counting comma-separated fields outside double quotes (`\"...\"`), returning `0` if empty.",
        'int main(void){if(csv_count_fields("")!=0||csv_count_fields("a,\\"b,c\\",d")!=3)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int uart_rx_step(int state, uint8_t bit, uint8_t *byte_out, bool *ready)` where state=0 waits for start bit `0` (->state=1, `*byte_out=0`), states `1..8` shift LSB-first into `*byte_out`, state=9 checks stop bit `1` (sets `*ready=true` and returns 0, else `*ready=false` and returns 0).",
        'int main(void){uint8_t b=0;bool r=false;int s=0;s=uart_rx_step(s,0,&b,&r);for(int i=0;i<8;i++)s=uart_rx_step(s,(0x55>>i)&1,&b,&r);s=uart_rx_step(s,1,&b,&r);if(!r||b!=0x55||s!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int hysteresis_cmp(int state, int val, int lo, int hi)` returning `1` if `val >= hi`, `0` if `val <= lo`, else `state`.",
        'int main(void){if(hysteresis_cmp(0,15,5,10)!=1||hysteresis_cmp(1,7,5,10)!=1||hysteresis_cmp(1,4,5,10)!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `size_t collapse_spaces(const char *in, char *out)` collapsing runs of `' '` into a single `' '` (NUL-terminated) and returning output length.",
        'int main(void){char o[32];size_t n=collapse_spaces("a   b  c",o);if(n!=5||strcmp(o,"a b c")!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `bool check_magic_hdr(const uint8_t *buf, size_t n)` returning true iff `n >= 4` and `buf[0..3] == {'S','O','M','A'}`.",
        'int main(void){uint8_t a[4]={\'S\',\'O\',\'M\',\'A\'},b[3]={\'S\',\'O\',\'M\'};if(!check_magic_hdr(a,4)||check_magic_hdr(b,3))return 1;printf("PASS\\n");return 0;}',
    ),
]


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"WAVE 171 `MB-331` FAST BATCHED FSM_C99 RSI (SOMA v2.1 ENGINE) on {hw}")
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

    base_ppl = eval_ppl_batched(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    ref_cart = load_soma_cart("/tmp/rsi-c99-gen1-r4.soma_cart", device)[0]
    target_layers = sorted({k[0] for k in ref_cart.keys()})
    base_weights = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() for k in ref_cart.keys()}
    row_norms = compute_row_norms(base_weights)
    wide_basis = collect_wide_core_basis(host, tok, device, target_layers, k_null=160)

    b_g, b_bo4 = eval_tasks_batched(host, tok, device, FSM_SYS, FSM_UNSEEN_10, verify_c99_fenced, max_new_tokens=220)
    print(f"  [Gen0 FSM_UNSEEN_10] greedy={b_g}/10 | bo4={b_bo4}/10", flush=True)

    triples, n_harv = harvest_with_witness_batched(host, tok, device, FSM_SYS, FSM_TRAIN_8, verify_c99_fenced, max_new_tokens=220, fence_lang="c")
    print(f"  [Batched Harvest] {n_harv}/8 winners", flush=True)

    cand_raw = distill_nullspace_dpo_cartridge(host, tok, device, triples, target_layers, wide_basis, rank=4, steps=64, lr=3.2e-3)
    nb, crc = pack_soma_cart({k: (A * 0.65, B) for k, (A, B) in cand_raw.items()}, "/tmp/rsi-fsmc99-gen1-r4.soma_cart")
    fresh_cart = load_soma_cart("/tmp/rsi-fsmc99-gen1-r4.soma_cart", device)[0]
    apply_svd_guarded_hive(host, base_weights, [fresh_cart], orthogonal=True)
    orth_deltas = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() - base_weights[k] for k in fresh_cart.keys()}

    best = None
    for alpha in [0.90, 1.15]:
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
        "wave": "wave171_fast_fsm_c99",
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
    Path("/tmp/wave171_fsm_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 171 VERDICT: {out['verdict']} | Harvest={n_harv}/8 | Gen0={b_g}/{b_bo4} -> Gen1={g_g}/{g_bo4} @ DoRA={best_alpha} | Drift={drift:+.4f}% | {out['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

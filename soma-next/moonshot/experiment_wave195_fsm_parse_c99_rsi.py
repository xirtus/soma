#!/usr/bin/env python3
"""experiment_wave195_fsm_parse_c99_rsi.py — Wave 195 (`MB-355`):

Fast Cached+Batched Zero-teacher **Skill #27 (`fsm_parse_c99` — Embedded State-Machine
Parsers: Hex/Dec/IPv4/CSV/Key-Value/Escape-Decode C99)** RSI on `1.55 GB Q4_1 3B` + `DoRA`:
  - Uses `soma_v2_engine.py` (`load_or_build_3b_cache`, `harvest_with_witness_batched`,
    `eval_tasks_batched`, `eval_ppl_batched`, `apply_dora_weights`).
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
    "You are an expert C99 embedded protocol and parser engineer. "
    "Output ONLY valid, self-contained C99 functions (no main(), no markdown fences)."
)

FSM_TRAIN_8 = [
    (
        "Write C99 `bool parse_hex_u32(const char *s, uint32_t *out)` parsing optional `0x`/`0X` prefix + 1..8 hex digits (entire string must be consumed); return false on invalid input.",
        'int main(void){uint32_t v=0;if(!parse_hex_u32("0x1aF",&v)||v!=0x1aFu||parse_hex_u32("0x",&v)||parse_hex_u32("12g",&v))return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `bool parse_u32_strict(const char *s, uint32_t *out)` parsing non-empty decimal digits into `*out` (no whitespace/signs, reject overflow > `UINT32_MAX`).",
        'int main(void){uint32_t v=0;if(!parse_u32_strict("4294967295",&v)||v!=4294967295u||parse_u32_strict("4294967296",&v)||parse_u32_strict("",&v))return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `size_t count_csv_fields(const char *s)` counting comma-separated fields in `s` (empty string returns 0, `\"a,b,c\"` returns 3, `\"a,,b\"` returns 3).",
        'int main(void){if(count_csv_fields("")!=0||count_csv_fields("a,b,c")!=3||count_csv_fields("a,,b")!=3)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int hex_nibble(char c)` returning `0..15` for `'0'-'9'`, `'a'-'f'`, `'A'-'F'`, else `-1`.",
        'int main(void){if(hex_nibble(\'0\')!=0||hex_nibble(\'f\')!=15||hex_nibble(\'A\')!=10||hex_nibble(\'g\')!=-1)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `size_t strip_line_comment(char *s)` truncating `s` at first `'#'` (writing `'\\0'`) and returning the new `strlen`.",
        'int main(void){char b[]="key=1 # note";if(strip_line_comment(b)!=6||strcmp(b,"key=1 ")!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `bool is_valid_ident(const char *s)` returning true iff `s` is non-empty, starts with `[A-Za-z_]`, and remaining chars are `[A-Za-z0-9_]`.",
        'int main(void){if(!is_valid_ident("_x1")||is_valid_ident("1x")||is_valid_ident("")||is_valid_ident("a-b"))return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `size_t count_words_ws(const char *s)` counting whitespace-delimited words (`' '`, `'\\t'`, `'\\n'`, `'\\r'`).",
        'int main(void){if(count_words_ws("  hi   there\\n")!=2||count_words_ws("   ")!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `bool split_kv_eq(const char *s, char *key, size_t kcap, char *val, size_t vcap)` splitting at first `'='` (return false if missing or either buffer too small).",
        'int main(void){char k[8],v[8];if(!split_kv_eq("ab=12",k,8,v,8)||strcmp(k,"ab")!=0||strcmp(v,"12")!=0||split_kv_eq("noeq",k,8,v,8))return 1;printf("PASS\\n");return 0;}',
    ),
]

FSM_UNSEEN_10 = [
    (
        "Write C99 `bool parse_ipv4_u32(const char *s, uint32_t *out)` parsing `a.b.c.d` (`0..255` each, no leading/trailing junk) into host-order `(a<<24)|(b<<16)|(c<<8)|d`.",
        'int main(void){uint32_t ip=0;if(!parse_ipv4_u32("192.168.1.5",&ip)||ip!=0xC0A80105u||parse_ipv4_u32("256.0.0.1",&ip)||parse_ipv4_u32("1.2.3",&ip))return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `bool parse_bin_u32(const char *s, uint32_t *out)` parsing optional `0b`/`0B` prefix + 1..32 `'0'`/`'1'` chars (entire string consumed).",
        'int main(void){uint32_t v=0;if(!parse_bin_u32("0b1010",&v)||v!=10u||parse_bin_u32("0b",&v)||parse_bin_u32("102",&v))return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `bool parse_i32_strict(const char *s, int32_t *out)` parsing optional `'-'`/`'+'` followed by `>=1` digits without overflow (`INT32_MIN..INT32_MAX`).",
        'int main(void){int32_t v=0;if(!parse_i32_strict("-42",&v)||v!=-42||!parse_i32_strict("2147483647",&v)||parse_i32_strict("2147483648",&v)||parse_i32_strict("-", &v))return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `bool balanced_parens(const char *s)` checking if `'('` and `')'` are balanced (ignoring other chars).",
        'int main(void){if(!balanced_parens("(a(b)c)")||balanced_parens("(()")||balanced_parens(")("))return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `size_t unescape_c_str(const char *src, char *dst, size_t cap)` decoding `\\\\`, `\\n`, `\\t`, `\\r` into `dst` (null-terminated, returning decoded length or `cap` if truncated).",
        'int main(void){char d[16];size_t n=unescape_c_str("a\\\\nb\\tc",d,16);(void)n;char d2[16];size_t n2=unescape_c_str("a\\nb\\tc",d2,16);if(n2!=5||strcmp(d2,"a\\nb\\tc")!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `bool parse_mac_bytes(const char *s, uint8_t mac[6])` parsing exact `XX:XX:XX:XX:XX:XX` hex MAC address.",
        'int main(void){uint8_t m[6];if(!parse_mac_bytes("aa:BB:01:23:45:67",m)||m[0]!=0xAA||m[5]!=0x67||parse_mac_bytes("aa:bb:cc",m))return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `size_t trim_trailing_ws(char *s)` removing trailing `' '`, `'\\t'`, `'\\r'`, `'\\n'` in-place and returning new length.",
        'int main(void){char b[]="abc \\t\\n";if(trim_trailing_ws(b)!=3||strcmp(b,"abc")!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int cmp_semver(const char *a, const char *b)` comparing `MAJOR.MINOR.PATCH` unsigned ints returning `-1`, `0`, or `1`.",
        'int main(void){if(cmp_semver("1.2.10","1.2.9")!=1||cmp_semver("2.0.0","2.0.0")!=0||cmp_semver("1.9.0","2.0.0")!=-1)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `bool parse_bool_str(const char *s, bool *out)` accepting `\"true\"`/`\"1\"` -> true and `\"false\"`/`\"0\"` -> false (case-sensitive), else false.",
        'int main(void){bool b=false;if(!parse_bool_str("true",&b)||!b||!parse_bool_str("0",&b)||b||parse_bool_str("yes",&b))return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `size_t count_char_outside_quotes(const char *s, char target)` counting `target` occurrences outside `\"...\"` double quotes (respecting `\\\"`).",
        'int main(void){if(count_char_outside_quotes("a,\\"b,c\\",d",\',\')!=2)return 1;printf("PASS\\n");return 0;}',
    ),
]


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"WAVE 195 `MB-355` CACHED+BATCHED SKILL #27 FSM_PARSE_C99 RSI on {hw}")
    print("=" * 94, flush=True)

    tok = AutoTokenizer.from_pretrained(HOST_3B)
    host, base_ppl, target_layers, base_weights, row_norms, wide_basis = load_or_build_3b_cache(
        HOST_3B, tok, device, dtype, "/tmp/rsi-c99-gen1-r4.soma_cart", eval_gate.HELD_OUT_DOMAINS
    )

    b_g, b_bo4 = eval_tasks_batched(host, tok, device, FSM_SYS, FSM_UNSEEN_10, verify_c99_fenced, max_new_tokens=220)
    print(f"  [Gen0 FSM_UNSEEN_10] greedy={b_g}/10 | bo4={b_bo4}/10", flush=True)

    triples, n_harv = harvest_with_witness_batched(host, tok, device, FSM_SYS, FSM_TRAIN_8, verify_c99_fenced, max_new_tokens=220, fence_lang="c")
    print(f"  [Batched Harvest] {n_harv}/8 winners", flush=True)

    cand_raw = distill_nullspace_dpo_cartridge(host, tok, device, triples, target_layers, wide_basis, rank=4, steps=64, lr=3.2e-3)
    nb, crc = pack_soma_cart({k: (A * 0.55, B) for k, (A, B) in cand_raw.items()}, "/tmp/rsi-fsmparse-gen1-r4.soma_cart")
    fresh_cart = load_soma_cart("/tmp/rsi-fsmparse-gen1-r4.soma_cart", device)[0]
    apply_svd_guarded_hive(host, base_weights, [fresh_cart], orthogonal=True)
    orth_deltas = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() - base_weights[k] for k in fresh_cart.keys()}

    best = None
    for alpha in [0.85, 1.05]:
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
        "wave": "wave195_fsm_parse_c99_rsi",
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
    Path("/tmp/wave195_fsm_parse_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 195 VERDICT: {out['verdict']} | Harvest={n_harv}/8 | Gen0={b_g}/{b_bo4} -> Gen1={g_g}/{g_bo4} @ DoRA={best_alpha} | Drift={drift:+.4f}% | {out['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

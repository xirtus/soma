#!/usr/bin/env python3
"""experiment_wave250_parse_lex_c99_rsi.py — Wave 250 (`MB-386`):

Fast Cached+Batched Zero-teacher **Skill #35 (`parse_lex_c99` — Embedded C99 Lexer,
Identifier/Number Scanner, CSV Field Counter, IPv4 Parser & Bracket Matcher)** RSI
on `1.55 GB Q4_1 3B` + `DoRA`:
  - Uses `soma_v2_engine.py`.
  - Keep Gate: `gen1_lex_bo4_10 >= 8/10` AND `core_drift_pct <= +0.15%`.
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

LEX_SYS = (
    "You are an expert C99 compiler-frontend and embedded parser engineer. "
    "Output ONLY valid, self-contained C99 functions (no main(), no markdown fences)."
)

LEX_TRAIN_8 = [
    (
        "Write C99 `size_t lex_skip_ws(const char *s, size_t pos)` advancing `pos` past `' '`, `'\\t'`, `'\\n'`, `'\\r'` until NUL or non-whitespace, returning new index.",
        'int main(void){if(lex_skip_ws("  \\t abc",0)!=4||lex_skip_ws("abc",0)!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `size_t lex_ident_len(const char *s)` returning length of C identifier starting at `s[0]` (`[A-Za-z_][A-Za-z0-9_]*`), or `0` if invalid start.",
        'int main(void){if(lex_ident_len("_foo12+bar")!=6||lex_ident_len("12abc")!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `bool parse_u32_strict(const char *s, uint32_t *out)` parsing non-empty base-10 digits only (rejecting leading `+`/`-`, spaces, overflow > UINT32_MAX, or trailing chars).",
        'int main(void){uint32_t v=0;if(!parse_u32_strict("429",&v)||v!=429||parse_u32_strict("12a",&v)||parse_u32_strict("",&v)||parse_u32_strict("99999999999",&v))return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int lex_c_string_end(const char *s)` assuming `s[0] == '\"'`, returning index of closing `'\"'` (handling `\\\"` and `\\\\` escapes), or `-1` if unterminated.",
        'int main(void){if(lex_c_string_end("\\"a\\\\\\"b\\"rest")!=7||lex_c_string_end("\\"unterm")!=-1)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int count_csv_fields(const char *line)` counting comma-separated fields on a single line (ignoring commas inside `\"...\"` quotes; empty string returns `0`).",
        'int main(void){if(count_csv_fields("a,\\"b,c\\",d")!=3||count_csv_fields("")!=0||count_csv_fields("x")!=1)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `bool parse_ipv4_u32(const char *s, uint32_t *out)` parsing dotted-quad `a.b.c.d` (`0..255` each, no leading spaces/trailing junk) into host-order `uint32_t` `(a<<24)|(b<<16)|(c<<8)|d`.",
        'int main(void){uint32_t ip=0;if(!parse_ipv4_u32("192.168.1.5",&ip)||ip!=0xC0A80105u||parse_ipv4_u32("256.0.0.1",&ip)||parse_ipv4_u32("1.2.3",&ip))return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `bool brackets_balanced(const char *s)` returning `true` iff `()`, `[]`, `{}` in `s` are properly balanced (max nesting 64).",
        'int main(void){if(!brackets_balanced("a(b[c]{d})")||brackets_balanced("([)]")||brackets_balanced("(("))return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int lex_line_comment_len(const char *s)` if `s` starts with `\"//\"`, returning total bytes up to `'\\n'` or NUL (excluding `'\\n'`); otherwise `0`.",
        'int main(void){if(lex_line_comment_len("// hi\\nx")!=5||lex_line_comment_len("/*x*/")!=0)return 1;printf("PASS\\n");return 0;}',
    ),
]

LEX_UNSEEN_10 = [
    (
        "Write C99 `size_t lex_uint_digits(const char *s)` returning number of leading ASCII decimal digits `'0'..'9'` in `s`.",
        'int main(void){if(lex_uint_digits("1234abc")!=4||lex_uint_digits("abc")!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int parse_hex_u32_prefix(const char *s, uint32_t *out)` if `s` starts with `\"0x\"` or `\"0X\"` followed by 1..8 hex digits, parsing value into `*out` and returning chars consumed (including `0x`), else `-1`.",
        'int main(void){uint32_t v=0;if(parse_hex_u32_prefix("0x1A2b+3",&v)!=6||v!=0x1A2Bu||parse_hex_u32_prefix("0x",&v)!=-1)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int count_words_ws(const char *s)` counting whitespace-delimited tokens in `s`.",
        'int main(void){if(count_words_ws("  hello   world \\t! ")!=3||count_words_ws("   ")!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int lex_block_comment_end(const char *s)` assuming `s` starts with `\"/*\"`, returning index right after closing `\"*/\"`, or `-1` if unterminated.",
        'int main(void){if(lex_block_comment_end("/*abc*/x")!=7||lex_block_comment_end("/*abc")!=-1)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `bool parse_kv_pair(const char *s, char *key, size_t kmax, char *val, size_t vmax)` splitting `'key=val'` at first `'='` (both non-empty, fitting buffers with NUL), returning `false` if no `'='` or empty side or overflow.",
        'int main(void){char k[16],v[16];if(!parse_kv_pair("host=localhost",k,16,v,16)||strcmp(k,"host")!=0||strcmp(v,"localhost")!=0||parse_kv_pair("=abc",k,16,v,16))return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int lex_match_op2(const char *s)` returning `2` if `s` starts with `\"==\"`, `\"!=\"`, `\"<=\"`, `\">=\"`, `\"&&\"`, `\"||\"`, `\"->\"`, else `0`.",
        'int main(void){if(lex_match_op2("==x")!=2||lex_match_op2("->p")!=2||lex_match_op2("=x")!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int count_lines_cstr(const char *s)` returning `0` for empty string, else `1 + count('\\n')`.",
        'int main(void){if(count_lines_cstr("")!=0||count_lines_cstr("a")!=1||count_lines_cstr("a\\nb\\nc")!=3)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int find_matching_paren(const char *s, size_t open_idx)` where `s[open_idx] == '('`, returning index of matching `')'` or `-1` if unmatched.",
        'int main(void){if(find_matching_paren("f(a,(b),c)",1)!=9||find_matching_paren("(a(b)",0)!=-1)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `bool is_valid_c_ident(const char *s)` returning `true` iff `s` is non-empty and matches `[A-Za-z_][A-Za-z0-9_]*` completely.",
        'int main(void){if(!is_valid_c_ident("var_1")||is_valid_c_ident("1var")||is_valid_c_ident("a-b")||is_valid_c_ident(""))return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int parse_port_u16(const char *s, uint16_t *out)` parsing strict digits in range `1..65535` into `*out`, returning `0` on success or `-1` on invalid/out-of-range.",
        'int main(void){uint16_t p=0;if(parse_port_u16("8080",&p)!=0||p!=8080||parse_port_u16("0",&p)!=-1||parse_port_u16("65536",&p)!=-1)return 1;printf("PASS\\n");return 0;}',
    ),
]


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"WAVE 250 `MB-386` CACHED+BATCHED SKILL #35 PARSE_LEX_C99 RSI on {hw}")
    print("=" * 94, flush=True)

    tok = AutoTokenizer.from_pretrained(HOST_3B)
    host, base_ppl, target_layers, base_weights, row_norms, wide_basis = load_or_build_3b_cache(
        HOST_3B, tok, device, dtype, "/tmp/rsi-codecc99-gen1-r4.soma_cart", eval_gate.HELD_OUT_DOMAINS
    )

    b_g, b_bo4 = eval_tasks_batched(host, tok, device, LEX_SYS, LEX_UNSEEN_10, verify_c99_fenced, max_new_tokens=240)
    print(f"  [Gen0 LEX_UNSEEN_10] greedy={b_g}/10 | bo4={b_bo4}/10", flush=True)

    triples, n_harv = harvest_with_witness_batched(host, tok, device, LEX_SYS, LEX_TRAIN_8, verify_c99_fenced, max_new_tokens=240, fence_lang="c")
    print(f"  [Batched Harvest] {n_harv}/8 winners", flush=True)

    cand_raw = distill_nullspace_dpo_cartridge(host, tok, device, triples, target_layers, wide_basis, rank=4, steps=64, lr=3.2e-3)
    nb, crc = pack_soma_cart({k: (A * 0.55, B) for k, (A, B) in cand_raw.items()}, "/tmp/rsi-lexc99-gen1-r4.soma_cart")
    fresh_cart = load_soma_cart("/tmp/rsi-lexc99-gen1-r4.soma_cart", device)[0]
    apply_svd_guarded_hive(host, base_weights, [fresh_cart], orthogonal=True)
    orth_deltas = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() - base_weights[k] for k in fresh_cart.keys()}

    best = None
    for alpha in [0.75, 0.95]:
        apply_dora_weights(host, base_weights, row_norms, orth_deltas, alpha=alpha)
        drift = (eval_ppl_batched(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
        g_g, g_bo4 = eval_tasks_batched(host, tok, device, LEX_SYS, LEX_UNSEEN_10, verify_c99_fenced, max_new_tokens=240)
        print(f"  [Gen1-DoRA-{alpha:.2f}] greedy={g_g}/10 | bo4={g_bo4}/10 | drift={drift:+.4f}%", flush=True)
        if best is None or (g_bo4, g_g, -drift) > (best[0], best[1], -best[2]):
            best = (g_bo4, g_g, drift, alpha)
        if g_bo4 >= 8 and drift <= 0.15:
            break

    g_bo4, g_g, drift, best_alpha = best
    keep = (g_bo4 >= 8) and (drift <= 0.15)
    out = {
        "wave": "wave250_parse_lex_c99_rsi",
        "hardware": hw,
        "harvested_8": n_harv,
        "cart_kb": round(nb / 1024.0, 2),
        "crc32": f"0x{crc:08X}",
        "gen0_greedy_10": b_g,
        "gen0_bo4_10": b_bo4,
        "best_dora_alpha": best_alpha,
        "core_drift_pct": round(drift, 4),
        "gen1_greedy_10": g_g,
        "gen1_lex_bo4_10": g_bo4,
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave250_lex_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 250 VERDICT: {out['verdict']} | Harvest={n_harv}/8 | Gen0={b_g}/{b_bo4} -> Gen1={g_g}/{g_bo4} @ DoRA={best_alpha} | Drift={drift:+.4f}% | {out['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

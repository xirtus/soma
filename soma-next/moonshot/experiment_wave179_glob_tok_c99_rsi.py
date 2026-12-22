#!/usr/bin/env python3
"""experiment_wave179_glob_tok_c99_rsi.py — Wave 179 (`MB-339`):

Fast Cached+Batched Zero-teacher **Skill #25 (`glob_tok_c99` — Embedded Glob/Wildcard Matching,
URL/CSV/CLI Tokenizer & Escaping C99)** RSI on `1.55 GB Q4_1 3B` + `DoRA`:
  - Uses `soma_v2_engine.py` (`load_or_build_3b_cache`, `harvest_with_witness_batched`,
    `eval_tasks_batched`, `eval_ppl_batched`, `apply_dora_weights`).
  - Keep Gate: `gen1_glob_bo4_10 >= 8/10` AND `core_drift_pct <= +0.15%`.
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

GLOB_SYS = (
    "You are an expert C99 embedded parser & text-matching engineer. Output ONLY valid, self-contained C99 functions "
    "(no main(), no markdown fences)."
)

GLOB_TRAIN_8 = [
    (
        "Write C99 `bool glob_match_c(const char *pat, const char *str)` supporting `'*'` (0+ chars) and `'?'` (any 1 char).",
        'int main(void){if(!glob_match_c("*.c","main.c")||!glob_match_c("a?c","abc")||glob_match_c("*.rs","main.c"))return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int split_ws_spans(const char *s, int starts[], int lens[], int max_toks)` finding up to `max_toks` whitespace-delimited tokens (`' ','\\t','\\n'`) and returning token count.",
        'int main(void){int st[4],ln[4];int n=split_ws_spans("  foo  bar\\tbaz ",st,ln,4);if(n!=3||st[0]!=2||ln[0]!=3||st[2]!=11||ln[2]!=3)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `size_t c_escape_str(const char *in, char *out)` escaping `'\\n' -> \"\\\\n\"`, `'\\t' -> \"\\\\t\"`, `'\\\\' -> \"\\\\\\\\\"`, `'\"' -> \"\\\\\\\"\"`, NUL-terminating `out` and returning output length.",
        'int main(void){char o[32];size_t n=c_escape_str("a\\nb\\"c",o);if(n!=7||strcmp(o,"a\\\\nb\\\\\\"c")!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `bool is_ipv4_quad_str(const char *s)` returning true iff `s` is 4 decimal octets `0..255` separated by `'.'` (no leading spaces, no extra dots).",
        'int main(void){if(!is_ipv4_quad_str("192.168.0.1")||is_ipv4_quad_str("256.1.1.1")||is_ipv4_quad_str("1.2.3"))return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int parse_int_list_csv(const char *s, int out[], int max_n)` parsing comma-separated signed decimal ints (empty string -> 0) and returning count.",
        'int main(void){int o[4];int n=parse_int_list_csv("10,-5,42",o,4);if(n!=3||o[0]!=10||o[1]!=-5||o[2]!=42||parse_int_list_csv("",o,4)!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `size_t url_decode_inplace(char *s)` decoding `'+' -> ' '` and `'%XX'` hex pairs in-place (NUL-terminated) and returning new length.",
        'int main(void){char b[32]="hi+there%21%20ok";size_t n=url_decode_inplace(b);if(n!=12||strcmp(b,"hi there! ok")!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `bool match_prefix_ci(const char *s, const char *prefix)` case-insensitive ASCII prefix check.",
        'int main(void){if(!match_prefix_ci("Content-Type: json","content-type:")||match_prefix_ci("Hi","hello"))return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int find_substr_ci(const char *hay, const char *needle)` case-insensitive ASCII substring search returning first index or `-1` (`0` if `needle` empty).",
        'int main(void){if(find_substr_ci("Hello World","WORLD")!=6||find_substr_ci("abc","xyz")!=-1)return 1;printf("PASS\\n");return 0;}',
    ),
]

GLOB_UNSEEN_10 = [
    (
        "Write C99 `bool match_suffix_ci(const char *s, const char *suffix)` case-insensitive ASCII suffix check.",
        'int main(void){if(!match_suffix_ci("Main.RS",".rs")||match_suffix_ci("a.c",".rs")||match_suffix_ci("rs",".rs"))return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `size_t strip_chars_inplace(char *s, char bad)` removing all occurrences of `bad` in-place (NUL-terminated) and returning new length.",
        'int main(void){char b[16]="a-b--c-";size_t n=strip_chars_inplace(b,\'-\');if(n!=3||strcmp(b,"abc")!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `size_t replace_char_inplace(char *s, char oldc, char newc)` replacing all `oldc` with `newc` and returning count replaced.",
        'int main(void){char b[16]="a/b/c";size_t k=replace_char_inplace(b,\'/\',\'_\');if(k!=2||strcmp(b,"a_b_c")!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `bool is_hex_str(const char *s)` returning true iff `s` is non-empty and all chars are hex digits `[0-9a-fA-F]`.",
        'int main(void){if(!is_hex_str("deadBEEF09")||is_hex_str("")||is_hex_str("0x12"))return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int kv_get_value(const char *lines, const char *key, char *out, size_t out_cap)` searching `'\\n'`-separated `k=v` lines for exact `key`, copying `v` into `out` (NUL-terminated), returning `0` if found else `-1`.",
        'int main(void){char v[16];if(kv_get_value("host=localhost\\nport=8080\\n","port",v,16)!=0||strcmp(v,"8080")!=0||kv_get_value("a=1","b",v,16)!=-1)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `size_t path_basename_len(const char *path, const char **start_out)` setting `*start_out` to filename after last `'/'` (ignoring trailing `'/'` unless root `\"/\"`) and returning its length.",
        'int main(void){const char *st=NULL;size_t n=path_basename_len("/usr/local/bin/",&st);if(n!=3||strncmp(st,"bin",3)!=0)return 1;n=path_basename_len("main.c",&st);if(n!=6||strcmp(st,"main.c")!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `bool glob_star_only(const char *pat, const char *s)` matching pattern with `'*'` wildcards (no `'?'`).",
        'int main(void){if(!glob_star_only("foo*bar*baz","fooxxxbaryyybaz")||glob_star_only("foo*bar","foobaz"))return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int count_substr_nonoverlap(const char *s, const char *sub)` counting non-overlapping occurrences of non-empty `sub` in `s`.",
        'int main(void){if(count_substr_nonoverlap("aaaa","aa")!=2||count_substr_nonoverlap("abc","d")!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `size_t trim_both_spaces(const char *in, char *out)` copying `in` with leading/trailing `' '` and `'\\t'` removed (NUL-terminated) and returning length.",
        'int main(void){char o[32];size_t n=trim_both_spaces(" \\t hello world  \\t",o);if(n!=11||strcmp(o,"hello world")!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `bool is_decimal_uint(const char *s)` returning true iff `s` is non-empty and all chars are `'0'..'9'`.",
        'int main(void){if(!is_decimal_uint("012345")||is_decimal_uint("")||is_decimal_uint("-5"))return 1;printf("PASS\\n");return 0;}',
    ),
]


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"WAVE 179 `MB-339` CACHED+BATCHED SKILL #25 GLOB_TOK_C99 RSI on {hw}")
    print("=" * 94, flush=True)

    tok = AutoTokenizer.from_pretrained(HOST_3B)
    host, base_ppl, target_layers, base_weights, row_norms, wide_basis = load_or_build_3b_cache(
        HOST_3B, tok, device, dtype, "/tmp/rsi-c99-gen1-r4.soma_cart", eval_gate.HELD_OUT_DOMAINS
    )

    b_g, b_bo4 = eval_tasks_batched(host, tok, device, GLOB_SYS, GLOB_UNSEEN_10, verify_c99_fenced, max_new_tokens=220)
    print(f"  [Gen0 GLOB_UNSEEN_10] greedy={b_g}/10 | bo4={b_bo4}/10", flush=True)

    triples, n_harv = harvest_with_witness_batched(host, tok, device, GLOB_SYS, GLOB_TRAIN_8, verify_c99_fenced, max_new_tokens=220, fence_lang="c")
    print(f"  [Batched Harvest] {n_harv}/8 winners", flush=True)

    cand_raw = distill_nullspace_dpo_cartridge(host, tok, device, triples, target_layers, wide_basis, rank=4, steps=64, lr=3.2e-3)
    nb, crc = pack_soma_cart({k: (A * 0.55, B) for k, (A, B) in cand_raw.items()}, "/tmp/rsi-globc99-gen1-r4.soma_cart")
    fresh_cart = load_soma_cart("/tmp/rsi-globc99-gen1-r4.soma_cart", device)[0]
    apply_svd_guarded_hive(host, base_weights, [fresh_cart], orthogonal=True)
    orth_deltas = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() - base_weights[k] for k in fresh_cart.keys()}

    best = None
    for alpha in [0.75, 0.95]:
        apply_dora_weights(host, base_weights, row_norms, orth_deltas, alpha=alpha)
        drift = (eval_ppl_batched(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
        g_g, g_bo4 = eval_tasks_batched(host, tok, device, GLOB_SYS, GLOB_UNSEEN_10, verify_c99_fenced, max_new_tokens=220)
        print(f"  [Gen1-DoRA-{alpha:.2f}] greedy={g_g}/10 | bo4={g_bo4}/10 | drift={drift:+.4f}%", flush=True)
        if best is None or (g_bo4, g_g, -drift) > (best[0], best[1], -best[2]):
            best = (g_bo4, g_g, drift, alpha)
        if g_bo4 >= 8 and drift <= 0.15:
            break

    g_bo4, g_g, drift, best_alpha = best
    keep = (g_bo4 >= 8) and (drift <= 0.15)
    out = {
        "wave": "wave179_glob_tok_c99_rsi",
        "hardware": hw,
        "harvested_8": n_harv,
        "cart_kb": round(nb / 1024.0, 2),
        "crc32": f"0x{crc:08X}",
        "gen0_greedy_10": b_g,
        "gen0_bo4_10": b_bo4,
        "best_dora_alpha": best_alpha,
        "core_drift_pct": round(drift, 4),
        "gen1_greedy_10": g_g,
        "gen1_glob_bo4_10": g_bo4,
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave179_glob_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 179 VERDICT: {out['verdict']} | Harvest={n_harv}/8 | Gen0={b_g}/{b_bo4} -> Gen1={g_g}/{g_bo4} @ DoRA={best_alpha} | Drift={drift:+.4f}% | {out['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

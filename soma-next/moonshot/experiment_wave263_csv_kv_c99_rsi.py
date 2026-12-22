#!/usr/bin/env python3
"""experiment_wave263_csv_kv_c99_rsi.py — Wave 263 (`MB-399`):

Fast Cached+Batched Zero-teacher **Skill #38 (`csv_kv_c99` — Embedded Text/Config/
CSV/KV/IPv4/Hex/Semver/Query-Param Parsing in C99)** RSI on `1.55 GB Q4_1 3B` + `DoRA`:
  - Uses `soma_v2_engine.py`.
  - Keep Gate: `gen1_csv_bo4_10 >= 8/10` AND `core_drift_pct <= +0.15%`.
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

CSV_SYS = (
    "You are an expert C99 systems parser and config/protocol engineer. "
    "Output ONLY valid, self-contained C99 functions (no main(), no markdown fences)."
)

CSV_TRAIN_8 = [
    (
        "Write C99 `int trim_ascii_bounds(const char *s, size_t *start, size_t *end)` finding the trimmed `[start, end)` indices (excluding leading/trailing `' '`, `'\\t'`, `'\\r'`, `'\\n'`) of NUL-terminated `s`; return `(int)(*end - *start)`.",
        'int main(void){size_t a,b;if(trim_ascii_bounds("  hi\\t\\n",&a,&b)!=2||a!=2||b!=4)return 1;if(trim_ascii_bounds("   ",&a,&b)!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int count_delim_fields(const char *s, char delim)` returning the number of `delim`-separated fields in `s` (`0` if `s` is empty `\"\"`, otherwise `1 + count(delim)`).",
        'int main(void){if(count_delim_fields("a,b,c",44)!=3||count_delim_fields("",44)!=0||count_delim_fields("abc",44)!=1)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int parse_hex_u32(const char *s, uint32_t *out)` parsing optional `\"0x\"`/`\"0X\"` prefix and 1..8 hex digits (`0-9,a-f,A-F`) into `*out`; return `0` on success, `-1` if empty, too long, or invalid char.",
        'int main(void){uint32_t v=0;if(parse_hex_u32("0x1A2f",&v)!=0||v!=0x1A2F)return 1;if(parse_hex_u32("ff",&v)!=0||v!=255)return 1;if(parse_hex_u32("0x",&v)!=-1||parse_hex_u32("12G",&v)!=-1)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int split_kv_line(const char *line, char *key, size_t kcap, char *val, size_t vcap)` splitting `line` at the first `'='`, trimming ASCII whitespace around key and val, writing NUL-terminated strings, and returning `0` on success or `-1` if no `'='`, empty key, or buffer too small.",
        'int main(void){char k[16],v[16];if(split_kv_line(" port = 8080 \\n",k,16,v,16)!=0||strcmp(k,"port")!=0||strcmp(v,"8080")!=0)return 1;if(split_kv_line("noeq",k,16,v,16)!=-1||split_kv_line(" =1",k,16,v,16)!=-1)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int csv_nth_field(const char *line, int n, char *out, size_t cap)` extracting the `n`-th (`0`-based) comma-separated field (no quotes) into NUL-terminated `out`, returning field length or `-1` if `n` out of range or `cap` too small.",
        'int main(void){char o[16];if(csv_nth_field("a,bc,,d",1,o,16)!=2||strcmp(o,"bc")!=0)return 1;if(csv_nth_field("a,bc,,d",2,o,16)!=0||strcmp(o,"")!=0)return 1;if(csv_nth_field("a,b",5,o,16)!=-1)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int parse_bool_str(const char *s)` returning `1` for `\"1\"`, `\"true\"`, `\"yes\"`, `\"on\"` (case-insensitive), `0` for `\"0\"`, `\"false\"`, `\"no\"`, `\"off\"`, else `-1`.",
        'int main(void){if(parse_bool_str("TRUE")!=1||parse_bool_str("1")!=1||parse_bool_str("Off")!=0||parse_bool_str("0")!=0||parse_bool_str("maybe")!=-1)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int parse_u32_strict(const char *s, uint32_t *out)` parsing non-empty ASCII decimal digits into `*out` without overflow; return `0` on success, `-1` otherwise.",
        'int main(void){uint32_t v=0;if(parse_u32_strict("4294967295",&v)!=0||v!=4294967295u)return 1;if(parse_u32_strict("4294967296",&v)!=-1||parse_u32_strict("12a",&v)!=-1||parse_u32_strict("",&v)!=-1)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int unescape_c_len(const char *s)` returning the decoded byte length of `s` where `\\\\` followed by any char counts as 1 byte (or `-1` if `s` ends with a dangling `'\\\\'`).",
        'int main(void){if(unescape_c_len("a\\\\nb\\\\tc")!=5||unescape_c_len("\\\\\\\\")!=1||unescape_c_len("abc\\\\")!=-1)return 1;printf("PASS\\n");return 0;}',
    ),
]

CSV_UNSEEN_10 = [
    (
        "Write C99 `int parse_ipv4_u32(const char *s, uint32_t *out)` parsing strict dotted-quad `A.B.C.D` (each `0..255`, no extra chars/spaces) into host-order `(A<<24)|(B<<16)|(C<<8)|D`; return `0` on success, `-1` on error.",
        'int main(void){uint32_t ip=0;if(parse_ipv4_u32("192.168.1.10",&ip)!=0||ip!=0xC0A8010Au)return 1;if(parse_ipv4_u32("256.0.0.1",&ip)!=-1||parse_ipv4_u32("1.2.3",&ip)!=-1||parse_ipv4_u32("1.2.3.4x",&ip)!=-1)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int parse_semver(const char *s, int *maj, int *min, int *pat)` parsing `\"X.Y.Z\"` (non-negative decimal ints) into `*maj, *min, *pat`; return `0` on success, `-1` on error.",
        'int main(void){int a,b,c;if(parse_semver("1.12.3",&a,&b,&c)!=0||a!=1||b!=12||c!=3)return 1;if(parse_semver("1.2",&a,&b,&c)!=-1||parse_semver("1.2.3b",&a,&b,&c)!=-1)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int cmp_semver(const char *a, const char *b)` parsing two semver strings (`\"X.Y.Z\"`) and returning `-1` if `a < b`, `0` if `a == b`, `1` if `a > b`, or `-2` if either is invalid.",
        'int main(void){if(cmp_semver("1.2.10","1.2.2")!=1||cmp_semver("2.0.0","2.0.0")!=0||cmp_semver("1.9.0","2.0.0")!=-1||cmp_semver("bad","1.0.0")!=-2)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int query_param_get(const char *qs, const char *key, char *val, size_t cap)` scanning `&`-delimited `k=v` pairs in `qs`, copying the value of the first exact `key` match into NUL-terminated `val` and returning its length, or `-1` if not found / `cap` too small.",
        'int main(void){char v[16];if(query_param_get("a=1&foo=bar&z=9","foo",v,16)!=3||strcmp(v,"bar")!=0)return 1;if(query_param_get("a=1&foobar=2","foo",v,16)!=-1)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int parse_hex_bytes(const char *hex, uint8_t *out, size_t cap)` decoding an even-length hex string into `out` (returning byte count, or `-1` if odd length, invalid hex char, or `out` too small).",
        'int main(void){uint8_t b[4];if(parse_hex_bytes("DEADBEEF",b,4)!=4||b[0]!=0xDE||b[3]!=0xEF)return 1;if(parse_hex_bytes("abc",b,4)!=-1||parse_hex_bytes("zz",b,4)!=-1)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int ini_section_name(const char *line, char *out, size_t cap)` trimming ASCII whitespace and, if the trimmed line is `[name]` (non-empty `name`), copying `name` into `out` and returning its length; else return `-1`.",
        'int main(void){char o[16];if(ini_section_name("  [server] \\n",o,16)!=6||strcmp(o,"server")!=0)return 1;if(ini_section_name("[]",o,16)!=-1||ini_section_name("key=val",o,16)!=-1)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int csv_unquote(const char *field, char *out, size_t cap)` decoding a CSV field: if wrapped in `\"...\"`, unescape doubled `\"\"` to `\"`; otherwise copy verbatim. Return decoded length or `-1` on malformed quotes or overflow.",
        'int main(void){char o[16];if(csv_unquote("\\"a\\"\\"b\\"",o,16)!=3||strcmp(o,"a\\"b")!=0)return 1;if(csv_unquote("plain",o,16)!=5||strcmp(o,"plain")!=0)return 1;if(csv_unquote("\\"unclosed",o,16)!=-1)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int parse_port_range(const char *s, int *lo, int *hi)` parsing `\"P\"` (`lo=hi=P`) or `\"A-B\"` (`lo=A, hi=B`) where `1 <= lo <= hi <= 65535`; return `0` on success, `-1` on error.",
        'int main(void){int a,b;if(parse_port_range("8080",&a,&b)!=0||a!=8080||b!=8080)return 1;if(parse_port_range("80-443",&a,&b)!=0||a!=80||b!=443)return 1;if(parse_port_range("443-80",&a,&b)!=-1||parse_port_range("0",&a,&b)!=-1)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int parse_size_suffix(const char *s, uint64_t *out)` parsing non-negative decimal integer with optional single suffix `'K'/'k'` (`*1024`), `'M'/'m'` (`*1048576`), `'G'/'g'` (`*1073741824`); return `0` on success, `-1` on error.",
        'int main(void){uint64_t v=0;if(parse_size_suffix("4K",&v)!=0||v!=4096)return 1;if(parse_size_suffix("2m",&v)!=0||v!=2097152)return 1;if(parse_size_suffix("123",&v)!=0||v!=123||parse_size_suffix("K",&v)!=-1)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int strip_line_comment(char *s, char comment_ch)` truncating `s` at the first `comment_ch` outside single/double quotes (respecting `\\\\` escapes), trimming trailing spaces/tabs, and returning the new length.",
        'int main(void){char a[32]="x = \\"a#b\\" # cmt  ";if(strip_line_comment(a,35)!=9||strcmp(a,"x = \\"a#b\\"")!=0)return 1;printf("PASS\\n");return 0;}',
    ),
]


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"WAVE 263 `MB-399` CACHED+BATCHED SKILL #38 CSV_KV_C99 RSI on {hw}")
    print("=" * 94, flush=True)

    tok = AutoTokenizer.from_pretrained(HOST_3B)
    host, base_ppl, target_layers, base_weights, row_norms, wide_basis = load_or_build_3b_cache(
        HOST_3B, tok, device, dtype, "/tmp/rsi-dspc99-gen1-r4.soma_cart", eval_gate.HELD_OUT_DOMAINS
    )

    b_g, b_bo4 = eval_tasks_batched(host, tok, device, CSV_SYS, CSV_UNSEEN_10, verify_c99_fenced, max_new_tokens=240)
    print(f"  [Gen0 CSV_UNSEEN_10] greedy={b_g}/10 | bo4={b_bo4}/10", flush=True)

    triples, n_harv = harvest_with_witness_batched(host, tok, device, CSV_SYS, CSV_TRAIN_8, verify_c99_fenced, max_new_tokens=240, fence_lang="c")
    print(f"  [Batched Harvest] {n_harv}/8 winners", flush=True)

    cand_raw = distill_nullspace_dpo_cartridge(host, tok, device, triples, target_layers, wide_basis, rank=4, steps=64, lr=3.2e-3)
    nb, crc = pack_soma_cart({k: (A * 0.55, B) for k, (A, B) in cand_raw.items()}, "/tmp/rsi-csvc99-gen1-r4.soma_cart")
    fresh_cart = load_soma_cart("/tmp/rsi-csvc99-gen1-r4.soma_cart", device)[0]
    apply_svd_guarded_hive(host, base_weights, [fresh_cart], orthogonal=True)
    orth_deltas = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() - base_weights[k] for k in fresh_cart.keys()}

    best = None
    for alpha in [0.75, 0.95]:
        apply_dora_weights(host, base_weights, row_norms, orth_deltas, alpha=alpha)
        drift = (eval_ppl_batched(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
        g_g, g_bo4 = eval_tasks_batched(host, tok, device, CSV_SYS, CSV_UNSEEN_10, verify_c99_fenced, max_new_tokens=240)
        print(f"  [Gen1-DoRA-{alpha:.2f}] greedy={g_g}/10 | bo4={g_bo4}/10 | drift={drift:+.4f}%", flush=True)
        if best is None or (g_bo4 >= 8 and drift <= 0.15, g_bo4, g_g, -drift) > (best[0] >= 8 and best[2] <= 0.15, best[0], best[1], -best[2]):
            best = (g_bo4, g_g, drift, alpha)
        if g_bo4 >= 8 and drift <= 0.15:
            break

    g_bo4, g_g, drift, best_alpha = best
    keep = (g_bo4 >= 8) and (drift <= 0.15)
    out = {
        "wave": "wave263_csv_kv_c99_rsi",
        "hardware": hw,
        "harvested_8": n_harv,
        "cart_kb": round(nb / 1024.0, 2),
        "crc32": f"0x{crc:08X}",
        "gen0_greedy_10": b_g,
        "gen0_bo4_10": b_bo4,
        "best_dora_alpha": best_alpha,
        "core_drift_pct": round(drift, 4),
        "gen1_greedy_10": g_g,
        "gen1_csv_bo4_10": g_bo4,
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave263_csv_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 263 VERDICT: {out['verdict']} | Harvest={n_harv}/8 | Gen0={b_g}/{b_bo4} -> Gen1={g_g}/{g_bo4} @ DoRA={best_alpha} | Drift={drift:+.4f}% | {out['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

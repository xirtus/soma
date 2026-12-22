#!/usr/bin/env python3
"""experiment_wave216_trie_search_c99_rsi.py — Wave 216 (`MB-376`):

Fast Cached+Batched Zero-teacher **Skill #32 (`trie_search_c99` — Embedded Substring,
Wildcard/Glob Match, Prefix/Suffix, Edit-1 & KMP Prefix-Function C99)** RSI on `1.55 GB Q4_1 3B` + `DoRA`:
  - Uses `soma_v2_engine.py` (`load_or_build_3b_cache`, `harvest_with_witness_batched`,
    `eval_tasks_batched`, `eval_ppl_batched`, `apply_dora_weights`).
  - Keep Gate: `gen1_trie_bo4_10 >= 8/10` AND `core_drift_pct <= +0.15%`.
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

TRIE_SYS = (
    "You are an expert C99 embedded string-matching and search-index engineer. "
    "Output ONLY valid, self-contained C99 functions (no main(), no markdown fences)."
)

TRIE_TRAIN_8 = [
    (
        "Write C99 `bool str_starts_with(const char *s, const char *prefix)` returning true iff `s` starts with `prefix`.",
        'int main(void){if(!str_starts_with("hello","he")||str_starts_with("hi","hello"))return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `bool str_ends_with(const char *s, const char *suffix)` returning true iff `s` ends with `suffix`.",
        'int main(void){if(!str_ends_with("test.c",".c")||str_ends_with("a",".c"))return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `size_t common_prefix_len(const char *a, const char *b)` returning length of longest common prefix of `a` and `b`.",
        'int main(void){if(common_prefix_len("abcdef","abczzz")!=3||common_prefix_len("a","b")!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int find_substr_i(const char *haystack, const char *needle)` returning first index of `needle` in `haystack` (`0` if `needle` is empty, `-1` if not found).",
        'int main(void){if(find_substr_i("abracadabra","cad")!=4||find_substr_i("abc","")!=0||find_substr_i("abc","xyz")!=-1)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `size_t count_substr(const char *haystack, const char *needle)` counting non-overlapping occurrences of non-empty `needle` in `haystack`.",
        'int main(void){if(count_substr("aaaa","aa")!=2||count_substr("ababab","ab")!=3)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void kmp_prefix_fn(const char *pat, size_t m, size_t *lps)` computing KMP longest-proper-prefix-suffix table `lps[0..m-1]`.",
        'int main(void){size_t lps[5];kmp_prefix_fn("ababa",5,lps);if(lps[0]!=0||lps[2]!=1||lps[3]!=2||lps[4]!=3)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `size_t hamming_str(const char *a, const char *b, size_t n)` counting differing chars in `a[0..n-1]` vs `b[0..n-1]`.",
        'int main(void){if(hamming_str("karolin","kathrin",7)!=3)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `bool is_subsequence(const char *sub, const char *s)` returning true iff `sub` is a subsequence of `s`.",
        'int main(void){if(!is_subsequence("ace","abcde")||is_subsequence("aec","abcde"))return 1;printf("PASS\\n");return 0;}',
    ),
]

TRIE_UNSEEN_10 = [
    (
        "Write C99 `bool glob_match(const char *pat, const char *s)` matching `*` (0+ chars) and `?` (any 1 char) against entire string `s`.",
        'int main(void){if(!glob_match("a*c?","abbbc1")||glob_match("a*c","abbd")||!glob_match("*",""))return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int rfind_char(const char *s, char c)` returning last index of `c` in `s`, or `-1` if not found.",
        'int main(void){if(rfind_char("abca",\'a\')!=3||rfind_char("abc",\'z\')!=-1)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `bool is_palindrome_str(const char *s, size_t n)` returning true iff `s[0..n-1]` reads the same forward and backward.",
        'int main(void){if(!is_palindrome_str("racecar",7)||!is_palindrome_str("",0)||is_palindrome_str("ab",2))return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `bool edit_dist_at_most_1(const char *a, const char *b)` returning true iff Levenshtein distance between `a` and `b` is `<= 1`.",
        'int main(void){if(!edit_dist_at_most_1("pale","ple")||!edit_dist_at_most_1("pale","bale")||edit_dist_at_most_1("pale","bake"))return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `size_t common_suffix_len(const char *a, const char *b)` returning length of longest common suffix of `a` and `b`.",
        'int main(void){if(common_suffix_len("foobar","xbar")!=3||common_suffix_len("a","b")!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int kmp_search(const char *text, const char *pat)` returning first index of non-empty `pat` in `text`, or `-1` if absent.",
        'int main(void){if(kmp_search("abxabcabcaby","abcaby")!=6||kmp_search("hello","world")!=-1)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `bool is_anagram_ascii(const char *a, const char *b)` returning true iff `a` and `b` have identical byte frequencies.",
        'int main(void){if(!is_anagram_ascii("listen","silent")||is_anagram_ascii("rat","car"))return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `size_t longest_unique_substr(const char *s)` returning length of longest substring of `s` with all distinct bytes.",
        'int main(void){if(longest_unique_substr("abcabcbb")!=3||longest_unique_substr("bbbbb")!=1||longest_unique_substr("")!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `bool is_rotation_str(const char *a, const char *b)` returning true iff `a` and `b` have equal length and `b` is a cyclic rotation of `a`.",
        'int main(void){if(!is_rotation_str("waterbottle","erbottlewat")||is_rotation_str("ab","aba"))return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `size_t count_prefix_matches(const char **words, size_t n, const char *prefix)` returning how many `words[i]` start with `prefix`.",
        'int main(void){const char *w[3]={"app","apple","bat"};if(count_prefix_matches(w,3,"app")!=2)return 1;printf("PASS\\n");return 0;}',
    ),
]


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"WAVE 216 `MB-376` CACHED+BATCHED SKILL #32 TRIE_SEARCH_C99 RSI on {hw}")
    print("=" * 94, flush=True)

    tok = AutoTokenizer.from_pretrained(HOST_3B)
    host, base_ppl, target_layers, base_weights, row_norms, wide_basis = load_or_build_3b_cache(
        HOST_3B, tok, device, dtype, "/tmp/rsi-c99-gen1-r4.soma_cart", eval_gate.HELD_OUT_DOMAINS
    )

    b_g, b_bo4 = eval_tasks_batched(host, tok, device, TRIE_SYS, TRIE_UNSEEN_10, verify_c99_fenced, max_new_tokens=220)
    print(f"  [Gen0 TRIE_UNSEEN_10] greedy={b_g}/10 | bo4={b_bo4}/10", flush=True)

    triples, n_harv = harvest_with_witness_batched(host, tok, device, TRIE_SYS, TRIE_TRAIN_8, verify_c99_fenced, max_new_tokens=220, fence_lang="c")
    print(f"  [Batched Harvest] {n_harv}/8 winners", flush=True)

    cand_raw = distill_nullspace_dpo_cartridge(host, tok, device, triples, target_layers, wide_basis, rank=4, steps=64, lr=3.2e-3)
    nb, crc = pack_soma_cart({k: (A * 0.55, B) for k, (A, B) in cand_raw.items()}, "/tmp/rsi-triec99-gen1-r4.soma_cart")
    fresh_cart = load_soma_cart("/tmp/rsi-triec99-gen1-r4.soma_cart", device)[0]
    apply_svd_guarded_hive(host, base_weights, [fresh_cart], orthogonal=True)
    orth_deltas = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() - base_weights[k] for k in fresh_cart.keys()}

    best = None
    for alpha in [0.75, 0.95]:
        apply_dora_weights(host, base_weights, row_norms, orth_deltas, alpha=alpha)
        drift = (eval_ppl_batched(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
        g_g, g_bo4 = eval_tasks_batched(host, tok, device, TRIE_SYS, TRIE_UNSEEN_10, verify_c99_fenced, max_new_tokens=220)
        print(f"  [Gen1-DoRA-{alpha:.2f}] greedy={g_g}/10 | bo4={g_bo4}/10 | drift={drift:+.4f}%", flush=True)
        if best is None or (g_bo4, g_g, -drift) > (best[0], best[1], -best[2]):
            best = (g_bo4, g_g, drift, alpha)
        if g_bo4 >= 8 and drift <= 0.15:
            break

    g_bo4, g_g, drift, best_alpha = best
    keep = (g_bo4 >= 8) and (drift <= 0.15)
    out = {
        "wave": "wave216_trie_search_c99_rsi",
        "hardware": hw,
        "harvested_8": n_harv,
        "cart_kb": round(nb / 1024.0, 2),
        "crc32": f"0x{crc:08X}",
        "gen0_greedy_10": b_g,
        "gen0_bo4_10": b_bo4,
        "best_dora_alpha": best_alpha,
        "core_drift_pct": round(drift, 4),
        "gen1_greedy_10": g_g,
        "gen1_trie_bo4_10": g_bo4,
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave216_trie_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 216 VERDICT: {out['verdict']} | Harvest={n_harv}/8 | Gen0={b_g}/{b_bo4} -> Gen1={g_g}/{g_bo4} @ DoRA={best_alpha} | Drift={drift:+.4f}% | {out['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

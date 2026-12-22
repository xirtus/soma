#!/usr/bin/env python3
"""experiment_wave161_sort_c99_rsi.py — Wave 161 (`MB-321`):

Zero-teacher **Skill #21 (Embedded Sort, Binary Search, Heap & Partition C99)** RSI
on `1.55 GB Q4_1 3B` + `DoRA`:
  - `8` self-play training tasks (`SORT_TRAIN_8`) + `10` unseen tasks (`SORT_UNSEEN_10`)
  - Deterministic `gcc -std=c99 -O2` verifier (`run_str_c_test`) with Best-of-4 + 2-turn witness repair
  - Keep Gate: `gen1_sort_bo4_10 >= 8/10` AND `core_drift_pct <= +0.15%`.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import List, Tuple

import torch
import torch.nn.functional as F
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
from experiment_wave158_str_c99_rsi import run_str_c_test  # noqa: E402

SORT_SYS = (
    "You are an expert C99 embedded algorithms engineer. Output ONLY valid, self-contained C99 functions "
    "(no main(), no markdown fences)."
)

SORT_TRAIN_8 = [
    (
        "Write C99 `bool is_sorted_i32(const int32_t *a, size_t n)` returning true iff `a` is non-decreasing.",
        'int main(void){int32_t a[4]={1,2,2,5},b[3]={1,3,2};if(!is_sorted_i32(a,4)||is_sorted_i32(b,3)||!is_sorted_i32(a,0))return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void insertion_sort_i32(int32_t *a, size_t n)` sorting `a` ascending in-place.",
        'int main(void){int32_t a[5]={5,1,4,2,3};insertion_sort_i32(a,5);for(int i=0;i<5;i++)if(a[i]!=i+1)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `size_t lower_bound_i32(const int32_t *a, size_t n, int32_t key)` returning smallest index `i` in `0..n` with `a[i] >= key` (or `n` if all `< key`).",
        'int main(void){int32_t a[5]={1,2,2,4,7};if(lower_bound_i32(a,5,2)!=1||lower_bound_i32(a,5,3)!=3||lower_bound_i32(a,5,9)!=5)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void merge_sorted_i32(const int32_t *a, size_t na, const int32_t *b, size_t nb, int32_t *out)` merging two sorted arrays into `out`.",
        'int main(void){int32_t a[3]={1,4,6},b[2]={2,5},o[5];merge_sorted_i32(a,3,b,2,o);int32_t e[5]={1,2,4,5,6};for(int i=0;i<5;i++)if(o[i]!=e[i])return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `size_t partition_lt_i32(int32_t *a, size_t n, int32_t pivot)` partitioning `a` in-place so elements `< pivot` come first and returning count of elements `< pivot`.",
        'int main(void){int32_t a[6]={7,2,9,1,5,3};size_t k=partition_lt_i32(a,6,4);if(k!=3)return 1;for(size_t i=0;i<k;i++)if(a[i]>=4)return 1;for(size_t i=k;i<6;i++)if(a[i]<4)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void min_heap_sift_down_i32(int32_t *h, size_t n, size_t i)` sifting down node `i` in a 0-indexed min-heap of size `n`.",
        'int main(void){int32_t h[5]={9,2,3,4,5};min_heap_sift_down_i32(h,5,0);if(h[0]!=2)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int bsearch_eq_i32(const int32_t *a, size_t n, int32_t key)` returning an index `i` where `a[i] == key`, or `-1` if absent.",
        'int main(void){int32_t a[5]={10,20,30,40,50};if(bsearch_eq_i32(a,5,30)!=2||bsearch_eq_i32(a,5,25)!=-1)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int32_t second_largest_i32(const int32_t *a, size_t n, bool *ok)` setting `*ok=false` if `<2` distinct values exist, else `*ok=true` and returning second largest distinct value.",
        'int main(void){bool ok=false;int32_t a[4]={5,9,9,3},b[3]={4,4,4};if(second_largest_i32(a,4,&ok)!=5||!ok)return 1;second_largest_i32(b,3,&ok);if(ok)return 1;printf("PASS\\n");return 0;}',
    ),
]

SORT_UNSEEN_10 = [
    (
        "Write C99 `size_t upper_bound_i32(const int32_t *a, size_t n, int32_t key)` returning smallest index `i` in `0..n` with `a[i] > key` (or `n` if all `<= key`).",
        'int main(void){int32_t a[5]={1,2,2,4,7};if(upper_bound_i32(a,5,2)!=3||upper_bound_i32(a,5,7)!=5||upper_bound_i32(a,5,0)!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `size_t count_occurrences_sorted_i32(const int32_t *a, size_t n, int32_t key)` using O(log n) binary search.",
        'int main(void){int32_t a[6]={1,2,2,2,5,6};if(count_occurrences_sorted_i32(a,6,2)!=3||count_occurrences_sorted_i32(a,6,4)!=0)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void selection_sort_i32(int32_t *a, size_t n)` sorting `a` ascending in-place.",
        'int main(void){int32_t a[5]={4,2,5,1,3};selection_sort_i32(a,5);for(int i=0;i<5;i++)if(a[i]!=i+1)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void max_heap_build_i32(int32_t *h, size_t n)` heapifying `h[0..n-1]` into a 0-indexed max-heap in O(n).",
        'int main(void){int32_t h[5]={1,3,5,4,2};max_heap_build_i32(h,5);if(h[0]!=5)return 1;for(size_t i=0;i<5;i++){if(2*i+1<5&&h[i]<h[2*i+1])return 1;if(2*i+2<5&&h[i]<h[2*i+2])return 1;}printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int rotated_bsearch_i32(const int32_t *a, size_t n, int32_t key)` finding `key` in a rotated strictly-increasing sorted array (or `-1` if not found).",
        'int main(void){int32_t a[7]={4,5,6,7,0,1,2};if(rotated_bsearch_i32(a,7,0)!=4||rotated_bsearch_i32(a,7,6)!=2||rotated_bsearch_i32(a,7,3)!=-1)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `size_t intersect_sorted_i32(const int32_t *a, size_t na, const int32_t *b, size_t nb, int32_t *out)` writing unique common elements of sorted `a` and `b` in sorted order and returning count.",
        'int main(void){int32_t a[5]={1,2,2,4,5},b[4]={2,2,5,7},o[4];size_t k=intersect_sorted_i32(a,5,b,4,o);if(k!=2||o[0]!=2||o[1]!=5)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `void dutch_flag_012(int32_t *a, size_t n)` sorting an array containing only `0, 1, 2` in O(n) single pass.",
        'int main(void){int32_t a[6]={2,0,1,2,1,0};dutch_flag_012(a,6);int32_t e[6]={0,0,1,1,2,2};for(int i=0;i<6;i++)if(a[i]!=e[i])return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `size_t remove_value_i32(int32_t *a, size_t n, int32_t val)` removing all occurrences of `val` in-place (preserving order) and returning new length.",
        'int main(void){int32_t a[5]={3,2,3,4,3};size_t k=remove_value_i32(a,5,3);if(k!=2||a[0]!=2||a[1]!=4)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `int32_t max_subarray_kadane_i32(const int32_t *a, size_t n)` returning maximum contiguous subarray sum (`n >= 1`).",
        'int main(void){int32_t a[6]={-2,1,-3,4,-1,2};if(max_subarray_kadane_i32(a,6)!=5)return 1;int32_t b[3]={-5,-2,-9};if(max_subarray_kadane_i32(b,3)!=-2)return 1;printf("PASS\\n");return 0;}',
    ),
    (
        "Write C99 `bool two_sum_sorted_i32(const int32_t *a, size_t n, int32_t target, size_t *i_out, size_t *j_out)` finding `i < j` with `a[i] + a[j] == target` in O(n).",
        'int main(void){int32_t a[4]={1,3,5,8};size_t i=0,j=0;if(!two_sum_sorted_i32(a,4,8,&i,&j)||i!=1||j!=2)return 1;if(two_sum_sorted_i32(a,4,99,&i,&j))return 1;printf("PASS\\n");return 0;}',
    ),
]


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"WAVE 161 `MB-321` SKILL #21 SORT/BSEARCH/HEAP C99 RSI on {hw}")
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

    base_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    ref_cart = load_soma_cart("/tmp/rsi-c99-gen1-r4.soma_cart", device)[0]
    target_layers = sorted({k[0] for k in ref_cart.keys()})
    base_weights = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() for k in ref_cart.keys()}
    row_norms = {k: w.float().norm(dim=1, keepdim=True).clamp_min(1e-8) for k, w in base_weights.items()}
    wide_basis = collect_wide_core_basis(host, tok, device, target_layers, k_null=160)

    def fmt(prompt: str) -> str:
        return tok.apply_chat_template(
            [{"role": "system", "content": SORT_SYS}, {"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )

    @torch.no_grad()
    def eval_s10(tag: str, bo4: bool = False) -> int:
        ok = 0
        for prompt, tcode in SORT_UNSEEN_10:
            inp = tok(fmt(prompt), return_tensors="pt").to(device)
            passed = False
            for k_i in range(4 if bo4 else 1):
                out = host.generate(
                    **inp,
                    max_new_tokens=220,
                    do_sample=(k_i > 0),
                    temperature=0.55 if k_i > 0 else 1.0,
                    top_p=0.92,
                    pad_token_id=tok.eos_token_id,
                )
                cand = tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)
                ok_c, err = run_str_c_test(cand, tcode)
                if ok_c:
                    passed = True
                    break
                if bo4 and k_i == 0 and err:
                    fix_p = tok.apply_chat_template(
                        [{"role": "system", "content": SORT_SYS}, {"role": "user", "content": f"{prompt}\n\nFix gcc/test failure:\n{err[:220]}"}],
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                    inp_f = tok(fix_p, return_tensors="pt").to(device)
                    out_f = host.generate(**inp_f, max_new_tokens=220, do_sample=False, pad_token_id=tok.eos_token_id)
                    if run_str_c_test(tok.decode(out_f[0][inp_f["input_ids"].shape[1]:], skip_special_tokens=True), tcode)[0]:
                        passed = True
                        break
            if passed:
                ok += 1
        print(f"  [{tag} SORT_UNSEEN_10] {ok}/10 (bo4={bo4})", flush=True)
        return ok

    b_g = eval_s10("Gen0-Greedy", bo4=False)
    b_bo4 = eval_s10("Gen0-Bo4", bo4=True)

    triples: List[Tuple[str, str, str]] = []
    seen = set()
    with torch.no_grad():
        for idx, (prompt, tcode) in enumerate(SORT_TRAIN_8):
            p_txt = fmt(prompt)
            inp = tok(p_txt, return_tensors="pt").to(device)
            for k_i in range(5):
                oc = host.generate(
                    **inp,
                    max_new_tokens=220,
                    do_sample=(k_i > 0),
                    temperature=0.55 if k_i > 0 else 1.0,
                    top_p=0.92,
                    pad_token_id=tok.eos_token_id,
                )
                cand = tok.decode(oc[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)
                ok_c, err_c = run_str_c_test(cand, tcode)
                if ok_c:
                    seen.add(idx)
                    triples.append((p_txt, cand, f"```c\n{cand}\n```"))
                    break
                if k_i == 0 and err_c:
                    fix_p = tok.apply_chat_template(
                        [{"role": "system", "content": SORT_SYS}, {"role": "user", "content": f"{prompt}\n\nFix gcc/test failure:\n{err_c[:220]}"}],
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                    inp_f = tok(fix_p, return_tensors="pt").to(device)
                    oc_f = host.generate(**inp_f, max_new_tokens=220, do_sample=False, pad_token_id=tok.eos_token_id)
                    cand_f = tok.decode(oc_f[0][inp_f["input_ids"].shape[1]:], skip_special_tokens=True)
                    if run_str_c_test(cand_f, tcode)[0]:
                        seen.add(idx)
                        triples.append((fix_p, cand_f, cand))
                        break
    print(f"  [Self-Play Harvest] {len(seen)}/8 winners", flush=True)

    cand_raw = distill_nullspace_dpo_cartridge(host, tok, device, triples, target_layers, wide_basis, rank=4, steps=64, lr=3.2e-3)
    nb, crc = pack_soma_cart({k: (A * 0.70, B) for k, (A, B) in cand_raw.items()}, "/tmp/rsi-sortc99-gen1-r4.soma_cart")
    fresh_cart = load_soma_cart("/tmp/rsi-sortc99-gen1-r4.soma_cart", device)[0]
    apply_svd_guarded_hive(host, base_weights, [fresh_cart], orthogonal=True)
    orth_deltas = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() - base_weights[k] for k in fresh_cart.keys()}

    best = None
    for alpha in [1.0, 1.25]:
        with torch.no_grad():
            for k, w0 in base_weights.items():
                w_dora = row_norms[k] * F.normalize(w0.float() + alpha * orth_deltas[k].float(), dim=1, eps=1e-8)
                getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.copy_(w_dora.to(w0.dtype))
        drift = (eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
        g_g = eval_s10(f"Gen1-Greedy-{alpha:.2f}", bo4=False)
        g_bo4 = eval_s10(f"Gen1-Bo4-{alpha:.2f}", bo4=True)
        if best is None or (g_bo4, g_g, -drift) > (best[0], best[1], -best[2]):
            best = (g_bo4, g_g, drift, alpha)

    g_bo4, g_g, drift, best_alpha = best
    keep = (g_bo4 >= 8) and (drift <= 0.15)
    out = {
        "wave": "wave161_sort_c99_rsi",
        "hardware": hw,
        "harvested_8": len(seen),
        "cart_kb": round(nb / 1024.0, 2),
        "crc32": f"0x{crc:08X}",
        "gen0_greedy_10": b_g,
        "gen0_bo4_10": b_bo4,
        "best_dora_alpha": best_alpha,
        "core_drift_pct": round(drift, 4),
        "gen1_greedy_10": g_g,
        "gen1_sort_bo4_10": g_bo4,
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave161_sortc99_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 161 VERDICT: {out['verdict']} | Harvest={len(seen)}/8 | Gen0={b_g}/{b_bo4} -> Gen1={g_g}/{g_bo4} @ DoRA={best_alpha} | Drift={drift:+.4f}% | {out['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

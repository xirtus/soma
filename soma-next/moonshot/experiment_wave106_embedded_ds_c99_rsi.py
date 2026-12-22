#!/usr/bin/env python3
"""experiment_wave106_embedded_ds_c99_rsi.py — Wave 106 Colab Local Fast RSI Breakthrough:

Tests **MB-266 (Zero-Teacher Embedded Data-Structures & Algorithms C99 RSI on `1.55 GB Q4_1 3B`)**:
  - Self-plays `DSC_TRAIN_8` -> `/tmp/rsi-dsc-gen1-r4.soma_cart` (`124 KB`) via `gcc -std=c99 -O2`.
  - Evaluates on `DSC_UNSEEN_10` (lower_bound, insertion_sort, array_rotate_left, dedup_sorted,
    two_sum_sorted, kadane_max_sub, prefix_sums, merge_sorted, is_palindrome_c, majority_elem).
  - Keep Gate: `dsc_unseen_10 >= 8/10 (80%+)` AND `core_drift_pct <= +0.15%`!
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import List, Optional, Tuple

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
    eval_ppl,
    quantize_spine_asym_4bit_inplace,
)
from experiment_wave68_c99_systems_rsi import run_c_test  # noqa: E402

DSC_SYS = "Write ONLY the requested C99 function(s) (no main, no #include, no markdown fences, no explanations)."

DSC_TRAIN_8: List[Tuple[str, str]] = [
    ("Write `int find_idx(const int *a, int n, int target)` returning first index of `target` or `-1`.", "int main(void){ int a[]={4,7,2,7}; assert(find_idx(a,4,7)==1 && find_idx(a,4,9)==-1); return 0; }"),
    ("Write `void reverse_sub(int *a, int l, int r)` reversing `a[l..r]` inclusive in-place.", "int main(void){ int a[]={1,2,3,4,5}; reverse_sub(a,1,3); assert(a[1]==4&&a[2]==3&&a[3]==2); return 0; }"),
    ("Write `int is_sorted_c(const int *a, int n)` returning `1` if non-decreasing else `0`.", "int main(void){ int a[]={1,2,2,5}, b[]={1,3,2}; assert(is_sorted_c(a,4)==1 && is_sorted_c(b,3)==0); return 0; }"),
    ("Write `int count_val(const int *a, int n, int v)` returning occurrences of `v`.", "int main(void){ int a[]={1,2,1,3,1}; assert(count_val(a,5,1)==3); return 0; }"),
    ("Write `int ring_next(int idx, int cap)` returning `(idx + 1) % cap`.", "int main(void){ assert(ring_next(3,4)==0 && ring_next(1,4)==2); return 0; }"),
    ("Write `int min_idx(const int *a, int n)` returning index of minimum element (`n >= 1`).", "int main(void){ int a[]={5,2,9,1,3}; assert(min_idx(a,5)==3); return 0; }"),
    ("Write `void fill_seq(int *a, int n, int start)` filling `a[i] = start + i`.", "int main(void){ int a[3]; fill_seq(a,3,10); assert(a[0]==10&&a[1]==11&&a[2]==12); return 0; }"),
    ("Write `int second_max_c(const int *a, int n)` returning 2nd largest element (assume `n >= 2`, distinct).", "int main(void){ int a[]={3,9,1,7}; assert(second_max_c(a,4)==7); return 0; }"),
]

DSC_UNSEEN_10: List[Tuple[str, str]] = [
    ("Write `int lower_bound_c(const int *a, int n, int target)` returning first index `i` with `a[i] >= target` (or `n` if all `< target`) in sorted `a`.", "int main(void){ int a[]={1,3,3,5,8}; assert(lower_bound_c(a,5,3)==1 && lower_bound_c(a,5,9)==5 && lower_bound_c(a,5,0)==0); return 0; }"),
    ("Write `void insertion_sort_c(int *a, int n)` sorting `a[0..n-1]` ascending in-place.", "int main(void){ int a[]={5,1,4,2,8}; insertion_sort_c(a,5); assert(a[0]==1&&a[1]==2&&a[2]==4&&a[3]==5&&a[4]==8); return 0; }"),
    ("Write `int dedup_sorted_c(int *a, int n)` removing duplicates in-place from sorted `a` and returning new length.", "int main(void){ int a[]={1,1,2,3,3,3,4}; int k=dedup_sorted_c(a,7); assert(k==4 && a[0]==1&&a[1]==2&&a[2]==3&&a[3]==4); return 0; }"),
    ("Write `void rotate_left_c(int *a, int n, int k)` rotating array `a` left by `k` positions in-place.", "int main(void){ int a[]={1,2,3,4,5}; rotate_left_c(a,5,2); assert(a[0]==3&&a[1]==4&&a[2]==5&&a[3]==1&&a[4]==2); return 0; }"),
    ("Write `int two_sum_sorted(const int *a, int n, int target)` returning `1` if any two distinct indices sum to `target`, else `0` (sorted `a`).", "int main(void){ int a[]={1,2,4,7,11}; assert(two_sum_sorted(a,5,9)==1 && two_sum_sorted(a,5,10)==0); return 0; }"),
    ("Write `int kadane_max(const int *a, int n)` returning maximum contiguous subarray sum (`n >= 1`).", "int main(void){ int a[]={-2,1,-3,4,-1,2,1,-5,4}; assert(kadane_max(a,9)==6); int b[]={-5,-2,-8}; assert(kadane_max(b,3)==-2); return 0; }"),
    ("Write `void prefix_sums_c(const int *a, int *out, int n)` storing `out[i] = a[0]+...+a[i]`.", "int main(void){ int a[]={1,2,3,4}, o[4]={0}; prefix_sums_c(a,o,4); assert(o[0]==1&&o[1]==3&&o[2]==6&&o[3]==10); return 0; }"),
    ("Write `void merge_sorted_c(const int *a, int na, const int *b, int nb, int *out)` merging sorted `a` and `b` into `out`.", "int main(void){ int a[]={1,4,6}, b[]={2,3,5}, o[6]={0}; merge_sorted_c(a,3,b,3,o); assert(o[0]==1&&o[1]==2&&o[2]==3&&o[3]==4&&o[4]==5&&o[5]==6); return 0; }"),
    ("Write `int is_palin_c(const char *s)` returning `1` if NUL-terminated `s` is a palindrome, else `0`.", "int main(void){ assert(is_palin_c(\"racecar\")==1 && is_palin_c(\"abba\")==1 && is_palin_c(\"abc\")==0); return 0; }"),
    ("Write `int majority_elem_c(const int *a, int n)` returning the element appearing `> n/2` times (Boyer-Moore, guaranteed to exist).", "int main(void){ int a[]={2,2,1,1,1,2,2}; assert(majority_elem_c(a,7)==2); return 0; }"),
]


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    here = Path(__file__).resolve().parent
    print("=" * 94)
    print(f"WAVE 106 `MB-266` ZERO-TEACHER EMBEDDED DATA STRUCTURES C99 RSI on {hw}")
    print("=" * 94, flush=True)

    tok = AutoTokenizer.from_pretrained(HOST_3B)
    host = AutoModelForCausalLM.from_pretrained(HOST_3B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    host.eval()
    for p in host.parameters():
        p.requires_grad_(False)
    quantize_spine_asym_4bit_inplace(host, 64)
    n_layers = len(host.model.layers)
    full_set = {0, 4, 8, 12, 16, 20, 24, 28, n_layers - 1}
    for i in range(n_layers):
        host.model.layers[i] = O1MaskWrapper(host.model.layers[i], sink=4, win=128, enabled=(i not in full_set))

    base_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    c_game = load_soma_cart(str(here / "soma-game-v1-ecs-14b-r4.soma_cart"), device)[0]
    target_layers = sorted({k[0] for k in c_game.keys()})
    base_weights = {
        key: getattr(host.model.layers[key[0]].layer.self_attn, key[1]).weight.detach().clone()
        for key in c_game.keys()
    }
    wide_basis = collect_wide_core_basis(host, tok, device, target_layers, k_null=160)

    def fmt(usr_p: str) -> str:
        return tok.apply_chat_template([{"role": "system", "content": DSC_SYS}, {"role": "user", "content": usr_p}], tokenize=False, add_generation_prompt=True)

    @torch.no_grad()
    def eval_d10(tag: str) -> int:
        ok = 0
        for prompt, harn in DSC_UNSEEN_10:
            inp = tok(fmt(prompt), return_tensors="pt").to(device)
            out = host.generate(**inp, max_new_tokens=180, do_sample=False, pad_token_id=tok.eos_token_id)
            if run_c_test(tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True), harn)[0]:
                ok += 1
        print(f"  [{tag} DSC_UNSEEN_10] {ok}/10 ({ok*10:.0f}%)", flush=True)
        return ok

    b_d = eval_d10("Gen0")
    triples: List[Tuple[str, str, str]] = []
    seen = set()
    with torch.no_grad():
        for idx, (prompt, harn) in enumerate(DSC_TRAIN_8):
            p_txt = fmt(prompt)
            inp = tok(p_txt, return_tensors="pt").to(device)
            og = host.generate(**inp, max_new_tokens=180, do_sample=False, pad_token_id=tok.eos_token_id)
            rg = tok.decode(og[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            ok, err = run_c_test(rg, harn)
            neg = f"```c\n{rg}\n```" if ok else rg
            win: Optional[str] = rg if ok else None
            if win is None:
                id_p = tok(fmt(f"{prompt}\n// gcc error: {err}\n// Output ONLY raw C99 code with zero markdown fences."), return_tensors="pt").to(device)
                for k_i in range(4):
                    si = id_p if k_i == 0 else inp
                    oc = host.generate(**si, max_new_tokens=180, do_sample=(k_i > 0), temperature=0.72 if k_i > 0 else 1.0, top_p=0.92, pad_token_id=tok.eos_token_id)
                    cand = "\n".join(ln for ln in tok.decode(oc[0][si["input_ids"].shape[1]:], skip_special_tokens=True).splitlines() if not ln.strip().startswith("```")).strip()
                    if run_c_test(cand, harn)[0]:
                        win = cand
                        break
            if win is not None:
                seen.add(idx)
                triples.append((p_txt, win, neg))
                if "```" not in neg:
                    triples.append((p_txt, win, f"```c\n{win}\n```"))

    cand_raw = distill_nullspace_dpo_cartridge(host, tok, device, triples, target_layers, wide_basis, rank=4, steps=64, lr=3.2e-3)
    nb, crc = pack_soma_cart({k: (A * 0.65, B) for k, (A, B) in cand_raw.items()}, "/tmp/rsi-dsc-gen1-r4.soma_cart")
    apply_svd_guarded_hive(host, base_weights, [load_soma_cart("/tmp/rsi-dsc-gen1-r4.soma_cart", device)[0]], orthogonal=True)

    drift = (eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
    a_d = eval_d10("Gen1")
    keep = (a_d >= 8) and (drift <= 0.15)
    out = {
        "wave": "wave106_embedded_ds_c99_rsi",
        "hardware": hw,
        "harvested_8": len(seen),
        "cart_kb": round(nb / 1024.0, 2),
        "crc32": f"0x{crc:08X}",
        "core_drift_pct": round(drift, 4),
        "gen0_dsc_unseen_10": b_d,
        "gen1_dsc_unseen_10": a_d,
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave106_dsc_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 106 VERDICT: {out['verdict']} | Harvest={len(seen)}/8 | DSC={b_d}/10 -> {a_d}/10 | Drift={drift:+.4f}% | {out['elapsed_s']:.2f}s", flush=True)


if __name__ == "__main__":
    main()

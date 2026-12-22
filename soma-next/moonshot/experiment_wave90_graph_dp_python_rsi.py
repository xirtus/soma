#!/usr/bin/env python3
"""experiment_wave90_graph_dp_python_rsi.py — Wave 90 Colab Local Fast RSI Breakthrough:

Tests **MB-250 (Zero-Teacher Graph & Dynamic Programming Python RSI on `1.55 GB Q4_1 3B`)**:
  - Self-plays `GDP_TRAIN_8` -> `/tmp/rsi-graphdp-gen1-r4.soma_cart` (`124 KB`) via `python3` subprocess.
  - Evaluates on `GDP_UNSEEN_10` (Dijkstra shortest path, 0/1 knapsack, edit distance, coin change,
    LIS, topological sort, cycle detection, merge intervals, connected components, house robber).
  - Keep Gate: `gdp_unseen_10 >= 8/10 (80%+)` AND `core_drift_pct <= +0.15%`!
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
from experiment_wave35_cross_lang_python_rust_rsi import run_py_test  # noqa: E402

GDP_SYS = "Write ONLY the requested Python function (using stdlib only, no markdown fences, no explanations)."

GDP_TRAIN_8: List[Tuple[str, str]] = [
    ("Write `def fib_dp(n: int) -> int:` returning the n-th Fibonacci number (`fib_dp(0)=0, fib_dp(1)=1`) in O(n) time.", "assert fib_dp(0)==0 and fib_dp(10)==55"),
    ("Write `def climb_stairs(n: int) -> int:` returning number of ways to climb `n` stairs taking 1 or 2 steps.", "assert climb_stairs(1)==1 and climb_stairs(5)==8"),
    ("Write `def max_subarray(nums: list) -> int:` returning maximum contiguous subarray sum (non-empty `nums`).", "assert max_subarray([-2,1,-3,4,-1,2,1,-5,4])==6 and max_subarray([-3,-1])==-1"),
    ("Write `def bfs_dist(n: int, edges: list, src: int, dst: int) -> int:` returning shortest unweighted path length from `src` to `dst` in undirected graph `0..n-1`, or `-1`.", "assert bfs_dist(4, [(0,1),(1,2),(2,3)], 0, 3)==3 and bfs_dist(3, [(0,1)], 0, 2)==-1"),
    ("Write `def unique_paths(m: int, n: int) -> int:` returning number of grid paths from `(0,0)` to `(m-1,n-1)` moving only right or down.", "assert unique_paths(3, 7)==28 and unique_paths(1, 5)==1"),
    ("Write `def min_cost_stairs(cost: list) -> int:` returning min cost to reach top (start at index 0 or 1, step 1 or 2).", "assert min_cost_stairs([10,15,20])==15 and min_cost_stairs([1,100,1,1,1,100,1,1,100,1])==6"),
    ("Write `def has_path(n: int, edges: list, src: int, dst: int) -> bool:` returning whether `dst` is reachable from `src` in directed graph `0..n-1`.", "assert has_path(4, [(0,1),(1,2)], 0, 2) is True and has_path(4, [(0,1),(2,3)], 0, 3) is False"),
    ("Write `def count_components(n: int, edges: list) -> int:` returning number of connected components in undirected graph `0..n-1`.", "assert count_components(5, [(0,1),(1,2),(3,4)])==2 and count_components(3, [])==3"),
]

GDP_UNSEEN_10: List[Tuple[str, str]] = [
    ("Write `def coin_change(coins: list, amount: int) -> int:` returning fewest coins to make `amount`, or `-1` if impossible.", "assert coin_change([1,2,5], 11)==3 and coin_change([2], 3)==-1 and coin_change([1], 0)==0"),
    ("Write `def knapsack_01(weights: list, values: list, cap: int) -> int:` returning maximum 0/1 knapsack value for capacity `cap`.", "assert knapsack_01([1,3,4,5], [1,4,5,7], 7)==9"),
    ("Write `def edit_distance(a: str, b: str) -> int:` returning Levenshtein edit distance between `a` and `b`.", "assert edit_distance('horse', 'ros')==3 and edit_distance('', 'abc')==3"),
    ("Write `def lis_len(nums: list) -> int:` returning length of longest strictly increasing subsequence.", "assert lis_len([10,9,2,5,3,7,101,18])==4 and lis_len([])==0"),
    ("Write `def house_robber(nums: list) -> int:` returning max sum of non-adjacent elements in `nums`.", "assert house_robber([2,7,9,3,1])==12 and house_robber([])==0"),
    ("Write `def merge_intervals(ivs: list) -> list:` merging overlapping `[start, end]` intervals sorted by start.", "assert merge_intervals([[1,3],[2,6],[8,10],[15,18]])==[[1,6],[8,10],[15,18]]"),
    ("Write `def dijkstra(n: int, edges: list, src: int) -> list:` returning shortest distances from `src` in directed weighted graph `edges=(u,v,w)` (`float('inf')` if unreachable).", "assert dijkstra(4, [(0,1,4),(0,2,1),(2,1,2),(1,3,1)], 0)==[0,3,1,4]"),
    ("Write `def has_cycle_dir(n: int, edges: list) -> bool:` returning `True` if directed graph `0..n-1` has a cycle.", "assert has_cycle_dir(3, [(0,1),(1,2),(2,0)]) is True and has_cycle_dir(3, [(0,1),(1,2)]) is False"),
    ("Write `def topo_can_finish(n: int, prereqs: list) -> bool:` returning `True` if all `n` courses with `(course, pre)` prerequisites can be finished.", "assert topo_can_finish(2, [[1,0]]) is True and topo_can_finish(2, [[1,0],[0,1]]) is False"),
    ("Write `def word_break(s: str, words: list) -> bool:` returning `True` if `s` can be segmented into space-separated dictionary `words`.", "assert word_break('leetcode', ['leet','code']) is True and word_break('catsandog', ['cats','dog','sand','and','cat']) is False"),
]


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    here = Path(__file__).resolve().parent
    print("=" * 94)
    print(f"WAVE 90 `MB-250` ZERO-TEACHER GRAPH & DP PYTHON RSI on {hw}")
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
        return tok.apply_chat_template([{"role": "system", "content": GDP_SYS}, {"role": "user", "content": usr_p}], tokenize=False, add_generation_prompt=True)

    @torch.no_grad()
    def eval_gdp10(tag: str) -> int:
        ok = 0
        for prompt, harn in GDP_UNSEEN_10:
            inp = tok(fmt(prompt), return_tensors="pt").to(device)
            out = host.generate(**inp, max_new_tokens=220, do_sample=False, pad_token_id=tok.eos_token_id)
            if run_py_test(tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True), harn)[0]:
                ok += 1
        print(f"  [{tag} GDP_UNSEEN_10] {ok}/10 ({ok*10:.0f}%)", flush=True)
        return ok

    b_gdp = eval_gdp10("Gen0")
    triples: List[Tuple[str, str, str]] = []
    seen = set()
    with torch.no_grad():
        for idx, (prompt, harn) in enumerate(GDP_TRAIN_8):
            p_txt = fmt(prompt)
            inp = tok(p_txt, return_tensors="pt").to(device)
            og = host.generate(**inp, max_new_tokens=220, do_sample=False, pad_token_id=tok.eos_token_id)
            rg = tok.decode(og[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            ok, err = run_py_test(rg, harn)
            neg = f"```python\n{rg}\n```" if ok else rg
            win: Optional[str] = rg if ok else None
            if win is None:
                id_p = tok(fmt(f"{prompt}\n# Error: {err}\n# Output ONLY raw Python code with zero markdown fences."), return_tensors="pt").to(device)
                for k_i in range(4):
                    si = id_p if k_i == 0 else inp
                    oc = host.generate(**si, max_new_tokens=220, do_sample=(k_i > 0), temperature=0.72 if k_i > 0 else 1.0, top_p=0.92, pad_token_id=tok.eos_token_id)
                    cand = "\n".join(ln for ln in tok.decode(oc[0][si["input_ids"].shape[1]:], skip_special_tokens=True).splitlines() if not ln.strip().startswith("```")).strip()
                    if run_py_test(cand, harn)[0]:
                        win = cand
                        break
            if win is not None:
                seen.add(idx)
                triples.append((p_txt, win, neg))
                if "```" not in neg:
                    triples.append((p_txt, win, f"```python\n{win}\n```"))

    cand_raw = distill_nullspace_dpo_cartridge(host, tok, device, triples, target_layers, wide_basis, rank=4, steps=64, lr=3.2e-3)
    nb, crc = pack_soma_cart({k: (A * 0.60, B) for k, (A, B) in cand_raw.items()}, "/tmp/rsi-graphdp-gen1-r4.soma_cart")
    apply_svd_guarded_hive(host, base_weights, [load_soma_cart("/tmp/rsi-graphdp-gen1-r4.soma_cart", device)[0]], orthogonal=True)

    drift = (eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
    a_gdp = eval_gdp10("Gen1")
    keep = (a_gdp >= 8) and (drift <= 0.15)
    out = {
        "wave": "wave90_graph_dp_python_rsi",
        "hardware": hw,
        "harvested_8": len(seen),
        "cart_kb": round(nb / 1024.0, 2),
        "crc32": f"0x{crc:08X}",
        "core_drift_pct": round(drift, 4),
        "gen0_gdp_unseen_10": b_gdp,
        "gen1_gdp_unseen_10": a_gdp,
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave90_gdp_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 90 VERDICT: {out['verdict']} | Harvest={len(seen)}/8 | GraphDP={b_gdp}/10 -> {a_gdp}/10 | Drift={drift:+.4f}% | {out['elapsed_s']:.2f}s", flush=True)


if __name__ == "__main__":
    main()

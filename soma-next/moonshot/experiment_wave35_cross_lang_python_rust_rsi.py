#!/usr/bin/env python3
"""experiment_wave35_cross_lang_python_rust_rsi.py — Wave 35 Colab Local Fast RSI Breakthrough:

Tests **MB-195 (Cross-Language Zero-Teacher RSI: Python + Rust Algorithm Synthesis in ONE `124 KB` Cartridge)**:
  - In Wave 33 (`MB-193`), pure zero-teacher self-play pushed `1.55 GB Q4_1 3B` from `0/12 -> 10/12 (83.3%)`
    on unseen from-scratch Rust algorithms at `-0.0499%` Core healing.
  - Now we test true **cross-language Recursive Self-Improvement (`0` human labels!)**:
      1. `PY_TRAIN_8` (8 Python algorithm tasks verified by `python3` deterministic `assert` harnesses)
      2. `ALGO_TRAIN_8` (8 Rust algorithm tasks verified by `rustc --test`)
    Harvested via `1.55 GB Q4_1 3B` self-play and distilled into ONE `124 KB` `k=160 Null-Space DPO` cartridge.
  - Evaluates on unseen `PY_UNSEEN_10` (`>= 7/10`) AND unseen `ALGO_UNSEEN_12` (`>= 8/12`) AND `Core PPL drift <= +0.15%`!
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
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
    ensure_rustc,
    eval_ppl,
    quantize_spine_asym_4bit_inplace,
)
from experiment_wave24_rsi_3gen_and_fast_m5_target import run_rustc_test  # noqa: E402
from experiment_wave29_hard_rust_algorithms_and_3b_to_1p5b_rsi import (  # noqa: E402
    ALGO_SYS,
    ALGO_TRAIN_8,
    ALGO_UNSEEN_12,
)

PY_SYS = "Write clean Python 3 code implementing ONLY the requested function(s). Output raw Python code ONLY with zero markdown fences and zero explanations."

PY_TRAIN_8: List[Tuple[str, str]] = [
    ("Write `def merge_intervals(ivs: list[tuple[int, int]]) -> list[tuple[int, int]]:` that merges overlapping inclusive intervals sorted by start.",
     "assert merge_intervals([(1,3),(2,6),(8,10),(15,18)]) == [(1,6),(8,10),(15,18)]\nassert merge_intervals([]) == []\nassert merge_intervals([(1,4),(4,5)]) == [(1,5)]"),
    ("Write `def binary_search(arr: list[int], target: int) -> int:` returning index of target or -1 if absent.",
     "assert binary_search([1,3,5,7,9], 7) == 3\nassert binary_search([1,3,5,7,9], 2) == -1\nassert binary_search([], 1) == -1"),
    ("Write `def longest_common_prefix(strs: list[str]) -> str:` returning longest common prefix.",
     "assert longest_common_prefix(['flower','flow','flight']) == 'fl'\nassert longest_common_prefix(['dog','racecar','car']) == ''\nassert longest_common_prefix([]) == ''"),
    ("Write `def valid_parens(s: str) -> bool:` checking balanced `()[]{}`.",
     "assert valid_parens('()[]{}') is True\nassert valid_parens('([)]') is False\nassert valid_parens('{[]}') is True"),
    ("Write `def kadane(nums: list[int]) -> int:` returning max subarray sum (assume non-empty).",
     "assert kadane([-2,1,-3,4,-1,2,1,-5,4]) == 6\nassert kadane([-5,-2,-9]) == -2"),
    ("Write `def two_sum(nums: list[int], target: int) -> tuple[int, int]:` returning 0-based indices i < j.",
     "assert two_sum([2,7,11,15], 9) == (0,1)\nassert two_sum([3,2,4], 6) == (1,2)"),
    ("Write `def rle_encode(s: str) -> str:` encoding runs like `'aaabbc'` -> `'a3b2c1'`.",
     "assert rle_encode('aaabbc') == 'a3b2c1'\nassert rle_encode('') == ''"),
    ("Write `def matrix_transpose(m: list[list[int]]) -> list[list[int]]:`.",
     "assert matrix_transpose([[1,2,3],[4,5,6]]) == [[1,4],[2,5],[3,6]]\nassert matrix_transpose([]) == []"),
]

PY_UNSEEN_10: List[Tuple[str, str]] = [
    ("Write `def edit_distance(a: str, b: str) -> int:` computing Levenshtein distance.",
     "assert edit_distance('kitten','sitting') == 3\nassert edit_distance('','abc') == 3\nassert edit_distance('abc','abc') == 0"),
    ("Write `def coin_change(coins: list[int], amount: int) -> int:` returning min coins or -1.",
     "assert coin_change([1,2,5], 11) == 3\nassert coin_change([2], 3) == -1\nassert coin_change([1], 0) == 0"),
    ("Write `def topo_sort(n: int, edges: list[tuple[int, int]]) -> list[int]:` returning a valid topological order for DAG nodes `0..n-1` or `[]` if cyclic.",
     "res = topo_sort(4, [(0,1),(0,2),(1,3),(2,3)])\nassert len(res) == 4 and res.index(0) < res.index(1) < res.index(3) and res.index(2) < res.index(3)\nassert topo_sort(2, [(0,1),(1,0)]) == []"),
    ("Write `def eval_rpn(tokens: list[str]) -> int:` evaluating Reverse Polish Notation with integer truncation toward zero for `/`.",
     "assert eval_rpn(['2','1','+','3','*']) == 9\nassert eval_rpn(['4','13','5','/','+']) == 6\nassert eval_rpn(['10','6','9','3','+','-11','*','/','*','17','+','5','+']) == 22"),
    ("Write `def lis_length(nums: list[int]) -> int:` returning length of strictly increasing subsequence.",
     "assert lis_length([10,9,2,5,3,7,101,18]) == 4\nassert lis_length([]) == 0\nassert lis_length([7,7,7]) == 1"),
    ("Write `def dijkstra(n: int, edges: list[tuple[int, int, int]], src: int) -> list[int]:` for directed weighted graph (non-negative weights), returning `-1` for unreachable.",
     "assert dijkstra(4, [(0,1,4),(0,2,1),(2,1,2),(1,3,1),(2,3,5)], 0) == [0,3,1,4]"),
    ("Write `def spiral_order(m: list[list[int]]) -> list[int]:`.",
     "assert spiral_order([[1,2,3],[4,5,6],[7,8,9]]) == [1,2,3,6,9,8,7,4,5]\nassert spiral_order([]) == []"),
    ("Write `def has_cycle_undirected(n: int, edges: list[tuple[int, int]]) -> bool:`.",
     "assert has_cycle_undirected(4, [(0,1),(1,2),(2,0)]) is True\nassert has_cycle_undirected(4, [(0,1),(1,2),(2,3)]) is False"),
    ("Write `def kmp_search(text: str, pat: str) -> int:` returning first index of `pat` in `text` or `-1`.",
     "assert kmp_search('ababcabcabababd', 'ababd') == 10\nassert kmp_search('hello', 'world') == -1\nassert kmp_search('abc', '') == 0"),
    ("Write `def decode_ways(s: str) -> int:` counting ways to decode digit string `'1'..'26'`.",
     "assert decode_ways('226') == 3\nassert decode_ways('06') == 0\nassert decode_ways('12') == 2"),
]


def run_py_test(raw_code: str, harness: str) -> Tuple[bool, str]:
    if "```" in raw_code:
        return False, "markdown_fence_violation"
    src = raw_code.strip() + "\n\n" + harness + "\n"
    try:
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
            tf.write(src)
            p = tf.name
        proc = subprocess.run([sys.executable, p], capture_output=True, text=True, timeout=5)
        Path(p).unlink(missing_ok=True)
        if proc.returncode == 0:
            return True, ""
        return False, (proc.stderr or proc.stdout).strip().splitlines()[-1][:140]
    except Exception as exc:
        return False, str(exc)[:140]


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    here = Path(__file__).resolve().parent
    print("=" * 94)
    print(f"WAVE 35 `MB-195` CROSS-LANGUAGE (PYTHON + RUST) ZERO-TEACHER RSI on {hw}")
    print("=" * 94, flush=True)

    ensure_rustc()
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

    def fmt(sys_p: str, usr_p: str) -> str:
        return tok.apply_chat_template(
            [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}],
            tokenize=False,
            add_generation_prompt=True,
        )

    @torch.no_grad()
    def eval_py10(tag: str) -> int:
        ok = 0
        for prompt, harn in PY_UNSEEN_10:
            inp = tok(fmt(PY_SYS, prompt), return_tensors="pt").to(device)
            out = host.generate(**inp, max_new_tokens=200, do_sample=False, pad_token_id=tok.eos_token_id)
            if run_py_test(tok.decode(out[0][inp["input_ids"].shape[1] :], skip_special_tokens=True), harn)[0]:
                ok += 1
        print(f"  [{tag} Python] {ok}/10 ({ok*10:.0f}%)", flush=True)
        return ok

    @torch.no_grad()
    def eval_rust12(tag: str) -> int:
        ok = 0
        for prompt, harn in ALGO_UNSEEN_12:
            inp = tok(fmt(ALGO_SYS, prompt), return_tensors="pt").to(device)
            out = host.generate(**inp, max_new_tokens=200, do_sample=False, pad_token_id=tok.eos_token_id)
            if run_rustc_test(tok.decode(out[0][inp["input_ids"].shape[1] :], skip_special_tokens=True), harn, allow_strip=False)[0]:
                ok += 1
        print(f"  [{tag} RustAlgo] {ok}/12 ({ok/12*100:.1f}%)", flush=True)
        return ok

    b_py = eval_py10("Gen0")
    b_rs = eval_rust12("Gen0")

    triples: List[Tuple[str, str, str]] = []
    seen = set()
    pool = [("py", i, p, h, PY_SYS, "python") for i, (p, h) in enumerate(PY_TRAIN_8)] + [
        ("rs", i, p, h, ALGO_SYS, "rust") for i, (p, h) in enumerate(ALGO_TRAIN_8)
    ]
    with torch.no_grad():
        for lang, idx, prompt, harn, sys_p, fence in pool:
            tid = f"{lang}_{idx}"
            p_txt = fmt(sys_p, prompt)
            inp = tok(p_txt, return_tensors="pt").to(device)
            og = host.generate(**inp, max_new_tokens=200, do_sample=False, pad_token_id=tok.eos_token_id)
            rg = tok.decode(og[0][inp["input_ids"].shape[1] :], skip_special_tokens=True).strip()
            ok, err = run_py_test(rg, harn) if lang == "py" else run_rustc_test(rg, harn, allow_strip=False)
            neg = f"```{fence}\n{rg}\n```" if ok else rg
            win: Optional[str] = rg if ok else None
            if win is None:
                id_p = tok(fmt(sys_p, f"{prompt}\n# Error: {err}\n# Output ONLY raw code with zero markdown fences."), return_tensors="pt").to(device)
                for k_i in range(4):
                    si = id_p if k_i == 0 else inp
                    oc = host.generate(**si, max_new_tokens=200, do_sample=(k_i > 0), temperature=0.72 if k_i > 0 else 1.0, top_p=0.92, pad_token_id=tok.eos_token_id)
                    cand = "\n".join(ln for ln in tok.decode(oc[0][si["input_ids"].shape[1] :], skip_special_tokens=True).splitlines() if not ln.strip().startswith("```")).strip()
                    ok_c = run_py_test(cand, harn)[0] if lang == "py" else run_rustc_test(cand, harn, allow_strip=False)[0]
                    if ok_c:
                        win = cand
                        break
            if win is not None and tid not in seen:
                seen.add(tid)
                triples.append((p_txt, win, neg))
                if "```" not in neg:
                    triples.append((p_txt, win, f"```{fence}\n{win}\n```"))

    cand_raw = distill_nullspace_dpo_cartridge(host, tok, device, triples, target_layers, wide_basis, rank=4, steps=80, lr=3.5e-3)
    nb, crc = pack_soma_cart({k: (A * 0.80, B) for k, (A, B) in cand_raw.items()}, "/tmp/rsi-cross-lang-py-rs-r4.soma_cart")
    apply_svd_guarded_hive(host, base_weights, [load_soma_cart("/tmp/rsi-cross-lang-py-rs-r4.soma_cart", device)[0]], orthogonal=True)

    drift = (eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
    a_py = eval_py10("Gen1")
    a_rs = eval_rust12("Gen1")
    keep = (a_py >= 7) and (a_rs >= 8) and (drift <= 0.15)
    out = {
        "wave": "wave35_cross_lang_python_rust_rsi",
        "hardware": hw,
        "harvested_16": len(seen),
        "cart_kb": round(nb / 1024.0, 2),
        "crc32": f"0x{crc:08X}",
        "base_py_10": b_py,
        "base_rust_12": b_rs,
        "after_py_10": a_py,
        "after_rust_12": a_rs,
        "core_drift_pct": round(drift, 4),
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave35_cross_lang_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 35 VERDICT: {out['verdict']} | Py={b_py}->{a_py}/10 | Rust={b_rs}->{a_rs}/12 | Drift={drift:+.4f}% | {out['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()

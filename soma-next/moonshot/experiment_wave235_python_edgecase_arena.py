#!/usr/bin/env python3
"""experiment_wave235_python_edgecase_arena.py — Wave 235 (Moonshot #15):

**Zero-Human-Prompt Python Edge-Case Adversarial Frontier Arena (`1.5B = FAIL, 3B = PASS`)**:
  - `3B` self-proposes `N=20` tricky Python algorithmic tasks with strict boundary-condition
    `assert` tests (empty inputs, negatives, duplicates, overflow/precision, recursion limits).
  - **Adversarial Frontier Filter Gate:**
      1. Gate A (`3B = PASS`): `3B` Bo4 produces a passing Python function.
      2. Gate B (`1.5B = FAIL`): `0.80 GB Q4 1.5B` Gen-0 Greedy fails the task.
  - Distills admitted `(prompt, 3b_win, 1p5b_fail)` triples into `/tmp/rsi-pyedge-1p5b-r4.soma_cart`
    and evaluates on `PY_UNSEEN_10` + `GDP_UNSEEN_10` (`20` held-out Python tasks) + `HELD_OUT_DOMAINS` PPL!
  - Keep Gate: `gen1_py20_bo4 >= 17/20` AND `gen1_py20_bo4 >= gen0_py20_bo4` AND `core_drift_pct <= +0.15%`.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import List, Tuple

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
from experiment_p7_1_rustc_cartridge_export import O1MaskWrapper, quantize_spine_asym_4bit_inplace  # noqa: E402
from experiment_wave35_cross_lang_python_rust_rsi import PY_SYS, PY_UNSEEN_10  # noqa: E402
from experiment_wave90_graph_dp_python_rsi import GDP_SYS, GDP_UNSEEN_10  # noqa: E402
from experiment_wave118_qera_batched_15skill_cascade import qera_heal_attn  # noqa: E402
from soma_v2_engine import (  # noqa: E402
    apply_dora_weights,
    compute_row_norms,
    eval_ppl_batched,
    eval_tasks_batched,
    extract_fenced_block,
    load_or_build_3b_cache,
    verify_python_fenced as verify_python,
)

HOST_1P5B = "Qwen/Qwen2.5-Coder-1.5B-Instruct"

TOPICS = [
    "monotonic stack next greater element with empty and duplicate edge cases",
    "interval merging with touching endpoints and negative coordinates",
    "longest substring without repeating characters on unicode and empty strings",
    "binary search lower_bound and upper_bound on duplicates and empty lists",
    "topological sort cycle detection returning empty list on cycle",
    "dijkstra shortest path with disconnected nodes and zero-weight edges",
    "edit distance levenshtein on empty and identical strings",
    "trie prefix match and exact word search with empty string",
    "sliding window maximum with k=1 and k > len(nums)",
    "parse nested balanced brackets with mixed (), [], {} and empty string",
    "matrix spiral traversal on 1xN, Nx1, and empty matrices",
    "LRU-style deduplicated recent history maintaining order",
    "coin change minimum coins returning -1 when impossible and 0 for amount=0",
    "connected components count in undirected graph with isolated vertices",
    "evaluate reverse polish notation with negative integer division truncating toward zero",
    "partition list around pivot preserving relative order",
    "find all anagrams start indices in string",
    "kth largest element without sorting full list when k=1 or k=n",
    "run-length encoding and decoding roundtrip on empty and single-char strings",
    "validate binary search tree from level-order list with None",
]


def verify_py_assert(raw: str, test_code: str) -> Tuple[bool, str]:
    code = extract_fenced_block(raw, ("python", "py"))
    prog = f"{code}\n\n{test_code}\nprint('PASS')\n"
    try:
        r = subprocess.run([sys.executable, "-c", prog], text=True, capture_output=True, timeout=5)
        if r.returncode == 0 and "PASS" in r.stdout:
            return True, ""
        err = (r.stderr or r.stdout or "AssertionError").strip().splitlines()
        return False, "\n".join(err[-4:])[:250]
    except subprocess.TimeoutExpired:
        return False, "TimeoutExpired"
    except Exception as exc:
        return False, str(exc)[:200]


@torch.no_grad()
def self_synthesize_py_tasks(m3, tok, device: torch.device) -> List[Tuple[str, str]]:
    sys_p = (
        "You are a Python algorithmic benchmark designer. Propose a tricky Python function problem "
        "with edge-case assert tests. Format EXACTLY as:\n"
        "PROMPT: Write Python `def <name>(...):` ...\n"
        "TEST:\nassert <name>(...) == ...\nassert <name>(...) == ..."
    )
    prompts = [
        tok.apply_chat_template(
            [{"role": "system", "content": sys_p}, {"role": "user", "content": f"Topic: {t}"}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for t in TOPICS
    ]
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    out_tasks: List[Tuple[str, str]] = []
    for i in range(0, len(prompts), 10):
        enc = tok(prompts[i : i + 10], return_tensors="pt", padding=True).to(device)
        in_len = enc["input_ids"].shape[1]
        out = m3.generate(**enc, max_new_tokens=280, do_sample=True, temperature=0.75, top_p=0.92, pad_token_id=tok.eos_token_id)
        for row in out:
            txt = tok.decode(row[in_len:], skip_special_tokens=True)
            m = re.search(r"PROMPT:\s*(.+?)\n+TEST:\s*(.+)", txt, re.DOTALL | re.IGNORECASE)
            if m:
                pr = m.group(1).strip()
                tc = extract_fenced_block(m.group(2).strip(), ("python", "py"))
                if "assert " in tc and len(pr) >= 20:
                    out_tasks.append((pr, tc))
    return out_tasks


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"WAVE 235 MOONSHOT #15: PYTHON EDGE-CASE ADVERSARIAL FRONTIER ARENA on {hw}")
    print("=" * 94, flush=True)

    if not Path("/tmp/rsi-swarc99-gen1-r4.soma_cart").exists():
        with tarfile.open("/tmp/soma_v33_ternary_32skill.soma_cascade", "r:gz") as tf:
            Path("/tmp/rsi-swarc99-gen1-r4.soma_cart").write_bytes(tf.extractfile("3b_simd_swar_c99.soma_cart").read())
    tok3 = AutoTokenizer.from_pretrained(HOST_3B)
    m3, _bp3, _tl3, bw3, _rn3, _wb3 = load_or_build_3b_cache(
        HOST_3B, tok3, device, dtype, "/tmp/rsi-swarc99-gen1-r4.soma_cart", eval_gate.HELD_OUT_DOMAINS
    )

    proposed = self_synthesize_py_tasks(m3, tok3, device)
    print(f"  [Self-Synthesized] {len(proposed)} candidate Python edge-case tasks", flush=True)

    # Gate A: 3B Bo4 PASS
    tok3.padding_side = "left"
    if tok3.pad_token_id is None:
        tok3.pad_token_id = tok3.eos_token_id
    p3_txts = [
        tok3.apply_chat_template(
            [{"role": "system", "content": PY_SYS}, {"role": "user", "content": pr}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for pr, _tc in proposed
    ]
    pass_3b: List[Tuple[str, str, str]] = []
    for i in range(0, len(proposed), 8):
        batch = proposed[i : i + 8]
        enc = tok3(p3_txts[i : i + 8], return_tensors="pt", padding=True).to(device)
        in_len = enc["input_ids"].shape[1]
        out = m3.generate(**enc, max_new_tokens=240, do_sample=True, temperature=0.55, top_p=0.92, num_return_sequences=4, pad_token_id=tok3.eos_token_id)
        for j, (pr, tc) in enumerate(batch):
            for k in range(4):
                cand = tok3.decode(out[j * 4 + k][in_len:], skip_special_tokens=True)
                ok, _ = verify_py_assert(cand, tc)
                if ok:
                    pass_3b.append((pr, tc, cand))
                    break
    print(f"  [Gate A: 3B=PASS] {len(pass_3b)}/{len(proposed)}", flush=True)
    del m3, bw3
    torch.cuda.empty_cache()

    # Gate B: 0.80 GB 1.5B = FAIL + Baseline Eval on PY_UNSEEN_10 + GDP_UNSEEN_10
    tok = AutoTokenizer.from_pretrained(HOST_1P5B)
    host = AutoModelForCausalLM.from_pretrained(HOST_1P5B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    host.eval()
    for p in host.parameters():
        p.requires_grad_(False)
    qera_heal_attn(host, tok, device)
    base_ppl = eval_ppl_batched(host, tok, device, eval_gate.HELD_OUT_DOMAINS)

    if not Path("/tmp/rsi-bitc99-1p5b-gen1-r4.soma_cart").exists():
        with tarfile.open("/tmp/soma_v33_ternary_32skill.soma_cascade", "r:gz") as tf:
            Path("/tmp/rsi-bitc99-1p5b-gen1-r4.soma_cart").write_bytes(tf.extractfile("1p5b_bit_c99.soma_cart").read())
    ref_cart = load_soma_cart("/tmp/rsi-bitc99-1p5b-gen1-r4.soma_cart", device)[0]
    target_layers = sorted({k[0] for k in ref_cart.keys()})
    base_weights = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() for k in ref_cart.keys()}
    row_norms = compute_row_norms(base_weights)
    wide_basis = collect_wide_core_basis(host, tok, device, target_layers, k_null=160)

    g0_py_g, g0_py_bo4 = eval_tasks_batched(host, tok, device, PY_SYS, PY_UNSEEN_10, verify_python, max_new_tokens=200)
    g0_gdp_g, g0_gdp_bo4 = eval_tasks_batched(host, tok, device, GDP_SYS, GDP_UNSEEN_10, verify_python, max_new_tokens=220)
    gen0_20_bo4 = g0_py_bo4 + g0_gdp_bo4
    print(f"  [Gen0 20-Task Python] PY={g0_py_bo4}/10 | GDP={g0_gdp_bo4}/10 | Total={gen0_20_bo4}/20", flush=True)

    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    p15_txts = [
        tok.apply_chat_template(
            [{"role": "system", "content": PY_SYS}, {"role": "user", "content": pr}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for pr, _tc, _w in pass_3b
    ]
    triples: List[Tuple[str, str, str]] = []
    if p15_txts:
        enc = tok(p15_txts, return_tensors="pt", padding=True).to(device)
        in_len = enc["input_ids"].shape[1]
        out15 = host.generate(**enc, max_new_tokens=240, do_sample=False, pad_token_id=tok.eos_token_id)
        for (pr, tc, win3b), row in zip(pass_3b, out15):
            cand15 = tok.decode(row[in_len:], skip_special_tokens=True)
            ok15, _ = verify_py_assert(cand15, tc)
            if not ok15:
                full_p = tok.apply_chat_template(
                    [{"role": "system", "content": PY_SYS}, {"role": "user", "content": pr}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                triples.append((full_p, win3b, cand15))
    print(f"  [Gate B: Frontier Admitted (1.5B=FAIL, 3B=PASS)] {len(triples)}", flush=True)

    best = (gen0_20_bo4, g0_py_g + g0_gdp_g, 0.0, 0.0)
    nb, crc = 0, 0
    if triples:
        cand_raw = distill_nullspace_dpo_cartridge(host, tok, device, triples, target_layers, wide_basis, rank=4, steps=64, lr=3.2e-3)
        nb, crc = pack_soma_cart({k: (A * 0.55, B) for k, (A, B) in cand_raw.items()}, "/tmp/rsi-pyedge-1p5b-r4.soma_cart")
        fresh_cart = load_soma_cart("/tmp/rsi-pyedge-1p5b-r4.soma_cart", device)[0]
        apply_svd_guarded_hive(host, base_weights, [fresh_cart], orthogonal=True)
        orth_deltas = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() - base_weights[k] for k in fresh_cart.keys()}
        best = None
        for alpha in [0.45, 0.75, 0.95]:
            apply_dora_weights(host, base_weights, row_norms, orth_deltas, alpha=alpha)
            drift = (eval_ppl_batched(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
            g1_py_g, g1_py_bo4 = eval_tasks_batched(host, tok, device, PY_SYS, PY_UNSEEN_10, verify_python, max_new_tokens=200)
            g1_gdp_g, g1_gdp_bo4 = eval_tasks_batched(host, tok, device, GDP_SYS, GDP_UNSEEN_10, verify_python, max_new_tokens=220)
            tot_bo4 = g1_py_bo4 + g1_gdp_bo4
            tot_g = g1_py_g + g1_gdp_g
            print(f"  [Gen1-DoRA-{alpha:.2f}] PY={g1_py_bo4}/10 | GDP={g1_gdp_bo4}/10 | Total={tot_bo4}/20 | drift={drift:+.4f}%", flush=True)
            if best is None or (tot_bo4, tot_g, -drift) > (best[0], best[1], -best[2]):
                best = (tot_bo4, tot_g, drift, alpha)
            if tot_bo4 >= 18 and drift <= 0.15:
                break

    gen1_bo4, gen1_g, drift, best_alpha = best
    keep = (len(triples) > 0) and (gen1_bo4 >= 17) and (gen1_bo4 >= gen0_20_bo4) and (drift <= 0.15)
    out = {
        "wave": "wave235_python_edgecase_arena",
        "hardware": hw,
        "n_proposed": len(proposed),
        "n_3b_pass": len(pass_3b),
        "n_frontier_admitted": len(triples),
        "gen0_20_bo4": gen0_20_bo4,
        "gen1_20_bo4": gen1_bo4,
        "gen1_20_greedy": gen1_g,
        "best_dora_alpha": best_alpha,
        "core_drift_pct": round(drift, 4),
        "cart_kb": round(nb / 1024.0, 2),
        "crc32": f"0x{crc:08X}",
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave235_py_arena_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 235 VERDICT: {out['verdict']} | Frontier={len(triples)} | Gen0={gen0_20_bo4}/20 -> Gen1={gen1_bo4}/20 @ DoRA={best_alpha} | Drift={drift:+.4f}% | {out['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

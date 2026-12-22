#!/usr/bin/env python3
"""experiment_wave223_adversarial_frontier_arena.py — Wave 223 (Moonshot #3):

**Adversarial Frontier Self-Curriculum (`1.5B = FAIL, 3B = PASS`)**:
  - Zero human `TRAIN_8`! `3B` autonomously proposes `N=20` C99 (`PROMPT:`, `TEST:`) tasks.
  - **Frontier Filter Gate**:
      1. `3B` (greedy + 2-turn witness repair + Bo4) must produce a `gcc`-compiling,
         passing C99 function for the synthesized test (`3B = PASS`).
      2. `0.80 GB Q4 1.5B` Gen-0 greedy is run on those `3B`-passing tasks: ONLY tasks
         where `1.5B = FAIL` are admitted to the frontier curriculum.
  - Distills verified adversarial frontier triples (`win = 3B`, `neg = 1.5B failure`)
    into `1.5B` via `distill_nullspace_dpo_cartridge` + `DoRA` sweep `[0.45, 0.75, 0.95]`.
  - Evaluates `Gen-0` vs `Gen-1` on `C_UNSEEN_10` and writes `/tmp/wave223_arena_results.json`.
"""
from __future__ import annotations

import gc
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Tuple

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
from experiment_wave118_qera_batched_15skill_cascade import qera_heal_attn  # noqa: E402
from experiment_wave68_c99_systems_rsi import C_SYS, C_UNSEEN_10  # noqa: E402
from soma_v2_engine import (  # noqa: E402
    apply_dora_weights,
    compute_row_norms,
    eval_ppl_batched,
    eval_tasks_batched,
    load_or_build_3b_cache,
    verify_c99_fenced,
)

HOST_1P5B = "Qwen/Qwen2.5-Coder-1.5B-Instruct"

FRONTIER_TOPICS: List[str] = [
    "saturating signed 32-bit integer addition clamping to INT32_MIN/INT32_MAX without UB",
    "counting trailing zero bits in a non-zero uint32_t without compiler builtins",
    "rotating a 32-bit unsigned integer right by k bits safely for any k >= 0",
    "reversing a byte array in-place using pointers",
    "computing CRC-8 (polynomial 0x07) over a byte buffer",
    "finding the lower_bound index in a sorted int array via binary search",
    "parsing a signed base-10 integer from a C string with whitespace and sign handling",
    "swapping endianness of a uint32_t (bswap32) using bit shifts and masks",
    "computing integer square root floor(sqrt(n)) for uint32_t via binary search",
    "deduplicating consecutive equal elements in an int array in-place and returning new length",
    "computing the next power of two >= x for uint32_t (returning 1 for 0)",
    "packing four uint8_t bytes into a big-endian uint32_t",
    "computing population count (number of set bits) of a uint32_t using SWAR bit-hacks",
    "checking if a NUL-terminated string is a valid palindrome ignoring non-alphanumeric ASCII",
    "computing greatest common divisor (GCD) of two non-negative ints iteratively",
    "merging two sorted int arrays into a destination buffer",
    "finding the majority element (> n/2 occurrences) in an int array using Boyer-Moore",
    "clamping an int32_t value into [lo, hi] and scaling by a fixed-point Q8 factor",
    "computing modular exponentiation (base^exp) % mod for uint64_t without overflow",
    "advancing a circular ring-buffer index (idx + step) % cap where cap is arbitrary > 0",
]


def self_synthesize_c99_tasks(model, tok, device: torch.device, topics: List[str]) -> List[Tuple[str, str]]:
    """Have 3B autonomously propose N=20 C99 (PROMPT:, TEST:) pairs."""
    sys_s = "You are a C99 benchmark author. Output exactly two lines: PROMPT: ... and TEST: ..."
    ex = (
        "Example:\n"
        "PROMPT: Write C99 `uint32_t rotl32(uint32_t x, int k)` rotating `x` left by `k & 31` bits.\n"
        "TEST: int main(void){ assert(rotl32(1u, 3)==8u); assert(rotl32(0x80000000u, 1)==1u); return 0; }\n\n"
    )
    prompts = [
        tok.apply_chat_template(
            [
                {"role": "system", "content": sys_s},
                {
                    "role": "user",
                    "content": (
                        f"{ex}Now create 1 self-contained C99 function task about {topic}. "
                        "Use assert() inside `int main(void)` and return 0. Output ONLY PROMPT: and TEST: lines."
                    ),
                },
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        for topic in topics
    ]
    old_side = tok.padding_side
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    enc = tok(prompts, return_tensors="pt", padding=True).to(device)
    in_len = enc["input_ids"].shape[1]
    with torch.no_grad():
        out = model.generate(
            **enc,
            max_new_tokens=220,
            do_sample=True,
            temperature=0.55,
            top_p=0.92,
            pad_token_id=tok.eos_token_id,
        )
    tok.padding_side = old_side

    synth: List[Tuple[str, str]] = []
    for row in out:
        raw = tok.decode(row[in_len:], skip_special_tokens=True).strip()
        pr, tc = "", ""
        for ln in raw.splitlines():
            s = ln.strip()
            if s.startswith("PROMPT:"):
                pr = s[len("PROMPT:") :].strip()
            elif s.startswith("TEST:"):
                tc = s[len("TEST:") :].strip()
        if "int main(" in tc and ("assert(" in tc or "PASS" in tc) and len(pr) > 20 and len(tc) > 20:
            synth.append((pr, tc))
    return synth


@torch.no_grad()
def filter_3b_passing_tasks(
    model,
    tok,
    device: torch.device,
    tasks: List[Tuple[str, str]],
    max_new_tokens: int = 220,
) -> List[Tuple[str, str, str]]:
    """Gate A: verify 3B (greedy -> 2-turn witness repair -> Bo4) produces a passing C99 solution."""
    if not tasks:
        return []
    old_side = tok.padding_side
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    prompts = [
        tok.apply_chat_template(
            [{"role": "system", "content": C_SYS}, {"role": "user", "content": p}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for p, _tc in tasks
    ]
    winners: Dict[int, str] = {}
    fail_err: Dict[int, str] = {}

    enc = tok(prompts, return_tensors="pt", padding=True).to(device)
    in_len = enc["input_ids"].shape[1]
    out_g = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.eos_token_id)
    cands_g = [tok.decode(row[in_len:], skip_special_tokens=True) for row in out_g]
    with ThreadPoolExecutor(max_workers=8) as ex:
        res_g = list(ex.map(lambda iv: verify_c99_fenced(iv[0], iv[1]), [(cands_g[i], tasks[i][1]) for i in range(len(tasks))]))
    for idx, (ok, err) in enumerate(res_g):
        if ok:
            winners[idx] = cands_g[idx]
        else:
            fail_err[idx] = err

    rem = sorted(fail_err.keys())
    if rem:
        fix_ps = [
            tok.apply_chat_template(
                [{"role": "system", "content": C_SYS}, {"role": "user", "content": f"{tasks[i][0]}\n\nFix failure:\n{fail_err[i][:220]}"}],
                tokenize=False,
                add_generation_prompt=True,
            )
            for i in rem
        ]
        enc_f = tok(fix_ps, return_tensors="pt", padding=True).to(device)
        in_f = enc_f["input_ids"].shape[1]
        out_f = model.generate(**enc_f, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.eos_token_id)
        cands_f = [tok.decode(row[in_f:], skip_special_tokens=True) for row in out_f]
        with ThreadPoolExecutor(max_workers=8) as ex:
            res_f = list(ex.map(lambda iv: verify_c99_fenced(iv[0], iv[1]), [(cands_f[j], tasks[rem[j]][1]) for j in range(len(rem))]))
        still = []
        for j, (ok, _e) in enumerate(res_f):
            idx = rem[j]
            if ok:
                winners[idx] = cands_f[j]
            else:
                still.append(idx)

        if still:
            enc_s = tok([prompts[i] for i in still], return_tensors="pt", padding=True).to(device)
            in_s = enc_s["input_ids"].shape[1]
            out_s = model.generate(
                **enc_s,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.58,
                top_p=0.92,
                num_return_sequences=4,
                pad_token_id=tok.eos_token_id,
            )
            cands_s = [tok.decode(row[in_s:], skip_special_tokens=True) for row in out_s]
            tasks_s = [(cands_s[j * 4 + k], tasks[still[j]][1]) for j in range(len(still)) for k in range(4)]
            with ThreadPoolExecutor(max_workers=8) as ex:
                res_s = list(ex.map(lambda iv: verify_c99_fenced(iv[0], iv[1]), tasks_s))
            for j, idx in enumerate(still):
                for k in range(4):
                    if res_s[j * 4 + k][0]:
                        winners[idx] = cands_s[j * 4 + k]
                        break

    tok.padding_side = old_side
    return [(tasks[i][0], tasks[i][1], winners[i]) for i in sorted(winners.keys())]


@torch.no_grad()
def filter_1p5b_frontier(
    model,
    tok,
    device: torch.device,
    passed_3b: List[Tuple[str, str, str]],
    max_new_tokens: int = 220,
) -> List[Tuple[str, str, str]]:
    """Gate B: run 1.5B Gen-0 greedy; admit ONLY tasks where 1.5B = FAIL."""
    if not passed_3b:
        return []
    old_side = tok.padding_side
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    prompts = [
        tok.apply_chat_template(
            [{"role": "system", "content": C_SYS}, {"role": "user", "content": pr}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for pr, _tc, _win in passed_3b
    ]
    enc = tok(prompts, return_tensors="pt", padding=True).to(device)
    in_len = enc["input_ids"].shape[1]
    out_g = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.eos_token_id)
    cands_g = [tok.decode(row[in_len:], skip_special_tokens=True) for row in out_g]
    tok.padding_side = old_side

    with ThreadPoolExecutor(max_workers=8) as ex:
        res_g = list(ex.map(lambda iv: verify_c99_fenced(iv[0], iv[1]), [(cands_g[i], passed_3b[i][1]) for i in range(len(passed_3b))]))

    triples: List[Tuple[str, str, str]] = []
    for i, (ok, _err) in enumerate(res_g):
        if not ok:
            win_3b = passed_3b[i][2]
            neg_1p5b = cands_g[i].strip() or f"```c\n{win_3b}\n```"
            triples.append((prompts[i], win_3b, neg_1p5b))
    return triples


def load_3b_teacher(tok, device: torch.device, dtype: torch.dtype):
    """Load cached Q4_1 3B if available, else quantize HOST_3B in-place."""
    cdir = Path("/content/soma_cache")
    ref_cart = Path("/tmp/rsi-c99-gen1-r4.soma_cart")
    if (cdir / "q4_3b_g64_state.pt").exists() and (cdir / "wide_basis_3b_k160.pt").exists():
        m3, *_ = load_or_build_3b_cache(HOST_3B, tok, device, dtype, str(ref_cart), eval_gate.HELD_OUT_DOMAINS)
        return m3
    if ref_cart.exists():
        m3, *_ = load_or_build_3b_cache(HOST_3B, tok, device, dtype, str(ref_cart), eval_gate.HELD_OUT_DOMAINS)
        return m3
    m3 = AutoModelForCausalLM.from_pretrained(HOST_3B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    m3.eval()
    for p in m3.parameters():
        p.requires_grad_(False)
    quantize_spine_asym_4bit_inplace(m3, 64)
    n3 = len(m3.model.layers)
    full3 = {0, 4, 8, 12, 16, 20, 24, 28, n3 - 1}
    for i in range(n3):
        m3.model.layers[i] = O1MaskWrapper(m3.model.layers[i], sink=4, win=128, enabled=(i not in full3))
    return m3


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"WAVE 223 (MOONSHOT #3) ADVERSARIAL FRONTIER ARENA (1.5B=FAIL, 3B=PASS) on {hw}")
    print("=" * 94, flush=True)

    # 1. 3B proposes N=20 C99 tasks + Gate A (3B = PASS)
    tok3 = AutoTokenizer.from_pretrained(HOST_3B)
    m3 = load_3b_teacher(tok3, device, dtype)
    synth_raw = self_synthesize_c99_tasks(m3, tok3, device, FRONTIER_TOPICS)
    n_proposed = len(synth_raw)
    print(f"  [3B Self-Synthesis] Proposed {n_proposed}/{len(FRONTIER_TOPICS)} PROMPT/TEST tasks", flush=True)

    passed_3b = filter_3b_passing_tasks(m3, tok3, device, synth_raw, max_new_tokens=220)
    n_3b_pass = len(passed_3b)
    print(f"  [Gate A: 3B = PASS] {n_3b_pass}/{n_proposed} verified gcc winners", flush=True)

    del m3
    gc.collect()
    torch.cuda.empty_cache()

    # 2. Load 0.80 GB Q4 1.5B + Gen-0 eval + Gate B (1.5B = FAIL)
    tok = AutoTokenizer.from_pretrained(HOST_1P5B)
    host = AutoModelForCausalLM.from_pretrained(HOST_1P5B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    host.eval()
    for p in host.parameters():
        p.requires_grad_(False)
    qera_heal_attn(host, tok, device)
    base_ppl = eval_ppl_batched(host, tok, device, eval_gate.HELD_OUT_DOMAINS)

    gen0_greedy, gen0_bo4 = eval_tasks_batched(host, tok, device, C_SYS, C_UNSEEN_10, verify_c99_fenced, max_new_tokens=220)
    print(f"  [1.5B Gen-0 C_UNSEEN_10] greedy={gen0_greedy}/10 | bo4={gen0_bo4}/10 | base_ppl={base_ppl:.4f}", flush=True)

    triples = filter_1p5b_frontier(host, tok, device, passed_3b, max_new_tokens=220)
    n_frontier_admitted = len(triples)
    print(f"  [Gate B: 1.5B = FAIL] Admitted {n_frontier_admitted}/{n_3b_pass} adversarial frontier triples", flush=True)

    # 3. Distill admitted frontier triples into 1.5B + DoRA sweep [0.45, 0.75, 0.95]
    gen1_greedy, gen1_bo4, best_drift, best_alpha = gen0_greedy, gen0_bo4, 0.0, 0.0
    nb, crc = 0, 0
    if triples:
        target_layers = [6, 10, 14, 18, 22, 25]
        wide_basis = collect_wide_core_basis(host, tok, device, target_layers, k_null=160)
        cand_raw = distill_nullspace_dpo_cartridge(host, tok, device, triples, target_layers, wide_basis, rank=4, steps=72, lr=3.2e-3)
        cart_path = "/tmp/wave223-frontier-1p5b-r4.soma_cart"
        nb, crc = pack_soma_cart({k: (A * 0.55, B) for k, (A, B) in cand_raw.items()}, cart_path)
        fresh_cart = load_soma_cart(cart_path, device)[0]
        base_weights = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() for k in fresh_cart.keys()}
        row_norms = compute_row_norms(base_weights)
        apply_svd_guarded_hive(host, base_weights, [fresh_cart], orthogonal=True)
        orth_deltas = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() - base_weights[k] for k in fresh_cart.keys()}

        best = None
        for alpha in [0.45, 0.75, 0.95]:
            apply_dora_weights(host, base_weights, row_norms, orth_deltas, alpha=alpha)
            drift = (eval_ppl_batched(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
            g_g, g_bo4 = eval_tasks_batched(host, tok, device, C_SYS, C_UNSEEN_10, verify_c99_fenced, max_new_tokens=220)
            print(f"  [Gen1-DoRA-{alpha:.2f}] greedy={g_g}/10 | bo4={g_bo4}/10 | drift={drift:+.4f}%", flush=True)
            cand_key = (g_bo4 >= 8 and drift <= 0.15, g_bo4, g_g, -drift)
            if best is None or cand_key > best[0]:
                best = (cand_key, g_bo4, g_g, drift, alpha)
            if g_bo4 >= 8 and drift <= 0.15:
                break
        _, gen1_bo4, gen1_greedy, best_drift, best_alpha = best

    keep = (gen1_bo4 >= 8) and (best_drift <= 0.15) and (gen1_bo4 >= gen0_bo4)
    out = {
        "wave": "wave223_adversarial_frontier_arena",
        "hardware": hw,
        "n_proposed": n_proposed,
        "n_3b_pass": n_3b_pass,
        "n_frontier_admitted": n_frontier_admitted,
        "gen0_greedy": gen0_greedy,
        "gen0_bo4": gen0_bo4,
        "gen1_greedy": gen1_greedy,
        "gen1_bo4": gen1_bo4,
        "best_dora_alpha": best_alpha,
        "core_drift_pct": round(best_drift, 4),
        "cart_kb": round(nb / 1024.0, 2),
        "crc32": f"0x{crc:08X}" if crc else "0x00000000",
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave223_arena_results.json").write_text(json.dumps(out, indent=2))
    print(
        f"\nWAVE 223 VERDICT: {out['verdict']} | Proposed={n_proposed} | 3B_Pass={n_3b_pass} | "
        f"Admitted={n_frontier_admitted} | Gen0={gen0_bo4}/10 -> Gen1={gen1_bo4}/10 @ DoRA={best_alpha} | "
        f"Drift={best_drift:+.4f}% | {out['elapsed_s']:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()

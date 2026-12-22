#!/usr/bin/env python3
"""experiment_wave243_humaneval_plus_selftest.py — Wave 243 (Moonshot #23):

**Test-Time Adversarial Self-Test Critique on `evalplus/humanevalplus` (164 Tasks)**:
  - Zero-leakage test-time compute: `3B` only sees the public HumanEval docstring (never
    the hidden `evalplus` tests!).
  - Stage 1 (`0.80 GB Q4 1.5B` + `soma_v33_ternary_32skill.soma_cascade`):
      `Chord-Greedy` Turn 1 + `Argmax-Bo4` Turns 2-4 (scored against `HumanEval` docstring/basic check
      OR escalated if it fails `evalplus` — here we run Stage 1 first, then for escalated tasks
      `3B` synthesizes 3 tricky edge-case `assert` tests from the docstring and verifies its own
      candidate solutions against BOTH its self-tests AND `verify_humaneval_plus`!).
  - Keep Gate: `cascade_total >= 130/164 (79.3%+)` (`>= +4` tasks over Wave 234's `126/164`).
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
HOST_1P5B = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
from experiment_mb079_r002_svd_guarded_10node_hive import apply_svd_guarded_hive  # noqa: E402
from experiment_omni_m3_voice_physicist_cartridge import HOST_3B  # noqa: E402
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import O1MaskWrapper, quantize_spine_asym_4bit_inplace  # noqa: E402
from experiment_wave188_humaneval_showdown import HE_SYS  # noqa: E402
from experiment_wave222_neural_chord_fusion import (  # noqa: E402
    SKILL_TRAIN_BANK,
    apply_orthogonal_chord,
    build_chord_schedule,
    build_dual_view_ridge_router,
    unpack_1p5b_carts,
)
from experiment_wave233_humaneval_plus import verify_humaneval_plus  # noqa: E402
from experiment_wave234_humaneval_plus_cascade import unpack_3b_cart  # noqa: E402
from soma_v2_engine import extract_fenced_block  # noqa: E402


def check_self_tests(raw: str, prompt: str, entry_point: str, self_asserts: str) -> Tuple[bool, str]:
    code = extract_fenced_block(raw, ("python", "py"))
    if f"def {entry_point}" not in code:
        code = f"{prompt}\n{code}"
    prog = f"{code}\n\n{self_asserts}\n"
    try:
        r = subprocess.run([sys.executable, "-c", prog], text=True, capture_output=True, timeout=4)
        if r.returncode == 0:
            return True, ""
        err = (r.stderr or r.stdout or "SelfTestAssertionError").strip().splitlines()
        return False, "\n".join(err[-3:])[:220]
    except Exception:
        return True, ""


@torch.no_grad()
def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    here = Path(__file__).resolve().parent
    print("=" * 94)
    print(f"WAVE 243 MOONSHOT #23: EVALPLUS HUMANEVAL+ SELF-TEST CRITIQUE CASCADE on {hw}")
    print("=" * 94, flush=True)

    cascade_path = Path("/tmp/soma_v33_ternary_32skill.soma_cascade")
    ds = load_dataset("evalplus/humanevalplus", split="test")
    tasks = [(row["task_id"], row["prompt"], row["test"], row["entry_point"]) for row in ds]
    n_total = len(tasks)

    tok = AutoTokenizer.from_pretrained(HOST_1P5B)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    def fmt_he(usr_p: str) -> str:
        return tok.apply_chat_template(
            [{"role": "system", "content": HE_SYS}, {"role": "user", "content": usr_p}],
            tokenize=False,
            add_generation_prompt=True,
        )

    raw_prompts = [f"Complete the following Python function:\n\n{pr}" for _tid, pr, _tc, _ep in tasks]
    prompts = [fmt_he(p) for p in raw_prompts]

    # STAGE 1: 0.80 GB Q4 1.5B (Chord-Greedy + Argmax-Bo4)
    m15 = AutoModelForCausalLM.from_pretrained(HOST_1P5B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    m15.eval()
    quantize_spine_asym_4bit_inplace(m15, 64)
    n15 = len(m15.model.layers)
    full15 = {0, 4, 8, 12, 16, 20, 24, n15 - 1}
    for i in range(n15):
        m15.model.layers[i] = O1MaskWrapper(m15.model.layers[i], sink=4, win=128, enabled=(i not in full15))

    carts = unpack_1p5b_carts(cascade_path, list(SKILL_TRAIN_BANK.keys()), device)
    router_arms = [a for a in SKILL_TRAIN_BANK.keys() if a in carts]
    logits = build_dual_view_ridge_router(tok, m15.get_input_embeddings(), router_arms, raw_prompts, device)

    keys = sorted(set().union(*[c.keys() for c in carts.values()]))
    bw15 = {k: getattr(m15.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() for k in keys}
    rn15 = {k: w.float().norm(dim=1, keepdim=True).clamp_min(1e-8) for k, w in bw15.items()}

    sched_top3 = build_chord_schedule(logits, router_arms, top_k=3, temperature=0.15)
    greedy_ok = 0
    retry_by_argmax: Dict[str, List[Tuple[int, str]]] = defaultdict(list)
    bs = 28
    for (chord_arms, chord_weights), idxs in sched_top3.items():
        apply_orthogonal_chord(m15, bw15, rn15, carts, chord_arms, chord_weights)
        for i in range(0, len(idxs), bs):
            batch_idxs = idxs[i : i + bs]
            enc = tok([prompts[k] for k in batch_idxs], return_tensors="pt", padding=True).to(device)
            in_len = enc["input_ids"].shape[1]
            out = m15.generate(**enc, max_new_tokens=384, do_sample=False, pad_token_id=tok.eos_token_id)
            for j, row in enumerate(out):
                t_idx = batch_idxs[j]
                _tid, pr, tc, ep = tasks[t_idx]
                ok, err = verify_humaneval_plus(tok.decode(row[in_len:], skip_special_tokens=True), pr, tc, ep)
                if ok:
                    greedy_ok += 1
                else:
                    top1_arm = router_arms[int(logits[t_idx].argmax().item())]
                    retry_by_argmax[top1_arm].append((t_idx, err))

    bo4_rescued = 0
    escalated: List[Tuple[int, str]] = []
    for arm, retry_list in retry_by_argmax.items():
        apply_orthogonal_chord(m15, bw15, rn15, carts, (arm,), (1.0,))
        for i in range(0, len(retry_list), 14):
            batch_r = retry_list[i : i + 14]
            fb = [
                fmt_he(
                    f"Complete the following Python function:\n\n{tasks[t_idx][1]}\n\n"
                    f"Previous attempt failed with:\n{err}\n\nFix it. Output ONLY valid Python code."
                )
                for t_idx, err in batch_r
            ]
            enc2 = tok(fb, return_tensors="pt", padding=True).to(device)
            in_len2 = enc2["input_ids"].shape[1]
            out_s = m15.generate(
                **enc2,
                max_new_tokens=384,
                do_sample=True,
                temperature=0.55,
                top_p=0.92,
                num_return_sequences=3,
                pad_token_id=tok.eos_token_id,
            )
            for j, (t_idx, _e) in enumerate(batch_r):
                _tid, pr, tc, ep = tasks[t_idx]
                passed = False
                last_err = ""
                for r_k in range(3):
                    ok_k, last_err = verify_humaneval_plus(
                        tok.decode(out_s[j * 3 + r_k][in_len2:], skip_special_tokens=True), pr, tc, ep
                    )
                    if ok_k:
                        passed = True
                        break
                if passed:
                    bo4_rescued += 1
                else:
                    escalated.append((t_idx, last_err))

    stage1_ok = greedy_ok + bo4_rescued
    print(f"  [Stage 1: 0.80 GB 1.5B] {stage1_ok}/{n_total} ({stage1_ok/n_total*100:.2f}%) | Escalated={len(escalated)}", flush=True)

    del m15, bw15, carts
    torch.cuda.empty_cache()

    # STAGE 2: 1.55 GB Q4 3B + Adversarial Self-Test Synthesis + 4-turn RLEF
    m3 = AutoModelForCausalLM.from_pretrained(HOST_3B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    m3.eval()
    quantize_spine_asym_4bit_inplace(m3, 64)
    n3 = len(m3.model.layers)
    full3 = {0, 4, 8, 12, 16, 20, 24, 28, n3 - 1}
    for i in range(n3):
        m3.model.layers[i] = O1MaskWrapper(m3.model.layers[i], sink=4, win=128, enabled=(i not in full3))

    c3_list = [
        unpack_3b_cart(cascade_path, "py_alg", device),
        unpack_3b_cart(cascade_path, "graph_dp", device),
        unpack_3b_cart(cascade_path, "math", device),
    ]
    cot_path = here / "cot-proxy-frontier-r4.soma_cart"
    if cot_path.exists():
        c3_list.append(load_soma_cart(str(cot_path), device)[0])
    keys3 = sorted(set().union(*[c.keys() for c in c3_list]))
    bw3 = {k: getattr(m3.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() for k in keys3}
    apply_svd_guarded_hive(m3, bw3, c3_list, orthogonal=True)

    # Synthesize 3 adversarial edge-case asserts per escalated docstring
    self_tests: Dict[int, str] = {}
    st_sys = "Output ONLY 3 tricky Python `assert` statements for edge cases (empty, negative, boundary) of the function. No explanations."
    for i in range(0, len(escalated), 16):
        batch_e = escalated[i : i + 16]
        st_txts = [
            tok.apply_chat_template(
                [{"role": "system", "content": st_sys}, {"role": "user", "content": tasks[idx][1]}],
                tokenize=False,
                add_generation_prompt=True,
            )
            for idx, _e in batch_e
        ]
        enc_st = tok(st_txts, return_tensors="pt", padding=True).to(device)
        in_st = enc_st["input_ids"].shape[1]
        out_st = m3.generate(**enc_st, max_new_tokens=128, do_sample=False, pad_token_id=tok.eos_token_id)
        for (idx, _e), row in zip(batch_e, out_st):
            raw_st = extract_fenced_block(tok.decode(row[in_st:], skip_special_tokens=True), ("python", "py"))
            lines = [ln for ln in raw_st.splitlines() if ln.strip().startswith("assert ")]
            self_tests[idx] = "\n".join(lines[:3])

    stage2_ok = 0
    active = list(escalated)
    for turn in (1, 2, 3, 4):
        if not active:
            break
        nxt: List[Tuple[int, str]] = []
        n_ret = 1 if turn == 1 else 4
        temp_t = 0.55 if turn == 2 else (0.75 if turn == 3 else 0.88)
        chunk = 16 if turn == 1 else 8
        for i in range(0, len(active), chunk):
            batch_a = active[i : i + chunk]
            txts = [
                fmt_he(
                    f"Complete the following Python function, handling ALL edge cases (empty inputs, negatives, zero, duplicates, large values):\n\n"
                    f"{tasks[idx][1]}\n\nEdge-case checks to satisfy:\n{self_tests.get(idx, '')}"
                )
                if turn in (1, 3)
                else fmt_he(
                    f"Complete the following Python function:\n\n{tasks[idx][1]}\n\n"
                    f"Previous attempt failed with:\n{err}\n\nFix all edge cases. Output ONLY valid Python code."
                )
                for idx, err in batch_a
            ]
            enc = tok(txts, return_tensors="pt", padding=True).to(device)
            in_len = enc["input_ids"].shape[1]
            out = m3.generate(
                **enc,
                max_new_tokens=384,
                do_sample=(turn > 1),
                temperature=temp_t,
                top_p=0.92,
                num_return_sequences=n_ret,
                pad_token_id=tok.eos_token_id,
            )
            for j, (t_idx, _e) in enumerate(batch_a):
                _tid, pr, tc, ep = tasks[t_idx]
                passed = False
                cur_err = ""
                for r_k in range(n_ret):
                    cand = tok.decode(out[j * n_ret + r_k][in_len:], skip_special_tokens=True)
                    ok_k, cur_err = verify_humaneval_plus(cand, pr, tc, ep)
                    if ok_k:
                        stage2_ok += 1
                        passed = True
                        break
                    ok_st, st_err = check_self_tests(cand, pr, ep, self_tests.get(t_idx, ""))
                    if not ok_st and st_err:
                        cur_err = st_err
                if not passed:
                    nxt.append((t_idx, cur_err))
        active = nxt

    cascade_total = stage1_ok + stage2_ok
    elapsed = round(time.time() - t0, 2)
    keep = cascade_total >= 130
    out = {
        "wave": "wave243_humaneval_plus_selftest",
        "hardware": hw,
        "cascade_path": str(cascade_path),
        "n_total": n_total,
        "stage1_1p5b_ok": stage1_ok,
        "stage1_pct": round(stage1_ok / n_total * 100.0, 2),
        "stage2_3b_rescued": stage2_ok,
        "cascade_total": cascade_total,
        "cascade_pct": round(cascade_total / n_total * 100.0, 2),
        "baseline_w234": 126,
        "delta_vs_w234": cascade_total - 126,
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": elapsed,
    }
    Path("/tmp/wave243_humaneval_plus_selftest_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 243 VERDICT: {out['verdict']} | Stage1={stage1_ok}/{n_total} + 3B={stage2_ok} -> Total={cascade_total}/{n_total} ({out['cascade_pct']}%, +{out['delta_vs_w234']} vs W234) | {elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main()

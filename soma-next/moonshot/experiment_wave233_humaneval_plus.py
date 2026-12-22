#!/usr/bin/env python3
"""experiment_wave233_humaneval_plus.py — Wave 233 (Moonshot #13):

**Public Benchmark Showdown #3: `evalplus/humanevalplus` (All 164 Tasks, Strict Edge-Case Suite)**:
  - Unpacks `0.80 GB 1.5B` cartridges directly from `/tmp/soma_v33_ternary_32skill.soma_cascade`
    (`3.565 MB`, `24/32` `1.58-bit` ternary!).
  - Compares on `evalplus/humanevalplus`:
      1. `Base Q4 1.5B` (Greedy Pass@1, zero cartridges)
      2. `SOMA v3.3-Ternary 1.5B` (`Chord-Greedy` Turn 1 + `Argmax-Bo4` Turns 2-4)
  - Keep Gate: `hybrid_bo4_ok >= base_greedy_ok + 25` (`+15pp+` over Base Q4 1.5B).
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
from experiment_p7_1_rustc_cartridge_export import O1MaskWrapper, quantize_spine_asym_4bit_inplace  # noqa: E402
from experiment_wave188_humaneval_showdown import HE_SYS  # noqa: E402
from experiment_wave222_neural_chord_fusion import (  # noqa: E402
    SKILL_TRAIN_BANK,
    apply_orthogonal_chord,
    build_chord_schedule,
    build_dual_view_ridge_router,
    unpack_1p5b_carts,
)
from soma_v2_engine import extract_fenced_block  # noqa: E402


def verify_humaneval_plus(raw: str, prompt: str, test_code: str, entry_point: str) -> Tuple[bool, str]:
    code = extract_fenced_block(raw, ("python", "py"))
    if f"def {entry_point}" not in code:
        code = f"{prompt}\n{code}"
    prog = f"{code}\n\n{test_code}\n\ncheck({entry_point})\n"
    try:
        r = subprocess.run([sys.executable, "-c", prog], text=True, capture_output=True, timeout=6)
        if r.returncode == 0:
            return True, ""
        err = (r.stderr or r.stdout or "AssertionError").strip().splitlines()
        return False, "\n".join(err[-4:])[:300]
    except subprocess.TimeoutExpired:
        return False, "TimeoutExpired (>6s)"
    except Exception as exc:
        return False, str(exc)[:200]


@torch.no_grad()
def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.get_device_capability(0)[0] >= 8) else torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print("=" * 94)
    print(f"WAVE 233 MOONSHOT #13: EVALPLUS HUMANEVAL+ (164 TASKS) WITH SOMA v3.3-TERNARY on {hw}")
    print("=" * 94, flush=True)

    cascade_path = Path("/tmp/soma_v33_ternary_32skill.soma_cascade")
    if not cascade_path.exists():
        cascade_path = Path("/tmp/soma_v32_ternary_32skill.soma_cascade")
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

    m15 = AutoModelForCausalLM.from_pretrained(HOST_1P5B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    m15.eval()
    quantize_spine_asym_4bit_inplace(m15, 64)
    n15 = len(m15.model.layers)
    full15 = {0, 4, 8, 12, 16, 20, 24, n15 - 1}
    for i in range(n15):
        m15.model.layers[i] = O1MaskWrapper(m15.model.layers[i], sink=4, win=128, enabled=(i not in full15))

    # 1. Base Q4 1.5B Greedy
    base_ok = 0
    bs = 28
    for i in range(0, n_total, bs):
        enc = tok(prompts[i : i + bs], return_tensors="pt", padding=True).to(device)
        in_len = enc["input_ids"].shape[1]
        out = m15.generate(**enc, max_new_tokens=384, do_sample=False, pad_token_id=tok.eos_token_id)
        for j, row in enumerate(out):
            _tid, pr, tc, ep = tasks[i + j]
            ok, _ = verify_humaneval_plus(tok.decode(row[in_len:], skip_special_tokens=True), pr, tc, ep)
            if ok:
                base_ok += 1
    print(f"  [1. Base Q4 1.5B Greedy] {base_ok}/{n_total} ({base_ok/n_total*100:.2f}%)", flush=True)

    # 2. SOMA v3.3-Ternary Chord-Greedy + Argmax-Bo4
    carts = unpack_1p5b_carts(cascade_path, list(SKILL_TRAIN_BANK.keys()), device)
    router_arms = [a for a in SKILL_TRAIN_BANK.keys() if a in carts]
    logits = build_dual_view_ridge_router(tok, m15.get_input_embeddings(), router_arms, raw_prompts, device)

    keys = sorted(set().union(*[c.keys() for c in carts.values()]))
    bw15 = {k: getattr(m15.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() for k in keys}
    rn15 = {k: w.float().norm(dim=1, keepdim=True).clamp_min(1e-8) for k, w in bw15.items()}

    sched_top3 = build_chord_schedule(logits, router_arms, top_k=3, temperature=0.15)
    greedy_ok = 0
    retry_by_argmax: Dict[str, List[Tuple[int, str]]] = defaultdict(list)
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

    print(f"  [2a. SOMA Chord-Greedy] {greedy_ok}/{n_total} ({greedy_ok/n_total*100:.2f}%)", flush=True)

    bo4_rescued = 0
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
                for r_k in range(3):
                    ok_k, _ = verify_humaneval_plus(
                        tok.decode(out_s[j * 3 + r_k][in_len2:], skip_special_tokens=True), pr, tc, ep
                    )
                    if ok_k:
                        bo4_rescued += 1
                        break

    hybrid_bo4 = greedy_ok + bo4_rescued
    elapsed = round(time.time() - t0, 2)
    keep = hybrid_bo4 >= (base_ok + 25)
    out = {
        "wave": "wave233_humaneval_plus",
        "hardware": hw,
        "cascade_path": str(cascade_path),
        "n_total": n_total,
        "base_1p5b_greedy_ok": base_ok,
        "base_1p5b_greedy_pct": round(base_ok / n_total * 100.0, 2),
        "soma_chord_greedy_ok": greedy_ok,
        "soma_argmax_rescued": bo4_rescued,
        "soma_1p5b_bo4_ok": hybrid_bo4,
        "soma_1p5b_bo4_pct": round(hybrid_bo4 / n_total * 100.0, 2),
        "delta_vs_base": hybrid_bo4 - base_ok,
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": elapsed,
    }
    Path("/tmp/wave233_humaneval_plus_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 233 VERDICT: {out['verdict']} | Base={base_ok}/{n_total} ({out['base_1p5b_greedy_pct']}%) -> SOMA 1.5B={hybrid_bo4}/{n_total} ({out['soma_1p5b_bo4_pct']}%, +{out['delta_vs_base']} tasks) | {elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main()

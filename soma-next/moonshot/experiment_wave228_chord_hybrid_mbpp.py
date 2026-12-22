#!/usr/bin/env python3
"""experiment_wave228_chord_hybrid_mbpp.py — Wave 228 (Moonshot #8):

**Chord-Greedy (`chord_top3`) + Argmax-Bo4 Hybrid on `MBPP-sanitized` (257 Test Tasks)**:
  - Tests whether our Wave 226 `HumanEval` breakthrough (`128/164 = 78.05%` on `0.80 GB 1.5B`)
    transfers to a second independent public benchmark (`google-research-datasets/mbpp` `sanitized`).
  - Baseline (`Wave 193` SOMA v2.5 `1.5B` Bo4): `171/257 (66.54%)`.
  - Keep Gate: `hybrid_bo4_ok >= 175/257` (`+4` tasks over Wave 193 `1.5B` Bo4).
"""
from __future__ import annotations

import json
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
from experiment_wave193_mbpp_showdown import MBPP_SYS, verify_mbpp  # noqa: E402
from experiment_wave222_neural_chord_fusion import (  # noqa: E402
    SKILL_TRAIN_BANK,
    apply_orthogonal_chord,
    build_chord_schedule,
    build_dual_view_ridge_router,
    resolve_cascade_path,
    unpack_1p5b_carts,
)


@torch.no_grad()
def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.get_device_capability(0)[0] >= 8) else torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print("=" * 94)
    print(f"WAVE 228 MOONSHOT #8: CHORD-GREEDY + ARGMAX-BO4 ON MBPP-SANITIZED (257) on {hw}")
    print("=" * 94, flush=True)

    cascade_path = resolve_cascade_path(None)
    ds = load_dataset("google-research-datasets/mbpp", "sanitized", split="test")
    tasks = [(row["task_id"], row["prompt"], list(row["test_imports"]), list(row["test_list"])) for row in ds]
    n_total = len(tasks)

    tok = AutoTokenizer.from_pretrained(HOST_1P5B)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    def fmt(usr_p: str) -> str:
        return tok.apply_chat_template(
            [{"role": "system", "content": MBPP_SYS}, {"role": "user", "content": usr_p}],
            tokenize=False,
            add_generation_prompt=True,
        )

    raw_prompts = [f"{pr}\nYour code should pass this test:\n{tl[0]}" for _tid, pr, _ti, tl in tasks]
    prompts = [fmt(p) for p in raw_prompts]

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
    print(f"  [Phase 1: chord_top3 Greedy] {len(sched_top3)} chord groups", flush=True)

    greedy_ok = 0
    retry_by_argmax: Dict[str, List[Tuple[int, str]]] = defaultdict(list)
    bs = 32
    for (chord_arms, chord_weights), idxs in sched_top3.items():
        apply_orthogonal_chord(m15, bw15, rn15, carts, chord_arms, chord_weights)
        for i in range(0, len(idxs), bs):
            batch_idxs = idxs[i : i + bs]
            enc = tok([prompts[k] for k in batch_idxs], return_tensors="pt", padding=True).to(device)
            in_len = enc["input_ids"].shape[1]
            out = m15.generate(**enc, max_new_tokens=256, do_sample=False, pad_token_id=tok.eos_token_id)
            for j, row in enumerate(out):
                t_idx = batch_idxs[j]
                _tid, _pr, ti, tl = tasks[t_idx]
                ok, err = verify_mbpp(tok.decode(row[in_len:], skip_special_tokens=True), ti, tl)
                if ok:
                    greedy_ok += 1
                else:
                    top1_arm = router_arms[int(logits[t_idx].argmax().item())]
                    retry_by_argmax[top1_arm].append((t_idx, err))

    print(f"  [Phase 1 Result] chord_top3 Greedy={greedy_ok}/{n_total} ({greedy_ok/n_total*100:.2f}%)", flush=True)

    bo4_rescued = 0
    for arm, retry_list in retry_by_argmax.items():
        apply_orthogonal_chord(m15, bw15, rn15, carts, (arm,), (1.0,))
        for i in range(0, len(retry_list), 16):
            batch_r = retry_list[i : i + 16]
            fb = [
                fmt(
                    f"{raw_prompts[t_idx]}\n\nPrevious attempt failed with:\n{err}\n\n"
                    f"Fix it. Output ONLY valid Python code."
                )
                for t_idx, err in batch_r
            ]
            enc2 = tok(fb, return_tensors="pt", padding=True).to(device)
            in_len2 = enc2["input_ids"].shape[1]
            out_s = m15.generate(
                **enc2,
                max_new_tokens=256,
                do_sample=True,
                temperature=0.55,
                top_p=0.92,
                num_return_sequences=3,
                pad_token_id=tok.eos_token_id,
            )
            for j, (t_idx, _e) in enumerate(batch_r):
                _tid, _pr, ti, tl = tasks[t_idx]
                for r_k in range(3):
                    ok_k, _ = verify_mbpp(
                        tok.decode(out_s[j * 3 + r_k][in_len2:], skip_special_tokens=True), ti, tl
                    )
                    if ok_k:
                        bo4_rescued += 1
                        break

    hybrid_bo4 = greedy_ok + bo4_rescued
    elapsed = round(time.time() - t0, 2)
    keep = hybrid_bo4 >= 175
    out = {
        "wave": "wave228_chord_hybrid_mbpp",
        "hardware": hw,
        "cascade_path": str(cascade_path),
        "n_total": n_total,
        "chord_top3_greedy_ok": greedy_ok,
        "argmax_retry_rescued": bo4_rescued,
        "hybrid_bo4_ok": hybrid_bo4,
        "hybrid_bo4_pct": round(hybrid_bo4 / n_total * 100.0, 2),
        "baseline_w193_1p5b_bo4_ok": 171,
        "delta_vs_w193": hybrid_bo4 - 171,
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": elapsed,
    }
    Path("/tmp/wave228_mbpp_hybrid_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 228 VERDICT: {out['verdict']} | Greedy={greedy_ok}/{n_total} -> Hybrid Bo4={hybrid_bo4}/{n_total} ({out['hybrid_bo4_pct']}%) | delta={out['delta_vs_w193']:+d} | {elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main()

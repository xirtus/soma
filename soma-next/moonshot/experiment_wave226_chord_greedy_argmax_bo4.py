#!/usr/bin/env python3
"""experiment_wave226_chord_greedy_argmax_bo4.py — Moonshot #6 (Wave 226):

Hybrid **Chord-Greedy + Argmax-Bo4** on `0.80 GB Q4 1.5B` over `openai/openai_humaneval` (164 tasks):
  - Wave 222 revealed that `chord_top3` beats `argmax` on Turn-1 Greedy (`86/164` vs `82/164`),
    while `argmax` wins Bo4 sampling diversity (`124/164` vs `122/164`).
  - Hybrid protocol:
    1. Turn 1 (Greedy): apply `chord_top3` (mode-sharpening orthogonal chord).
    2. Turns 2-4 (3 sampled feedback retries): switch failed tasks to `argmax` Top-1 arm.
  - Keep Gate: `hybrid_bo4_ok >= 125/164` (`> argmax 124/164` baseline).
"""
from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

from datasets import load_dataset
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
HOST_1P5B = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
from experiment_p7_1_rustc_cartridge_export import O1MaskWrapper, quantize_spine_asym_4bit_inplace  # noqa: E402
from experiment_wave188_humaneval_showdown import HE_SYS, verify_humaneval  # noqa: E402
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
    print(f"WAVE 226 MOONSHOT #6: CHORD-GREEDY + ARGMAX-BO4 HYBRID on {hw}")
    print("=" * 94, flush=True)

    cascade_path = resolve_cascade_path(None)
    ds = load_dataset("openai/openai_humaneval", split="test")
    tasks = [(row["task_id"], row["prompt"], row["test"], row["entry_point"]) for row in ds]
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
                ok, err = verify_humaneval(tok.decode(row[in_len:], skip_special_tokens=True), pr, tc, ep)
                if ok:
                    greedy_ok += 1
                else:
                    top1_arm = router_arms[int(logits[t_idx].argmax().item())]
                    retry_by_argmax[top1_arm].append((t_idx, err))

    print(f"  [Phase 1 Result] chord_top3 Greedy={greedy_ok}/{len(tasks)} ({greedy_ok/len(tasks)*100:.2f}%)", flush=True)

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
                    ok_k, _ = verify_humaneval(
                        tok.decode(out_s[j * 3 + r_k][in_len2:], skip_special_tokens=True), pr, tc, ep
                    )
                    if ok_k:
                        bo4_rescued += 1
                        break

    hybrid_bo4 = greedy_ok + bo4_rescued
    elapsed = round(time.time() - t0, 2)
    keep = hybrid_bo4 >= 125
    out = {
        "wave": "wave226_chord_greedy_argmax_bo4",
        "hardware": hw,
        "cascade_path": str(cascade_path),
        "n_total": len(tasks),
        "chord_top3_greedy_ok": greedy_ok,
        "argmax_retry_rescued": bo4_rescued,
        "hybrid_bo4_ok": hybrid_bo4,
        "hybrid_bo4_pct": round(hybrid_bo4 / len(tasks) * 100.0, 2),
        "baseline_argmax_bo4_ok": 124,
        "delta_vs_argmax": hybrid_bo4 - 124,
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": elapsed,
    }
    Path("/tmp/wave226_hybrid_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 226 VERDICT: {out['verdict']} | Greedy={greedy_ok}/164 -> Hybrid Bo4={hybrid_bo4}/164 ({out['hybrid_bo4_pct']}%) | delta={out['delta_vs_argmax']:+d} | {elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main()

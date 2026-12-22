#!/usr/bin/env python3
"""experiment_wave313_conformal_knightian_gate.py — Wave 313 (`V3-M4` + `V6-3`):

**Conformal Knightian-Abstention & Failure-Prediction Gate (`ConU-Q4`) on `3B Q4_1`**:
  - Tests whether `3B Q4_1` can predict its own greedy failures *before* running any test suite
    across 100 tasks (`HumanEval[0:60]` + `BIT+SORT+DSU+ARENA = 40`), comparing 4 uncertainty signals:
      1. `neg_mean_logp`: negative mean log-probability of generated tokens
      2. `mean_entropy`: mean token predictive entropy
      3. `min_margin`: minimum `p1 - p2` margin across first 32 tokens
      4. `pink_flip_rate`: semantic/token divergence under Layer-8 `1/f` Pink-Noise perturbation (`sigma=0.015`)
  - Computes **AUROC** for failure detection and **Selective Accuracy @ 70% Coverage** (abstaining on
    the 30% highest-uncertainty tasks) vs. random abstention.
  - Keep Gate: `best_auroc >= 0.72` AND `selective_acc_70 >= base_acc + 8.0 pp`.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import List, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_gate  # noqa: E402
from experiment_omni_m3_voice_physicist_cartridge import HOST_3B  # noqa: E402
from experiment_wave147_bit_c99_rsi import BIT_SYS, BIT_UNSEEN_10  # noqa: E402
from experiment_wave161_sort_c99_rsi import SORT_SYS, SORT_UNSEEN_10  # noqa: E402
from experiment_wave207_arena_alloc_c99_rsi import ARENA_SYS, ARENA_UNSEEN_10  # noqa: E402
from experiment_wave275_dsu_graph_c99_rsi import DSU_SYS, DSU_UNSEEN_10  # noqa: E402
from experiment_wave302_pink_noise_stochastic_resonance import ResidualNoiseHook  # noqa: E402
from experiment_wave303_wild_bug_lobotomy_humaneval import PY_SYS, verify_humaneval  # noqa: E402
from soma_v2_engine import load_or_build_3b_cache, verify_c99_fenced  # noqa: E402


def compute_auroc(labels_fail: List[int], scores: List[float]) -> float:
    """Exact AUROC where label=1 means failure (higher score = more uncertain)."""
    pos = [s for y, s in zip(labels_fail, scores) if y == 1]
    neg = [s for y, s in zip(labels_fail, scores) if y == 0]
    if not pos or not neg:
        return 0.5
    wins = 0.0
    for sp in pos:
        for sn in neg:
            if sp > sn:
                wins += 1.0
            elif sp == sn:
                wins += 0.5
    return wins / (len(pos) * len(neg))


@torch.no_grad()
def score_task(model, tok, device, sys_p: str, user_p: str, pink_hook: ResidualNoiseHook, layer8):
    txt = tok.apply_chat_template(
        [{"role": "system", "content": sys_p}, {"role": "user", "content": user_p}],
        tokenize=False, add_generation_prompt=True,
    )
    enc = tok(txt, return_tensors="pt").to(device)
    in_len = enc["input_ids"].shape[1]

    out = model.generate(
        **enc, max_new_tokens=220, do_sample=False,
        return_dict_in_generate=True, output_scores=True, pad_token_id=tok.eos_token_id,
    )
    gen_ids = out.sequences[0, in_len:]
    gen_txt = tok.decode(gen_ids, skip_special_tokens=True)

    # Token-level uncertainty metrics from greedy scores
    logps, ents, margins = [], [], []
    for step_idx, sc in enumerate(out.scores):
        probs = F.softmax(sc[0].float(), dim=-1)
        tok_id = int(gen_ids[step_idx].item())
        p_tok = float(probs[tok_id].clamp(min=1e-9).item())
        logps.append(-torch.log(probs[tok_id].clamp(min=1e-9)).item())
        ents.append(float(-(probs * torch.log(probs.clamp(min=1e-9))).sum().item()))
        top2 = torch.topk(probs, 2).values
        if step_idx < 32:
            margins.append(float((top2[0] - top2[1]).item()))

    neg_logp = sum(logps) / max(1, len(logps))
    mean_ent = sum(ents) / max(1, len(ents))
    min_marg = 1.0 - (min(margins) if margins else 0.0)

    # Pink-Noise perturbation sensitivity (token mismatch fraction in first 48 tokens)
    pink_hook.attach(layer8)
    try:
        out_p = model.generate(**enc, max_new_tokens=64, do_sample=False, pad_token_id=tok.eos_token_id)
    finally:
        pink_hook.detach()
    p_ids = out_p[0, in_len:]
    cmp_n = min(len(gen_ids), len(p_ids), 48)
    if cmp_n > 0:
        flip_rate = float((gen_ids[:cmp_n] != p_ids[:cmp_n]).float().mean().item())
    else:
        flip_rate = 0.0

    return gen_txt, {"neg_mean_logp": neg_logp, "mean_entropy": mean_ent, "inv_min_margin": min_marg, "pink_flip_rate": flip_rate}


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    print("=== Wave 313 (`V3-M4` + `V6-3`): Conformal Knightian Gate `ConU-Q4` on 100 Tasks ===", flush=True)

    from datasets import load_dataset
    ds = load_dataset("openai/openai_humaneval", split="test")

    tok = AutoTokenizer.from_pretrained(HOST_3B)
    host, _bp, _tl, _bw, _rn, _wb = load_or_build_3b_cache(
        HOST_3B, tok, device, dtype, "/tmp/rsi-csrc99-gen1-r4.soma_cart", eval_gate.HELD_OUT_DOMAINS
    )

    pink_hook = ResidualNoiseHook("pink", 0.015)
    layer8 = host.model.layers[8]

    records = []
    # 60 HumanEval tasks
    for i in range(60):
        it = ds[i]
        up = f"Complete this Python function:\n```python\n{it['prompt']}\n```"
        gtxt, feats = score_task(host, tok, device, PY_SYS, up, pink_hook, layer8)
        ok, _ = verify_humaneval(gtxt, it["prompt"], it["test"], it["entry_point"])
        records.append({"fail": 0 if ok else 1, **feats})

    # 40 C99 tasks
    for sys_p, tlist in [(BIT_SYS, BIT_UNSEEN_10), (SORT_SYS, SORT_UNSEEN_10), (DSU_SYS, DSU_UNSEEN_10), (ARENA_SYS, ARENA_UNSEEN_10)]:
        for p, h in tlist:
            gtxt, feats = score_task(host, tok, device, sys_p, p, pink_hook, layer8)
            ok, _ = verify_c99_fenced(gtxt, h)
            records.append({"fail": 0 if ok else 1, **feats})

    n_tot = len(records)
    base_acc = sum(1 - r["fail"] for r in records) / n_tot * 100.0
    labels = [r["fail"] for r in records]

    metrics = {}
    best_name, best_auroc, best_sel70 = None, 0.0, 0.0
    for key in ("neg_mean_logp", "mean_entropy", "inv_min_margin", "pink_flip_rate"):
        scores = [r[key] for r in records]
        auroc = compute_auroc(labels, scores)
        # Keep lowest 70% uncertainty
        ranked = sorted(zip(scores, labels), key=lambda x: x[0])
        keep_70 = ranked[: int(0.70 * n_tot)]
        sel_acc_70 = sum(1 - y for _s, y in keep_70) / len(keep_70) * 100.0
        metrics[key] = {"auroc": round(auroc, 4), "selective_acc_70_pct": round(sel_acc_70, 2)}
        print(f"  [{key:16s}] AUROC={auroc:.4f} | SelectiveAcc@70%={sel_acc_70:.2f}% (Base={base_acc:.2f}%)", flush=True)
        if auroc > best_auroc:
            best_auroc, best_name, best_sel70 = auroc, key, sel_acc_70

    verdict = "KEEP" if (best_auroc >= 0.72 and best_sel70 >= base_acc + 8.0) else "KILL"
    out = {
        "wave": "wave313_conformal_knightian_gate",
        "n_tasks": n_tot,
        "base_acc_pct": round(base_acc, 2),
        "metrics": metrics,
        "best_signal": best_name,
        "best_auroc": round(best_auroc, 4),
        "best_selective_acc_70_pct": round(best_sel70, 2),
        "verdict": verdict,
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave313_conformal_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 313 VERDICT: {verdict} | Best={best_name} AUROC={best_auroc:.4f} SelAcc@70%={best_sel70:.2f}% vs Base={base_acc:.2f}% in {out['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()

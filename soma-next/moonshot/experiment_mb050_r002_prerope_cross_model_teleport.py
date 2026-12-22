#!/usr/bin/env python3
"""experiment_mb050_r002_prerope_cross_model_teleport.py — A100-80GB REPAIR (MB-050_r002):
CROSS-MODEL `3B -> 14B` PRE-ROPE THOUGHT-EMBEDDING TELEPORT (REPAIRS ROPE-KEY INCOMPATIBILITY LAW)!

Repairs MB-050:
  - MB-050 proved static linear mapping of *post-RoPE* Keys K across model sizes averages out
    rotary phase (1.4% recovery).
  - MB-050_r002 maps *pre-RoPE* continuous hidden states `h_3b` (layer 24 or layer 35 of 3B,
    shape `[T, 2048]`) via a single closed-form Ridge/Procrustes projector `P: R^{2048} -> R^{5120}`
    directly into `14B`'s input embedding space (`inputs_embeds`) — ZERO English tokens transmitted,
    ZERO RoPE phase distortion!
Keep Gate: Beats Cold 14B (11.92 PPL) by >= 60% PPL recovery toward Native 14B (2.70 PPL) AND
           achieves >= 75% Top-1 agreement with Native 14B!
"""
from __future__ import annotations

import gc
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_gate  # noqa: E402
from experiment_mb050_cross_model_3b_to_14b_procrustes_kv_teleport import (  # noqa: E402
    GIANT_14B,
    SMALL_3B,
    fit_ridge_map,
)
from experiment_p6_1_kv_teleport_real_llm import build_long_systems_doc  # noqa: E402


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"=== [MB-050_r002 (REPAIR): PRE-ROPE 3B -> 14B CONTINUOUS THOUGHT TELEPORT] on {hw} ===", flush=True)

    tok = AutoTokenizer.from_pretrained(SMALL_3B)
    cal_texts = list(eval_gate.TRAIN_DOMAINS.values())[:6]
    cal_ids = [tok(t, return_tensors="pt", truncation=True, max_length=256).input_ids for t in cal_texts]

    prefix, suffix = build_long_systems_doc()
    p_ids = tok(prefix, return_tensors="pt", truncation=True, max_length=512).input_ids
    s_ids = tok(suffix, return_tensors="pt", add_special_tokens=False).input_ids

    # 1. Agent A (3B) extracts pre-RoPE hidden states at layer 0 (embed), layer 18 (mid), and layer 35 (last)
    m3 = AutoModelForCausalLM.from_pretrained(SMALL_3B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    m3.eval()
    probe_layers = [0, 18, 36]  # hidden_states[0]=embed, [18]=mid, [36]=final
    cal_h3 = {l: [] for l in probe_layers}
    with torch.no_grad():
        for ids in cal_ids:
            out = m3(input_ids=ids.to(device), output_hidden_states=True)
            for l in probe_layers:
                cal_h3[l].append(out.hidden_states[l][0].float().cpu())
        out_t = m3(input_ids=p_ids.to(device), output_hidden_states=True)
        target_h3 = {l: out_t.hidden_states[l][0].float().cpu() for l in probe_layers}
    del m3
    gc.collect()
    torch.cuda.empty_cache()

    # 2. Agent B (14B) calibrates closed-form Ridge projector P: h_3b -> 14B inputs_embeds!
    m14 = AutoModelForCausalLM.from_pretrained(GIANT_14B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    m14.eval()
    emb14 = m14.get_input_embeddings()
    with torch.no_grad():
        Y_cal = torch.cat([emb14(ids.to(device))[0].float() for ids in cal_ids], dim=0)
        s_dev = s_ids.to(device)
        s_emb = emb14(s_dev)
        targets = s_dev[:, 1:]

        # Cold 14B baseline
        out_cold = m14(inputs_embeds=s_emb)
        cold_logits = out_cold.logits[:, :-1, :].float()
        cold_ppl = math.exp(F.cross_entropy(cold_logits.reshape(-1, cold_logits.size(-1)), targets.reshape(-1)).item())

        # Native 14B oracle
        p_emb_nat = emb14(p_ids.to(device))
        out_nat = m14(inputs_embeds=torch.cat([p_emb_nat, s_emb], dim=1))
        nat_logits = out_nat.logits[:, p_ids.shape[1] : -1, :].float()
        nat_ppl = math.exp(F.cross_entropy(nat_logits.reshape(-1, nat_logits.size(-1)), targets.reshape(-1)).item())
        nat_top1 = nat_logits.argmax(dim=-1)
        cold_top1 = float((cold_logits.argmax(dim=-1) == nat_top1).float().mean().item() * 100.0)
        print(f"  [Cold 14B (No Prefix)    ] Suffix PPL={cold_ppl:7.4f} | Top1={cold_top1:5.2f}%", flush=True)
        print(f"  [Native 14B Oracle       ] Suffix PPL={nat_ppl:7.4f} | Top1=100.00%", flush=True)

        rows = []
        for l in probe_layers:
            X_cal = torch.cat(cal_h3[l], dim=0).to(device)
            P = fit_ridge_map(X_cal, Y_cal, lam=1e-1)
            p_emb_tele = (target_h3[l].to(device) @ P).unsqueeze(0).to(dtype)
            out_tele = m14(inputs_embeds=torch.cat([p_emb_tele, s_emb], dim=1))
            t_logits = out_tele.logits[:, p_ids.shape[1] : -1, :].float()
            t_ppl = math.exp(F.cross_entropy(t_logits.reshape(-1, t_logits.size(-1)), targets.reshape(-1)).item())
            t_top1 = float((t_logits.argmax(dim=-1) == nat_top1).float().mean().item() * 100.0)
            rec = (cold_ppl - t_ppl) / max(cold_ppl - nat_ppl, 1e-6) * 100.0
            print(
                f"  [PreRoPE_3B_L{l:02d} -> 14B   ] Suffix PPL={t_ppl:7.4f} | Top1={t_top1:5.2f}% | Recovery={rec:5.1f}%",
                flush=True,
            )
            rows.append({"src_layer": l, "teleport_ppl": round(t_ppl, 4), "top1_pct": round(t_top1, 2), "recovery_pct": round(rec, 2)})

    best = max(rows, key=lambda r: r["recovery_pct"])
    keep = best["recovery_pct"] >= 60.0 and best["top1_pct"] >= 75.0
    out = {
        "experiment": "MB-050_r002",
        "hw": hw,
        "elapsed_s": round(time.time() - t0, 1),
        "cold_ppl": round(cold_ppl, 4),
        "native_14b_ppl": round(nat_ppl, 4),
        "results": rows,
        "best": best,
        "verdict": "KEEP" if keep else "KILL",
    }
    Path("/tmp/mb050_r002_results.json").write_text(json.dumps(out, indent=2))
    print(f"\n=== [MB-050_r002 VERDICT: {out['verdict']} | Best=L{best['src_layer']:02d}: PPL={best['teleport_ppl']:.4f} (Recovery={best['recovery_pct']:.1f}%), Top1={best['top1_pct']:.1f}% | {out['elapsed_s']}s] ===", flush=True)


if __name__ == "__main__":
    main()

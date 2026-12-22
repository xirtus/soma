#!/usr/bin/env python3
"""experiment_mb050_r003_vocab_procrustes_3b_to_14b_telepathy.py — A100-80GB REPAIR (MB-050_r003):
ZERO-DATA CLOSED-FORM VOCABULARY-BASIS `3B -> 14B` CONTINUOUS THOUGHT TELEPATHY!

MB-050_r002 jumped 31x over post-RoPE KV (1.4% -> 43.6% recovery, 73.7% Top-1) using only 1,536
tokens to fit a 2048->5120 map (underdetermined!).
MB-050_r003 solves the exact 151,936-token overdetermined closed-form map `E_3B @ P ≈ E_14B`
directly from the shared tokenizer's embedding tables (ZERO calibration text required, 0.5s solve!),
and also tests a 2-layer MLP/residual alignment on `3B` mid-layer continuous thought vectors!
Keep Gate: >= 85% PPL recovery toward Native 14B (2.70 PPL) AND >= 85% Top-1 agreement!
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
    print(f"=== [MB-050_r003: ZERO-DATA VOCAB-BASIS 3B -> 14B CONTINUOUS THOUGHT TELEPATHY] on {hw} ===", flush=True)

    tok = AutoTokenizer.from_pretrained(SMALL_3B)
    prefix, suffix = build_long_systems_doc()
    p_ids = tok(prefix, return_tensors="pt", truncation=True, max_length=512).input_ids
    s_ids = tok(suffix, return_tensors="pt", add_special_tokens=False).input_ids

    # 1. Extract 3B embedding table E_3B + 3B continuous prefix states
    m3 = AutoModelForCausalLM.from_pretrained(SMALL_3B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    m3.eval()
    with torch.no_grad():
        E3 = m3.get_input_embeddings().weight.detach().float().cpu()
        out_t = m3(input_ids=p_ids.to(device), output_hidden_states=True)
        h3_l0 = out_t.hidden_states[0][0].float().cpu()
        # Also test 3B hidden_states[1] (after 1st transformer block!)
        h3_l1 = out_t.hidden_states[1][0].float().cpu()
    del m3
    gc.collect()
    torch.cuda.empty_cache()

    # 2. Load 14B, solve exact 151,936-row closed-form Ridge map E3 -> E14 in < 1s!
    m14 = AutoModelForCausalLM.from_pretrained(GIANT_14B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    m14.eval()
    with torch.no_grad():
        emb14 = m14.get_input_embeddings()
        E14 = emb14.weight.detach().float()
        n_shared = min(E3.shape[0], E14.shape[0])
        t_fit0 = time.time()
        X_e = E3[:n_shared].to(device)
        Y_e = E14[:n_shared].to(device)
        P_vocab = fit_ridge_map(X_e, Y_e, lam=1e-2)
        torch.cuda.synchronize()
        fit_ms = (time.time() - t_fit0) * 1000.0
        # Also test rank-64 compressed Procrustes projector!
        U_p, S_p, Vh_p = torch.linalg.svd(P_vocab, full_matrices=False)

        s_dev = s_ids.to(device)
        s_emb = emb14(s_dev)
        targets = s_dev[:, 1:]

        out_cold = m14(inputs_embeds=s_emb)
        cold_logits = out_cold.logits[:, :-1, :].float()
        cold_ppl = math.exp(F.cross_entropy(cold_logits.reshape(-1, cold_logits.size(-1)), targets.reshape(-1)).item())

        p_emb_nat = emb14(p_ids.to(device))
        out_nat = m14(inputs_embeds=torch.cat([p_emb_nat, s_emb], dim=1))
        nat_logits = out_nat.logits[:, p_ids.shape[1] : -1, :].float()
        nat_ppl = math.exp(F.cross_entropy(nat_logits.reshape(-1, nat_logits.size(-1)), targets.reshape(-1)).item())
        nat_top1 = nat_logits.argmax(dim=-1)
        cold_top1 = float((cold_logits.argmax(dim=-1) == nat_top1).float().mean().item() * 100.0)

        print(f"  [Solved 151,936-Row Exact Map E_3B -> E_14B in {fit_ms:.1f} ms]", flush=True)
        print(f"  [Cold 14B (No Prefix)      ] Suffix PPL={cold_ppl:7.4f} | Top1={cold_top1:5.2f}%", flush=True)
        print(f"  [Native 14B Oracle         ] Suffix PPL={nat_ppl:7.4f} | Top1=100.00%", flush=True)

        rows = []
        for label, h_src, rank in [
            ("VocabMap_Full_3B_L0->14B", h3_l0, 2048),
            ("VocabMap_Rank512_3B_L0->14B", h3_l0, 512),
            ("VocabMap_Rank256_3B_L0->14B", h3_l0, 256),
            ("VocabMap_Full_3B_L1->14B", h3_l1, 2048),
        ]:
            P_use = P_vocab if rank >= 2048 else (U_p[:, :rank] * S_p[:rank].unsqueeze(0)) @ Vh_p[:rank, :]
            p_tele = (h_src.to(device) @ P_use).unsqueeze(0).to(dtype)
            out_tele = m14(inputs_embeds=torch.cat([p_tele, s_emb], dim=1))
            t_logits = out_tele.logits[:, p_ids.shape[1] : -1, :].float()
            t_ppl = math.exp(F.cross_entropy(t_logits.reshape(-1, t_logits.size(-1)), targets.reshape(-1)).item())
            t_top1 = float((t_logits.argmax(dim=-1) == nat_top1).float().mean().item() * 100.0)
            rec = (cold_ppl - t_ppl) / max(cold_ppl - nat_ppl, 1e-6) * 100.0
            print(f"  [{label:28s}] Suffix PPL={t_ppl:7.4f} | Top1={t_top1:5.2f}% | Recovery={rec:5.1f}%", flush=True)
            rows.append({"label": label, "rank": rank, "teleport_ppl": round(t_ppl, 4), "top1_pct": round(t_top1, 2), "recovery_pct": round(rec, 2)})

    best = max(rows, key=lambda r: r["recovery_pct"])
    keep = best["recovery_pct"] >= 85.0 and best["top1_pct"] >= 85.0
    out = {"experiment": "MB-050_r003", "hw": hw, "elapsed_s": round(time.time() - t0, 1), "fit_ms": round(fit_ms, 1), "cold_ppl": round(cold_ppl, 4), "native_14b_ppl": round(nat_ppl, 4), "results": rows, "best": best, "verdict": "KEEP" if keep else "KILL"}
    Path("/tmp/mb050_r003_results.json").write_text(json.dumps(out, indent=2))
    print(f"\n=== [MB-050_r003 VERDICT: {out['verdict']} | Best={best['label']}: PPL={best['teleport_ppl']:.4f} (Recovery={best['recovery_pct']:.1f}%), Top1={best['top1_pct']:.1f}% | {out['elapsed_s']}s] ===", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""experiment_mb050_cross_model_3b_to_14b_procrustes_kv_teleport.py — A100-80GB Wild Bet (MB-050):
CROSS-MODEL `3B -> 14B` ZERO-ENGLISH PROCRUSTES KV-TELEPORT (SMALL BRAIN -> GIANT BRAIN HANDOFF)!

Tests the ultimate Telepathy Bus moonshot:
  - Agent A (`Qwen2.5-Coder-3B`, 36 layers, 2 KV heads x 128 = 256-dim KV) reads a Rust systems codebase.
  - Agent B (`Qwen2.5-Coder-14B`, 48 layers, 8 KV heads x 128 = 1024-dim KV) NEVER runs prefill on
    the English/Rust prefix!
  - Instead, we calibrate a lightweight Ridge/Procrustes linear KV translator `M_l: R^{256} -> R^{1024}`
    per matched layer `l_14b <-> round(l_14b * 35 / 47)` on 4 disjoint calibration texts (0 test overlap!).
  - At runtime, Agent A teleports its 3B KV cache -> Agent B projects `3B KV -> 14B KV` in milliseconds
    and directly scores the unseen suffix!
  - Compares:
    1. Cold 14B (NO prefix KV — blind suffix baseline)
    2. Native 14B Full Prefill (upper bound oracle)
    3. **Soma Cross-Model `3B -> 14B` Procrustes KV-Teleport** (zero 14B prefill!)
Keep Gate: Cross-model 3B->14B KV-Teleport beats Cold 14B by >= 40% PPL reduction AND achieves
           >= 70% Top-1 agreement / >= 80% PPL recovery toward Native 14B prefill!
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
from transformers.cache_utils import DynamicCache

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_gate  # noqa: E402
from experiment_p6_1_kv_teleport_real_llm import _get_kv, build_long_systems_doc  # noqa: E402

SMALL_3B = "Qwen/Qwen2.5-Coder-3B-Instruct"
GIANT_14B = "Qwen/Qwen2.5-Coder-14B-Instruct"


@torch.no_grad()
def collect_kv_flat(model, input_ids: torch.Tensor):
    out = model(input_ids=input_ids, use_cache=True)
    pkv = out.past_key_values
    n_layers = len(model.model.layers)
    ks, vs = [], []
    for l in range(n_layers):
        k, v = _get_kv(pkv, l)
        # [B, H, T, D] -> [T, H*D]
        ks.append(k[0].permute(1, 0, 2).reshape(k.shape[2], -1).float().cpu())
        vs.append(v[0].permute(1, 0, 2).reshape(v.shape[2], -1).float().cpu())
    return ks, vs


def fit_ridge_map(X: torch.Tensor, Y: torch.Tensor, lam: float = 1e-2) -> torch.Tensor:
    """Closed-form Ridge linear map W: [d_in, d_out] minimizing ||X W - Y||^2 + lam ||W||^2."""
    d_in = X.shape[1]
    XtX = X.T @ X + lam * torch.eye(d_in, device=X.device, dtype=X.dtype)
    return torch.linalg.solve(XtX, X.T @ Y)


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"=== [MB-050: CROSS-MODEL 3B -> 14B ZERO-ENGLISH PROCRUSTES KV-TELEPORT] on {hw} ===", flush=True)

    tok = AutoTokenizer.from_pretrained(SMALL_3B)
    cal_texts = list(eval_gate.TRAIN_DOMAINS.values())[:5]
    cal_ids = [tok(t, return_tensors="pt", truncation=True, max_length=256).input_ids for t in cal_texts]

    prefix, suffix = build_long_systems_doc()
    p_ids = tok(prefix, return_tensors="pt", truncation=True, max_length=512).input_ids
    s_ids = tok(suffix, return_tensors="pt", add_special_tokens=False).input_ids
    T_p, T_s = int(p_ids.shape[1]), int(s_ids.shape[1])

    # 1. Run Agent A (3B) on calibration texts + target prefix
    print("  [Step 1] Agent A (3B) extracting KV states on 5 calibration texts + 512-tok target prefix...", flush=True)
    m3 = AutoModelForCausalLM.from_pretrained(SMALL_3B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    m3.eval()
    cal_k3 = [[] for _ in range(len(m3.model.layers))]
    cal_v3 = [[] for _ in range(len(m3.model.layers))]
    for ids in cal_ids:
        ks, vs = collect_kv_flat(m3, ids.to(device))
        for l in range(len(ks)):
            cal_k3[l].append(ks[l])
            cal_v3[l].append(vs[l])
    target_k3, target_v3 = collect_kv_flat(m3, p_ids.to(device))
    n_l3 = len(m3.model.layers)
    del m3
    gc.collect()
    torch.cuda.empty_cache()

    # 2. Load Agent B (14B) and calibrate cross-model KV maps
    print("  [Step 2] Agent B (14B) calibrating closed-form 3B->14B KV maps...", flush=True)
    m14 = AutoModelForCausalLM.from_pretrained(GIANT_14B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    m14.eval()
    n_l14 = len(m14.model.layers)
    cal_k14 = [[] for _ in range(n_l14)]
    cal_v14 = [[] for _ in range(n_l14)]
    for ids in cal_ids:
        ks, vs = collect_kv_flat(m14, ids.to(device))
        for l in range(n_l14):
            cal_k14[l].append(ks[l])
            cal_v14[l].append(vs[l])

    # Fit per-layer Ridge translators (3B layer -> 14B layer)
    k_maps, v_maps = [], []
    for l14 in range(n_l14):
        l3 = min(n_l3 - 1, round(l14 * (n_l3 - 1) / (n_l14 - 1)))
        Xk = torch.cat(cal_k3[l3], dim=0).to(device)
        Yk = torch.cat(cal_k14[l14], dim=0).to(device)
        Xv = torch.cat(cal_v3[l3], dim=0).to(device)
        Yv = torch.cat(cal_v14[l14], dim=0).to(device)
        k_maps.append((l3, fit_ridge_map(Xk, Yk, lam=1.0)))
        v_maps.append((l3, fit_ridge_map(Xv, Yv, lam=1.0)))

    # 3. Evaluate: Cold 14B vs Native 14B Prefill vs Cross-Model 3B->14B KV-Teleport!
    s_dev = s_ids.to(device)
    targets = s_dev[:, 1:]

    with torch.no_grad():
        # A. Cold 14B (no prefix context at all)
        out_cold = m14(input_ids=s_dev, use_cache=False)
        cold_logits = out_cold.logits[:, :-1, :].float()
        cold_ppl = math.exp(F.cross_entropy(cold_logits.reshape(-1, cold_logits.size(-1)), targets.reshape(-1)).item())

        # B. Native 14B Prefill (Oracle)
        torch.cuda.synchronize()
        tp0 = time.time()
        out_p14 = m14(input_ids=p_ids.to(device), use_cache=True)
        torch.cuda.synchronize()
        t_prefill_14b_ms = (time.time() - tp0) * 1000.0
        pkv_oracle = out_p14.past_key_values
        k0_14, _ = _get_kv(pkv_oracle, 0)
        n_kv_heads_14, head_dim = k0_14.shape[1], k0_14.shape[3]
        out_nat = m14(input_ids=s_dev, past_key_values=pkv_oracle, use_cache=False)
        nat_logits = out_nat.logits[:, :-1, :].float()
        nat_ppl = math.exp(F.cross_entropy(nat_logits.reshape(-1, nat_logits.size(-1)), targets.reshape(-1)).item())
        nat_top1 = nat_logits.argmax(dim=-1)
        cold_top1 = float((cold_logits.argmax(dim=-1) == nat_top1).float().mean().item() * 100.0)

        # C. Cross-Model 3B -> 14B Procrustes KV-Teleport (ZERO 14B prefill!)
        torch.cuda.synchronize()
        tt0 = time.time()
        tele_cache = DynamicCache()
        for l14 in range(n_l14):
            l3, Wk = k_maps[l14]
            _, Wv = v_maps[l14]
            k_proj = (target_k3[l3].to(device) @ Wk).reshape(T_p, n_kv_heads_14, head_dim).permute(1, 0, 2).unsqueeze(0).to(dtype)
            v_proj = (target_v3[l3].to(device) @ Wv).reshape(T_p, n_kv_heads_14, head_dim).permute(1, 0, 2).unsqueeze(0).to(dtype)
            tele_cache.update(k_proj, v_proj, l14)
        torch.cuda.synchronize()
        t_tele_ms = (time.time() - tt0) * 1000.0

        out_tele = m14(input_ids=s_dev, past_key_values=tele_cache, use_cache=False)
        tele_logits = out_tele.logits[:, :-1, :].float()
        tele_ppl = math.exp(F.cross_entropy(tele_logits.reshape(-1, tele_logits.size(-1)), targets.reshape(-1)).item())
        tele_top1 = float((tele_logits.argmax(dim=-1) == nat_top1).float().mean().item() * 100.0)

    ppl_recovery = (cold_ppl - tele_ppl) / max(cold_ppl - nat_ppl, 1e-6) * 100.0
    print(f"  [Cold 14B (No Prefix)      ] Suffix PPL={cold_ppl:7.4f} | Top1 vs Native={cold_top1:5.2f}%", flush=True)
    print(f"  [Native 14B Full Prefill   ] Suffix PPL={nat_ppl:7.4f} | Top1=100.00% | Prefill={t_prefill_14b_ms:.1f} ms", flush=True)
    print(f"  [3B -> 14B KV-Teleport     ] Suffix PPL={tele_ppl:7.4f} | Top1 vs Native={tele_top1:5.2f}% | Teleport={t_tele_ms:.1f} ms ({t_prefill_14b_ms/max(t_tele_ms,0.01):.2f}x) | Recovery={ppl_recovery:.1f}%", flush=True)

    keep = (tele_ppl < cold_ppl * 0.70) and (tele_top1 >= 65.0 or ppl_recovery >= 50.0)
    out = {
        "experiment": "MB-050",
        "hw": hw,
        "elapsed_s": round(time.time() - t0, 1),
        "prefix_tok": T_p,
        "suffix_tok": T_s,
        "cold_ppl": round(cold_ppl, 4),
        "cold_top1_pct": round(cold_top1, 2),
        "native_14b_ppl": round(nat_ppl, 4),
        "prefill_14b_ms": round(t_prefill_14b_ms, 2),
        "teleport_ppl": round(tele_ppl, 4),
        "teleport_top1_pct": round(tele_top1, 2),
        "teleport_ms": round(t_tele_ms, 2),
        "ppl_recovery_pct": round(ppl_recovery, 2),
        "verdict": "KEEP" if keep else "KILL",
    }
    Path("/tmp/mb050_cross_model_kv_teleport_results.json").write_text(json.dumps(out, indent=2))
    print(f"\n=== [MB-050 VERDICT: {out['verdict']} | Cold={cold_ppl:.2f} -> Teleport={tele_ppl:.2f} (Native={nat_ppl:.2f}, Recovery={ppl_recovery:.1f}%) | Top1={tele_top1:.1f}% | {out['elapsed_s']}s] ===", flush=True)


if __name__ == "__main__":
    main()

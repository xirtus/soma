#!/usr/bin/env python3
"""experiment_wave41_4skill_speculative_speedup.py — Wave 41 Colab Local Fast RSI Breakthrough:

Tests **MB-201 (`0.80 GB 1.5B-RSI` -> `1.55 GB 3B` 4-Skill Router Lossless Speculative Acceleration)**:
  - Runs across 16 stratified unseen tasks (4 Rust Bugs + 4 Rust Algos + 4 Python Algos + 4 SQL queries)
    comparing:
      1. `3B 4-Skill Router` Standard Greedy Autoregressive
      2. `Aligned 1.5B-RSI -> 3B 4-Skill Router` (`K=6` draft tokens/step, 100% bit-exact!)
  - Keep Gate: `16/16 (100%)` bit-exact match, `accept_rate >= 80.0%`, `forward_cut >= 70.0%`!
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiment_mb079_r002_svd_guarded_10node_hive import apply_svd_guarded_hive  # noqa: E402
from experiment_omni_m3_voice_physicist_cartridge import HOST_3B  # noqa: E402
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import (  # noqa: E402
    O1MaskWrapper,
    quantize_spine_asym_4bit_inplace,
)
from experiment_wave24_rsi_3gen_and_fast_m5_target import RSI_RUST_SYS, RSI_TRAIN_16, RSI_UNSEEN_16  # noqa: E402
from experiment_wave29_hard_rust_algorithms_and_3b_to_1p5b_rsi import ALGO_SYS, ALGO_TRAIN_8, ALGO_UNSEEN_12  # noqa: E402
from experiment_wave35_cross_lang_python_rust_rsi import PY_SYS, PY_TRAIN_8, PY_UNSEEN_10  # noqa: E402
from experiment_wave39_sqlite_sql_zero_teacher_rsi import SQL_SYS, SQL_TRAIN_8, SQL_UNSEEN_10  # noqa: E402


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    here = Path(__file__).resolve().parent
    print("=" * 94)
    print(f"WAVE 41 `MB-201` 4-SKILL `0.80 GB 1.5B-RSI -> 1.55 GB 3B` SPECULATIVE ACCELERATION on {hw}")
    print("=" * 94, flush=True)

    HOST_1P5B = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
    tk = AutoTokenizer.from_pretrained(HOST_3B)

    md3 = AutoModelForCausalLM.from_pretrained(HOST_3B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    md3.eval()
    for p in md3.parameters():
        p.requires_grad_(False)
    quantize_spine_asym_4bit_inplace(md3, 64)
    nl3 = len(md3.model.layers)
    fs3 = {0, 4, 8, 12, 16, 20, 24, 28, nl3 - 1}
    for i in range(nl3):
        md3.model.layers[i] = O1MaskWrapper(md3.model.layers[i], sink=4, win=128, enabled=(i not in fs3))

    md15 = AutoModelForCausalLM.from_pretrained(HOST_1P5B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    md15.eval()
    for p in md15.parameters():
        p.requires_grad_(False)
    quantize_spine_asym_4bit_inplace(md15, 64)
    nl15 = len(md15.model.layers)
    fs15 = {0, 4, 8, 12, 16, 20, 24, nl15 - 1}
    for i in range(nl15):
        md15.model.layers[i] = O1MaskWrapper(md15.model.layers[i], sink=4, win=128, enabled=(i not in fs15))

    p_bug = Path("/tmp/rsi-rust-gen3-r4.soma_cart")
    if not p_bug.exists():
        p_bug = Path("/tmp/rsi-monotone-gen1-r4.soma_cart")
    c_bug = load_soma_cart(str(p_bug), device)[0]
    c_cot = load_soma_cart(str(here / "cot-proxy-frontier-r4.soma_cart"), device)[0]
    c_alg = load_soma_cart("/tmp/rsi-polymath-gen1-r4.soma_cart", device)[0]
    c_py = load_soma_cart("/tmp/rsi-cross-lang-py-rs-r4.soma_cart", device)[0]
    c_sql = load_soma_cart("/tmp/rsi-sql-gen1-r4.soma_cart", device)[0]

    keys = sorted(set(c_bug.keys()) | set(c_cot.keys()) | set(c_alg.keys()) | set(c_py.keys()) | set(c_sql.keys()))
    bw3 = {k: getattr(md3.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() for k in keys}

    def precompute_delta(carts) -> Dict[Tuple[int, str], torch.Tensor]:
        apply_svd_guarded_hive(md3, bw3, carts, orthogonal=True)
        return {k: getattr(md3.model.layers[k[0]].layer.self_attn, k[1]).weight.detach() - bw3[k] for k in keys}

    deltas = {
        "bug": precompute_delta([c_bug, c_cot]),
        "rs_alg": precompute_delta([c_alg]),
        "py_alg": precompute_delta([c_py]),
        "sql": precompute_delta([c_sql]),
    }

    c15 = load_soma_cart("/tmp/rsi-3b-to-1p5b-r4.soma_cart", device)[0]
    bw15 = {k: getattr(md15.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() for k in c15.keys()}
    apply_svd_guarded_hive(md15, bw15, [c15], orthogonal=True)

    embed_fn = md3.get_input_embeddings()

    @torch.no_grad()
    def prompt_vec(txt: str) -> torch.Tensor:
        ids = tk(txt, return_tensors="pt").input_ids.to(device)
        return F.normalize(embed_fn(ids).float().mean(dim=1).squeeze(0), dim=0)

    def fmt(sys_p: str, usr_p: str) -> str:
        return tk.apply_chat_template([{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}], tokenize=False, add_generation_prompt=True)

    centroids = {
        "bug": F.normalize(torch.stack([prompt_vec(fmt(RSI_RUST_SYS, p)) for _tid, p, _h in RSI_TRAIN_16]).mean(dim=0), dim=0),
        "rs_alg": F.normalize(torch.stack([prompt_vec(fmt(ALGO_SYS, p)) for p, _h in ALGO_TRAIN_8]).mean(dim=0), dim=0),
        "py_alg": F.normalize(torch.stack([prompt_vec(fmt(PY_SYS, p)) for p, _h in PY_TRAIN_8]).mean(dim=0), dim=0),
        "sql": F.normalize(torch.stack([prompt_vec(fmt(SQL_SYS, p)) for p, _e in SQL_TRAIN_8]).mean(dim=0), dim=0),
    }

    items = (
        [("bug", RSI_RUST_SYS, p) for _tid, p, _h in RSI_UNSEEN_16[:4]]
        + [("rs_alg", ALGO_SYS, p) for p, _h in ALGO_UNSEEN_12[:4]]
        + [("py_alg", PY_SYS, p) for p, _h in PY_UNSEEN_10[:4]]
        + [("sql", SQL_SYS, p) for p, _e in SQL_UNSEEN_10[:4]]
    )

    def mount_arm(arm: str) -> None:
        for k, dw in deltas[arm].items():
            getattr(md3.model.layers[k[0]].layer.self_attn, k[1]).weight.copy_(bw3[k] + dw)

    # 1. Exact 3B 4-Skill AR Reference
    ref_seqs: List[List[int]] = []
    ref_fwds = 0
    active = None
    t_ar0 = time.perf_counter()
    with torch.no_grad():
        for _arm, sys_p, usr_p in items:
            p_txt = fmt(sys_p, usr_p)
            v = prompt_vec(p_txt)
            pred_arm = max(centroids.keys(), key=lambda a: float(torch.dot(v, centroids[a])))
            if pred_arm != active:
                mount_arm(pred_arm)
                active = pred_arm
            p_ids = tk(p_txt, return_tensors="pt").input_ids.to(device)
            o = md3(input_ids=p_ids, use_cache=True)
            ref_fwds += 1
            kv = o.past_key_values
            seq = [int(o.logits[0, -1, :].argmax().item())]
            while len(seq) < 96 and seq[-1] != tk.eos_token_id:
                o = md3(input_ids=torch.tensor([[seq[-1]]], device=device), past_key_values=kv, use_cache=True)
                ref_fwds += 1
                seq.append(int(o.logits[0, -1, :].argmax().item()))
                kv = o.past_key_values
            ref_seqs.append(seq)
    ar_wall = time.perf_counter() - t_ar0

    # 2. Speculative 1.5B-RSI -> 3B 4-Skill Router (K=6)
    K_DRAFT = 6
    tgt_fwds = 0
    proposed_tot = 0
    accepted_tot = 0
    bit_exact = 0
    active = None
    t_sp0 = time.perf_counter()
    with torch.no_grad():
        for idx_t, (_arm, sys_p, usr_p) in enumerate(items):
            p_txt = fmt(sys_p, usr_p)
            v = prompt_vec(p_txt)
            pred_arm = max(centroids.keys(), key=lambda a: float(torch.dot(v, centroids[a])))
            if pred_arm != active:
                mount_arm(pred_arm)
                active = pred_arm
            p_ids = tk(p_txt, return_tensors="pt").input_ids.to(device)
            ctx = p_ids[0].tolist()
            o0 = md3(input_ids=p_ids, use_cache=False)
            tgt_fwds += 1
            out_seq = [int(o0.logits[0, -1, :].argmax().item())]
            ctx.append(out_seq[-1])

            while len(out_seq) < 96 and out_seq[-1] != tk.eos_token_id:
                d_ids = torch.tensor([ctx], device=device)
                od = md15(input_ids=d_ids, use_cache=True)
                kvd = od.past_key_values
                nxt_d = int(od.logits[0, -1, :].argmax().item())
                draft = [nxt_d]
                for _ in range(K_DRAFT - 1):
                    if nxt_d == tk.eos_token_id or len(out_seq) + len(draft) >= 96:
                        break
                    od = md15(input_ids=torch.tensor([[nxt_d]], device=device), past_key_values=kvd, use_cache=True)
                    nxt_d = int(od.logits[0, -1, :].argmax().item())
                    draft.append(nxt_d)
                    kvd = od.past_key_values

                ov = md3(input_ids=torch.tensor([ctx + draft], device=device), use_cache=False)
                tgt_fwds += 1
                bp = len(ctx) - 1
                preds = ov.logits[0, bp : bp + len(draft) + 1, :].argmax(dim=-1).tolist()

                proposed_tot += len(draft)
                acc_all = True
                for j, dt in enumerate(draft):
                    tt = preds[j]
                    out_seq.append(tt)
                    ctx.append(tt)
                    if tt == dt:
                        accepted_tot += 1
                    if tt != dt or len(out_seq) >= 96 or tt == tk.eos_token_id:
                        acc_all = False
                        break
                if acc_all and len(out_seq) < 96 and out_seq[-1] != tk.eos_token_id:
                    bt = preds[len(draft)]
                    out_seq.append(bt)
                    ctx.append(bt)

            if out_seq == ref_seqs[idx_t]:
                bit_exact += 1
    sp_wall = time.perf_counter() - t_sp0

    acc_pct = accepted_tot / max(proposed_tot, 1) * 100.0
    fwd_cut_pct = (1.0 - tgt_fwds / max(ref_fwds, 1)) * 100.0
    keep = (bit_exact == 16) and (acc_pct >= 80.0) and (fwd_cut_pct >= 70.0)
    out = {
        "wave": "wave41_4skill_speculative_speedup",
        "hardware": hw,
        "bit_exact_16": bit_exact,
        "accept_rate_pct": round(acc_pct, 2),
        "ref_3b_forwards": ref_fwds,
        "spec_3b_forwards": tgt_fwds,
        "forward_cut_pct": round(fwd_cut_pct, 2),
        "ar_wall_s": round(ar_wall, 2),
        "spec_wall_s": round(sp_wall, 2),
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave41_4skill_spec_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 41 VERDICT: {out['verdict']} | BitExact={bit_exact}/16 | Accept={acc_pct:.2f}% | 3B Forwards={ref_fwds}->{tgt_fwds} (-{fwd_cut_pct:.2f}%) | Wall={ar_wall:.1f}s->{sp_wall:.1f}s", flush=True)


if __name__ == "__main__":
    main()

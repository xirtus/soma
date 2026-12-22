#!/usr/bin/env python3
"""experiment_wave44_multigen_sql_python_rsi.py — Wave 44 Colab Local Fast RSI Breakthrough:

Tests **MB-204 (2-Gen Monotone Multi-Turn Self-Play SQL + Python RSI on `1.55 GB Q4_1 3B`)**:
  - Wave 39 hit `0/10 -> 7/10` SQL (`-0.1812%` healing) in 1 gen; Wave 35 hit `0/10 -> 7/10` Python.
  - Here we run a **2-generation Monotone `ZeroRegressionMountGuard` loop** on `SQL_TRAIN_8` + `PY_TRAIN_8`
    (`0` human labels!) with `k=160` wide null-space DPO, pushing `1x` greedy to:
      `sql_10 >= 8/10 (80%+)` AND `py_10 >= 8/10 (80%+)` AND `core_drift_pct <= +0.15%`!
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import List, Optional, Tuple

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
from experiment_p7_1_rustc_cartridge_export import (  # noqa: E402
    O1MaskWrapper,
    eval_ppl,
    quantize_spine_asym_4bit_inplace,
)
from experiment_wave35_cross_lang_python_rust_rsi import (  # noqa: E402
    PY_SYS,
    PY_TRAIN_8,
    PY_UNSEEN_10,
    run_py_test,
)
from experiment_wave39_sqlite_sql_zero_teacher_rsi import (  # noqa: E402
    SQL_SYS,
    SQL_TRAIN_8,
    SQL_UNSEEN_10,
    run_sql_test,
)


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    here = Path(__file__).resolve().parent
    print("=" * 94)
    print(f"WAVE 44 `MB-204` 2-GEN MONOTONE SQL + PYTHON ZERO-TEACHER RSI on {hw}")
    print("=" * 94, flush=True)

    tok = AutoTokenizer.from_pretrained(HOST_3B)
    host = AutoModelForCausalLM.from_pretrained(HOST_3B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    host.eval()
    for p in host.parameters():
        p.requires_grad_(False)
    quantize_spine_asym_4bit_inplace(host, 64)
    n_layers = len(host.model.layers)
    full_set = {0, 4, 8, 12, 16, 20, 24, 28, n_layers - 1}
    for i in range(n_layers):
        host.model.layers[i] = O1MaskWrapper(host.model.layers[i], sink=4, win=128, enabled=(i not in full_set))

    base_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    c_game = load_soma_cart(str(here / "soma-game-v1-ecs-14b-r4.soma_cart"), device)[0]
    target_layers = sorted({k[0] for k in c_game.keys()})
    base_weights = {
        key: getattr(host.model.layers[key[0]].layer.self_attn, key[1]).weight.detach().clone()
        for key in c_game.keys()
    }
    wide_basis = collect_wide_core_basis(host, tok, device, target_layers, k_null=160)

    def fmt(sys_p: str, usr_p: str) -> str:
        return tok.apply_chat_template(
            [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}],
            tokenize=False,
            add_generation_prompt=True,
        )

    @torch.no_grad()
    def eval_canary_4() -> int:
        ok = 0
        for p, e in SQL_TRAIN_8[:2]:
            inp = tok(fmt(SQL_SYS, p), return_tensors="pt").to(device)
            out = host.generate(**inp, max_new_tokens=160, do_sample=False, pad_token_id=tok.eos_token_id)
            if run_sql_test(tok.decode(out[0][inp["input_ids"].shape[1] :], skip_special_tokens=True), e)[0]:
                ok += 1
        for p, h in PY_TRAIN_8[:2]:
            inp = tok(fmt(PY_SYS, p), return_tensors="pt").to(device)
            out = host.generate(**inp, max_new_tokens=200, do_sample=False, pad_token_id=tok.eos_token_id)
            if run_py_test(tok.decode(out[0][inp["input_ids"].shape[1] :], skip_special_tokens=True), h)[0]:
                ok += 1
        return ok

    @torch.no_grad()
    def eval_unseen() -> Tuple[int, int]:
        s_ok = 0
        for p, e in SQL_UNSEEN_10:
            inp = tok(fmt(SQL_SYS, p), return_tensors="pt").to(device)
            out = host.generate(**inp, max_new_tokens=160, do_sample=False, pad_token_id=tok.eos_token_id)
            if run_sql_test(tok.decode(out[0][inp["input_ids"].shape[1] :], skip_special_tokens=True), e)[0]:
                s_ok += 1
        p_ok = 0
        for p, h in PY_UNSEEN_10:
            inp = tok(fmt(PY_SYS, p), return_tensors="pt").to(device)
            out = host.generate(**inp, max_new_tokens=200, do_sample=False, pad_token_id=tok.eos_token_id)
            if run_py_test(tok.decode(out[0][inp["input_ids"].shape[1] :], skip_special_tokens=True), h)[0]:
                p_ok += 1
        return s_ok, p_ok

    b_sql, b_py = eval_unseen()
    best_canary = eval_canary_4()
    replay: List[Tuple[str, str, str]] = []
    seen = set()
    active_cart = None
    best_sql, best_py, best_drift = b_sql, b_py, 0.0

    pool = [("sql", i, p, e, SQL_SYS, "sql", 160) for i, (p, e) in enumerate(SQL_TRAIN_8)] + [
        ("py", i, p, h, PY_SYS, "python", 200) for i, (p, h) in enumerate(PY_TRAIN_8)
    ]

    for gen in (1, 2):
        with torch.no_grad():
            for kind, idx, prompt, target, sys_p, fence, max_tok in pool:
                tid = f"{kind}_{idx}"
                p_txt = fmt(sys_p, prompt)
                inp = tok(p_txt, return_tensors="pt").to(device)
                og = host.generate(**inp, max_new_tokens=max_tok, do_sample=False, pad_token_id=tok.eos_token_id)
                rg = tok.decode(og[0][inp["input_ids"].shape[1] :], skip_special_tokens=True).strip()
                ok, err = run_sql_test(rg, target) if kind == "sql" else run_py_test(rg, target)
                neg = f"```{fence}\n{rg}\n```" if ok else rg
                win: Optional[str] = rg if ok else None
                if win is None:
                    id_p = tok(fmt(sys_p, f"{prompt}\n# Error: {err}\n# Output ONLY raw code/SQL with zero markdown fences."), return_tensors="pt").to(device)
                    for k_i in range(4):
                        si = id_p if k_i == 0 else inp
                        oc = host.generate(**si, max_new_tokens=max_tok, do_sample=(k_i > 0), temperature=0.72 if k_i > 0 else 1.0, top_p=0.92, pad_token_id=tok.eos_token_id)
                        cand = "\n".join(ln for ln in tok.decode(oc[0][si["input_ids"].shape[1] :], skip_special_tokens=True).splitlines() if not ln.strip().startswith("```")).strip()
                        if (run_sql_test(cand, target)[0] if kind == "sql" else run_py_test(cand, target)[0]):
                            win = cand
                            break
                if win is not None and tid not in seen:
                    seen.add(tid)
                    replay.append((p_txt, win, neg))
                    if "```" not in neg:
                        replay.append((p_txt, win, f"```{fence}\n{win}\n```"))

        cand_raw = distill_nullspace_dpo_cartridge(host, tok, device, replay, target_layers, wide_basis, rank=4, steps=64 + gen * 20, lr=3.5e-3)
        c_path = f"/tmp/rsi-sql-py-gen{gen}-r4.soma_cart"
        pack_soma_cart({k: (A * 0.80, B) for k, (A, B) in cand_raw.items()}, c_path)
        cand_loaded = load_soma_cart(c_path, device)[0]
        apply_svd_guarded_hive(host, base_weights, [cand_loaded], orthogonal=True)
        drift = (eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
        canary = eval_canary_4()
        rolled_back = False
        if (canary < best_canary) or (drift > 0.30):
            rolled_back = True
            apply_svd_guarded_hive(host, base_weights, [active_cart] if active_cart is not None else [], orthogonal=True)
            drift = (eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
        else:
            active_cart = cand_loaded
            best_canary = canary
            best_sql, best_py = eval_unseen()
            best_drift = drift
        print(f"  [Gen {gen}] Harvest={len(seen)}/16 | Canary={canary}/4 | Drift={drift:+.4f}% | RolledBack={rolled_back} | SQL={best_sql}/10 | Py={best_py}/10", flush=True)

    keep = (best_sql >= 8) and (best_py >= 8) and (best_drift <= 0.15)
    out = {
        "wave": "wave44_multigen_sql_python_rsi",
        "hardware": hw,
        "harvested_16": len(seen),
        "base_sql_10": b_sql,
        "base_py_10": b_py,
        "best_sql_10": best_sql,
        "best_py_10": best_py,
        "core_drift_pct": round(best_drift, 4),
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave44_sql_py_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 44 VERDICT: {out['verdict']} | SQL={b_sql}->{best_sql}/10 | Py={b_py}->{best_py}/10 | Drift={best_drift:+.4f}% | {out['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()

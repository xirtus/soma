#!/usr/bin/env python3
"""experiment_wave104_14skill_cascade_148tasks.py — Wave 104 Colab Milestone (`MB-264`):

Tests **MB-264 (14-Skill 148-Task 2-Turn Cascade: `0.80 GB 1.5B -> 1.55 GB 3B`)**:
  - Combines ALL FOURTEEN verified RSI skills:
      `bug`, `rs_alg`, `py_alg`, `sql`, `json`, `math`, `regex`, `bash`, `c99`, `awk`, `proto`, `graph_dp`, `num_c`, `sed`!
  - Stage 1 (`0.80 GB 1.5B` 2-Turn): Fast-path with Hybrid Ridge routing & deterministic verifier.
  - Stage 2 (`1.55 GB 3B` Escalation): Escalates only Stage-1 failures (up to 3 repair turns).
  - Keep Gate: `calls_3b_bypassed_pct >= 70.0%` AND `cascade_total_148 >= 137/148 (92.6%+)`.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import List, Tuple

import torch
import torch.nn.functional as F
from sklearn.feature_extraction.text import TfidfVectorizer
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiment_mb079_r002_svd_guarded_10node_hive import apply_svd_guarded_hive  # noqa: E402
from experiment_omni_m3_voice_physicist_cartridge import HOST_3B  # noqa: E402
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import (  # noqa: E402
    O1MaskWrapper,
    ensure_rustc,
    quantize_spine_asym_4bit_inplace,
)
from experiment_wave24_rsi_3gen_and_fast_m5_target import RSI_RUST_SYS, RSI_TRAIN_16, RSI_UNSEEN_16, run_rustc_test  # noqa: E402
from experiment_wave29_hard_rust_algorithms_and_3b_to_1p5b_rsi import ALGO_SYS, ALGO_TRAIN_8, ALGO_UNSEEN_12  # noqa: E402
from experiment_wave35_cross_lang_python_rust_rsi import PY_SYS, PY_TRAIN_8, PY_UNSEEN_10, run_py_test  # noqa: E402
from experiment_wave39_sqlite_sql_zero_teacher_rsi import SQL_SYS, SQL_TRAIN_8, SQL_UNSEEN_10, run_sql_test  # noqa: E402
from experiment_wave48_json_tooluse_rsi import JSON_SYS, JSON_TRAIN_8, JSON_UNSEEN_10, run_json_test  # noqa: E402
from experiment_wave51_concise_math_rsi import MATH_SYS, MATH_TRAIN_8, MATH_UNSEEN_10, check_math  # noqa: E402
from experiment_wave60_regex_zero_teacher_rsi import REGEX_SYS, REGEX_TRAIN_8, REGEX_UNSEEN_10, run_regex_test  # noqa: E402
from experiment_wave64_bash_cli_zero_teacher_rsi import BASH_SYS, BASH_TRAIN_8, BASH_UNSEEN_10, run_bash_test  # noqa: E402
from experiment_wave68_c99_systems_rsi import C_SYS, C_TRAIN_8, C_UNSEEN_10, run_c_test  # noqa: E402
from experiment_wave72_router_self_repair_and_hive_pack import fit_ridge  # noqa: E402
from experiment_wave80_awk_stream_rsi import AWK_SYS, AWK_TRAIN_8, AWK_UNSEEN_10, run_awk_test  # noqa: E402
from experiment_wave84_binary_proto_c99_rsi import PROTO_SYS, PROTO_TRAIN_8, PROTO_UNSEEN_10  # noqa: E402
from experiment_wave90_graph_dp_python_rsi import GDP_SYS, GDP_TRAIN_8, GDP_UNSEEN_10  # noqa: E402
from experiment_wave95_numeric_dsp_c99_rsi import NUM_SYS, NUM_TRAIN_8, NUM_UNSEEN_10, run_num_c_test  # noqa: E402
from experiment_wave102_sed_stream_cli_rsi import SED_SYS, SED_TRAIN_8, SED_UNSEEN_10, run_sed_test  # noqa: E402

ARMS = ["bug", "rs_alg", "py_alg", "sql", "json", "math", "regex", "bash", "c99", "awk", "proto", "graph_dp", "num_c", "sed"]


def verify(arm: str, raw: str, target) -> Tuple[bool, str]:
    if arm in ("py_alg", "graph_dp"):
        return run_py_test(raw, target)
    if arm == "sql":
        return run_sql_test(raw, target)
    if arm == "json":
        return run_json_test(raw, target)
    if arm == "math":
        return check_math(raw, target)
    if arm == "regex":
        return run_regex_test(raw, target[0], target[1])
    if arm == "bash":
        return run_bash_test(raw, target[0], target[1])
    if arm in ("c99", "proto"):
        return run_c_test(raw, target)
    if arm == "num_c":
        return run_num_c_test(raw, target)
    if arm == "awk":
        return run_awk_test(raw, target[0], target[1], target[2])
    if arm == "sed":
        return run_sed_test(raw, target[0], target[1], target[2])
    return run_rustc_test(raw, target, allow_strip=False)


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    here = Path(__file__).resolve().parent
    print("=" * 94)
    print(f"WAVE 104 `MB-264` 14-SKILL 148-TASK CASCADE (`0.80 GB 1.5B -> 1.55 GB 3B`) on {hw}")
    print("=" * 94, flush=True)

    ensure_rustc()
    HOST_1P5B = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
    tok = AutoTokenizer.from_pretrained(HOST_1P5B)

    def fmt(sys_p: str, usr_p: str) -> str:
        return tok.apply_chat_template([{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}], tokenize=False, add_generation_prompt=True)

    train_items: List[Tuple[int, str, str]] = (
        [(0, RSI_RUST_SYS, p) for _tid, p, _h in RSI_TRAIN_16]
        + [(1, ALGO_SYS, p) for p, _h in ALGO_TRAIN_8]
        + [(2, PY_SYS, p) for p, _h in PY_TRAIN_8]
        + [(3, SQL_SYS, p) for p, _e in SQL_TRAIN_8]
        + [(4, JSON_SYS, p) for p, _c in JSON_TRAIN_8]
        + [(5, MATH_SYS, p) for p, _v in MATH_TRAIN_8]
        + [(6, REGEX_SYS, p) for p, _p, _n in REGEX_TRAIN_8]
        + [(7, BASH_SYS, p) for p, _f, _e in BASH_TRAIN_8]
        + [(8, C_SYS, p) for p, _h in C_TRAIN_8]
        + [(9, AWK_SYS, p) for p, _fl, _si, _ex in AWK_TRAIN_8]
        + [(10, PROTO_SYS, p) for p, _h in PROTO_TRAIN_8]
        + [(11, GDP_SYS, p) for p, _h in GDP_TRAIN_8]
        + [(12, NUM_SYS, p) for p, _h in NUM_TRAIN_8]
        + [(13, SED_SYS, p) for p, _fl, _si, _ex in SED_TRAIN_8]
    )
    eval_items: List[Tuple[int, str, str, object, int]] = (
        [(0, RSI_RUST_SYS, p, h, 128) for _tid, p, h in RSI_UNSEEN_16]
        + [(1, ALGO_SYS, p, h, 220) for p, h in ALGO_UNSEEN_12]
        + [(2, PY_SYS, p, h, 200) for p, h in PY_UNSEEN_10]
        + [(3, SQL_SYS, p, e, 160) for p, e in SQL_UNSEEN_10]
        + [(4, JSON_SYS, p, c, 128) for p, c in JSON_UNSEEN_10]
        + [(5, MATH_SYS, p, v, 120) for p, v in MATH_UNSEEN_10]
        + [(6, REGEX_SYS, p, (pos, neg), 96) for p, pos, neg in REGEX_UNSEEN_10]
        + [(7, BASH_SYS, p, (files, exp), 96) for p, files, exp in BASH_UNSEEN_10]
        + [(8, C_SYS, p, h, 160) for p, h in C_UNSEEN_10]
        + [(9, AWK_SYS, p, (fl, sin, exp), 80) for p, fl, sin, exp in AWK_UNSEEN_10]
        + [(10, PROTO_SYS, p, h, 160) for p, h in PROTO_UNSEEN_10]
        + [(11, GDP_SYS, p, h, 220) for p, h in GDP_UNSEEN_10]
        + [(12, NUM_SYS, p, h, 160) for p, h in NUM_UNSEEN_10]
        + [(13, SED_SYS, p, (fl, sin, exp), 64) for p, fl, sin, exp in SED_UNSEEN_10]
    )
    tr_txt = [fmt(s, u) for _c, s, u in train_items]
    ev_txt = [fmt(s, u) for _c, s, u, _t, _m in eval_items]
    ytr = torch.tensor([c for c, _s, _u in train_items], device=device)

    vec_tf = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
    Xtr_tf = torch.tensor(vec_tf.fit_transform(tr_txt).toarray(), device=device, dtype=torch.float32)
    Xev_tf = torch.tensor(vec_tf.transform(ev_txt).toarray(), device=device, dtype=torch.float32)

    # ---------------- STAGE 1: 0.80 GB 1.5B 2-Turn Fast Edge Pass ----------------
    m15 = AutoModelForCausalLM.from_pretrained(HOST_1P5B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    m15.eval()
    for p in m15.parameters():
        p.requires_grad_(False)
    quantize_spine_asym_4bit_inplace(m15, 64)
    n15 = len(m15.model.layers)
    full15 = {0, 4, 8, 12, 16, 20, 24, n15 - 1}
    for i in range(n15):
        m15.model.layers[i] = O1MaskWrapper(m15.model.layers[i], sink=4, win=128, enabled=(i not in full15))

    emb15 = m15.get_input_embeddings()
    with torch.no_grad():
        Xtr_15 = F.normalize(torch.cat([torch.stack([F.normalize(emb15(tok(t, return_tensors="pt").input_ids.to(device)).float().mean(dim=1).squeeze(0), dim=0) for t in tr_txt]), Xtr_tf], dim=1), dim=1)
        Xev_15 = F.normalize(torch.cat([torch.stack([F.normalize(emb15(tok(t, return_tensors="pt").input_ids.to(device)).float().mean(dim=1).squeeze(0), dim=0) for t in ev_txt]), Xev_tf], dim=1), dim=1)
        W15 = fit_ridge(Xtr_15, ytr, len(ARMS), lam=0.005)

    p15_map = {
        "bug": "/tmp/rsi-3b-to-1p5b-r4.soma_cart",
        "rs_alg": "/tmp/rsi-rsalg-1p5b-gen1-r4.soma_cart",
        "py_alg": "/tmp/rsi-pyalg-1p5b-gen1-r4.soma_cart",
        "sql": "/tmp/rsi-sql-3b-to-1p5b-r4.soma_cart",
        "json": "/tmp/rsi-json-math-3b-to-1p5b-r4.soma_cart",
        "math": "/tmp/rsi-json-math-3b-to-1p5b-r4.soma_cart",
        "regex": "/tmp/rsi-regex-1p5b-gen1-r4.soma_cart" if Path("/tmp/rsi-regex-1p5b-gen1-r4.soma_cart").exists() else "/tmp/rsi-regex-3b-to-1p5b-r4.soma_cart",
        "bash": "/tmp/rsi-bash-3b-to-1p5b-r4.soma_cart",
        "c99": "/tmp/rsi-c99-3b-to-1p5b-r4.soma_cart",
        "awk": "/tmp/rsi-awk-1p5b-gen1-r4.soma_cart",
        "proto": "/tmp/rsi-proto-1p5b-gen1-r4.soma_cart",
        "graph_dp": "/tmp/rsi-graphdp-1p5b-gen1-r4.soma_cart",
        "num_c": "/tmp/rsi-numc-1p5b-gen1-r4.soma_cart",
        "sed": "/tmp/rsi-sed-1p5b-gen1-r4.soma_cart",
    }
    carts15 = {arm: load_soma_cart(p15_map[arm], device)[0] for arm in ARMS}
    keys15 = sorted(set().union(*[c.keys() for c in carts15.values()]))
    bw15 = {k: getattr(m15.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() for k in keys15}
    deltas15 = {}
    for arm in ARMS:
        apply_svd_guarded_hive(m15, bw15, [carts15[arm]], orthogonal=True)
        deltas15[arm] = {k: getattr(m15.model.layers[k[0]].layer.self_attn, k[1]).weight.detach() - bw15[k] for k in keys15}

    t_s1 = time.time()
    stage1_ok = 0
    s1_scores = {k: 0 for k in ARMS}
    tot_scores = {k: 0 for k in ARMS}
    escalated: List[Tuple[int, str]] = []
    active_arm = None
    calls_15b = 0
    with torch.no_grad():
        for idx, (true_idx, sys_p, usr_p, target, max_tok) in enumerate(eval_items):
            true_arm = ARMS[true_idx]
            pred_arm = ARMS[int((Xev_15[idx] @ W15).argmax().item())]
            if pred_arm != active_arm:
                for k, dw in deltas15[pred_arm].items():
                    getattr(m15.model.layers[k[0]].layer.self_attn, k[1]).weight.copy_(bw15[k] + dw)
                active_arm = pred_arm

            ids = tok(ev_txt[idx], return_tensors="pt").input_ids.to(device)
            out = m15.generate(ids, max_new_tokens=max_tok, do_sample=False, pad_token_id=tok.eos_token_id)
            raw = tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True)
            calls_15b += 1
            ok, err = verify(pred_arm, raw, target)
            if ok:
                stage1_ok += 1
                s1_scores[true_arm] += 1
                tot_scores[true_arm] += 1
                continue

            fb_txt = fmt(sys_p, f"{usr_p}\n\nPrevious attempt failed verification with:\n{err}\n\nFix it. Output ONLY valid raw output with zero markdown fences.")
            ids2 = tok(fb_txt, return_tensors="pt").input_ids.to(device)
            out2 = m15.generate(ids2, max_new_tokens=max_tok, do_sample=True, temperature=0.45, top_p=0.92, pad_token_id=tok.eos_token_id)
            raw2 = tok.decode(out2[0][ids2.shape[1]:], skip_special_tokens=True)
            calls_15b += 1
            ok2, err2 = verify(pred_arm, raw2, target)
            if ok2:
                stage1_ok += 1
                s1_scores[true_arm] += 1
                tot_scores[true_arm] += 1
            else:
                escalated.append((idx, err2))
    s1_s = time.time() - t_s1
    print(f"  [Stage 1: 0.80 GB 1.5B 2-Turn] Resolved={stage1_ok}/148 ({stage1_ok/148*100:.1f}%) | Calls={calls_15b} | Escalating={len(escalated)}/148 | {s1_s:.1f}s", flush=True)

    del m15, bw15, deltas15, carts15
    torch.cuda.empty_cache()

    # ---------------- STAGE 2: 1.55 GB 3B Escalation-Only Pass ----------------
    m3 = AutoModelForCausalLM.from_pretrained(HOST_3B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    m3.eval()
    for p in m3.parameters():
        p.requires_grad_(False)
    quantize_spine_asym_4bit_inplace(m3, 64)
    n3 = len(m3.model.layers)
    full3 = {0, 4, 8, 12, 16, 20, 24, 28, n3 - 1}
    for i in range(n3):
        m3.model.layers[i] = O1MaskWrapper(m3.model.layers[i], sink=4, win=128, enabled=(i not in full3))

    emb3 = m3.get_input_embeddings()
    with torch.no_grad():
        Xtr_3 = F.normalize(torch.cat([torch.stack([F.normalize(emb3(tok(t, return_tensors="pt").input_ids.to(device)).float().mean(dim=1).squeeze(0), dim=0) for t in tr_txt]), Xtr_tf], dim=1), dim=1)
        Xev_3 = F.normalize(torch.cat([torch.stack([F.normalize(emb3(tok(t, return_tensors="pt").input_ids.to(device)).float().mean(dim=1).squeeze(0), dim=0) for t in ev_txt]), Xev_tf], dim=1), dim=1)
        W3 = fit_ridge(Xtr_3, ytr, len(ARMS), lam=0.005)

    p3_bug = Path("/tmp/rsi-rust-gen3-r4.soma_cart") if Path("/tmp/rsi-rust-gen3-r4.soma_cart").exists() else Path("/tmp/rsi-monotone-gen1-r4.soma_cart")
    p3_map = {
        "bug": str(p3_bug),
        "cot": str(here / "cot-proxy-frontier-r4.soma_cart"),
        "rs_alg": "/tmp/rsi-polymath-gen1-r4.soma_cart",
        "py_alg": "/tmp/rsi-cross-lang-py-rs-r4.soma_cart",
        "sql": "/tmp/rsi-sql-gen1-r4.soma_cart",
        "json": "/tmp/rsi-json-gen1-r4.soma_cart",
        "math": "/tmp/rsi-math-gen1-r4.soma_cart",
        "regex": "/tmp/rsi-regex-gen1-r4.soma_cart",
        "bash": "/tmp/rsi-bash-gen1-r4.soma_cart",
        "c99": "/tmp/rsi-c99-gen1-r4.soma_cart",
        "awk": "/tmp/rsi-awk-gen1-r4.soma_cart",
        "proto": "/tmp/rsi-proto-gen1-r4.soma_cart",
        "graph_dp": "/tmp/rsi-graphdp-gen1-r4.soma_cart",
        "num_c": "/tmp/rsi-numc-gen1-r4.soma_cart",
        "sed": "/tmp/rsi-sed-gen1-r4.soma_cart",
    }
    carts3 = {k: load_soma_cart(v, device)[0] for k, v in p3_map.items()}
    keys3 = sorted(set().union(*[c.keys() for c in carts3.values()]))
    bw3 = {k: getattr(m3.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() for k in keys3}
    deltas3 = {}
    for arm in ARMS:
        c_list = [carts3["bug"], carts3["cot"]] if arm == "bug" else [carts3[arm]]
        apply_svd_guarded_hive(m3, bw3, c_list, orthogonal=True)
        deltas3[arm] = {k: getattr(m3.model.layers[k[0]].layer.self_attn, k[1]).weight.detach() - bw3[k] for k in keys3}

    t_s2 = time.time()
    stage2_ok = 0
    calls_3b = 0
    active_arm = None
    temps = {1: 0.0, 2: 0.45, 3: 0.70}
    with torch.no_grad():
        for idx, _prev_err in escalated:
            true_idx, sys_p, usr_p, target, max_tok = eval_items[idx]
            true_arm = ARMS[true_idx]
            pred_arm = ARMS[int((Xev_3[idx] @ W3).argmax().item())]
            if pred_arm != active_arm:
                for k, dw in deltas3[pred_arm].items():
                    getattr(m3.model.layers[k[0]].layer.self_attn, k[1]).weight.copy_(bw3[k] + dw)
                active_arm = pred_arm

            cur_err = ""
            for turn in range(1, 4):
                p_txt = ev_txt[idx] if turn == 1 else fmt(sys_p, f"{usr_p}\n\nPrevious attempt failed verification with:\n{cur_err}\n\nFix it. Output ONLY valid raw output with zero markdown fences.")
                ids = tok(p_txt, return_tensors="pt").input_ids.to(device)
                out = m3.generate(ids, max_new_tokens=max_tok, do_sample=(turn > 1), temperature=temps[turn] if turn > 1 else 1.0, top_p=0.92, pad_token_id=tok.eos_token_id)
                raw = tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True)
                calls_3b += 1
                ok, cur_err = verify(pred_arm, raw, target)
                if ok:
                    stage2_ok += 1
                    tot_scores[true_arm] += 1
                    break
    s2_s = time.time() - t_s2

    total_ok = stage1_ok + stage2_ok
    saved_pct = stage1_ok / 148.0 * 100.0
    verdict = "KEEP" if (saved_pct >= 70.0 and total_ok >= 137) else "KILL"
    elapsed = round(time.time() - t0, 2)
    print(f"\nWAVE 104 VERDICT: {verdict} | 1.5B={stage1_ok}/148 ({saved_pct:.1f}% 3B-bypass!) | 3B_rescued={stage2_ok}/{len(escalated)} ({calls_3b} calls) | Total={total_ok}/148 ({total_ok/148*100:.1f}%) | S1={s1_s:.1f}s S2={s2_s:.1f}s | {elapsed:.2f}s", flush=True)
    print(f"  Breakdown: {tot_scores}", flush=True)

    out_obj = {
        "wave": "wave104_14skill_cascade_148tasks",
        "hardware": hw,
        "stage1_1p5b_ok_148": stage1_ok,
        "stage1_1p5b_calls": calls_15b,
        "escalated_count": len(escalated),
        "stage2_3b_rescued": stage2_ok,
        "stage2_3b_calls": calls_3b,
        "cascade_total_148": total_ok,
        "calls_3b_bypassed_pct": round(saved_pct, 2),
        "stage1_breakdown": s1_scores,
        "total_breakdown": tot_scores,
        "stage1_s": round(s1_s, 2),
        "stage2_s": round(s2_s, 2),
        "verdict": verdict,
        "elapsed_s": elapsed,
    }
    Path("/tmp/wave104_cascade14_results.json").write_text(json.dumps(out_obj, indent=2))


if __name__ == "__main__":
    main()

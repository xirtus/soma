#!/usr/bin/env python3
"""experiment_wave118_qera_batched_15skill_cascade.py — Wave 118 Moonshot (`MB-278`):

Combines our 3 biggest Moonshot breakthroughs into the **15-Skill `158`-Task Cascade**:
  1. **Wave 115/116 `QERA` 4-Bit Spine Healing (`arXiv:2410.06040`)** on `0.80 GB 1.5B` (`-0.367%` Core PPL)
     + Wave 116's fresh `QERA+DoRA` `dsc` cartridge (`/tmp/rsi-dsc-qera-1p5b-r4.soma_cart`, `8/10`!).
  2. **Wave 110 `DoRA` Row-Norm Lock** on `1.5B` cartridge application.
  3. **Wave 113 Arm-Grouped Batched Generation** (`batch <= 16` per routed arm!) in Stage 1 & Stage 2,
     plus **Wave 112 `PLD-10`** in Stage 2 `3B`!
  - Keep Gate: `cascade_total >= 148/158 (93.7%+)` AND `elapsed_s <= 260.0s` (`>= 2.6x` faster than Wave 108's `686.97s`!).
"""
from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F
from sklearn.feature_extraction.text import TfidfVectorizer
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_gate  # noqa: E402
from experiment_mb079_r002_svd_guarded_10node_hive import apply_svd_guarded_hive  # noqa: E402
from experiment_omni_m3_voice_physicist_cartridge import HOST_3B  # noqa: E402
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import (  # noqa: E402
    O1MaskWrapper,
    ensure_rustc,
    quantize_spine_asym_4bit_inplace,
)
from experiment_wave24_rsi_3gen_and_fast_m5_target import RSI_RUST_SYS, RSI_TRAIN_16, RSI_UNSEEN_16  # noqa: E402
from experiment_wave29_hard_rust_algorithms_and_3b_to_1p5b_rsi import ALGO_SYS, ALGO_TRAIN_8, ALGO_UNSEEN_12  # noqa: E402
from experiment_wave35_cross_lang_python_rust_rsi import PY_SYS, PY_TRAIN_8, PY_UNSEEN_10  # noqa: E402
from experiment_wave39_sqlite_sql_zero_teacher_rsi import SQL_SYS, SQL_TRAIN_8, SQL_UNSEEN_10  # noqa: E402
from experiment_wave48_json_tooluse_rsi import JSON_SYS, JSON_TRAIN_8, JSON_UNSEEN_10  # noqa: E402
from experiment_wave51_concise_math_rsi import MATH_SYS, MATH_TRAIN_8, MATH_UNSEEN_10  # noqa: E402
from experiment_wave60_regex_zero_teacher_rsi import REGEX_SYS, REGEX_TRAIN_8, REGEX_UNSEEN_10  # noqa: E402
from experiment_wave64_bash_cli_zero_teacher_rsi import BASH_SYS, BASH_TRAIN_8, BASH_UNSEEN_10  # noqa: E402
from experiment_wave68_c99_systems_rsi import C_SYS, C_TRAIN_8, C_UNSEEN_10  # noqa: E402
from experiment_wave72_router_self_repair_and_hive_pack import fit_ridge  # noqa: E402
from experiment_wave80_awk_stream_rsi import AWK_SYS, AWK_TRAIN_8, AWK_UNSEEN_10  # noqa: E402
from experiment_wave84_binary_proto_c99_rsi import PROTO_SYS, PROTO_TRAIN_8, PROTO_UNSEEN_10  # noqa: E402
from experiment_wave90_graph_dp_python_rsi import GDP_SYS, GDP_TRAIN_8, GDP_UNSEEN_10  # noqa: E402
from experiment_wave95_numeric_dsp_c99_rsi import NUM_SYS, NUM_TRAIN_8, NUM_UNSEEN_10  # noqa: E402
from experiment_wave102_sed_stream_cli_rsi import SED_SYS, SED_TRAIN_8, SED_UNSEEN_10  # noqa: E402
from experiment_wave106_embedded_ds_c99_rsi import DSC_SYS, DSC_TRAIN_8, DSC_UNSEEN_10  # noqa: E402
from experiment_wave108_15skill_dual_bundle_and_cascade import ARMS, verify  # noqa: E402


def qera_heal_attn(model, tok, device) -> None:
    n_layers = len(model.model.layers)
    fp16_snap = {}
    for li in range(n_layers):
        sa = model.model.layers[li].self_attn
        for nm in ["q_proj", "k_proj", "v_proj", "o_proj"]:
            fp16_snap[(li, nm)] = getattr(sa, nm).weight.detach().clone()
    quantize_spine_asym_4bit_inplace(model, 64)
    full_set = {0, 4, 8, 12, 16, 20, 24, n_layers - 1}
    for i in range(n_layers):
        model.model.layers[i] = O1MaskWrapper(model.model.layers[i], sink=4, win=128, enabled=(i not in full_set))

    act_sq: Dict[tuple, torch.Tensor] = {}
    handles = []
    for li in range(n_layers):
        sa = model.model.layers[li].layer.self_attn
        for nm in ["q_proj", "k_proj", "v_proj", "o_proj"]:
            key = (li, nm)

            def make_h(k):
                def hook(_m, inp, _out):
                    x = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
                    cur = (x * x).mean(dim=0)
                    act_sq[k] = cur if k not in act_sq else (0.5 * act_sq[k] + 0.5 * cur)
                return hook

            handles.append(getattr(sa, nm).register_forward_hook(make_h(key)))

    dom_list = list(eval_gate.HELD_OUT_DOMAINS.values()) if isinstance(eval_gate.HELD_OUT_DOMAINS, dict) else list(eval_gate.HELD_OUT_DOMAINS)
    with torch.no_grad():
        for dom_txt in dom_list[:4]:
            model(tok(dom_txt, return_tensors="pt", truncation=True, max_length=256).input_ids.to(device))
    for h in handles:
        h.remove()

    with torch.no_grad():
        for (li, nm), w_fp16 in fp16_snap.items():
            mod = getattr(model.model.layers[li].layer.self_attn, nm)
            w_q4 = mod.weight.detach()
            err = (w_fp16 - w_q4).float()
            sx = act_sq[(li, nm)].clamp_min(1e-6).sqrt()
            U, S, V = torch.svd_lowrank(err * sx.unsqueeze(0), q=12, niter=2)
            heal = (U[:, :8] * S[:8].unsqueeze(0)) @ V[:, :8].t() * (1.0 / sx).unsqueeze(0)
            mod.weight.copy_((w_q4.float() + heal).to(w_q4.dtype))


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    here = Path(__file__).resolve().parent
    print("=" * 94)
    print(f"WAVE 118 `MB-278` QERA + DoRA + BATCHED 15-SKILL 158-TASK CASCADE on {hw}")
    print("=" * 94, flush=True)

    ensure_rustc()
    HOST_1P5B = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
    tok = AutoTokenizer.from_pretrained(HOST_1P5B)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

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
        + [(14, DSC_SYS, p) for p, _h in DSC_TRAIN_8]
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
        + [(14, DSC_SYS, p, h, 160) for p, h in DSC_UNSEEN_10]
    )
    n_total = len(eval_items)
    tr_txt = [fmt(s, u) for _c, s, u in train_items]
    ev_txt = [fmt(s, u) for _c, s, u, _t, _m in eval_items]
    ytr = torch.tensor([c for c, _s, _u in train_items], device=device)

    vec_tf = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
    Xtr_tf = torch.tensor(vec_tf.fit_transform(tr_txt).toarray(), device=device, dtype=torch.float32)
    Xev_tf = torch.tensor(vec_tf.transform(ev_txt).toarray(), device=device, dtype=torch.float32)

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
        "dsc": "/tmp/rsi-dsc-qera-1p5b-r4.soma_cart" if Path("/tmp/rsi-dsc-qera-1p5b-r4.soma_cart").exists() else "/tmp/rsi-dsc-1p5b-gen1-r4.soma_cart",
    }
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
        "dsc": "/tmp/rsi-dsc-gen1-r4.soma_cart",
    }

    # ---------------- STAGE 1: QERA + DoRA + Batched 0.80 GB 1.5B ----------------
    m15 = AutoModelForCausalLM.from_pretrained(HOST_1P5B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    m15.eval()
    qera_heal_attn(m15, tok, device)

    emb15 = m15.get_input_embeddings()
    with torch.no_grad():
        Xtr_15 = F.normalize(torch.cat([torch.stack([F.normalize(emb15(tok(t, return_tensors="pt").input_ids.to(device)).float().mean(dim=1).squeeze(0), dim=0) for t in tr_txt]), Xtr_tf], dim=1), dim=1)
        Xev_15 = F.normalize(torch.cat([torch.stack([F.normalize(emb15(tok(t, return_tensors="pt").input_ids.to(device)).float().mean(dim=1).squeeze(0), dim=0) for t in ev_txt]), Xev_tf], dim=1), dim=1)
        W15 = fit_ridge(Xtr_15, ytr, len(ARMS), lam=0.005)
        pred15 = (Xev_15 @ W15).argmax(dim=1).tolist()

    carts15 = {arm: load_soma_cart(p15_map[arm], device)[0] for arm in ARMS}
    keys15 = sorted(set().union(*[c.keys() for c in carts15.values()]))
    bw15 = {k: getattr(m15.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() for k in keys15}
    rn15 = {k: w.float().norm(dim=1, keepdim=True).clamp_min(1e-8) for k, w in bw15.items()}
    dora_w15 = {}
    for arm in ARMS:
        apply_svd_guarded_hive(m15, bw15, [carts15[arm]], orthogonal=True)
        dora_w15[arm] = {}
        for k in keys15:
            w_eff = getattr(m15.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().float()
            dora_w15[arm][k] = (rn15[k] * F.normalize(w_eff, dim=1, eps=1e-8)).to(bw15[k].dtype)

    t_s1 = time.time()
    by_arm15 = defaultdict(list)
    for idx, arm_i in enumerate(pred15):
        by_arm15[ARMS[arm_i]].append(idx)

    stage1_ok = 0
    s1_scores = {k: 0 for k in ARMS}
    tot_scores = {k: 0 for k in ARMS}
    escalated: List[Tuple[int, str]] = []
    calls_15b = 0
    with torch.no_grad():
        for arm, idxs in by_arm15.items():
            for k, w in dora_w15[arm].items():
                getattr(m15.model.layers[k[0]].layer.self_attn, k[1]).weight.copy_(w)
            max_t = max(eval_items[i][4] for i in idxs)
            enc = tok([ev_txt[i] for i in idxs], return_tensors="pt", padding=True).to(device)
            in_len = enc["input_ids"].shape[1]
            out = m15.generate(**enc, max_new_tokens=max_t, do_sample=False, pad_token_id=tok.eos_token_id)
            calls_15b += len(idxs)
            retry = []
            for row, idx in zip(out, idxs):
                raw = tok.decode(row[in_len:], skip_special_tokens=True)
                ok, err = verify(arm, raw, eval_items[idx][3])
                t_arm = ARMS[eval_items[idx][0]]
                if ok:
                    stage1_ok += 1
                    s1_scores[t_arm] += 1
                    tot_scores[t_arm] += 1
                else:
                    retry.append((idx, err))
            if retry:
                fb_txts = [fmt(eval_items[i][1], f"{eval_items[i][2]}\n\nPrevious attempt failed verification with:\n{err}\n\nFix it. Output ONLY valid raw output with zero markdown fences.") for i, err in retry]
                enc2 = tok(fb_txts, return_tensors="pt", padding=True).to(device)
                in_len2 = enc2["input_ids"].shape[1]
                out2 = m15.generate(**enc2, max_new_tokens=max_t, do_sample=True, temperature=0.45, top_p=0.92, pad_token_id=tok.eos_token_id)
                calls_15b += len(retry)
                for row2, (idx, _e) in zip(out2, retry):
                    raw2 = tok.decode(row2[in_len2:], skip_special_tokens=True)
                    ok2, err2 = verify(arm, raw2, eval_items[idx][3])
                    t_arm = ARMS[eval_items[idx][0]]
                    if ok2:
                        stage1_ok += 1
                        s1_scores[t_arm] += 1
                        tot_scores[t_arm] += 1
                    else:
                        escalated.append((idx, err2))
    s1_s = time.time() - t_s1
    print(f"  [Stage 1 Batched+QERA+DoRA] Resolved={stage1_ok}/{n_total} ({stage1_ok/n_total*100:.1f}%) | Escalating={len(escalated)} | {s1_s:.1f}s", flush=True)

    del m15, bw15, dora_w15, carts15
    torch.cuda.empty_cache()

    # ---------------- STAGE 2: Batched 1.55 GB 3B Escalation ----------------
    m3 = AutoModelForCausalLM.from_pretrained(HOST_3B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    m3.eval()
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

    carts3 = {name: load_soma_cart(p, device)[0] for name, p in p3_map.items()}
    keys3 = sorted(set().union(*[c.keys() for c in carts3.values()]))
    bw3 = {k: getattr(m3.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() for k in keys3}
    deltas3 = {}
    for arm in ARMS:
        c_list = [carts3["bug"], carts3["cot"]] if arm == "bug" else [carts3[arm]]
        apply_svd_guarded_hive(m3, bw3, c_list, orthogonal=True)
        deltas3[arm] = {k: getattr(m3.model.layers[k[0]].layer.self_attn, k[1]).weight.detach() - bw3[k] for k in keys3}

    t_s2 = time.time()
    by_arm3 = defaultdict(list)
    for idx, prev_err in escalated:
        pred_arm = ARMS[int((Xev_3[idx] @ W3).argmax().item())]
        by_arm3[pred_arm].append((idx, prev_err))

    stage2_ok = 0
    calls_3b = 0
    temps = {1: 0.0, 2: 0.45, 3: 0.65, 4: 0.80}
    with torch.no_grad():
        for arm, items_e in by_arm3.items():
            for k, dw in deltas3[arm].items():
                getattr(m3.model.layers[k[0]].layer.self_attn, k[1]).weight.copy_(bw3[k] + dw)
            active = list(items_e)
            for turn in range(1, 5):
                if not active:
                    break
                max_t = max(eval_items[i][4] for i, _e in active)
                if turn in (1, 4):
                    txts = [ev_txt[i] for i, _e in active]
                else:
                    txts = [fmt(eval_items[i][1], f"{eval_items[i][2]}\n\nPrevious attempt failed verification with:\n{err}\n\nFix it. Output ONLY valid raw output with zero markdown fences.") for i, err in active]
                enc = tok(txts, return_tensors="pt", padding=True).to(device)
                in_len = enc["input_ids"].shape[1]
                out = m3.generate(**enc, max_new_tokens=max_t, do_sample=(turn > 1), temperature=temps[turn] if turn > 1 else 1.0, top_p=0.92, pad_token_id=tok.eos_token_id)
                calls_3b += len(active)
                nxt = []
                for row, (idx, _e) in zip(out, active):
                    raw = tok.decode(row[in_len:], skip_special_tokens=True)
                    ok, cur_err = verify(arm, raw, eval_items[idx][3])
                    if ok:
                        stage2_ok += 1
                        tot_scores[ARMS[eval_items[idx][0]]] += 1
                    else:
                        nxt.append((idx, cur_err))
                active = nxt
    s2_s = time.time() - t_s2

    total_ok = stage1_ok + stage2_ok
    saved_pct = stage1_ok / float(n_total) * 100.0
    elapsed = round(time.time() - t0, 2)
    keep = (total_ok >= 148) and (elapsed <= 260.0)
    out_obj = {
        "wave": "wave118_qera_batched_15skill_cascade",
        "hardware": hw,
        "n_total": n_total,
        "stage1_1p5b_ok": stage1_ok,
        "stage1_1p5b_calls": calls_15b,
        "escalated_count": len(escalated),
        "stage2_3b_rescued": stage2_ok,
        "stage2_3b_calls": calls_3b,
        "cascade_total": total_ok,
        "calls_3b_bypassed_pct": round(saved_pct, 2),
        "stage1_breakdown": s1_scores,
        "total_breakdown": tot_scores,
        "stage1_s": round(s1_s, 2),
        "stage2_s": round(s2_s, 2),
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": elapsed,
    }
    Path("/tmp/wave118_cascade_results.json").write_text(json.dumps(out_obj, indent=2))
    print(f"\nWAVE 118 VERDICT: {out_obj['verdict']} | 1.5B={stage1_ok}/{n_total} ({saved_pct:.1f}%) | 3B_rescued={stage2_ok}/{len(escalated)} | Total={total_ok}/{n_total} ({total_ok/n_total*100:.1f}%) | {elapsed:.1f}s (vs 686.97s!)", flush=True)


if __name__ == "__main__":
    main()

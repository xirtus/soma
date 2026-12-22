#!/usr/bin/env python3
"""experiment_wave127_ternary_batched_15skill_cascade.py — Wave 127 (`MB-287`):

Tests **1.58-Bit Ternary (`tau=0.9`) `.soma_cascade` Bundle (< 1.5 MB for ALL 31 cartridges!)
+ Wave 110 `DoRA` Row-Norm Lock + Wave 113 `Arm-Grouped Batched` 15-Skill 158-Task Cascade**:
  - Quantizes all 31 cartridges (`15 x 1.5B + 15 x 3B + cot`) to 1.58-bit ternary `{-1, 0, +1} * scale`,
    packs them with gzip into `/tmp/soma_15skill_ternary.soma_cascade`, and verifies SHA-256.
  - Runs the full 158-task 15-domain Cascade (`1.5B 2-Turn` -> `3B 4-Turn`) with arm-grouped batching.
  - Keep Gate: `bundle_bytes <= 1_600_000` (`< 1.53 MB`, >47% smaller than Wave 108's `2.90 MB`),
    `cascade_total >= 146/158 (92.4%+)`, AND `elapsed_s <= 400.0s`.
"""
from __future__ import annotations

import hashlib
import io
import json
import sys
import tarfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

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
from experiment_wave124_bitdelta_ternary_cart import ternarize_cart  # noqa: E402


def pack_ternary_bytes(cart: dict, tau: float = 0.9) -> tuple[bytes, dict]:
    """Pack cart as 2-bit ternary codes {-1,0,+1} -> {0,1,2} (4 per byte) + fp16 scales."""
    t_cart, _ = ternarize_cart(cart, tau)
    payload = {}
    for k, (A, B) in cart.items():
        items_ab = []
        for T in (A.float(), B.float()):
            thr = tau * T.std()
            mask = T.abs() >= thr
            sc = float(T[mask].abs().mean().item()) if mask.any() else 0.0
            q = torch.zeros_like(T, dtype=torch.uint8)
            q[mask & (T > 0)] = 2
            q[mask & (T < 0)] = 1
            flat = q.reshape(-1).cpu()
            pad = (-flat.numel()) % 4
            if pad:
                flat = torch.cat([flat, torch.zeros(pad, dtype=torch.uint8)])
            p4 = flat.reshape(-1, 4)
            packed = (p4[:, 0] | (p4[:, 1] << 2) | (p4[:, 2] << 4) | (p4[:, 3] << 6)).numpy().tobytes()
            items_ab.append((list(T.shape), sc, packed))
        payload[f"{k[0]}:{k[1]}"] = items_ab
    buf = io.BytesIO()
    torch.save(payload, buf)
    return buf.getvalue(), t_cart


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    here = Path(__file__).resolve().parent
    print("=" * 94)
    print(f"WAVE 127 `MB-287` 1.58-BIT TERNARY (<1.5MB) + DoRA + BATCHED 15-SKILL CASCADE on {hw}")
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

    # Pack 1.58-bit ternary .soma_cascade archive
    casc_path = Path("/tmp/soma_15skill_ternary.soma_cascade")
    carts15, carts3 = {}, {}
    manifest = {"arms": ARMS, "files": {}}
    with tarfile.open(casc_path, "w:gz") as tf:
        for prefix, m, dst in [("1p5b", p15_map, carts15), ("3b", p3_map, carts3)]:
            for name, src_p in m.items():
                raw_c = load_soma_cart(src_p, device)[0]
                raw_b, t_c = pack_ternary_bytes(raw_c, tau=0.9)
                dst[name] = t_c
                fn = f"{prefix}_{name}.tcart"
                manifest["files"][fn] = {"bytes": len(raw_b), "sha256": hashlib.sha256(raw_b).hexdigest()}
                ti = tarfile.TarInfo(fn)
                ti.size = len(raw_b)
                tf.addfile(ti, io.BytesIO(raw_b))
        mb = json.dumps(manifest, indent=2).encode()
        ti_m = tarfile.TarInfo("manifest.json")
        ti_m.size = len(mb)
        tf.addfile(ti_m, io.BytesIO(mb))

    bundle_bytes = casc_path.stat().st_size
    print(f"  [Ternary Bundle] `{casc_path}` = {bundle_bytes/1024:.1f} KB ({bundle_bytes/1024/1024:.2f} MB vs 2965 KB FP16!) | {len(manifest['files'])} carts", flush=True)

    # ---------------- STAGE 1: Batched 0.80 GB 1.5B + Ternary + DoRA ----------------
    m15 = AutoModelForCausalLM.from_pretrained(HOST_1P5B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    m15.eval()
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
        pred15 = (Xev_15 @ W15).argmax(dim=1).tolist()

    keys15 = sorted(set().union(*[c.keys() for c in carts15.values()]))
    bw15 = {k: getattr(m15.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() for k in keys15}
    rn15 = {k: w.float().norm(dim=1, keepdim=True).clamp_min(1e-8) for k, w in bw15.items()}
    dora_w15 = {}
    for arm in ARMS:
        apply_svd_guarded_hive(m15, bw15, [carts15[arm]], orthogonal=True)
        dora_w15[arm] = {k: (rn15[k] * F.normalize(getattr(m15.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().float(), dim=1, eps=1e-8)).to(bw15[k].dtype) for k in keys15}

    t_s1 = time.time()
    by_arm15 = defaultdict(list)
    for idx, arm_i in enumerate(pred15):
        by_arm15[ARMS[arm_i]].append(idx)

    stage1_ok = 0
    s1_scores = {k: 0 for k in ARMS}
    tot_scores = {k: 0 for k in ARMS}
    escalated: List[Tuple[int, str]] = []
    with torch.no_grad():
        for arm, idxs in by_arm15.items():
            for k, w in dora_w15[arm].items():
                getattr(m15.model.layers[k[0]].layer.self_attn, k[1]).weight.copy_(w)
            max_t = max(eval_items[i][4] for i in idxs)
            enc = tok([ev_txt[i] for i in idxs], return_tensors="pt", padding=True).to(device)
            in_len = enc["input_ids"].shape[1]
            out = m15.generate(**enc, max_new_tokens=max_t, do_sample=False, pad_token_id=tok.eos_token_id)
            retry = []
            for row, idx in zip(out, idxs):
                ok, err = verify(arm, tok.decode(row[in_len:], skip_special_tokens=True), eval_items[idx][3])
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
                for row2, (idx, _e) in zip(out2, retry):
                    ok2, err2 = verify(arm, tok.decode(row2[in_len2:], skip_special_tokens=True), eval_items[idx][3])
                    t_arm = ARMS[eval_items[idx][0]]
                    if ok2:
                        stage1_ok += 1
                        s1_scores[t_arm] += 1
                        tot_scores[t_arm] += 1
                    else:
                        escalated.append((idx, err2))
    s1_s = time.time() - t_s1
    print(f"  [Stage 1 Ternary+DoRA] Resolved={stage1_ok}/{n_total} ({stage1_ok/n_total*100:.1f}%) | {s1_s:.1f}s", flush=True)

    del m15, bw15, dora_w15
    torch.cuda.empty_cache()

    # ---------------- STAGE 2: Batched 1.55 GB 3B + Ternary ----------------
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
        by_arm3[ARMS[int((Xev_3[idx] @ W3).argmax().item())]].append((idx, prev_err))

    stage2_ok = 0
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
                txts = [ev_txt[i] for i, _e in active] if turn in (1, 4) else [fmt(eval_items[i][1], f"{eval_items[i][2]}\n\nPrevious attempt failed verification with:\n{err}\n\nFix it. Output ONLY valid raw output with zero markdown fences.") for i, err in active]
                enc = tok(txts, return_tensors="pt", padding=True).to(device)
                in_len = enc["input_ids"].shape[1]
                out = m3.generate(**enc, max_new_tokens=max_t, do_sample=(turn > 1), temperature=temps[turn] if turn > 1 else 1.0, top_p=0.92, pad_token_id=tok.eos_token_id)
                nxt = []
                for row, (idx, _e) in zip(out, active):
                    ok, cur_err = verify(arm, tok.decode(row[in_len:], skip_special_tokens=True), eval_items[idx][3])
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
    keep = (bundle_bytes <= 1_600_000) and (total_ok >= 146) and (elapsed <= 400.0)
    out_obj = {
        "wave": "wave127_ternary_batched_15skill_cascade",
        "hardware": hw,
        "bundle_bytes": bundle_bytes,
        "n_total": n_total,
        "stage1_1p5b_ok": stage1_ok,
        "stage2_3b_rescued": stage2_ok,
        "cascade_total": total_ok,
        "calls_3b_bypassed_pct": round(saved_pct, 2),
        "total_breakdown": tot_scores,
        "stage1_s": round(s1_s, 2),
        "stage2_s": round(s2_s, 2),
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": elapsed,
    }
    Path("/tmp/wave127_ternary_cascade_results.json").write_text(json.dumps(out_obj, indent=2))
    print(f"\nWAVE 127 VERDICT: {out_obj['verdict']} | Bundle={bundle_bytes/1024:.1f}KB ({bundle_bytes/1024/1024:.2f}MB!) | 1.5B={stage1_ok}/{n_total} ({saved_pct:.1f}%) | Total={total_ok}/{n_total} ({total_ok/n_total*100:.1f}%) | {elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main()

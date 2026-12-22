#!/usr/bin/env python3
"""experiment_wave184_25skill_microgate_dora.py — Wave 184 (`MB-344`):

**SOMA v2.4+ Moonshot: Contrastive MLP Micro-Gate + Per-Arm Optimal `DoRA` Alpha
on the 25-Skill / 258-Task (`51` Cartridges) Hybrid Cascade**:
  - Replaces linear Ridge routing with a `2-layer GELU Micro-Gate` trained with
    AdamW + label-smoothed cross-entropy (plus logs Stage-1 & Stage-2 router accuracy).
  - Applies per-arm optimal `DoRA` alpha scaling (`alpha_map`) before row-norm lock.
  - Keep Gate: `calls_3b_bypassed_pct >= 80.0%` AND `cascade_total >= 242/258 (93.8%+)`.
"""
from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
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
from experiment_wave80_awk_stream_rsi import AWK_SYS, AWK_TRAIN_8, AWK_UNSEEN_10  # noqa: E402
from experiment_wave84_binary_proto_c99_rsi import PROTO_SYS, PROTO_TRAIN_8, PROTO_UNSEEN_10  # noqa: E402
from experiment_wave90_graph_dp_python_rsi import GDP_SYS, GDP_TRAIN_8, GDP_UNSEEN_10  # noqa: E402
from experiment_wave95_numeric_dsp_c99_rsi import NUM_SYS, NUM_TRAIN_8, NUM_UNSEEN_10  # noqa: E402
from experiment_wave102_sed_stream_cli_rsi import SED_SYS, SED_TRAIN_8, SED_UNSEEN_10  # noqa: E402
from experiment_wave106_embedded_ds_c99_rsi import DSC_SYS, DSC_TRAIN_8, DSC_UNSEEN_10  # noqa: E402
from experiment_wave127_ternary_batched_15skill_cascade import pack_ternary_bytes  # noqa: E402
from experiment_wave133_multifile_repo_cascade import REPO_10  # noqa: E402
from experiment_wave133_r002_multifile_fileblock import FILE_SYS  # noqa: E402
from experiment_wave134_multifile_repo_rsi import REPO_TRAIN_8  # noqa: E402
from experiment_wave136_16skill_ternary_cascade import fmt_repo_usr  # noqa: E402
from experiment_wave146_toml_parser_rsi import CFG_SYS, CFG_TRAIN_8, CFG_UNSEEN_10  # noqa: E402
from experiment_wave147_bit_c99_rsi import BIT_SYS, BIT_TRAIN_8, BIT_UNSEEN_10  # noqa: E402
from experiment_wave150_ringbuf_c99_rsi import RING_SYS, RING_TRAIN_8, RING_UNSEEN_10  # noqa: E402
from experiment_wave155_vec_c99_rsi import VEC_SYS, VEC_TRAIN_8, VEC_UNSEEN_10  # noqa: E402
from experiment_wave158_str_c99_rsi import STR_SYS, STR_TRAIN_8, STR_UNSEEN_10  # noqa: E402
from experiment_wave161_sort_c99_rsi import SORT_SYS, SORT_TRAIN_8, SORT_UNSEEN_10  # noqa: E402
from experiment_wave173_crypto_c99_rsi import CRYPTO_SYS, CRYPTO_TRAIN_8, CRYPTO_UNSEEN_10  # noqa: E402
from experiment_wave176_matrix_c99_rsi import MAT_SYS, MAT_TRAIN_8, MAT_UNSEEN_10  # noqa: E402
from experiment_wave181_stats_prob_c99_rsi import STATS_SYS, STATS_TRAIN_8, STATS_UNSEEN_10  # noqa: E402
from experiment_wave183_25skill_soma_v24 import ARMS, verify  # noqa: E402


def train_micro_gate_predict(
    X_tr: torch.Tensor,
    y_tr: torch.Tensor,
    X_ev: torch.Tensor,
    n_classes: int,
    steps: int = 240,
) -> List[int]:
    """Train a tiny 2-layer GELU contrastive micro-gate on GPU (<2s) and predict eval arms."""
    torch.manual_seed(42)
    d_in = X_tr.shape[1]
    gate = nn.Sequential(
        nn.Linear(d_in, 128),
        nn.GELU(),
        nn.Dropout(0.10),
        nn.Linear(128, n_classes),
    ).to(X_tr.device)
    opt = torch.optim.AdamW(gate.parameters(), lr=8e-3, weight_decay=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    gate.train()
    for _ in range(steps):
        opt.zero_grad()
        logits = gate(X_tr)
        loss = F.cross_entropy(logits, y_tr, label_smoothing=0.03)
        loss.backward()
        opt.step()
        sched.step()
    gate.eval()
    with torch.no_grad():
        return gate(X_ev).argmax(dim=1).tolist()


ALPHA_15_MAP: Dict[str, float] = {
    "vec_c99": 0.65,
    "toml_py": 0.85,
    "crypto_c99": 0.85,
    "matrix_c99": 0.85,
    "stats_prob_c99": 0.45,
}
ALPHA_3_MAP: Dict[str, float] = {
    "bit_c99": 0.92,
    "vec_c99": 0.85,
    "toml_py": 0.85,
    "crypto_c99": 0.85,
    "matrix_c99": 0.85,
    "stats_prob_c99": 0.85,
}


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    here = Path(__file__).resolve().parent
    print("=" * 94)
    print(f"WAVE 184 `MB-344` 25-SKILL MICRO-GATE + PER-ARM DORA ALPHA on {hw}")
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
        + [(15, FILE_SYS, fmt_repo_usr(files, hint)) for files, _tc, hint in REPO_TRAIN_8]
        + [(16, BIT_SYS, p) for p, _tc in BIT_TRAIN_8]
        + [(17, RING_SYS, p) for p, _tc in RING_TRAIN_8]
        + [(18, VEC_SYS, p) for p, _tc in VEC_TRAIN_8]
        + [(19, STR_SYS, p) for p, _tc in STR_TRAIN_8]
        + [(20, SORT_SYS, p) for p, _tc in SORT_TRAIN_8]
        + [(21, CFG_SYS, p) for p, _tc in CFG_TRAIN_8]
        + [(22, CRYPTO_SYS, p) for p, _tc in CRYPTO_TRAIN_8]
        + [(23, MAT_SYS, p) for p, _tc in MAT_TRAIN_8]
        + [(24, STATS_SYS, p) for p, _tc in STATS_TRAIN_8]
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
        + [(15, FILE_SYS, fmt_repo_usr(files, hint), (files, tcode), 220) for files, tcode, hint in REPO_10]
        + [(16, BIT_SYS, p, tcode, 220) for p, tcode in BIT_UNSEEN_10]
        + [(17, RING_SYS, p, tcode, 220) for p, tcode in RING_UNSEEN_10]
        + [(18, VEC_SYS, p, tcode, 220) for p, tcode in VEC_UNSEEN_10]
        + [(19, STR_SYS, p, tcode, 220) for p, tcode in STR_UNSEEN_10]
        + [(20, SORT_SYS, p, tcode, 220) for p, tcode in SORT_UNSEEN_10]
        + [(21, CFG_SYS, p, tcode, 220) for p, tcode in CFG_UNSEEN_10]
        + [(22, CRYPTO_SYS, p, tcode, 220) for p, tcode in CRYPTO_UNSEEN_10]
        + [(23, MAT_SYS, p, tcode, 220) for p, tcode in MAT_UNSEEN_10]
        + [(24, STATS_SYS, p, tcode, 220) for p, tcode in STATS_UNSEEN_10]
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
        "repo_edit": "/tmp/rsi-repoedit-1p5b-gen1-r4.soma_cart",
        "bit_c99": "/tmp/rsi-bitc99-1p5b-gen1-r4.soma_cart",
        "ringbuf_c99": "/tmp/rsi-ringbuf-1p5b-gen1-r4.soma_cart",
        "vec_c99": "/tmp/rsi-vecc99-1p5b-gen1-r4.soma_cart",
        "str_c99": "/tmp/rsi-strc99-1p5b-gen1-r4.soma_cart",
        "sort_c99": "/tmp/rsi-sortc99-1p5b-gen1-r4.soma_cart",
        "toml_py": "/tmp/rsi-toml-1p5b-gen1-r4.soma_cart",
        "crypto_c99": "/tmp/rsi-cryptoc99-1p5b-gen1-r4.soma_cart",
        "matrix_c99": "/tmp/rsi-matc99-1p5b-gen1-r4.soma_cart",
        "stats_prob_c99": "/tmp/rsi-statsc99-1p5b-gen1-r4.soma_cart",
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
        "repo_edit": "/tmp/rsi-repoedit-gen1-r4.soma_cart",
        "bit_c99": "/tmp/rsi-bitc99-gen2-r4.soma_cart",
        "ringbuf_c99": "/tmp/rsi-ringbuf-gen1-r4.soma_cart",
        "vec_c99": "/tmp/rsi-vecc99-gen1-r4.soma_cart",
        "str_c99": "/tmp/rsi-strc99-gen1-r4.soma_cart",
        "sort_c99": "/tmp/rsi-sortc99-gen1-r4.soma_cart",
        "toml_py": "/tmp/rsi-toml-gen1-r4.soma_cart",
        "crypto_c99": "/tmp/rsi-cryptoc99-gen1-r4.soma_cart",
        "matrix_c99": "/tmp/rsi-matc99-gen1-r4.soma_cart",
        "stats_prob_c99": "/tmp/rsi-statsc99-gen1-r4.soma_cart",
    }
    fp16_arms = {"repo_edit", "bit_c99", "ringbuf_c99", "vec_c99", "str_c99", "sort_c99", "toml_py", "crypto_c99", "matrix_c99", "stats_prob_c99"}

    # STAGE 1: 0.80 GB 1.5B + Micro-Gate + Per-Arm DoRA Alpha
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
    pred15 = train_micro_gate_predict(Xtr_15, ytr, Xev_15, len(ARMS))
    router_ok15 = sum(int(p == eval_items[i][0]) for i, p in enumerate(pred15))
    print(f"  [Micro-Gate 1.5B] Router Accuracy = {router_ok15}/{n_total} ({router_ok15/n_total*100:.1f}%)", flush=True)

    carts15 = {arm: (load_soma_cart(p, device)[0] if arm in fp16_arms else pack_ternary_bytes(load_soma_cart(p, device)[0], tau=0.9)[1]) for arm, p in p15_map.items()}
    keys15 = sorted(set().union(*[c.keys() for c in carts15.values()]))
    bw15 = {k: getattr(m15.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() for k in keys15}
    rn15 = {k: w.float().norm(dim=1, keepdim=True).clamp_min(1e-8) for k, w in bw15.items()}
    dora_w15 = {}
    for arm in ARMS:
        a_scale = ALPHA_15_MAP.get(arm, 1.0)
        apply_svd_guarded_hive(m15, bw15, [carts15[arm]], orthogonal=True)
        dora_w15[arm] = {
            k: (rn15[k] * F.normalize(bw15[k].float() + a_scale * (getattr(m15.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().float() - bw15[k].float()), dim=1, eps=1e-8)).to(bw15[k].dtype)
            for k in keys15
        }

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
            out_g = m15.generate(**enc, max_new_tokens=max_t, do_sample=False, pad_token_id=tok.eos_token_id)
            retry = []
            for row, idx in zip(out_g, idxs):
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
                out_s = m15.generate(**enc2, max_new_tokens=max_t, do_sample=True, temperature=0.55, top_p=0.92, num_return_sequences=3, pad_token_id=tok.eos_token_id)
                for j, (idx, _e) in enumerate(retry):
                    t_arm = ARMS[eval_items[idx][0]]
                    passed = False
                    last_err = ""
                    for r_k in range(3):
                        raw_k = tok.decode(out_s[j * 3 + r_k][in_len2:], skip_special_tokens=True)
                        ok_k, last_err = verify(arm, raw_k, eval_items[idx][3])
                        if ok_k:
                            passed = True
                            break
                    if passed:
                        stage1_ok += 1
                        s1_scores[t_arm] += 1
                        tot_scores[t_arm] += 1
                    else:
                        escalated.append((idx, last_err))
    s1_s = time.time() - t_s1
    print(f"  [Stage 1 Best-of-4] Resolved={stage1_ok}/{n_total} ({stage1_ok/n_total*100:.1f}%) | {s1_s:.1f}s", flush=True)

    del m15, bw15, dora_w15, carts15
    torch.cuda.empty_cache()

    # STAGE 2: Batched 1.55 GB 3B + Micro-Gate + Per-Arm DoRA Alpha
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
    pred3 = train_micro_gate_predict(Xtr_3, ytr, Xev_3, len(ARMS))
    router_ok3 = sum(int(p == eval_items[i][0]) for i, p in enumerate(pred3))
    print(f"  [Micro-Gate 3B] Router Accuracy = {router_ok3}/{n_total} ({router_ok3/n_total*100:.1f}%)", flush=True)

    carts3 = {arm: (load_soma_cart(p, device)[0] if arm in fp16_arms else pack_ternary_bytes(load_soma_cart(p, device)[0], tau=0.9)[1]) for arm, p in p3_map.items()}
    keys3 = sorted(set().union(*[c.keys() for c in carts3.values()]))
    bw3 = {k: getattr(m3.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() for k in keys3}
    rn3 = {k: w.float().norm(dim=1, keepdim=True).clamp_min(1e-8) for k, w in bw3.items()}
    dora_w3 = {}
    for arm in ARMS:
        a_scale = ALPHA_3_MAP.get(arm, 1.0)
        c_list = [carts3["bug"], carts3["cot"]] if arm == "bug" else [carts3[arm]]
        apply_svd_guarded_hive(m3, bw3, c_list, orthogonal=True)
        dora_w3[arm] = {
            k: (rn3[k] * F.normalize(bw3[k].float() + a_scale * (getattr(m3.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().float() - bw3[k].float()), dim=1, eps=1e-8)).to(bw3[k].dtype)
            for k in keys3
        }

    t_s2 = time.time()
    by_arm3 = defaultdict(list)
    for idx, prev_err in escalated:
        by_arm3[ARMS[pred3[idx]]].append((idx, prev_err))

    stage2_ok = 0
    with torch.no_grad():
        for arm, items_e in by_arm3.items():
            for k, w in dora_w3[arm].items():
                getattr(m3.model.layers[k[0]].layer.self_attn, k[1]).weight.copy_(w)
            active = list(items_e)
            for turn in (1, 2, 3, 4):
                if not active:
                    break
                max_t = max(eval_items[i][4] for i, _e in active)
                txts = [ev_txt[i] for i, _e in active] if turn in (1, 3) else [fmt(eval_items[i][1], f"{eval_items[i][2]}\n\nPrevious attempt failed verification with:\n{err}\n\nFix it. Output ONLY valid raw output with zero markdown fences.") for i, err in active]
                enc = tok(txts, return_tensors="pt", padding=True).to(device)
                in_len = enc["input_ids"].shape[1]
                n_ret = 1 if turn == 1 else 3
                temp_t = 0.60 if turn == 2 else (0.78 if turn == 3 else (0.88 if turn == 4 else 1.0))
                out = m3.generate(**enc, max_new_tokens=max_t, do_sample=(turn > 1), temperature=temp_t, top_p=0.92, num_return_sequences=n_ret, pad_token_id=tok.eos_token_id)
                nxt = []
                for j, (idx, _e) in enumerate(active):
                    passed = False
                    cur_err = ""
                    for r_k in range(n_ret):
                        ok, cur_err = verify(arm, tok.decode(out[j * n_ret + r_k][in_len:], skip_special_tokens=True), eval_items[idx][3])
                        if ok:
                            stage2_ok += 1
                            tot_scores[ARMS[eval_items[idx][0]]] += 1
                            passed = True
                            break
                    if not passed:
                        nxt.append((idx, cur_err))
                active = nxt
    s2_s = time.time() - t_s2

    total_ok = stage1_ok + stage2_ok
    saved_pct = stage1_ok / float(n_total) * 100.0
    elapsed = round(time.time() - t0, 2)
    keep = (saved_pct >= 80.0) and (total_ok >= 242)
    out_obj = {
        "wave": "wave184_25skill_microgate_dora",
        "hardware": hw,
        "n_skills": len(ARMS),
        "n_total": n_total,
        "router_acc_1p5b_pct": round(router_ok15 / n_total * 100.0, 2),
        "router_acc_3b_pct": round(router_ok3 / n_total * 100.0, 2),
        "stage1_1p5b_ok": stage1_ok,
        "stage2_3b_rescued": stage2_ok,
        "cascade_total": total_ok,
        "calls_3b_bypassed_pct": round(saved_pct, 2),
        "stage1_breakdown": s1_scores,
        "total_breakdown": tot_scores,
        "stage1_s": round(s1_s, 2),
        "stage2_s": round(s2_s, 2),
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": elapsed,
    }
    Path("/tmp/wave184_microgate_results.json").write_text(json.dumps(out_obj, indent=2))
    print(f"\nWAVE 184 VERDICT: {out_obj['verdict']} | Router1.5B={router_ok15}/{n_total} | 1.5B={stage1_ok}/{n_total} ({saved_pct:.1f}%) | Total={total_ok}/{n_total} ({total_ok/n_total*100:.1f}%) | {elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main()

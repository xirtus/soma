#!/usr/bin/env python3
"""experiment_wave185_25skill_router_moonshot.py — Wave 185 (`MB-345`):

Fast (~30s) **25-Way Router Moonshot** on `0.80 GB 1.5B` + `1.55 GB 3B`:
  - Compares 4 routing architectures on all `258` unseen tasks across `25` skills:
    1. `ridge_baseline`: Mean token embedding + char_wb TF-IDF + Ridge (`lam=0.005`)
    2. `dual_tfidf_ridge`: Separate System-Prompt TF-IDF + User-Prompt Dual (word+char) TF-IDF + Mean Emb + Ridge
    3. `last_hidden_ridge`: Last-token hidden state from 1.5B + Dual TF-IDF + Ridge
    4. `hybrid_ensemble`: Cosine-normalized Ridge + 2-layer GELU Micro-Gate ensemble
  - Keep Gate: `best_router_acc_pct >= 98.0%` (`>= 253/258`).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.feature_extraction.text import TfidfVectorizer
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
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
from experiment_wave183_25skill_soma_v24 import ARMS  # noqa: E402


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"WAVE 185 `MB-345` 25-WAY ROUTER MOONSHOT (258 UNSEEN TASKS) on {hw}")
    print("=" * 94, flush=True)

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
    eval_items: List[Tuple[int, str, str]] = (
        [(0, RSI_RUST_SYS, p) for _tid, p, _h in RSI_UNSEEN_16]
        + [(1, ALGO_SYS, p) for p, _h in ALGO_UNSEEN_12]
        + [(2, PY_SYS, p) for p, _h in PY_UNSEEN_10]
        + [(3, SQL_SYS, p) for p, _e in SQL_UNSEEN_10]
        + [(4, JSON_SYS, p) for p, _c in JSON_UNSEEN_10]
        + [(5, MATH_SYS, p) for p, _v in MATH_UNSEEN_10]
        + [(6, REGEX_SYS, p) for p, _p, _n in REGEX_UNSEEN_10]
        + [(7, BASH_SYS, p) for p, _f, _e in BASH_UNSEEN_10]
        + [(8, C_SYS, p) for p, _h in C_UNSEEN_10]
        + [(9, AWK_SYS, p) for p, _fl, _si, _ex in AWK_UNSEEN_10]
        + [(10, PROTO_SYS, p) for p, _h in PROTO_UNSEEN_10]
        + [(11, GDP_SYS, p) for p, _h in GDP_UNSEEN_10]
        + [(12, NUM_SYS, p) for p, _h in NUM_UNSEEN_10]
        + [(13, SED_SYS, p) for p, _fl, _si, _ex in SED_UNSEEN_10]
        + [(14, DSC_SYS, p) for p, _h in DSC_UNSEEN_10]
        + [(15, FILE_SYS, fmt_repo_usr(files, hint)) for files, _tc, hint in REPO_10]
        + [(16, BIT_SYS, p) for p, _tc in BIT_UNSEEN_10]
        + [(17, RING_SYS, p) for p, _tc in RING_UNSEEN_10]
        + [(18, VEC_SYS, p) for p, _tc in VEC_UNSEEN_10]
        + [(19, STR_SYS, p) for p, _tc in STR_UNSEEN_10]
        + [(20, SORT_SYS, p) for p, _tc in SORT_UNSEEN_10]
        + [(21, CFG_SYS, p) for p, _tc in CFG_UNSEEN_10]
        + [(22, CRYPTO_SYS, p) for p, _tc in CRYPTO_UNSEEN_10]
        + [(23, MAT_SYS, p) for p, _tc in MAT_UNSEEN_10]
        + [(24, STATS_SYS, p) for p, _tc in STATS_UNSEEN_10]
    )
    n_total = len(eval_items)
    ytr = torch.tensor([c for c, _s, _u in train_items], device=device)
    yev = [c for c, _s, _u in eval_items]

    tr_txt = [fmt(s, u) for _c, s, u in train_items]
    ev_txt = [fmt(s, u) for _c, s, u in eval_items]
    tr_sys = [s for _c, s, _u in train_items]
    ev_sys = [s for _c, s, _u in eval_items]
    tr_usr = [u for _c, _s, u in train_items]
    ev_usr = [u for _c, _s, u in eval_items]

    vec_char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
    Xtr_c = torch.tensor(vec_char.fit_transform(tr_txt).toarray(), device=device, dtype=torch.float32)
    Xev_c = torch.tensor(vec_char.transform(ev_txt).toarray(), device=device, dtype=torch.float32)

    vec_sys = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
    Xtr_sys = torch.tensor(vec_sys.fit_transform(tr_sys).toarray(), device=device, dtype=torch.float32)
    Xev_sys = torch.tensor(vec_sys.transform(ev_sys).toarray(), device=device, dtype=torch.float32)

    vec_usr_w = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True, token_pattern=r"[A-Za-z0-9_]+")
    Xtr_uw = torch.tensor(vec_usr_w.fit_transform(tr_usr).toarray(), device=device, dtype=torch.float32)
    Xev_uw = torch.tensor(vec_usr_w.transform(ev_usr).toarray(), device=device, dtype=torch.float32)

    vec_usr_c = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
    Xtr_uc = torch.tensor(vec_usr_c.fit_transform(tr_usr).toarray(), device=device, dtype=torch.float32)
    Xev_uc = torch.tensor(vec_usr_c.transform(ev_usr).toarray(), device=device, dtype=torch.float32)

    m15 = AutoModelForCausalLM.from_pretrained(HOST_1P5B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    m15.eval()
    emb15 = m15.get_input_embeddings()
    with torch.no_grad():
        Etr_m = torch.stack([F.normalize(emb15(tok(t, return_tensors="pt").input_ids.to(device)).float().mean(dim=1).squeeze(0), dim=0) for t in tr_txt])
        Eev_m = torch.stack([F.normalize(emb15(tok(t, return_tensors="pt").input_ids.to(device)).float().mean(dim=1).squeeze(0), dim=0) for t in ev_txt])

        # Batched last-token hidden state from 1.5B
        def get_last_hidden(texts: List[str], bs: int = 32) -> torch.Tensor:
            hs = []
            for i in range(0, len(texts), bs):
                enc = tok(texts[i : i + bs], return_tensors="pt", padding=True).to(device)
                out = m15(**enc, output_hidden_states=True)
                hs.append(F.normalize(out.hidden_states[-1][:, -1, :].float(), dim=1))
            return torch.cat(hs, dim=0)

        Htr = get_last_hidden(tr_txt)
        Hev = get_last_hidden(ev_txt)

    def score(preds: List[int]) -> Tuple[int, float]:
        ok = sum(int(p == y) for p, y in zip(preds, yev))
        return ok, round(ok / n_total * 100.0, 2)

    # 1. Baseline Ridge
    Xtr_1 = F.normalize(torch.cat([Etr_m, Xtr_c], dim=1), dim=1)
    Xev_1 = F.normalize(torch.cat([Eev_m, Xev_c], dim=1), dim=1)
    W1 = fit_ridge(Xtr_1, ytr, len(ARMS), lam=0.005)
    p1 = (Xev_1 @ W1).argmax(dim=1).tolist()
    ok1, acc1 = score(p1)

    # 2. Dual-View TF-IDF + Mean Emb Ridge (user-weighted + sys-weighted)
    Xtr_2 = F.normalize(torch.cat([Etr_m, 1.5 * Xtr_sys, 1.5 * Xtr_uw, 1.2 * Xtr_uc], dim=1), dim=1)
    Xev_2 = F.normalize(torch.cat([Eev_m, 1.5 * Xev_sys, 1.5 * Xev_uw, 1.2 * Xev_uc], dim=1), dim=1)
    W2 = fit_ridge(Xtr_2, ytr, len(ARMS), lam=0.005)
    p2 = (Xev_2 @ W2).argmax(dim=1).tolist()
    ok2, acc2 = score(p2)

    # 3. Last-Hidden + Dual-View TF-IDF Ridge
    Xtr_3 = F.normalize(torch.cat([Htr, Etr_m, 1.5 * Xtr_sys, 1.5 * Xtr_uw, 1.2 * Xtr_uc], dim=1), dim=1)
    Xev_3 = F.normalize(torch.cat([Hev, Eev_m, 1.5 * Xev_sys, 1.5 * Xev_uw, 1.2 * Xev_uc], dim=1), dim=1)
    W3 = fit_ridge(Xtr_3, ytr, len(ARMS), lam=0.005)
    p3 = (Xev_3 @ W3).argmax(dim=1).tolist()
    ok3, acc3 = score(p3)

    # 4. Hybrid Ensemble (Ridge + 2-layer GELU Micro-Gate on Dual-View + Last-Hidden)
    torch.manual_seed(42)
    gate = nn.Sequential(nn.Linear(Xtr_3.shape[1], 128), nn.GELU(), nn.Dropout(0.10), nn.Linear(128, len(ARMS))).to(device)
    opt = torch.optim.AdamW(gate.parameters(), lr=8e-3, weight_decay=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=240)
    gate.train()
    for _ in range(240):
        opt.zero_grad()
        loss = F.cross_entropy(gate(Xtr_3), ytr, label_smoothing=0.03)
        loss.backward()
        opt.step()
        sched.step()
    gate.eval()
    with torch.no_grad():
        logits_mlp = F.softmax(gate(Xev_3), dim=1)
        logits_rdg = F.softmax((Xev_3 @ W3) * 12.0, dim=1)
        p4 = (0.5 * logits_mlp + 0.5 * logits_rdg).argmax(dim=1).tolist()
    ok4, acc4 = score(p4)

    # Also check user-only (no system prompt) Dual TF-IDF + Last-Hidden!
    Xtr_u = F.normalize(torch.cat([Htr, 1.5 * Xtr_uw, 1.2 * Xtr_uc], dim=1), dim=1)
    Xev_u = F.normalize(torch.cat([Hev, 1.5 * Xev_uw, 1.2 * Xev_uc], dim=1), dim=1)
    Wu = fit_ridge(Xtr_u, ytr, len(ARMS), lam=0.005)
    pu = (Xev_u @ Wu).argmax(dim=1).tolist()
    oku, accu = score(pu)

    best_acc = max(acc1, acc2, acc3, acc4)
    out = {
        "wave": "wave185_25skill_router_moonshot",
        "hardware": hw,
        "n_skills": len(ARMS),
        "n_total": n_total,
        "ridge_baseline": {"ok": ok1, "acc_pct": acc1},
        "dual_tfidf_ridge": {"ok": ok2, "acc_pct": acc2},
        "last_hidden_dual_ridge": {"ok": ok3, "acc_pct": acc3},
        "hybrid_ensemble": {"ok": ok4, "acc_pct": acc4},
        "user_only_last_hidden": {"ok": oku, "acc_pct": accu},
        "best_acc_pct": best_acc,
        "verdict": "KEEP" if best_acc >= 98.0 else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave185_router_results.json").write_text(json.dumps(out, indent=2))
    print(f"  1. ridge_baseline        : {ok1}/{n_total} ({acc1:.2f}%)")
    print(f"  2. dual_tfidf_ridge      : {ok2}/{n_total} ({acc2:.2f}%)")
    print(f"  3. last_hidden_dual_ridge: {ok3}/{n_total} ({acc3:.2f}%)")
    print(f"  4. hybrid_ensemble       : {ok4}/{n_total} ({acc4:.2f}%)")
    print(f"  5. user_only_last_hidden : {oku}/{n_total} ({accu:.2f}%)")
    print(f"\nWAVE 185 VERDICT: {out['verdict']} | Best={best_acc:.2f}% | {out['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

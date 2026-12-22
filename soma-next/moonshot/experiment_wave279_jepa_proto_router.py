#!/usr/bin/env python3
"""experiment_wave279_jepa_proto_router.py — Wave 279 (`MB_JEPA_PROTO`):

**360-JEPA-P Moonshot #2: Prototype-CE (`K=256`, iBOT Centering `m=0.95`, `tau_T=0.04, tau_S=0.1`)
vs. 3-View TF-IDF Ridge Routing on all 41 SOMA Skills / 418 Unseen Tasks**:
  - Adapts 360°-JEPA-P's prototype head (`d -> 2048 -> GELU -> 256` with EMA target +
    online centering) onto frozen `0.80 GB 1.5B` last-token hidden states.
  - Compares 41-way unseen-task routing Top-1 accuracy across:
    1) Baseline 3-View TF-IDF Ridge (`X_sys + X_uw + X_uc`)
    2) 360-JEPA-P Prototype-CE Latent Probe (`Z_proto`)
    3) Hybrid (`TF-IDF + Z_proto`)
  - Keep Gate: `hybrid_or_proto_top1 > tfidf_top1 + 1.0%` AND `elapsed_s <= 300`.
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
from experiment_wave187_hash_bloom_c99_rsi import HASH_SYS, HASH_TRAIN_8, HASH_UNSEEN_10  # noqa: E402
from experiment_wave196_fixed_q16_c99_rsi import Q16_SYS, Q16_TRAIN_8, Q16_UNSEEN_10  # noqa: E402
from experiment_wave199_endian_pack_c99_rsi import END_SYS, END_TRAIN_8, END_UNSEEN_10  # noqa: E402
from experiment_wave202_interval_sched_c99_rsi import INTV_SYS, INTV_TRAIN_8, INTV_UNSEEN_10  # noqa: E402
from experiment_wave207_arena_alloc_c99_rsi import ARENA_SYS, ARENA_TRAIN_8, ARENA_UNSEEN_10  # noqa: E402
from experiment_wave213_math_int_c99_rsi import MI_SYS, MI_TRAIN_8, MI_UNSEEN_10  # noqa: E402
from experiment_wave217_simd_swar_c99_rsi import SWAR_SYS, SWAR_TRAIN_8, SWAR_UNSEEN_10  # noqa: E402
from experiment_wave220_graph_bfs_c99_rsi import GRAPH_SYS, GRAPH_TRAIN_8, GRAPH_UNSEEN_10  # noqa: E402
from experiment_wave247_codec_c99_rsi import CODEC_SYS, CODEC_TRAIN_8, CODEC_UNSEEN_10  # noqa: E402
from experiment_wave250_parse_lex_c99_rsi import LEX_SYS, LEX_TRAIN_8, LEX_UNSEEN_10  # noqa: E402
from experiment_wave255_pid_ctrl_c99_rsi import PID_SYS, PID_TRAIN_8, PID_UNSEEN_10  # noqa: E402
from experiment_wave260_dsp_filter_c99_rsi import DSP_SYS, DSP_TRAIN_8, DSP_UNSEEN_10  # noqa: E402
from experiment_wave265_physics_sim_c99_rsi import PHYS_SYS, PHYS_TRAIN_8, PHYS_UNSEEN_10  # noqa: E402
from experiment_wave269_queue_stack_c99_rsi import QS_SYS, QS_TRAIN_8, QS_UNSEEN_10  # noqa: E402
from experiment_wave272_color_pixel_c99_rsi import PIX_SYS, PIX_TRAIN_8, PIX_UNSEEN_10  # noqa: E402
from experiment_wave275_dsu_graph_c99_rsi import DSU_SYS, DSU_TRAIN_8, DSU_UNSEEN_10  # noqa: E402
from experiment_wave277_soma_v43_ternary_41skill import ARMS  # noqa: E402


class ProtoHead(nn.Module):
    """360-JEPA-P prototype head: d_in -> 2048 -> GELU -> K prototypes."""

    def __init__(self, d_in: int, k_proto: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, 2048),
            nn.GELU(),
            nn.Linear(2048, k_proto, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(F.layer_norm(x, (x.shape[-1],)))


def build_41_datasets():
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
        + [(25, HASH_SYS, p) for p, _tc in HASH_TRAIN_8]
        + [(26, Q16_SYS, p) for p, _tc in Q16_TRAIN_8]
        + [(27, END_SYS, p) for p, _tc in END_TRAIN_8]
        + [(28, INTV_SYS, p) for p, _tc in INTV_TRAIN_8]
        + [(29, ARENA_SYS, p) for p, _tc in ARENA_TRAIN_8]
        + [(30, MI_SYS, p) for p, _tc in MI_TRAIN_8]
        + [(31, SWAR_SYS, p) for p, _tc in SWAR_TRAIN_8]
        + [(32, GRAPH_SYS, p) for p, _tc in GRAPH_TRAIN_8]
        + [(33, CODEC_SYS, p) for p, _tc in CODEC_TRAIN_8]
        + [(34, LEX_SYS, p) for p, _tc in LEX_TRAIN_8]
        + [(35, PID_SYS, p) for p, _tc in PID_TRAIN_8]
        + [(36, DSP_SYS, p) for p, _tc in DSP_TRAIN_8]
        + [(37, PHYS_SYS, p) for p, _tc in PHYS_TRAIN_8]
        + [(38, QS_SYS, p) for p, _tc in QS_TRAIN_8]
        + [(39, PIX_SYS, p) for p, _tc in PIX_TRAIN_8]
        + [(40, DSU_SYS, p) for p, _tc in DSU_TRAIN_8]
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
        + [(25, HASH_SYS, p) for p, _tc in HASH_UNSEEN_10]
        + [(26, Q16_SYS, p) for p, _tc in Q16_UNSEEN_10]
        + [(27, END_SYS, p) for p, _tc in END_UNSEEN_10]
        + [(28, INTV_SYS, p) for p, _tc in INTV_UNSEEN_10]
        + [(29, ARENA_SYS, p) for p, _tc in ARENA_UNSEEN_10]
        + [(30, MI_SYS, p) for p, _tc in MI_UNSEEN_10]
        + [(31, SWAR_SYS, p) for p, _tc in SWAR_UNSEEN_10]
        + [(32, GRAPH_SYS, p) for p, _tc in GRAPH_UNSEEN_10]
        + [(33, CODEC_SYS, p) for p, _tc in CODEC_UNSEEN_10]
        + [(34, LEX_SYS, p) for p, _tc in LEX_UNSEEN_10]
        + [(35, PID_SYS, p) for p, _tc in PID_UNSEEN_10]
        + [(36, DSP_SYS, p) for p, _tc in DSP_UNSEEN_10]
        + [(37, PHYS_SYS, p) for p, _tc in PHYS_UNSEEN_10]
        + [(38, QS_SYS, p) for p, _tc in QS_UNSEEN_10]
        + [(39, PIX_SYS, p) for p, _tc in PIX_UNSEEN_10]
        + [(40, DSU_SYS, p) for p, _tc in DSU_UNSEEN_10]
    )
    return train_items, eval_items


@torch.no_grad()
def extract_hidden(model, tok, txts: List[str], device: torch.device, batch_size: int = 16) -> torch.Tensor:
    outs = []
    for i in range(0, len(txts), batch_size):
        enc = tok(txts[i : i + batch_size], return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)
        res = model(**enc, output_hidden_states=True)
        # Last token (right-most non-pad because left padding is set)
        h = res.hidden_states[-1][:, -1, :].float()
        outs.append(h)
    return torch.cat(outs, dim=0)


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"WAVE 279 `MB_JEPA_PROTO`: 360-JEPA-P PROTOTYPE-CE vs TF-IDF RIDGE (41 SKILLS) on {hw}")
    print("=" * 94, flush=True)

    HOST_1P5B = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
    tok = AutoTokenizer.from_pretrained(HOST_1P5B)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    def fmt(s: str, u: str) -> str:
        return tok.apply_chat_template([{"role": "system", "content": s}, {"role": "user", "content": u}], tokenize=False, add_generation_prompt=True)

    train_items, eval_items = build_41_datasets()
    ytr = torch.tensor([c for c, _s, _u in train_items], device=device)
    yev = torch.tensor([c for c, _s, _u in eval_items], device=device)

    # 1) Baseline 3-view TF-IDF Ridge (also test user-only routing!)
    tr_sys = [s for _c, s, _u in train_items]
    ev_sys = [s for _c, s, _u in eval_items]
    tr_usr = [u for _c, _s, u in train_items]
    ev_usr = [u for _c, _s, u in eval_items]

    vec_sys = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
    Xtr_sys = torch.tensor(vec_sys.fit_transform(tr_sys).toarray(), device=device, dtype=torch.float32)
    Xev_sys = torch.tensor(vec_sys.transform(ev_sys).toarray(), device=device, dtype=torch.float32)

    vec_uw = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True, token_pattern=r"[A-Za-z0-9_]+")
    Xtr_uw = torch.tensor(vec_uw.fit_transform(tr_usr).toarray(), device=device, dtype=torch.float32)
    Xev_uw = torch.tensor(vec_uw.transform(ev_usr).toarray(), device=device, dtype=torch.float32)

    vec_uc = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
    Xtr_uc = torch.tensor(vec_uc.fit_transform(tr_usr).toarray(), device=device, dtype=torch.float32)
    Xev_uc = torch.tensor(vec_uc.transform(ev_usr).toarray(), device=device, dtype=torch.float32)

    Xtr_tfidf_full = torch.cat([Xtr_sys, Xtr_uw, Xtr_uc], dim=1)
    Xev_tfidf_full = torch.cat([Xev_sys, Xev_uw, Xev_uc], dim=1)
    W_tfidf_full = fit_ridge(Xtr_tfidf_full, ytr, len(ARMS), lam=1.0)
    acc_tfidf_full = float(((Xev_tfidf_full @ W_tfidf_full).argmax(dim=1) == yev).float().mean().item() * 100.0)

    # Hard/realistic setting: User-prompt ONLY (no system prompt oracle leak!)
    Xtr_tfidf_usr = torch.cat([Xtr_uw, Xtr_uc], dim=1)
    Xev_tfidf_usr = torch.cat([Xev_uw, Xev_uc], dim=1)
    W_tfidf_usr = fit_ridge(Xtr_tfidf_usr, ytr, len(ARMS), lam=1.0)
    acc_tfidf_usr = float(((Xev_tfidf_usr @ W_tfidf_usr).argmax(dim=1) == yev).float().mean().item() * 100.0)
    print(f"  [Baseline TF-IDF] Full={acc_tfidf_full:.2f}% | User-Only={acc_tfidf_usr:.2f}%", flush=True)

    # 2) Extract 1.5B hidden states (User-Only prompt AND Full prompt)
    m15 = AutoModelForCausalLM.from_pretrained(HOST_1P5B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    m15.eval()
    Htr_usr = extract_hidden(m15, tok, [fmt("You are an expert software engineer.", u) for u in tr_usr], device)
    Hev_usr = extract_hidden(m15, tok, [fmt("You are an expert software engineer.", u) for u in ev_usr], device)
    del m15
    torch.cuda.empty_cache()

    W_raw_h = fit_ridge(F.normalize(Htr_usr, dim=-1), ytr, len(ARMS), lam=1.0)
    acc_raw_h_usr = float(((F.normalize(Hev_usr, dim=-1) @ W_raw_h).argmax(dim=1) == yev).float().mean().item() * 100.0)

    # 3) Train 360-JEPA-P Prototype-CE Head (K=256, EMA m=0.996, iBOT center m=0.95, tau_T=0.04, tau_S=0.1)
    d_in = Htr_usr.shape[1]
    k_proto = 256
    student = ProtoHead(d_in, k_proto).to(device)
    teacher = ProtoHead(d_in, k_proto).to(device)
    teacher.load_state_dict(student.state_dict())
    for p in teacher.parameters():
        p.requires_grad_(False)
    center = torch.zeros(1, k_proto, device=device)
    opt = torch.optim.AdamW(student.parameters(), lr=3e-4, weight_decay=0.04)

    # Self-supervised cross-view noise/dropout transport + Prototype-CE
    for step in range(240):
        idx = torch.randint(0, Htr_usr.shape[0], (64,), device=device)
        x = Htr_usr[idx]
        x_s = F.dropout(x, p=0.15, training=True) + 0.03 * torch.randn_like(x)
        x_t = x

        q_s = student(x_s)
        with torch.no_grad():
            t_logits = teacher(x_t)
            q_t = F.softmax((t_logits - center) / 0.04, dim=-1)
            center = 0.95 * center + 0.05 * t_logits.mean(dim=0, keepdim=True)

        log_q_s = F.log_softmax(q_s / 0.1, dim=-1)
        loss = -(q_t * log_q_s).sum(dim=-1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()

        with torch.no_grad():
            for ps, pt in zip(student.parameters(), teacher.parameters()):
                pt.data.mul_(0.996).add_(ps.data, alpha=0.004)

    with torch.no_grad():
        Ztr_proto = F.softmax(teacher(Htr_usr) / 0.1, dim=-1)
        Zev_proto = F.softmax(teacher(Hev_usr) / 0.1, dim=-1)

    W_proto_usr = fit_ridge(Ztr_proto, ytr, len(ARMS), lam=0.5)
    acc_proto_usr = float(((Zev_proto @ W_proto_usr).argmax(dim=1) == yev).float().mean().item() * 100.0)

    Xtr_hyb_usr = torch.cat([Xtr_tfidf_usr, Ztr_proto * 2.0, F.normalize(Htr_usr, dim=-1)], dim=1)
    Xev_hyb_usr = torch.cat([Xev_tfidf_usr, Zev_proto * 2.0, F.normalize(Hev_usr, dim=-1)], dim=1)
    W_hyb_usr = fit_ridge(Xtr_hyb_usr, ytr, len(ARMS), lam=1.0)
    acc_hyb_usr = float(((Xev_hyb_usr @ W_hyb_usr).argmax(dim=1) == yev).float().mean().item() * 100.0)

    elapsed = round(time.time() - t0, 2)
    keep = (acc_hyb_usr > acc_tfidf_usr + 1.0) and (elapsed <= 300.0)
    out = {
        "wave": "wave279_jepa_proto_router",
        "hardware": hw,
        "n_skills": len(ARMS),
        "n_eval": len(eval_items),
        "tfidf_full_top1_pct": round(acc_tfidf_full, 2),
        "tfidf_user_only_top1_pct": round(acc_tfidf_usr, 2),
        "raw_hidden_user_only_top1_pct": round(acc_raw_h_usr, 2),
        "jepa_proto_user_only_top1_pct": round(acc_proto_usr, 2),
        "hybrid_user_only_top1_pct": round(acc_hyb_usr, 2),
        "lift_pp": round(acc_hyb_usr - acc_tfidf_usr, 2),
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": elapsed,
    }
    Path("/tmp/wave279_jepa_proto_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 279 VERDICT: {out['verdict']} | TF-IDF(usr)={acc_tfidf_usr:.2f}% | RawH={acc_raw_h_usr:.2f}% | JEPA-P={acc_proto_usr:.2f}% | Hybrid={acc_hyb_usr:.2f}% ({out['lift_pp']:+.2f}pp) | {elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main()

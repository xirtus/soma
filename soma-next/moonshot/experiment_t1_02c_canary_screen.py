#!/usr/bin/env python3
"""experiment_wave338_soma_v412_ternary_44skill.py — Wave 338:

**SOMA v4.12-Ternary: stack the three 14B-teacher KEEP cartridges on v4.7**
  - sort_c99 (regenerated Wave 326 teacher cart, CRC32 0x52C3A1E0) alpha 0.35
  - dsu_graph_c99 14B teacher cartridge alpha 0.85
  - rle_hist_c99 14B teacher cartridge alpha 0.35
  - All other arms at v4.7 settings.
  - Packs `/tmp/soma_v412_ternary_44skill.soma_cascade`.
  - Keep Gate: stage1 >= 354/448, cascade_total >= 423/448, SHA-256 verified.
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
from experiment_wave187_hash_bloom_c99_rsi import HASH_SYS, HASH_TRAIN_8, HASH_UNSEEN_10  # noqa: E402
from experiment_wave196_fixed_q16_c99_rsi import Q16_SYS, Q16_TRAIN_8, Q16_UNSEEN_10  # noqa: E402
from experiment_wave198_27skill_soma_v26 import restore_missing_from_v25  # noqa: E402
from experiment_wave199_endian_pack_c99_rsi import END_SYS, END_TRAIN_8, END_UNSEEN_10  # noqa: E402
from experiment_wave202_interval_sched_c99_rsi import INTV_SYS, INTV_TRAIN_8, INTV_UNSEEN_10  # noqa: E402
from experiment_wave207_arena_alloc_c99_rsi import ARENA_SYS, ARENA_TRAIN_8, ARENA_UNSEEN_10  # noqa: E402
from experiment_wave213_math_int_c99_rsi import MI_SYS, MI_TRAIN_8, MI_UNSEEN_10  # noqa: E402
from experiment_wave217_simd_swar_c99_rsi import SWAR_SYS, SWAR_TRAIN_8, SWAR_UNSEEN_10  # noqa: E402
from experiment_wave220_graph_bfs_c99_rsi import GRAPH_SYS, GRAPH_TRAIN_8, GRAPH_UNSEEN_10  # noqa: E402
from experiment_wave247_codec_c99_rsi import CODEC_SYS, CODEC_TRAIN_8, CODEC_UNSEEN_10  # noqa: E402
from experiment_wave250_parse_lex_c99_rsi import LEX_SYS, LEX_TRAIN_8, LEX_UNSEEN_10  # noqa: E402
from experiment_wave252_soma_v37_ternary_35skill import (  # noqa: E402
    ALPHA_15_MAP as ALPHA_15_V37T,
    ARMS as ARMS_35,
    verify as verify_35,
)
from experiment_wave255_pid_ctrl_c99_rsi import PID_SYS, PID_TRAIN_8, PID_UNSEEN_10  # noqa: E402
from experiment_wave260_dsp_filter_c99_rsi import DSP_SYS, DSP_TRAIN_8, DSP_UNSEEN_10  # noqa: E402
from experiment_wave265_physics_sim_c99_rsi import PHYS_SYS, PHYS_TRAIN_8, PHYS_UNSEEN_10  # noqa: E402
from experiment_wave269_queue_stack_c99_rsi import QS_SYS, QS_TRAIN_8, QS_UNSEEN_10  # noqa: E402
from experiment_wave272_color_pixel_c99_rsi import PIX_SYS, PIX_TRAIN_8, PIX_UNSEEN_10  # noqa: E402
from experiment_wave275_dsu_graph_c99_rsi import DSU_SYS, DSU_TRAIN_8, DSU_UNSEEN_10  # noqa: E402
from experiment_wave286_rle_hist_c99_rsi import RLE_SYS, RLE_TRAIN_8, RLE_UNSEEN_10  # noqa: E402
from experiment_wave289_sparse_csr_c99_rsi import CSR_SYS, CSR_TRAIN_8, CSR_UNSEEN_10  # noqa: E402
from experiment_wave293_img_conv_c99_rsi import CONV_SYS, CONV_TRAIN_8, CONV_UNSEEN_10  # noqa: E402
from soma_v2_engine import pack_hybrid_cascade, verify_c99_fenced  # noqa: E402

ARMS = ARMS_35 + ["pid_ctrl_c99", "dsp_filter_c99", "physics_sim_c99", "queue_stack_c99", "color_pixel_c99", "dsu_graph_c99", "rle_hist_c99", "sparse_csr_c99", "img_conv_c99"]

ALPHA_15_MAP: Dict[str, float] = {
    **ALPHA_15_V37T,
    "pid_ctrl_c99": 0.35,
    "dsp_filter_c99": 0.35,
    "physics_sim_c99": 0.35,
    "queue_stack_c99": 1.05,
    "codec_c99": 1.05,
    "str_c99": 0.95,
    "rle_hist_c99": 0.35,
    "sparse_csr_c99": 0.35,
    "img_conv_c99": 0.75,
    "color_pixel_c99": 0.35,
    "dsu_graph_c99": 0.85,
    "sort_c99": 0.35,
}


def verify(arm: str, raw: str, target) -> Tuple[bool, str]:
    if arm in ("pid_ctrl_c99", "dsp_filter_c99", "physics_sim_c99", "queue_stack_c99", "color_pixel_c99", "dsu_graph_c99", "rle_hist_c99", "sparse_csr_c99", "img_conv_c99"):
        return verify_c99_fenced(raw, target)
    return verify_35(arm, raw, target)


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    here = Path(__file__).resolve().parent
    print("=" * 94)
    print(f"WAVE 338: SOMA v4.12-TERNARY 44-SKILL / 448-TASK DUAL BO4 CASCADE on {hw}")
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
        + [(41, RLE_SYS, p) for p, _tc in RLE_TRAIN_8]
        + [(42, CSR_SYS, p) for p, _tc in CSR_TRAIN_8]
        + [(43, CONV_SYS, p) for p, _tc in CONV_TRAIN_8]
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
        + [(25, HASH_SYS, p, tcode, 220) for p, tcode in HASH_UNSEEN_10]
        + [(26, Q16_SYS, p, tcode, 220) for p, tcode in Q16_UNSEEN_10]
        + [(27, END_SYS, p, tcode, 220) for p, tcode in END_UNSEEN_10]
        + [(28, INTV_SYS, p, tcode, 220) for p, tcode in INTV_UNSEEN_10]
        + [(29, ARENA_SYS, p, tcode, 220) for p, tcode in ARENA_UNSEEN_10]
        + [(30, MI_SYS, p, tcode, 220) for p, tcode in MI_UNSEEN_10]
        + [(31, SWAR_SYS, p, tcode, 220) for p, tcode in SWAR_UNSEEN_10]
        + [(32, GRAPH_SYS, p, tcode, 280) for p, tcode in GRAPH_UNSEEN_10]
        + [(33, CODEC_SYS, p, tcode, 240) for p, tcode in CODEC_UNSEEN_10]
        + [(34, LEX_SYS, p, tcode, 240) for p, tcode in LEX_UNSEEN_10]
        + [(35, PID_SYS, p, tcode, 220) for p, tcode in PID_UNSEEN_10]
        + [(36, DSP_SYS, p, tcode, 220) for p, tcode in DSP_UNSEEN_10]
        + [(37, PHYS_SYS, p, tcode, 220) for p, tcode in PHYS_UNSEEN_10]
        + [(38, QS_SYS, p, tcode, 220) for p, tcode in QS_UNSEEN_10]
        + [(39, PIX_SYS, p, tcode, 220) for p, tcode in PIX_UNSEEN_10]
        + [(40, DSU_SYS, p, tcode, 220) for p, tcode in DSU_UNSEEN_10]
        + [(41, RLE_SYS, p, tcode, 220) for p, tcode in RLE_UNSEEN_10]
        + [(42, CSR_SYS, p, tcode, 220) for p, tcode in CSR_UNSEEN_10]
        + [(43, CONV_SYS, p, tcode, 220) for p, tcode in CONV_UNSEEN_10]
    )
    n_total = len(eval_items)
    tr_txt = [fmt(s, u) for _c, s, u in train_items]
    ev_txt = [fmt(s, u) for _c, s, u, _t, _m in eval_items]
    tr_sys = [s for _c, s, _u in train_items]
    ev_sys = [s for _c, s, _u, _t, _m in eval_items]
    tr_usr = [u for _c, _s, u in train_items]
    ev_usr = [u for _c, _s, u, _t, _m in eval_items]
    ytr = torch.tensor([c for c, _s, _u in train_items], device=device)

    vec_sys = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
    Xtr_sys = torch.tensor(vec_sys.fit_transform(tr_sys).toarray(), device=device, dtype=torch.float32)
    Xev_sys = torch.tensor(vec_sys.transform(ev_sys).toarray(), device=device, dtype=torch.float32)

    vec_uw = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True, token_pattern=r"[A-Za-z0-9_]+")
    Xtr_uw = torch.tensor(vec_uw.fit_transform(tr_usr).toarray(), device=device, dtype=torch.float32)
    Xev_uw = torch.tensor(vec_uw.transform(ev_usr).toarray(), device=device, dtype=torch.float32)

    vec_uc = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
    Xtr_uc = torch.tensor(vec_uc.fit_transform(tr_usr).toarray(), device=device, dtype=torch.float32)
    Xev_uc = torch.tensor(vec_uc.transform(ev_usr).toarray(), device=device, dtype=torch.float32)

    p15_map = {
        "bug": "/tmp/rsi-3b-to-1p5b-r4.soma_cart",
        "rs_alg": "/tmp/rsi-rsalg-1p5b-gen1-r4.soma_cart",
        "py_alg": "/tmp/rsi-pyalg-1p5b-gen1-r4.soma_cart",
        "sql": "/tmp/rsi-sql-3b-to-1p5b-r4.soma_cart",
        "json": "/tmp/rsi-json-math-3b-to-1p5b-r4.soma_cart",
        "math": "/tmp/rsi-json-math-3b-to-1p5b-r4.soma_cart",
        "regex": "/tmp/rsi-regex-1p5b-gen1-r4.soma_cart",
        "bash": "/tmp/rsi-bash-3b-to-1p5b-r4.soma_cart",
        "c99": "/tmp/rsi-c99-3b-to-1p5b-r4.soma_cart",
        "awk": "/tmp/rsi-awk-1p5b-gen1-r4.soma_cart",
        "proto": "/tmp/rsi-proto-1p5b-gen1-r4.soma_cart",
        "graph_dp": "/tmp/rsi-graphdp-1p5b-gen1-r4.soma_cart",
        "num_c": "/tmp/rsi-numc-1p5b-gen1-r4.soma_cart",
        "sed": "/tmp/rsi-sed-1p5b-gen1-r4.soma_cart",
        "dsc": "/tmp/rsi-dsc-qera-1p5b-r4.soma_cart",
        "repo_edit": "/tmp/rsi-repoedit-1p5b-gen1-r4.soma_cart",
        "bit_c99": "/tmp/rsi-bitc99-1p5b-gen1-r4.soma_cart",
        "ringbuf_c99": "/tmp/rsi-ringbuf-1p5b-gen1-r4.soma_cart",
        "vec_c99": "/tmp/rsi-vecc99-1p5b-gen1-r4.soma_cart",
        "str_c99": "/tmp/rsi-strc99-jepa-1p5b-r4.soma_cart",
        "sort_c99": "/tmp/rsi-sortc99-14bteacher-1p5b-gen1-r4.soma_cart",
        "toml_py": "/tmp/rsi-toml-1p5b-gen1-r4.soma_cart",
        "crypto_c99": "/tmp/rsi-cryptoc99-1p5b-gen1-r4.soma_cart",
        "matrix_c99": "/tmp/rsi-matc99-1p5b-gen1-r4.soma_cart",
        "stats_prob_c99": "/tmp/rsi-statsc99-1p5b-gen1-r4.soma_cart",
        "hash_bloom_c99": "/tmp/rsi-hashc99-1p5b-gen1-r4.soma_cart",
        "fixed_q16_c99": "/tmp/rsi-q16c99-1p5b-gen1-r4.soma_cart",
        "endian_pack_c99": "/tmp/rsi-endc99-1p5b-gen1-r4.soma_cart",
        "interval_sched_c99": "/tmp/rsi-intvc99-1p5b-gen1-r4.soma_cart",
        "arena_alloc_c99": "/tmp/rsi-arenac99-1p5b-gen1-r4.soma_cart",
        "math_int_c99": "/tmp/rsi-mic99-1p5b-gen1-r4.soma_cart",
        "simd_swar_c99": "/tmp/rsi-swarc99-1p5b-gen1-r4.soma_cart",
        "graph_bfs_c99": "/tmp/rsi-graphc99-1p5b-gen1-r4.soma_cart",
        "codec_c99": "/tmp/rsi-codecc99-1p5b-gen1-r4.soma_cart",
        "parse_lex_c99": "/tmp/rsi-lexc99-1p5b-gen1-r4.soma_cart",
        "pid_ctrl_c99": "/tmp/rsi-pidc99-1p5b-gen1-r4.soma_cart",
        "dsp_filter_c99": "/tmp/rsi-dspc99-1p5b-gen1-r4.soma_cart",
        "physics_sim_c99": "/tmp/rsi-physc99-1p5b-gen1-r4.soma_cart",
        "queue_stack_c99": "/tmp/rsi-qsc99-1p5b-gen1-r4.soma_cart",
        "color_pixel_c99": "/tmp/rsi-pixc99-1p5b-gen1-r4.soma_cart",
        "dsu_graph_c99": "/tmp/rsi-dsuc99-14bteacher-1p5b-gen1-r4.soma_cart",
        "rle_hist_c99": "/tmp/rsi-rlec99-14bteacher-1p5b-gen1-r4.soma_cart",
        "sparse_csr_c99": "/tmp/rsi-csrc99-1p5b-gen1-r4.soma_cart",
        "img_conv_c99": "/tmp/rsi-convc99-1p5b-gen1-r4.soma_cart",
    }
    p3_map = {
        "bug": "/tmp/rsi-rust-gen3-r4.soma_cart",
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
        "hash_bloom_c99": "/tmp/rsi-hashc99-gen1-r4.soma_cart",
        "fixed_q16_c99": "/tmp/rsi-q16c99-gen1-r4.soma_cart",
        "endian_pack_c99": "/tmp/rsi-endc99-gen1-r4.soma_cart",
        "interval_sched_c99": "/tmp/rsi-intvc99-gen1-r4.soma_cart",
        "arena_alloc_c99": "/tmp/rsi-arenac99-gen1-r4.soma_cart",
        "math_int_c99": "/tmp/rsi-mic99-gen1-r4.soma_cart",
        "simd_swar_c99": "/tmp/rsi-swarc99-gen1-r4.soma_cart",
        "graph_bfs_c99": "/tmp/rsi-graphc99-gen1-r4.soma_cart",
        "codec_c99": "/tmp/rsi-codecc99-gen1-r4.soma_cart",
        "parse_lex_c99": "/tmp/rsi-lexc99-gen1-r4.soma_cart",
        "pid_ctrl_c99": "/tmp/rsi-pidc99-gen1-r4.soma_cart",
        "dsp_filter_c99": "/tmp/rsi-dspc99-gen1-r4.soma_cart",
        "physics_sim_c99": "/tmp/rsi-physc99-gen1-r4.soma_cart",
        "queue_stack_c99": "/tmp/rsi-qsc99-gen1-r4.soma_cart",
        "color_pixel_c99": "/tmp/rsi-pixc99-gen1-r4.soma_cart",
        "dsu_graph_c99": "/tmp/rsi-dsuc99-gen1-r4.soma_cart",
        "rle_hist_c99": "/tmp/rsi-rlec99-gen1-r4.soma_cart",
        "sparse_csr_c99": "/tmp/rsi-csrc99-gen1-r4.soma_cart",
        "img_conv_c99": "/tmp/rsi-convc99-gen1-r4.soma_cart",
    }
    _in = Path("/tmp/soma_v46_ternary_43skill.soma_cascade")
    if not _in.exists():
        _in = Path("/tmp/soma_v47_ternary_44skill.soma_cascade")
    if not _in.exists():
        _in = Path("/content/soma_v47_ternary_44skill.soma_cascade")
    restore_missing_from_v25(_in, p15_map, p3_map)

    fp16_arms = {
        "repo_edit", "bit_c99", "ringbuf_c99", "str_c99",
        "sort_c99", "toml_py", "math_int_c99", "graph_bfs_c99", "parse_lex_c99", "physics_sim_c99", "color_pixel_c99", "dsu_graph_c99", "rle_hist_c99", "sparse_csr_c99", "img_conv_c99",
    }
    b_bytes, b_sha, sha_ok = pack_hybrid_cascade(
        Path("/tmp/soma_v412_ternary_44skill.soma_cascade"), ARMS, p15_map, p3_map, sorted(fp16_arms), version="soma-v4.12-ternary", tau=0.55
    )
    bundle_mb = round(b_bytes / (1024 * 1024), 3)
    print(f"  [Bundle soma-v4.12-ternary] {bundle_mb:.3f} MB | SHA256={sha_ok}", flush=True)

    # STAGE 1: 0.80 GB 1.5B + Dual-TFIDF Ridge + Per-Arm DoRA Alpha + Bo4
    m15 = AutoModelForCausalLM.from_pretrained(HOST_1P5B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    m15.eval()
    quantize_spine_asym_4bit_inplace(m15, 64)
    n15 = len(m15.model.layers)
    full15 = {0, 4, 8, 12, 16, 20, 24, n15 - 1}
    for i in range(n15):
        m15.model.layers[i] = O1MaskWrapper(m15.model.layers[i], sink=4, win=128, enabled=(i not in full15))

    emb15 = m15.get_input_embeddings()
    with torch.no_grad():
        Etr_15 = torch.stack([F.normalize(emb15(tok(t, return_tensors="pt").input_ids.to(device)).float().mean(dim=1).squeeze(0), dim=0) for t in tr_txt])
        Eev_15 = torch.stack([F.normalize(emb15(tok(t, return_tensors="pt").input_ids.to(device)).float().mean(dim=1).squeeze(0), dim=0) for t in ev_txt])
        Xtr_15 = F.normalize(torch.cat([Etr_15, 1.5 * Xtr_sys, 1.5 * Xtr_uw, 1.2 * Xtr_uc], dim=1), dim=1)
        Xev_15 = F.normalize(torch.cat([Eev_15, 1.5 * Xev_sys, 1.5 * Xev_uw, 1.2 * Xev_uc], dim=1), dim=1)
        W15 = fit_ridge(Xtr_15, ytr, len(ARMS), lam=0.005)
        pred15 = (Xev_15 @ W15).argmax(dim=1).tolist()

    carts15 = {
        arm: (
            load_soma_cart(p, device)[0]
            if arm in fp16_arms
            else pack_ternary_bytes(load_soma_cart(p, device)[0], tau=(0.55 if arm == "simd_swar_c99" else 0.9))[1]
        )
        for arm, p in p15_map.items()
    }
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

    # ================= T1-02 same-checkpoint paired null control =================
    import sys as _sys
    if str(Path(__file__).resolve().parent) not in _sys.path:
        _sys.path.insert(0, str(Path(__file__).resolve().parent))
    from shadow_gate import (
        run_determinism_checksum_from_model, compare_checksums,
        evaluate_canary, FrontierTracker, build_wave_report,
    )
    import tier1_eval_log as t1log

    ROSTER_PATH = Path(__file__).resolve().parent / "roster_v1.json"
    roster = json.loads(ROSTER_PATH.read_text())
    arm_by_idx = {int(k): v for k, v in roster["arm_map"].items()}
    canary_ids = list(roster["sets"]["canary35"])
    frontier_ids = list(roster["sets"]["frontier85"])
    residual_ids = set(roster["sets"]["residual13"])
    print(f"  [T1-02] roster {ROSTER_PATH} sha256={roster.get('roster_sha256')} canary={len(canary_ids)} frontier={len(frontier_ids)} residual={len(residual_ids)}", flush=True)
    _rmatch = sum(1 for i in range(n_total) if ARMS[pred15[i]] == arm_by_idx.get(i))
    print(f"  [T1-02] v4.12 router vs roster arm agreement on 448: {_rmatch}/{n_total}", flush=True)
    print(f"  [T1-02] canary router disagreements: {[i for i in canary_ids if ARMS[pred15[i]] != arm_by_idx.get(i)]}", flush=True)

    # ---- Phase 0: two independent 5-prompt logit checksum passes ---------------
    det0 = run_determinism_checksum_from_model(m15, tok, device=device)
    det1 = run_determinism_checksum_from_model(m15, tok, device=device)
    det = compare_checksums(det0, det1, expected_prompts=5)
    print(f"  [T1-02] checksum ok={det['ok']} {det.get('baseline_checksum')} -> {det.get('current_checksum')} reasons={det.get('reasons')}", flush=True)

    def stage1_one(idx: int, seed: int):
        """One v4.12 Stage-1 attempt: greedy then 3 feedback samples at T=.55."""
        torch.manual_seed(int(seed)); torch.cuda.manual_seed_all(int(seed))
        arm = ARMS[pred15[idx]]
        with torch.no_grad():
            for k, w in dora_w15[arm].items():
                getattr(m15.model.layers[k[0]].layer.self_attn, k[1]).weight.copy_(w)
        max_t = eval_items[idx][4]
        enc = tok([ev_txt[idx]], return_tensors="pt").to(device)
        in_len = enc["input_ids"].shape[1]
        with torch.no_grad():
            out = m15.generate(**enc, max_new_tokens=max_t, do_sample=False, pad_token_id=tok.eos_token_id)
            raw = tok.decode(out[0][in_len:], skip_special_tokens=True)
            ok, err = verify(arm, raw, eval_items[idx][3])
        pieces = [{"phase": "greedy", "pass": bool(ok), "error": err[:500], "text": raw}]
        if not ok:
            fb = fmt(eval_items[idx][1], f"{eval_items[idx][2]}\n\nPrevious attempt failed verification with:\n{err}\n\nFix it. Output ONLY valid raw output with zero markdown fences.")
            enc2 = tok([fb], return_tensors="pt").to(device)
            in_len2 = enc2["input_ids"].shape[1]
            with torch.no_grad():
                out2 = m15.generate(**enc2, max_new_tokens=max_t, do_sample=True, temperature=0.55, top_p=0.92, num_return_sequences=3, pad_token_id=tok.eos_token_id)
                for rk in range(3):
                    rawk = tok.decode(out2[rk][in_len2:], skip_special_tokens=True)
                    okk, errk = verify(arm, rawk, eval_items[idx][3])
                    pieces.append({"phase": "sample3", "index": rk, "pass": bool(okk), "error": errk[:500], "text": rawk})
                    if okk:
                        ok = True
                        break
        return bool(ok), {"arm": arm, "seed": int(seed), "pieces": pieces}

    # T1-02c: canary revalidation screen, diagnostic only (no roster edit).
    screen_ids = [14, 19, 37, 41, 53, 69, 94, 102, 108, 137, 145, 154, 173, 184, 190, 216, 220, 228, 244, 269, 294, 301, 314, 335, 343, 361, 373, 405, 415, 419, 435, 446] + [158, 160, 161, 162, 163, 167, 318, 319, 321, 323, 324, 325, 326, 327, 348, 351, 354, 356]
    screen = {}
    for _idx in screen_ids:
        _att = []
        for _k in range(4):
            _seed = 930000 + int(_idx) * 10 + _k
            _ok, _det = stage1_one(_idx, _seed)
            _att.append(bool(_ok))
        _passes = sum(_att)
        screen[str(_idx)] = {"arm": ARMS[pred15[_idx]], "passes": _passes, "n": 4, "attempts": _att}
        print(f"  [T1-02c] idx={_idx} arm={ARMS[pred15[_idx]]} passed={_passes}/4", flush=True)
    _out = {
        "schema": "soma.tier1.t1_02c_canary_screen/0.1",
        "wave": "T1-02c",
        "roster_sha256": roster.get("roster_sha256"),
        "screen_ids": screen_ids,
        "screen": screen,
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/t1_02c_canary_screen_results.json").write_text(json.dumps(_out, indent=2))
    print("T1-02c DONE", flush=True)
    return

    canary_details = {}
    def canary_run(tid, attempt):
        idx = int(tid)
        seed = 910000 + idx * 10 + int(attempt)
        ok, det_ = stage1_one(idx, seed)
        canary_details.setdefault(str(idx), []).append({"attempt": int(attempt), "pass": bool(ok), "seed": int(seed), "arm": det_["arm"]})
        return bool(ok)

    canary_res = evaluate_canary(canary_ids, canary_run)
    print(f"  [T1-02] canary ok={canary_res['canary_ok']} regressions={canary_res['n_confirmed_regressions']} retried={canary_res['retried_tasks']} attempts={canary_res['attempts_total']}", flush=True)

    frontier_summary = None
    ft = None
    frontier_details = {}
    task_records = []
    task_records_sha = None
    if not canary_res["canary_ok"]:
        verdict = "NULL_CONTROL_ABORT_CANARY"
        report = build_wave_report(
            wave="T1-02", candidate="same_v4.12_checkpoint_null_control",
            wiki_root="blake3:1ae8d82408e96e45486ace1b38c86df70db44102ead929214b3006f3bcfc904d",
            cited_pattern_ids=[
                "blake3:29d57f2943d5b58109578fa3a06433c38f98cb0bec2545215310ac3ce30d62b7",
                "blake3:41026c341c1ed2652328c259a72e767d87a28ddc5597ea93ba3b314bdb4f2805",
                "blake3:62db11a8c0e07252c4e57b8424faf592498c3cfa06d77242fce4ae9283f9f2c2",
                "blake3:9c6fe0eef3e58d3ea247618d8ba16d4e2cfe5a24f7541935e8bd5e68278608cf",
            ], determinism=det, canary=canary_res, frontier=None,
            verdict=verdict,
        )
    else:
        ft = FrontierTracker()
        for idx in frontier_ids:
            seed = 20261219 + int(idx)
            cp, cd = stage1_one(idx, seed)   # champion
            kp, kd = stage1_one(idx, seed)   # same checkpoint, same seed candidate
            rec = ft.add(idx, champion_pass=bool(cp), candidate_pass=bool(kp), delta_lp=0.0)
            task_records.append(t1log.make_task_record(
                task_id=idx, arm=ARMS[pred15[idx]], seed=seed,
                gold_arm=arm_by_idx[idx],
                stage1_pass=bool(cp), stage2_pass=False,
                champion_pass=bool(cp), candidate_pass=bool(kp),
                delta_lp=0.0, causal_flip_if_lost=bool(cp and not kp),
                champion_stage1_pass=bool(cp), candidate_stage1_pass=bool(kp),
            ))
            if idx in residual_ids:
                frontier_details[str(idx)] = {"champion": cd, "candidate": kd}
            if (ft.evaluated % 10) == 0 or ft.evaluated == len(frontier_ids):
                print(f"  [T1-02] frontier {ft.evaluated}/{len(frontier_ids)} w={ft.wins} l={ft.losses} ties={ft.ties}", flush=True)
            if ft.aborted_reason is not None:
                break
        frontier_summary = ft.summary()
        # Records for canary tasks too, using their final pass and seed from attempt 0.
        for cid in canary_ids:
            cpass = bool(canary_res["records"][str(cid)]["pass"])
            task_records.append(t1log.make_task_record(
                task_id=int(cid), arm=ARMS[pred15[int(cid)]], seed=910000 + int(cid) * 10,
                gold_arm=arm_by_idx[int(cid)],
                stage1_pass=cpass, stage2_pass=False, champion_pass=cpass, candidate_pass=cpass,
                delta_lp=0.0, causal_flip_if_lost=False,
                canary_attempts=list(canary_res["records"][str(cid)]["attempts"]),
            ))
        task_records_sha = t1log.write_task_records("/tmp/t1_02_task_records.jsonl", task_records)
        Path("/tmp/t1_02_canary_details.json").write_text(json.dumps(canary_details, indent=2))
        Path("/tmp/t1_02_frontier_residual_evidence.json").write_text(json.dumps(frontier_details, indent=2))
        print(f"  [T1-02] task_records sha256 {task_records_sha} n={len(task_records)} residual_evidence={len(frontier_details)}", flush=True)
        if ft.wins == 0 and ft.losses == 0 and not ft.aborted_reason:
            verdict = "NULL_CONTROL_PASS"
        else:
            verdict = "NULL_CONTROL_MISMATCH"
        report = build_wave_report(
            wave="T1-02", candidate="same_v4.12_checkpoint_null_control",
            wiki_root="blake3:1ae8d82408e96e45486ace1b38c86df70db44102ead929214b3006f3bcfc904d",
            cited_pattern_ids=[
                "blake3:29d57f2943d5b58109578fa3a06433c38f98cb0bec2545215310ac3ce30d62b7",
                "blake3:41026c341c1ed2652328c259a72e767d87a28ddc5597ea93ba3b314bdb4f2805",
                "blake3:62db11a8c0e07252c4e57b8424faf592498c3cfa06d77242fce4ae9283f9f2c2",
                "blake3:9c6fe0eef3e58d3ea247618d8ba16d4e2cfe5a24f7541935e8bd5e68278608cf",
            ], determinism=det, canary=canary_res, frontier=frontier_summary,
            verdict=verdict,
        )
    elapsed = round(time.time() - t0, 2)
    out = {
        "schema": "soma.tier1.t1_02_null_control/0.1", "wave": "T1-02",
        "roster_sha256": roster.get("roster_sha256"), "roster_path": str(ROSTER_PATH),
        "determinism": det, "determinism_baseline": det0, "determinism_current": det1,
        "canary": {k: v for k, v in canary_res.items() if k != "records"},
        "canary_attempt_details": canary_details,
        "frontier": frontier_summary,
        "frontier_records": [] if ft is None else ft.records,
        "task_records_sha256": task_records_sha,
        "residual13_evidence_path": "/tmp/t1_02_frontier_residual_evidence.json",
        "report": report, "elapsed_s": elapsed,
        "verdict": verdict,
    }
    Path("/tmp/t1_02_null_control_results.json").write_text(json.dumps(out, indent=2))
    print(f"T1-02 VERDICT: {verdict} | canary_ok={canary_res['canary_ok']} | frontier_w={None if frontier_summary is None else frontier_summary['wins']} l={None if frontier_summary is None else frontier_summary['losses']} | elapsed={elapsed}s", flush=True)


if __name__ == "__main__":
    main()

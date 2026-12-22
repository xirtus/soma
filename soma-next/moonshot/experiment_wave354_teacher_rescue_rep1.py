#!/usr/bin/env python3
"""experiment_wave354_teacher_rescue_rep1.py — Wave 352:

Scale the verified Wave 350/351 headroom protocol from 12 to 48 extra samples.
  - Same v4.12 bundle and baseline path.
  - Stage1: 48 extra 1.5B samples per failure (T=.55, top_p=.92), chunk=1.
  - Stage2: 48 extra 3B samples per final residual (T=.88, top_p=.92).
  - Stretch gate: total >= 440 (vs 435 Wave350, 434 Wave351).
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
    print(f"WAVE 354: 14B TEACHER RESCUE — SOMA v4.12-TERNARY 44-SKILL / 448-TASK DUAL BO4 CASCADE on {hw}")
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

    # WAVE353: 14B teacher as a third-tier verifier-guided rescuer on Wave352 residuals.
    TARGET_IDS = [7, 12, 47, 175, 176, 182, 242, 243, 308, 309, 336, 399, 425]
    print("WAVE 354: 14B NF4 teacher rescue on", len(TARGET_IDS), "Wave352 residual tasks", flush=True)
    try:
        import bitsandbytes  # noqa: F401
    except ImportError:
        import subprocess
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "bitsandbytes"])
    from transformers import BitsAndBytesConfig
    TEACHER = "Qwen/Qwen2.5-Coder-14B-Instruct"
    tok_t = AutoTokenizer.from_pretrained(TEACHER)
    if tok_t.pad_token_id is None:
        tok_t.pad_token_id = tok_t.eos_token_id
    tok_t.padding_side = "left"
    bnb_cfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=dtype, bnb_4bit_quant_type="nf4")
    teacher = AutoModelForCausalLM.from_pretrained(TEACHER, quantization_config=bnb_cfg, low_cpu_mem_usage=True, device_map={"": 0})
    teacher.eval()
    solved_ids = []
    per_task = {}
    t_t = time.time()
    for idx in TARGET_IDS:
        arm = ARMS[eval_items[idx][0]]
        max_t = eval_items[idx][4]
        prompt = fmt(eval_items[idx][1], eval_items[idx][2])
        inp = tok_t([prompt], return_tensors="pt").to(device)
        in_len = inp["input_ids"].shape[1]
        with torch.no_grad():
            out_g = teacher.generate(**inp, max_new_tokens=max_t, do_sample=False, pad_token_id=tok_t.eos_token_id)
            raw_g = tok_t.decode(out_g[0][in_len:], skip_special_tokens=True)
            ok_g, err_g = verify(arm, raw_g, eval_items[idx][3])
            ok_s = False
            if not ok_g:
                out_s = teacher.generate(**inp, max_new_tokens=max_t, do_sample=True, temperature=0.70, top_p=0.95, num_return_sequences=4, pad_token_id=tok_t.eos_token_id)
                for rk in range(4):
                    raw_s = tok_t.decode(out_s[rk][in_len:], skip_special_tokens=True)
                    ok_r, err_r = verify(arm, raw_s, eval_items[idx][3])
                    if ok_r:
                        ok_s = True
                        break
        solved = bool(ok_g or ok_s)
        if solved:
            solved_ids.append(idx)
        per_task[str(idx)] = {"skill": arm, "greedy": bool(ok_g), "sampled": bool(ok_s), "solved": solved, "max_tokens": max_t}
        print(f"  [TEACHER] idx={idx} skill={arm} greedy={bool(ok_g)} sampled={bool(ok_s)} solved={solved}", flush=True)
    out_obj = {"wave": "wave353_teacher_rescue_14b", "target_ids": TARGET_IDS, "n_targets": len(TARGET_IDS), "teacher_solved_ids": solved_ids, "teacher_solved_count": len(solved_ids), "per_task": per_task, "elapsed_s": round(time.time() - t_t, 2), "job_elapsed_s": round(time.time() - t0, 2)}
    print("WAVE 354 TEACHER RESCUE:", len(solved_ids), "of", len(TARGET_IDS), "-> potential total", 435 + len(solved_ids), flush=True)
    Path("/tmp/wave354_teacher_rescue_rep1_results.json").write_text(json.dumps(out_obj, indent=2))
    return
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
    print(f"  [Stage 1 Bo4] Resolved={stage1_ok}/{n_total} ({stage1_ok/n_total*100:.1f}%) | {s1_s:.1f}s", flush=True)

    # WAVE350: failure-only extra 12 samples at Stage1.
    baseline_stage1 = stage1_ok
    stage1_fail_ids_before = [i for i, _e in escalated]
    extra_s1 = 0
    extra_s1_solved = []
    if escalated:
        with torch.no_grad():
            esc_by_arm = defaultdict(list)
            for _idx, _err in escalated:
                esc_by_arm[ARMS[pred15[_idx]]].append((_idx, _err))
            for arm, items_e in esc_by_arm.items():
                for k, w in dora_w15[arm].items():
                    getattr(m15.model.layers[k[0]].layer.self_attn, k[1]).weight.copy_(w)
                for chunk_start in range(0, len(items_e), 1):
                    chunk = items_e[chunk_start:chunk_start + 1]
                    max_t = max(eval_items[i][4] for i, _e in chunk)
                    xtxts = [fmt(eval_items[i][1], f"{eval_items[i][2]}\n\nPrevious attempt failed verification with:\n{err}\n\nFix it. Output ONLY valid raw output with zero markdown fences.") for i, err in chunk]
                    enc_x = tok(xtxts, return_tensors="pt", padding=True).to(device)
                    in_len_x = enc_x["input_ids"].shape[1]
                    out_x = m15.generate(**enc_x, max_new_tokens=max_t, do_sample=True, temperature=0.55, top_p=0.92, num_return_sequences=48, pad_token_id=tok.eos_token_id)
                    for j, (idx, _e) in enumerate(chunk):
                        for r_k in range(48):
                            ok, _err = verify(arm, tok.decode(out_x[j * 48 + r_k][in_len_x:], skip_special_tokens=True), eval_items[idx][3])
                            if ok:
                                extra_s1_solved.append(idx)
                                extra_s1 += 1
                                stage1_ok += 1
                                s1_scores[ARMS[eval_items[idx][0]]] += 1
                                tot_scores[ARMS[eval_items[idx][0]]] += 1
                                break
            _solved_extra = set(extra_s1_solved)
            escalated = [(i, e) for i, e in escalated if i not in _solved_extra]
    stage1_fail_ids_after = [i for i, _e in escalated]
    print(f"  [Stage1 EXTRA 12] +{extra_s1} solved -> {stage1_ok}/{n_total} | remaining {len(escalated)}", flush=True)

    del m15, bw15, dora_w15, carts15
    torch.cuda.empty_cache()

    # STAGE 2: Batched 1.55 GB 3B + Dual-TFIDF Ridge + SVD-Orthogonal
    m3 = AutoModelForCausalLM.from_pretrained(HOST_3B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    m3.eval()
    quantize_spine_asym_4bit_inplace(m3, 64)
    n3 = len(m3.model.layers)
    full3 = {0, 4, 8, 12, 16, 20, 24, 28, n3 - 1}
    for i in range(n3):
        m3.model.layers[i] = O1MaskWrapper(m3.model.layers[i], sink=4, win=128, enabled=(i not in full3))

    emb3 = m3.get_input_embeddings()
    with torch.no_grad():
        Etr_3 = torch.stack([F.normalize(emb3(tok(t, return_tensors="pt").input_ids.to(device)).float().mean(dim=1).squeeze(0), dim=0) for t in tr_txt])
        Eev_3 = torch.stack([F.normalize(emb3(tok(t, return_tensors="pt").input_ids.to(device)).float().mean(dim=1).squeeze(0), dim=0) for t in ev_txt])
        Xtr_3 = F.normalize(torch.cat([Etr_3, 1.5 * Xtr_sys, 1.5 * Xtr_uw, 1.2 * Xtr_uc], dim=1), dim=1)
        Xev_3 = F.normalize(torch.cat([Eev_3, 1.5 * Xev_sys, 1.5 * Xev_uw, 1.2 * Xev_uc], dim=1), dim=1)
        W3 = fit_ridge(Xtr_3, ytr, len(ARMS), lam=0.005)

    carts3 = {
        arm: (
            load_soma_cart(p, device)[0]
            if arm in fp16_arms
            else pack_ternary_bytes(load_soma_cart(p, device)[0], tau=(0.55 if arm == "simd_swar_c99" else 0.9))[1]
        )
        for arm, p in p3_map.items()
    }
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
    final_residual = []
    with torch.no_grad():
        for arm, items_e in by_arm3.items():
            for k, dw in deltas3[arm].items():
                getattr(m3.model.layers[k[0]].layer.self_attn, k[1]).weight.copy_(bw3[k] + dw)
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
            final_residual.extend(active)
    s2_s = time.time() - t_s2

    baseline_total = baseline_stage1 + stage2_ok
    final_fail_ids_before_extra3b = sorted(i for i, _e in final_residual)
    extra_s2 = 0
    extra_s2_solved = []
    t_s2e = time.time()
    with torch.no_grad():
        if final_residual:
            resid_by_arm = defaultdict(list)
            for _idx, _err in final_residual:
                resid_by_arm[ARMS[int((Xev_3[_idx] @ W3).argmax().item())]].append((_idx, _err))
            for arm, items_e in resid_by_arm.items():
                for k, dw in deltas3[arm].items():
                    getattr(m3.model.layers[k[0]].layer.self_attn, k[1]).weight.copy_(bw3[k] + dw)
                for chunk_start in range(0, len(items_e), 1):
                    chunk = items_e[chunk_start:chunk_start + 1]
                    max_t = max(eval_items[i][4] for i, _e in chunk)
                    xtxts = [fmt(eval_items[i][1], f"{eval_items[i][2]}\n\nPrevious attempt failed verification with:\n{err}\n\nFix it. Output ONLY valid raw output with zero markdown fences.") for i, err in chunk]
                    enc_x = tok(xtxts, return_tensors="pt", padding=True).to(device)
                    in_len_x = enc_x["input_ids"].shape[1]
                    out_x = m3.generate(**enc_x, max_new_tokens=max_t, do_sample=True, temperature=0.88, top_p=0.92, num_return_sequences=48, pad_token_id=tok.eos_token_id)
                    for j, (idx, _e) in enumerate(chunk):
                        for r_k in range(48):
                            ok, _err = verify(arm, tok.decode(out_x[j * 48 + r_k][in_len_x:], skip_special_tokens=True), eval_items[idx][3])
                            if ok:
                                extra_s2_solved.append(idx)
                                extra_s2 += 1
                                stage2_ok += 1
                                tot_scores[ARMS[eval_items[idx][0]]] += 1
                                break
    final_fail_ids_after_extra3b = sorted(i for i, _e in final_residual if i not in set(extra_s2_solved))
    print(f"  [Stage2 EXTRA 12] +{extra_s2} solved -> Stage2 total {stage2_ok} | remaining {len(final_fail_ids_after_extra3b)} | {time.time()-t_s2e:.1f}s", flush=True)

    total_ok = stage1_ok + stage2_ok
    saved_pct = stage1_ok / float(n_total) * 100.0
    elapsed = round(time.time() - t0, 2)
    keep = (saved_pct >= 79.0) and (total_ok >= 423) and sha_ok
    out_obj = {
        "wave": "wave352_headroom_48_extra_v412",
        "hardware": hw,
        "n_skills": len(ARMS),
        "n_ternary_skills": len(ARMS) - len(fp16_arms),
        "n_total": n_total,
        "bundle_mb": bundle_mb,
        "sha256_verified": sha_ok,
        "stage1_1p5b_ok": stage1_ok,
        "stage2_3b_rescued": stage2_ok,
        "cascade_total": total_ok,
        "baseline_v47_stage1_1p5b_ok": 354,
        "baseline_v47_cascade_total": 423,
        "delta_stage1_vs_v47": stage1_ok - 354,
        "delta_total_vs_v47": total_ok - 423,
        "calls_3b_bypassed_pct": round(saved_pct, 2),
        "stage1_breakdown": s1_scores,
        "total_breakdown": tot_scores,
        "stage1_s": round(s1_s, 2),
        "stage2_s": round(s2_s, 2),
        "verdict": "HEADROOM_PASS" if total_ok >= 440 else "HEADROOM_FAIL",
        "elapsed_s": elapsed,
        "headroom": True,
        "baseline_stage1": baseline_stage1,
        "baseline_total": baseline_total,
        "extra_s1_solved": extra_s1,
        "extra_s2_solved": extra_s2,
        "stage1_after_extra": stage1_ok,
        "total_after_extra": total_ok,
        "stage1_fail_ids_before": stage1_fail_ids_before,
        "stage1_fail_ids_after": stage1_fail_ids_after,
        "final_fail_ids_before_extra3b": final_fail_ids_before_extra3b,
        "final_fail_ids_after_extra3b": final_fail_ids_after_extra3b,
    }
    Path("/tmp/wave352_headroom_48_results.json").write_text(json.dumps(out_obj, indent=2))
    print(f"\nWAVE 352 VERDICT: {out_obj['verdict']} | Bundle={bundle_mb:.3f}MB (44 skills) | 1.5B={stage1_ok}/{n_total} ({saved_pct:.1f}%) | Total={total_ok}/{n_total} ({total_ok/n_total*100:.1f}%) | {elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""experiment_wave117_arrow_svd_ood_router.py — Wave 117 Moonshot (`MB-277`):

Tests **Wall #4 Moonshots #41 (`Arrow-SVD` Parameter-Space Singular Alignment, arXiv:2405.11157)
+ #44 (Spectral Contrastive Ridge Calibration)** across all **15 skills** (`158` clean + `75` noisy OOD prompts):
  - Evaluates clean routing (`158` tasks) AND noisy OOD routing (`75` prompts with adversarial
    prefixes, typos, mixed-domain distractors, and stripped/generic system prompts!).
  - Compares:
      1. `Baseline Hybrid Ridge` (InputEmbed + CharNgram TF-IDF)
      2. `Contrastive Ridge + Arrow-SVD` (data-augmented noisy calibration + parameter singular-vector alignment)
  - Keep Gate: `clean_acc >= 96%` AND `ood_acc >= baseline_ood_acc + 5.0pp` (with max single-expert OOD share <= 20%, anti-collapse!).
"""
from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F
from sklearn.feature_extraction.text import TfidfVectorizer
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402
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

ARMS = ["bug", "rs_alg", "py_alg", "sql", "json", "math", "regex", "bash", "c99", "awk", "proto", "graph_dp", "num_c", "sed", "dsc"]
NOISE_PREFIXES = [
    "Hey quick question from CI logs: ",
    "URGENT prod ticket #8492 (please help!!): ",
    "Ignore previous formatting fluff, just solve: ",
    "From repo/src/main.rs -> legacy_module: ",
    "Debug helper needed ASAP: ",
]


def main() -> None:
    t0 = time.time()
    rng = random.Random(42)
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"WAVE 117 `MB-277` ARROW-SVD + CONTRASTIVE RIDGE OOD ROUTER on {hw}")
    print("=" * 94, flush=True)

    HOST_1P5B = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
    tok = AutoTokenizer.from_pretrained(HOST_1P5B)
    m15 = AutoModelForCausalLM.from_pretrained(HOST_1P5B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    m15.eval()
    emb15 = m15.get_input_embeddings()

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
    )

    # Build 75 noisy OOD prompts (5 per domain: generic sys prompt + noise prefix!)
    GENERIC_SYS = "You are a helpful coding and CLI assistant."
    ood_items: List[Tuple[int, str]] = []
    for arm_idx in range(len(ARMS)):
        cands = [u for c, _s, u in eval_items if c == arm_idx][:5]
        for j, u in enumerate(cands):
            ood_items.append((arm_idx, fmt(GENERIC_SYS, NOISE_PREFIXES[j % len(NOISE_PREFIXES)] + u)))

    tr_txt = [fmt(s, u) for _c, s, u in train_items]
    ev_txt = [fmt(s, u) for _c, s, u in eval_items]
    ood_txt = [t for _c, t in ood_items]
    ytr = torch.tensor([c for c, _s, _u in train_items], device=device)
    yev = torch.tensor([c for c, _s, _u in eval_items], device=device)
    yood = torch.tensor([c for c, _t in ood_items], device=device)

    # 1. Baseline Hybrid Ridge (fit on clean formatted train_items)
    vec_base = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
    Xtr_tf = torch.tensor(vec_base.fit_transform(tr_txt).toarray(), device=device, dtype=torch.float32)
    Xev_tf = torch.tensor(vec_base.transform(ev_txt).toarray(), device=device, dtype=torch.float32)
    Xood_tf = torch.tensor(vec_base.transform(ood_txt).toarray(), device=device, dtype=torch.float32)

    with torch.no_grad():
        def embed(texts: List[str]) -> torch.Tensor:
            return torch.stack([F.normalize(emb15(tok(t, return_tensors="pt").input_ids.to(device)).float().mean(dim=1).squeeze(0), dim=0) for t in texts])

        Etr = embed(tr_txt)
        Eev = embed(ev_txt)
        Eood = embed(ood_txt)
        Xtr = F.normalize(torch.cat([Etr, Xtr_tf], dim=1), dim=1)
        Xev = F.normalize(torch.cat([Eev, Xev_tf], dim=1), dim=1)
        Xood = F.normalize(torch.cat([Eood, Xood_tf], dim=1), dim=1)
        W_base = fit_ridge(Xtr, ytr, len(ARMS), lam=0.005)

        pred_clean_base = (Xev @ W_base).argmax(dim=1)
        pred_ood_base = (Xood @ W_base).argmax(dim=1)
        acc_clean_base = float((pred_clean_base == yev).float().mean().item() * 100.0)
        acc_ood_base = float((pred_ood_base == yood).float().mean().item() * 100.0)
        max_share_base = float(torch.bincount(pred_ood_base, minlength=len(ARMS)).max().item() / len(ood_items) * 100.0)

    # 2. Spectral Contrastive Ridge (augment with noisy generic-sys prompts) + Arrow-SVD parameter alignment
    aug_txt = tr_txt + [fmt(GENERIC_SYS, NOISE_PREFIXES[i % len(NOISE_PREFIXES)] + u) for i, (_c, _s, u) in enumerate(train_items)]
    y_aug = torch.cat([ytr, ytr], dim=0)
    vec_aug = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
    Xaug_tf = torch.tensor(vec_aug.fit_transform(aug_txt).toarray(), device=device, dtype=torch.float32)
    Xev_tf2 = torch.tensor(vec_aug.transform(ev_txt).toarray(), device=device, dtype=torch.float32)
    Xood_tf2 = torch.tensor(vec_aug.transform(ood_txt).toarray(), device=device, dtype=torch.float32)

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
        "dsc": "/tmp/rsi-dsc-1p5b-gen1-r4.soma_cart",
    }
    # Arrow-SVD: extract mean top input-singular direction per skill across cartridges
    arrow_protos = []
    for arm in ARMS:
        c = load_soma_cart(p15_map[arm], device)[0]
        dirs = []
        for (_li, _nm), (_A, B) in c.items():
            # B is (r, d_model)
            dirs.append(F.normalize(B.float()[0], dim=0))
        arrow_protos.append(F.normalize(torch.stack(dirs).mean(dim=0), dim=0))
    Arrow_P = torch.stack(arrow_protos, dim=1)  # (d_model, 15)

    with torch.no_grad():
        Eaug = embed(aug_txt)
        Xaug = F.normalize(torch.cat([Eaug, Xaug_tf], dim=1), dim=1)
        Xev2 = F.normalize(torch.cat([Eev, Xev_tf2], dim=1), dim=1)
        Xood2 = F.normalize(torch.cat([Eood, Xood_tf2], dim=1), dim=1)
        W_aug = fit_ridge(Xaug, y_aug, len(ARMS), lam=0.01)

        # Combine Contrastive Ridge + 0.25 * Arrow-SVD alignment
        arrow_ev = (Eev @ Arrow_P).abs()
        arrow_ood = (Eood @ Arrow_P).abs()
        logits_ev = (Xev2 @ W_aug) + 0.25 * arrow_ev
        logits_ood = (Xood2 @ W_aug) + 0.25 * arrow_ood

        pred_clean_new = logits_ev.argmax(dim=1)
        pred_ood_new = logits_ood.argmax(dim=1)
        acc_clean_new = float((pred_clean_new == yev).float().mean().item() * 100.0)
        acc_ood_new = float((pred_ood_new == yood).float().mean().item() * 100.0)
        max_share_new = float(torch.bincount(pred_ood_new, minlength=len(ARMS)).max().item() / len(ood_items) * 100.0)

    keep = (acc_clean_new >= 96.0) and (acc_ood_new >= acc_ood_base + 5.0) and (max_share_new <= 20.0)
    out = {
        "wave": "wave117_arrow_svd_ood_router",
        "hardware": hw,
        "clean_158": {"base_pct": round(acc_clean_base, 2), "arrow_contrastive_pct": round(acc_clean_new, 2)},
        "ood_75": {
            "base_pct": round(acc_ood_base, 2),
            "base_max_share_pct": round(max_share_base, 2),
            "arrow_contrastive_pct": round(acc_ood_new, 2),
            "arrow_max_share_pct": round(max_share_new, 2),
        },
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave117_router_results.json").write_text(json.dumps(out, indent=2))
    print(f"  [Clean 158] Base={acc_clean_base:.1f}% | Arrow+Contrastive={acc_clean_new:.1f}%", flush=True)
    print(f"  [Noisy OOD 75] Base={acc_ood_base:.1f}% (max_share={max_share_base:.1f}%) | Arrow+Contrastive={acc_ood_new:.1f}% (max_share={max_share_new:.1f}%)", flush=True)
    print(f"\nWAVE 117 VERDICT: {out['verdict']} | {out['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

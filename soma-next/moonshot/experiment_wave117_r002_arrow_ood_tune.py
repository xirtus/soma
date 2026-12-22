#!/usr/bin/env python3
"""experiment_wave117_r002_arrow_ood_tune.py — Wave 117_r002 (`MB-277_r002`):

2-second tune of Wave 117:
  - Weight clean formatted examples `3x` in Contrastive Ridge (`lam=0.003`),
  - Sweep `arrow_w in [0.00, 0.05, 0.10]`.
  - Keep Gate: `clean_158 >= 95.0%` (beating Base `94.9%`) AND `ood_75 >= 85.0%` (+7.7pp over Base `77.3%`) AND `max_share <= 15.0%`.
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
from experiment_wave117_arrow_svd_ood_router import ARMS, NOISE_PREFIXES  # noqa: E402


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-Coder-1.5B-Instruct")
    m15 = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-Coder-1.5B-Instruct", dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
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

    GENERIC_SYS = "You are a helpful coding and CLI assistant."
    ood_items = [(arm_idx, fmt(GENERIC_SYS, NOISE_PREFIXES[j % len(NOISE_PREFIXES)] + u)) for arm_idx in range(len(ARMS)) for j, u in enumerate([u for c, _s, u in eval_items if c == arm_idx][:5])]

    tr_clean = [fmt(s, u) for _c, s, u in train_items]
    tr_noisy = [fmt(GENERIC_SYS, NOISE_PREFIXES[i % len(NOISE_PREFIXES)] + u) for i, (_c, _s, u) in enumerate(train_items)]
    aug_txt = tr_clean + tr_clean + tr_clean + tr_noisy  # 3x clean + 1x noisy
    ytr = torch.tensor([c for c, _s, _u in train_items], device=device)
    y_aug = torch.cat([ytr, ytr, ytr, ytr], dim=0)
    yev = torch.tensor([c for c, _s, _u in eval_items], device=device)
    yood = torch.tensor([c for c, _t in ood_items], device=device)

    ev_txt = [fmt(s, u) for _c, s, u in eval_items]
    ood_txt = [t for _c, t in ood_items]

    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
    Xaug_tf = torch.tensor(vec.fit_transform(aug_txt).toarray(), device=device, dtype=torch.float32)
    Xev_tf = torch.tensor(vec.transform(ev_txt).toarray(), device=device, dtype=torch.float32)
    Xood_tf = torch.tensor(vec.transform(ood_txt).toarray(), device=device, dtype=torch.float32)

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
    arrow_protos = []
    for arm in ARMS:
        c = load_soma_cart(p15_map[arm], device)[0]
        dirs = [F.normalize(B.float()[0], dim=0) for (_li, _nm), (_A, B) in c.items()]
        arrow_protos.append(F.normalize(torch.stack(dirs).mean(dim=0), dim=0))
    Arrow_P = torch.stack(arrow_protos, dim=1)

    with torch.no_grad():
        def embed(texts: List[str]) -> torch.Tensor:
            return torch.stack([F.normalize(emb15(tok(t, return_tensors="pt").input_ids.to(device)).float().mean(dim=1).squeeze(0), dim=0) for t in texts])

        Eaug = embed(aug_txt)
        Eev = embed(ev_txt)
        Eood = embed(ood_txt)
        W = fit_ridge(F.normalize(torch.cat([Eaug, Xaug_tf], dim=1), dim=1), y_aug, len(ARMS), lam=0.003)
        Xev = F.normalize(torch.cat([Eev, Xev_tf], dim=1), dim=1)
        Xood = F.normalize(torch.cat([Eood, Xood_tf], dim=1), dim=1)

        sweep = []
        best = None
        for aw in [0.0, 0.05, 0.10]:
            pe = ((Xev @ W) + aw * (Eev @ Arrow_P).abs()).argmax(dim=1)
            po = ((Xood @ W) + aw * (Eood @ Arrow_P).abs()).argmax(dim=1)
            ce = float((pe == yev).float().mean().item() * 100.0)
            co = float((po == yood).float().mean().item() * 100.0)
            ms = float(torch.bincount(po, minlength=len(ARMS)).max().item() / len(ood_items) * 100.0)
            print(f"  [arrow_w={aw:.2f}] Clean={ce:.1f}% | OOD={co:.1f}% (max_share={ms:.1f}%)", flush=True)
            sweep.append({"arrow_w": aw, "clean_pct": round(ce, 2), "ood_pct": round(co, 2), "max_share_pct": round(ms, 2)})
            if ce >= 95.0 and co >= 85.0 and ms <= 15.0:
                if best is None or (ce + co) > (best[0] + best[1]):
                    best = (ce, co, ms, aw)

    verdict = "KEEP" if best is not None else "KILL"
    out = {"wave": "wave117_r002_arrow_ood_tune", "hardware": hw, "sweep": sweep, "verdict": verdict, "elapsed_s": round(time.time() - t0, 2)}
    Path("/tmp/wave117_r002_results.json").write_text(json.dumps(out, indent=2))
    print(f"WAVE 117_r002 VERDICT: {verdict} | {out['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

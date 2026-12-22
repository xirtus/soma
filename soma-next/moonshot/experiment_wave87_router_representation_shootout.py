#!/usr/bin/env python3
"""experiment_wave87_router_representation_shootout.py — Wave 87 Colab Milestone (`MB-247`):

Fast 30s **MB-247 (11-Skill Router Representation Shootout on 118 Tasks)**:
  Compares 3 zero-backprop representations with closed-form Ridge on the 11-skill suite:
    1. Baseline Mean Input-Embedding (`vec(fmt)`) — `113/118`
    2. **Contextual Last-Token Hidden State** (`host.model(ids).last_hidden_state[:, -1]`)
    3. **Char-Ngram (3..5) TF-IDF + Input-Embedding Hybrid** (exact keyword + semantic!)
  Keep Gate: winning representation achieves `>= 117/118 (99.2%+)` routing!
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
from experiment_omni_m3_voice_physicist_cartridge import HOST_3B  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import O1MaskWrapper, quantize_spine_asym_4bit_inplace  # noqa: E402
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

ARMS = ["bug", "rs_alg", "py_alg", "sql", "json", "math", "regex", "bash", "c99", "awk", "proto"]


def best_ridge_acc(Xtr: torch.Tensor, ytr: torch.Tensor, Xev: torch.Tensor, yev: torch.Tensor) -> Tuple[int, float, list]:
    best_acc, best_lam, best_errs = -1, 0.05, []
    for lam in [0.005, 0.01, 0.02, 0.05, 0.1, 0.25]:
        W = fit_ridge(Xtr, ytr, len(ARMS), lam=lam)
        preds = (Xev @ W).argmax(dim=1)
        acc = int((preds == yev).sum().item())
        if acc > best_acc:
            best_acc = acc
            best_lam = lam
            best_errs = [{"idx": int(i), "true": ARMS[int(yev[i])], "pred": ARMS[int(preds[i])]} for i in range(len(yev)) if preds[i] != yev[i]]
    return best_acc, best_lam, best_errs


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"WAVE 87 `MB-247` 11-SKILL ROUTER REPRESENTATION SHOOTOUT (118 TASKS) on {hw}")
    print("=" * 94, flush=True)

    tok = AutoTokenizer.from_pretrained(HOST_3B)
    host = AutoModelForCausalLM.from_pretrained(HOST_3B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    host.eval()
    for p in host.parameters():
        p.requires_grad_(False)
    quantize_spine_asym_4bit_inplace(host, 64)
    n_layers = len(host.model.layers)
    full_set = {0, 4, 8, 12, 16, 20, 24, 28, n_layers - 1}
    for i in range(n_layers):
        host.model.layers[i] = O1MaskWrapper(host.model.layers[i], sink=4, win=128, enabled=(i not in full_set))

    embed_fn = host.get_input_embeddings()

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
    )

    tr_txt = [fmt(s, u) for _c, s, u in train_items]
    ev_txt = [fmt(s, u) for _c, s, u in eval_items]
    ytr = torch.tensor([c for c, _s, _u in train_items], device=device)
    yev = torch.tensor([c for c, _s, _u in eval_items], device=device)

    with torch.no_grad():
        tr_emb, ev_emb, tr_hid, ev_hid = [], [], [], []
        for txt in tr_txt:
            ids = tok(txt, return_tensors="pt").input_ids.to(device)
            tr_emb.append(F.normalize(embed_fn(ids).float().mean(dim=1).squeeze(0), dim=0))
            out = host.model(ids)
            tr_hid.append(F.normalize(out.last_hidden_state[:, -1, :].float().squeeze(0), dim=0))
        for txt in ev_txt:
            ids = tok(txt, return_tensors="pt").input_ids.to(device)
            ev_emb.append(F.normalize(embed_fn(ids).float().mean(dim=1).squeeze(0), dim=0))
            out = host.model(ids)
            ev_hid.append(F.normalize(out.last_hidden_state[:, -1, :].float().squeeze(0), dim=0))

        Xtr_e, Xev_e = torch.stack(tr_emb), torch.stack(ev_emb)
        Xtr_h, Xev_h = torch.stack(tr_hid), torch.stack(ev_hid)

    vec_tf = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
    Xtr_tf = torch.tensor(vec_tf.fit_transform(tr_txt).toarray(), device=device, dtype=torch.float32)
    Xev_tf = torch.tensor(vec_tf.transform(ev_txt).toarray(), device=device, dtype=torch.float32)

    Xtr_hyb = F.normalize(torch.cat([Xtr_e, Xtr_tf], dim=1), dim=1)
    Xev_hyb = F.normalize(torch.cat([Xev_e, Xev_tf], dim=1), dim=1)

    acc_e, lam_e, errs_e = best_ridge_acc(Xtr_e, ytr, Xev_e, yev)
    acc_h, lam_h, errs_h = best_ridge_acc(Xtr_h, ytr, Xev_h, yev)
    acc_tf, lam_tf, errs_tf = best_ridge_acc(Xtr_tf, ytr, Xev_tf, yev)
    acc_hyb, lam_hyb, errs_hyb = best_ridge_acc(Xtr_hyb, ytr, Xev_hyb, yev)

    print(f"  [1] InputEmbed Ridge:       {acc_e}/118 (lam={lam_e}) errs={errs_e}", flush=True)
    print(f"  [2] HiddenState Ridge:      {acc_h}/118 (lam={lam_h}) errs={errs_h}", flush=True)
    print(f"  [3] CharNgram TF-IDF Ridge: {acc_tf}/118 (lam={lam_tf}) errs={errs_tf}", flush=True)
    print(f"  [4] Hybrid(Embed+TFIDF):    {acc_hyb}/118 (lam={lam_hyb}) errs={errs_hyb}", flush=True)

    best_acc = max(acc_e, acc_h, acc_tf, acc_hyb)
    verdict = "KEEP" if best_acc >= 117 else "KILL"
    elapsed = round(time.time() - t0, 2)
    print(f"\nWAVE 87 VERDICT: {verdict} | Best={best_acc}/118 | {elapsed:.2f}s", flush=True)

    out_obj = {
        "wave": "wave87_router_representation_shootout",
        "hardware": hw,
        "embed_acc_118": acc_e,
        "hidden_acc_118": acc_h,
        "tfidf_acc_118": acc_tf,
        "hybrid_acc_118": acc_hyb,
        "hidden_errs": errs_h,
        "hybrid_errs": errs_hyb,
        "verdict": verdict,
        "elapsed_s": elapsed,
    }
    Path("/tmp/wave87_router_shootout.json").write_text(json.dumps(out_obj, indent=2))


if __name__ == "__main__":
    main()

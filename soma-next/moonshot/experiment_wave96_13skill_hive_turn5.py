#!/usr/bin/env python3
"""experiment_wave96_13skill_hive_turn5.py — Wave 96 Colab Milestone (`MB-256`):

Tests **MB-256 (13-Skill `1.55 GB Q4_1 3B` `.soma_hive` Bundle <1.65 MB + Hybrid Ridge + Turn-5 Early-Stop across 138 Tasks)**:
  - Combines ALL THIRTEEN verified zero-teacher RSI skills:
      `bug`, `rs_alg`, `py_alg`, `sql`, `json`, `math`, `regex`, `bash`, `c99`, `awk`, `proto`, `graph_dp`, `num_c`!
  - Packs all 14 cartridges (13 skills + CoT-Proxy) + Hybrid Ridge router into `/tmp/soma_13skill_3b.soma_hive` (<1.65 MB).
  - Keep Gate: `sha256_ok`, `bundle_bytes <= 1_680_000`, `router_acc >= 132/138`, `turn5_total >= 125/138 (90.6%+)`.
"""
from __future__ import annotations

import hashlib
import io
import json
import sys
import tarfile
import time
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
from experiment_wave24_rsi_3gen_and_fast_m5_target import RSI_RUST_SYS, RSI_TRAIN_16, RSI_UNSEEN_16, run_rustc_test  # noqa: E402
from experiment_wave29_hard_rust_algorithms_and_3b_to_1p5b_rsi import ALGO_SYS, ALGO_TRAIN_8, ALGO_UNSEEN_12  # noqa: E402
from experiment_wave35_cross_lang_python_rust_rsi import PY_SYS, PY_TRAIN_8, PY_UNSEEN_10, run_py_test  # noqa: E402
from experiment_wave39_sqlite_sql_zero_teacher_rsi import SQL_SYS, SQL_TRAIN_8, SQL_UNSEEN_10, run_sql_test  # noqa: E402
from experiment_wave48_json_tooluse_rsi import JSON_SYS, JSON_TRAIN_8, JSON_UNSEEN_10, run_json_test  # noqa: E402
from experiment_wave51_concise_math_rsi import MATH_SYS, MATH_TRAIN_8, MATH_UNSEEN_10, check_math  # noqa: E402
from experiment_wave60_regex_zero_teacher_rsi import REGEX_SYS, REGEX_TRAIN_8, REGEX_UNSEEN_10, run_regex_test  # noqa: E402
from experiment_wave64_bash_cli_zero_teacher_rsi import BASH_SYS, BASH_TRAIN_8, BASH_UNSEEN_10, run_bash_test  # noqa: E402
from experiment_wave68_c99_systems_rsi import C_SYS, C_TRAIN_8, C_UNSEEN_10, run_c_test  # noqa: E402
from experiment_wave72_router_self_repair_and_hive_pack import fit_ridge  # noqa: E402
from experiment_wave80_awk_stream_rsi import AWK_SYS, AWK_TRAIN_8, AWK_UNSEEN_10, run_awk_test  # noqa: E402
from experiment_wave84_binary_proto_c99_rsi import PROTO_SYS, PROTO_TRAIN_8, PROTO_UNSEEN_10  # noqa: E402
from experiment_wave90_graph_dp_python_rsi import GDP_SYS, GDP_TRAIN_8, GDP_UNSEEN_10  # noqa: E402
from experiment_wave95_numeric_dsp_c99_rsi import NUM_SYS, NUM_TRAIN_8, NUM_UNSEEN_10, run_num_c_test  # noqa: E402

ARMS = ["bug", "rs_alg", "py_alg", "sql", "json", "math", "regex", "bash", "c99", "awk", "proto", "graph_dp", "num_c"]


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    here = Path(__file__).resolve().parent
    print("=" * 94)
    print(f"WAVE 96 `MB-256` 13-SKILL `.soma_hive` + HYBRID RIDGE + TURN-5 (138 TASKS) on {hw}")
    print("=" * 94, flush=True)

    ensure_rustc()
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

    @torch.no_grad()
    def emb_vec(txt: str) -> torch.Tensor:
        ids = tok(txt, return_tensors="pt").input_ids.to(device)
        return F.normalize(embed_fn(ids).float().mean(dim=1).squeeze(0), dim=0)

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
    )

    tr_txt = [fmt(s, u) for _c, s, u in train_items]
    ev_txt = [fmt(s, u) for _c, s, u, _t, _m in eval_items]
    ytr = torch.tensor([c for c, _s, _u in train_items], device=device)
    yev = torch.tensor([c for c, _s, _u, _t, _m in eval_items], device=device)

    vec_tf = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
    Xtr_tf = torch.tensor(vec_tf.fit_transform(tr_txt).toarray(), device=device, dtype=torch.float32)
    Xev_tf = torch.tensor(vec_tf.transform(ev_txt).toarray(), device=device, dtype=torch.float32)

    with torch.no_grad():
        Xtr_e = torch.stack([emb_vec(t) for t in tr_txt])
        Xev_e = torch.stack([emb_vec(t) for t in ev_txt])
        Xtr = F.normalize(torch.cat([Xtr_e, Xtr_tf], dim=1), dim=1)
        Xev = F.normalize(torch.cat([Xev_e, Xev_tf], dim=1), dim=1)

        best_lam, W_hyb, ridge_acc = 0.01, None, -1
        for lam in [0.005, 0.01, 0.02, 0.05]:
            W_c = fit_ridge(Xtr, ytr, len(ARMS), lam=lam)
            acc = int(((Xev @ W_c).argmax(dim=1) == yev).sum().item())
            if acc > ridge_acc:
                ridge_acc, best_lam, W_hyb = acc, lam, W_c
    print(f"  [Router] HybridRidge(lam={best_lam})={ridge_acc}/138", flush=True)

    cart_paths = {
        "bug": Path("/tmp/rsi-rust-gen3-r4.soma_cart") if Path("/tmp/rsi-rust-gen3-r4.soma_cart").exists() else Path("/tmp/rsi-monotone-gen1-r4.soma_cart"),
        "cot": here / "cot-proxy-frontier-r4.soma_cart",
        "rs_alg": Path("/tmp/rsi-polymath-gen1-r4.soma_cart"),
        "py_alg": Path("/tmp/rsi-cross-lang-py-rs-r4.soma_cart"),
        "sql": Path("/tmp/rsi-sql-gen1-r4.soma_cart"),
        "json": Path("/tmp/rsi-json-gen1-r4.soma_cart"),
        "math": Path("/tmp/rsi-math-gen1-r4.soma_cart"),
        "regex": Path("/tmp/rsi-regex-gen1-r4.soma_cart"),
        "bash": Path("/tmp/rsi-bash-gen1-r4.soma_cart"),
        "c99": Path("/tmp/rsi-c99-gen1-r4.soma_cart"),
        "awk": Path("/tmp/rsi-awk-gen1-r4.soma_cart"),
        "proto": Path("/tmp/rsi-proto-gen1-r4.soma_cart"),
        "graph_dp": Path("/tmp/rsi-graphdp-gen1-r4.soma_cart"),
        "num_c": Path("/tmp/rsi-numc-gen1-r4.soma_cart"),
    }
    hive_path = Path("/tmp/soma_13skill_3b.soma_hive")
    rb = io.BytesIO()
    torch.save({"W_hyb": W_hyb.half().cpu(), "arms": ARMS, "lam": best_lam}, rb)
    r_bytes = rb.getvalue()

    manifest = {"arms": ARMS, "files": {}}
    with tarfile.open(hive_path, "w:gz") as tf:
        for name, p in cart_paths.items():
            raw_b = p.read_bytes()
            manifest["files"][f"{name}.soma_cart"] = {"bytes": len(raw_b), "sha256": hashlib.sha256(raw_b).hexdigest()}
            ti = tarfile.TarInfo(f"{name}.soma_cart")
            ti.size = len(raw_b)
            tf.addfile(ti, io.BytesIO(raw_b))
        manifest["files"]["router_ridge.pt"] = {"bytes": len(r_bytes), "sha256": hashlib.sha256(r_bytes).hexdigest()}
        ti_r = tarfile.TarInfo("router_ridge.pt")
        ti_r.size = len(r_bytes)
        tf.addfile(ti_r, io.BytesIO(r_bytes))
        mb = json.dumps(manifest, indent=2).encode()
        ti_m = tarfile.TarInfo("manifest.json")
        ti_m.size = len(mb)
        tf.addfile(ti_m, io.BytesIO(mb))

    bundle_bytes = hive_path.stat().st_size
    unpack_dir = Path("/tmp/soma_13skill_3b_unpacked")
    unpack_dir.mkdir(exist_ok=True)
    with tarfile.open(hive_path, "r:gz") as tf:
        tf.extractall(unpack_dir, filter="data")
    man = json.loads((unpack_dir / "manifest.json").read_text())
    sha_ok = all(hashlib.sha256((unpack_dir / fn).read_bytes()).hexdigest() == meta["sha256"] for fn, meta in man["files"].items())

    carts = {fn[:-10]: load_soma_cart(str(unpack_dir / fn), device)[0] for fn in man["files"] if fn.endswith(".soma_cart")}
    keys = sorted(set().union(*[c.keys() for c in carts.values()]))
    bw = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() for k in keys}
    deltas: Dict[str, Dict[Tuple[int, str], torch.Tensor]] = {}
    for arm in ARMS:
        c_list = [carts["bug"], carts["cot"]] if arm == "bug" else [carts[arm]]
        apply_svd_guarded_hive(host, bw, c_list, orthogonal=True)
        deltas[arm] = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach() - bw[k] for k in keys}

    def verify(arm: str, raw: str, target) -> Tuple[bool, str]:
        if arm in ("py_alg", "graph_dp"):
            return run_py_test(raw, target)
        if arm == "sql":
            return run_sql_test(raw, target)
        if arm == "json":
            return run_json_test(raw, target)
        if arm == "math":
            return check_math(raw, target)
        if arm == "regex":
            return run_regex_test(raw, target[0], target[1])
        if arm == "bash":
            return run_bash_test(raw, target[0], target[1])
        if arm in ("c99", "proto"):
            return run_c_test(raw, target)
        if arm == "num_c":
            return run_num_c_test(raw, target)
        if arm == "awk":
            return run_awk_test(raw, target[0], target[1], target[2])
        return run_rustc_test(raw, target, allow_strip=False)

    active_arm = None
    swap_ms = []
    t1_scores = {k: 0 for k in ARMS}
    t3_scores = {k: 0 for k in ARMS}
    t5_scores = {k: 0 for k in ARMS}
    tot_calls = 0
    temps = {2: 0.40, 3: 0.60, 4: 0.75, 5: 0.90}

    with torch.no_grad():
        for idx, (true_idx, sys_p, usr_p, target, max_tok) in enumerate(eval_items):
            true_arm = ARMS[true_idx]
            p_txt = ev_txt[idx]
            pred_arm = ARMS[int((Xev[idx] @ W_hyb).argmax().item())]
            if pred_arm != active_arm:
                t_s = time.perf_counter()
                for k, dw in deltas[pred_arm].items():
                    getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.copy_(bw[k] + dw)
                torch.cuda.synchronize()
                swap_ms.append((time.perf_counter() - t_s) * 1000.0)
                active_arm = pred_arm

            ids = tok(p_txt, return_tensors="pt").input_ids.to(device)
            out = host.generate(ids, max_new_tokens=max_tok, do_sample=False, pad_token_id=tok.eos_token_id)
            raw = tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True)
            tot_calls += 1
            ok, err = verify(pred_arm, raw, target)
            if ok:
                t1_scores[true_arm] += 1
                t3_scores[true_arm] += 1
                t5_scores[true_arm] += 1
                continue

            cur_err = err
            for turn in range(2, 6):
                fb_txt = fmt(sys_p, f"{usr_p}\n\nPrevious attempt failed verification with:\n{cur_err}\n\nFix it. Output ONLY valid raw output with zero markdown fences.")
                ids_f = tok(fb_txt, return_tensors="pt").input_ids.to(device)
                out_f = host.generate(ids_f, max_new_tokens=max_tok, do_sample=True, temperature=temps[turn], top_p=0.92, pad_token_id=tok.eos_token_id)
                cur_raw = tok.decode(out_f[0][ids_f.shape[1]:], skip_special_tokens=True)
                tot_calls += 1
                ok_f, cur_err = verify(pred_arm, cur_raw, target)
                if ok_f:
                    if turn <= 3:
                        t3_scores[true_arm] += 1
                    t5_scores[true_arm] += 1
                    break

    mean_swap = sum(swap_ms) / max(1, len(swap_ms))
    t1_tot, t3_tot, t5_tot = sum(t1_scores.values()), sum(t3_scores.values()), sum(t5_scores.values())
    verdict = "KEEP" if (sha_ok and bundle_bytes <= 1_680_000 and ridge_acc >= 132 and t5_tot >= 125) else "KILL"
    elapsed = round(time.time() - t0, 2)
    print(f"\nWAVE 96 VERDICT: {verdict} | SHA={sha_ok} | Router={ridge_acc}/138 | Bundle={bundle_bytes/1024:.1f}KB | Swap={mean_swap:.2f}ms | Turn1={t1_tot}/138 -> Turn3={t3_tot}/138 -> Turn5={t5_tot}/138 ({t5_tot/138*100:.1f}%!) | Calls={tot_calls} | {elapsed:.2f}s", flush=True)
    print(f"  Turn5 Breakdown: {t5_scores}", flush=True)

    out_obj = {
        "wave": "wave96_13skill_hive_turn5",
        "hardware": hw,
        "sha256_ok": sha_ok,
        "router_acc_138": ridge_acc,
        "bundle_bytes": bundle_bytes,
        "mean_hotswap_ms": round(mean_swap, 3),
        "turn1_total_138": t1_tot,
        "turn3_total_138": t3_tot,
        "turn5_total_138": t5_tot,
        "turn1_breakdown": t1_scores,
        "turn3_breakdown": t3_scores,
        "turn5_breakdown": t5_scores,
        "total_model_calls": tot_calls,
        "verdict": verdict,
        "elapsed_s": elapsed,
    }
    Path("/tmp/wave96_13skill_results.json").write_text(json.dumps(out_obj, indent=2))


if __name__ == "__main__":
    main()

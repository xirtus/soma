#!/usr/bin/env python3
"""experiment_wave83_10skill_selfdebug_turn5.py — Wave 83 Colab Milestone (`MB-243`):

Tests **MB-243 (Code+Error Self-Debugging Context on 10-Skill `1.55 GB Q4_1 3B` `.soma_hive` across 108 Tasks)**:
  - Wave 81 passed ONLY `{cur_err}` in Turns 2..5 without showing the model its own failing output `cur_raw`,
    reaching `96/108 (88.9%)` (1 shy of `97/108`).
  - Hypothesis: Passing BOTH `Your previous attempt:\n{cur_raw[:350]}` AND `Error:\n{cur_err}` in Turns 2..4
    (plus a clean-prompt fresh sample in Turn 5 to escape local minima) lifts 10-Skill `1.55 GB 3B` to `>= 98/108 (90.7%+)`.
"""
from __future__ import annotations

import hashlib
import json
import sys
import tarfile
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F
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
from experiment_wave24_rsi_3gen_and_fast_m5_target import RSI_RUST_SYS, RSI_UNSEEN_16, run_rustc_test  # noqa: E402
from experiment_wave29_hard_rust_algorithms_and_3b_to_1p5b_rsi import ALGO_SYS, ALGO_UNSEEN_12  # noqa: E402
from experiment_wave35_cross_lang_python_rust_rsi import PY_SYS, PY_UNSEEN_10, run_py_test  # noqa: E402
from experiment_wave39_sqlite_sql_zero_teacher_rsi import SQL_SYS, SQL_UNSEEN_10, run_sql_test  # noqa: E402
from experiment_wave48_json_tooluse_rsi import JSON_SYS, JSON_UNSEEN_10, run_json_test  # noqa: E402
from experiment_wave51_concise_math_rsi import MATH_SYS, MATH_UNSEEN_10, check_math  # noqa: E402
from experiment_wave60_regex_zero_teacher_rsi import REGEX_SYS, REGEX_UNSEEN_10, run_regex_test  # noqa: E402
from experiment_wave64_bash_cli_zero_teacher_rsi import BASH_SYS, BASH_UNSEEN_10, run_bash_test  # noqa: E402
from experiment_wave68_c99_systems_rsi import C_SYS, C_UNSEEN_10, run_c_test  # noqa: E402
from experiment_wave80_awk_stream_rsi import AWK_SYS, AWK_UNSEEN_10, run_awk_test  # noqa: E402

ARMS = ["bug", "rs_alg", "py_alg", "sql", "json", "math", "regex", "bash", "c99", "awk"]


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"WAVE 83 `MB-243` 10-SKILL `.soma_hive` CODE+ERROR SELF-DEBUG TURN-5 (108 TASKS) on {hw}")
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

    hive_path = Path("/tmp/soma_10skill_3b.soma_hive")
    unpack_dir = Path("/tmp/soma_10skill_3b_w83")
    unpack_dir.mkdir(exist_ok=True)
    with tarfile.open(hive_path, "r:gz") as tf:
        tf.extractall(unpack_dir, filter="data")
    man = json.loads((unpack_dir / "manifest.json").read_text())
    sha_ok = all(hashlib.sha256((unpack_dir / fn).read_bytes()).hexdigest() == meta["sha256"] for fn, meta in man["files"].items())
    W_loaded = torch.load(unpack_dir / "router_ridge.pt", map_location=device, weights_only=False)["W_fmt"].float()

    carts = {fn[:-10]: load_soma_cart(str(unpack_dir / fn), device)[0] for fn in man["files"] if fn.endswith(".soma_cart")}
    keys = sorted(set().union(*[c.keys() for c in carts.values()]))
    bw = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() for k in keys}
    deltas: Dict[str, Dict[Tuple[int, str], torch.Tensor]] = {}
    for arm in ARMS:
        c_list = [carts["bug"], carts["cot"]] if arm == "bug" else [carts[arm]]
        apply_svd_guarded_hive(host, bw, c_list, orthogonal=True)
        deltas[arm] = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach() - bw[k] for k in keys}

    embed_fn = host.get_input_embeddings()

    @torch.no_grad()
    def vec(txt: str) -> torch.Tensor:
        ids = tok(txt, return_tensors="pt").input_ids.to(device)
        return F.normalize(embed_fn(ids).float().mean(dim=1).squeeze(0), dim=0)

    def fmt(sys_p: str, usr_p: str) -> str:
        return tok.apply_chat_template([{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}], tokenize=False, add_generation_prompt=True)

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
    )

    def verify(arm: str, raw: str, target) -> Tuple[bool, str]:
        if arm == "py_alg":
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
        if arm == "c99":
            return run_c_test(raw, target)
        if arm == "awk":
            return run_awk_test(raw, target[0], target[1], target[2])
        return run_rustc_test(raw, target, allow_strip=False)

    active_arm = None
    swap_ms = []
    routed_ok = 0
    t1_scores = {k: 0 for k in ARMS}
    t3_scores = {k: 0 for k in ARMS}
    t5_scores = {k: 0 for k in ARMS}
    tot_calls = 0
    temps = {2: 0.35, 3: 0.55, 4: 0.72, 5: 0.82}

    with torch.no_grad():
        for true_idx, sys_p, usr_p, target, max_tok in eval_items:
            true_arm = ARMS[true_idx]
            p_txt = fmt(sys_p, usr_p)
            pred_arm = ARMS[int((vec(p_txt) @ W_loaded).argmax().item())]
            if pred_arm == true_arm:
                routed_ok += 1
            if pred_arm != active_arm:
                t_s = time.perf_counter()
                for k, dw in deltas[pred_arm].items():
                    getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.copy_(bw[k] + dw)
                torch.cuda.synchronize()
                swap_ms.append((time.perf_counter() - t_s) * 1000.0)
                active_arm = pred_arm

            ids = tok(p_txt, return_tensors="pt").input_ids.to(device)
            out = host.generate(ids, max_new_tokens=max_tok, do_sample=False, pad_token_id=tok.eos_token_id)
            cur_raw = tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True)
            tot_calls += 1
            ok, cur_err = verify(pred_arm, cur_raw, target)
            if ok:
                t1_scores[true_arm] += 1
                t3_scores[true_arm] += 1
                t5_scores[true_arm] += 1
                continue

            for turn in range(2, 6):
                if turn == 5:
                    fb_txt = p_txt  # Clean-prompt escape from local minimum
                else:
                    fb_txt = fmt(
                        sys_p,
                        f"{usr_p}\n\nYour previous attempt:\n{cur_raw.strip()[:350]}\n\nFailed verification with:\n{cur_err}\n\nFix the bug and output ONLY valid raw output with zero markdown fences.",
                    )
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
    verdict = "KEEP" if (sha_ok and routed_ok == 108 and t5_tot >= 98) else "KILL"
    elapsed = round(time.time() - t0, 2)
    print(f"\nWAVE 83 VERDICT: {verdict} | SHA={sha_ok} | Router={routed_ok}/108 | Swap={mean_swap:.2f}ms | Turn1={t1_tot}/108 -> Turn3={t3_tot}/108 -> Turn5={t5_tot}/108 ({t5_tot/108*100:.1f}%!) | Calls={tot_calls} | {elapsed:.2f}s", flush=True)
    print(f"  Turn5 Breakdown: {t5_scores}", flush=True)

    out_obj = {
        "wave": "wave83_10skill_selfdebug_turn5",
        "hardware": hw,
        "sha256_ok": sha_ok,
        "router_acc_108": routed_ok,
        "mean_hotswap_ms": round(mean_swap, 3),
        "turn1_total_108": t1_tot,
        "turn3_total_108": t3_tot,
        "turn5_total_108": t5_tot,
        "turn1_breakdown": t1_scores,
        "turn3_breakdown": t3_scores,
        "turn5_breakdown": t5_scores,
        "total_model_calls": tot_calls,
        "verdict": verdict,
        "elapsed_s": elapsed,
    }
    Path("/tmp/wave83_selfdebug_results.json").write_text(json.dumps(out_obj, indent=2))


if __name__ == "__main__":
    main()

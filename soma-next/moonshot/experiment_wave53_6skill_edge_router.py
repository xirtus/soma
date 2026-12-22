#!/usr/bin/env python3
"""experiment_wave53_6skill_edge_router.py — Wave 53 Colab Local Fast RSI Milestone (`MB-213`):

Tests **MB-213 (6-Skill Zero-Parameter Dynamic Edge Router on ONE `1.55 GB Q4_1 3B` Host)**:
  - Combines ALL SIX zero-teacher RSI skills (`~744 KB` total cartridge library):
      1. `bug`: `[rsi-rust-gen3-r4, cot-proxy-frontier-r4]` (Rust bug fixes, 13/16)
      2. `rs_alg`: `[rsi-polymath-gen1-r4]` (From-scratch Rust algorithms, 10/12)
      3. `py_alg`: `[rsi-cross-lang-py-rs-r4]` (Python algorithms, 7/10)
      4. `sql`: `[rsi-sql-gen1-r4]` (`sqlite3` SQL queries, 7/10)
      5. `json`: `[rsi-json-gen1-r4]` (JSON/tool-use, 10/10)
      6. `math`: `[rsi-math-gen1-r4]` (Concise Math, 7/10)
  - Routes across all `68` unseen tasks with `0` extra runtime parameters and `< 5 ms` GPU hot-swap!
  - Keep Gate: `router_acc >= 64/68`, `total_passed >= 53/68`, `swap <= 20 ms`!
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_gate  # noqa: E402
from experiment_mb079_r002_svd_guarded_10node_hive import apply_svd_guarded_hive  # noqa: E402
from experiment_omni_m3_voice_physicist_cartridge import HOST_3B  # noqa: E402
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import (  # noqa: E402
    O1MaskWrapper,
    ensure_rustc,
    eval_ppl,
    quantize_spine_asym_4bit_inplace,
)
from experiment_wave24_rsi_3gen_and_fast_m5_target import (  # noqa: E402
    RSI_RUST_SYS,
    RSI_TRAIN_16,
    RSI_UNSEEN_16,
    run_rustc_test,
)
from experiment_wave29_hard_rust_algorithms_and_3b_to_1p5b_rsi import (  # noqa: E402
    ALGO_SYS,
    ALGO_TRAIN_8,
    ALGO_UNSEEN_12,
)
from experiment_wave35_cross_lang_python_rust_rsi import (  # noqa: E402
    PY_SYS,
    PY_TRAIN_8,
    PY_UNSEEN_10,
    run_py_test,
)
from experiment_wave39_sqlite_sql_zero_teacher_rsi import (  # noqa: E402
    SQL_SYS,
    SQL_TRAIN_8,
    SQL_UNSEEN_10,
    run_sql_test,
)
from experiment_wave48_json_tooluse_rsi import (  # noqa: E402
    JSON_SYS,
    JSON_TRAIN_8,
    JSON_UNSEEN_10,
    run_json_test,
)
from experiment_wave51_concise_math_rsi import (  # noqa: E402
    MATH_SYS,
    MATH_TRAIN_8,
    MATH_UNSEEN_10,
    check_math,
)


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    here = Path(__file__).resolve().parent
    print("=" * 94)
    print(f"WAVE 53 `MB-213` 6-SKILL DYNAMIC EDGE ROUTER (68 UNSEEN TASKS) on {hw}")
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

    base_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)

    p_bug = Path("/tmp/rsi-rust-gen3-r4.soma_cart")
    if not p_bug.exists():
        p_bug = Path("/tmp/rsi-monotone-gen1-r4.soma_cart")
    c_bug = load_soma_cart(str(p_bug), device)[0]
    c_cot = load_soma_cart(str(here / "cot-proxy-frontier-r4.soma_cart"), device)[0]
    c_alg = load_soma_cart("/tmp/rsi-polymath-gen1-r4.soma_cart", device)[0]
    c_py = load_soma_cart("/tmp/rsi-cross-lang-py-rs-r4.soma_cart", device)[0]
    c_sql = load_soma_cart("/tmp/rsi-sql-gen1-r4.soma_cart", device)[0]
    c_js = load_soma_cart("/tmp/rsi-json-gen1-r4.soma_cart", device)[0]
    c_ma = load_soma_cart("/tmp/rsi-math-gen1-r4.soma_cart", device)[0]

    keys = sorted(set(c_bug.keys()) | set(c_cot.keys()) | set(c_alg.keys()) | set(c_py.keys()) | set(c_sql.keys()) | set(c_js.keys()) | set(c_ma.keys()))
    base_weights = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() for k in keys}

    def precompute_delta(carts) -> Dict[Tuple[int, str], torch.Tensor]:
        apply_svd_guarded_hive(host, base_weights, carts, orthogonal=True)
        return {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach() - base_weights[k] for k in keys}

    deltas = {
        "bug": precompute_delta([c_bug, c_cot]),
        "rs_alg": precompute_delta([c_alg]),
        "py_alg": precompute_delta([c_py]),
        "sql": precompute_delta([c_sql]),
        "json": precompute_delta([c_js]),
        "math": precompute_delta([c_ma]),
    }
    apply_svd_guarded_hive(host, base_weights, [], orthogonal=True)

    @torch.no_grad()
    def mount_delta(delta: Dict[Tuple[int, str], torch.Tensor]) -> float:
        t_s = time.perf_counter()
        for k, dw in delta.items():
            getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.copy_(base_weights[k] + dw)
        torch.cuda.synchronize()
        return (time.perf_counter() - t_s) * 1000.0

    embed_fn = host.get_input_embeddings()

    @torch.no_grad()
    def prompt_vec(txt: str) -> torch.Tensor:
        ids = tok(txt, return_tensors="pt").input_ids.to(device)
        return F.normalize(embed_fn(ids).float().mean(dim=1).squeeze(0), dim=0)

    def fmt(sys_p: str, usr_p: str) -> str:
        return tok.apply_chat_template([{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}], tokenize=False, add_generation_prompt=True)

    centroids = {
        "bug": F.normalize(torch.stack([prompt_vec(fmt(RSI_RUST_SYS, p)) for _tid, p, _h in RSI_TRAIN_16]).mean(dim=0), dim=0),
        "rs_alg": F.normalize(torch.stack([prompt_vec(fmt(ALGO_SYS, p)) for p, _h in ALGO_TRAIN_8]).mean(dim=0), dim=0),
        "py_alg": F.normalize(torch.stack([prompt_vec(fmt(PY_SYS, p)) for p, _h in PY_TRAIN_8]).mean(dim=0), dim=0),
        "sql": F.normalize(torch.stack([prompt_vec(fmt(SQL_SYS, p)) for p, _e in SQL_TRAIN_8]).mean(dim=0), dim=0),
        "json": F.normalize(torch.stack([prompt_vec(fmt(JSON_SYS, p)) for p, _c in JSON_TRAIN_8]).mean(dim=0), dim=0),
        "math": F.normalize(torch.stack([prompt_vec(fmt(MATH_SYS, p)) for p, _v in MATH_TRAIN_8]).mean(dim=0), dim=0),
    }

    eval_items = (
        [("bug", RSI_RUST_SYS, p, h, 128) for _tid, p, h in RSI_UNSEEN_16]
        + [("rs_alg", ALGO_SYS, p, h, 220) for p, h in ALGO_UNSEEN_12]
        + [("py_alg", PY_SYS, p, h, 200) for p, h in PY_UNSEEN_10]
        + [("sql", SQL_SYS, p, e, 160) for p, e in SQL_UNSEEN_10]
        + [("json", JSON_SYS, p, c, 128) for p, c in JSON_UNSEEN_10]
        + [("math", MATH_SYS, p, v, 120) for p, v in MATH_UNSEEN_10]
    )

    active_arm = None
    swap_ms = []
    routed_ok = 0
    scores = {"bug": 0, "rs_alg": 0, "py_alg": 0, "sql": 0, "json": 0, "math": 0}

    with torch.no_grad():
        for true_arm, sys_p, usr_p, target, max_tok in eval_items:
            p_txt = fmt(sys_p, usr_p)
            v = prompt_vec(p_txt)
            pred_arm = max(centroids.keys(), key=lambda arm: float(torch.dot(v, centroids[arm])))
            if pred_arm == true_arm:
                routed_ok += 1
            if pred_arm != active_arm:
                swap_ms.append(mount_delta(deltas[pred_arm]))
                active_arm = pred_arm
            inp = tok(p_txt, return_tensors="pt").to(device)
            out = host.generate(**inp, max_new_tokens=max_tok, do_sample=False, pad_token_id=tok.eos_token_id)
            raw = tok.decode(out[0][inp["input_ids"].shape[1] :], skip_special_tokens=True)
            if true_arm == "py_alg":
                ok = run_py_test(raw, target)[0]
            elif true_arm == "sql":
                ok = run_sql_test(raw, target)[0]
            elif true_arm == "json":
                ok = run_json_test(raw, target)[0]
            elif true_arm == "math":
                ok = check_math(raw, target)[0]
            else:
                ok = run_rustc_test(raw, target, allow_strip=False)[0]
            if ok:
                scores[true_arm] += 1

    mean_swap = sum(swap_ms) / max(len(swap_ms), 1)
    tot_ok = sum(scores.values())
    keep = (routed_ok >= 64) and (tot_ok >= 53) and (mean_swap <= 20.0)
    out = {
        "wave": "wave53_6skill_edge_router",
        "hardware": hw,
        "base_ppl": round(base_ppl, 4),
        "router_acc_68": routed_ok,
        "mean_hotswap_ms": round(mean_swap, 3),
        "total_passed_68": tot_ok,
        "breakdown": scores,
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave53_6skill_router_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 53 VERDICT: {out['verdict']} | Router={routed_ok}/68 | Swap={mean_swap:.2f}ms | Total={tot_ok}/68 ({tot_ok/68*100:.1f}%) | {scores} | {out['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()

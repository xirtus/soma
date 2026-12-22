#!/usr/bin/env python3
"""experiment_wave71_9skill_router_and_agentic.py — Wave 71 Colab Milestone (`MB-231`):

Tests **MB-231 (9-Skill Zero-Parameter Dynamic Edge Router + 3-Turn Agentic Loop on ONE `1.55 GB 3B` Host)**:
  - Combines ALL NINE zero-teacher RSI skills (`~1.12 MB` total cartridge library):
      1. `bug` (Rust bugs)
      2. `rs_alg` (Rust algorithms)
      3. `py_alg` (Python algorithms)
      4. `sql` (`sqlite3` SQL)
      5. `json` (JSON / Tool-Use)
      6. `math` (Concise Math)
      7. `regex` (Regex synthesis)
      8. `bash` (POSIX Bash CLI)
      9. `c99` (C99 Systems `gcc`, 10/10!)
  - Evaluates Turn-1 (`1x` greedy) and Turn-3 (execution-feedback repair) across all `98` unseen tasks!
  - Keep Gate: `router_acc >= 94/98`, `swap <= 20 ms`, `turn1_total >= 78/98`, AND `turn3_total >= 82/98 (83.7%+)`!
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
from experiment_mb079_r002_svd_guarded_10node_hive import apply_svd_guarded_hive  # noqa: E402
from experiment_omni_m3_voice_physicist_cartridge import HOST_3B  # noqa: E402
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import (  # noqa: E402
    O1MaskWrapper,
    ensure_rustc,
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
from experiment_wave60_regex_zero_teacher_rsi import (  # noqa: E402
    REGEX_SYS,
    REGEX_TRAIN_8,
    REGEX_UNSEEN_10,
    run_regex_test,
)
from experiment_wave64_bash_cli_zero_teacher_rsi import (  # noqa: E402
    BASH_SYS,
    BASH_TRAIN_8,
    BASH_UNSEEN_10,
    run_bash_test,
)
from experiment_wave68_c99_systems_rsi import (  # noqa: E402
    C_SYS,
    C_TRAIN_8,
    C_UNSEEN_10,
    run_c_test,
)


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    here = Path(__file__).resolve().parent
    print("=" * 94)
    print(f"WAVE 71 `MB-231` 9-SKILL EDGE ROUTER + AGENTIC LOOP (98 UNSEEN TASKS) on {hw}")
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
    c_rx = load_soma_cart("/tmp/rsi-regex-gen1-r4.soma_cart", device)[0]
    c_sh = load_soma_cart("/tmp/rsi-bash-gen1-r4.soma_cart", device)[0]
    c_c = load_soma_cart("/tmp/rsi-c99-gen1-r4.soma_cart", device)[0]

    keys = sorted(set(c_bug.keys()) | set(c_cot.keys()) | set(c_alg.keys()) | set(c_py.keys()) | set(c_sql.keys()) | set(c_js.keys()) | set(c_ma.keys()) | set(c_rx.keys()) | set(c_sh.keys()) | set(c_c.keys()))
    bw = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() for k in keys}

    def precompute_delta(carts) -> Dict[Tuple[int, str], torch.Tensor]:
        apply_svd_guarded_hive(host, bw, carts, orthogonal=True)
        return {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach() - bw[k] for k in keys}

    deltas = {
        "bug": precompute_delta([c_bug, c_cot]),
        "rs_alg": precompute_delta([c_alg]),
        "py_alg": precompute_delta([c_py]),
        "sql": precompute_delta([c_sql]),
        "json": precompute_delta([c_js]),
        "math": precompute_delta([c_ma]),
        "regex": precompute_delta([c_rx]),
        "bash": precompute_delta([c_sh]),
        "c99": precompute_delta([c_c]),
    }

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
        "regex": F.normalize(torch.stack([prompt_vec(fmt(REGEX_SYS, p)) for p, _p, _n in REGEX_TRAIN_8]).mean(dim=0), dim=0),
        "bash": F.normalize(torch.stack([prompt_vec(fmt(BASH_SYS, p)) for p, _f, _e in BASH_TRAIN_8]).mean(dim=0), dim=0),
        "c99": F.normalize(torch.stack([prompt_vec(fmt(C_SYS, p)) for p, _h in C_TRAIN_8]).mean(dim=0), dim=0),
    }

    eval_items = (
        [("bug", RSI_RUST_SYS, p, h, 128) for _tid, p, h in RSI_UNSEEN_16]
        + [("rs_alg", ALGO_SYS, p, h, 220) for p, h in ALGO_UNSEEN_12]
        + [("py_alg", PY_SYS, p, h, 200) for p, h in PY_UNSEEN_10]
        + [("sql", SQL_SYS, p, e, 160) for p, e in SQL_UNSEEN_10]
        + [("json", JSON_SYS, p, c, 128) for p, c in JSON_UNSEEN_10]
        + [("math", MATH_SYS, p, v, 120) for p, v in MATH_UNSEEN_10]
        + [("regex", REGEX_SYS, p, (pos, neg), 96) for p, pos, neg in REGEX_UNSEEN_10]
        + [("bash", BASH_SYS, p, (files, exp), 96) for p, files, exp in BASH_UNSEEN_10]
        + [("c99", C_SYS, p, h, 160) for p, h in C_UNSEEN_10]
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
        return run_rustc_test(raw, target, allow_strip=False)

    active_arm = None
    swap_ms = []
    routed_ok = 0
    t1_scores = {k: 0 for k in deltas}
    t3_scores = {k: 0 for k in deltas}
    tot_calls = 0

    with torch.no_grad():
        for true_arm, sys_p, usr_p, target, max_tok in eval_items:
            p_txt = fmt(sys_p, usr_p)
            v = prompt_vec(p_txt)
            pred_arm = max(centroids.keys(), key=lambda arm: float(torch.dot(v, centroids[arm])))
            if pred_arm == true_arm:
                routed_ok += 1
            if pred_arm != active_arm:
                t_s = time.perf_counter()
                for k, dw in deltas[pred_arm].items():
                    getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.copy_(bw[k] + dw)
                torch.cuda.synchronize()
                swap_ms.append((time.perf_counter() - t_s) * 1000.0)
                active_arm = pred_arm

            inp = tok(p_txt, return_tensors="pt").to(device)
            out = host.generate(**inp, max_new_tokens=max_tok, do_sample=False, pad_token_id=tok.eos_token_id)
            tot_calls += 1
            raw = tok.decode(out[0][inp["input_ids"].shape[1] :], skip_special_tokens=True)
            ok, err = verify(true_arm, raw, target)
            if ok:
                t1_scores[true_arm] += 1
                t3_scores[true_arm] += 1
                continue

            cur_raw, cur_err = raw, err
            solved = False
            for _turn in (2, 3):
                fb = fmt(sys_p, f"{usr_p}\n\nPrevious attempt:\n{cur_raw}\n\nVerification error:\n{cur_err}\n\nFix it cleanly.")
                in_fb = tok(fb, return_tensors="pt").to(device)
                o_fb = host.generate(**in_fb, max_new_tokens=max_tok, do_sample=True, temperature=0.45, top_p=0.92, pad_token_id=tok.eos_token_id)
                tot_calls += 1
                cand = "\n".join(ln for ln in tok.decode(o_fb[0][in_fb["input_ids"].shape[1] :], skip_special_tokens=True).splitlines() if not ln.strip().startswith("```")).strip()
                ok2, err2 = verify(true_arm, cand, target)
                if ok2:
                    solved = True
                    break
                cur_raw, cur_err = cand, err2
            if solved:
                t3_scores[true_arm] += 1

    mean_swap = sum(swap_ms) / max(len(swap_ms), 1)
    t1_tot = sum(t1_scores.values())
    t3_tot = sum(t3_scores.values())
    keep = (routed_ok >= 94) and (mean_swap <= 20.0) and (t1_tot >= 78) and (t3_tot >= 82)
    out = {
        "wave": "wave71_9skill_router_and_agentic",
        "hardware": hw,
        "router_acc_98": routed_ok,
        "mean_hotswap_ms": round(mean_swap, 3),
        "turn1_total_98": t1_tot,
        "turn3_total_98": t3_tot,
        "turn1_breakdown": t1_scores,
        "turn3_breakdown": t3_scores,
        "total_model_calls": tot_calls,
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave71_9skill_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 71 VERDICT: {out['verdict']} | Router={routed_ok}/98 | Swap={mean_swap:.2f}ms | Turn1={t1_tot}/98 -> Turn3={t3_tot}/98 ({t3_tot/98*100:.1f}%!) | Calls={tot_calls} | {out['elapsed_s']}s", flush=True)
    print(f"  Turn3 Breakdown: {t3_scores}", flush=True)


if __name__ == "__main__":
    main()

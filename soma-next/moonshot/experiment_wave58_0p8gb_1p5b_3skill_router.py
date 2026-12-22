#!/usr/bin/env python3
"""experiment_wave58_0p8gb_1p5b_3skill_router.py — Wave 58 Colab Local Fast RSI Milestone (`MB-218`):

Tests **MB-218 (Sub-1 GB `0.80 GB Q4_1 1.5B` 3-Skill Dynamic Edge Router: Rust Bugs + JSON/Tool-Use + SQL)**:
  - Combines THREE `94.42 KB` cartridges (`283.3 KB` total!) on **`0.80 GB Q4_1 1.5B`** (`< 1 GB` RAM!):
      1. `bug`: `/tmp/rsi-3b-to-1p5b-r4.soma_cart` (`11/16` Rust bug fixes)
      2. `json`: `/tmp/rsi-json-math-3b-to-1p5b-r4.soma_cart` (`10/10` JSON/tool-use)
      3. `sql`: `/tmp/rsi-sql-3b-to-1p5b-r4.soma_cart` (`7/10` SQLite SQL)
  - Routes across all `36` unseen tasks with `< 3 ms` GPU hot-swap!
  - Keep Gate: `router_acc >= 35/36`, `bugs >= 10/16`, `json >= 9/10`, `sql >= 6/10`, `swap <= 10 ms`!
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


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"WAVE 58 `MB-218` SUB-1GB (`0.80 GB Q4_1 1.5B`) 3-SKILL EDGE ROUTER (36 TASKS) on {hw}")
    print("=" * 94, flush=True)

    ensure_rustc()
    HOST_1P5B = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
    tok = AutoTokenizer.from_pretrained(HOST_1P5B)
    host = AutoModelForCausalLM.from_pretrained(HOST_1P5B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    host.eval()
    for p in host.parameters():
        p.requires_grad_(False)
    quantize_spine_asym_4bit_inplace(host, 64)
    n_layers = len(host.model.layers)
    full_set = {0, 4, 8, 12, 16, 20, 24, n_layers - 1}
    for i in range(n_layers):
        host.model.layers[i] = O1MaskWrapper(host.model.layers[i], sink=4, win=128, enabled=(i not in full_set))

    base_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)

    c_bug = load_soma_cart("/tmp/rsi-3b-to-1p5b-r4.soma_cart", device)[0]
    c_js = load_soma_cart("/tmp/rsi-json-math-3b-to-1p5b-r4.soma_cart", device)[0]
    c_sql = load_soma_cart("/tmp/rsi-sql-3b-to-1p5b-r4.soma_cart", device)[0]
    keys = sorted(set(c_bug.keys()) | set(c_js.keys()) | set(c_sql.keys()))
    bw = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() for k in keys}

    def precompute_delta(carts) -> Dict[Tuple[int, str], torch.Tensor]:
        apply_svd_guarded_hive(host, bw, carts, orthogonal=True)
        return {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach() - bw[k] for k in keys}

    deltas = {"bug": precompute_delta([c_bug]), "json": precompute_delta([c_js]), "sql": precompute_delta([c_sql])}
    apply_svd_guarded_hive(host, bw, [], orthogonal=True)

    @torch.no_grad()
    def mount_delta(delta: Dict[Tuple[int, str], torch.Tensor]) -> float:
        t_s = time.perf_counter()
        for k, dw in delta.items():
            getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.copy_(bw[k] + dw)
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
        "json": F.normalize(torch.stack([prompt_vec(fmt(JSON_SYS, p)) for p, _c in JSON_TRAIN_8]).mean(dim=0), dim=0),
        "sql": F.normalize(torch.stack([prompt_vec(fmt(SQL_SYS, p)) for p, _e in SQL_TRAIN_8]).mean(dim=0), dim=0),
    }

    eval_items = (
        [("bug", RSI_RUST_SYS, p, h, 128) for _tid, p, h in RSI_UNSEEN_16]
        + [("json", JSON_SYS, p, c, 128) for p, c in JSON_UNSEEN_10]
        + [("sql", SQL_SYS, p, e, 160) for p, e in SQL_UNSEEN_10]
    )

    active_arm = None
    swap_ms = []
    routed_ok = 0
    scores = {"bug": 0, "json": 0, "sql": 0}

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
            if true_arm == "json":
                ok = run_json_test(raw, target)[0]
            elif true_arm == "sql":
                ok = run_sql_test(raw, target)[0]
            else:
                ok = run_rustc_test(raw, target, allow_strip=False)[0]
            if ok:
                scores[true_arm] += 1

    mean_swap = sum(swap_ms) / max(len(swap_ms), 1)
    tot_ok = sum(scores.values())
    keep = (routed_ok >= 35) and (scores["bug"] >= 10) and (scores["json"] >= 9) and (scores["sql"] >= 6) and (mean_swap <= 10.0)
    out = {
        "wave": "wave58_0p8gb_1p5b_3skill_router",
        "hardware": hw,
        "base_ppl": round(base_ppl, 4),
        "router_acc_36": routed_ok,
        "mean_hotswap_ms": round(mean_swap, 3),
        "total_passed_36": tot_ok,
        "bugs_16": scores["bug"],
        "json_10": scores["json"],
        "sql_10": scores["sql"],
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave58_1p5b_3skill_router_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 58 VERDICT: {out['verdict']} | Router={routed_ok}/36 | Swap={mean_swap:.2f}ms | Total={tot_ok}/36 ({tot_ok/36*100:.1f}%) | Bugs={scores['bug']}/16 JSON={scores['json']}/10 SQL={scores['sql']}/10 | {out['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()

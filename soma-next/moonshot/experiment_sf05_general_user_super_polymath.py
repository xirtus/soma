#!/usr/bin/env python3
"""experiment_sf05_general_user_super_polymath.py — SOMA SKILL-FACTORY WAVE 4 (SF-05):
UNIFIED 4-SKILL GENERAL-USER EVERYDAY SUPER-POLYMATH ON ONE `1.55 GB Q4_1 3B` SPINE
(JSON/MCP TOOL-CALL + SAFE SHELL/DEVOPS + SQL ANALYST + PYTHON/APPSEC DEBUGGER = 497.7 KB TOTAL!)

Tests whether ALL 4 newly forged General-User Skill-Factory cartridges can be fused SIMULTANEOUSLY
into ONE `1.55 GB Q4_1 3B` spine via SVD-Guarded Orthogonal Fusion (`MB-079_r002`) in `<100 ms`:
  1. `json-mcp-toolcall-14b-r4.soma_cart` (`124.42 KB`, strict MCP JSON tool-calling)
  2. `shell-devops-safe-14b-r4.soma_cart` (`124.42 KB`, real sandboxed bash execution)
  3. `sql-data-analyst-14b-r4.soma_cart` (`124.42 KB`, real sqlite3 multi-table queries)
  4. `python-appsec-debug-14b-r4.soma_cart` (`124.42 KB`, real executable Python/AppSec tests)
Evaluates ALL 48 strictly unseen deterministic verifier-gated tasks (12 JSON + 12 Shell + 12 SQL
+ 12 Python/AppSec = 48 unseen real-world tasks!) on:
  - Pristine `1.55 GB Q4_1 3B`
  - Unified 4-Skill General-User Super-Polymath (`497.7 KB` total, single spine, 0 extra VRAM!)
Keep Gate: Unified 4-Skill Polymath beats Pristine 3B by >= +20.0 pp (+10/48 unseen tasks!) across
all 4 everyday domains simultaneously with Core PPL drift <= +0.50%!
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_gate  # noqa: E402
from experiment_mb079_r002_svd_guarded_10node_hive import apply_svd_guarded_hive  # noqa: E402
from experiment_omni_m3_voice_physicist_cartridge import HOST_3B  # noqa: E402
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import (  # noqa: E402
    O1MaskWrapper,
    eval_ppl,
    quantize_spine_asym_4bit_inplace,
)
from experiment_sf01_sql_analyst_cartridge import SQL_UNSEEN, eval_sql_suite  # noqa: E402
from experiment_sf02_json_mcp_toolcall_cartridge import TOOL_UNSEEN, eval_tool_suite  # noqa: E402
from experiment_sf03_shell_devops_cartridge import SH_UNSEEN, eval_sh_suite  # noqa: E402
from experiment_sf04_python_appsec_debugger_cartridge import PY_UNSEEN, eval_py_suite  # noqa: E402


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"=== [SF-05: UNIFIED 4-SKILL GENERAL-USER SUPER-POLYMATH (48 UNSEEN TASKS)] on {hw} ===", flush=True)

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

    c_json, _, _ = load_soma_cart("/tmp/json-mcp-toolcall-14b-r4.soma_cart", device)
    c_sh, _, _ = load_soma_cart("/tmp/shell-devops-safe-14b-r4.soma_cart", device)
    c_sql, _, _ = load_soma_cart("/tmp/sql-data-analyst-14b-r4.soma_cart", device)
    c_py, _, _ = load_soma_cart("/tmp/python-appsec-debug-14b-r4.soma_cart", device)
    base_weights = {
        key: getattr(host.model.layers[key[0]].layer.self_attn, key[1]).weight.detach().clone()
        for key in c_json.keys()
    }

    base_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    b_json, _ = eval_tool_suite(host, tok, device, TOOL_UNSEEN, "Base_JSON")
    b_sh, _ = eval_sh_suite(host, tok, device, SH_UNSEEN, "Base_Shell")
    b_sql, _ = eval_sql_suite(host, tok, device, SQL_UNSEEN, "Base_SQL")
    b_py, _ = eval_py_suite(host, tok, device, PY_UNSEEN, "Base_Py")
    b_tot = b_json + b_sh + b_sql + b_py
    print(f"\n  [Pristine 3B Q4_1] JSON={b_json}/12 | Shell={b_sh}/12 | SQL={b_sql}/12 | Py={b_py}/12 | Total={b_tot}/48 ({100*b_tot/48:.1f}%) | PPL={base_ppl:.4f}", flush=True)

    # Fuse all 4 everyday skills simultaneously via SVD-Guarded Orthogonal Fusion!
    fold_ms = apply_svd_guarded_hive(host, base_weights, [c_json, c_sh, c_sql, c_py], orthogonal=True)
    p_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    drift_pct = 100.0 * (p_ppl - base_ppl) / base_ppl
    p_json, _ = eval_tool_suite(host, tok, device, TOOL_UNSEEN, "Poly_JSON")
    p_sh, _ = eval_sh_suite(host, tok, device, SH_UNSEEN, "Poly_Shell")
    p_sql, _ = eval_sql_suite(host, tok, device, SQL_UNSEEN, "Poly_SQL")
    p_py, _ = eval_py_suite(host, tok, device, PY_UNSEEN, "Poly_Py")
    p_tot = p_json + p_sh + p_sql + p_py
    lift_pp = 100.0 * (p_tot - b_tot) / 48.0
    print(f"\n  [4-Skill Polymath | {fold_ms:.1f} ms] JSON={p_json}/12 | Shell={p_sh}/12 | SQL={p_sql}/12 | Py={p_py}/12 | Total={p_tot}/48 ({100*p_tot/48:.1f}%, {lift_pp:+.1f} pp!) | PPL={p_ppl:.4f} ({drift_pct:+.2f}%)", flush=True)

    keep = (p_tot >= b_tot + 10) and (drift_pct <= 0.50)
    out = {
        "experiment": "SF-05",
        "hw": hw,
        "elapsed_s": round(time.time() - t0, 1),
        "fold_ms": round(fold_ms, 2),
        "base": {"json": b_json, "shell": b_sh, "sql": b_sql, "py": b_py, "total": b_tot, "pct": round(100 * b_tot / 48, 2), "ppl": round(base_ppl, 4)},
        "polymath_4skill": {"json": p_json, "shell": p_sh, "sql": p_sql, "py": p_py, "total": p_tot, "pct": round(100 * p_tot / 48, 2), "ppl": round(p_ppl, 4), "drift_pct": round(drift_pct, 3)},
        "lift_pp": round(lift_pp, 2),
        "verdict": "KEEP" if keep else "KILL",
    }
    Path("/tmp/sf05_general_user_polymath_results.json").write_text(json.dumps(out, indent=2))
    print(f"\n=== [SF-05 VERDICT: {out['verdict']} | 4-Skill Polymath={p_tot}/48 vs Base={b_tot}/48 ({lift_pp:+.1f} pp!) | Drift={drift_pct:+.2f}% | {out['elapsed_s']}s] ===", flush=True)


if __name__ == "__main__":
    main()

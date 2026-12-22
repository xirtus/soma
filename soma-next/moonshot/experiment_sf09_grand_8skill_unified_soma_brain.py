#!/usr/bin/env python3
"""experiment_sf09_grand_8skill_unified_soma_brain.py — SOMA GRAND UNIFICATION (SF-09):
FUSING 8 COMPLETELY DISJOINT REAL-WORLD DOMAINS SIMULTANEOUSLY INTO ONE `1.55 GB Q4_1 3B` SPINE
(EXPLOITING THE 99.90% NATURAL ORTHOGONALITY LAW DISCOVERED IN SF-08!)

Fuses ALL 8 real A100-forged `.soma_cart` binaries (~1.12 MB total, 0 MB extra VRAM!):
  1. Strict JSON / MCP Tool-Calling (`json-mcp-toolcall-14b-r4.soma_cart`)
  2. Doumi YAML File-Automation (`file-automation-yaml-14b-r4.soma_cart`)
  3. Safe Shell / DevOps CLI (`shell-devops-safe-14b-r4.soma_cart`)
  4. SQL & Data Analyst (`sql-data-analyst-14b-r4.soma_cart`)
  5. Python & AppSec CoT-Proxy (`python-appsec-cotproxy-14b-r4.soma_cart`)
  6. Vocal Acoustics Physicist (`voice-physicist-14b.soma_cart`)
  7. Algorithmic Mathematician (`math-physicist-14b-r4.soma_cart`)
  8. Rust Borrow-Checker Reflex (`rust-borrow-reflex-14b-r4.soma_cart`)

Evaluates ALL 60 strictly unseen deterministic verifier-gated tasks across 5 diverse domains
(12 JSON/MCP + 12 Doumi YAML + 12 Safe Shell + 12 SQL + 12 Voice Acoustics = 60 unseen tasks!)
+ Core General Perplexity on ONE unified `1.55 GB Q4_1 3B` spine!
Keep Gate: Unified 8-Domain Soma Brain beats Pristine 3B by >= +30.0 pp (+18/60 unseen tasks!)
at Core PPL drift <= +0.50%!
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
import omni_gate  # noqa: E402
from experiment_mb079_r002_svd_guarded_10node_hive import apply_svd_guarded_hive  # noqa: E402
from experiment_omni_m3_voice_physicist_cartridge import (  # noqa: E402
    HOST_3B,
    eval_omni_suite,
)
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import (  # noqa: E402
    O1MaskWrapper,
    eval_ppl,
    quantize_spine_asym_4bit_inplace,
)
from experiment_sf01_sql_analyst_cartridge import SQL_UNSEEN, eval_sql_suite  # noqa: E402
from experiment_sf02_json_mcp_toolcall_cartridge import TOOL_UNSEEN, eval_tool_suite  # noqa: E402
from experiment_sf03_shell_devops_cartridge import SH_UNSEEN, eval_sh_suite  # noqa: E402
from experiment_sf07_doumi_yaml_automation_cartridge import YAML_UNSEEN, eval_yaml_suite  # noqa: E402


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"=== [SF-09: GRAND 8-DOMAIN UNIFIED SOMA BRAIN (60 UNSEEN TASKS)] on {hw} ===", flush=True)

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

    cart_paths = [
        "/tmp/json-mcp-toolcall-14b-r4.soma_cart",
        "/tmp/file-automation-yaml-14b-r4.soma_cart",
        "/tmp/shell-devops-safe-14b-r4.soma_cart",
        "/tmp/sql-data-analyst-14b-r4.soma_cart",
        "/tmp/python-appsec-cotproxy-14b-r4.soma_cart",
        "/content/voice-physicist-14b.soma_cart",
        "/content/math-physicist-14b-r4.soma_cart",
        "/content/rust-borrow-reflex-14b-r4.soma_cart",
    ]
    carts = [load_soma_cart(p, device)[0] for p in cart_paths]
    total_kb = sum(Path(p).stat().st_size for p in cart_paths) / 1024.0
    base_weights = {
        key: getattr(host.model.layers[key[0]].layer.self_attn, key[1]).weight.detach().clone()
        for key in carts[0].keys()
    }

    voice_cases = omni_gate.build_omni_ab_suite()
    # 1. Baseline Pristine 3B across 60 unseen tasks (5 domains x 12)
    base_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    b_json, _ = eval_tool_suite(host, tok, device, TOOL_UNSEEN, "Base_JSON")
    b_yaml, _ = eval_yaml_suite(host, tok, device, YAML_UNSEEN, "Base_YAML")
    b_sh, _ = eval_sh_suite(host, tok, device, SH_UNSEEN, "Base_Shell")
    b_sql, _ = eval_sql_suite(host, tok, device, SQL_UNSEEN, "Base_SQL")
    b_vox_res = eval_omni_suite(host, tok, device, voice_cases)
    b_vox = int(b_vox_res["joint_n"])
    b_tot = b_json + b_yaml + b_sh + b_sql + b_vox
    print(f"\n  [Pristine 3B Q4_1] JSON={b_json}/12 | YAML={b_yaml}/12 | Shell={b_sh}/12 | SQL={b_sql}/12 | Voice={b_vox}/12 | Total={b_tot}/60 ({100*b_tot/60:.1f}%) | PPL={base_ppl:.4f}", flush=True)

    # 2. Fuse ALL 8 Real-World Domains Simultaneously via SVD-Guarded Orthogonal Fusion!
    fold_ms = apply_svd_guarded_hive(host, base_weights, carts, orthogonal=True)
    p_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    drift_pct = 100.0 * (p_ppl - base_ppl) / base_ppl
    p_json, _ = eval_tool_suite(host, tok, device, TOOL_UNSEEN, "Brain8_JSON")
    p_yaml, _ = eval_yaml_suite(host, tok, device, YAML_UNSEEN, "Brain8_YAML")
    p_sh, _ = eval_sh_suite(host, tok, device, SH_UNSEEN, "Brain8_Shell")
    p_sql, _ = eval_sql_suite(host, tok, device, SQL_UNSEEN, "Brain8_SQL")
    p_vox_res = eval_omni_suite(host, tok, device, voice_cases)
    p_vox = int(p_vox_res["joint_n"])
    p_tot = p_json + p_yaml + p_sh + p_sql + p_vox
    lift_pp = 100.0 * (p_tot - b_tot) / 60.0
    print(f"\n  [8-Domain Soma Brain ({total_kb:.1f} KB, {fold_ms:.1f} ms)] JSON={p_json}/12 | YAML={p_yaml}/12 | Shell={p_sh}/12 | SQL={p_sql}/12 | Voice={p_vox}/12 | Total={p_tot}/60 ({100*p_tot/60:.1f}%, {lift_pp:+.1f} pp!) | PPL={p_ppl:.4f} ({drift_pct:+.2f}%)", flush=True)

    keep = (p_tot >= b_tot + 18) and (drift_pct <= 0.50)
    out = {
        "experiment": "SF-09",
        "hw": hw,
        "elapsed_s": round(time.time() - t0, 1),
        "n_fused_domains": len(carts),
        "total_cart_kb": round(total_kb, 2),
        "fold_ms": round(fold_ms, 2),
        "base": {"json": b_json, "yaml": b_yaml, "shell": b_sh, "sql": b_sql, "voice": b_vox, "total": b_tot, "pct": round(100 * b_tot / 60, 2), "ppl": round(base_ppl, 4)},
        "brain_8domain": {"json": p_json, "yaml": p_yaml, "shell": p_sh, "sql": p_sql, "voice": p_vox, "total": p_tot, "pct": round(100 * p_tot / 60, 2), "ppl": round(p_ppl, 4), "drift_pct": round(drift_pct, 3)},
        "lift_pp": round(lift_pp, 2),
        "verdict": "KEEP" if keep else "KILL",
    }
    Path("/tmp/sf09_grand_8domain_brain_results.json").write_text(json.dumps(out, indent=2))
    print(f"\n=== [SF-09 VERDICT: {out['verdict']} | 8-Domain Soma Brain={p_tot}/60 vs Base={b_tot}/60 ({lift_pp:+.1f} pp!) | Drift={drift_pct:+.2f}% | {out['elapsed_s']}s] ===", flush=True)


if __name__ == "__main__":
    main()

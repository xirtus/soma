#!/usr/bin/env python3
"""experiment_wave137_stiefel_10skill_merge.py — Wave 137 Moonshot (`MB-297`):

Pushes **Wall #4 Moonshot #39 (`Stiefel-OSRM` + `DoRA`)** from 6 skills (`47/60` in Wave 131)
to **10 simultaneous `1.5B` skills (`100` tasks, ZERO cartridge hot-swapping!)**:
  `c99`, `proto`, `dsc`, `py_alg`, `graph_dp`, `bash`, `sql`, `regex`, `awk`, `sed`
  - Keep Gate: `stiefel_total_100 >= naive_total_100 + 5` AND `stiefel_total_100 >= 70/100` AND `core_drift_pct <= +0.15%`.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_gate  # noqa: E402
from experiment_mb079_r002_svd_guarded_10node_hive import apply_svd_guarded_hive  # noqa: E402
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import (  # noqa: E402
    O1MaskWrapper,
    eval_ppl,
    quantize_spine_asym_4bit_inplace,
)
from experiment_wave35_cross_lang_python_rust_rsi import PY_SYS, PY_UNSEEN_10, run_py_test  # noqa: E402
from experiment_wave39_sqlite_sql_zero_teacher_rsi import SQL_SYS, SQL_UNSEEN_10, run_sql_test  # noqa: E402
from experiment_wave60_regex_zero_teacher_rsi import REGEX_SYS, REGEX_UNSEEN_10, run_regex_test  # noqa: E402
from experiment_wave64_bash_cli_zero_teacher_rsi import BASH_SYS, BASH_UNSEEN_10, run_bash_test  # noqa: E402
from experiment_wave68_c99_systems_rsi import C_SYS, C_UNSEEN_10, run_c_test  # noqa: E402
from experiment_wave80_awk_stream_rsi import AWK_SYS, AWK_UNSEEN_10, run_awk_test  # noqa: E402
from experiment_wave84_binary_proto_c99_rsi import PROTO_SYS, PROTO_UNSEEN_10  # noqa: E402
from experiment_wave90_graph_dp_python_rsi import GDP_SYS, GDP_UNSEEN_10  # noqa: E402
from experiment_wave102_sed_stream_cli_rsi import SED_SYS, SED_UNSEEN_10, run_sed_test  # noqa: E402
from experiment_wave106_embedded_ds_c99_rsi import DSC_SYS, DSC_UNSEEN_10  # noqa: E402


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"WAVE 137 `MB-297` STIEFEL-OSRM 10-SKILL ZERO-SWAP MERGE (100 TASKS) on {hw}")
    print("=" * 94, flush=True)

    HOST_1P5B = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
    tok = AutoTokenizer.from_pretrained(HOST_1P5B)
    host = AutoModelForCausalLM.from_pretrained(HOST_1P5B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    host.eval()
    for p in host.parameters():
        p.requires_grad_(False)
    quantize_spine_asym_4bit_inplace(host, 64)
    n15 = len(host.model.layers)
    full15 = {0, 4, 8, 12, 16, 20, 24, n15 - 1}
    for i in range(n15):
        host.model.layers[i] = O1MaskWrapper(host.model.layers[i], sink=4, win=128, enabled=(i not in full15))

    base_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)

    p_regex = "/tmp/rsi-regex-1p5b-gen1-r4.soma_cart" if Path("/tmp/rsi-regex-1p5b-gen1-r4.soma_cart").exists() else "/tmp/rsi-regex-3b-to-1p5b-r4.soma_cart"
    arm_specs = [
        ("c99", "/tmp/rsi-c99-3b-to-1p5b-r4.soma_cart", C_SYS, C_UNSEEN_10, 160),
        ("proto", "/tmp/rsi-proto-1p5b-gen1-r4.soma_cart", PROTO_SYS, PROTO_UNSEEN_10, 160),
        ("dsc", "/tmp/rsi-dsc-1p5b-gen1-r4.soma_cart", DSC_SYS, DSC_UNSEEN_10, 160),
        ("py_alg", "/tmp/rsi-pyalg-1p5b-gen1-r4.soma_cart", PY_SYS, PY_UNSEEN_10, 180),
        ("graph_dp", "/tmp/rsi-graphdp-1p5b-gen1-r4.soma_cart", GDP_SYS, GDP_UNSEEN_10, 180),
        ("bash", "/tmp/rsi-bash-3b-to-1p5b-r4.soma_cart", BASH_SYS, BASH_UNSEEN_10, 96),
        ("sql", "/tmp/rsi-sql-3b-to-1p5b-r4.soma_cart", SQL_SYS, SQL_UNSEEN_10, 160),
        ("regex", p_regex, REGEX_SYS, REGEX_UNSEEN_10, 96),
        ("awk", "/tmp/rsi-awk-1p5b-gen1-r4.soma_cart", AWK_SYS, AWK_UNSEEN_10, 80),
        ("sed", "/tmp/rsi-sed-1p5b-gen1-r4.soma_cart", SED_SYS, SED_UNSEEN_10, 64),
    ]
    carts = {nm: load_soma_cart(p, device)[0] for nm, p, _s, _u, _m in arm_specs}
    keys = sorted(set().union(*[c.keys() for c in carts.values()]))
    bw = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() for k in keys}
    rn = {k: w.float().norm(dim=1, keepdim=True).clamp_min(1e-8) for k, w in bw.items()}

    deltas = {}
    for nm, _p, _s, _u, _m in arm_specs:
        apply_svd_guarded_hive(host, bw, [carts[nm]], orthogonal=True)
        deltas[nm] = {k: (getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach() - bw[k]).float() for k in keys}

    def fmt(sys_p: str, usr_p: str) -> str:
        return tok.apply_chat_template([{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}], tokenize=False, add_generation_prompt=True)

    @torch.no_grad()
    def eval_100(tag: str) -> dict:
        res = {}
        tot = 0
        for nm, _p, sys_p, items, max_t in arm_specs:
            ok = 0
            for item in items:
                inp = tok(fmt(sys_p, item[0]), return_tensors="pt").to(device)
                out = host.generate(**inp, max_new_tokens=max_t, do_sample=False, pad_token_id=tok.eos_token_id)
                raw = tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)
                if nm in ("c99", "proto", "dsc"):
                    passed = run_c_test(raw, item[1])[0]
                elif nm in ("py_alg", "graph_dp"):
                    passed = run_py_test(raw, item[1])[0]
                elif nm == "sql":
                    passed = run_sql_test(raw, item[1])[0]
                elif nm == "regex":
                    passed = run_regex_test(raw, item[1], item[2])[0]
                elif nm == "bash":
                    passed = run_bash_test(raw, item[1], item[2])[0]
                elif nm == "awk":
                    passed = run_awk_test(raw, item[1], item[2], item[3])[0]
                else:
                    passed = run_sed_test(raw, item[1], item[2], item[3])[0]
                if passed:
                    ok += 1
            res[nm] = ok
            tot += ok
        print(f"  [{tag}] Total={tot}/100 | {res}", flush=True)
        return {"total": tot, "by_arm": res}

    with torch.no_grad():
        for k in keys:
            avg_dw = sum(deltas[nm][k] for nm, *_ in arm_specs) / float(len(arm_specs))
            getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.copy_((bw[k].float() + avg_dw).to(bw[k].dtype))
    drift_naive = (eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
    r_naive = eval_100("Naive-Avg-10Skill")

    with torch.no_grad():
        for k in keys:
            Q_used = None
            merged = torch.zeros_like(deltas["c99"][k])
            for nm, *_ in arm_specs:
                d = deltas[nm][k]
                d_orth = d - (d @ Q_used) @ Q_used.t() if Q_used is not None else d
                merged += d_orth
                _U, _S, V = torch.svd_lowrank(d_orth, q=6, niter=2)
                V4 = V[:, :4]
                Q_used = torch.linalg.qr(V4)[0] if Q_used is None else torch.linalg.qr(torch.cat([Q_used, V4], dim=1))[0][:, :40]
            w_dora = rn[k] * F.normalize(bw[k].float() + 0.25 * merged, dim=1, eps=1e-8)
            getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.copy_(w_dora.to(bw[k].dtype))
    drift_stiefel = (eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
    r_stiefel = eval_100("Stiefel-OSRM-10Skill+DoRA")

    keep = (r_stiefel["total"] >= r_naive["total"] + 5) and (r_stiefel["total"] >= 70) and (drift_stiefel <= 0.15)
    out = {
        "wave": "wave137_stiefel_10skill_merge",
        "hardware": hw,
        "naive_avg": {**r_naive, "drift_pct": round(drift_naive, 4)},
        "stiefel_osrm": {**r_stiefel, "drift_pct": round(drift_stiefel, 4)},
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave137_stiefel10_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 137 VERDICT: {out['verdict']} | Naive={r_naive['total']}/100 ({drift_naive:+.4f}%) | Stiefel={r_stiefel['total']}/100 ({drift_stiefel:+.4f}%) | {out['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""experiment_wave131_stiefel_osrm_6skill_merge.py — Wave 131 Moonshot #39 (`MB-291`):

Tests **Wall #4 Moonshot #39 (`Stiefel-OSRM` Orthogonal Subspace Merging, arXiv:2505.22934)**
+ **Wave 110 `DoRA` Row-Norm Lock** across **6 simultaneous `1.5B` skills (`c99`, `proto`, `dsc`, `py_alg`, `graph_dp`, `bash` — 60 tasks)**
with **ZERO cartridge hot-swapping**:
  - Compares `Naive Sum` vs `Stiefel-OSRM` (QR-orthogonalizing each skill's delta subspace against
    prior skills' row/col bases before merging, eliminating destructive crosstalk!) + `DoRA`.
  - Keep Gate: `stiefel_total_60 >= naive_total_60 + 3` AND `core_drift_pct <= +0.15%`.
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
from experiment_wave64_bash_cli_zero_teacher_rsi import BASH_SYS, BASH_UNSEEN_10, run_bash_test  # noqa: E402
from experiment_wave68_c99_systems_rsi import C_SYS, C_UNSEEN_10, run_c_test  # noqa: E402
from experiment_wave84_binary_proto_c99_rsi import PROTO_SYS, PROTO_UNSEEN_10  # noqa: E402
from experiment_wave90_graph_dp_python_rsi import GDP_SYS, GDP_UNSEEN_10  # noqa: E402
from experiment_wave106_embedded_ds_c99_rsi import DSC_SYS, DSC_UNSEEN_10  # noqa: E402


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    print("=" * 94)
    print(f"WAVE 131 `MB-291` STIEFEL-OSRM 6-SKILL ZERO-SWAP MERGE (60 TASKS) on {hw}")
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

    arm_specs = [
        ("c99", "/tmp/rsi-c99-3b-to-1p5b-r4.soma_cart", C_SYS, C_UNSEEN_10, 160),
        ("proto", "/tmp/rsi-proto-1p5b-gen1-r4.soma_cart", PROTO_SYS, PROTO_UNSEEN_10, 160),
        ("dsc", "/tmp/rsi-dsc-1p5b-gen1-r4.soma_cart", DSC_SYS, DSC_UNSEEN_10, 160),
        ("py_alg", "/tmp/rsi-pyalg-1p5b-gen1-r4.soma_cart", PY_SYS, PY_UNSEEN_10, 180),
        ("graph_dp", "/tmp/rsi-graphdp-1p5b-gen1-r4.soma_cart", GDP_SYS, GDP_UNSEEN_10, 180),
        ("bash", "/tmp/rsi-bash-3b-to-1p5b-r4.soma_cart", BASH_SYS, BASH_UNSEEN_10, 96),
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
    def eval_60(tag: str) -> dict:
        res = {}
        tot = 0
        for nm, _p, sys_p, items, max_t in arm_specs:
            ok = 0
            for item in items:
                usr_p = item[0]
                inp = tok(fmt(sys_p, usr_p), return_tensors="pt").to(device)
                out = host.generate(**inp, max_new_tokens=max_t, do_sample=False, pad_token_id=tok.eos_token_id)
                raw = tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)
                if nm in ("c99", "proto", "dsc"):
                    passed = run_c_test(raw, item[1])[0]
                elif nm in ("py_alg", "graph_dp"):
                    passed = run_py_test(raw, item[1])[0]
                else:
                    passed = run_bash_test(raw, item[1], item[2])[0]
                if passed:
                    ok += 1
            res[nm] = ok
            tot += ok
        print(f"  [{tag}] Total={tot}/60 | {res}", flush=True)
        return {"total": tot, "by_arm": res}

    # 1. Naive Avg
    with torch.no_grad():
        for k in keys:
            avg_dw = sum(deltas[nm][k] for nm, *_ in arm_specs) / float(len(arm_specs))
            getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.copy_((bw[k].float() + avg_dw).to(bw[k].dtype))
    drift_naive = (eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
    r_naive = eval_60("Naive-Avg-6Skill")

    # 2. Stiefel-OSRM: Gram-Schmidt orthogonalize each skill's top-4 right singular basis against prior skills
    with torch.no_grad():
        for k in keys:
            Q_used = None
            merged = torch.zeros_like(deltas["c99"][k])
            for nm, *_ in arm_specs:
                d = deltas[nm][k]
                if Q_used is not None:
                    d_orth = d - (d @ Q_used) @ Q_used.t()
                else:
                    d_orth = d
                merged += d_orth
                # Update Q_used with top-4 right singular vectors of d_orth
                _U, _S, V = torch.svd_lowrank(d_orth, q=6, niter=2)
                V4 = V[:, :4]
                if Q_used is None:
                    Q_used = torch.linalg.qr(V4)[0]
                else:
                    Q_used = torch.linalg.qr(torch.cat([Q_used, V4], dim=1))[0][:, :24]
            w_dora = rn[k] * F.normalize(bw[k].float() + 0.35 * merged, dim=1, eps=1e-8)
            getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.copy_(w_dora.to(bw[k].dtype))
    drift_stiefel = (eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS) - base_ppl) / base_ppl * 100.0
    r_stiefel = eval_60("Stiefel-OSRM+DoRA")

    keep = (r_stiefel["total"] >= r_naive["total"] + 3) and (drift_stiefel <= 0.15)
    out = {
        "wave": "wave131_stiefel_osrm_6skill_merge",
        "hardware": hw,
        "naive_avg": {**r_naive, "drift_pct": round(drift_naive, 4)},
        "stiefel_osrm": {**r_stiefel, "drift_pct": round(drift_stiefel, 4)},
        "verdict": "KEEP" if keep else "KILL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path("/tmp/wave131_stiefel_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nWAVE 131 VERDICT: {out['verdict']} | Naive={r_naive['total']}/60 ({drift_naive:+.4f}%) | Stiefel={r_stiefel['total']}/60 ({drift_stiefel:+.4f}%) | {out['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""experiment_mb100_r002_backbone_replacement_qwen3_1p7b.py — WILD BET #3 (`MB-100_r002`, KEEP #102 CANDIDATE!):
INTELLIGENCE WITHOUT A PERMANENT MODEL: FULL BACKBONE REPLACEMENT (`Qwen2.5-3B` -> `Qwen3-1.7B`)!

Directly executes ChatGPT's Wild Bet #3 ("Soma survives the replacement of its entire neural backbone"):
  - Completely discards `Qwen2.5-3B-Instruct` (3.09B params, 36 layers, Qwen2 architecture) and swaps in
    `Qwen/Qwen3-1.7B` (1.72B params — 44% SMALLER, 28 layers, Qwen3 architecture with QK-Norm!).
  - Takes 3 verified Portable Skill Packs originally created for `Qwen2.5-3B`:
      1. `WebGPU WGSL Compute Shaders` (`SF-31`: 8 portable golden pairs + 12 unseen tasks)
      2. `Hardened Production Dockerfiles` (`SF-36`: 8 portable golden pairs + 12 unseen tasks)
      3. `Advanced SQLite CTE & Window Analytics` (`SF-40`: 8 portable golden pairs + 12 unseen tasks)
  - Automatically re-crystallizes all 3 skills onto the brand-new `Qwen3-1.7B Q4_1 + O(1)-KV` spine
    as native Rank-4 `.soma_cart` binaries, folds ALL 3 SIMULTANEOUSLY via SVD-Guarded Orthogonal Fusion,
    and verifies on ALL 36 unseen tasks + Core PPL!
  - Keep Gate: Reborn `Qwen3-1.7B` 3-Domain Polymath beats Pristine `Qwen3-1.7B` by >= +60.0 pp (>= 27/36!)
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
from experiment_mb001_3domain_polymath_fusion import (  # noqa: E402
    distill_math_cartridge,
    pack_soma_cart,
)
from experiment_mb079_r002_svd_guarded_10node_hive import apply_svd_guarded_hive  # noqa: E402
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import (  # noqa: E402
    O1MaskWrapper,
    eval_ppl,
    quantize_spine_asym_4bit_inplace,
)
from experiment_sf31_wgsl_webgpu_compute_shader_cartridge import (  # noqa: E402
    WGSL_SPEC,
    WGSL_TRAIN,
    WGSL_UNSEEN,
    verify_wgsl,
)
from experiment_sf36_docker_github_actions_devops_cartridge import (  # noqa: E402
    DOCKER_SPEC,
    DOCKER_TRAIN,
    DOCKER_UNSEEN,
    verify_dockerfile,
)
from experiment_sf40_sql_cte_window_analytics_cartridge import (  # noqa: E402
    SQL_SPEC,
    SQL_TRAIN,
    SQL_UNSEEN,
    verify_sql,
)

NEW_BACKBONE = "Qwen/Qwen3-1.7B"


def fmt_qwen3(tok, sys_spec: str, desc: str) -> str:
    msgs = [{"role": "system", "content": sys_spec}, {"role": "user", "content": desc}]
    try:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def gen_qwen3(model, tok, sys_spec: str, desc: str, max_new: int = 190) -> str:
    p_txt = fmt_qwen3(tok, sys_spec, desc)
    enc = tok(p_txt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.eos_token_id)
    txt = tok.decode(out[0][enc["input_ids"].shape[1] :], skip_special_tokens=True).strip()
    if "</think>" in txt:
        txt = txt.split("</think>", 1)[1].strip()
    return txt


def eval_36(model, tok, label: str) -> dict:
    w_ok = d_ok = s_ok = 0
    for i, (tid, desc, n_in, ref_fn) in enumerate(WGSL_UNSEEN, 1):
        g = gen_qwen3(model, tok, WGSL_SPEC, desc, 200)
        ok, st = verify_wgsl(g, n_in, ref_fn)
        w_ok += int(ok)
        print(f"    [{label}:WGSL   {i:2d}/12 {tid:18s}] ok={ok} ({st})", flush=True)
    for i, (tid, desc, spec) in enumerate(DOCKER_UNSEEN, 1):
        g = gen_qwen3(model, tok, DOCKER_SPEC, desc, 160)
        ok, st = verify_dockerfile(g, spec)
        d_ok += int(ok)
        print(f"    [{label}:Docker {i:2d}/12 {tid:18s}] ok={ok} ({st})", flush=True)
    for i, (tid, desc, gold) in enumerate(SQL_UNSEEN, 1):
        g = gen_qwen3(model, tok, SQL_SPEC, desc, 160)
        ok, st = verify_sql(g, gold)
        s_ok += int(ok)
        print(f"    [{label}:SQL    {i:2d}/12 {tid:18s}] ok={ok} ({st})", flush=True)
    tot = w_ok + d_ok + s_ok
    return {"wgsl": w_ok, "docker": d_ok, "sql": s_ok, "total": tot, "pct": round(100.0 * tot / 36.0, 2)}


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print("=" * 88)
    print(f"MB-100_r002 (WILD BET #3): FULL BACKBONE REPLACEMENT Qwen2.5-3B -> {NEW_BACKBONE} on {hw}")
    print("=" * 88, flush=True)

    tok = AutoTokenizer.from_pretrained(NEW_BACKBONE)
    host = AutoModelForCausalLM.from_pretrained(NEW_BACKBONE, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    host.eval()
    for p in host.parameters():
        p.requires_grad_(False)
    quantize_spine_asym_4bit_inplace(host, 64)
    n_layers = len(host.model.layers)
    full_set = {0, 4, 8, 12, 16, 20, 24, n_layers - 1}
    for i in range(n_layers):
        host.model.layers[i] = O1MaskWrapper(host.model.layers[i], sink=4, win=128, enabled=(i not in full_set))

    # Pick 9 middle/upper attention layers of Qwen3-1.7B (28 layers total)
    target_layers = [10, 12, 14, 16, 18, 20, 22, 24, 26]
    projs = ["q_proj", "v_proj"]
    base_weights = {
        (l, p): getattr(host.model.layers[l].layer.self_attn, p).weight.detach().clone()
        for l in target_layers
        for p in projs
    }

    base_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    print(f"\n[1/3] Pristine {NEW_BACKBONE} Q4_1 Core PPL = {base_ppl:.4f} (n_layers={n_layers})", flush=True)
    base_res = eval_36(host, tok, "Base_Qwen3")
    print(f"  Pristine {NEW_BACKBONE}: {base_res['total']}/36 ({base_res['pct']}%) | WGSL={base_res['wgsl']}/12 Docker={base_res['docker']}/12 SQL={base_res['sql']}/12", flush=True)

    print(f"\n[2/3] Re-crystallizing 3 Portable Skills onto brand-new {NEW_BACKBONE} backbone...", flush=True)
    wgsl_pairs = [(fmt_qwen3(tok, WGSL_SPEC, d), g) for _, d, g, _, _ in WGSL_TRAIN]
    dock_pairs = [(fmt_qwen3(tok, DOCKER_SPEC, d), g) for _, d, g, _ in DOCKER_TRAIN]
    sql_pairs = [(fmt_qwen3(tok, SQL_SPEC, d), g) for _, d, g in SQL_TRAIN]

    cart_paths = []
    for name, pairs in [("qwen3-1p7b-wgsl-r4", wgsl_pairs), ("qwen3-1p7b-docker-r4", dock_pairs), ("qwen3-1p7b-sql-r4", sql_pairs)]:
        with torch.no_grad():
            for (l, p), w0 in base_weights.items():
                getattr(host.model.layers[l].layer.self_attn, p).weight.copy_(w0)
        deltas = distill_math_cartridge(host, tok, device, pairs, target_layers, rank=4)
        cp = f"/tmp/{name}.soma_cart"
        nb, crc = pack_soma_cart(deltas, cp)
        cart_paths.append((cp, nb, crc))
        print(f"  Re-crystallized {cp}: {nb/1024:.2f} KB (CRC32=0x{crc:08X})", flush=True)

    print(f"\n[3/3] Folding ALL 3 reborn Qwen3-1.7B cartridges simultaneously via SVD-Guarded Orthogonal Fusion...", flush=True)
    carts = [load_soma_cart(cp, device)[0] for cp, _, _ in cart_paths]
    fold_ms = apply_svd_guarded_hive(host, base_weights, carts, orthogonal=True)
    new_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    drift_pct = 100.0 * (new_ppl - base_ppl) / base_ppl
    reborn_res = eval_36(host, tok, "Reborn_Qwen3")
    lift_pp = reborn_res["pct"] - base_res["pct"]
    keep = (lift_pp >= 60.0) and (reborn_res["total"] >= 27) and (drift_pct <= 0.50)
    elapsed = round(time.time() - t0, 1)

    out = {
        "experiment": "MB-100_r002",
        "title": "Wild Bet #3 — Intelligence Without a Permanent Model (Qwen2.5-3B -> Qwen3-1.7B Backbone Replacement)",
        "new_backbone": NEW_BACKBONE,
        "hw": hw,
        "elapsed_s": elapsed,
        "base_ppl": round(base_ppl, 4),
        "base": base_res,
        "reborn": reborn_res,
        "lift_pp": round(lift_pp, 2),
        "drift_pct": round(drift_pct, 3),
        "fold_ms": round(fold_ms, 2),
        "reborn_carts": [{"path": cp, "bytes": nb, "crc32": f"0x{crc:08X}"} for cp, nb, crc in cart_paths],
        "verdict": "KEEP" if keep else "KILL",
    }
    Path("/tmp/mb100_r002_backbone_replacement_qwen3_results.json").write_text(json.dumps(out, indent=2))
    print("\n" + "=" * 88)
    print(
        f"VERDICT: {out['verdict']} | {NEW_BACKBONE} (44% smaller Qwen3!) Base={base_res['total']}/36 ({base_res['pct']}%) -> "
        f"Reborn 3-Domain Polymath={reborn_res['total']}/36 ({reborn_res['pct']}%, +{lift_pp:.1f} pp!) | "
        f"WGSL={reborn_res['wgsl']}/12 Docker={reborn_res['docker']}/12 SQL={reborn_res['sql']}/12 | "
        f"Drift={drift_pct:+.2f}% | Fold={fold_ms:.1f} ms | {elapsed}s"
    )
    print("=" * 88, flush=True)


if __name__ == "__main__":
    main()

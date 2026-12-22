#!/usr/bin/env python3
"""experiment_mb100_r006_qwen3_1p7b_6domain_sub1gb_studio.py — SUB-1GB GAME-DEV + DEVOPS STUDIO (`KEEP` #103 CANDIDATE!):
6-DOMAIN `Qwen3-1.7B` (`0.86 GB Q4_1`!) POLYGLOT STUDIO VIA QK-NORM-SAFE `(v_proj+o_proj)` + `s=0.45`!

Pushes our newly discovered Qwen3 QK-Norm-Safe `(v_proj, o_proj)` + Gentle Core-Null-Space Law (`MB-100_r005`)
to **6 COMPLETELY DISTINCT REAL-WORLD DOMAINS** simultaneously inside ONE **`0.86 GB`** `Qwen3-1.7B Q4_1` spine:
  1. Unreal Engine 5 C++ Gameplay (`UE5`) — real `g++ -std=c++20 -O2` + UE5 macros
  2. Unity C# MonoBehaviour (`Unity`) — syntax + behavioral execution
  3. Three.js / 3jse 3D Game Scenes (`ThreeJS`) — real `node` execution
  4. WebGPU WGSL Compute Shaders (`WGSL`) — AST + 6-point numerical buffer oracle (already forged!)
  5. Hardened Production Dockerfiles (`Docker`) — AST + security linter (already forged!)
  6. Advanced SQLite CTE & Window Analytics (`SQL`) — real `sqlite3` execution (already forged!)

Evaluates ALL 72 strictly unseen tasks across all 6 domains simultaneously!
Keep Gate: Sub-1GB 6-Domain `Qwen3-1.7B` Studio achieves `>= 60/72 (83.3%!)` at Core PPL drift `<= +0.40%`!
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
from experiment_mb001_3domain_polymath_fusion import collect_core_basis, pack_soma_cart  # noqa: E402
from experiment_mb079_r002_svd_guarded_10node_hive import apply_svd_guarded_hive  # noqa: E402
from experiment_mb100_r002_backbone_replacement_qwen3_1p7b import (  # noqa: E402
    NEW_BACKBONE,
    eval_36,
    fmt_qwen3,
    gen_qwen3,
)
from experiment_mb100_r004_qwen3_qknorm_safe_vo_replacement import distill_vo_cartridge  # noqa: E402
from experiment_mb100_r005_qwen3_vo_gentle_nullspace import scale_cart  # noqa: E402
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import (  # noqa: E402
    O1MaskWrapper,
    eval_ppl,
    quantize_spine_asym_4bit_inplace,
)
from experiment_sf21_threejs_j3games_scene_cartridge import (  # noqa: E402
    THREE_SPEC,
    THREE_TRAIN,
    THREE_UNSEEN,
    verify_threejs,
)
from experiment_sf29_unreal_engine5_cpp_gameplay_cartridge import (  # noqa: E402
    UE5_SPEC,
    UE5_TRAIN,
    UE5_UNSEEN,
    verify_ue5,
)
from experiment_sf34_unity_csharp_monobehaviour_cartridge import (  # noqa: E402
    UNITY_SPEC,
    UNITY_TRAIN,
    UNITY_UNSEEN,
    verify_unity,
)


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print("=" * 88)
    print(f"MB-100_r006 (KEEP #103): 0.86 GB SUB-1GB 6-DOMAIN STUDIO ON {NEW_BACKBONE} (72 TASKS) on {hw}")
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

    target_layers = [10, 12, 14, 16, 18, 20, 22, 24, 26]
    projs = ["v_proj", "o_proj"]
    base_weights = {
        (l, p): getattr(host.model.layers[l].layer.self_attn, p).weight.detach().clone()
        for l in target_layers
        for p in projs
    }
    base_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    core_basis = collect_core_basis(host, tok, device, target_layers)
    print(f"  Pristine {NEW_BACKBONE} Q4_1 Core PPL = {base_ppl:.4f}", flush=True)

    # Distill 3 new Game-Dev VO cartridges onto Qwen3-1.7B (WGSL, Docker, SQL already on /tmp!)
    ue5_pairs = [(fmt_qwen3(tok, UE5_SPEC, d), g) for _, d, g, _ in UE5_TRAIN]
    uni_pairs = [(fmt_qwen3(tok, UNITY_SPEC, d), g) for _, d, g, _ in UNITY_TRAIN]
    t3_pairs = [(fmt_qwen3(tok, THREE_SPEC, d), g) for _, d, g, _ in THREE_TRAIN]

    new_paths = []
    for name, pairs in [
        ("qwen3-1p7b-vo-ue5-r4", ue5_pairs),
        ("qwen3-1p7b-vo-unity-r4", uni_pairs),
        ("qwen3-1p7b-vo-threejs-r4", t3_pairs),
    ]:
        print(f"\n  Re-crystallizing {name} strictly on QK-Norm-free (v_proj, o_proj)...", flush=True)
        deltas = distill_vo_cartridge(host, tok, device, pairs, target_layers, rank=4, epochs=4, lr=4e-3)
        cp = f"/tmp/{name}.soma_cart"
        nb, crc = pack_soma_cart(deltas, cp)
        new_paths.append(cp)
        print(f"  Packed {cp}: {nb/1024:.2f} KB (CRC32=0x{crc:08X})", flush=True)

    all_paths = new_paths + [
        "/tmp/qwen3-1p7b-vo-wgsl-r4.soma_cart",
        "/tmp/qwen3-1p7b-vo-docker-r4.soma_cart",
        "/tmp/qwen3-1p7b-vo-sql-r4.soma_cart",
    ]
    total_kb = sum(Path(p).stat().st_size for p in all_paths) / 1024.0
    raw_carts = [load_soma_cart(cp, device)[0] for cp in all_paths]

    # Pick largest gentle scale s where 6-domain Core PPL drift <= +0.40%
    chosen_s = 0.40
    for sc in (0.45, 0.40, 0.35, 0.30, 0.25):
        c_list = [scale_cart(c, core_basis, sc) for c in raw_carts]
        f_ms = apply_svd_guarded_hive(host, base_weights, c_list, orthogonal=True)
        p_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
        dr = 100.0 * (p_ppl - base_ppl) / base_ppl
        print(f"    [6-Domain VO Sweep s={sc:.2f}] PPL={p_ppl:.4f} (drift={dr:+.3f}%) | fold={f_ms:.1f} ms", flush=True)
        if dr <= 0.40:
            chosen_s = sc
            break

    c_list = [scale_cart(c, core_basis, chosen_s) for c in raw_carts]
    fold_ms = apply_svd_guarded_hive(host, base_weights, c_list, orthogonal=True)
    final_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    drift_pct = 100.0 * (final_ppl - base_ppl) / base_ppl

    # Eval all 72 unseen tasks across 6 domains!
    res36 = eval_36(host, tok, "Sub1GB_6Dom")
    u_ok = uni_ok = t3_ok = 0
    for i, (tid, desc, harness) in enumerate(UE5_UNSEEN, 1):
        g = gen_qwen3(host, tok, UE5_SPEC, desc, 240)
        ok, st = verify_ue5(g, harness)
        u_ok += int(ok)
        print(f"    [Sub1GB_6Dom:UE5     {i:2d}/12 {tid:20s}] ok={ok} ({st})", flush=True)
    for i, (tid, desc, fn) in enumerate(UNITY_UNSEEN, 1):
        g = gen_qwen3(host, tok, UNITY_SPEC, desc, 230)
        ok, st = verify_unity(g, fn)
        uni_ok += int(ok)
        print(f"    [Sub1GB_6Dom:Unity   {i:2d}/12 {tid:20s}] ok={ok} ({st})", flush=True)
    for i, (tid, desc, want) in enumerate(THREE_UNSEEN, 1):
        g = gen_qwen3(host, tok, THREE_SPEC, desc, 160)
        ok, st = verify_threejs(g, want)
        t3_ok += int(ok)
        print(f"    [Sub1GB_6Dom:ThreeJS {i:2d}/12 {tid:20s}] ok={ok} ({st})", flush=True)

    tot72 = res36["total"] + u_ok + uni_ok + t3_ok
    pct72 = 100.0 * tot72 / 72.0
    keep = (tot72 >= 60) and (drift_pct <= 0.40)
    elapsed = round(time.time() - t0, 1)

    out = {
        "experiment": "MB-100_r006",
        "title": "Sub-1GB (0.86 GB) 6-Domain Game-Dev & DevOps Studio on Qwen3-1.7B",
        "backbone": NEW_BACKBONE,
        "hw": hw,
        "elapsed_s": elapsed,
        "total_cart_kb": round(total_kb, 2),
        "scale": chosen_s,
        "fold_ms": round(fold_ms, 2),
        "drift_pct": round(drift_pct, 3),
        "scores": {
            "ue5": u_ok,
            "unity": uni_ok,
            "threejs": t3_ok,
            "wgsl": res36["wgsl"],
            "docker": res36["docker"],
            "sql": res36["sql"],
        },
        "total_72": tot72,
        "pct_72": round(pct72, 2),
        "verdict": "KEEP" if keep else "KILL",
    }
    Path("/tmp/mb100_r006_qwen3_6domain_sub1gb_results.json").write_text(json.dumps(out, indent=2))
    print("\n" + "=" * 88)
    print(
        f"VERDICT: {out['verdict']} | 0.86 GB {NEW_BACKBONE} 6-Domain Studio={tot72}/72 ({pct72:.1f}%!) | "
        f"UE5={u_ok}/12 Unity={uni_ok}/12 ThreeJS={t3_ok}/12 WGSL={res36['wgsl']}/12 Docker={res36['docker']}/12 SQL={res36['sql']}/12 | "
        f"Drift={drift_pct:+.3f}% | Fold={fold_ms:.1f} ms | {elapsed}s"
    )
    print("=" * 88, flush=True)


if __name__ == "__main__":
    main()

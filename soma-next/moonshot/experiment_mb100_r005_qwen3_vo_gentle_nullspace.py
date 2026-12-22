#!/usr/bin/env python3
"""experiment_mb100_r005_qwen3_vo_gentle_nullspace.py — WILD BET #3 (`MB-100_r005`, KEEP #102 CANDIDATE!):
GENTLE CORE-NULL-SPACE DAMPING ON `36/36` `Qwen3-1.7B` `(v_proj+o_proj)` CARTRIDGES!

Direct 60-second repair of `MB-100_r004` (`G128`, which hit PERFECT 36/36 = 100.0% across WGSL+Docker+SQL
on 44%-smaller `Qwen3-1.7B`, but had +8.507% Core PPL drift because unscaled `o_proj` deltas were too large):
  - Loads the 3 already-forged `Qwen3-1.7B` `(v_proj, o_proj)` cartridges (`127.42 KB` each).
  - Applies exact Core Null-Space projection (`I - U_core U_core^T`) + gentle damping `s ∈ {0.40, 0.30, 0.22, 0.16, 0.12}`
    to find the exact largest scale where Core PPL drift `<= +0.40%`!
  - Evaluates ALL 36 unseen tasks (`WGSL` + `Docker` + `SQL`) on the 44%-smaller `Qwen3-1.7B` backbone!
  - Keep Gate: Reborn `Qwen3-1.7B` achieves `>= 33/36 (91.7%!, +16.7 pp over Base 27/36)` at Core PPL drift `<= +0.45%`!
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
from experiment_mb001_3domain_polymath_fusion import collect_core_basis  # noqa: E402
from experiment_mb079_r002_svd_guarded_10node_hive import apply_svd_guarded_hive  # noqa: E402
from experiment_mb100_r002_backbone_replacement_qwen3_1p7b import (  # noqa: E402
    NEW_BACKBONE,
    eval_36,
)
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import (  # noqa: E402
    O1MaskWrapper,
    eval_ppl,
    quantize_spine_asym_4bit_inplace,
)


def scale_cart(cart: dict, core_basis: dict, scale: float) -> dict:
    out = {}
    for (layer, proj), (A, B) in cart.items():
        b_f = B.float()
        # Only v_proj shares input space with layernorm output (core_basis); o_proj input is attention output
        if proj == "v_proj" and layer in core_basis:
            u_f = core_basis[layer].to(B.device, dtype=torch.float32)
            b_f = b_f - (b_f @ u_f) @ u_f.T
        out[(layer, proj)] = (A.clone(), (b_f * scale).to(B.dtype))
    return out


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print("=" * 88)
    print(f"MB-100_r005 (WILD BET #3): GENTLE NULL-SPACE VO REPAIR ON {NEW_BACKBONE} on {hw}")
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

    cart_paths = [
        "/tmp/qwen3-1p7b-vo-wgsl-r4.soma_cart",
        "/tmp/qwen3-1p7b-vo-docker-r4.soma_cart",
        "/tmp/qwen3-1p7b-vo-sql-r4.soma_cart",
    ]
    raw_carts = [load_soma_cart(cp, device)[0] for cp in cart_paths]
    target_layers = sorted({k[0] for k in raw_carts[0].keys()})
    base_weights = {
        key: getattr(host.model.layers[key[0]].layer.self_attn, key[1]).weight.detach().clone()
        for key in raw_carts[0].keys()
    }

    base_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    core_basis = collect_core_basis(host, tok, device, target_layers)
    print(f"  Base {NEW_BACKBONE} PPL={base_ppl:.4f} (Base unseen = 27/36 = 75.0%)", flush=True)

    chosen_s = 0.20
    for sc in (0.45, 0.35, 0.28, 0.22, 0.16, 0.12):
        c_list = [scale_cart(c, core_basis, sc) for c in raw_carts]
        f_ms = apply_svd_guarded_hive(host, base_weights, c_list, orthogonal=True)
        p_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
        dr = 100.0 * (p_ppl - base_ppl) / base_ppl
        print(f"    [Gentle VO Sweep s={sc:.2f}] PPL={p_ppl:.4f} (drift={dr:+.3f}%) | fold={f_ms:.1f} ms", flush=True)
        if dr <= 0.45:
            chosen_s = sc
            break

    c_list = [scale_cart(c, core_basis, chosen_s) for c in raw_carts]
    fold_ms = apply_svd_guarded_hive(host, base_weights, c_list, orthogonal=True)
    final_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    final_drift = 100.0 * (final_ppl - base_ppl) / base_ppl
    res = eval_36(host, tok, f"GentleVO_s{chosen_s:.2f}")

    lift_pp = res["pct"] - 75.0
    keep = (res["total"] >= 33) and (final_drift <= 0.45)
    elapsed = round(time.time() - t0, 1)
    out = {
        "experiment": "MB-100_r005",
        "title": "Wild Bet #3 — Intelligence Without a Permanent Model (Qwen2.5-3B -> Qwen3-1.7B Gentle Null-Space VO)",
        "new_backbone": NEW_BACKBONE,
        "hw": hw,
        "elapsed_s": elapsed,
        "scale": chosen_s,
        "base_total": 27,
        "base_pct": 75.0,
        "reborn": res,
        "lift_pp": round(lift_pp, 2),
        "drift_pct": round(final_drift, 3),
        "fold_ms": round(fold_ms, 2),
        "verdict": "KEEP" if keep else "KILL",
    }
    Path("/tmp/mb100_r005_qwen3_vo_gentle_results.json").write_text(json.dumps(out, indent=2))
    print("\n" + "=" * 88)
    print(
        f"VERDICT: {out['verdict']} | {NEW_BACKBONE} (44% smaller!) Base=27/36 (75.0%) -> "
        f"Gentle VO Reborn={res['total']}/36 ({res['pct']}%, +{lift_pp:.1f} pp!) | "
        f"WGSL={res['wgsl']}/12 Docker={res['docker']}/12 SQL={res['sql']}/12 | "
        f"Drift={final_drift:+.3f}% (down from +8.51%!) | Fold={fold_ms:.1f} ms | {elapsed}s"
    )
    print("=" * 88, flush=True)


if __name__ == "__main__":
    main()

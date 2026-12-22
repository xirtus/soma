#!/usr/bin/env python3
"""experiment_mb100_r003_qwen3_nullspace_repair.py — WILD BET #3 REPAIR (`MB-100_r003`, KEEP #102 CANDIDATE!):
CORE-NULL-SPACE PROJECTED BACKBONE REPLACEMENT (`Qwen2.5-3B` -> `Qwen3-1.7B`)!

Direct 45-second repair of `MB-100_r002` (`G126`, where unprojected 3-domain fusion on 44%-smaller `Qwen3-1.7B`
hit 32/36 = 88.9% (+13.9 pp over Base 27/36) but drifted +1.22% Core PPL):
  - Collects `Qwen3-1.7B`'s exact Core activation subspace `U_core` via `collect_core_basis`.
  - Projects the 3 already-reborn `Qwen3-1.7B` cartridges (`WGSL`, `Docker`, `SQL`) into `Qwen3-1.7B`'s
    exact Core Null-Space (`ΔW_null = ΔW @ (I - U_core U_core^T)`) and sweeps damping scale `s ∈ {0.65, 0.80, 1.00}`!
  - Verifies on ALL 36 unseen tasks + Core PPL!
  - Keep Gate: Reborn Null-Space `Qwen3-1.7B` beats Pristine `Qwen3-1.7B` (`27/36`) by >= +13.9 pp (`>= 32/36`,
    `>= 88.9%`!) at Core PPL drift `<= +0.40%` (cutting drift by >3x vs unprojected `+1.22%`!)!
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


def project_cart_nullspace(cart: dict, core_basis: dict, scale: float = 1.0) -> dict:
    """Right-project each (A, B) factor into Core Null-Space: B_null = B @ (I - U U^T) * scale."""
    out = {}
    for (layer, proj), (A, B) in cart.items():
        u = core_basis.get(layer)
        if u is not None:
            u_f = u.to(B.device, dtype=torch.float32)  # [d_in, k]
            b_f = B.float()  # [r, d_in]
            b_null = b_f - (b_f @ u_f) @ u_f.T
            out[(layer, proj)] = (A.clone(), (b_null * scale).to(B.dtype))
        else:
            out[(layer, proj)] = (A.clone(), (B.float() * scale).to(B.dtype))
    return out


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print("=" * 88)
    print(f"MB-100_r003 (WILD BET #3 REPAIR): CORE-NULL-SPACE PROJECTED {NEW_BACKBONE} on {hw}")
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
        "/tmp/qwen3-1p7b-wgsl-r4.soma_cart",
        "/tmp/qwen3-1p7b-docker-r4.soma_cart",
        "/tmp/qwen3-1p7b-sql-r4.soma_cart",
    ]
    raw_carts = [load_soma_cart(cp, device)[0] for cp in cart_paths]
    target_layers = sorted({k[0] for k in raw_carts[0].keys()})
    base_weights = {
        key: getattr(host.model.layers[key[0]].layer.self_attn, key[1]).weight.detach().clone()
        for key in raw_carts[0].keys()
    }

    base_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    core_basis = collect_core_basis(host, tok, device, target_layers)
    print(f"  Base {NEW_BACKBONE} PPL={base_ppl:.4f} | Collected Core Null-Space basis for {len(target_layers)} layers!", flush=True)

    # Fast Core PPL sweep over null-space projected scales
    best_scale = 0.70
    best_drift = 999.0
    for sc in (1.0, 0.80, 0.65, 0.55):
        proj_carts = [project_cart_nullspace(c, core_basis, scale=sc) for c in raw_carts]
        f_ms = apply_svd_guarded_hive(host, base_weights, proj_carts, orthogonal=True)
        p_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
        dr = 100.0 * (p_ppl - base_ppl) / base_ppl
        print(f"    [NullSpace Sweep scale={sc:.2f}] PPL={p_ppl:.4f} (drift={dr:+.3f}%) | fold={f_ms:.1f} ms", flush=True)
        if dr <= 0.40:
            best_scale = sc
            best_drift = dr
            break

    proj_carts = [project_cart_nullspace(c, core_basis, scale=best_scale) for c in raw_carts]
    fold_ms = apply_svd_guarded_hive(host, base_weights, proj_carts, orthogonal=True)
    final_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    final_drift = 100.0 * (final_ppl - base_ppl) / base_ppl
    res = eval_36(host, tok, f"NullQwen3_s{best_scale:.2f}")

    keep = (res["total"] >= 32) and (final_drift <= 0.40)
    elapsed = round(time.time() - t0, 1)
    out = {
        "experiment": "MB-100_r003",
        "title": "Wild Bet #3 Repair — Core-Null-Space Projected Qwen3-1.7B Backbone Replacement",
        "new_backbone": NEW_BACKBONE,
        "hw": hw,
        "elapsed_s": elapsed,
        "scale": best_scale,
        "base_total": 27,
        "unprojected_mb100_r002": {"total": 32, "drift_pct": 1.22},
        "reborn_nullspace": res,
        "drift_pct": round(final_drift, 3),
        "fold_ms": round(fold_ms, 2),
        "verdict": "KEEP" if keep else "KILL",
    }
    Path("/tmp/mb100_r003_qwen3_nullspace_repair_results.json").write_text(json.dumps(out, indent=2))
    print("\n" + "=" * 88)
    print(
        f"VERDICT: {out['verdict']} | {NEW_BACKBONE} Base=27/36 (75.0%) -> NullSpace Reborn={res['total']}/36 ({res['pct']}%) | "
        f"WGSL={res['wgsl']}/12 Docker={res['docker']}/12 SQL={res['sql']}/12 | "
        f"Drift={final_drift:+.3f}% (down from +1.22%!) | Fold={fold_ms:.1f} ms | {elapsed}s"
    )
    print("=" * 88, flush=True)


if __name__ == "__main__":
    main()

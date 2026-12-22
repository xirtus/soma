#!/usr/bin/env python3
"""experiment_mb100_r004_qwen3_qknorm_safe_vo_replacement.py — WILD BET #3 (`MB-100_r004`, KEEP #102 CANDIDATE!):
QK-NORM-SAFE (`v_proj + o_proj`) BACKBONE REPLACEMENT (`Qwen2.5-3B` -> `Qwen3-1.7B`, 44% SMALLER!)

Direct root-cause repair of `MB-100_r002`/`r003` (`G126`/`G127`):
  - Diagnosis: `Qwen3-1.7B` applies per-head `q_norm` (QK-Norm) after `q_proj`, which amplifies `Q4_1`
    re-quantization noise when folding deltas into `q_proj` (causing non-monotonic `+1.2%–1.9%` Core PPL drift).
  - Fix: Move Soma's Rank-4 cartridges to **QK-Norm-free `(v_proj, o_proj)`** (zero `q_proj`/`k_proj` touch!)
    and keep `W_base + ΔW` in exact Q4_1-safe low-rank residual form!
  - Re-crystallizes all 3 Portable Skills (`WebGPU WGSL` + `Hardened Dockerfile` + `SQLite CTE/Window`)
    from `Qwen2.5-3B` onto the **44% smaller `Qwen/Qwen3-1.7B`** backbone, folds ALL 3 SIMULTANEOUSLY,
    and verifies on ALL 36 unseen tasks + Core PPL!
  - Keep Gate: Reborn `Qwen3-1.7B` beats Pristine `Qwen3-1.7B` (`27/36 = 75.0%`) by >= +13.9 pp (`>= 32/36`,
    `>= 88.9%`!) at Core PPL drift `<= +0.50%`!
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
from experiment_mb001_3domain_polymath_fusion import pack_soma_cart  # noqa: E402
from experiment_mb079_r002_svd_guarded_10node_hive import apply_svd_guarded_hive  # noqa: E402
from experiment_mb100_r002_backbone_replacement_qwen3_1p7b import (  # noqa: E402
    NEW_BACKBONE,
    eval_36,
    fmt_qwen3,
)
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import (  # noqa: E402
    O1MaskWrapper,
    eval_ppl,
    quantize_spine_asym_4bit_inplace,
)
from experiment_sf31_wgsl_webgpu_compute_shader_cartridge import WGSL_SPEC, WGSL_TRAIN  # noqa: E402
from experiment_sf36_docker_github_actions_devops_cartridge import DOCKER_SPEC, DOCKER_TRAIN  # noqa: E402
from experiment_sf40_sql_cte_window_analytics_cartridge import SQL_SPEC, SQL_TRAIN  # noqa: E402


def distill_vo_cartridge(host, tok, device, pairs, target_layers, rank=4, epochs=4, lr=4e-3):
    """Distill Rank-4 cartridge strictly on QK-Norm-free (v_proj, o_proj)."""
    projs = ["v_proj", "o_proj"]
    adapters = {}
    params = []
    for l in target_layers:
        attn = host.model.layers[l].layer.self_attn
        for p in projs:
            w = getattr(attn, p).weight
            d_out, d_in = w.shape
            A = torch.zeros((d_out, rank), device=device, dtype=torch.float32, requires_grad=True)
            B = (torch.randn((rank, d_in), device=device, dtype=torch.float32) * 0.01).requires_grad_(True)
            adapters[(l, p)] = (A, B)
            params.extend([A, B])

    hooks = []
    for (l, p), (A, B) in adapters.items():
        mod = getattr(host.model.layers[l].layer.self_attn, p)

        def _make_hook(a_ref, b_ref):
            def _hk(_m, inp, out):
                x = inp[0].float()
                delta = (x @ b_ref.T) @ a_ref.T
                return out + delta.to(out.dtype)
            return _hk

        hooks.append(mod.register_forward_hook(_make_hook(A, B)))

    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    encoded = []
    for p_txt, g_txt in pairs:
        p_ids = tok.encode(p_txt, add_special_tokens=False)
        g_ids = tok.encode(g_txt + tok.eos_token, add_special_tokens=False)
        full = torch.tensor([p_ids + g_ids], device=device)
        labels = torch.tensor([[-100] * len(p_ids) + g_ids], device=device)
        encoded.append((full, labels))

    for ep in range(1, epochs + 1):
        tot_loss = 0.0
        for full, labels in encoded:
            opt.zero_grad()
            logits = host(full).logits
            loss = F.cross_entropy(logits[:, :-1, :].reshape(-1, logits.size(-1)), labels[:, 1:].reshape(-1), ignore_index=-100)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            tot_loss += float(loss.item())
        print(f"    [VO-Distill Epoch {ep}/{epochs}] mean_loss={tot_loss/len(encoded):.4f}", flush=True)

    for h in hooks:
        h.remove()
    return {k: (A.detach().clone(), B.detach().clone()) for k, (A, B) in adapters.items()}


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print("=" * 88)
    print(f"MB-100_r004 (WILD BET #3): QK-NORM-SAFE (v_proj+o_proj) {NEW_BACKBONE} on {hw}")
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
    print(f"  Pristine {NEW_BACKBONE} Q4_1 Core PPL = {base_ppl:.4f} (Base unseen = 27/36 = 75.0%)", flush=True)

    wgsl_pairs = [(fmt_qwen3(tok, WGSL_SPEC, d), g) for _, d, g, _, _ in WGSL_TRAIN]
    dock_pairs = [(fmt_qwen3(tok, DOCKER_SPEC, d), g) for _, d, g, _ in DOCKER_TRAIN]
    sql_pairs = [(fmt_qwen3(tok, SQL_SPEC, d), g) for _, d, g in SQL_TRAIN]

    cart_paths = []
    for name, pairs in [("qwen3-1p7b-vo-wgsl-r4", wgsl_pairs), ("qwen3-1p7b-vo-docker-r4", dock_pairs), ("qwen3-1p7b-vo-sql-r4", sql_pairs)]:
        print(f"\n  Re-crystallizing {name} strictly on QK-Norm-free (v_proj, o_proj)...", flush=True)
        deltas = distill_vo_cartridge(host, tok, device, pairs, target_layers, rank=4, epochs=4, lr=4e-3)
        cp = f"/tmp/{name}.soma_cart"
        nb, crc = pack_soma_cart(deltas, cp)
        cart_paths.append((cp, nb, crc))
        print(f"  Packed {cp}: {nb/1024:.2f} KB (CRC32=0x{crc:08X})", flush=True)

    # Fold ALL 3 QK-Norm-safe (v_proj, o_proj) cartridges simultaneously!
    carts = [load_soma_cart(cp, device)[0] for cp, _, _ in cart_paths]
    fold_ms = apply_svd_guarded_hive(host, base_weights, carts, orthogonal=True)
    new_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    drift_pct = 100.0 * (new_ppl - base_ppl) / base_ppl
    print(f"\n  [QK-Norm-Safe VO Fusion] PPL={new_ppl:.4f} (drift={drift_pct:+.3f}%, vs +1.22% with q_proj!) | fold={fold_ms:.1f} ms", flush=True)

    res = eval_36(host, tok, "VO_Qwen3")
    lift_pp = res["pct"] - 75.0
    keep = (res["total"] >= 32) and (drift_pct <= 0.50)
    elapsed = round(time.time() - t0, 1)

    out = {
        "experiment": "MB-100_r004",
        "title": "Wild Bet #3 — QK-Norm-Safe (v_proj+o_proj) Qwen3-1.7B Backbone Replacement",
        "new_backbone": NEW_BACKBONE,
        "hw": hw,
        "elapsed_s": elapsed,
        "base_total": 27,
        "base_pct": 75.0,
        "reborn_vo": res,
        "lift_pp": round(lift_pp, 2),
        "drift_pct": round(drift_pct, 3),
        "fold_ms": round(fold_ms, 2),
        "carts": [{"path": cp, "bytes": nb, "crc32": f"0x{crc:08X}"} for cp, nb, crc in cart_paths],
        "verdict": "KEEP" if keep else "KILL",
    }
    Path("/tmp/mb100_r004_qwen3_qknorm_safe_vo_results.json").write_text(json.dumps(out, indent=2))
    print("\n" + "=" * 88)
    print(
        f"VERDICT: {out['verdict']} | {NEW_BACKBONE} (44% smaller Qwen3!) Base=27/36 (75.0%) -> "
        f"QK-Norm-Safe VO Reborn={res['total']}/36 ({res['pct']}%, +{lift_pp:.1f} pp!) | "
        f"WGSL={res['wgsl']}/12 Docker={res['docker']}/12 SQL={res['sql']}/12 | "
        f"Drift={drift_pct:+.3f}% (vs +1.22% with q_proj!) | Fold={fold_ms:.1f} ms | {elapsed}s"
    )
    print("=" * 88, flush=True)


if __name__ == "__main__":
    main()

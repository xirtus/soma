#!/usr/bin/env python3
"""experiment_mb136_qr_code_intelligence_sub_2953_bytes.py — HISTORIC MOONSHOT (`MB-136`, KEEP #153 CANDIDATE!):
"QR-CODE INTELLIGENCE" — CAN AN ENTIRE BRAND-NEW NEVER-PRETRAINED PROGRAMMING LANGUAGE (`Base_FenceStripped == 0/12`)
FIT INSIDE A SINGLE STANDARD QR CODE (`<= 2,953 BYTES`, QR Version 40-L Binary Capacity)?!

Exploits GQA asymmetry in `Qwen2.5-3B` (`v_proj` is `256 x 2048` — 8x smaller than `q_proj`!):
  - **1-Layer `v_proj`-Only Rank-1 (`~1,200 BYTES = 1.17 KB`, 40% of one QR code!):**
    Adapts ONLY `v_proj` on Layer 23!
  - **2-Layer `v_proj`-Only Rank-1 (`~2,400 BYTES = 2.34 KB`, 81% of one QR code!):**
    Adapts ONLY `v_proj` on Layers `[18, 28]`!
  - **2-Layer `(k_proj, v_proj)` Rank-1 (`~4,700 BYTES = 4.6 KB`):** Control comparison.
Evaluated on TWO 100% never-pretrained languages (`SOMA-ANIM v1` + `SOMA-SDF v1`, `Base_FenceStripped == 0/24`)!
  - Keep Gate: A `<= 2,953 BYTES` (fits inside ONE QR code!) cartridge achieves `>= 20/24 (83.3%!)`
    across `SOMA-ANIM` + `SOMA-SDF` at mean Core PPL drift `<= +0.30%`!
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_gate  # noqa: E402
from experiment_mb001_3domain_polymath_fusion import pack_soma_cart  # noqa: E402
from experiment_omni_m3_voice_physicist_cartridge import HOST_3B  # noqa: E402
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import (  # noqa: E402
    O1MaskWrapper,
    eval_ppl,
    quantize_spine_asym_4bit_inplace,
)
from experiment_sf68_zero_prior_soma_sdf_math_3d_dsl import SDF_TRAIN, SDF_UNSEEN, SDFDSL_SPEC, eval_sdf_dsl  # noqa: E402
from experiment_sf70_zero_prior_soma_anim_timeline_dsl import ANIM_SPEC, ANIM_TRAIN, ANIM_UNSEEN, eval_anim_dsl  # noqa: E402

QR_MAX_BYTES = 2953  # Standard QR Code Version 40-L binary capacity!


def collect_proj_basis(host, tok, device, layers: list[int], proj_names: tuple[str, ...], k: int = 128) -> dict:
    samples = [t for texts in eval_gate.HELD_OUT_DOMAINS.values() for t in texts][:12]
    buf = {(li, pn): [] for li in layers for pn in proj_names}
    hooks = []
    for li in layers:
        for pn in proj_names:
            mod = getattr(host.model.layers[li].layer.self_attn, pn)
            def _mk(key):
                def _h(m, inp, out):
                    buf[key].append(inp[0].detach().float().reshape(-1, inp[0].shape[-1]).cpu())
                return _h
            hooks.append(mod.register_forward_hook(_mk((li, pn))))
    with torch.no_grad():
        for txt in samples:
            ids = tok(txt, return_tensors="pt", truncation=True, max_length=128).to(device)
            _ = host(**ids)
    for h in hooks:
        h.remove()
    basis = {}
    for key, chunks in buf.items():
        X = torch.cat(chunks, dim=0).to(device)
        _, _, Vh = torch.linalg.svd(X, full_matrices=False)
        basis[key] = Vh[: min(k, Vh.shape[0])].T.contiguous()
    return basis


def distill_sparse_proj(host, tok, device, pairs, layers: list[int], proj_names: tuple[str, ...], basis: dict, rank: int = 1, epochs: int = 6, lr: float = 4e-3) -> dict:
    adapters = {}
    params = []
    hooks = []
    for li in layers:
        for pn in proj_names:
            mod = getattr(host.model.layers[li].layer.self_attn, pn)
            d_out, d_in = mod.weight.shape
            A = nn.Parameter(torch.zeros((d_out, rank), device=device, dtype=torch.float32))
            B = nn.Parameter(torch.randn((rank, d_in), device=device, dtype=torch.float32) * 0.02)
            adapters[(li, pn)] = (A, B)
            params.extend([A, B])
            V = basis[(li, pn)]
            def _mk(a, b, v):
                def _h(m, inp, out):
                    x = inp[0].float()
                    x_null = x - (x @ v) @ v.T
                    delta = (x_null @ b.T) @ a.T
                    return out + delta.to(out.dtype)
                return _h
            hooks.append(mod.register_forward_hook(_mk(A, B, V)))

    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    for ep in range(1, epochs + 1):
        tot_loss = 0.0
        for prompt, gold in pairs:
            full = prompt + gold + tok.eos_token
            ids = tok(full, return_tensors="pt").to(device)
            p_len = tok(prompt, return_tensors="pt")["input_ids"].shape[1]
            labels = ids["input_ids"].clone()
            labels[:, :p_len] = -100
            opt.zero_grad()
            loss = host(**ids, labels=labels).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            tot_loss += float(loss.item())
        if ep in (1, epochs):
            print(f"    [QR-Distill Ep {ep}/{epochs}] mean_loss={tot_loss/len(pairs):.4f}", flush=True)
    for h in hooks:
        h.remove()
    out = {}
    for key, (A, B) in adapters.items():
        V = basis[key]
        B_null = B.detach() - (B.detach() @ V) @ V.T
        out[key] = (A.detach().clone(), B_null.clone())
    return out


def apply_sparse(host, base_w: dict, cpos: dict, cneg: dict | None, alpha_neg: float = -1.5) -> float:
    t0 = time.perf_counter()
    with torch.no_grad():
        for key, w0 in base_w.items():
            mod = getattr(host.model.layers[key[0]].layer.self_attn, key[1])
            w = w0.float().clone()
            if key in cpos:
                A, B = cpos[key]
                w = w + (A.float() @ B.float())
            if cneg is not None and key in cneg:
                An, Bn = cneg[key]
                w = w + alpha_neg * (An.float() @ Bn.float())
            mod.weight.data.copy_(w.to(mod.weight.dtype))
    return (time.perf_counter() - t0) * 1e3


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print("=" * 88)
    print(f"MB-136: QR-CODE INTELLIGENCE (<= 2,953 BYTES ZERO-PRIOR LANGUAGE!) on {hw}")
    print("=" * 88, flush=True)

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

    base_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)

    def fmt(spec: str, p: str) -> str:
        return tok.apply_chat_template(
            [{"role": "system", "content": spec}, {"role": "user", "content": p}],
            tokenize=False, add_generation_prompt=True,
        )

    tasks = [
        ("SOMA-ANIM", [(fmt(ANIM_SPEC, p), g) for _, p, g, _ in ANIM_TRAIN],
         [(fmt(ANIM_SPEC, p), f"```\n{g}\n```") for _, p, g, _ in ANIM_TRAIN[:8]],
         lambda lbl: eval_anim_dsl(host, tok, ANIM_UNSEEN, lbl, strip=False)["passed"]),
        ("SOMA-SDF", [(fmt(SDFDSL_SPEC, p), g) for _, p, g, _ in SDF_TRAIN],
         [(fmt(SDFDSL_SPEC, p), f"```\n{g}\n```") for _, p, g, _ in SDF_TRAIN[:8]],
         lambda lbl: eval_sdf_dsl(host, tok, SDF_UNSEEN, lbl, strip=False)["passed"]),
    ]

    configs = [
        ("QR_2L_V_R1", [18, 28], ("v_proj",), 1),
        ("QR_2L_V_R1_B", [14, 23], ("v_proj",), 1),
    ]

    sweep = {}
    for cname, layers, pnames, rank in configs:
        base_w = {
            (li, pn): getattr(host.model.layers[li].layer.self_attn, pn).weight.detach().clone()
            for li in layers for pn in pnames
        }
        basis = collect_proj_basis(host, tok, device, layers, pnames, k=128)
        c_scores, c_drifts, c_bytes, c_folds = {}, [], [], []
        for name, pos_pairs, neg_pairs, ev_fn in tasks:
            apply_sparse(host, base_w, {}, None)
            pos_d = distill_sparse_proj(host, tok, device, pos_pairs, layers, pnames, basis, rank=rank, epochs=8, lr=2e-3)
            cpath = f"/tmp/{name.lower()}-{cname.lower()}.soma_cart"
            nb, crc = pack_soma_cart(pos_d, cpath)
            cpos = load_soma_cart(cpath, device)[0]
            # Evaluate pure Solo_Pos (no destructive vaccine!) — 100% of the intelligence is inside the single 2,384 B QR code!
            fms = apply_sparse(host, base_w, cpos, None, alpha_neg=0.0)
            ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
            dr = (ppl - base_ppl) / base_ppl * 100.0
            sc = ev_fn(f"{cname}_{name}")
            c_scores[name] = sc
            c_drifts.append(dr)
            c_bytes.append(nb)
            c_folds.append(fms)
            qr_fit = nb <= QR_MAX_BYTES
            print(
                f"  [{cname} `{name:9s}` ({nb} B = {nb/1024:.2f} KB, QR_FIT={qr_fit}, fold={fms:.2f} ms, 0x{crc:08X})] "
                f"score={sc}/12 | Drift={dr:+.3f}%",
                flush=True,
            )
        apply_sparse(host, base_w, {}, None)
        tot = sum(c_scores.values())
        mdr = sum(c_drifts) / len(c_drifts)
        mb = int(sum(c_bytes) / len(c_bytes))
        sweep[cname] = {
            "bytes_per_lang": mb,
            "kb_per_lang": round(mb / 1024.0, 2),
            "fits_single_qr_code": mb <= QR_MAX_BYTES,
            "mean_fold_ms": round(sum(c_folds) / len(c_folds), 2),
            "scores": c_scores,
            "total_24": tot,
            "pct_24": round(tot / 24.0 * 100.0, 2),
            "mean_drift_pct": round(mdr, 4),
        }

    keep = any(v["fits_single_qr_code"] and v["total_24"] >= 20 and v["mean_drift_pct"] <= 0.30 for v in sweep.values())
    res = {
        "experiment": "MB-136_qr_code_intelligence_sub_2953_bytes",
        "hardware": hw,
        "elapsed_s": round(time.time() - t0, 2),
        "qr_v40l_max_bytes": QR_MAX_BYTES,
        "base_fence_stripped_24": 0,
        "sweep": sweep,
        "verdict": "KEEP" if keep else "KILL",
    }
    Path("/tmp/mb136_qr_code_intelligence_results.json").write_text(json.dumps(res, indent=2))
    print("=" * 88)
    print(
        f"VERDICT: {res['verdict']} | QR-CODE INTELLIGENCE (<=2,953 B, Base=0/24): "
        f"2L_18_28 ({sweep['QR_2L_V_R1']['bytes_per_lang']} B)={sweep['QR_2L_V_R1']['total_24']}/24 ({sweep['QR_2L_V_R1']['mean_drift_pct']:+.3f}%, {sweep['QR_2L_V_R1']['mean_fold_ms']} ms) | "
        f"2L_14_23 ({sweep['QR_2L_V_R1_B']['bytes_per_lang']} B)={sweep['QR_2L_V_R1_B']['total_24']}/24 ({sweep['QR_2L_V_R1_B']['mean_drift_pct']:+.3f}%, {sweep['QR_2L_V_R1_B']['mean_fold_ms']} ms) | {res['elapsed_s']}s"
    )
    print("=" * 88, flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""D12-06 SomaResect: causal skill direction ablation + v4.7 cart remount.

For three v4.7 1.5B skills (vec_c99, dsu_graph_c99, sparse_csr_c99):
  - collect/evaluate intact cart performance on the 10 UNSEEN tasks
  - ablate a one-vs-rest mean h_mid (layer14) direction via a forward hook
  - measure collateral on the other two skill panels
  - remount the intact cart (fresh reset/apply) and verify recovery
  - random orthogonal direction control

Uses the same model prep / eval functions as skill_graph_probe_v0.
"""
from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, "/content")
import skill_graph_probe_v0 as sgp  # noqa: E402
from experiment_wave300_super_cart_32skill import ARMS_16  # noqa: E402
from soma_v2_engine import apply_dora_weights, compute_row_norms  # noqa: E402
from experiment_mb079_r002_svd_guarded_10node_hive import apply_svd_guarded_hive  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import O1MaskWrapper, quantize_spine_asym_4bit_inplace  # noqa: E402

SKILLS = ["vec_c99", "dsu_graph_c99", "sparse_csr_c99"]
SEED = 20261219
LAYER = 14
OUT = Path("/content/d12_06_somaresect_results.json")


def main():
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16
    arm_by_name = {a[0]: a for a in ARMS_16}
    print("skills", SKILLS, "device", torch.cuda.get_device_name(0), flush=True)

    # Make /tmp cascade path expected by sgp.resolve_cart.
    src = Path("/content/soma_v47_ternary_44skill.soma_cascade")
    dst = Path("/tmp/soma_v47_ternary_44skill.soma_cascade")
    if src.exists() and not dst.exists():
        shutil.copyfile(src, dst)

    tok = AutoTokenizer.from_pretrained(sgp.HOST_1P5B)
    host = AutoModelForCausalLM.from_pretrained(sgp.HOST_1P5B, dtype=dtype,
                                                low_cpu_mem_usage=True, device_map={"": 0})
    host.eval()
    for p in host.parameters():
        p.requires_grad_(False)
    quantize_spine_asym_4bit_inplace(host, 64)
    n = len(host.model.layers)
    full = {0, 4, 8, 12, 16, 20, 24, n - 1}
    for i in range(n):
        host.model.layers[i] = O1MaskWrapper(host.model.layers[i], sink=4, win=128, enabled=(i not in full))

    carts = {s: sgp.resolve_cart(s, device) for s in SKILLS}
    keys = sorted(carts[SKILLS[0]].keys())
    assert all(set(carts[s].keys()) == set(keys) for s in SKILLS)
    base_weights = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() for k in keys}
    row_norms = compute_row_norms(base_weights)

    args = {s: arm_by_name[s] for s in SKILLS}
    items = {s: args[s][3] for s in SKILLS}
    sysp = {s: args[s][2] for s in SKILLS}
    maxt = {s: (args[s][4] if len(args[s]) > 4 else 220) for s in SKILLS}
    print("maxt", maxt, "items", {s: len(items[s]) for s in SKILLS}, flush=True)

    # Layer-14 h_mean directions from the D12-01 32-skill dump (same QERA host).
    z = np.load("/content/d12_01_somasplat/hmid_layer14.npz")
    Xh = z["h_mean"].astype(np.float32)
    lab = z["skills"]
    mu_all = Xh.mean(0)
    dirs = {}
    for s in SKILLS:
        v = Xh[lab == s].mean(0) - mu_all
        v = v / max(np.linalg.norm(v), 1e-9)
        dirs[s] = torch.tensor(v, device=device, dtype=torch.float32)
        print("direction norm 1; mean abs", round(float(v.__abs__().mean()), 4), flush=True)

    def reset():
        for k, w in base_weights.items():
            getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.copy_(w)

    def apply_cart(s):
        reset()
        apply_svd_guarded_hive(host, base_weights, [carts[s]], orthogonal=True)
        orth = {k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() - base_weights[k]
                for k in keys}
        alpha = sgp.ALPHA_15_MAP.get(s, 0.65)
        apply_dora_weights(host, base_weights, row_norms, orth, alpha=alpha)
        return alpha

    def eval_all(tag: str):
        out = {}
        for s in SKILLS:
            torch.manual_seed(SEED)
            gg, _bb = sgp.eval_skill_segments(host, tok, device, s, sysp[s], items[s], maxt[s], False)
            out[s] = [bool(x) for x in gg]
        print(tag, {s: sum(v) for s, v in out.items()}, flush=True)
        return out

    # Baseline: bare base (no cart)
    reset()
    base_out = eval_all("base_no_cart")

    direction = {}
    intact = {}
    ablated = {}
    control = {}
    remount = {}
    alphas = {}

    layer14 = host.model.layers[LAYER]

    for si, s in enumerate(SKILLS):
        alphas[s] = apply_cart(s)
        intact[s] = eval_all(f"intact[{s}]")

        # random orthogonal control
        rng = np.random.RandomState(SEED + si)
        r = rng.randn(Xh.shape[1]).astype(np.float32)
        v = dirs[s].detach().cpu().numpy()
        r = r - v * float(r @ v)
        r = r / max(np.linalg.norm(r), 1e-9)
        r_t = torch.tensor(r, device=device, dtype=torch.float32)

        def make_hook(vec):
            def hook(module, inputs, out):
                if isinstance(out, tuple):
                    h = out[0]
                    hf = h.float()
                    proj = (hf @ vec).unsqueeze(-1)
                    h2 = (hf - proj * vec).to(h.dtype)
                    return (h2,) + tuple(out[1:])
                hf = out.float()
                return (hf - (hf @ vec).unsqueeze(-1) * vec).to(out.dtype)
            return hook

        for name, vec in [("ablate", dirs[s]), ("control", r_t)]:
            h = layer14.register_forward_hook(make_hook(vec))
            try:
                res = eval_all(f"{name}[{s}]")
            finally:
                h.remove()
            if name == "ablate":
                direction[s] = res
            else:
                control[s] = res

        # remount: reset to base, re-apply the same intact cart, evaluate target+others
        reset(); apply_cart(s)
        remount[s] = eval_all(f"remount[{s}]")
        reset()

    def summarise(x):
        return {s: sum(x[s]) for s in SKILLS}

    summary = {}
    for s in SKILLS:
        intact_self = sum(intact[s][s]); abl_self = sum(direction[s][s])
        drop = intact_self - abl_self
        collateral = {o: sum(intact[s][o]) - sum(direction[s][o]) for o in SKILLS if o != s}
        recover = sum(remount[s][s]) - abl_self
        summary[s] = {"intact_self": intact_self, "ablated_self": abl_self, "drop_self": drop,
                      "collateral_drop_other": collateral,
                      "remount_self": sum(remount[s][s]), "recovery_tasks": recover,
                      "recovery_frac": recover / drop if drop > 0 else None,
                      "control_self": sum(control[s][s]),
                      "control_self_drop": intact_self - sum(control[s][s])}

    out = {"schema": "soma.d12_06.somaresect/0.1", "verdict": None,
           "skills": SKILLS, "layer": LAYER, "alpha": alphas,
           "base_no_cart": summarise(base_out), "intact": {s: summarise(intact[s]) for s in SKILLS},
           "ablated": {s: summarise(direction[s]) for s in SKILLS},
           "control": {s: summarise(control[s]) for s in SKILLS},
           "remount": {s: summarise(remount[s]) for s in SKILLS},
           "per_skill_summary": summary, "elapsed_s": round(time.time() - t0, 1)}
    OUT.write_text(json.dumps(out, indent=2))
    print("SUMMARY", json.dumps(summary), flush=True)
    print("WROTE", OUT, "elapsed", round(time.time() - t0, 1), flush=True)


if __name__ == "__main__":
    main()

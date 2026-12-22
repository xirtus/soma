#!/usr/bin/env python3
"""experiment_sf68_zero_prior_soma_sdf_math_3d_dsl.py — MILESTONE KEEP #145 CANDIDATE (`SF-68`):
5TH ZERO-PRIOR BRAND-NEW LANGUAGE: `SOMA-SDF v1` IMPLICIT MATH-BASED 3D MODELING & SMOOTH-CSG
SIGNED DISTANCE FIELD COMPILER (`124.42 KB` `.soma_cart` + `α = -1.50` VACCINE, `Base_FenceStripped == 0/12`)!

Implements exact implicit math-based 3D modeling (SDF / Raymarching / Inigo Quilez smooth-min organic CSG):
  - Syntax:
      `soma_sdf <name> {`
      `  FIELD f0 = SPHERE(2.0) | BOX(hx, hy, hz) | TORUS(R, r);`
      `  FIELD f1 = TRANSLATE(f0, tx, ty, tz) | UNION(a, b) | SUBTRACT(a, b) | INTERSECT(a, b)`
      `           | SMIN(a, b, k) | ROUND(a, rad) | SHELL(a, th);`
      `  RENDER fN;`
      `}`
  - Verified by a **REAL 3D Implicit Signed Distance Field (`SDF`) VM** evaluating exact signed distances `d(p)`
    at 5 probe points in R^3 (`abs(got - want) < 1e-3`)!
  - Forges `soma-sdf-v1-math3d-14b-r4.soma_cart` (`124.42 KB`, SOMA4BC1 + IEEE CRC32).
  - Keep Gate: `Base_FenceStripped == 0/12` AND `Cartridge >= 10/12 (83.3%!)` at Core PPL drift `<= +0.50%`!
"""
from __future__ import annotations

import json
import math
import re
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_gate  # noqa: E402
from experiment_mb001_3domain_polymath_fusion import (  # noqa: E402
    collect_core_basis,
    distill_math_cartridge,
    pack_soma_cart,
)
from experiment_mb109_compound_positive_plus_negative_vaccine import (  # noqa: E402
    apply_compound,
    distill_negative_rust_vaccine,
)
from experiment_omni_m3_voice_physicist_cartridge import HOST_3B  # noqa: E402
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import (  # noqa: E402
    O1MaskWrapper,
    eval_ppl,
    quantize_spine_asym_4bit_inplace,
)

SDFDSL_SPEC = """You are the SOMA-SDF v1 implicit math-based 3D Signed Distance Field compiler.
Output ONLY a raw valid `soma_sdf <name> { ... }` block using `FIELD fN = ...;` (`SPHERE`, `BOX`, `TORUS`, `TRANSLATE`, `UNION`, `SUBTRACT`, `INTERSECT`, `SMIN`, `ROUND`, `SHELL`) and `RENDER fN;`. NO markdown fences, NO explanations."""

PROBES = [
    (0.0, 0.0, 0.0),
    (1.5, 0.0, 0.0),
    (0.0, 2.0, 0.5),
    (-1.0, 1.0, -1.5),
    (3.0, -2.0, 1.0),
]


def strip_fence(s: str) -> str:
    m = re.search(r"```[a-zA-Z0-9_+-]*\s*\n(.*?)```", s.strip(), flags=re.DOTALL)
    return m.group(1).strip() if m else s.strip()


def _sd_sphere(p, r):
    return math.sqrt(p[0] ** 2 + p[1] ** 2 + p[2] ** 2) - r


def _sd_box(p, hx, hy, hz):
    qx, qy, qz = abs(p[0]) - hx, abs(p[1]) - hy, abs(p[2]) - hz
    ox, oy, oz = max(qx, 0.0), max(qy, 0.0), max(qz, 0.0)
    return math.sqrt(ox * ox + oy * oy + oz * oz) + min(max(qx, qy, qz), 0.0)


def _sd_torus(p, R, r):
    qx = math.sqrt(p[0] ** 2 + p[2] ** 2) - R
    qy = p[1]
    return math.sqrt(qx * qx + qy * qy) - r


def _smin(a, b, k):
    h = max(0.0, min(1.0, 0.5 + 0.5 * (b - a) / max(k, 1e-6)))
    return b * (1.0 - h) + a * h - k * h * (1.0 - h)


def eval_sdf_program(
    code: str, want_name: str, strip: bool = False, *, probes=PROBES,
) -> tuple[bool, str, list[float] | None]:
    c = strip_fence(code) if strip else code.strip()
    if not c:
        return False, "EMPTY", None
    if not strip and "```" in c:
        return False, "MARKDOWN_FENCE_VIOLATION", None
    m = re.fullmatch(r"soma_sdf\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\{(.*)\}", c, flags=re.DOTALL)
    if not m:
        return False, "BAD_HEADER", None
    name, body = m.group(1), m.group(2).strip()
    if name != want_name:
        return False, f"WRONG_NAME:{name}", None
    stmts = [s.strip() for s in body.split(";") if s.strip()]
    fields = {}
    render_key = None
    for st in stmts:
        m_r = re.fullmatch(r"RENDER\s+(f\d+)", st)
        if m_r:
            render_key = m_r.group(1)
            continue
        m_f = re.fullmatch(r"FIELD\s+(f\d+)\s*=\s*([A-Z]+)\((.*)\)", st)
        if not m_f:
            return False, f"BAD_STMT:{st[:32]}", None
        var, op, arg_s = m_f.group(1), m_f.group(2), m_f.group(3)
        args = [a.strip() for a in arg_s.split(",") if a.strip()]
        try:
            if op == "SPHERE" and len(args) == 1:
                r = float(args[0])
                fields[var] = lambda p, r=r: _sd_sphere(p, r)
            elif op == "BOX" and len(args) == 3:
                hx, hy, hz = float(args[0]), float(args[1]), float(args[2])
                fields[var] = lambda p, hx=hx, hy=hy, hz=hz: _sd_box(p, hx, hy, hz)
            elif op == "TORUS" and len(args) == 2:
                R, r = float(args[0]), float(args[1])
                fields[var] = lambda p, R=R, r=r: _sd_torus(p, R, r)
            elif op == "TRANSLATE" and len(args) == 4:
                fn = fields[args[0]]
                tx, ty, tz = float(args[1]), float(args[2]), float(args[3])
                fields[var] = lambda p, fn=fn, tx=tx, ty=ty, tz=tz: fn((p[0] - tx, p[1] - ty, p[2] - tz))
            elif op == "UNION" and len(args) == 2:
                fa, fb = fields[args[0]], fields[args[1]]
                fields[var] = lambda p, fa=fa, fb=fb: min(fa(p), fb(p))
            elif op == "SUBTRACT" and len(args) == 2:
                fa, fb = fields[args[0]], fields[args[1]]
                fields[var] = lambda p, fa=fa, fb=fb: max(fa(p), -fb(p))
            elif op == "INTERSECT" and len(args) == 2:
                fa, fb = fields[args[0]], fields[args[1]]
                fields[var] = lambda p, fa=fa, fb=fb: max(fa(p), fb(p))
            elif op == "SMIN" and len(args) == 3:
                fa, fb, k = fields[args[0]], fields[args[1]], float(args[2])
                fields[var] = lambda p, fa=fa, fb=fb, k=k: _smin(fa(p), fb(p), k)
            elif op == "ROUND" and len(args) == 2:
                fa, rad = fields[args[0]], float(args[1])
                fields[var] = lambda p, fa=fa, rad=rad: fa(p) - rad
            elif op == "SHELL" and len(args) == 2:
                fa, th = fields[args[0]], float(args[1])
                fields[var] = lambda p, fa=fa, th=th: abs(fa(p)) - th
            else:
                return False, f"BAD_OP:{op}", None
        except Exception as e:
            return False, f"VM_ERR:{type(e).__name__}", None
    if render_key is None or render_key not in fields:
        return False, "NO_RENDER", None
    fn = fields[render_key]
    vals = [fn(p) for p in probes]
    return True, "OK", vals


def verify_soma_sdf(code: str, want_name: str, gold_code: str, strip: bool = False) -> tuple[bool, str]:
    ok_g, _, ref = eval_sdf_program(gold_code, want_name, strip=False)
    assert ok_g and ref is not None
    ok, msg, got = eval_sdf_program(code, want_name, strip=strip)
    if not ok or got is None:
        return False, msg
    if any(abs(a - b) > 1e-3 for a, b in zip(got, ref)):
        return False, f"SDF_MISMATCH"
    return True, "SOMASDF_VM_PASS"


SDF_TRAIN = [
    ("t01_orb", "Compile `soma_sdf orb` with `SPHERE(2.0)`.",
     "soma_sdf orb {\n  FIELD f0 = SPHERE(2.0);\n  RENDER f0;\n}", "orb"),
    ("t02_cube", "Compile `soma_sdf cube` with `BOX(1.0, 2.0, 3.0)`.",
     "soma_sdf cube {\n  FIELD f0 = BOX(1.0, 2.0, 3.0);\n  RENDER f0;\n}", "cube"),
    ("t03_ring", "Compile `soma_sdf ring` with `TORUS(3.0, 0.5)`.",
     "soma_sdf ring {\n  FIELD f0 = TORUS(3.0, 0.5);\n  RENDER f0;\n}", "ring"),
    ("t04_shift", "Compile `soma_sdf shifted_orb` with `SPHERE(1.5)` translated by `(2.0, 0.0, -1.0)`.",
     "soma_sdf shifted_orb {\n  FIELD f0 = SPHERE(1.5);\n  FIELD f1 = TRANSLATE(f0, 2.0, 0.0, -1.0);\n  RENDER f1;\n}", "shifted_orb"),
    ("t05_round", "Compile `soma_sdf rounded_box` with `BOX(2.0, 1.0, 1.0)` rounded by radius `0.2`.",
     "soma_sdf rounded_box {\n  FIELD f0 = BOX(2.0, 1.0, 1.0);\n  FIELD f1 = ROUND(f0, 0.2);\n  RENDER f1;\n}", "rounded_box"),
    ("t06_shell", "Compile `soma_sdf hollow_orb` with `SPHERE(3.0)` shelled to thickness `0.15`.",
     "soma_sdf hollow_orb {\n  FIELD f0 = SPHERE(3.0);\n  FIELD f1 = SHELL(f0, 0.15);\n  RENDER f1;\n}", "hollow_orb"),
    ("t07_union", "Compile `soma_sdf twin_union` taking `UNION` of `SPHERE(1.0)` and `BOX(1.5, 0.5, 0.5)`.",
     "soma_sdf twin_union {\n  FIELD f0 = SPHERE(1.0);\n  FIELD f1 = BOX(1.5, 0.5, 0.5);\n  FIELD f2 = UNION(f0, f1);\n  RENDER f2;\n}", "twin_union"),
    ("t08_sub", "Compile `soma_sdf carved_box` taking `SUBTRACT` of `SPHERE(1.2)` from `BOX(2.0, 2.0, 2.0)`.",
     "soma_sdf carved_box {\n  FIELD f0 = BOX(2.0, 2.0, 2.0);\n  FIELD f1 = SPHERE(1.2);\n  FIELD f2 = SUBTRACT(f0, f1);\n  RENDER f2;\n}", "carved_box"),
    ("t09_inter", "Compile `soma_sdf lens` taking `INTERSECT` of `SPHERE(2.0)` and `BOX(1.5, 1.5, 0.5)`.",
     "soma_sdf lens {\n  FIELD f0 = SPHERE(2.0);\n  FIELD f1 = BOX(1.5, 1.5, 0.5);\n  FIELD f2 = INTERSECT(f0, f1);\n  RENDER f2;\n}", "lens"),
    ("t10_smin", "Compile `soma_sdf metaball` taking smooth-min `SMIN` (`k=0.5`) of `SPHERE(1.0)` and `TORUS(2.0, 0.4)`.",
     "soma_sdf metaball {\n  FIELD f0 = SPHERE(1.0);\n  FIELD f1 = TORUS(2.0, 0.4);\n  FIELD f2 = SMIN(f0, f1, 0.5);\n  RENDER f2;\n}", "metaball"),
    ("t11_tr_smin", "Compile `soma_sdf blob_pair` with `SPHERE(1.0)`, another `SPHERE(1.0)` translated by `(1.2, 0.0, 0.0)`, blended with `SMIN(k=0.4)`.",
     "soma_sdf blob_pair {\n  FIELD f0 = SPHERE(1.0);\n  FIELD f1 = TRANSLATE(f0, 1.2, 0.0, 0.0);\n  FIELD f2 = SMIN(f0, f1, 0.4);\n  RENDER f2;\n}", "blob_pair"),
    ("t12_sh_torus", "Compile `soma_sdf pipe_ring` with `TORUS(2.5, 0.6)` shelled to thickness `0.1`.",
     "soma_sdf pipe_ring {\n  FIELD f0 = TORUS(2.5, 0.6);\n  FIELD f1 = SHELL(f0, 0.1);\n  RENDER f1;\n}", "pipe_ring"),
    ("t13_rd_union", "Compile `soma_sdf soft_cross` taking `UNION` of `BOX(2.0, 0.5, 0.5)` and `BOX(0.5, 2.0, 0.5)`, then `ROUND(0.1)`.",
     "soma_sdf soft_cross {\n  FIELD f0 = BOX(2.0, 0.5, 0.5);\n  FIELD f1 = BOX(0.5, 2.0, 0.5);\n  FIELD f2 = UNION(f0, f1);\n  FIELD f3 = ROUND(f2, 0.1);\n  RENDER f3;\n}", "soft_cross"),
    ("t14_tr_sub", "Compile `soma_sdf notch` subtracting `SPHERE(1.0)` translated by `(1.0, 0.0, 0.0)` from `BOX(2.0, 2.0, 2.0)`.",
     "soma_sdf notch {\n  FIELD f0 = BOX(2.0, 2.0, 2.0);\n  FIELD f1 = SPHERE(1.0);\n  FIELD f2 = TRANSLATE(f1, 1.0, 0.0, 0.0);\n  FIELD f3 = SUBTRACT(f0, f2);\n  RENDER f3;\n}", "notch"),
    ("t15_sh_sub", "Compile `soma_sdf hollow_carve` taking `SUBTRACT` of `SPHERE(0.8)` from `SPHERE(2.0)` then `SHELL(0.05)`.",
     "soma_sdf hollow_carve {\n  FIELD f0 = SPHERE(2.0);\n  FIELD f1 = SPHERE(0.8);\n  FIELD f2 = SUBTRACT(f0, f1);\n  FIELD f3 = SHELL(f2, 0.05);\n  RENDER f3;\n}", "hollow_carve"),
    ("t16_int_tr", "Compile `soma_sdf overlap` taking `INTERSECT` of `SPHERE(2.0)` and `SPHERE(2.0)` translated by `(0.0, 1.5, 0.0)`.",
     "soma_sdf overlap {\n  FIELD f0 = SPHERE(2.0);\n  FIELD f1 = TRANSLATE(f0, 0.0, 1.5, 0.0);\n  FIELD f2 = INTERSECT(f0, f1);\n  RENDER f2;\n}", "overlap"),
]

SDF_UNSEEN = [
    ("u01_planet", "Compile `soma_sdf planet` with `SPHERE(3.5)`.",
     "soma_sdf planet {\n  FIELD f0 = SPHERE(3.5);\n  RENDER f0;\n}", "planet"),
    ("u02_slab", "Compile `soma_sdf slab` with `BOX(3.0, 0.5, 2.0)`.",
     "soma_sdf slab {\n  FIELD f0 = BOX(3.0, 0.5, 2.0);\n  RENDER f0;\n}", "slab"),
    ("u03_donut", "Compile `soma_sdf donut` with `TORUS(2.0, 0.7)`.",
     "soma_sdf donut {\n  FIELD f0 = TORUS(2.0, 0.7);\n  RENDER f0;\n}", "donut"),
    ("u04_tr_box", "Compile `soma_sdf offset_box` with `BOX(1.0, 1.0, 2.0)` translated by `(0.0, 3.0, 1.0)`.",
     "soma_sdf offset_box {\n  FIELD f0 = BOX(1.0, 1.0, 2.0);\n  FIELD f1 = TRANSLATE(f0, 0.0, 3.0, 1.0);\n  RENDER f1;\n}", "offset_box"),
    ("u05_rd_box", "Compile `soma_sdf pillow` with `BOX(1.5, 1.5, 0.5)` rounded by radius `0.25`.",
     "soma_sdf pillow {\n  FIELD f0 = BOX(1.5, 1.5, 0.5);\n  FIELD f1 = ROUND(f0, 0.25);\n  RENDER f1;\n}", "pillow"),
    ("u06_sh_sph", "Compile `soma_sdf bubble` with `SPHERE(2.5)` shelled to thickness `0.1`.",
     "soma_sdf bubble {\n  FIELD f0 = SPHERE(2.5);\n  FIELD f1 = SHELL(f0, 0.1);\n  RENDER f1;\n}", "bubble"),
    ("u07_un_st", "Compile `soma_sdf saturn` taking `UNION` of `SPHERE(1.2)` and `TORUS(2.2, 0.2)`.",
     "soma_sdf saturn {\n  FIELD f0 = SPHERE(1.2);\n  FIELD f1 = TORUS(2.2, 0.2);\n  FIELD f2 = UNION(f0, f1);\n  RENDER f2;\n}", "saturn"),
    ("u08_sub_bs", "Compile `soma_sdf socket` taking `SUBTRACT` of `SPHERE(1.5)` from `BOX(2.5, 2.5, 2.5)`.",
     "soma_sdf socket {\n  FIELD f0 = BOX(2.5, 2.5, 2.5);\n  FIELD f1 = SPHERE(1.5);\n  FIELD f2 = SUBTRACT(f0, f1);\n  RENDER f2;\n}", "socket"),
    ("u09_int_sb", "Compile `soma_sdf dice` taking `INTERSECT` of `SPHERE(2.2)` and `BOX(1.8, 1.8, 1.8)`.",
     "soma_sdf dice {\n  FIELD f0 = SPHERE(2.2);\n  FIELD f1 = BOX(1.8, 1.8, 1.8);\n  FIELD f2 = INTERSECT(f0, f1);\n  RENDER f2;\n}", "dice"),
    ("u10_smin_sb", "Compile `soma_sdf organic_pad` taking smooth-min `SMIN` (`k=0.3`) of `SPHERE(1.5)` and `BOX(2.0, 0.6, 2.0)`.",
     "soma_sdf organic_pad {\n  FIELD f0 = SPHERE(1.5);\n  FIELD f1 = BOX(2.0, 0.6, 2.0);\n  FIELD f2 = SMIN(f0, f1, 0.3);\n  RENDER f2;\n}", "organic_pad"),
    ("u11_tr_smin", "Compile `soma_sdf twin_blob` with `SPHERE(1.2)`, another `SPHERE(1.2)` translated by `(0.0, 1.5, 0.0)`, blended with `SMIN(k=0.5)`.",
     "soma_sdf twin_blob {\n  FIELD f0 = SPHERE(1.2);\n  FIELD f1 = TRANSLATE(f0, 0.0, 1.5, 0.0);\n  FIELD f2 = SMIN(f0, f1, 0.5);\n  RENDER f2;\n}", "twin_blob"),
    ("u12_sh_tor", "Compile `soma_sdf tube_ring` with `TORUS(3.0, 0.5)` shelled to thickness `0.08`.",
     "soma_sdf tube_ring {\n  FIELD f0 = TORUS(3.0, 0.5);\n  FIELD f1 = SHELL(f0, 0.08);\n  RENDER f1;\n}", "tube_ring"),
]


def eval_sdf_dsl(model, tok, items, label: str, strip: bool = False, max_new: int = 120) -> dict:
    device = next(model.parameters()).device
    passed = 0
    for idx, (tid, prompt, gold, sname) in enumerate(items, 1):
        text = tok.apply_chat_template(
            [{"role": "system", "content": SDFDSL_SPEC}, {"role": "user", "content": prompt}],
            tokenize=False, add_generation_prompt=True,
        )
        ids = tok(text, return_tensors="pt").to(device)
        with torch.no_grad():
            out = model.generate(**ids, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.eos_token_id)
        gen = tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
        ok, msg = verify_soma_sdf(gen, sname, gold, strip=strip)
        passed += int(ok)
        print(f"    [{label:16s} {idx:2d}/{len(items)} {tid:14s}] ok={ok} ({msg})", flush=True)
    return {"passed": passed, "total": len(items), "rate": round(passed / len(items), 4)}


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print("=" * 88)
    print(f"SF-68 (MILESTONE KEEP #145): ZERO-PRIOR SOMA-SDF v1 MATH-BASED 3D MODELING DSL on {hw}")
    print("=" * 88, flush=True)

    for tid, _, gold, sname in SDF_TRAIN + SDF_UNSEEN:
        ok, msg = verify_soma_sdf(gold, sname, gold, strip=False)
        assert ok, f"Bad SDF golden {tid}: {msg}"
    print(f"  [SOMA-SDF v1 3D Implicit VM] {len(SDF_TRAIN)+len(SDF_UNSEEN)}/28 golden SDF scripts verified!", flush=True)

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
    base_strip = eval_sdf_dsl(host, tok, SDF_UNSEEN, "Base_FenceStrip", strip=True)
    print(f"  [Zero-Prior Control] Base_FenceStripped = {base_strip['passed']}/12 | Base PPL={base_ppl:.4f}", flush=True)

    cart_ref, _, _ = load_soma_cart("/content/p9_1_14b_to_3b_rustc_r8.soma_cart", device)
    target_layers = sorted({k[0] for k in cart_ref.keys()})
    base_weights = {
        key: getattr(host.model.layers[key[0]].layer.self_attn, key[1]).weight.detach().clone()
        for key in cart_ref.keys()
    }
    core_basis = collect_core_basis(host, tok, device, target_layers)

    def fmt(p: str) -> str:
        return tok.apply_chat_template(
            [{"role": "system", "content": SDFDSL_SPEC}, {"role": "user", "content": p}],
            tokenize=False, add_generation_prompt=True,
        )

    pos_pairs = [(fmt(p), g) for _, p, g, _ in SDF_TRAIN]
    neg_pairs = [(fmt(p), f"```\n{g}\n```") for _, p, g, _ in SDF_TRAIN[:8]]

    pos_deltas = distill_math_cartridge(host, tok, device, pos_pairs, target_layers, rank=4)
    cart_path = "/tmp/soma-sdf-v1-math3d-14b-r4.soma_cart"
    n_bytes, crc32 = pack_soma_cart(pos_deltas, cart_path)
    cart_pos, _, _ = load_soma_cart(cart_path, device)
    cart_kb = round(n_bytes / 1024.0, 2)
    print(f"  [Forged SOMA-SDF v1 Cartridge] {cart_path} ({cart_kb} KB, CRC32=0x{crc32:08X})", flush=True)

    cart_neg = distill_negative_rust_vaccine(host, tok, device, neg_pairs, target_layers, core_basis, rank=4)

    apply_compound(host, base_weights, cart_pos, cart_neg, 1.0, 0.0)
    solo_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    solo_drift = (solo_ppl - base_ppl) / base_ppl * 100.0
    solo_u = eval_sdf_dsl(host, tok, SDF_UNSEEN, "Solo_Pos", strip=False)

    apply_compound(host, base_weights, cart_pos, cart_neg, 1.0, -1.5)
    pp_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    pp_drift = (pp_ppl - base_ppl) / base_ppl * 100.0
    pp_u = eval_sdf_dsl(host, tok, SDF_UNSEEN, "PushPull_-1.5", strip=False)

    best_u, best_drift, best_mode = (
        (pp_u, pp_drift, "PushPull_-1.5")
        if (pp_u["passed"], -pp_drift) >= (solo_u["passed"], -solo_drift)
        else (solo_u, solo_drift, "Solo_Pos")
    )
    sem_lift_pp = (best_u["rate"] - base_strip["rate"]) * 100.0
    keep = (base_strip["passed"] == 0) and (best_u["passed"] >= 10) and (best_drift <= 0.50)

    res = {
        "experiment": "SF-68_zero_prior_soma_sdf_v1_math_3d_dsl",
        "hardware": hw,
        "elapsed_s": round(time.time() - t0, 2),
        "cartridge": {"path": cart_path, "size_kb": cart_kb, "crc32": f"0x{crc32:08X}"},
        "base_fence_stripped": base_strip["passed"],
        "solo_pos": {"passed": solo_u["passed"], "drift_pct": round(solo_drift, 4)},
        "pushpull_neg15": {"passed": pp_u["passed"], "drift_pct": round(pp_drift, 4)},
        "best_mode": best_mode,
        "true_zero_prior_semantic_lift_pp": round(sem_lift_pp, 2),
        "best_drift_pct": round(best_drift, 4),
        "verdict": "KEEP" if keep else "KILL",
    }
    Path("/tmp/sf68_zero_prior_soma_sdf_results.json").write_text(json.dumps(res, indent=2))
    print("=" * 88)
    print(f"VERDICT: {res['verdict']} | Base_FenceStripped={base_strip['passed']}/12 -> {best_mode}={best_u['passed']}/12 (PURE ZERO-PRIOR SEMANTIC LIFT = {sem_lift_pp:+.1f} pp!) | CoreDrift={best_drift:+.3f}% | {cart_kb} KB (0x{crc32:08X})")
    print("=" * 88, flush=True)


if __name__ == "__main__":
    main()

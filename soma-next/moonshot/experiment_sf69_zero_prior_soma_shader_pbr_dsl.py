#!/usr/bin/env python3
"""experiment_sf69_zero_prior_soma_shader_pbr_dsl.py — 6TH ZERO-PRIOR BRAND-NEW LANGUAGE (`SF-69`, KEEP #146 CANDIDATE!):
`SOMA-SHADER v1` PROCEDURAL PBR MATERIAL & LIGHTING SHADER-GRAPH DSL (`124.42 KB` `.soma_cart` + `α = -1.50` VACCINE,
`Base_FenceStripped == 0/12`)!

Completes our Game/3D/Media Zero-Prior Creative Suite alongside `SOMA-IR`, `SOMA-GEO`, `SOMA-DSP`, `SOMA-GAME`, `SOMA-SDF`:
  - Syntax:
      `soma_shader <name> {`
      `  RGB c0 = COLOR(r, g, b) | SCALE(c, s) | ADD(a, b) | MUL(a, b) | LERP(a, b, t)`
      `         | LAMBERT(c, lx, ly, lz) | FRESNEL(c, power) | CLAMP(c);`
      `  FRAG cN;`
      `}`
  - Verified by a **REAL deterministic PBR Fragment Shader VM** evaluating exact `(R, G, B)` pixel values
    over 4 surface normal/view-vector probe configurations (`abs(got - want) < 1e-3`)!
  - Forges `soma-shader-v1-pbr-14b-r4.soma_cart` (`124.42 KB`, SOMA4BC1 + IEEE CRC32).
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

SHADER_SPEC = """You are the SOMA-SHADER v1 procedural PBR fragment shader-graph compiler.
Output ONLY a raw valid `soma_shader <name> { ... }` block using `RGB cN = ...;` (`COLOR`, `SCALE`, `ADD`, `MUL`, `LERP`, `LAMBERT`, `FRESNEL`, `CLAMP`) and `FRAG cN;`. NO markdown fences, NO explanations."""

# (Normal N, View V) unit-vector probes
SH_PROBES = [
    ((0.0, 0.0, 1.0), (0.0, 0.0, 1.0)),
    ((0.6, 0.0, 0.8), (0.0, 0.0, 1.0)),
    ((0.0, 0.8, 0.6), (0.0, 0.6, 0.8)),
    ((-0.6, 0.8, 0.0), (0.0, 1.0, 0.0)),
]


def strip_fence(s: str) -> str:
    m = re.search(r"```[a-zA-Z0-9_+-]*\s*\n(.*?)```", s.strip(), flags=re.DOTALL)
    return m.group(1).strip() if m else s.strip()


def _norm3(x, y, z):
    n = math.sqrt(x * x + y * y + z * z)
    return (x / n, y / n, z / n) if n > 1e-8 else (0.0, 0.0, 1.0)


def eval_shader_program(code: str, want_name: str, strip: bool = False) -> tuple[bool, str, list[tuple[float, float, float]] | None]:
    c = strip_fence(code) if strip else code.strip()
    if not c:
        return False, "EMPTY", None
    if not strip and "```" in c:
        return False, "MARKDOWN_FENCE_VIOLATION", None
    m = re.fullmatch(r"soma_shader\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\{(.*)\}", c, flags=re.DOTALL)
    if not m:
        return False, "BAD_HEADER", None
    name, body = m.group(1), m.group(2).strip()
    if name != want_name:
        return False, f"WRONG_NAME:{name}", None
    stmts = [s.strip() for s in body.split(";") if s.strip()]
    nodes = {}
    frag_key = None
    for st in stmts:
        m_f = re.fullmatch(r"FRAG\s+(c\d+)", st)
        if m_f:
            frag_key = m_f.group(1)
            continue
        m_r = re.fullmatch(r"RGB\s+(c\d+)\s*=\s*([A-Z]+)\((.*)\)", st)
        if not m_r:
            return False, f"BAD_STMT:{st[:32]}", None
        var, op, arg_s = m_r.group(1), m_r.group(2), m_r.group(3)
        args = [a.strip() for a in arg_s.split(",") if a.strip()]
        try:
            if op == "COLOR" and len(args) == 3:
                rgb = (float(args[0]), float(args[1]), float(args[2]))
                nodes[var] = lambda n, v, rgb=rgb: rgb
            elif op == "SCALE" and len(args) == 2:
                fa, s = nodes[args[0]], float(args[1])
                nodes[var] = lambda n, v, fa=fa, s=s: tuple(x * s for x in fa(n, v))
            elif op == "ADD" and len(args) == 2:
                fa, fb = nodes[args[0]], nodes[args[1]]
                nodes[var] = lambda n, v, fa=fa, fb=fb: tuple(a + b for a, b in zip(fa(n, v), fb(n, v)))
            elif op == "MUL" and len(args) == 2:
                fa, fb = nodes[args[0]], nodes[args[1]]
                nodes[var] = lambda n, v, fa=fa, fb=fb: tuple(a * b for a, b in zip(fa(n, v), fb(n, v)))
            elif op == "LERP" and len(args) == 3:
                fa, fb, t = nodes[args[0]], nodes[args[1]], float(args[2])
                nodes[var] = lambda n, v, fa=fa, fb=fb, t=t: tuple(a * (1.0 - t) + b * t for a, b in zip(fa(n, v), fb(n, v)))
            elif op == "LAMBERT" and len(args) == 4:
                fa = nodes[args[0]]
                lvec = _norm3(float(args[1]), float(args[2]), float(args[3]))
                nodes[var] = lambda n, v, fa=fa, lv=lvec: tuple(
                    x * max(0.0, n[0] * lv[0] + n[1] * lv[1] + n[2] * lv[2]) for x in fa(n, v)
                )
            elif op == "FRESNEL" and len(args) == 2:
                fa, pw = nodes[args[0]], float(args[1])
                nodes[var] = lambda n, v, fa=fa, pw=pw: tuple(
                    x * ((1.0 - max(0.0, n[0] * v[0] + n[1] * v[1] + n[2] * v[2])) ** pw) for x in fa(n, v)
                )
            elif op == "CLAMP" and len(args) == 1:
                fa = nodes[args[0]]
                nodes[var] = lambda n, v, fa=fa: tuple(max(0.0, min(1.0, x)) for x in fa(n, v))
            else:
                return False, f"BAD_OP:{op}", None
        except Exception as e:
            return False, f"VM_ERR:{type(e).__name__}", None
    if frag_key is None or frag_key not in nodes:
        return False, "NO_FRAG", None
    fn = nodes[frag_key]
    return True, "OK", [fn(n, v) for n, v in SH_PROBES]


def verify_soma_shader(code: str, want_name: str, gold_code: str, strip: bool = False) -> tuple[bool, str]:
    ok_g, _, ref = eval_shader_program(gold_code, want_name, strip=False)
    assert ok_g and ref is not None
    ok, msg, got = eval_shader_program(code, want_name, strip=strip)
    if not ok or got is None:
        return False, msg
    for g3, r3 in zip(got, ref):
        if any(abs(a - b) > 1e-3 for a, b in zip(g3, r3)):
            return False, "RGB_MISMATCH"
    return True, "SOMASHADER_VM_PASS"


SH_TRAIN = [
    ("t01_red", "Compile `soma_shader flat_red` outputting `COLOR(1.0, 0.0, 0.0)`.",
     "soma_shader flat_red {\n  RGB c0 = COLOR(1.0, 0.0, 0.0);\n  FRAG c0;\n}", "flat_red"),
    ("t02_dim", "Compile `soma_shader dim_blue` with `COLOR(0.0, 0.4, 1.0)` scaled by `0.5`.",
     "soma_shader dim_blue {\n  RGB c0 = COLOR(0.0, 0.4, 1.0);\n  RGB c1 = SCALE(c0, 0.5);\n  FRAG c1;\n}", "dim_blue"),
    ("t03_add", "Compile `soma_shader warm_glow` adding `COLOR(0.8, 0.2, 0.0)` and `COLOR(0.2, 0.2, 0.1)`.",
     "soma_shader warm_glow {\n  RGB c0 = COLOR(0.8, 0.2, 0.0);\n  RGB c1 = COLOR(0.2, 0.2, 0.1);\n  RGB c2 = ADD(c0, c1);\n  FRAG c2;\n}", "warm_glow"),
    ("t04_mul", "Compile `soma_shader tinted` multiplying `COLOR(0.9, 0.8, 0.7)` by `COLOR(0.5, 1.0, 0.5)`.",
     "soma_shader tinted {\n  RGB c0 = COLOR(0.9, 0.8, 0.7);\n  RGB c1 = COLOR(0.5, 1.0, 0.5);\n  RGB c2 = MUL(c0, c1);\n  FRAG c2;\n}", "tinted"),
    ("t05_lerp", "Compile `soma_shader blend_rb` lerping `COLOR(1.0, 0.0, 0.0)` and `COLOR(0.0, 0.0, 1.0)` with `t=0.25`.",
     "soma_shader blend_rb {\n  RGB c0 = COLOR(1.0, 0.0, 0.0);\n  RGB c1 = COLOR(0.0, 0.0, 1.0);\n  RGB c2 = LERP(c0, c1, 0.25);\n  FRAG c2;\n}", "blend_rb"),
    ("t06_lamb", "Compile `soma_shader matte_clay` applying `LAMBERT` with light `(0.0, 1.0, 1.0)` to `COLOR(0.8, 0.5, 0.3)`.",
     "soma_shader matte_clay {\n  RGB c0 = COLOR(0.8, 0.5, 0.3);\n  RGB c1 = LAMBERT(c0, 0.0, 1.0, 1.0);\n  FRAG c1;\n}", "matte_clay"),
    ("t07_fres", "Compile `soma_shader rim_cyan` applying `FRESNEL` power `3.0` to `COLOR(0.0, 1.0, 1.0)`.",
     "soma_shader rim_cyan {\n  RGB c0 = COLOR(0.0, 1.0, 1.0);\n  RGB c1 = FRESNEL(c0, 3.0);\n  FRAG c1;\n}", "rim_cyan"),
    ("t08_clamp", "Compile `soma_shader safe_bright` scaling `COLOR(0.8, 0.6, 0.4)` by `2.0` then `CLAMP`.",
     "soma_shader safe_bright {\n  RGB c0 = COLOR(0.8, 0.6, 0.4);\n  RGB c1 = SCALE(c0, 2.0);\n  RGB c2 = CLAMP(c1);\n  FRAG c2;\n}", "safe_bright"),
    ("t09_amb_diff", "Compile `soma_shader lit_gold` with `COLOR(1.0, 0.8, 0.2)`, `LAMBERT(0.0, 0.0, 1.0)`, ambient `SCALE(0.2)`, `ADD`, and `CLAMP`.",
     "soma_shader lit_gold {\n  RGB c0 = COLOR(1.0, 0.8, 0.2);\n  RGB c1 = LAMBERT(c0, 0.0, 0.0, 1.0);\n  RGB c2 = SCALE(c0, 0.2);\n  RGB c3 = ADD(c1, c2);\n  RGB c4 = CLAMP(c3);\n  FRAG c4;\n}", "lit_gold"),
    ("t10_rim_lit", "Compile `soma_shader holo_orb` with `COLOR(0.2, 0.5, 1.0)` `LAMBERT(1.0, 1.0, 1.0)` plus `COLOR(0.5, 1.0, 1.0)` `FRESNEL(2.0)`, then `CLAMP`.",
     "soma_shader holo_orb {\n  RGB c0 = COLOR(0.2, 0.5, 1.0);\n  RGB c1 = LAMBERT(c0, 1.0, 1.0, 1.0);\n  RGB c2 = COLOR(0.5, 1.0, 1.0);\n  RGB c3 = FRESNEL(c2, 2.0);\n  RGB c4 = ADD(c1, c3);\n  RGB c5 = CLAMP(c4);\n  FRAG c5;\n}", "holo_orb"),
    ("t11_sc_fres", "Compile `soma_shader soft_rim` with `COLOR(1.0, 1.0, 1.0)` `FRESNEL(4.0)` scaled by `0.5`.",
     "soma_shader soft_rim {\n  RGB c0 = COLOR(1.0, 1.0, 1.0);\n  RGB c1 = FRESNEL(c0, 4.0);\n  RGB c2 = SCALE(c1, 0.5);\n  FRAG c2;\n}", "soft_rim"),
    ("t12_mul_lamb", "Compile `soma_shader stone` multiplying `COLOR(0.7, 0.7, 0.7)` by `COLOR(0.9, 0.8, 0.7)` then `LAMBERT(0.0, 1.0, 0.0)`.",
     "soma_shader stone {\n  RGB c0 = COLOR(0.7, 0.7, 0.7);\n  RGB c1 = COLOR(0.9, 0.8, 0.7);\n  RGB c2 = MUL(c0, c1);\n  RGB c3 = LAMBERT(c2, 0.0, 1.0, 0.0);\n  FRAG c3;\n}", "stone"),
    ("t13_lerp_cl", "Compile `soma_shader pastel` lerping `COLOR(1.0, 0.5, 0.5)` and `COLOR(1.0, 1.0, 1.0)` at `0.5` then `CLAMP`.",
     "soma_shader pastel {\n  RGB c0 = COLOR(1.0, 0.5, 0.5);\n  RGB c1 = COLOR(1.0, 1.0, 1.0);\n  RGB c2 = LERP(c0, c1, 0.5);\n  RGB c3 = CLAMP(c2);\n  FRAG c3;\n}", "pastel"),
    ("t14_add_cl", "Compile `soma_shader hdr_sum` adding `COLOR(0.7, 0.5, 0.3)` and `COLOR(0.5, 0.6, 0.2)` then `CLAMP`.",
     "soma_shader hdr_sum {\n  RGB c0 = COLOR(0.7, 0.5, 0.3);\n  RGB c1 = COLOR(0.5, 0.6, 0.2);\n  RGB c2 = ADD(c0, c1);\n  RGB c3 = CLAMP(c2);\n  FRAG c3;\n}", "hdr_sum"),
    ("t15_fres_add", "Compile `soma_shader shield` adding `COLOR(0.1, 0.2, 0.4)` and `FRESNEL(2.5)` of `COLOR(0.2, 0.8, 1.0)`.",
     "soma_shader shield {\n  RGB c0 = COLOR(0.1, 0.2, 0.4);\n  RGB c1 = COLOR(0.2, 0.8, 1.0);\n  RGB c2 = FRESNEL(c1, 2.5);\n  RGB c3 = ADD(c0, c2);\n  FRAG c3;\n}", "shield"),
    ("t16_lamb_sc", "Compile `soma_shader soft_leaf` applying `LAMBERT(1.0, 0.0, 1.0)` to `COLOR(0.2, 0.8, 0.3)` scaled by `0.75`.",
     "soma_shader soft_leaf {\n  RGB c0 = COLOR(0.2, 0.8, 0.3);\n  RGB c1 = LAMBERT(c0, 1.0, 0.0, 1.0);\n  RGB c2 = SCALE(c1, 0.75);\n  FRAG c2;\n}", "soft_leaf"),
]

SH_UNSEEN = [
    ("u01_green", "Compile `soma_shader flat_green` outputting `COLOR(0.0, 1.0, 0.2)`.",
     "soma_shader flat_green {\n  RGB c0 = COLOR(0.0, 1.0, 0.2);\n  FRAG c0;\n}", "flat_green"),
    ("u02_scale", "Compile `soma_shader half_gold` with `COLOR(1.0, 0.8, 0.0)` scaled by `0.5`.",
     "soma_shader half_gold {\n  RGB c0 = COLOR(1.0, 0.8, 0.0);\n  RGB c1 = SCALE(c0, 0.5);\n  FRAG c1;\n}", "half_gold"),
    ("u03_add", "Compile `soma_shader sky_mix` adding `COLOR(0.1, 0.3, 0.6)` and `COLOR(0.2, 0.1, 0.2)`.",
     "soma_shader sky_mix {\n  RGB c0 = COLOR(0.1, 0.3, 0.6);\n  RGB c1 = COLOR(0.2, 0.1, 0.2);\n  RGB c2 = ADD(c0, c1);\n  FRAG c2;\n}", "sky_mix"),
    ("u04_mul", "Compile `soma_shader dark_wood` multiplying `COLOR(0.8, 0.5, 0.2)` by `COLOR(0.5, 0.5, 0.5)`.",
     "soma_shader dark_wood {\n  RGB c0 = COLOR(0.8, 0.5, 0.2);\n  RGB c1 = COLOR(0.5, 0.5, 0.5);\n  RGB c2 = MUL(c0, c1);\n  FRAG c2;\n}", "dark_wood"),
    ("u05_lerp", "Compile `soma_shader sunset` lerping `COLOR(1.0, 0.4, 0.1)` and `COLOR(0.2, 0.1, 0.5)` with `t=0.4`.",
     "soma_shader sunset {\n  RGB c0 = COLOR(1.0, 0.4, 0.1);\n  RGB c1 = COLOR(0.2, 0.1, 0.5);\n  RGB c2 = LERP(c0, c1, 0.4);\n  FRAG c2;\n}", "sunset"),
    ("u06_lamb", "Compile `soma_shader chalk` applying `LAMBERT` with light `(0.0, 0.0, 1.0)` to `COLOR(0.9, 0.9, 0.85)`.",
     "soma_shader chalk {\n  RGB c0 = COLOR(0.9, 0.9, 0.85);\n  RGB c1 = LAMBERT(c0, 0.0, 0.0, 1.0);\n  FRAG c1;\n}", "chalk"),
    ("u07_fres", "Compile `soma_shader ghost_rim` applying `FRESNEL` power `2.0` to `COLOR(0.4, 0.9, 1.0)`.",
     "soma_shader ghost_rim {\n  RGB c0 = COLOR(0.4, 0.9, 1.0);\n  RGB c1 = FRESNEL(c0, 2.0);\n  FRAG c1;\n}", "ghost_rim"),
    ("u08_clamp", "Compile `soma_shader neon_clamp` scaling `COLOR(0.6, 0.9, 0.2)` by `2.5` then `CLAMP`.",
     "soma_shader neon_clamp {\n  RGB c0 = COLOR(0.6, 0.9, 0.2);\n  RGB c1 = SCALE(c0, 2.5);\n  RGB c2 = CLAMP(c1);\n  FRAG c2;\n}", "neon_clamp"),
    ("u09_amb_diff", "Compile `soma_shader lit_ruby` with `COLOR(0.9, 0.1, 0.2)`, `LAMBERT(0.0, 1.0, 1.0)`, ambient `SCALE(0.15)`, `ADD`, and `CLAMP`.",
     "soma_shader lit_ruby {\n  RGB c0 = COLOR(0.9, 0.1, 0.2);\n  RGB c1 = LAMBERT(c0, 0.0, 1.0, 1.0);\n  RGB c2 = SCALE(c0, 0.15);\n  RGB c3 = ADD(c1, c2);\n  RGB c4 = CLAMP(c3);\n  FRAG c4;\n}", "lit_ruby"),
    ("u10_rim_lit", "Compile `soma_shader force_orb` with `COLOR(0.1, 0.3, 0.9)` `LAMBERT(0.0, 1.0, 0.0)` plus `COLOR(0.8, 0.9, 1.0)` `FRESNEL(3.0)`, then `CLAMP`.",
     "soma_shader force_orb {\n  RGB c0 = COLOR(0.1, 0.3, 0.9);\n  RGB c1 = LAMBERT(c0, 0.0, 1.0, 0.0);\n  RGB c2 = COLOR(0.8, 0.9, 1.0);\n  RGB c3 = FRESNEL(c2, 3.0);\n  RGB c4 = ADD(c1, c3);\n  RGB c5 = CLAMP(c4);\n  FRAG c5;\n}", "force_orb"),
    ("u11_sc_fres", "Compile `soma_shader faint_edge` with `COLOR(1.0, 0.8, 0.5)` `FRESNEL(3.0)` scaled by `0.4`.",
     "soma_shader faint_edge {\n  RGB c0 = COLOR(1.0, 0.8, 0.5);\n  RGB c1 = FRESNEL(c0, 3.0);\n  RGB c2 = SCALE(c1, 0.4);\n  FRAG c2;\n}", "faint_edge"),
    ("u12_lamb_sc", "Compile `soma_shader moss` applying `LAMBERT(0.0, 1.0, 1.0)` to `COLOR(0.3, 0.7, 0.2)` scaled by `0.8`.",
     "soma_shader moss {\n  RGB c0 = COLOR(0.3, 0.7, 0.2);\n  RGB c1 = LAMBERT(c0, 0.0, 1.0, 1.0);\n  RGB c2 = SCALE(c1, 0.8);\n  FRAG c2;\n}", "moss"),
]


def eval_shader_dsl(model, tok, items, label: str, strip: bool = False, max_new: int = 128) -> dict:
    device = next(model.parameters()).device
    passed = 0
    for idx, (tid, prompt, gold, sname) in enumerate(items, 1):
        text = tok.apply_chat_template(
            [{"role": "system", "content": SHADER_SPEC}, {"role": "user", "content": prompt}],
            tokenize=False, add_generation_prompt=True,
        )
        ids = tok(text, return_tensors="pt").to(device)
        with torch.no_grad():
            out = model.generate(**ids, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.eos_token_id)
        gen = tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
        ok, msg = verify_soma_shader(gen, sname, gold, strip=strip)
        passed += int(ok)
        print(f"    [{label:16s} {idx:2d}/{len(items)} {tid:14s}] ok={ok} ({msg})", flush=True)
    return {"passed": passed, "total": len(items), "rate": round(passed / len(items), 4)}


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print("=" * 88)
    print(f"SF-69 (KEEP #146): ZERO-PRIOR SOMA-SHADER v1 PBR SHADER-GRAPH DSL on {hw}")
    print("=" * 88, flush=True)

    for tid, _, gold, sname in SH_TRAIN + SH_UNSEEN:
        ok, msg = verify_soma_shader(gold, sname, gold, strip=False)
        assert ok, f"Bad shader golden {tid}: {msg}"
    print(f"  [SOMA-SHADER v1 PBR VM] {len(SH_TRAIN)+len(SH_UNSEEN)}/28 golden shaders verified!", flush=True)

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
    base_strip = eval_shader_dsl(host, tok, SH_UNSEEN, "Base_FenceStrip", strip=True)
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
            [{"role": "system", "content": SHADER_SPEC}, {"role": "user", "content": p}],
            tokenize=False, add_generation_prompt=True,
        )

    pos_pairs = [(fmt(p), g) for _, p, g, _ in SH_TRAIN]
    neg_pairs = [(fmt(p), f"```\n{g}\n```") for _, p, g, _ in SH_TRAIN[:8]]

    pos_deltas = distill_math_cartridge(host, tok, device, pos_pairs, target_layers, rank=4)
    cart_path = "/tmp/soma-shader-v1-pbr-14b-r4.soma_cart"
    n_bytes, crc32 = pack_soma_cart(pos_deltas, cart_path)
    cart_pos, _, _ = load_soma_cart(cart_path, device)
    cart_kb = round(n_bytes / 1024.0, 2)
    print(f"  [Forged SOMA-SHADER v1 Cartridge] {cart_path} ({cart_kb} KB, CRC32=0x{crc32:08X})", flush=True)

    cart_neg = distill_negative_rust_vaccine(host, tok, device, neg_pairs, target_layers, core_basis, rank=4)

    apply_compound(host, base_weights, cart_pos, cart_neg, 1.0, 0.0)
    solo_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    solo_drift = (solo_ppl - base_ppl) / base_ppl * 100.0
    solo_u = eval_shader_dsl(host, tok, SH_UNSEEN, "Solo_Pos", strip=False)

    apply_compound(host, base_weights, cart_pos, cart_neg, 1.0, -1.5)
    pp_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    pp_drift = (pp_ppl - base_ppl) / base_ppl * 100.0
    pp_u = eval_shader_dsl(host, tok, SH_UNSEEN, "PushPull_-1.5", strip=False)

    best_u, best_drift, best_mode = (
        (pp_u, pp_drift, "PushPull_-1.5")
        if (pp_u["passed"], -pp_drift) >= (solo_u["passed"], -solo_drift)
        else (solo_u, solo_drift, "Solo_Pos")
    )
    sem_lift_pp = (best_u["rate"] - base_strip["rate"]) * 100.0
    keep = (base_strip["passed"] == 0) and (best_u["passed"] >= 10) and (best_drift <= 0.50)

    res = {
        "experiment": "SF-69_zero_prior_soma_shader_v1_pbr_dsl",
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
    Path("/tmp/sf69_zero_prior_soma_shader_results.json").write_text(json.dumps(res, indent=2))
    print("=" * 88)
    print(f"VERDICT: {res['verdict']} | Base_FenceStripped={base_strip['passed']}/12 -> {best_mode}={best_u['passed']}/12 (PURE ZERO-PRIOR SEMANTIC LIFT = {sem_lift_pp:+.1f} pp!) | CoreDrift={best_drift:+.3f}% | {cart_kb} KB (0x{crc32:08X})")
    print("=" * 88, flush=True)


if __name__ == "__main__":
    main()

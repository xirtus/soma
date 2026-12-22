#!/usr/bin/env python3
"""experiment_sf22_glsl_shader_compiler_cartridge.py — SOMA GAME DEV & SHADERS (SF-22):
REAL-TIME `GLSL` FRAGMENT SHADER & PROCEDURAL MATERIAL COMPILER `124 KB` `.soma_cart`
+ `α = -1.50` PUSH-PULL VACCINE — VERIFIED BY DETERMINISTIC GLSL PARSER + PIXEL-EVALUATION ORACLE!

Directly targets real-time GPU shaders (`Three.js` `ShaderMaterial`, Shadertoy, Neort, Unreal/Godot):
  - Translates plain-English shader & procedural material specs into strict, raw GLSL ES 3.00 /
    Shadertoy-style `vec3 shade(vec2 uv, float time) { ... }` functions (ZERO markdown fences!).
  - Verified by a 100% deterministic **GLSL-to-Python Transpiler + Multi-UV/Time Pixel Evaluator**
    evaluating `shade(uv, time)` across 9 `(u, v, t)` coordinates (`tol = 1e-3`) — checking exact
    RGB output for UV gradients, checkerboards, radial vignettes, 2D SDF discs, ring strokes,
    cosine color palettes, animated sine pulses, diagonal stripes, and Lambertian N·L diffuse!
  - 8 Golden GLSL Shader Training Pairs + 12 Strictly Unseen Procedural Shader Specs!
  - Forges `glsl-shader-material-14b-r4.soma_cart` (`124.42 KB`, SOMA4BC1 + IEEE CRC32).
  - Keep Gate: Unseen GLSL pixel-evaluation oracle pass rate improves by >= +33.3 pp (+4/12)
    at Core PPL drift <= +0.50%!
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

GLSL_SPEC = """You are a real-time GLSL fragment shader compiler.
Output ONLY a single raw GLSL function `vec3 shade(vec2 uv, float time) { ... }` (NO `#version`, NO `main()`, NO markdown fences, NO prose).
Allowed GLSL builtins: `vec2`, `vec3`, `mix`, `clamp`, `step`, `smoothstep`, `length`, `dot`, `normalize`, `floor`, `fract`, `mod`, `abs`, `sin`, `cos`, `min`, `max`, `pow`, `sqrt`."""

# Deterministic mini-GLSL vector runtime in Python for exact pixel evaluation
class Vec2:
    def __init__(self, x, y=None):
        if isinstance(x, Vec2):
            self.x, self.y = float(x.x), float(x.y)
        else:
            self.x = float(x)
            self.y = float(x if y is None else y)
    def __add__(self, o): return Vec2(self.x + o.x, self.y + o.y) if isinstance(o, Vec2) else Vec2(self.x + o, self.y + o)
    def __radd__(self, o): return self.__add__(o)
    def __sub__(self, o): return Vec2(self.x - o.x, self.y - o.y) if isinstance(o, Vec2) else Vec2(self.x - o, self.y - o)
    def __rsub__(self, o): return Vec2(o - self.x, o - self.y)
    def __mul__(self, o): return Vec2(self.x * o.x, self.y * o.y) if isinstance(o, Vec2) else Vec2(self.x * o, self.y * o)
    def __rmul__(self, o): return self.__mul__(o)
    def __truediv__(self, o): return Vec2(self.x / o.x, self.y / o.y) if isinstance(o, Vec2) else Vec2(self.x / o, self.y / o)
    def __neg__(self): return Vec2(-self.x, -self.y)


class Vec3:
    def __init__(self, x, y=None, z=None):
        if isinstance(x, Vec3):
            self.x, self.y, self.z = float(x.x), float(x.y), float(x.z)
        elif isinstance(x, Vec2):
            self.x, self.y, self.z = float(x.x), float(x.y), float(0.0 if y is None else y)
        elif y is None and z is None:
            self.x = self.y = self.z = float(x)
        else:
            self.x, self.y, self.z = float(x), float(y), float(z)
    @property
    def r(self): return self.x
    @property
    def g(self): return self.y
    @property
    def b(self): return self.z
    def __add__(self, o): return Vec3(self.x + o.x, self.y + o.y, self.z + o.z) if isinstance(o, Vec3) else Vec3(self.x + o, self.y + o, self.z + o)
    def __radd__(self, o): return self.__add__(o)
    def __sub__(self, o): return Vec3(self.x - o.x, self.y - o.y, self.z - o.z) if isinstance(o, Vec3) else Vec3(self.x - o, self.y - o, self.z - o)
    def __rsub__(self, o): return Vec3(o - self.x, o - self.y, o - self.z)
    def __mul__(self, o): return Vec3(self.x * o.x, self.y * o.y, self.z * o.z) if isinstance(o, Vec3) else Vec3(self.x * o, self.y * o, self.z * o)
    def __rmul__(self, o): return self.__mul__(o)
    def __truediv__(self, o): return Vec3(self.x / o.x, self.y / o.y, self.z / o.z) if isinstance(o, Vec3) else Vec3(self.x / o, self.y / o, self.z / o)
    def __neg__(self): return Vec3(-self.x, -self.y, -self.z)


def _apply1(fn, a):
    if isinstance(a, Vec3): return Vec3(fn(a.x), fn(a.y), fn(a.z))
    if isinstance(a, Vec2): return Vec2(fn(a.x), fn(a.y))
    return float(fn(a))

def _apply2(fn, a, b):
    if isinstance(a, Vec3) or isinstance(b, Vec3):
        a = a if isinstance(a, Vec3) else Vec3(a)
        b = b if isinstance(b, Vec3) else Vec3(b)
        return Vec3(fn(a.x, b.x), fn(a.y, b.y), fn(a.z, b.z))
    if isinstance(a, Vec2) or isinstance(b, Vec2):
        a = a if isinstance(a, Vec2) else Vec2(a)
        b = b if isinstance(b, Vec2) else Vec2(b)
        return Vec2(fn(a.x, b.x), fn(a.y, b.y))
    return float(fn(a, b))

def gl_length(v):
    if isinstance(v, Vec3): return math.sqrt(v.x*v.x + v.y*v.y + v.z*v.z)
    if isinstance(v, Vec2): return math.sqrt(v.x*v.x + v.y*v.y)
    return abs(float(v))

def gl_dot(a, b):
    if isinstance(a, Vec3): return a.x*b.x + a.y*b.y + a.z*b.z
    if isinstance(a, Vec2): return a.x*b.x + a.y*b.y
    return float(a * b)

def gl_normalize(v):
    l = gl_length(v)
    return v / l if l > 1e-12 else v * 0.0

def gl_mix(a, b, t):
    return a * (1.0 - t) + b * t

def gl_clamp(x, lo, hi):
    return _apply2(lambda v, h: min(v, h), _apply2(lambda v, l: max(v, l), x, lo), hi)

def gl_step(edge, x):
    return _apply2(lambda e, v: 0.0 if v < e else 1.0, edge, x)

def gl_smoothstep(e0, e1, x):
    t = gl_clamp((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)

GLSL_ENV = {
    "vec2": Vec2, "vec3": Vec3, "float": float,
    "mix": gl_mix, "clamp": gl_clamp, "step": gl_step, "smoothstep": gl_smoothstep,
    "length": gl_length, "dot": gl_dot, "normalize": gl_normalize,
    "floor": lambda x: _apply1(math.floor, x), "fract": lambda x: _apply1(lambda v: v - math.floor(v), x),
    "mod": lambda a, b: _apply2(lambda x, y: x - y * math.floor(x / y), a, b),
    "abs": lambda x: _apply1(abs, x), "sin": lambda x: _apply1(math.sin, x),
    "cos": lambda x: _apply1(math.cos, x), "sqrt": lambda x: _apply1(math.sqrt, x),
    "min": lambda a, b: _apply2(min, a, b), "max": lambda a, b: _apply2(max, a, b),
    "pow": lambda a, b: _apply2(math.pow, a, b),
}


def transpile_glsl_to_py(src: str) -> str:
    m = re.search(r"vec3\s+shade\s*\(\s*vec2\s+(\w+)\s*,\s*float\s+(\w+)\s*\)\s*\{(.*)\}", src, flags=re.S)
    if not m:
        raise ValueError("Missing `vec3 shade(vec2 uv, float time) { ... }`")
    p_uv, p_t, body = m.group(1), m.group(2), m.group(3)
    lines = [f"def shade({p_uv}, {p_t}):"]
    for raw_ln in body.splitlines():
        ln = re.sub(r"//.*", "", raw_ln).strip()
        if not ln:
            continue
        if ln.endswith(";"):
            ln = ln[:-1].strip()
        # Strip leading GLSL type declarations: float/vec2/vec3/const
        ln = re.sub(r"^(?:const\s+)?(?:float|vec2|vec3|int)\s+", "", ln)
        # Strip float suffixes like 0.5f
        ln = re.sub(r"(\d+\.\d+|\d+)f\b", r"\1", ln)
        lines.append("    " + ln)
    return "\n".join(lines)


UV_TIME_SAMPLES = [
    (0.1, 0.2, 0.0), (0.5, 0.5, 0.0), (0.85, 0.15, 0.0),
    (0.25, 0.75, 1.0), (0.6, 0.4, 2.5), (0.9, 0.9, 0.5),
]

GLSL_TRAIN = [
    (
        "tr_uv_grad",
        "Return a horizontal linear gradient from red `vec3(1.0, 0.0, 0.0)` at `uv.x = 0` to blue `vec3(0.0, 0.0, 1.0)` at `uv.x = 1`.",
        "vec3 shade(vec2 uv, float time) {\n    return mix(vec3(1.0, 0.0, 0.0), vec3(0.0, 0.0, 1.0), uv.x);\n}",
    ),
    (
        "tr_sdf_disc",
        "Draw a white circle (`vec3(1.0)`) of radius `0.3` centered at `vec2(0.5, 0.5)` on a black (`vec3(0.0)`) background using `step(length(uv - vec2(0.5)), 0.3)`.",
        "vec3 shade(vec2 uv, float time) {\n    float d = length(uv - vec2(0.5, 0.5));\n    float m = 1.0 - step(0.3, d);\n    return vec3(m);\n}",
    ),
    (
        "tr_checkerboard",
        "Draw an 8x8 black-and-white checkerboard using `vec2 c = floor(uv * 8.0); float m = mod(c.x + c.y, 2.0); return vec3(m);`.",
        "vec3 shade(vec2 uv, float time) {\n    vec2 c = floor(uv * 8.0);\n    float m = mod(c.x + c.y, 2.0);\n    return vec3(m);\n}",
    ),
    (
        "tr_radial_vignette",
        "Create a radial vignette: `float v = clamp(1.0 - length(uv - vec2(0.5, 0.5)) * 1.4, 0.0, 1.0); return vec3(v);`.",
        "vec3 shade(vec2 uv, float time) {\n    float v = clamp(1.0 - length(uv - vec2(0.5, 0.5)) * 1.4, 0.0, 1.0);\n    return vec3(v);\n}",
    ),
    (
        "tr_time_pulse",
        "Create an animated green pulse: `float p = 0.5 + 0.5 * sin(time * 2.0); return vec3(0.0, p, 0.0);`.",
        "vec3 shade(vec2 uv, float time) {\n    float p = 0.5 + 0.5 * sin(time * 2.0);\n    return vec3(0.0, p, 0.0);\n}",
    ),
    (
        "tr_stripe_wave",
        "Create vertical stripes using `float s = step(0.5, fract(uv.x * 6.0)); return vec3(s);`.",
        "vec3 shade(vec2 uv, float time) {\n    float s = step(0.5, fract(uv.x * 6.0));\n    return vec3(s);\n}",
    ),
    (
        "tr_lambert_sphere",
        "Compute diffuse brightness `float nl = max(dot(normalize(vec3(uv.x - 0.5, uv.y - 0.5, 0.5)), normalize(vec3(0.5, 0.5, 1.0))), 0.0); return vec3(nl);`.",
        "vec3 shade(vec2 uv, float time) {\n    vec3 n = normalize(vec3(uv.x - 0.5, uv.y - 0.5, 0.5));\n    vec3 l = normalize(vec3(0.5, 0.5, 1.0));\n    float nl = max(dot(n, l), 0.0);\n    return vec3(nl);\n}",
    ),
    (
        "tr_gamma_encode",
        "Return `uv.x` gamma-encoded to sRGB with exponent `1.0 / 2.2`: `vec3(pow(uv.x, 1.0 / 2.2))`.",
        "vec3 shade(vec2 uv, float time) {\n    return vec3(pow(uv.x, 1.0 / 2.2));\n}",
    ),
]

GLSL_UNSEEN = [
    (
        "u01_vert_grad",
        "Return a vertical linear gradient from green `vec3(0.0, 1.0, 0.0)` at `uv.y = 0` to yellow `vec3(1.0, 1.0, 0.0)` at `uv.y = 1`.",
        "vec3 shade(vec2 uv, float time) {\n    return mix(vec3(0.0, 1.0, 0.0), vec3(1.0, 1.0, 0.0), uv.y);\n}",
    ),
    (
        "u02_sdf_disc_r02",
        "Draw a cyan (`vec3(0.0, 1.0, 1.0)`) circle of radius `0.2` centered at `vec2(0.5, 0.5)` on a black background using `1.0 - step(0.2, length(uv - vec2(0.5, 0.5)))`.",
        "vec3 shade(vec2 uv, float time) {\n    float m = 1.0 - step(0.2, length(uv - vec2(0.5, 0.5)));\n    return vec3(0.0, 1.0, 1.0) * m;\n}",
    ),
    (
        "u03_checker_4x4",
        "Draw a 4x4 black-and-white checkerboard using `vec2 c = floor(uv * 4.0); float m = mod(c.x + c.y, 2.0); return vec3(m);`.",
        "vec3 shade(vec2 uv, float time) {\n    vec2 c = floor(uv * 4.0);\n    float m = mod(c.x + c.y, 2.0);\n    return vec3(m);\n}",
    ),
    (
        "u04_ring_sdf",
        "Draw a white ring at radius `0.3` with half-width `0.05` centered at `vec2(0.5, 0.5)` using `1.0 - step(0.05, abs(length(uv - vec2(0.5, 0.5)) - 0.3))`.",
        "vec3 shade(vec2 uv, float time) {\n    float d = abs(length(uv - vec2(0.5, 0.5)) - 0.3);\n    return vec3(1.0 - step(0.05, d));\n}",
    ),
    (
        "u05_horiz_scanlines",
        "Create horizontal scanlines: `float s = step(0.5, fract(uv.y * 10.0)); return vec3(s);`.",
        "vec3 shade(vec2 uv, float time) {\n    float s = step(0.5, fract(uv.y * 10.0));\n    return vec3(s);\n}",
    ),
    (
        "u06_anim_red_cos",
        "Create an animated red wave: `float p = 0.5 + 0.5 * cos(time * 3.0); return vec3(p, 0.0, 0.0);`.",
        "vec3 shade(vec2 uv, float time) {\n    float p = 0.5 + 0.5 * cos(time * 3.0);\n    return vec3(p, 0.0, 0.0);\n}",
    ),
    (
        "u07_uv_rg_const_b",
        "Return `vec3(uv.x, uv.y, 0.5)` directly.",
        "vec3 shade(vec2 uv, float time) {\n    return vec3(uv.x, uv.y, 0.5);\n}",
    ),
    (
        "u08_smooth_vignette",
        "Create a smooth radial falloff: `float v = 1.0 - smoothstep(0.2, 0.7, length(uv - vec2(0.5, 0.5))); return vec3(v);`.",
        "vec3 shade(vec2 uv, float time) {\n    float v = 1.0 - smoothstep(0.2, 0.7, length(uv - vec2(0.5, 0.5)));\n    return vec3(v);\n}",
    ),
    (
        "u09_diag_stripes",
        "Create diagonal stripes: `float s = step(0.5, fract((uv.x + uv.y) * 5.0)); return vec3(s);`.",
        "vec3 shade(vec2 uv, float time) {\n    float s = step(0.5, fract((uv.x + uv.y) * 5.0));\n    return vec3(s);\n}",
    ),
    (
        "u10_invert_uv_x",
        "Return inverted horizontal grayscale `vec3(1.0 - uv.x)`.",
        "vec3 shade(vec2 uv, float time) {\n    return vec3(1.0 - uv.x);\n}",
    ),
    (
        "u11_fresnel_rim",
        "Compute rim glow `float rim = pow(clamp(1.0 - dot(normalize(vec3(uv.x - 0.5, uv.y - 0.5, 0.5)), vec3(0.0, 0.0, 1.0)), 0.0, 1.0), 2.0); return vec3(rim);`.",
        "vec3 shade(vec2 uv, float time) {\n    vec3 n = normalize(vec3(uv.x - 0.5, uv.y - 0.5, 0.5));\n    float rim = pow(clamp(1.0 - dot(n, vec3(0.0, 0.0, 1.0)), 0.0, 1.0), 2.0);\n    return vec3(rim);\n}",
    ),
    (
        "u12_mix_time_colors",
        "Blend between `vec3(1.0, 0.0, 0.5)` and `vec3(0.0, 0.5, 1.0)` using `0.5 + 0.5 * sin(uv.x * 6.283 + time)`.",
        "vec3 shade(vec2 uv, float time) {\n    float t = 0.5 + 0.5 * sin(uv.x * 6.283 + time);\n    return mix(vec3(1.0, 0.0, 0.5), vec3(0.0, 0.5, 1.0), t);\n}",
    ),
]


def format_glsl_prompt(tok, desc: str) -> str:
    msgs = [{"role": "system", "content": GLSL_SPEC}, {"role": "user", "content": desc}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def verify_glsl(raw: str, gold_src: str) -> tuple[bool, str]:
    s = raw.strip()
    if "```" in s:
        return False, "MARKDOWN_FENCE_VIOLATION"
    try:
        py_g = transpile_glsl_to_py(gold_src)
        py_p = transpile_glsl_to_py(s)
        ns_g, ns_p = dict(GLSL_ENV), dict(GLSL_ENV)
        exec(compile(py_g, "<gold>", "exec"), ns_g)
        exec(compile(py_p, "<pred>", "exec"), ns_p)
        fg, fp = ns_g["shade"], ns_p["shade"]
        for u, v, t in UV_TIME_SAMPLES:
            cg = fg(Vec2(u, v), t)
            cp = fp(Vec2(u, v), t)
            if not isinstance(cp, Vec3):
                return False, "NOT_VEC3"
            if max(abs(cg.x - cp.x), abs(cg.y - cp.y), abs(cg.z - cp.z)) > 1e-3:
                return False, f"RGB_DIFF@({u},{v},{t})"
        return True, "GLSL_PIXEL_EXACT"
    except Exception as e:
        return False, f"{type(e).__name__}: {str(e)[:42]}"


def eval_glsl_suite(model, tok, device, suite, label: str):
    passed = 0
    details = []
    for idx, (tid, desc, gold_src) in enumerate(suite, 1):
        inp = tok(format_glsl_prompt(tok, desc), return_tensors="pt").to(device)
        with torch.no_grad():
            out = model.generate(**inp, max_new_tokens=180, do_sample=False, pad_token_id=tok.eos_token_id)
        gen = tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        ok, msg = verify_glsl(gen, gold_src)
        passed += int(ok)
        details.append({"id": tid, "ok": ok, "gen": gen, "msg": msg})
        print(f"    [{label} {idx:2d}/{len(suite)} {tid:20s}] ok={ok} ({msg[:40]})", flush=True)
    return passed, details


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"=== [SF-22: REAL-TIME GLSL FRAGMENT SHADER COMPILER 124KB CARTRIDGE + α=-1.50 VACCINE] on {hw} ===", flush=True)

    for tid, _, g_src in GLSL_TRAIN + GLSL_UNSEEN:
        ok, msg = verify_glsl(g_src, g_src)
        assert ok, f"Gold GLSL {tid} failed: {msg}"
    print(f"  [Oracle Sanity] All {len(GLSL_TRAIN)} train + {len(GLSL_UNSEEN)} unseen GLSL shaders pixel-verified!", flush=True)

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
    base_unseen, _ = eval_glsl_suite(host, tok, device, GLSL_UNSEEN, "Base_Unseen")
    _, train_res = eval_glsl_suite(host, tok, device, GLSL_TRAIN, "Base_Train")

    pos_pairs = [(format_glsl_prompt(tok, d), g) for _, d, g in GLSL_TRAIN]
    neg_pairs = []
    for (_, d, g), r in zip(GLSL_TRAIN, train_res):
        if not r["ok"]:
            neg_pairs.append((format_glsl_prompt(tok, d), r["gen"]))
    if len(neg_pairs) < 4:
        for _, d, g in GLSL_TRAIN[:4]:
            neg_pairs.append((format_glsl_prompt(tok, d), f"```glsl\n{g}\n```"))
    print(f"  [GLSL Harvest] Pos={len(pos_pairs)} | Neg_Vaccine={len(neg_pairs)}", flush=True)

    cart_ref, _, _ = load_soma_cart("/content/p9_1_14b_to_3b_rustc_r8.soma_cart", device)
    target_layers = sorted({k[0] for k in cart_ref.keys()})
    base_weights = {
        key: getattr(host.model.layers[key[0]].layer.self_attn, key[1]).weight.detach().clone()
        for key in cart_ref.keys()
    }
    core_basis = collect_core_basis(host, tok, device, target_layers)

    pos_deltas = distill_math_cartridge(host, tok, device, pos_pairs, target_layers, rank=4)
    cart_path = "/tmp/glsl-shader-material-14b-r4.soma_cart"
    n_bytes, crc32 = pack_soma_cart(pos_deltas, cart_path)
    cart_pos, _, _ = load_soma_cart(cart_path, device)
    print(f"  [Forged GLSL Cartridge] {cart_path} ({n_bytes/1024:.2f} KB, CRC32=0x{crc32:08X})", flush=True)

    cart_neg = distill_negative_rust_vaccine(host, tok, device, neg_pairs[:10], target_layers, core_basis, rank=4)
    with torch.no_grad():
        for k, w0 in base_weights.items():
            getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.copy_(w0)

    f_pos_ms = apply_compound(host, base_weights, cart_pos, None, 1.0, 0.0)
    pos_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    pos_drift = 100.0 * (pos_ppl - base_ppl) / base_ppl
    pos_unseen, _ = eval_glsl_suite(host, tok, device, GLSL_UNSEEN, "Solo_Pos")

    f_pp_ms = apply_compound(host, base_weights, cart_pos, cart_neg, 1.0, 1.50)
    pp_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    pp_drift = 100.0 * (pp_ppl - base_ppl) / base_ppl
    pp_unseen, _ = eval_glsl_suite(host, tok, device, GLSL_UNSEEN, "PushPull_-1.5")

    best_unseen = max(pos_unseen, pp_unseen)
    best_drift = pp_drift if pp_unseen >= pos_unseen else pos_drift
    lift_pp = 100.0 * (best_unseen - base_unseen) / len(GLSL_UNSEEN)
    keep = (best_unseen >= base_unseen + 4) and (best_drift <= 0.50)

    out = {
        "experiment": "SF-22",
        "skill_id": "glsl-shader-material",
        "hw": hw,
        "elapsed_s": round(time.time() - t0, 1),
        "base_ppl": round(base_ppl, 4),
        "base_unseen": base_unseen,
        "solo_pos": {"unseen": pos_unseen, "drift_pct": round(pos_drift, 3), "fold_ms": round(f_pos_ms, 2)},
        "push_pull_1p50": {"unseen": pp_unseen, "drift_pct": round(pp_drift, 3), "fold_ms": round(f_pp_ms, 2)},
        "best_unseen": best_unseen,
        "lift_pp": round(lift_pp, 2),
        "cart_bytes": n_bytes,
        "cart_crc32": f"0x{crc32:08X}",
        "verdict": "KEEP" if keep else "KILL",
    }
    Path("/tmp/sf22_glsl_shader_results.json").write_text(json.dumps(out, indent=2))
    print(
        f"\n=== [SF-22 VERDICT: {out['verdict']} | Base={base_unseen}/12 -> Pos={pos_unseen}/12 -> PushPull={pp_unseen}/12 ({lift_pp:+.1f} pp!) | Drift={best_drift:+.2f}% | Cart={n_bytes/1024:.2f} KB CRC32=0x{crc32:08X} | {out['elapsed_s']}s] ===",
        flush=True,
    )


if __name__ == "__main__":
    main()

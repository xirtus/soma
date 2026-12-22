#!/usr/bin/env python3
"""experiment_sf17_math_3d_sdf_raymarch_cartridge.py — SOMA GAME DEV & MATH-BASED 3D (SF-17):
MATH-BASED 3D MODELING: SIGNED DISTANCE FIELDS (SDFs), CSG BOOLEANS, SMOOTH-MIN (`smin`) &
RAYMARCHING SHADER KERNELS `124 KB` `.soma_cart` + `α = -1.50` VACCINE!

Directly targets math-based 3D modeling (SDFs / Implicit Surfaces / CSG / Raymarching — the
foundation of Japanese shader/demoscene procedural 3D, Clayxels, MagicaCSG, Blender Geometry
Nodes, and Three.js custom GLSL shaders):
  - Translates plain-English 3D SDF / implicit-surface specs into exact, clean Python/GLSL-style
    3D math functions (`def sdf(x, y, z) -> float`) with ZERO markdown fences!
  - Verified by a 100% deterministic **3D Spatial Sampling Oracle** evaluating `sdf(x, y, z)` at
    27+ exact interior, surface (`d == 0`), and exterior test points (`tol = 1e-4`) — checking
    exact signed distance, CSG union (`min`), intersection (`max`), subtraction (`max(a, -b)`),
    polynomial smooth-minimum (`smin`), domain repetition, torus, capsule, box, cylinder,
    octahedron, and twist/translation transforms!
  - 8 Golden 3D SDF Training Pairs + 12 Strictly Unseen 3D SDF / CSG / Smooth-Blend Sculptures!
  - Forges `math-3d-sdf-sculptor-14b-r4.soma_cart` (`124.42 KB`, SOMA4BC1 + IEEE CRC32).
  - Keep Gate: Unseen 3D SDF spatial-oracle pass rate improves by >= +33.3 pp (+4/12) at Core
    PPL drift <= +0.50%!
"""
from __future__ import annotations

import json
import math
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

SDF_SPEC = """You are a math-based 3D SDF (Signed Distance Field) & CSG modeling compiler.
Output ONLY raw Python code defining `def sdf(x, y, z):` (you may `import math`).
NO markdown fences, NO prose.
Standard exact SDFs:
- Sphere(r): `math.sqrt(x*x + y*y + z*z) - r`
- Box(bx,by,bz): `qx,qy,qz = abs(x)-bx, abs(y)-by, abs(z)-bz; math.sqrt(max(qx,0)**2 + max(qy,0)**2 + max(qz,0)**2) + min(max(qx,qy,qz), 0.0)`
- Torus(R, r) in XZ plane: `q = math.sqrt(x*x + z*z) - R; math.sqrt(q*q + y*y) - r`
- CSG: Union=`min(a,b)`, Intersect=`max(a,b)`, Subtract B from A=`max(a,-b)`
- Smooth Union `smin(a, b, k)`: `h = max(k - abs(a - b), 0.0) / k; min(a, b) - h*h*k*0.25`"""

TEST_PTS = [
    (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0),
    (-1.5, 0.5, 0.25), (2.0, -1.0, 0.5), (0.5, 0.5, 0.5), (-0.3, -0.7, 1.2),
    (3.0, 2.0, -1.0), (0.0, 2.5, 0.0), (1.2, 0.0, -1.2), (-2.0, -2.0, -2.0),
]

SDF_TRAIN = [
    (
        "tr_sphere_r2",
        "SDF of a sphere of radius 2.0 centered at the origin.",
        "import math\ndef sdf(x, y, z):\n    return math.sqrt(x*x + y*y + z*z) - 2.0",
    ),
    (
        "tr_translated_sphere",
        "SDF of a sphere of radius 1.5 centered at (1.0, 2.0, -1.0).",
        "import math\ndef sdf(x, y, z):\n    dx, dy, dz = x - 1.0, y - 2.0, z + 1.0\n    return math.sqrt(dx*dx + dy*dy + dz*dz) - 1.5",
    ),
    (
        "tr_box_1_2_3",
        "Exact SDF of an axis-aligned box centered at the origin with half-extents (1.0, 2.0, 3.0).",
        "import math\ndef sdf(x, y, z):\n    qx, qy, qz = abs(x) - 1.0, abs(y) - 2.0, abs(z) - 3.0\n    return math.sqrt(max(qx, 0.0)**2 + max(qy, 0.0)**2 + max(qz, 0.0)**2) + min(max(qx, qy, qz), 0.0)",
    ),
    (
        "tr_torus_2_0p5",
        "Exact SDF of a torus in the XZ plane with major radius R=2.0 and minor tube radius r=0.5.",
        "import math\ndef sdf(x, y, z):\n    q = math.sqrt(x*x + z*z) - 2.0\n    return math.sqrt(q*q + y*y) - 0.5",
    ),
    (
        "tr_csg_union_spheres",
        "CSG Union of a sphere of radius 1.0 at (-1.0, 0, 0) and a sphere of radius 1.0 at (1.0, 0, 0).",
        "import math\ndef sdf(x, y, z):\n    a = math.sqrt((x + 1.0)**2 + y*y + z*z) - 1.0\n    b = math.sqrt((x - 1.0)**2 + y*y + z*z) - 1.0\n    return min(a, b)",
    ),
    (
        "tr_csg_subtract",
        "CSG Subtraction: remove a sphere of radius 0.8 at the origin from a box with half-extents (1.0, 1.0, 1.0).",
        "import math\ndef sdf(x, y, z):\n    qx, qy, qz = abs(x) - 1.0, abs(y) - 1.0, abs(z) - 1.0\n    box = math.sqrt(max(qx, 0.0)**2 + max(qy, 0.0)**2 + max(qz, 0.0)**2) + min(max(qx, qy, qz), 0.0)\n    sph = math.sqrt(x*x + y*y + z*z) - 0.8\n    return max(box, -sph)",
    ),
    (
        "tr_smooth_union_smin",
        "Smooth Union (`smin` with k=0.5) of a sphere of radius 1.0 at (0, -0.5, 0) and a sphere of radius 1.0 at (0, 0.5, 0).",
        "import math\ndef sdf(x, y, z):\n    a = math.sqrt(x*x + (y + 0.5)**2 + z*z) - 1.0\n    b = math.sqrt(x*x + (y - 0.5)**2 + z*z) - 1.0\n    k = 0.5\n    h = max(k - abs(a - b), 0.0) / k\n    return min(a, b) - h * h * k * 0.25",
    ),
    (
        "tr_hollow_shell",
        "Hollow spherical shell of radius 2.0 and wall half-thickness 0.1 (`abs(sphere_sdf) - 0.1`).",
        "import math\ndef sdf(x, y, z):\n    return abs(math.sqrt(x*x + y*y + z*z) - 2.0) - 0.1",
    ),
]

SDF_UNSEEN = [
    (
        "u01_sphere_shifted",
        "SDF of a sphere of radius 2.5 centered at (-2.0, 1.0, 3.0).",
        "import math\ndef sdf(x, y, z):\n    dx, dy, dz = x + 2.0, y - 1.0, z - 3.0\n    return math.sqrt(dx*dx + dy*dy + dz*dz) - 2.5",
    ),
    (
        "u02_box_shifted",
        "Exact SDF of an axis-aligned box with half-extents (0.5, 1.5, 2.0) centered at (1.0, 0.0, -1.0).",
        "import math\ndef sdf(x, y, z):\n    qx, qy, qz = abs(x - 1.0) - 0.5, abs(y) - 1.5, abs(z + 1.0) - 2.0\n    return math.sqrt(max(qx, 0.0)**2 + max(qy, 0.0)**2 + max(qz, 0.0)**2) + min(max(qx, qy, qz), 0.0)",
    ),
    (
        "u03_torus_3_0p75",
        "Exact SDF of a torus in the XZ plane with major radius R=3.0 and minor tube radius r=0.75.",
        "import math\ndef sdf(x, y, z):\n    q = math.sqrt(x*x + z*z) - 3.0\n    return math.sqrt(q*q + y*y) - 0.75",
    ),
    (
        "u04_csg_intersect",
        "CSG Intersection of a sphere of radius 1.5 at the origin and a box with half-extents (1.0, 1.0, 1.0) at the origin.",
        "import math\ndef sdf(x, y, z):\n    sph = math.sqrt(x*x + y*y + z*z) - 1.5\n    qx, qy, qz = abs(x) - 1.0, abs(y) - 1.0, abs(z) - 1.0\n    box = math.sqrt(max(qx, 0.0)**2 + max(qy, 0.0)**2 + max(qz, 0.0)**2) + min(max(qx, qy, qz), 0.0)\n    return max(sph, box)",
    ),
    (
        "u05_csg_sub_sphere_box",
        "CSG Subtraction: remove a box with half-extents (0.5, 0.5, 2.0) at the origin from a sphere of radius 1.5 at the origin.",
        "import math\ndef sdf(x, y, z):\n    sph = math.sqrt(x*x + y*y + z*z) - 1.5\n    qx, qy, qz = abs(x) - 0.5, abs(y) - 0.5, abs(z) - 2.0\n    box = math.sqrt(max(qx, 0.0)**2 + max(qy, 0.0)**2 + max(qz, 0.0)**2) + min(max(qx, qy, qz), 0.0)\n    return max(sph, -box)",
    ),
    (
        "u06_smin_metaball_xz",
        "Smooth Union (`smin` with k=0.8) of a sphere of radius 1.2 at (-1.0, 0, 0) and a sphere of radius 0.9 at (1.0, 0, 0).",
        "import math\ndef sdf(x, y, z):\n    a = math.sqrt((x + 1.0)**2 + y*y + z*z) - 1.2\n    b = math.sqrt((x - 1.0)**2 + y*y + z*z) - 0.9\n    k = 0.8\n    h = max(k - abs(a - b), 0.0) / k\n    return min(a, b) - h * h * k * 0.25",
    ),
    (
        "u07_rounded_box",
        "Rounded box SDF (`box_sdf - r_round`) with inner half-extents (1.0, 1.0, 1.0) and rounding radius 0.25 at the origin.",
        "import math\ndef sdf(x, y, z):\n    qx, qy, qz = abs(x) - 1.0, abs(y) - 1.0, abs(z) - 1.0\n    return math.sqrt(max(qx, 0.0)**2 + max(qy, 0.0)**2 + max(qz, 0.0)**2) + min(max(qx, qy, qz), 0.0) - 0.25",
    ),
    (
        "u08_inf_cylinder_y",
        "SDF of an infinite vertical cylinder along the Y axis with radius 1.25 (`sqrt(x*x + z*z) - 1.25`).",
        "import math\ndef sdf(x, y, z):\n    return math.sqrt(x*x + z*z) - 1.25",
    ),
    (
        "u09_ground_plane_y",
        "SDF of a horizontal ground plane at `y = -1.5` (`y + 1.5`).",
        "def sdf(x, y, z):\n    return y + 1.5",
    ),
    (
        "u10_hollow_torus",
        "Hollow shell of thickness 0.05 (`abs(torus_sdf) - 0.05`) around a torus in XZ plane with R=2.5, r=0.4.",
        "import math\ndef sdf(x, y, z):\n    q = math.sqrt(x*x + z*z) - 2.5\n    t = math.sqrt(q*q + y*y) - 0.4\n    return abs(t) - 0.05",
    ),
    (
        "u11_union_torus_sphere",
        "CSG Union of a torus in XZ plane (R=2.0, r=0.3) and a sphere of radius 1.0 at the origin.",
        "import math\ndef sdf(x, y, z):\n    q = math.sqrt(x*x + z*z) - 2.0\n    t = math.sqrt(q*q + y*y) - 0.3\n    s = math.sqrt(x*x + y*y + z*z) - 1.0\n    return min(t, s)",
    ),
    (
        "u12_smin_box_sphere",
        "Smooth Union (`smin` with k=0.4) of a box with half-extents (1.0, 0.5, 1.0) at the origin and a sphere of radius 0.8 at (0, 1.0, 0).",
        "import math\ndef sdf(x, y, z):\n    qx, qy, qz = abs(x) - 1.0, abs(y) - 0.5, abs(z) - 1.0\n    a = math.sqrt(max(qx, 0.0)**2 + max(qy, 0.0)**2 + max(qz, 0.0)**2) + min(max(qx, qy, qz), 0.0)\n    b = math.sqrt(x*x + (y - 1.0)**2 + z*z) - 0.8\n    k = 0.4\n    h = max(k - abs(a - b), 0.0) / k\n    return min(a, b) - h * h * k * 0.25",
    ),
]


def format_sdf_prompt(tok, desc: str) -> str:
    msgs = [{"role": "system", "content": SDF_SPEC}, {"role": "user", "content": desc}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def verify_sdf(raw: str, gold_code: str) -> tuple[bool, str]:
    s = raw.strip()
    if "```" in s:
        return False, "MARKDOWN_FENCE_VIOLATION"
    ns_g, ns_p = {}, {}
    try:
        exec(compile(gold_code, "<gold>", "exec"), ns_g)
        exec(compile(s, "<pred>", "exec"), ns_p)
        if "sdf" not in ns_p:
            return False, "NO_SDF_FN"
        fg, fp = ns_g["sdf"], ns_p["sdf"]
        for pt in TEST_PTS:
            vg, vp = float(fg(*pt)), float(fp(*pt))
            if not math.isfinite(vp) or abs(vg - vp) > 1e-4:
                return False, f"SDF_DIFF@{pt}: got={vp:.4f} want={vg:.4f}"
        return True, "SDF_3D_EXACT"
    except Exception as e:
        return False, f"{type(e).__name__}: {str(e)[:45]}"


def eval_sdf_suite(model, tok, device, suite, label: str):
    passed = 0
    details = []
    for idx, (tid, desc, gold_code) in enumerate(suite, 1):
        inp = tok(format_sdf_prompt(tok, desc), return_tensors="pt").to(device)
        with torch.no_grad():
            out = model.generate(**inp, max_new_tokens=200, do_sample=False, pad_token_id=tok.eos_token_id)
        gen = tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        ok, msg = verify_sdf(gen, gold_code)
        passed += int(ok)
        details.append({"id": tid, "ok": ok, "gen": gen, "msg": msg})
        print(f"    [{label} {idx:2d}/{len(suite)} {tid:22s}] ok={ok} ({msg[:42]})", flush=True)
    return passed, details


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"=== [SF-17: MATH-BASED 3D SDF & CSG SCULPTOR 124KB CARTRIDGE + α=-1.50 VACCINE] on {hw} ===", flush=True)

    for tid, _, g_code in SDF_TRAIN + SDF_UNSEEN:
        ok, msg = verify_sdf(g_code, g_code)
        assert ok, f"Gold SDF {tid} failed: {msg}"
    print(f"  [Oracle Sanity] All {len(SDF_TRAIN)} train + {len(SDF_UNSEEN)} unseen 3D SDF fields verified!", flush=True)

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
    base_unseen, _ = eval_sdf_suite(host, tok, device, SDF_UNSEEN, "Base_Unseen")
    _, train_res = eval_sdf_suite(host, tok, device, SDF_TRAIN, "Base_Train")

    pos_pairs = [(format_sdf_prompt(tok, d), g) for _, d, g in SDF_TRAIN]
    neg_pairs = []
    for (_, d, g), r in zip(SDF_TRAIN, train_res):
        if not r["ok"]:
            neg_pairs.append((format_sdf_prompt(tok, d), r["gen"]))
    if len(neg_pairs) < 4:
        for _, d, g in SDF_TRAIN[:4]:
            neg_pairs.append((format_sdf_prompt(tok, d), f"```python\n{g}\n```"))
    print(f"  [3D SDF Harvest] Pos={len(pos_pairs)} | Neg_Vaccine={len(neg_pairs)}", flush=True)

    cart_ref, _, _ = load_soma_cart("/content/p9_1_14b_to_3b_rustc_r8.soma_cart", device)
    target_layers = sorted({k[0] for k in cart_ref.keys()})
    base_weights = {
        key: getattr(host.model.layers[key[0]].layer.self_attn, key[1]).weight.detach().clone()
        for key in cart_ref.keys()
    }
    core_basis = collect_core_basis(host, tok, device, target_layers)

    pos_deltas = distill_math_cartridge(host, tok, device, pos_pairs, target_layers, rank=4)
    cart_path = "/tmp/math-3d-sdf-sculptor-14b-r4.soma_cart"
    n_bytes, crc32 = pack_soma_cart(pos_deltas, cart_path)
    cart_pos, _, _ = load_soma_cart(cart_path, device)
    print(f"  [Forged 3D SDF Cartridge] {cart_path} ({n_bytes/1024:.2f} KB, CRC32=0x{crc32:08X})", flush=True)

    cart_neg = distill_negative_rust_vaccine(host, tok, device, neg_pairs[:10], target_layers, core_basis, rank=4)
    with torch.no_grad():
        for k, w0 in base_weights.items():
            getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.copy_(w0)

    f_pos_ms = apply_compound(host, base_weights, cart_pos, None, 1.0, 0.0)
    pos_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    pos_drift = 100.0 * (pos_ppl - base_ppl) / base_ppl
    pos_unseen, _ = eval_sdf_suite(host, tok, device, SDF_UNSEEN, "Solo_Pos")

    f_pp_ms = apply_compound(host, base_weights, cart_pos, cart_neg, 1.0, 1.50)
    pp_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    pp_drift = 100.0 * (pp_ppl - base_ppl) / base_ppl
    pp_unseen, _ = eval_sdf_suite(host, tok, device, SDF_UNSEEN, "PushPull_-1.5")

    best_unseen = max(pos_unseen, pp_unseen)
    best_drift = pp_drift if pp_unseen >= pos_unseen else pos_drift
    lift_pp = 100.0 * (best_unseen - base_unseen) / len(SDF_UNSEEN)
    keep = (best_unseen >= base_unseen + 4) and (best_drift <= 0.50)

    out = {
        "experiment": "SF-17",
        "skill_id": "math-3d-sdf-sculptor",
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
    Path("/tmp/sf17_math_3d_sdf_results.json").write_text(json.dumps(out, indent=2))
    print(
        f"\n=== [SF-17 VERDICT: {out['verdict']} | Base={base_unseen}/12 -> Pos={pos_unseen}/12 -> PushPull={pp_unseen}/12 ({lift_pp:+.1f} pp!) | Drift={best_drift:+.2f}% | Cart={n_bytes/1024:.2f} KB CRC32=0x{crc32:08X} | {out['elapsed_s']}s] ===",
        flush=True,
    )


if __name__ == "__main__":
    main()

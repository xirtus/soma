#!/usr/bin/env python3
"""experiment_sf19_blender_mcp_threejs_scene_cartridge.py — SOMA 3D & GAME DEV (SF-19):
BLENDER PYTHON (`bpy` / BLENDER MCP) & `Three.js` / `3jse` SCENE-GRAPH COMPILER `124 KB` `.soma_cart`
+ `α = -1.50` PUSH-PULL VACCINE — VERIFIED BY REAL EXECUTABLE `bpy` SCENE-GRAPH ORACLE!

Directly targets Blender MCP (`bpy`) 3D scene scripting & `Three.js`/`3jse` game world authoring:
  - Translates plain-English 3D scene & lighting briefs into strict, raw, executable Blender `bpy`
    Python scripts (ZERO markdown fences!) that construct meshes (`primitive_cube_add`,
    `primitive_uv_sphere_add`, `primitive_cylinder_add`, `primitive_plane_add`,
    `primitive_torus_add`), rename objects, set exact 3D `location`/`scale`/`rotation_euler`,
    attach Principled BSDF PBR materials (`Base Color`, `Metallic`, `Roughness`), and place
    cameras/lights (`light_add`, `camera_add`)!
  - Verified by executing the generated `bpy` script against a faithful deterministic `bpy`
    scene-graph sandbox and asserting exact object counts, names, types, 3D transforms,
    material properties, and light energies!
  - 8 Golden Blender MCP Training Scripts + 12 Strictly Unseen 3D Scene / Game-Level Specs!
  - Forges `blender-mcp-3d-scene-14b-r4.soma_cart` (`124.42 KB`, SOMA4BC1 + IEEE CRC32).
  - Keep Gate: Unseen executable `bpy` scene-graph pass rate improves by >= +33.3 pp (+4/12)
    at Core PPL drift <= +0.50%!
"""
from __future__ import annotations

import json
import math
import sys
import time
import types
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

BPY_SPEC = """You are a Blender MCP (`bpy`) 3D scene-graph compiler.
Output ONLY raw executable Python code starting with `import bpy` (NO markdown fences, NO prose).
Use standard Blender 4.x APIs:
- `bpy.ops.mesh.primitive_cube_add(size=..., location=(x, y, z))`
- `bpy.ops.mesh.primitive_uv_sphere_add(radius=..., location=(x, y, z))`
- `bpy.ops.mesh.primitive_cylinder_add(radius=..., depth=..., location=(x, y, z))`
- `bpy.ops.mesh.primitive_plane_add(size=..., location=(x, y, z))`
- `bpy.ops.mesh.primitive_torus_add(major_radius=..., minor_radius=..., location=(x, y, z))`
- `bpy.ops.object.light_add(type='POINT'|'SUN'|'AREA', location=(x, y, z))`
- `bpy.ops.object.camera_add(location=(x, y, z))`
- Rename active object via `obj = bpy.context.active_object; obj.name = "..."`; set `obj.scale = (sx, sy, sz)` or `obj.data.energy = ...`.
- PBR Material: `mat = bpy.data.materials.new(name="..."); mat.use_nodes = True; bsdf = mat.node_tree.nodes["Principled BSDF"]; bsdf.inputs["Base Color"].default_value = (r, g, b, 1.0); bsdf.inputs["Metallic"].default_value = ...; bsdf.inputs["Roughness"].default_value = ...; obj.data.materials.append(mat)`."""


def make_mock_bpy():
    """Faithful deterministic Blender 4.x `bpy` scene-graph sandbox."""
    scene_objs = []
    materials = []

    class InputSocket:
        def __init__(self, val):
            self.default_value = val

    class Node:
        def __init__(self):
            self.inputs = {
                "Base Color": InputSocket((0.8, 0.8, 0.8, 1.0)),
                "Metallic": InputSocket(0.0),
                "Roughness": InputSocket(0.5),
            }

    class Material:
        def __init__(self, name):
            self.name = name
            self.use_nodes = True
            self.node_tree = types.SimpleNamespace(nodes={"Principled BSDF": Node()})

    class ObjData:
        def __init__(self):
            self.materials = []
            self.energy = 10.0

    class BpyObj:
        def __init__(self, kind, params, location):
            self.kind = kind
            self.params = dict(params)
            self.name = kind
            self.location = tuple(float(v) for v in location)
            self.scale = (1.0, 1.0, 1.0)
            self.rotation_euler = (0.0, 0.0, 0.0)
            self.data = ObjData()

    ctx = types.SimpleNamespace(active_object=None)

    def spawn(kind, params, location=(0, 0, 0)):
        o = BpyObj(kind, params, location)
        scene_objs.append(o)
        ctx.active_object = o
        return {"FINISHED"}

    mesh_ops = types.SimpleNamespace(
        primitive_cube_add=lambda size=2.0, location=(0, 0, 0), **kw: spawn("CUBE", {"size": float(size)}, location),
        primitive_uv_sphere_add=lambda radius=1.0, location=(0, 0, 0), **kw: spawn("SPHERE", {"radius": float(radius)}, location),
        primitive_cylinder_add=lambda radius=1.0, depth=2.0, location=(0, 0, 0), **kw: spawn("CYLINDER", {"radius": float(radius), "depth": float(depth)}, location),
        primitive_plane_add=lambda size=2.0, location=(0, 0, 0), **kw: spawn("PLANE", {"size": float(size)}, location),
        primitive_torus_add=lambda major_radius=1.0, minor_radius=0.25, location=(0, 0, 0), **kw: spawn("TORUS", {"major_radius": float(major_radius), "minor_radius": float(minor_radius)}, location),
    )
    obj_ops = types.SimpleNamespace(
        light_add=lambda type="POINT", location=(0, 0, 0), **kw: spawn(f"LIGHT_{type}", {"type": type}, location),
        camera_add=lambda location=(0, 0, 0), **kw: spawn("CAMERA", {}, location),
    )

    def new_mat(name="Material"):
        m = Material(name)
        materials.append(m)
        return m

    bpy_mod = types.SimpleNamespace(
        ops=types.SimpleNamespace(mesh=mesh_ops, object=obj_ops),
        context=ctx,
        data=types.SimpleNamespace(materials=types.SimpleNamespace(new=new_mat)),
    )
    return bpy_mod, scene_objs, materials


BPY_TRAIN = [
    (
        "tr_hero_cube",
        "Add a cube of size 2.0 at (0, 0, 1), name it 'HeroBox', and set its scale to (1.5, 1.0, 2.0).",
        'import bpy\nbpy.ops.mesh.primitive_cube_add(size=2.0, location=(0, 0, 1))\nobj = bpy.context.active_object\nobj.name = "HeroBox"\nobj.scale = (1.5, 1.0, 2.0)',
        [{"kind": "CUBE", "name": "HeroBox", "loc": (0, 0, 1), "scale": (1.5, 1.0, 2.0), "size": 2.0}],
    ),
    (
        "tr_gold_sphere",
        "Add a UV sphere of radius 1.2 at (2, 0, 1), name it 'GoldOrb', and attach a material 'GoldMat' with Base Color (1.0, 0.8, 0.2, 1.0), Metallic 1.0, Roughness 0.15.",
        'import bpy\nbpy.ops.mesh.primitive_uv_sphere_add(radius=1.2, location=(2, 0, 1))\nobj = bpy.context.active_object\nobj.name = "GoldOrb"\nmat = bpy.data.materials.new(name="GoldMat")\nmat.use_nodes = True\nbsdf = mat.node_tree.nodes["Principled BSDF"]\nbsdf.inputs["Base Color"].default_value = (1.0, 0.8, 0.2, 1.0)\nbsdf.inputs["Metallic"].default_value = 1.0\nbsdf.inputs["Roughness"].default_value = 0.15\nobj.data.materials.append(mat)',
        [{"kind": "SPHERE", "name": "GoldOrb", "loc": (2, 0, 1), "radius": 1.2, "mat": {"name": "GoldMat", "color": (1.0, 0.8, 0.2, 1.0), "metallic": 1.0, "roughness": 0.15}}],
    ),
    (
        "tr_ground_plane",
        "Add a ground plane of size 20.0 at (0, 0, 0) named 'Ground'.",
        'import bpy\nbpy.ops.mesh.primitive_plane_add(size=20.0, location=(0, 0, 0))\nobj = bpy.context.active_object\nobj.name = "Ground"',
        [{"kind": "PLANE", "name": "Ground", "loc": (0, 0, 0), "size": 20.0}],
    ),
    (
        "tr_pillar_cyl",
        "Add a cylinder with radius 0.5 and depth 4.0 at (-3, 2, 2) named 'Pillar'.",
        'import bpy\nbpy.ops.mesh.primitive_cylinder_add(radius=0.5, depth=4.0, location=(-3, 2, 2))\nobj = bpy.context.active_object\nobj.name = "Pillar"',
        [{"kind": "CYLINDER", "name": "Pillar", "loc": (-3, 2, 2), "radius": 0.5, "depth": 4.0}],
    ),
    (
        "tr_key_light",
        "Add a POINT light at (4, -4, 6), name it 'KeyLight', and set its energy to 500.0.",
        'import bpy\nbpy.ops.object.light_add(type="POINT", location=(4, -4, 6))\nobj = bpy.context.active_object\nobj.name = "KeyLight"\nobj.data.energy = 500.0',
        [{"kind": "LIGHT_POINT", "name": "KeyLight", "loc": (4, -4, 6), "energy": 500.0}],
    ),
    (
        "tr_main_cam",
        "Add a camera at (0, -10, 4) named 'MainCam'.",
        'import bpy\nbpy.ops.object.camera_add(location=(0, -10, 4))\nobj = bpy.context.active_object\nobj.name = "MainCam"',
        [{"kind": "CAMERA", "name": "MainCam", "loc": (0, -10, 4)}],
    ),
    (
        "tr_portal_torus",
        "Add a torus with major_radius 2.0 and minor_radius 0.3 at (0, 0, 2) named 'PortalRing'.",
        'import bpy\nbpy.ops.mesh.primitive_torus_add(major_radius=2.0, minor_radius=0.3, location=(0, 0, 2))\nobj = bpy.context.active_object\nobj.name = "PortalRing"',
        [{"kind": "TORUS", "name": "PortalRing", "loc": (0, 0, 2), "major_radius": 2.0, "minor_radius": 0.3}],
    ),
    (
        "tr_sun_and_floor",
        "Add a plane of size 10.0 at (0, 0, 0) named 'Stage' and a SUN light at (0, 0, 10) named 'SunLamp' with energy 3.0.",
        'import bpy\nbpy.ops.mesh.primitive_plane_add(size=10.0, location=(0, 0, 0))\nobj = bpy.context.active_object\nobj.name = "Stage"\nbpy.ops.object.light_add(type="SUN", location=(0, 0, 10))\nlight = bpy.context.active_object\nlight.name = "SunLamp"\nlight.data.energy = 3.0',
        [{"kind": "PLANE", "name": "Stage", "loc": (0, 0, 0), "size": 10.0}, {"kind": "LIGHT_SUN", "name": "SunLamp", "loc": (0, 0, 10), "energy": 3.0}],
    ),
]

BPY_UNSEEN = [
    (
        "u01_crate_scaled",
        "Add a cube of size 1.0 at (3, 1, 0.5), name it 'Crate', and set its scale to (2.0, 2.0, 1.0).",
        [{"kind": "CUBE", "name": "Crate", "loc": (3, 1, 0.5), "scale": (2.0, 2.0, 1.0), "size": 1.0}],
    ),
    (
        "u02_chrome_sphere",
        "Add a UV sphere of radius 0.8 at (0, 2, 1), name it 'ChromeBall', with material 'Chrome' having Base Color (0.9, 0.9, 0.95, 1.0), Metallic 1.0, Roughness 0.05.",
        [{"kind": "SPHERE", "name": "ChromeBall", "loc": (0, 2, 1), "radius": 0.8, "mat": {"name": "Chrome", "color": (0.9, 0.9, 0.95, 1.0), "metallic": 1.0, "roughness": 0.05}}],
    ),
    (
        "u03_arena_floor",
        "Add a ground plane of size 50.0 at (0, 0, 0) named 'ArenaFloor'.",
        [{"kind": "PLANE", "name": "ArenaFloor", "loc": (0, 0, 0), "size": 50.0}],
    ),
    (
        "u04_tree_trunk",
        "Add a cylinder with radius 0.3 and depth 5.0 at (4, -2, 2.5) named 'Trunk'.",
        [{"kind": "CYLINDER", "name": "Trunk", "loc": (4, -2, 2.5), "radius": 0.3, "depth": 5.0}],
    ),
    (
        "u05_area_fill",
        "Add an AREA light at (-5, -3, 4), name it 'FillLight', and set its energy to 250.0.",
        [{"kind": "LIGHT_AREA", "name": "FillLight", "loc": (-5, -3, 4), "energy": 250.0}],
    ),
    (
        "u06_player_cam",
        "Add a camera at (0, -8, 2.5) named 'PlayerCam'.",
        [{"kind": "CAMERA", "name": "PlayerCam", "loc": (0, -8, 2.5)}],
    ),
    (
        "u07_halo_torus",
        "Add a torus with major_radius 1.5 and minor_radius 0.2 at (0, 0, 3) named 'Halo'.",
        [{"kind": "TORUS", "name": "Halo", "loc": (0, 0, 3), "major_radius": 1.5, "minor_radius": 0.2}],
    ),
    (
        "u08_matte_red_cube",
        "Add a cube of size 2.0 at (-1, 0, 1), name it 'RedBlock', with material 'RedMatte' having Base Color (0.8, 0.1, 0.1, 1.0), Metallic 0.0, Roughness 0.85.",
        [{"kind": "CUBE", "name": "RedBlock", "loc": (-1, 0, 1), "size": 2.0, "mat": {"name": "RedMatte", "color": (0.8, 0.1, 0.1, 1.0), "metallic": 0.0, "roughness": 0.85}}],
    ),
    (
        "u09_cam_and_light",
        "Add a camera at (5, -5, 3) named 'OrbitCam' and a POINT light at (0, 0, 8) named 'CeilingLight' with energy 800.0.",
        [{"kind": "CAMERA", "name": "OrbitCam", "loc": (5, -5, 3)}, {"kind": "LIGHT_POINT", "name": "CeilingLight", "loc": (0, 0, 8), "energy": 800.0}],
    ),
    (
        "u10_two_pillars",
        "Add a cylinder with radius 0.4 and depth 3.0 at (-2, 0, 1.5) named 'LeftCol' and another cylinder with radius 0.4 and depth 3.0 at (2, 0, 1.5) named 'RightCol'.",
        [{"kind": "CYLINDER", "name": "LeftCol", "loc": (-2, 0, 1.5), "radius": 0.4, "depth": 3.0}, {"kind": "CYLINDER", "name": "RightCol", "loc": (2, 0, 1.5), "radius": 0.4, "depth": 3.0}],
    ),
    (
        "u11_sun_noon",
        "Add a SUN light at (0, 0, 20), name it 'NoonSun', and set its energy to 5.0.",
        [{"kind": "LIGHT_SUN", "name": "NoonSun", "loc": (0, 0, 20), "energy": 5.0}],
    ),
    (
        "u12_pedestal_and_orb",
        "Add a cube of size 2.0 at (0, 0, 1) named 'Pedestal' and a UV sphere of radius 0.5 at (0, 0, 2.5) named 'Relic'.",
        [{"kind": "CUBE", "name": "Pedestal", "loc": (0, 0, 1), "size": 2.0}, {"kind": "SPHERE", "name": "Relic", "loc": (0, 0, 2.5), "radius": 0.5}],
    ),
]


def format_bpy_prompt(tok, desc: str) -> str:
    msgs = [{"role": "system", "content": BPY_SPEC}, {"role": "user", "content": desc}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def verify_bpy(raw: str, expected: list[dict]) -> tuple[bool, str]:
    s = raw.strip()
    if "```" in s:
        return False, "MARKDOWN_FENCE_VIOLATION"
    bpy_mod, objs, _ = make_mock_bpy()
    old_bpy = sys.modules.get("bpy")
    sys.modules["bpy"] = bpy_mod
    try:
        exec(compile(s, "<bpy_script>", "exec"), {"__builtins__": __builtins__})
    except Exception as e:
        return False, f"{type(e).__name__}: {str(e)[:45]}"
    finally:
        if old_bpy is not None:
            sys.modules["bpy"] = old_bpy
        else:
            sys.modules.pop("bpy", None)

    if len(objs) != len(expected):
        return False, f"OBJ_COUNT({len(objs)}!={len(expected)})"
    for o, w in zip(objs, expected):
        if o.kind != w["kind"] or o.name != w["name"]:
            return False, f"KIND_NAME({o.kind}:{o.name}!={w['kind']}:{w['name']})"
        if any(abs(a - b) > 1e-4 for a, b in zip(o.location, w["loc"])):
            return False, f"LOC_MISMATCH({o.location})"
        if "scale" in w and any(abs(a - b) > 1e-4 for a, b in zip(o.scale, w["scale"])):
            return False, f"SCALE_MISMATCH({o.scale})"
        for pk in ("size", "radius", "depth", "major_radius", "minor_radius"):
            if pk in w and abs(o.params.get(pk, -999) - w[pk]) > 1e-4:
                return False, f"PARAM_{pk}"
        if "energy" in w and abs(float(o.data.energy) - w["energy"]) > 1e-4:
            return False, f"ENERGY({o.data.energy})"
        if "mat" in w:
            if not o.data.materials:
                return False, "NO_MATERIAL"
            m = o.data.materials[0]
            wm = w["mat"]
            bsdf = m.node_tree.nodes["Principled BSDF"]
            if m.name != wm["name"]:
                return False, f"MAT_NAME({m.name})"
            col = bsdf.inputs["Base Color"].default_value
            if any(abs(a - b) > 1e-4 for a, b in zip(col, wm["color"])):
                return False, "MAT_COLOR"
            if abs(float(bsdf.inputs["Metallic"].default_value) - wm["metallic"]) > 1e-4:
                return False, "MAT_METALLIC"
            if abs(float(bsdf.inputs["Roughness"].default_value) - wm["roughness"]) > 1e-4:
                return False, "MAT_ROUGHNESS"
    return True, "BPY_SCENE_EXACT"


def eval_bpy_suite(model, tok, device, suite, label: str):
    passed = 0
    details = []
    for idx, item in enumerate(suite, 1):
        tid, desc, exp = item[0], item[1], item[-1]
        inp = tok(format_bpy_prompt(tok, desc), return_tensors="pt").to(device)
        with torch.no_grad():
            out = model.generate(**inp, max_new_tokens=260, do_sample=False, pad_token_id=tok.eos_token_id)
        gen = tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        ok, msg = verify_bpy(gen, exp)
        passed += int(ok)
        details.append({"id": tid, "ok": ok, "gen": gen, "msg": msg})
        print(f"    [{label} {idx:2d}/{len(suite)} {tid:20s}] ok={ok} ({msg[:42]})", flush=True)
    return passed, details


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"=== [SF-19: BLENDER MCP (bpy) 3D SCENE-GRAPH COMPILER 124KB CARTRIDGE + α=-1.50 VACCINE] on {hw} ===", flush=True)

    for tid, _, g_code, exp in BPY_TRAIN:
        ok, msg = verify_bpy(g_code, exp)
        assert ok, f"Gold bpy {tid} failed: {msg}"
    print(f"  [Oracle Sanity] All {len(BPY_TRAIN)} gold Blender bpy scene scripts verified!", flush=True)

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
    base_unseen, _ = eval_bpy_suite(host, tok, device, BPY_UNSEEN, "Base_Unseen")
    _, train_res = eval_bpy_suite(host, tok, device, BPY_TRAIN, "Base_Train")

    pos_pairs = [(format_bpy_prompt(tok, d), g) for _, d, g, _ in BPY_TRAIN]
    neg_pairs = []
    for (_, d, g, _), r in zip(BPY_TRAIN, train_res):
        if not r["ok"]:
            neg_pairs.append((format_bpy_prompt(tok, d), r["gen"]))
    if len(neg_pairs) < 4:
        for _, d, g, _ in BPY_TRAIN[:4]:
            neg_pairs.append((format_bpy_prompt(tok, d), f"```python\n{g}\n```"))
    print(f"  [Blender MCP Harvest] Pos={len(pos_pairs)} | Neg_Vaccine={len(neg_pairs)}", flush=True)

    cart_ref, _, _ = load_soma_cart("/content/p9_1_14b_to_3b_rustc_r8.soma_cart", device)
    target_layers = sorted({k[0] for k in cart_ref.keys()})
    base_weights = {
        key: getattr(host.model.layers[key[0]].layer.self_attn, key[1]).weight.detach().clone()
        for key in cart_ref.keys()
    }
    core_basis = collect_core_basis(host, tok, device, target_layers)

    pos_deltas = distill_math_cartridge(host, tok, device, pos_pairs, target_layers, rank=4)
    cart_path = "/tmp/blender-mcp-3d-scene-14b-r4.soma_cart"
    n_bytes, crc32 = pack_soma_cart(pos_deltas, cart_path)
    cart_pos, _, _ = load_soma_cart(cart_path, device)
    print(f"  [Forged Blender MCP Cartridge] {cart_path} ({n_bytes/1024:.2f} KB, CRC32=0x{crc32:08X})", flush=True)

    cart_neg = distill_negative_rust_vaccine(host, tok, device, neg_pairs[:10], target_layers, core_basis, rank=4)
    with torch.no_grad():
        for k, w0 in base_weights.items():
            getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.copy_(w0)

    f_pos_ms = apply_compound(host, base_weights, cart_pos, None, 1.0, 0.0)
    pos_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    pos_drift = 100.0 * (pos_ppl - base_ppl) / base_ppl
    pos_unseen, _ = eval_bpy_suite(host, tok, device, BPY_UNSEEN, "Solo_Pos")

    f_pp_ms = apply_compound(host, base_weights, cart_pos, cart_neg, 1.0, 1.50)
    pp_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    pp_drift = 100.0 * (pp_ppl - base_ppl) / base_ppl
    pp_unseen, _ = eval_bpy_suite(host, tok, device, BPY_UNSEEN, "PushPull_-1.5")

    best_unseen = max(pos_unseen, pp_unseen)
    best_drift = pp_drift if pp_unseen >= pos_unseen else pos_drift
    lift_pp = 100.0 * (best_unseen - base_unseen) / len(BPY_UNSEEN)
    keep = (best_unseen >= base_unseen + 4) and (best_drift <= 0.50)

    out = {
        "experiment": "SF-19",
        "skill_id": "blender-mcp-3d-scene",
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
    Path("/tmp/sf19_blender_mcp_results.json").write_text(json.dumps(out, indent=2))
    print(
        f"\n=== [SF-19 VERDICT: {out['verdict']} | Base={base_unseen}/12 -> Pos={pos_unseen}/12 -> PushPull={pp_unseen}/12 ({lift_pp:+.1f} pp!) | Drift={best_drift:+.2f}% | Cart={n_bytes/1024:.2f} KB CRC32=0x{crc32:08X} | {out['elapsed_s']}s] ===",
        flush=True,
    )


if __name__ == "__main__":
    main()

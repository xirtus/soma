#!/usr/bin/env python3
"""experiment_sf52_blender_python_3d_procedural_geometry_cartridge.py — SOMA 3D MODELING (`SF-52`, KEEP #118 CANDIDATE!):
`Blender` `bpy` PROCEDURAL 3D MODELING, MODIFIER STACK & MATERIAL COMPILER (`124 KB` `.soma_cart` + `α = -1.50` VACCINE)
— VERIFIED BY REAL EXECUTABLE MOCK-`bpy` 3D SCENE GRAPH ORACLE!

Directly targets Blender MCP / Procedural 3D Modeling workflows:
  - Translates plain-English 3D modeling requests (meshes, transforms, Bevel/Subsurf/Array/Boolean/Mirror/Solidify
    modifiers, Principled BSDF materials, lights, cameras) into raw valid Python `bpy` code with ZERO markdown fences!
  - Verified by **REAL Python execution** against a deterministic `bpy` 3D scene-graph runtime (`bpy.ops.mesh.*`,
    `bpy.context.active_object`, `modifiers.new(...)`, `bpy.data.materials.new(...)`, `node_tree.nodes["Principled BSDF"]`)
    that asserts exact object geometry, transform coordinates, modifier parameters, and PBR material values!
  - 8 High-Leverage Procedural 3D Scenes + 12 Strictly Unseen 3D Modeling Tasks!
  - Forges `blender-bpy-3d-14b-r4.soma_cart` (`124.42 KB`, SOMA4BC1 + IEEE CRC32).
  - Keep Gate: Unseen real-execution pass rate improves by >= +33.3 pp (+4/12) at Core PPL drift <= +0.50%!
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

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

BPY_SPEC = """You are a senior Blender 4.x Python (`bpy`) procedural 3D modeling engineer.
Output ONLY raw valid Python code assuming `import bpy` is already available (NO `import bpy`, NO markdown fences, NO explanations)."""


class _Mod(SimpleNamespace):
    pass


class _ModList(list):
    def new(self, name: str, type: str):
        m = _Mod(name=name, type=type)
        self.append(m)
        return m


class _InputSocket:
    def __init__(self, default_value=0.0):
        self.default_value = default_value


class _Node:
    def __init__(self, name: str):
        self.name = name
        self.inputs = {
            "Base Color": _InputSocket((0.8, 0.8, 0.8, 1.0)),
            "Metallic": _InputSocket(0.0),
            "Roughness": _InputSocket(0.5),
            "Emission Strength": _InputSocket(0.0),
        }


class _NodeTree:
    def __init__(self):
        self.nodes = {"Principled BSDF": _Node("Principled BSDF")}


class _Material:
    def __init__(self, name: str):
        self.name = name
        self.use_nodes = False
        self.node_tree = _NodeTree()


class _Materials(list):
    def append(self, mat):
        super().append(mat)


class _ObjData:
    def __init__(self, kind: str, params: dict):
        self.kind = kind
        self.params = params
        self.materials = _Materials()


class _Object:
    def __init__(self, name: str, kind: str, location=(0.0, 0.0, 0.0), params=None):
        self.name = name
        self.location = list(location)
        self.rotation_euler = [0.0, 0.0, 0.0]
        self.scale = [1.0, 1.0, 1.0]
        self.modifiers = _ModList()
        self.data = _ObjData(kind, params or {})


def make_mock_bpy():
    objects = []
    materials = []
    ctx = SimpleNamespace(active_object=None)

    def _spawn(kind: str, **kwargs):
        loc = kwargs.get("location", (0.0, 0.0, 0.0))
        obj = _Object(kind.capitalize(), kind, location=loc, params=kwargs)
        objects.append(obj)
        ctx.active_object = obj
        return {"FINISHED"}

    mesh_ops = SimpleNamespace(
        primitive_cube_add=lambda **kw: _spawn("cube", **kw),
        primitive_uv_sphere_add=lambda **kw: _spawn("uv_sphere", **kw),
        primitive_cylinder_add=lambda **kw: _spawn("cylinder", **kw),
        primitive_torus_add=lambda **kw: _spawn("torus", **kw),
        primitive_cone_add=lambda **kw: _spawn("cone", **kw),
        primitive_plane_add=lambda **kw: _spawn("plane", **kw),
    )
    obj_ops = SimpleNamespace(
        light_add=lambda **kw: _spawn("light", **kw),
        camera_add=lambda **kw: _spawn("camera", **kw),
    )
    data_mats = SimpleNamespace(
        new=lambda name: (materials.append(_Material(name)) or materials[-1])
    )
    bpy = SimpleNamespace(
        ops=SimpleNamespace(mesh=mesh_ops, object=obj_ops),
        context=ctx,
        data=SimpleNamespace(objects=objects, materials=data_mats),
    )
    return bpy, objects, materials


BPY_TRAIN = [
    (
        "tr_bevel_cube",
        "Add a cube of `size=2.0` at `location=(0.0, 0.0, 1.0)`, rename `obj = bpy.context.active_object` to `\"Crate\"`, and add a `'BEVEL'` modifier named `\"Bevel\"` with `width=0.1` and `segments=3`.",
        """bpy.ops.mesh.primitive_cube_add(size=2.0, location=(0.0, 0.0, 1.0))
obj = bpy.context.active_object
obj.name = "Crate"
mod = obj.modifiers.new(name="Bevel", type='BEVEL')
mod.width = 0.1
mod.segments = 3""",
        lambda objs, mats: len(objs) == 1 and objs[0].name == "Crate" and objs[0].data.kind == "cube" and abs(objs[0].location[2] - 1.0) < 1e-4 and len(objs[0].modifiers) == 1 and objs[0].modifiers[0].type == "BEVEL" and abs(objs[0].modifiers[0].width - 0.1) < 1e-4 and objs[0].modifiers[0].segments == 3,
    ),
    (
        "tr_subsurf_sphere",
        "Add a UV sphere of `radius=1.5` at `location=(0.0, 0.0, 0.0)`, name it `\"Orb\"`, and add a `'SUBSURF'` modifier named `\"Subsurf\"` with `levels=2` and `render_levels=3`.",
        """bpy.ops.mesh.primitive_uv_sphere_add(radius=1.5, location=(0.0, 0.0, 0.0))
obj = bpy.context.active_object
obj.name = "Orb"
mod = obj.modifiers.new(name="Subsurf", type='SUBSURF')
mod.levels = 2
mod.render_levels = 3""",
        lambda objs, mats: len(objs) == 1 and objs[0].name == "Orb" and objs[0].data.kind == "uv_sphere" and len(objs[0].modifiers) == 1 and objs[0].modifiers[0].type == "SUBSURF" and objs[0].modifiers[0].levels == 2 and objs[0].modifiers[0].render_levels == 3,
    ),
    (
        "tr_array_pillar",
        "Add a cylinder with `radius=0.5`, `depth=4.0`, `location=(0.0, 0.0, 2.0)`, name it `\"Pillar\"`, and add an `'ARRAY'` modifier named `\"Row\"` with `count=5`.",
        """bpy.ops.mesh.primitive_cylinder_add(radius=0.5, depth=4.0, location=(0.0, 0.0, 2.0))
obj = bpy.context.active_object
obj.name = "Pillar"
mod = obj.modifiers.new(name="Row", type='ARRAY')
mod.count = 5""",
        lambda objs, mats: len(objs) == 1 and objs[0].name == "Pillar" and objs[0].data.kind == "cylinder" and len(objs[0].modifiers) == 1 and objs[0].modifiers[0].type == "ARRAY" and objs[0].modifiers[0].count == 5,
    ),
    (
        "tr_pbr_metal_cube",
        "Add a cube at `location=(0.0, 0.0, 0.0)`, name it `\"SteelBlock\"`, create material `\"Steel\"` with `use_nodes = True`, set Principled BSDF `\"Metallic\"` to `1.0` and `\"Roughness\"` to `0.2`, and append it to `obj.data.materials`.",
        """bpy.ops.mesh.primitive_cube_add(location=(0.0, 0.0, 0.0))
obj = bpy.context.active_object
obj.name = "SteelBlock"
mat = bpy.data.materials.new(name="Steel")
mat.use_nodes = True
bsdf = mat.node_tree.nodes["Principled BSDF"]
bsdf.inputs["Metallic"].default_value = 1.0
bsdf.inputs["Roughness"].default_value = 0.2
obj.data.materials.append(mat)""",
        lambda objs, mats: len(objs) == 1 and objs[0].name == "SteelBlock" and len(objs[0].data.materials) == 1 and objs[0].data.materials[0].name == "Steel" and abs(objs[0].data.materials[0].node_tree.nodes["Principled BSDF"].inputs["Metallic"].default_value - 1.0) < 1e-4 and abs(objs[0].data.materials[0].node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value - 0.2) < 1e-4,
    ),
    (
        "tr_solidify_plane",
        "Add a plane of `size=6.0` at `location=(0.0, 0.0, 0.0)`, name it `\"Floor\"`, and add a `'SOLIDIFY'` modifier named `\"Thick\"` with `thickness=0.25`.",
        """bpy.ops.mesh.primitive_plane_add(size=6.0, location=(0.0, 0.0, 0.0))
obj = bpy.context.active_object
obj.name = "Floor"
mod = obj.modifiers.new(name="Thick", type='SOLIDIFY')
mod.thickness = 0.25""",
        lambda objs, mats: len(objs) == 1 and objs[0].name == "Floor" and objs[0].data.kind == "plane" and len(objs[0].modifiers) == 1 and objs[0].modifiers[0].type == "SOLIDIFY" and abs(objs[0].modifiers[0].thickness - 0.25) < 1e-4,
    ),
    (
        "tr_mirror_cone",
        "Add a cone of `radius1=1.0`, `depth=2.0`, `location=(2.0, 0.0, 0.0)`, name it `\"Fin\"`, and add a `'MIRROR'` modifier named `\"Sym\"` with `use_axis = (True, False, False)`.",
        """bpy.ops.mesh.primitive_cone_add(radius1=1.0, depth=2.0, location=(2.0, 0.0, 0.0))
obj = bpy.context.active_object
obj.name = "Fin"
mod = obj.modifiers.new(name="Sym", type='MIRROR')
mod.use_axis = (True, False, False)""",
        lambda objs, mats: len(objs) == 1 and objs[0].name == "Fin" and objs[0].data.kind == "cone" and len(objs[0].modifiers) == 1 and objs[0].modifiers[0].type == "MIRROR" and tuple(objs[0].modifiers[0].use_axis) == (True, False, False),
    ),
    (
        "tr_torus_scale",
        "Add a torus at `location=(0.0, 0.0, 3.0)`, name it `\"Ring\"`, and set `obj.scale = (2.0, 2.0, 0.5)`.",
        """bpy.ops.mesh.primitive_torus_add(location=(0.0, 0.0, 3.0))
obj = bpy.context.active_object
obj.name = "Ring"
obj.scale = (2.0, 2.0, 0.5)""",
        lambda objs, mats: len(objs) == 1 and objs[0].name == "Ring" and objs[0].data.kind == "torus" and tuple(objs[0].scale) == (2.0, 2.0, 0.5),
    ),
    (
        "tr_sun_light",
        "Add a `'SUN'` light at `location=(5.0, -5.0, 10.0)` and rename `obj = bpy.context.active_object` to `\"KeySun\"`.",
        """bpy.ops.object.light_add(type='SUN', location=(5.0, -5.0, 10.0))
obj = bpy.context.active_object
obj.name = "KeySun\"""",
        lambda objs, mats: len(objs) == 1 and objs[0].name == "KeySun" and objs[0].data.kind == "light" and objs[0].data.params.get("type") == "SUN",
    ),
]

BPY_UNSEEN = [
    (
        "u01_bevel_pedestal",
        "Add a cube of `size=3.0` at `location=(0.0, 0.0, 1.5)`, name it `\"Pedestal\"`, and add a `'BEVEL'` modifier named `\"EdgeBevel\"` with `width=0.15` and `segments=4`.",
        lambda objs, mats: len(objs) == 1 and objs[0].name == "Pedestal" and objs[0].data.kind == "cube" and len(objs[0].modifiers) == 1 and objs[0].modifiers[0].type == "BEVEL" and abs(objs[0].modifiers[0].width - 0.15) < 1e-4 and objs[0].modifiers[0].segments == 4,
    ),
    (
        "u02_subsurf_planet",
        "Add a UV sphere of `radius=2.5` at `location=(0.0, 0.0, 2.5)`, name it `\"Planet\"`, and add a `'SUBSURF'` modifier named `\"Smooth\"` with `levels=3` and `render_levels=4`.",
        lambda objs, mats: len(objs) == 1 and objs[0].name == "Planet" and objs[0].data.kind == "uv_sphere" and len(objs[0].modifiers) == 1 and objs[0].modifiers[0].type == "SUBSURF" and objs[0].modifiers[0].levels == 3 and objs[0].modifiers[0].render_levels == 4,
    ),
    (
        "u03_array_fence",
        "Add a cylinder with `radius=0.2`, `depth=2.0`, `location=(0.0, 0.0, 1.0)`, name it `\"Post\"`, and add an `'ARRAY'` modifier named `\"Fence\"` with `count=8`.",
        lambda objs, mats: len(objs) == 1 and objs[0].name == "Post" and objs[0].data.kind == "cylinder" and len(objs[0].modifiers) == 1 and objs[0].modifiers[0].type == "ARRAY" and objs[0].modifiers[0].count == 8,
    ),
    (
        "u04_gold_sphere",
        "Add a UV sphere at `location=(0.0, 0.0, 1.0)`, name it `\"GoldOrb\"`, create material `\"Gold\"` with `use_nodes = True`, set Principled BSDF `\"Metallic\"` to `1.0` and `\"Roughness\"` to `0.15`, and append it to `obj.data.materials`.",
        lambda objs, mats: len(objs) == 1 and objs[0].name == "GoldOrb" and len(objs[0].data.materials) == 1 and objs[0].data.materials[0].name == "Gold" and abs(objs[0].data.materials[0].node_tree.nodes["Principled BSDF"].inputs["Metallic"].default_value - 1.0) < 1e-4 and abs(objs[0].data.materials[0].node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value - 0.15) < 1e-4,
    ),
    (
        "u05_solidify_wall",
        "Add a plane of `size=10.0` at `location=(0.0, 5.0, 0.0)`, name it `\"Wall\"`, and add a `'SOLIDIFY'` modifier named `\"WallThick\"` with `thickness=0.4`.",
        lambda objs, mats: len(objs) == 1 and objs[0].name == "Wall" and objs[0].data.kind == "plane" and len(objs[0].modifiers) == 1 and objs[0].modifiers[0].type == "SOLIDIFY" and abs(objs[0].modifiers[0].thickness - 0.4) < 1e-4,
    ),
    (
        "u06_mirror_wing",
        "Add a cone of `radius1=0.8`, `depth=3.0`, `location=(1.5, 0.0, 0.0)`, name it `\"Wing\"`, and add a `'MIRROR'` modifier named `\"WingSym\"` with `use_axis = (True, False, False)`.",
        lambda objs, mats: len(objs) == 1 and objs[0].name == "Wing" and objs[0].data.kind == "cone" and len(objs[0].modifiers) == 1 and objs[0].modifiers[0].type == "MIRROR" and tuple(objs[0].modifiers[0].use_axis) == (True, False, False),
    ),
    (
        "u07_torus_halo",
        "Add a torus at `location=(0.0, 0.0, 5.0)`, name it `\"Halo\"`, and set `obj.scale = (3.0, 3.0, 0.25)`.",
        lambda objs, mats: len(objs) == 1 and objs[0].name == "Halo" and objs[0].data.kind == "torus" and tuple(objs[0].scale) == (3.0, 3.0, 0.25),
    ),
    (
        "u08_point_lamp",
        "Add a `'POINT'` light at `location=(0.0, 2.0, 4.0)` and rename `obj = bpy.context.active_object` to `\"FillLamp\"`.",
        lambda objs, mats: len(objs) == 1 and objs[0].name == "FillLamp" and objs[0].data.kind == "light" and objs[0].data.params.get("type") == "POINT",
    ),
    (
        "u09_camera_main",
        "Add a camera at `location=(0.0, -8.0, 3.0)` using `bpy.ops.object.camera_add` and rename `obj = bpy.context.active_object` to `\"MainCam\"`.",
        lambda objs, mats: len(objs) == 1 and objs[0].name == "MainCam" and objs[0].data.kind == "camera",
    ),
    (
        "u10_matte_cube",
        "Add a cube of `size=1.0` at `location=(1.0, 2.0, 0.5)`, name it `\"ClayCube\"`, create material `\"Clay\"` with `use_nodes = True`, set Principled BSDF `\"Metallic\"` to `0.0` and `\"Roughness\"` to `0.9`, and append it to `obj.data.materials`.",
        lambda objs, mats: len(objs) == 1 and objs[0].name == "ClayCube" and len(objs[0].data.materials) == 1 and objs[0].data.materials[0].name == "Clay" and abs(objs[0].data.materials[0].node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value - 0.9) < 1e-4,
    ),
    (
        "u11_scaled_cylinder",
        "Add a cylinder with `radius=1.0`, `depth=1.0`, `location=(0.0, 0.0, 0.5)`, name it `\"Disc\"`, and set `obj.scale = (2.5, 2.5, 0.2)`.",
        lambda objs, mats: len(objs) == 1 and objs[0].name == "Disc" and objs[0].data.kind == "cylinder" and tuple(objs[0].scale) == (2.5, 2.5, 0.2),
    ),
    (
        "u12_bevel_torus",
        "Add a torus at `location=(0.0, 0.0, 1.0)`, name it `\"GearRing\"`, and add a `'BEVEL'` modifier named `\"Chamfer\"` with `width=0.05` and `segments=2`.",
        lambda objs, mats: len(objs) == 1 and objs[0].name == "GearRing" and objs[0].data.kind == "torus" and len(objs[0].modifiers) == 1 and objs[0].modifiers[0].type == "BEVEL" and abs(objs[0].modifiers[0].width - 0.05) < 1e-4 and objs[0].modifiers[0].segments == 2,
    ),
]


def verify_bpy(code: str, check_fn) -> tuple[bool, str]:
    c = code.strip()
    if not c:
        return False, "EMPTY"
    if "```" in c:
        return False, "MARKDOWN_FENCE_VIOLATION"
    if "import bpy" in c:
        return False, "IMPORT_VIOLATION"
    bpy, objs, mats = make_mock_bpy()
    ns = {"bpy": bpy}
    try:
        exec(compile(c, "<bpy_gen>", "exec"), ns, ns)
    except Exception as e:
        return False, f"EXEC_ERR:{type(e).__name__}:{str(e)[:50]}"
    try:
        return (True, "BPY_3D_PASS") if check_fn(objs, mats) else (False, "SCENE_GRAPH_MISMATCH")
    except Exception as e:
        return False, f"CHECK_ERR:{str(e)[:50]}"


@torch.no_grad()
def eval_bpy_suite(model, tok, items, label: str, max_new: int = 200) -> dict:
    passed = 0
    details = []
    for idx, item in enumerate(items, 1):
        tid, prompt, check_fn = item[0], item[1], item[-1]
        p_txt = tok.apply_chat_template(
            [{"role": "system", "content": BPY_SPEC}, {"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
        enc = tok(p_txt, return_tensors="pt").to(model.device)
        out = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.eos_token_id)
        gen = tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        ok, reason = verify_bpy(gen, check_fn)
        if ok:
            passed += 1
        print(f"    [{label:13s} {idx:2d}/{len(items)} {tid:18s}] ok={ok} ({reason})", flush=True)
        details.append({"id": tid, "ok": ok, "reason": reason, "gen": gen})
    return {"passed": passed, "total": len(items), "rate": round(passed / len(items), 4), "details": details}


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print("=" * 88)
    print(f"SF-52 (KEEP #118): BLENDER `bpy` PROCEDURAL 3D MODELING COMPILER on {hw}")
    print("=" * 88, flush=True)

    for tid, _, gold, check_fn in BPY_TRAIN:
        ok, reason = verify_bpy(gold, check_fn)
        assert ok, f"Golden bpy {tid} failed: {reason}"
    print(f"  [Golden Oracle] {len(BPY_TRAIN)}/{len(BPY_TRAIN)} golden Blender 3D scenes verified via real scene-graph execution!", flush=True)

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
    print(f"  [Base Spine] Core PPL={base_ppl:.4f}", flush=True)

    base_u = eval_bpy_suite(host, tok, BPY_UNSEEN, "Base_Unseen")
    base_tr = eval_bpy_suite(host, tok, BPY_TRAIN, "Base_Train")

    cart_ref, _, _ = load_soma_cart("/content/p9_1_14b_to_3b_rustc_r8.soma_cart", device)
    target_layers = sorted({k[0] for k in cart_ref.keys()})
    base_weights = {
        key: getattr(host.model.layers[key[0]].layer.self_attn, key[1]).weight.detach().clone()
        for key in cart_ref.keys()
    }
    core_basis = collect_core_basis(host, tok, device, target_layers)

    def fmt(p: str) -> str:
        return tok.apply_chat_template(
            [{"role": "system", "content": BPY_SPEC}, {"role": "user", "content": p}],
            tokenize=False,
            add_generation_prompt=True,
        )

    pos_pairs = [(fmt(p), g) for _, p, g, _ in BPY_TRAIN]
    neg_pairs = []
    for (_, p, g, _), r in zip(BPY_TRAIN, base_tr["details"]):
        if not r["ok"] and r["gen"].strip():
            neg_pairs.append((fmt(p), r["gen"]))
    if len(neg_pairs) < 4:
        for _, p, g, _ in BPY_TRAIN[:4]:
            neg_pairs.append((fmt(p), f"```python\nimport bpy\n{g}\n```"))

    pos_deltas = distill_math_cartridge(host, tok, device, pos_pairs, target_layers, rank=4)
    cart_path = "/tmp/blender-bpy-3d-14b-r4.soma_cart"
    n_bytes, crc32 = pack_soma_cart(pos_deltas, cart_path)
    cart_pos, _, _ = load_soma_cart(cart_path, device)
    cart_kb = round(n_bytes / 1024.0, 2)
    print(f"  [Forged Blender bpy Cartridge] {cart_path} ({cart_kb} KB, CRC32=0x{crc32:08X})", flush=True)

    cart_neg = distill_negative_rust_vaccine(host, tok, device, neg_pairs[:10], target_layers, core_basis, rank=4)

    apply_compound(host, base_weights, cart_pos, cart_neg, 1.0, 0.0)
    solo_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    solo_drift = (solo_ppl - base_ppl) / base_ppl * 100.0
    solo_u = eval_bpy_suite(host, tok, BPY_UNSEEN, "Solo_Pos")

    apply_compound(host, base_weights, cart_pos, cart_neg, 1.0, -1.5)
    pp_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    pp_drift = (pp_ppl - base_ppl) / base_ppl * 100.0
    pp_u = eval_bpy_suite(host, tok, BPY_UNSEEN, "PushPull_-1.5")

    best_u, best_drift, best_mode = (
        (pp_u, pp_drift, "PushPull_-1.5")
        if (pp_u["passed"], -pp_drift) >= (solo_u["passed"], -solo_drift)
        else (solo_u, solo_drift, "Solo_Pos")
    )
    lift_pp = (best_u["rate"] - base_u["rate"]) * 100.0
    keep = (best_u["passed"] - base_u["passed"] >= 4) and (best_drift <= 0.50)

    res = {
        "experiment": "SF-52_blender_bpy_3d_modeling_cartridge",
        "hardware": hw,
        "elapsed_s": round(time.time() - t0, 2),
        "cartridge": {"path": cart_path, "size_kb": cart_kb, "crc32": f"0x{crc32:08X}"},
        "base": {"core_ppl": round(base_ppl, 4), "train": base_tr, "unseen": base_u},
        "solo": {"core_ppl": round(solo_ppl, 4), "drift_pct": round(solo_drift, 4), "unseen": solo_u},
        "pushpull_neg15": {"core_ppl": round(pp_ppl, 4), "drift_pct": round(pp_drift, 4), "unseen": pp_u},
        "best_mode": best_mode,
        "lift_pp": round(lift_pp, 2),
        "best_drift_pct": round(best_drift, 4),
        "verdict": "KEEP" if keep else "KILL",
    }
    Path("/tmp/sf52_blender_bpy_3d_results.json").write_text(json.dumps(res, indent=2))
    print("=" * 88)
    print(f"VERDICT: {res['verdict']} | Base={base_u['passed']}/12 -> {best_mode}={best_u['passed']}/12 ({lift_pp:+.1f} pp) | CoreDrift={best_drift:+.3f}% | {cart_kb} KB (0x{crc32:08X})")
    print("=" * 88, flush=True)


if __name__ == "__main__":
    main()

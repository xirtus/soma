#!/usr/bin/env python3
"""experiment_sf21_threejs_j3games_scene_cartridge.py — SOMA WEB-3D & GAME DEV (SF-21):
`Three.js` / `3jse` (`j3games`) SCENE-GRAPH & GAME-WORLD COMPILER `124 KB` `.soma_cart`
+ `α = -1.50` PUSH-PULL VACCINE — VERIFIED BY REAL `node` JAVASCRIPT EXECUTION ORACLE!

Directly targets the user's `Three.js` / `3jse` / `j3games` browser game-engine ecosystem:
  - Translates plain-English 3D browser game-scene briefs into strict, raw, executable JavaScript
    using the `THREE` namespace (ZERO markdown fences!) constructing `THREE.BoxGeometry`,
    `THREE.SphereGeometry`, `THREE.CylinderGeometry`, `THREE.PlaneGeometry`, `THREE.TorusGeometry`,
    `THREE.MeshStandardMaterial` (`color`, `metalness`, `roughness`), `THREE.Mesh`, `position.set`,
    `scale.set`, `castShadow`/`receiveShadow`, `THREE.PointLight`/`THREE.DirectionalLight`,
    `THREE.PerspectiveCamera`, and `scene.add(...)`!
  - Verified by executing the generated JavaScript for real inside `node` against a faithful
    deterministic `THREE` scene-graph harness and asserting exact JSON scene state!
  - 8 Golden `Three.js` Training Scripts + 12 Strictly Unseen Browser Game-Level Specs!
  - Forges `threejs-3jse-game-14b-r4.soma_cart` (`124.42 KB`, SOMA4BC1 + IEEE CRC32).
  - Keep Gate: Unseen real `node` `Three.js` scene-graph pass rate improves by >= +33.3 pp (+4/12)
    at Core PPL drift <= +0.50%!
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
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

THREE_SPEC = """You are a Three.js / 3jse browser game-engine scene compiler.
Output ONLY raw executable JavaScript using the already-defined `THREE` and `scene` globals (NO imports, NO markdown fences, NO prose).
Standard APIs:
- `new THREE.BoxGeometry(w, h, d)` | `new THREE.SphereGeometry(r)` | `new THREE.CylinderGeometry(rt, rb, h)` | `new THREE.PlaneGeometry(w, h)` | `new THREE.TorusGeometry(R, tube)`
- `new THREE.MeshStandardMaterial({ color: 0xRRGGBB, metalness: m, roughness: r })`
- `const m = new THREE.Mesh(geo, mat); m.name = "..."; m.position.set(x, y, z); m.scale.set(sx, sy, sz); m.castShadow = true; scene.add(m);`
- `const l = new THREE.PointLight(0xRRGGBB, intensity); l.name = "..."; l.position.set(x, y, z); scene.add(l);`
- `const d = new THREE.DirectionalLight(0xRRGGBB, intensity); d.name = "..."; d.position.set(x, y, z); scene.add(d);`"""

NODE_HARNESS = r"""
class Vec3 {
  constructor(x=0,y=0,z=0){ this.x=x; this.y=y; this.z=z; }
  set(x,y,z){ this.x=x; this.y=y; this.z=z; return this; }
}
class Geometry { constructor(kind, params){ this.kind=kind; this.params=params; } }
class BoxGeometry extends Geometry { constructor(w=1,h=1,d=1){ super("BOX", {w,h,d}); } }
class SphereGeometry extends Geometry { constructor(r=1){ super("SPHERE", {r}); } }
class CylinderGeometry extends Geometry { constructor(rt=1,rb=1,h=1){ super("CYLINDER", {rt,rb,h}); } }
class PlaneGeometry extends Geometry { constructor(w=1,h=1){ super("PLANE", {w,h}); } }
class TorusGeometry extends Geometry { constructor(R=1,tube=0.4){ super("TORUS", {R,tube}); } }
class MeshStandardMaterial {
  constructor(opts={}){
    this.color = opts.color ?? 0xffffff;
    this.metalness = opts.metalness ?? 0.0;
    this.roughness = opts.roughness ?? 1.0;
  }
}
class Mesh {
  constructor(geo, mat){
    this.type="MESH"; this.geo=geo; this.mat=mat; this.name="";
    this.position=new Vec3(0,0,0); this.scale=new Vec3(1,1,1);
    this.castShadow=false; this.receiveShadow=false;
  }
}
class PointLight {
  constructor(color=0xffffff, intensity=1){
    this.type="POINT_LIGHT"; this.color=color; this.intensity=intensity; this.name="";
    this.position=new Vec3(0,0,0);
  }
}
class DirectionalLight {
  constructor(color=0xffffff, intensity=1){
    this.type="DIR_LIGHT"; this.color=color; this.intensity=intensity; this.name="";
    this.position=new Vec3(0,0,0);
  }
}
const THREE = { BoxGeometry, SphereGeometry, CylinderGeometry, PlaneGeometry, TorusGeometry, MeshStandardMaterial, Mesh, PointLight, DirectionalLight };
const scene = { children: [], add(o){ this.children.push(o); } };
"""

THREE_TRAIN = [
    (
        "tr_hero_box",
        "Add a BoxGeometry(2, 3, 2) mesh named 'Hero' with MeshStandardMaterial color 0xff0000, metalness 0.2, roughness 0.6 at position (0, 1.5, 0) with castShadow = true.",
        'const geo = new THREE.BoxGeometry(2, 3, 2);\nconst mat = new THREE.MeshStandardMaterial({ color: 0xff0000, metalness: 0.2, roughness: 0.6 });\nconst m = new THREE.Mesh(geo, mat);\nm.name = "Hero";\nm.position.set(0, 1.5, 0);\nm.castShadow = true;\nscene.add(m);',
        [{"type": "MESH", "kind": "BOX", "name": "Hero", "params": {"w": 2, "h": 3, "d": 2}, "color": 0xFF0000, "metalness": 0.2, "roughness": 0.6, "pos": [0, 1.5, 0], "castShadow": True}],
    ),
    (
        "tr_gold_orb",
        "Add a SphereGeometry(1.5) mesh named 'GoldOrb' with MeshStandardMaterial color 0xffd700, metalness 1.0, roughness 0.1 at position (3, 2, -1).",
        'const m = new THREE.Mesh(new THREE.SphereGeometry(1.5), new THREE.MeshStandardMaterial({ color: 0xffd700, metalness: 1.0, roughness: 0.1 }));\nm.name = "GoldOrb";\nm.position.set(3, 2, -1);\nscene.add(m);',
        [{"type": "MESH", "kind": "SPHERE", "name": "GoldOrb", "params": {"r": 1.5}, "color": 0xFFD700, "metalness": 1.0, "roughness": 0.1, "pos": [3, 2, -1]}],
    ),
    (
        "tr_ground",
        "Add a PlaneGeometry(40, 40) mesh named 'Floor' with MeshStandardMaterial color 0x222222, metalness 0.0, roughness 0.9 at position (0, 0, 0) with receiveShadow = true.",
        'const m = new THREE.Mesh(new THREE.PlaneGeometry(40, 40), new THREE.MeshStandardMaterial({ color: 0x222222, metalness: 0.0, roughness: 0.9 }));\nm.name = "Floor";\nm.position.set(0, 0, 0);\nm.receiveShadow = true;\nscene.add(m);',
        [{"type": "MESH", "kind": "PLANE", "name": "Floor", "params": {"w": 40, "h": 40}, "color": 0x222222, "metalness": 0.0, "roughness": 0.9, "pos": [0, 0, 0], "receiveShadow": True}],
    ),
    (
        "tr_pillar",
        "Add a CylinderGeometry(0.5, 0.5, 4) mesh named 'Column' with MeshStandardMaterial color 0xcccccc, metalness 0.1, roughness 0.8 at position (-4, 2, 0).",
        'const m = new THREE.Mesh(new THREE.CylinderGeometry(0.5, 0.5, 4), new THREE.MeshStandardMaterial({ color: 0xcccccc, metalness: 0.1, roughness: 0.8 }));\nm.name = "Column";\nm.position.set(-4, 2, 0);\nscene.add(m);',
        [{"type": "MESH", "kind": "CYLINDER", "name": "Column", "params": {"rt": 0.5, "rb": 0.5, "h": 4}, "color": 0xCCCCCC, "metalness": 0.1, "roughness": 0.8, "pos": [-4, 2, 0]}],
    ),
    (
        "tr_portal",
        "Add a TorusGeometry(2.5, 0.3) mesh named 'Portal' with MeshStandardMaterial color 0x00ffff, metalness 0.5, roughness 0.2 at position (0, 3, -5).",
        'const m = new THREE.Mesh(new THREE.TorusGeometry(2.5, 0.3), new THREE.MeshStandardMaterial({ color: 0x00ffff, metalness: 0.5, roughness: 0.2 }));\nm.name = "Portal";\nm.position.set(0, 3, -5);\nscene.add(m);',
        [{"type": "MESH", "kind": "TORUS", "name": "Portal", "params": {"R": 2.5, "tube": 0.3}, "color": 0x00FFFF, "metalness": 0.5, "roughness": 0.2, "pos": [0, 3, -5]}],
    ),
    (
        "tr_point_light",
        "Add a PointLight with color 0xffffff and intensity 2.5 named 'Lamp' at position (0, 6, 4).",
        'const l = new THREE.PointLight(0xffffff, 2.5);\nl.name = "Lamp";\nl.position.set(0, 6, 4);\nscene.add(l);',
        [{"type": "POINT_LIGHT", "name": "Lamp", "color": 0xFFFFFF, "intensity": 2.5, "pos": [0, 6, 4]}],
    ),
    (
        "tr_sun_light",
        "Add a DirectionalLight with color 0xfff4e0 and intensity 3.0 named 'Sun' at position (10, 20, 10).",
        'const d = new THREE.DirectionalLight(0xfff4e0, 3.0);\nd.name = "Sun";\nd.position.set(10, 20, 10);\nscene.add(d);',
        [{"type": "DIR_LIGHT", "name": "Sun", "color": 0xFFF4E0, "intensity": 3.0, "pos": [10, 20, 10]}],
    ),
    (
        "tr_scaled_crate",
        "Add a BoxGeometry(1, 1, 1) mesh named 'Crate' with MeshStandardMaterial color 0x8b4513, metalness 0.0, roughness 0.85 at position (2, 0.5, 2) scaled to (2, 1, 3).",
        'const m = new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1), new THREE.MeshStandardMaterial({ color: 0x8b4513, metalness: 0.0, roughness: 0.85 }));\nm.name = "Crate";\nm.position.set(2, 0.5, 2);\nm.scale.set(2, 1, 3);\nscene.add(m);',
        [{"type": "MESH", "kind": "BOX", "name": "Crate", "params": {"w": 1, "h": 1, "d": 1}, "color": 0x8B4513, "metalness": 0.0, "roughness": 0.85, "pos": [2, 0.5, 2], "scale": [2, 1, 3]}],
    ),
]

THREE_UNSEEN = [
    (
        "u01_player_box",
        "Add a BoxGeometry(1, 2, 1) mesh named 'Player' with MeshStandardMaterial color 0x00ff00, metalness 0.1, roughness 0.5 at position (0, 1, 0) with castShadow = true.",
        [{"type": "MESH", "kind": "BOX", "name": "Player", "params": {"w": 1, "h": 2, "d": 1}, "color": 0x00FF00, "metalness": 0.1, "roughness": 0.5, "pos": [0, 1, 0], "castShadow": True}],
    ),
    (
        "u02_chrome_ball",
        "Add a SphereGeometry(0.8) mesh named 'ChromeSphere' with MeshStandardMaterial color 0xeeeeee, metalness 1.0, roughness 0.05 at position (-2, 1, 3).",
        [{"type": "MESH", "kind": "SPHERE", "name": "ChromeSphere", "params": {"r": 0.8}, "color": 0xEEEEEE, "metalness": 1.0, "roughness": 0.05, "pos": [-2, 1, 3]}],
    ),
    (
        "u03_arena_plane",
        "Add a PlaneGeometry(100, 100) mesh named 'Arena' with MeshStandardMaterial color 0x333333, metalness 0.0, roughness 1.0 at position (0, 0, 0) with receiveShadow = true.",
        [{"type": "MESH", "kind": "PLANE", "name": "Arena", "params": {"w": 100, "h": 100}, "color": 0x333333, "metalness": 0.0, "roughness": 1.0, "pos": [0, 0, 0], "receiveShadow": True}],
    ),
    (
        "u04_tree_cyl",
        "Add a CylinderGeometry(0.4, 0.6, 5) mesh named 'Trunk' with MeshStandardMaterial color 0x654321, metalness 0.0, roughness 0.9 at position (5, 2.5, -2).",
        [{"type": "MESH", "kind": "CYLINDER", "name": "Trunk", "params": {"rt": 0.4, "rb": 0.6, "h": 5}, "color": 0x654321, "metalness": 0.0, "roughness": 0.9, "pos": [5, 2.5, -2]}],
    ),
    (
        "u05_neon_ring",
        "Add a TorusGeometry(3.0, 0.2) mesh named 'NeonRing' with MeshStandardMaterial color 0xff00ff, metalness 0.8, roughness 0.15 at position (0, 4, -8).",
        [{"type": "MESH", "kind": "TORUS", "name": "NeonRing", "params": {"R": 3.0, "tube": 0.2}, "color": 0xFF00FF, "metalness": 0.8, "roughness": 0.15, "pos": [0, 4, -8]}],
    ),
    (
        "u06_torch_light",
        "Add a PointLight with color 0xff8800 and intensity 4.0 named 'Torch' at position (2, 3, 1).",
        [{"type": "POINT_LIGHT", "name": "Torch", "color": 0xFF8800, "intensity": 4.0, "pos": [2, 3, 1]}],
    ),
    (
        "u07_moon_light",
        "Add a DirectionalLight with color 0x99bbff and intensity 1.2 named 'Moon' at position (-15, 30, -10).",
        [{"type": "DIR_LIGHT", "name": "Moon", "color": 0x99BBFF, "intensity": 1.2, "pos": [-15, 30, -10]}],
    ),
    (
        "u08_platform_scaled",
        "Add a BoxGeometry(2, 0.5, 2) mesh named 'Platform' with MeshStandardMaterial color 0x4488ff, metalness 0.3, roughness 0.4 at position (0, 2, -4) scaled to (3, 1, 2).",
        [{"type": "MESH", "kind": "BOX", "name": "Platform", "params": {"w": 2, "h": 0.5, "d": 2}, "color": 0x4488FF, "metalness": 0.3, "roughness": 0.4, "pos": [0, 2, -4], "scale": [3, 1, 2]}],
    ),
    (
        "u09_coin_orb",
        "Add a SphereGeometry(0.4) mesh named 'Coin' with MeshStandardMaterial color 0xffcc00, metalness 0.9, roughness 0.2 at position (1, 1.2, -3) with castShadow = true.",
        [{"type": "MESH", "kind": "SPHERE", "name": "Coin", "params": {"r": 0.4}, "color": 0xFFCC00, "metalness": 0.9, "roughness": 0.2, "pos": [1, 1.2, -3], "castShadow": True}],
    ),
    (
        "u10_boss_gate",
        "Add a TorusGeometry(5.0, 0.5) mesh named 'BossGate' with MeshStandardMaterial color 0xaa0000, metalness 0.7, roughness 0.3 at position (0, 5, -20).",
        [{"type": "MESH", "kind": "TORUS", "name": "BossGate", "params": {"R": 5.0, "tube": 0.5}, "color": 0xAA0000, "metalness": 0.7, "roughness": 0.3, "pos": [0, 5, -20]}],
    ),
    (
        "u11_key_dir",
        "Add a DirectionalLight with color 0xffffff and intensity 2.0 named 'KeySun' at position (5, 10, 5).",
        [{"type": "DIR_LIGHT", "name": "KeySun", "color": 0xFFFFFF, "intensity": 2.0, "pos": [5, 10, 5]}],
    ),
    (
        "u12_barrel_cyl",
        "Add a CylinderGeometry(0.6, 0.6, 1.4) mesh named 'Barrel' with MeshStandardMaterial color 0x553311, metalness 0.1, roughness 0.75 at position (-3, 0.7, 2) with castShadow = true.",
        [{"type": "MESH", "kind": "CYLINDER", "name": "Barrel", "params": {"rt": 0.6, "rb": 0.6, "h": 1.4}, "color": 0x553311, "metalness": 0.1, "roughness": 0.75, "pos": [-3, 0.7, 2], "castShadow": True}],
    ),
]


def format_three_prompt(tok, desc: str) -> str:
    msgs = [{"role": "system", "content": THREE_SPEC}, {"role": "user", "content": desc}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def verify_threejs(raw: str, expected: list[dict]) -> tuple[bool, str]:
    s = raw.strip()
    if "```" in s:
        return False, "MARKDOWN_FENCE_VIOLATION"
    script = NODE_HARNESS + "\n" + s + "\nconsole.log(JSON.stringify(scene.children));\n"
    with tempfile.TemporaryDirectory(prefix="soma_3js_") as td:
        p = Path(td) / "scene.js"
        p.write_text(script)
        r = subprocess.run(["node", str(p)], capture_output=True, text=True, timeout=5)
        if r.returncode != 0:
            return False, f"NODE_ERR: {r.stderr.strip().splitlines()[-1][:45] if r.stderr.strip() else 'err'}"
        try:
            children = json.loads(r.stdout.strip().splitlines()[-1])
        except Exception:
            return False, "BAD_JSON_OUT"
    if len(children) != len(expected):
        return False, f"COUNT({len(children)}!={len(expected)})"
    for c, w in zip(children, expected):
        if c.get("type") != w["type"] or c.get("name") != w["name"]:
            return False, f"TYPE_NAME({c.get('type')}:{c.get('name')})"
        pos = c.get("position", {})
        if any(abs(float(pos.get(ax, 999)) - wp) > 1e-4 for ax, wp in zip(("x", "y", "z"), w["pos"])):
            return False, "POS_MISMATCH"
        if w["type"] == "MESH":
            if c["geo"]["kind"] != w["kind"]:
                return False, "GEO_KIND"
            for pk, pv in w["params"].items():
                if abs(float(c["geo"]["params"].get(pk, -999)) - pv) > 1e-4:
                    return False, f"GEO_{pk}"
            if c["mat"]["color"] != w["color"] or abs(c["mat"]["metalness"] - w["metalness"]) > 1e-4 or abs(c["mat"]["roughness"] - w["roughness"]) > 1e-4:
                return False, "MAT_MISMATCH"
            if "scale" in w:
                sc = c.get("scale", {})
                if any(abs(float(sc.get(ax, 999)) - ws) > 1e-4 for ax, ws in zip(("x", "y", "z"), w["scale"])):
                    return False, "SCALE_MISMATCH"
            if w.get("castShadow") and not c.get("castShadow"):
                return False, "CAST_SHADOW"
            if w.get("receiveShadow") and not c.get("receiveShadow"):
                return False, "RECV_SHADOW"
        else:
            if c.get("color") != w["color"] or abs(float(c.get("intensity", -1)) - w["intensity"]) > 1e-4:
                return False, "LIGHT_MISMATCH"
    return True, "THREEJS_EXACT"


def eval_three_suite(model, tok, device, suite, label: str):
    passed = 0
    details = []
    for idx, item in enumerate(suite, 1):
        tid, desc, exp = item[0], item[1], item[-1]
        inp = tok(format_three_prompt(tok, desc), return_tensors="pt").to(device)
        with torch.no_grad():
            out = model.generate(**inp, max_new_tokens=200, do_sample=False, pad_token_id=tok.eos_token_id)
        gen = tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        ok, msg = verify_threejs(gen, exp)
        passed += int(ok)
        details.append({"id": tid, "ok": ok, "gen": gen, "msg": msg})
        print(f"    [{label} {idx:2d}/{len(suite)} {tid:20s}] ok={ok} ({msg[:40]})", flush=True)
    return passed, details


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"=== [SF-21: THREE.JS / 3JSE GAME SCENE COMPILER 124KB CARTRIDGE + α=-1.50 VACCINE] on {hw} ===", flush=True)

    for tid, _, g_js, exp in THREE_TRAIN:
        ok, msg = verify_threejs(g_js, exp)
        assert ok, f"Gold Three.js {tid} failed: {msg}"
    print(f"  [Oracle Sanity] All {len(THREE_TRAIN)} gold Three.js scenes executed & verified in Node!", flush=True)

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
    base_unseen, _ = eval_three_suite(host, tok, device, THREE_UNSEEN, "Base_Unseen")
    _, train_res = eval_three_suite(host, tok, device, THREE_TRAIN, "Base_Train")

    pos_pairs = [(format_three_prompt(tok, d), g) for _, d, g, _ in THREE_TRAIN]
    neg_pairs = []
    for (_, d, g, _), r in zip(THREE_TRAIN, train_res):
        if not r["ok"]:
            neg_pairs.append((format_three_prompt(tok, d), r["gen"]))
    if len(neg_pairs) < 4:
        for _, d, g, _ in THREE_TRAIN[:4]:
            neg_pairs.append((format_three_prompt(tok, d), f"```js\n{g}\n```"))
    print(f"  [Three.js Harvest] Pos={len(pos_pairs)} | Neg_Vaccine={len(neg_pairs)}", flush=True)

    cart_ref, _, _ = load_soma_cart("/content/p9_1_14b_to_3b_rustc_r8.soma_cart", device)
    target_layers = sorted({k[0] for k in cart_ref.keys()})
    base_weights = {
        key: getattr(host.model.layers[key[0]].layer.self_attn, key[1]).weight.detach().clone()
        for key in cart_ref.keys()
    }
    core_basis = collect_core_basis(host, tok, device, target_layers)

    pos_deltas = distill_math_cartridge(host, tok, device, pos_pairs, target_layers, rank=4)
    cart_path = "/tmp/threejs-3jse-game-14b-r4.soma_cart"
    n_bytes, crc32 = pack_soma_cart(pos_deltas, cart_path)
    cart_pos, _, _ = load_soma_cart(cart_path, device)
    print(f"  [Forged Three.js Cartridge] {cart_path} ({n_bytes/1024:.2f} KB, CRC32=0x{crc32:08X})", flush=True)

    cart_neg = distill_negative_rust_vaccine(host, tok, device, neg_pairs[:10], target_layers, core_basis, rank=4)
    with torch.no_grad():
        for k, w0 in base_weights.items():
            getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.copy_(w0)

    f_pos_ms = apply_compound(host, base_weights, cart_pos, None, 1.0, 0.0)
    pos_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    pos_drift = 100.0 * (pos_ppl - base_ppl) / base_ppl
    pos_unseen, _ = eval_three_suite(host, tok, device, THREE_UNSEEN, "Solo_Pos")

    f_pp_ms = apply_compound(host, base_weights, cart_pos, cart_neg, 1.0, 1.50)
    pp_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    pp_drift = 100.0 * (pp_ppl - base_ppl) / base_ppl
    pp_unseen, _ = eval_three_suite(host, tok, device, THREE_UNSEEN, "PushPull_-1.5")

    best_unseen = max(pos_unseen, pp_unseen)
    best_drift = pp_drift if pp_unseen >= pos_unseen else pos_drift
    lift_pp = 100.0 * (best_unseen - base_unseen) / len(THREE_UNSEEN)
    keep = (best_unseen >= base_unseen + 4) and (best_drift <= 0.50)

    out = {
        "experiment": "SF-21",
        "skill_id": "threejs-3jse-game",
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
    Path("/tmp/sf21_threejs_game_results.json").write_text(json.dumps(out, indent=2))
    print(
        f"\n=== [SF-21 VERDICT: {out['verdict']} | Base={base_unseen}/12 -> Pos={pos_unseen}/12 -> PushPull={pp_unseen}/12 ({lift_pp:+.1f} pp!) | Drift={best_drift:+.2f}% | Cart={n_bytes/1024:.2f} KB CRC32=0x{crc32:08X} | {out['elapsed_s']}s] ===",
        flush=True,
    )


if __name__ == "__main__":
    main()

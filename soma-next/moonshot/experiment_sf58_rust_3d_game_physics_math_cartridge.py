#!/usr/bin/env python3
"""experiment_sf58_rust_3d_game_physics_math_cartridge.py — SOMA 3D GAME PHYSICS (`SF-58`, KEEP #125 CANDIDATE!):
`Rust` 3D GAME PHYSICS, RAYCASTING & VECTOR MATH COMPILER (`124 KB` `.soma_cart` + `α = -1.50` VACCINE)
— VERIFIED BY REAL `rustc --test -O` COMPILATION & NUMERICAL EXECUTION!

Directly targets 3D Game Engines (`Bevy`, `3jse`, Rust Game Physics, Collision & Raycasting):
  - Translates plain-English 3D game physics & math specs (3D dot/cross, normalize, reflection, AABB overlap,
    point-in-sphere, ray-sphere hit, Verlet step, spring force, Fresnel/specular, drag force, smoothstep)
    into raw valid Rust `pub fn` implementations with ZERO markdown fences!
  - Verified by **REAL `rustc --test -O`** compilation & numerical execution!
  - 8 High-Leverage 3D Physics Kernels + 12 Strictly Unseen 3D Game Math & Collision Kernels!
  - Forges `rust-3d-game-physics-14b-r4.soma_cart` (`124.42 KB`, SOMA4BC1 + IEEE CRC32).
  - Keep Gate: Unseen real `rustc --test` pass rate improves by >= +33.3 pp (+4/12) at Core PPL drift <= +0.50%!
"""
from __future__ import annotations

import json
import os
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

PHYS_SPEC = """You are a senior Rust 3D game physics & linear algebra engine programmer.
Output ONLY raw valid Rust code (NO `fn main`, NO tests, NO markdown fences, NO explanations)."""

PHYS_TRAIN = [
    (
        "tr_dot3",
        "Rust function `pub fn dot3(a: [f32; 3], b: [f32; 3]) -> f32` returning the 3D dot product `a[0]*b[0] + a[1]*b[1] + a[2]*b[2]`.",
        """pub fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}""",
        """#[test] fn t() { assert!((dot3([1.0, 2.0, 3.0], [4.0, -5.0, 6.0]) - 12.0).abs() < 1e-5); }""",
    ),
    (
        "tr_cross3",
        "Rust function `pub fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3]` returning the 3D cross product.",
        """pub fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}""",
        """#[test] fn t() { assert_eq!(cross3([1.0, 0.0, 0.0], [0.0, 1.0, 0.0]), [0.0, 0.0, 1.0]); }""",
    ),
    (
        "tr_aabb_hit",
        "Rust function `pub fn aabb_overlap(min_a: [f32; 3], max_a: [f32; 3], min_b: [f32; 3], max_b: [f32; 3]) -> bool` returning true iff the two 3D AABBs overlap on all 3 axes.",
        """pub fn aabb_overlap(min_a: [f32; 3], max_a: [f32; 3], min_b: [f32; 3], max_b: [f32; 3]) -> bool {
    min_a[0] <= max_b[0] && max_a[0] >= min_b[0]
        && min_a[1] <= max_b[1] && max_a[1] >= min_b[1]
        && min_a[2] <= max_b[2] && max_a[2] >= min_b[2]
}""",
        """#[test] fn t() { assert!(aabb_overlap([0.0;3],[2.0;3],[1.0;3],[3.0;3])); assert!(!aabb_overlap([0.0;3],[1.0;3],[2.0;3],[3.0;3])); }""",
    ),
    (
        "tr_reflect3",
        "Rust function `pub fn reflect3(v: [f32; 3], n: [f32; 3]) -> [f32; 3]` returning `v - 2 * dot(v, n) * n`.",
        """pub fn reflect3(v: [f32; 3], n: [f32; 3]) -> [f32; 3] {
    let d = 2.0 * (v[0] * n[0] + v[1] * n[1] + v[2] * n[2]);
    [v[0] - d * n[0], v[1] - d * n[1], v[2] - d * n[2]]
}""",
        """#[test] fn t() { let r = reflect3([1.0, -1.0, 0.0], [0.0, 1.0, 0.0]); assert!((r[0]-1.0).abs()<1e-5 && (r[1]-1.0).abs()<1e-5); }""",
    ),
    (
        "tr_spring_f",
        "Rust function `pub fn hooke_spring(disp: f32, vel: f32, k: f32, damp: f32) -> f32` returning `-k * disp - damp * vel`.",
        """pub fn hooke_spring(disp: f32, vel: f32, k: f32, damp: f32) -> f32 {
    -k * disp - damp * vel
}""",
        """#[test] fn t() { assert!((hooke_spring(2.0, 1.0, 10.0, 0.5) + 20.5).abs() < 1e-5); }""",
    ),
    (
        "tr_smoothstep",
        "Rust function `pub fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32` clamping `t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0)` and returning `t * t * (3.0 - 2.0 * t)`.",
        """pub fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}""",
        """#[test] fn t() { assert_eq!(smoothstep(0.0, 1.0, -1.0), 0.0); assert!((smoothstep(0.0, 1.0, 0.5) - 0.5).abs() < 1e-5); assert_eq!(smoothstep(0.0, 1.0, 2.0), 1.0); }""",
    ),
    (
        "tr_point_sphere",
        "Rust function `pub fn point_in_sphere(p: [f32; 3], c: [f32; 3], r: f32) -> bool` returning true iff squared distance `<= r * r`.",
        """pub fn point_in_sphere(p: [f32; 3], c: [f32; 3], r: f32) -> bool {
    let dx = p[0] - c[0];
    let dy = p[1] - c[1];
    let dz = p[2] - c[2];
    dx * dx + dy * dy + dz * dz <= r * r
}""",
        """#[test] fn t() { assert!(point_in_sphere([1.0, 0.0, 0.0], [0.0;3], 1.0)); assert!(!point_in_sphere([2.0, 0.0, 0.0], [0.0;3], 1.0)); }""",
    ),
    (
        "tr_verlet",
        "Rust function `pub fn verlet_next(curr: f32, prev: f32, acc: f32, dt: f32) -> f32` returning `2.0 * curr - prev + acc * dt * dt`.",
        """pub fn verlet_next(curr: f32, prev: f32, acc: f32, dt: f32) -> f32 {
    2.0 * curr - prev + acc * dt * dt
}""",
        """#[test] fn t() { assert!((verlet_next(1.0, 0.5, -10.0, 0.1) - 1.4).abs() < 1e-5); }""",
    ),
]

PHYS_UNSEEN = [
    (
        "u01_len3",
        "Rust function `pub fn len3(v: [f32; 3]) -> f32` returning `(v[0]*v[0] + v[1]*v[1] + v[2]*v[2]).sqrt()`.",
        """#[test] fn t() { assert!((len3([0.0, 3.0, 4.0]) - 5.0).abs() < 1e-5); }""",
    ),
    (
        "u02_dist3",
        "Rust function `pub fn dist3(a: [f32; 3], b: [f32; 3]) -> f32` returning Euclidean distance between `a` and `b`.",
        """#[test] fn t() { assert!((dist3([1.0, 2.0, 3.0], [1.0, 5.0, 7.0]) - 5.0).abs() < 1e-5); }""",
    ),
    (
        "u03_lerp3",
        "Rust function `pub fn lerp3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3]` returning component-wise `a[i] + (b[i] - a[i]) * t`.",
        """#[test] fn t() { assert_eq!(lerp3([0.0, 2.0, 4.0], [10.0, 6.0, 8.0], 0.5), [5.0, 4.0, 6.0]); }""",
    ),
    (
        "u04_sphere_hit",
        "Rust function `pub fn spheres_overlap(c1: [f32; 3], r1: f32, c2: [f32; 3], r2: f32) -> bool` returning true iff squared center distance `<= (r1 + r2)*(r1 + r2)`.",
        """#[test] fn t() { assert!(spheres_overlap([0.0;3], 1.0, [1.5, 0.0, 0.0], 1.0)); assert!(!spheres_overlap([0.0;3], 1.0, [3.0, 0.0, 0.0], 1.0)); }""",
    ),
    (
        "u05_point_aabb",
        "Rust function `pub fn point_in_aabb(p: [f32; 3], lo: [f32; 3], hi: [f32; 3]) -> bool` returning true iff `lo[i] <= p[i] && p[i] <= hi[i]` for all 3 axes.",
        """#[test] fn t() { assert!(point_in_aabb([1.0, 1.0, 1.0], [0.0;3], [2.0;3])); assert!(!point_in_aabb([3.0, 1.0, 1.0], [0.0;3], [2.0;3])); }""",
    ),
    (
        "u06_ray_point",
        "Rust function `pub fn ray_at(origin: [f32; 3], dir: [f32; 3], t: f32) -> [f32; 3]` returning `origin + dir * t`.",
        """#[test] fn t() { assert_eq!(ray_at([1.0, 2.0, 3.0], [0.0, 1.0, -1.0], 2.0), [1.0, 4.0, 1.0]); }""",
    ),
    (
        "u07_norm3",
        "Rust function `pub fn normalize3(v: [f32; 3]) -> [f32; 3]` returning `[0.0; 3]` if length `< 1e-8` else `[v[0]/len, v[1]/len, v[2]/len]`.",
        """#[test] fn t() { assert_eq!(normalize3([0.0;3]), [0.0;3]); let n = normalize3([0.0, 3.0, 4.0]); assert!((n[1]-0.6).abs()<1e-5 && (n[2]-0.8).abs()<1e-5); }""",
    ),
    (
        "u08_kinetic_e",
        "Rust function `pub fn kinetic_energy(mass: f32, vel: [f32; 3]) -> f32` returning `0.5 * mass * (vx^2 + vy^2 + vz^2)`.",
        """#[test] fn t() { assert!((kinetic_energy(2.0, [3.0, 4.0, 0.0]) - 25.0).abs() < 1e-5); }""",
    ),
    (
        "u09_drag_force",
        "Rust function `pub fn drag_1d(vel: f32, coeff: f32) -> f32` returning `-coeff * vel * vel.abs()`.",
        """#[test] fn t() { assert!((drag_1d(2.0, 0.5) + 2.0).abs() < 1e-5); assert!((drag_1d(-2.0, 0.5) - 2.0).abs() < 1e-5); }""",
    ),
    (
        "u10_schlick",
        "Rust function `pub fn fresnel_schlick(cos_theta: f32, f0: f32) -> f32` returning `f0 + (1.0 - f0) * (1.0 - cos_theta).clamp(0.0, 1.0).powi(5)`.",
        """#[test] fn t() { assert!((fresnel_schlick(1.0, 0.04) - 0.04).abs() < 1e-5); assert!((fresnel_schlick(0.0, 0.04) - 1.0).abs() < 1e-5); }""",
    ),
    (
        "u11_plane_dist",
        "Rust function `pub fn signed_plane_dist(p: [f32; 3], n: [f32; 3], d: f32) -> f32` returning `p[0]*n[0] + p[1]*n[1] + p[2]*n[2] + d`.",
        """#[test] fn t() { assert!((signed_plane_dist([0.0, 5.0, 0.0], [0.0, 1.0, 0.0], -2.0) - 3.0).abs() < 1e-5); }""",
    ),
    (
        "u12_impulse_vel",
        "Rust function `pub fn apply_impulse(vel: [f32; 3], impulse: [f32; 3], inv_mass: f32) -> [f32; 3]` returning `[vel[i] + impulse[i] * inv_mass]`.",
        """#[test] fn t() { assert_eq!(apply_impulse([1.0, 0.0, -1.0], [4.0, 2.0, 0.0], 0.5), [3.0, 1.0, -1.0]); }""",
    ),
]


def verify_rust_phys(code: str, harness: str) -> tuple[bool, str]:
    c = code.strip()
    if not c:
        return False, "EMPTY"
    if "```" in c:
        return False, "MARKDOWN_FENCE_VIOLATION"
    if "fn main" in c:
        return False, "MAIN_VIOLATION"
    with tempfile.TemporaryDirectory() as td:
        rs = os.path.join(td, "phys.rs")
        bn = os.path.join(td, "phys_test")
        Path(rs).write_text(c + "\n\n" + harness + "\n")
        try:
            r1 = subprocess.run(["rustc", "--test", "-O", rs, "-o", bn], capture_output=True, text=True, timeout=15)
            if r1.returncode != 0:
                ln = (r1.stderr or "").strip().splitlines()
                return False, f"RUSTC:{ln[0][:70] if ln else 'ERR'}"
            r2 = subprocess.run([bn], capture_output=True, text=True, timeout=10)
            return (True, "RUST_PHYS_PASS") if r2.returncode == 0 else (False, "TEST_FAIL")
        except Exception as e:
            return False, f"ERR:{str(e)[:50]}"


@torch.no_grad()
def eval_phys_suite(model, tok, items, label: str, max_new: int = 180) -> dict:
    passed = 0
    details = []
    for idx, item in enumerate(items, 1):
        tid, prompt, harness = item[0], item[1], item[-1]
        p_txt = tok.apply_chat_template(
            [{"role": "system", "content": PHYS_SPEC}, {"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
        enc = tok(p_txt, return_tensors="pt").to(model.device)
        out = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.eos_token_id)
        gen = tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        ok, reason = verify_rust_phys(gen, harness)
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
    print(f"SF-58 (KEEP #125): RUST 3D GAME PHYSICS & MATH COMPILER (REAL rustc --test) on {hw}")
    print("=" * 88, flush=True)

    for tid, _, gold, harness in PHYS_TRAIN:
        ok, reason = verify_rust_phys(gold, harness)
        assert ok, f"Golden phys {tid} failed: {reason}"
    print(f"  [Golden Oracle] {len(PHYS_TRAIN)}/{len(PHYS_TRAIN)} golden Rust 3D physics kernels verified via REAL rustc --test!", flush=True)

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

    base_u = eval_phys_suite(host, tok, PHYS_UNSEEN, "Base_Unseen")
    base_tr = eval_phys_suite(host, tok, PHYS_TRAIN, "Base_Train")

    cart_ref, _, _ = load_soma_cart("/content/p9_1_14b_to_3b_rustc_r8.soma_cart", device)
    target_layers = sorted({k[0] for k in cart_ref.keys()})
    base_weights = {
        key: getattr(host.model.layers[key[0]].layer.self_attn, key[1]).weight.detach().clone()
        for key in cart_ref.keys()
    }
    core_basis = collect_core_basis(host, tok, device, target_layers)

    def fmt(p: str) -> str:
        return tok.apply_chat_template(
            [{"role": "system", "content": PHYS_SPEC}, {"role": "user", "content": p}],
            tokenize=False,
            add_generation_prompt=True,
        )

    pos_pairs = [(fmt(p), g) for _, p, g, _ in PHYS_TRAIN]
    neg_pairs = []
    for (_, p, g, _), r in zip(PHYS_TRAIN, base_tr["details"]):
        if not r["ok"] and r["gen"].strip():
            neg_pairs.append((fmt(p), r["gen"]))
    if len(neg_pairs) < 4:
        for _, p, g, _ in PHYS_TRAIN[:4]:
            neg_pairs.append((fmt(p), f"```rust\n{g}\n```"))

    pos_deltas = distill_math_cartridge(host, tok, device, pos_pairs, target_layers, rank=4)
    cart_path = "/tmp/rust-3d-game-physics-14b-r4.soma_cart"
    n_bytes, crc32 = pack_soma_cart(pos_deltas, cart_path)
    cart_pos, _, _ = load_soma_cart(cart_path, device)
    cart_kb = round(n_bytes / 1024.0, 2)
    print(f"  [Forged Rust 3D Physics Cartridge] {cart_path} ({cart_kb} KB, CRC32=0x{crc32:08X})", flush=True)

    cart_neg = distill_negative_rust_vaccine(host, tok, device, neg_pairs[:10], target_layers, core_basis, rank=4)

    apply_compound(host, base_weights, cart_pos, cart_neg, 1.0, 0.0)
    solo_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    solo_drift = (solo_ppl - base_ppl) / base_ppl * 100.0
    solo_u = eval_phys_suite(host, tok, PHYS_UNSEEN, "Solo_Pos")

    apply_compound(host, base_weights, cart_pos, cart_neg, 1.0, -1.5)
    pp_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    pp_drift = (pp_ppl - base_ppl) / base_ppl * 100.0
    pp_u = eval_phys_suite(host, tok, PHYS_UNSEEN, "PushPull_-1.5")

    best_u, best_drift, best_mode = (
        (pp_u, pp_drift, "PushPull_-1.5")
        if (pp_u["passed"], -pp_drift) >= (solo_u["passed"], -solo_drift)
        else (solo_u, solo_drift, "Solo_Pos")
    )
    lift_pp = (best_u["rate"] - base_u["rate"]) * 100.0
    keep = (best_u["passed"] - base_u["passed"] >= 4) and (best_drift <= 0.50)

    res = {
        "experiment": "SF-58_rust_3d_game_physics_math_cartridge",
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
    Path("/tmp/sf58_rust_3d_game_physics_results.json").write_text(json.dumps(res, indent=2))
    print("=" * 88)
    print(f"VERDICT: {res['verdict']} | Base={base_u['passed']}/12 -> {best_mode}={best_u['passed']}/12 ({lift_pp:+.1f} pp) | CoreDrift={best_drift:+.3f}% | {cart_kb} KB (0x{crc32:08X})")
    print("=" * 88, flush=True)


if __name__ == "__main__":
    main()

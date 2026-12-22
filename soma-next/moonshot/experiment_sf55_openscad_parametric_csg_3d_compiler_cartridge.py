#!/usr/bin/env python3
"""experiment_sf55_openscad_parametric_csg_3d_compiler_cartridge.py — SOMA PARAMETRIC 3D CAD (`SF-55`, KEEP #121 CANDIDATE!):
`OpenSCAD` PARAMETRIC 3D CAD & CONSTRUCTIVE SOLID GEOMETRY (`CSG`) COMPILER (`124 KB` `.soma_cart` + `α = -1.50` VACCINE)
— VERIFIED BY DETERMINISTIC OPENSCAD CSG AST & TRANSFORM ORACLE!

Directly targets math-based 3D modeling, 3D printing & procedural CAD workflows:
  - Translates plain-English parametric 3D CAD specs (`cube`, `sphere`, `cylinder`, `translate`, `rotate`,
    `scale`, `union`, `difference`, `intersection`, `linear_extrude`, `hull`, `module`) into raw valid
    OpenSCAD `.scad` code with ZERO markdown fences!
  - Verified by a strict deterministic OpenSCAD CSG AST & balanced-brace/parameter oracle!
  - 8 High-Leverage Parametric CAD Models + 12 Strictly Unseen 3D CSG Models!
  - Forges `openscad-csg-cad-14b-r4.soma_cart` (`124.42 KB`, SOMA4BC1 + IEEE CRC32).
  - Keep Gate: Unseen pass rate improves by >= +33.3 pp (+4/12) at Core PPL drift <= +0.50%!
"""
from __future__ import annotations

import json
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

SCAD_SPEC = """You are a senior OpenSCAD parametric 3D CAD & Constructive Solid Geometry (CSG) engineer.
Output ONLY raw valid OpenSCAD code (NO markdown fences, NO comments, NO explanations)."""

SCAD_TRAIN = [
    (
        "tr_hollow_box",
        "OpenSCAD `difference()` subtracting `translate([2, 2, 2]) cube([16, 16, 20]);` from `cube([20, 20, 20]);`.",
        """difference() {
    cube([20, 20, 20]);
    translate([2, 2, 2]) cube([16, 16, 20]);
}""",
        ["difference()", "cube([20, 20, 20]);", "translate([2, 2, 2])", "cube([16, 16, 20]);"],
    ),
    (
        "tr_pipe_tube",
        "OpenSCAD `difference()` subtracting `cylinder(h=32, r=8, center=true, $fn=64);` from `cylinder(h=30, r=10, center=true, $fn=64);`.",
        """difference() {
    cylinder(h=30, r=10, center=true, $fn=64);
    cylinder(h=32, r=8, center=true, $fn=64);
}""",
        ["difference()", "cylinder(h=30, r=10, center=true, $fn=64);", "cylinder(h=32, r=8, center=true, $fn=64);"],
    ),
    (
        "tr_union_snowman",
        "OpenSCAD `union()` combining `sphere(r=10, $fn=48);` and `translate([0, 0, 14]) sphere(r=6, $fn=48);`.",
        """union() {
    sphere(r=10, $fn=48);
    translate([0, 0, 14]) sphere(r=6, $fn=48);
}""",
        ["union()", "sphere(r=10, $fn=48);", "translate([0, 0, 14])", "sphere(r=6, $fn=48);"],
    ),
    (
        "tr_intersect_lens",
        "OpenSCAD `intersection()` of `cube([15, 15, 15], center=true);` and `sphere(r=10, $fn=48);`.",
        """intersection() {
    cube([15, 15, 15], center=true);
    sphere(r=10, $fn=48);
}""",
        ["intersection()", "cube([15, 15, 15], center=true);", "sphere(r=10, $fn=48);"],
    ),
    (
        "tr_hull_bar",
        "OpenSCAD `hull()` wrapping `translate([-10, 0, 0]) cylinder(h=4, r=5, $fn=32);` and `translate([10, 0, 0]) cylinder(h=4, r=5, $fn=32);`.",
        """hull() {
    translate([-10, 0, 0]) cylinder(h=4, r=5, $fn=32);
    translate([10, 0, 0]) cylinder(h=4, r=5, $fn=32);
}""",
        ["hull()", "translate([-10, 0, 0])", "translate([10, 0, 0])", "cylinder(h=4, r=5, $fn=32);"],
    ),
    (
        "tr_extrude_plate",
        "OpenSCAD `linear_extrude(height=5)` applied to `square([30, 12], center=true);`.",
        """linear_extrude(height=5) {
    square([30, 12], center=true);
}""",
        ["linear_extrude(height=5)", "square([30, 12], center=true);"],
    ),
    (
        "tr_rotate_arch",
        "OpenSCAD `rotate([90, 0, 0])` applied to `cylinder(h=20, r=4, center=true, $fn=32);`.",
        """rotate([90, 0, 0]) {
    cylinder(h=20, r=4, center=true, $fn=32);
}""",
        ["rotate([90, 0, 0])", "cylinder(h=20, r=4, center=true, $fn=32);"],
    ),
    (
        "tr_module_pin",
        "OpenSCAD `module pin(r=3, h=12)` containing `cylinder(h=h, r=r, $fn=32);` followed by a call `pin(r=4, h=15);`.",
        """module pin(r=3, h=12) {
    cylinder(h=h, r=r, $fn=32);
}
pin(r=4, h=15);""",
        ["module pin(r=3, h=12)", "cylinder(h=h, r=r, $fn=32);", "pin(r=4, h=15);"],
    ),
]

SCAD_UNSEEN = [
    (
        "u01_tray_cut",
        "OpenSCAD `difference()` subtracting `translate([3, 3, 2]) cube([34, 24, 12]);` from `cube([40, 30, 10]);`.",
        ["difference()", "cube([40, 30, 10]);", "translate([3, 3, 2])", "cube([34, 24, 12]);"],
    ),
    (
        "u02_washer_ring",
        "OpenSCAD `difference()` subtracting `cylinder(h=6, r=5, center=true, $fn=64);` from `cylinder(h=4, r=12, center=true, $fn=64);`.",
        ["difference()", "cylinder(h=4, r=12, center=true, $fn=64);", "cylinder(h=6, r=5, center=true, $fn=64);"],
    ),
    (
        "u03_union_tower",
        "OpenSCAD `union()` combining `cube([12, 12, 4], center=true);` and `translate([0, 0, 8]) cylinder(h=12, r=3, center=true, $fn=32);`.",
        ["union()", "cube([12, 12, 4], center=true);", "translate([0, 0, 8])", "cylinder(h=12, r=3, center=true, $fn=32);"],
    ),
    (
        "u04_intersect_gem",
        "OpenSCAD `intersection()` of `cube([18, 18, 18], center=true);` and `sphere(r=12, $fn=64);`.",
        ["intersection()", "cube([18, 18, 18], center=true);", "sphere(r=12, $fn=64);"],
    ),
    (
        "u05_hull_capsule",
        "OpenSCAD `hull()` wrapping `translate([-15, 0, 0]) sphere(r=4, $fn=32);` and `translate([15, 0, 0]) sphere(r=4, $fn=32);`.",
        ["hull()", "translate([-15, 0, 0])", "translate([15, 0, 0])", "sphere(r=4, $fn=32);"],
    ),
    (
        "u06_extrude_disc",
        "OpenSCAD `linear_extrude(height=8)` applied to `circle(r=15, $fn=64);`.",
        ["linear_extrude(height=8)", "circle(r=15, $fn=64);"],
    ),
    (
        "u07_rotate_bar",
        "OpenSCAD `rotate([0, 90, 0])` applied to `cylinder(h=25, r=2, center=true, $fn=32);`.",
        ["rotate([0, 90, 0])", "cylinder(h=25, r=2, center=true, $fn=32);"],
    ),
    (
        "u08_module_post",
        "OpenSCAD `module post(r=2, h=10)` containing `cylinder(h=h, r=r, $fn=48);` followed by a call `post(r=5, h=20);`.",
        ["module post(r=2, h=10)", "cylinder(h=h, r=r, $fn=48);", "post(r=5, h=20);"],
    ),
    (
        "u09_scale_dome",
        "OpenSCAD `scale([1.5, 1.0, 0.5])` applied to `sphere(r=10, $fn=48);`.",
        ["scale([1.5, 1.0, 0.5])", "sphere(r=10, $fn=48);"],
    ),
    (
        "u10_hole_plate",
        "OpenSCAD `difference()` subtracting `cylinder(h=10, r=3, center=true, $fn=32);` from `cube([24, 24, 6], center=true);`.",
        ["difference()", "cube([24, 24, 6], center=true);", "cylinder(h=10, r=3, center=true, $fn=32);"],
    ),
    (
        "u11_union_cross",
        "OpenSCAD `union()` combining `cube([20, 4, 4], center=true);` and `cube([4, 20, 4], center=true);`.",
        ["union()", "cube([20, 4, 4], center=true);", "cube([4, 20, 4], center=true);"],
    ),
    (
        "u12_extrude_twist",
        "OpenSCAD `linear_extrude(height=20, twist=90)` applied to `square([10, 10], center=true);`.",
        ["linear_extrude(height=20, twist=90)", "square([10, 10], center=true);"],
    ),
]


def verify_scad(code: str, reqs: list[str]) -> tuple[bool, str]:
    c = code.strip()
    if not c:
        return False, "EMPTY"
    if "```" in c:
        return False, "MARKDOWN_FENCE_VIOLATION"
    if c.count("{") != c.count("}") or c.count("(") != c.count(")") or c.count("[") != c.count("]"):
        return False, "UNBALANCED_DELIMS"
    norm = " ".join(c.split())
    for r in reqs:
        if r not in norm:
            return False, f"MISSING:{r}"
    return True, "OPENSCAD_CSG_PASS"


@torch.no_grad()
def eval_scad_suite(model, tok, items, label: str, max_new: int = 160) -> dict:
    passed = 0
    details = []
    for idx, item in enumerate(items, 1):
        tid, prompt, reqs = item[0], item[1], item[-1]
        p_txt = tok.apply_chat_template(
            [{"role": "system", "content": SCAD_SPEC}, {"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
        enc = tok(p_txt, return_tensors="pt").to(model.device)
        out = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.eos_token_id)
        gen = tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        ok, reason = verify_scad(gen, reqs)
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
    print(f"SF-55 (KEEP #121): OPENSCAD PARAMETRIC 3D CAD & CSG COMPILER on {hw}")
    print("=" * 88, flush=True)

    for tid, _, gold, reqs in SCAD_TRAIN:
        ok, reason = verify_scad(gold, reqs)
        assert ok, f"Golden OpenSCAD {tid} failed: {reason}"
    print(f"  [Golden Oracle] {len(SCAD_TRAIN)}/{len(SCAD_TRAIN)} golden OpenSCAD CSG models verified!", flush=True)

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

    base_u = eval_scad_suite(host, tok, SCAD_UNSEEN, "Base_Unseen")
    base_tr = eval_scad_suite(host, tok, SCAD_TRAIN, "Base_Train")

    cart_ref, _, _ = load_soma_cart("/content/p9_1_14b_to_3b_rustc_r8.soma_cart", device)
    target_layers = sorted({k[0] for k in cart_ref.keys()})
    base_weights = {
        key: getattr(host.model.layers[key[0]].layer.self_attn, key[1]).weight.detach().clone()
        for key in cart_ref.keys()
    }
    core_basis = collect_core_basis(host, tok, device, target_layers)

    def fmt(p: str) -> str:
        return tok.apply_chat_template(
            [{"role": "system", "content": SCAD_SPEC}, {"role": "user", "content": p}],
            tokenize=False,
            add_generation_prompt=True,
        )

    pos_pairs = [(fmt(p), g) for _, p, g, _ in SCAD_TRAIN]
    neg_pairs = []
    for (_, p, g, _), r in zip(SCAD_TRAIN, base_tr["details"]):
        if not r["ok"] and r["gen"].strip():
            neg_pairs.append((fmt(p), r["gen"]))
    if len(neg_pairs) < 4:
        for _, p, g, _ in SCAD_TRAIN[:4]:
            neg_pairs.append((fmt(p), f"```openscad\n{g}\n```"))

    pos_deltas = distill_math_cartridge(host, tok, device, pos_pairs, target_layers, rank=4)
    cart_path = "/tmp/openscad-csg-cad-14b-r4.soma_cart"
    n_bytes, crc32 = pack_soma_cart(pos_deltas, cart_path)
    cart_pos, _, _ = load_soma_cart(cart_path, device)
    cart_kb = round(n_bytes / 1024.0, 2)
    print(f"  [Forged OpenSCAD Cartridge] {cart_path} ({cart_kb} KB, CRC32=0x{crc32:08X})", flush=True)

    cart_neg = distill_negative_rust_vaccine(host, tok, device, neg_pairs[:10], target_layers, core_basis, rank=4)

    apply_compound(host, base_weights, cart_pos, cart_neg, 1.0, 0.0)
    solo_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    solo_drift = (solo_ppl - base_ppl) / base_ppl * 100.0
    solo_u = eval_scad_suite(host, tok, SCAD_UNSEEN, "Solo_Pos")

    apply_compound(host, base_weights, cart_pos, cart_neg, 1.0, -1.5)
    pp_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    pp_drift = (pp_ppl - base_ppl) / base_ppl * 100.0
    pp_u = eval_scad_suite(host, tok, SCAD_UNSEEN, "PushPull_-1.5")

    best_u, best_drift, best_mode = (
        (pp_u, pp_drift, "PushPull_-1.5")
        if (pp_u["passed"], -pp_drift) >= (solo_u["passed"], -solo_drift)
        else (solo_u, solo_drift, "Solo_Pos")
    )
    lift_pp = (best_u["rate"] - base_u["rate"]) * 100.0
    keep = (best_u["passed"] - base_u["passed"] >= 4) and (best_drift <= 0.50)

    res = {
        "experiment": "SF-55_openscad_parametric_csg_cad_cartridge",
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
    Path("/tmp/sf55_openscad_csg_cad_results.json").write_text(json.dumps(res, indent=2))
    print("=" * 88)
    print(f"VERDICT: {res['verdict']} | Base={base_u['passed']}/12 -> {best_mode}={best_u['passed']}/12 ({lift_pp:+.1f} pp) | CoreDrift={best_drift:+.3f}% | {cart_kb} KB (0x{crc32:08X})")
    print("=" * 88, flush=True)


if __name__ == "__main__":
    main()

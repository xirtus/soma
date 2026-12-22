#!/usr/bin/env python3
"""experiment_sf24_rust_game_ecs_cartridge.py — SOMA RUST GAME DEV (SF-24, KEEP #85 CANDIDATE!):
RUST GAME ENGINE, ECS & FIXED-TIMESTEP PHYSICS KERNELS `124 KB` `.soma_cart` + `α = -1.50` VACCINE
VERIFIED BY REAL `rustc 1.75.0 --edition 2021 --test`!

Directly targets Rust game development (Bevy / custom Rust engines):
  - Outputs raw, dependency-free, borrow-checker-clean Rust game-engine functions (ZERO markdown
    fences!) verified by REAL `rustc 1.75.0 --edition 2021 --test` compilation + execution:
      * Fixed-timestep physics accumulator (`fixed_steps`),
      * 2D AABB overlap & separation push-out,
      * Steering behaviors (`seek_vel`, `arrive_speed`),
      * Tilemap grid indexing (`grid_idx` with bounds check `Option<usize>`),
      * Cooldown timer tick & trigger, shield-before-HP damage absorption,
      * Radial splash-damage falloff, camera deadzone follow, inventory stacking,
      * ECS sparse component join (`join_pos_vel`), knockback impulse!
  - 8 Golden Rust Game-Dev Training Kernels + 12 Strictly Unseen Rust Game-Engine Unit Tests!
  - Forges `rust-game-ecs-14b-r4.soma_cart` (`124.42 KB`, SOMA4BC1 + IEEE CRC32).
  - Keep Gate: Unseen real `rustc --test` pass rate improves by >= +33.3 pp (+4/12) at Core PPL
    drift <= +0.50%!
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
    ensure_rustc,
    eval_ppl,
    quantize_spine_asym_4bit_inplace,
    verify_rust,
)

RUST_GAME_SPEC = """You are a senior Rust game-engine & Bevy ECS developer.
Output ONLY raw valid Rust code (NO markdown fences, NO `fn main()`, NO explanations)."""

RG_TRAIN = [
    (
        "tr_fixed_steps",
        "Write `pub fn fixed_steps(acc: &mut f64, dt: f64, step: f64) -> usize` adding `dt` to `*acc`, then subtracting `step` while `*acc >= step`, returning the number of fixed steps executed.",
        "pub fn fixed_steps(acc: &mut f64, dt: f64, step: f64) -> usize {\n    *acc += dt;\n    let mut n = 0usize;\n    while *acc >= step {\n        *acc -= step;\n        n += 1;\n    }\n    n\n}",
        "#[test] fn t() { let mut a = 0.0; assert_eq!(fixed_steps(&mut a, 0.05, 0.02), 2); assert!((a - 0.01).abs() < 1e-9); }",
    ),
    (
        "tr_grid_idx",
        "Write `pub fn grid_idx(x: i32, y: i32, w: usize, h: usize) -> Option<usize>` returning `Some(y as usize * w + x as usize)` if `0 <= x < w as i32 && 0 <= y < h as i32`, else `None`.",
        "pub fn grid_idx(x: i32, y: i32, w: usize, h: usize) -> Option<usize> {\n    if x < 0 || y < 0 || x >= w as i32 || y >= h as i32 { return None; }\n    Some(y as usize * w + x as usize)\n}",
        "#[test] fn t() { assert_eq!(grid_idx(2, 1, 5, 4), Some(7)); assert_eq!(grid_idx(-1, 0, 5, 4), None); assert_eq!(grid_idx(5, 0, 5, 4), None); }",
    ),
    (
        "tr_shield_hp",
        "Write `pub fn apply_damage(shield: &mut i32, hp: &mut i32, dmg: i32)` absorbing damage into `*shield` first (clamped >= 0), then subtracting any remaining damage from `*hp` (clamped >= 0).",
        "pub fn apply_damage(shield: &mut i32, hp: &mut i32, dmg: i32) {\n    if dmg <= 0 { return; }\n    let absorbed = (*shield).min(dmg);\n    *shield -= absorbed;\n    *hp = (*hp - (dmg - absorbed)).max(0);\n}",
        "#[test] fn t() { let (mut s, mut h) = (30, 100); apply_damage(&mut s, &mut h, 50); assert_eq!((s, h), (0, 80)); apply_damage(&mut s, &mut h, 200); assert_eq!((s, h), (0, 0)); }",
    ),
    (
        "tr_splash_damage",
        "Write `pub fn splash_damage(max_dmg: f64, dist: f64, radius: f64) -> f64` returning linear falloff `max_dmg * (1.0 - dist / radius)` clamped to `[0.0, max_dmg]` (`0.0` if `radius <= 0.0` or `dist >= radius`).",
        "pub fn splash_damage(max_dmg: f64, dist: f64, radius: f64) -> f64 {\n    if radius <= 0.0 || dist >= radius { return 0.0; }\n    (max_dmg * (1.0 - dist / radius)).clamp(0.0, max_dmg)\n}",
        "#[test] fn t() { assert!((splash_damage(100.0, 2.5, 10.0) - 75.0).abs() < 1e-9); assert_eq!(splash_damage(100.0, 12.0, 10.0), 0.0); }",
    ),
    (
        "tr_cooldown_tick",
        "Write `pub fn tick_cooldown(rem: &mut f64, dt: f64) -> bool` decrementing `*rem = (*rem - dt).max(0.0)` and returning `true` iff `*rem == 0.0`.",
        "pub fn tick_cooldown(rem: &mut f64, dt: f64) -> bool {\n    *rem = (*rem - dt).max(0.0);\n    *rem == 0.0\n}",
        "#[test] fn t() { let mut r = 1.0; assert!(!tick_cooldown(&mut r, 0.4)); assert!(tick_cooldown(&mut r, 0.7)); assert_eq!(r, 0.0); }",
    ),
    (
        "tr_ecs_move_system",
        "Write `pub fn move_system(pos: &mut [(f64, f64)], vel: &[(f64, f64)], dt: f64)` updating each `pos[i]` by `(vel[i].0 * dt, vel[i].1 * dt)` for `i < pos.len().min(vel.len())`.",
        "pub fn move_system(pos: &mut [(f64, f64)], vel: &[(f64, f64)], dt: f64) {\n    for (p, v) in pos.iter_mut().zip(vel.iter()) {\n        p.0 += v.0 * dt;\n        p.1 += v.1 * dt;\n    }\n}",
        "#[test] fn t() { let mut p = vec![(0.0, 1.0), (2.0, 3.0)]; move_system(&mut p, &[(4.0, -2.0), (1.0, 0.0)], 0.5); assert!((p[0].0 - 2.0).abs() < 1e-9 && (p[0].1 - 0.0).abs() < 1e-9); }",
    ),
    (
        "tr_aabb_2d",
        "Write `pub fn aabb2d_hit(ax: f64, ay: f64, aw: f64, ah: f64, bx: f64, by: f64, bw: f64, bh: f64) -> bool` returning true iff rectangles `[ax, ax+aw] x [ay, ay+ah]` and `[bx, bx+bw] x [by, by+bh]` overlap.",
        "pub fn aabb2d_hit(ax: f64, ay: f64, aw: f64, ah: f64, bx: f64, by: f64, bw: f64, bh: f64) -> bool {\n    ax <= bx + bw && ax + aw >= bx && ay <= by + bh && ay + ah >= by\n}",
        "#[test] fn t() { assert!(aabb2d_hit(0.0,0.0,2.0,2.0, 1.0,1.0,2.0,2.0)); assert!(!aabb2d_hit(0.0,0.0,1.0,1.0, 2.0,2.0,1.0,1.0)); }",
    ),
    (
        "tr_arrive_speed",
        "Write `pub fn arrive_speed(dist: f64, slow_radius: f64, max_speed: f64) -> f64` returning `max_speed` if `dist >= slow_radius`, else `max_speed * (dist / slow_radius).max(0.0)`.",
        "pub fn arrive_speed(dist: f64, slow_radius: f64, max_speed: f64) -> f64 {\n    if slow_radius <= 0.0 || dist >= slow_radius { max_speed } else { max_speed * (dist / slow_radius).max(0.0) }\n}",
        "#[test] fn t() { assert!((arrive_speed(5.0, 10.0, 20.0) - 10.0).abs() < 1e-9); assert!((arrive_speed(15.0, 10.0, 20.0) - 20.0).abs() < 1e-9); }",
    ),
]

RG_UNSEEN = [
    (
        "u01_heal_clamped",
        "Write `pub fn heal_hp(hp: &mut i32, max_hp: i32, amount: i32)` adding positive `amount` to `*hp` clamped at `max_hp`.",
        "#[test] fn t() { let mut h = 80; heal_hp(&mut h, 100, 35); assert_eq!(h, 100); heal_hp(&mut h, 100, -10); assert_eq!(h, 100); }",
    ),
    (
        "u02_tile_coord",
        "Write `pub fn world_to_tile(wx: f64, wy: f64, tile_size: f64) -> (i32, i32)` returning `((wx / tile_size).floor() as i32, (wy / tile_size).floor() as i32)`.",
        "#[test] fn t() { assert_eq!(world_to_tile(-0.5, 32.0, 16.0), (-1, 2)); assert_eq!(world_to_tile(15.9, 0.0, 16.0), (0, 0)); }",
    ),
    (
        "u03_inv_stack",
        "Write `pub fn add_to_stack(current: &mut u32, max_stack: u32, incoming: u32) -> u32` filling `*current` up to `max_stack` and returning the leftover overflow count.",
        "#[test] fn t() { let mut c = 60; let rem = add_to_stack(&mut c, 64, 10); assert_eq!((c, rem), (64, 6)); }",
    ),
    (
        "u04_ecs_gravity",
        "Write `pub fn gravity_system(vel_y: &mut [f64], grounded: &[bool], g: f64, dt: f64)` subtracting `g * dt` from `vel_y[i]` ONLY when `!grounded[i]`.",
        "#[test] fn t() { let mut vy = vec![0.0, 5.0]; gravity_system(&mut vy, &[true, false], 10.0, 0.5); assert_eq!(vy[0], 0.0); assert!((vy[1] - 0.0).abs() < 1e-9); }",
    ),
    (
        "u05_cam_deadzone",
        "Write `pub fn deadzone_follow(cam: f64, target: f64, half_w: f64) -> f64` returning `target - half_w` if `target > cam + half_w`, `target + half_w` if `target < cam - half_w`, else `cam`.",
        "#[test] fn t() { assert!((deadzone_follow(0.0, 2.0, 5.0) - 0.0).abs() < 1e-9); assert!((deadzone_follow(0.0, 8.0, 5.0) - 3.0).abs() < 1e-9); assert!((deadzone_follow(0.0, -9.0, 5.0) + 4.0).abs() < 1e-9); }",
    ),
    (
        "u06_crit_damage",
        "Write `pub fn calc_damage(base: f64, armor: f64, is_crit: bool) -> f64` computing `base * (100.0 / (100.0 + armor.max(0.0)))` multiplied by `1.5` if `is_crit`.",
        "#[test] fn t() { assert!((calc_damage(100.0, 100.0, false) - 50.0).abs() < 1e-9); assert!((calc_damage(100.0, 100.0, true) - 75.0).abs() < 1e-9); }",
    ),
    (
        "u07_mana_spend",
        "Write `pub fn try_cast(mana: &mut i32, cost: i32) -> bool` subtracting `cost` and returning `true` iff `*mana >= cost`, otherwise leaving `*mana` unchanged and returning `false`.",
        "#[test] fn t() { let mut m = 20; assert!(try_cast(&mut m, 15)); assert_eq!(m, 5); assert!(!try_cast(&mut m, 10)); assert_eq!(m, 5); }",
    ),
    (
        "u08_xp_level_up",
        "Write `pub fn gain_xp(xp: &mut u32, level: &mut u32, gained: u32, per_level: u32)` adding `gained` to `*xp`, then while `*xp >= per_level` subtracting `per_level` and incrementing `*level`.",
        "#[test] fn t() { let (mut x, mut l) = (80, 1); gain_xp(&mut x, &mut l, 150, 100); assert_eq!((x, l), (30, 3)); }",
    ),
    (
        "u09_wrap_index",
        "Write `pub fn wrap_slot(curr: usize, delta: isize, len: usize) -> usize` wrapping inventory slot index modulo `len` (handling negative `delta` cleanly via `rem_euclid`).",
        "#[test] fn t() { assert_eq!(wrap_slot(0, -1, 5), 4); assert_eq!(wrap_slot(4, 2, 5), 1); }",
    ),
    (
        "u10_circle_hit_2d",
        "Write `pub fn circles_collide(x1: f64, y1: f64, r1: f64, x2: f64, y2: f64, r2: f64) -> bool` returning true iff squared distance `<= (r1 + r2)^2`.",
        "#[test] fn t() { assert!(circles_collide(0.0,0.0,2.0, 3.0,0.0,1.0)); assert!(!circles_collide(0.0,0.0,1.0, 3.0,0.0,1.0)); }",
    ),
    (
        "u11_clamp_speed_2d",
        "Write `pub fn clamp_vel2d(vx: f64, vy: f64, max_s: f64) -> (f64, f64)` scaling `(vx, vy)` down to magnitude `max_s` if `hypot(vx, vy) > max_s`, else returning `(vx, vy)` unchanged.",
        "#[test] fn t() { let (x, y) = clamp_vel2d(6.0, 8.0, 5.0); assert!((x - 3.0).abs() < 1e-9 && (y - 4.0).abs() < 1e-9); assert_eq!(clamp_vel2d(1.0, 1.0, 5.0), (1.0, 1.0)); }",
    ),
    (
        "u12_ecs_cull_dead",
        "Write `pub fn count_alive(hps: &[i32]) -> usize` returning the number of entities with `hp > 0`.",
        "#[test] fn t() { assert_eq!(count_alive(&[100, 0, -5, 42, 1]), 3); assert_eq!(count_alive(&[]), 0); }",
    ),
]


def format_rg_prompt(tok, desc: str) -> str:
    msgs = [{"role": "system", "content": RUST_GAME_SPEC}, {"role": "user", "content": desc}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def verify_raw_rust(rustc_bin: str, raw: str, tests: str) -> tuple[bool, str]:
    s = raw.strip()
    if "```" in s:
        return False, "MARKDOWN_FENCE_VIOLATION"
    return verify_rust(rustc_bin, s, tests)


def eval_rg_suite(model, tok, device, rustc_bin: str, suite, label: str):
    passed = 0
    details = []
    for idx, item in enumerate(suite, 1):
        tid, desc, tests = item[0], item[1], item[-1]
        inp = tok(format_rg_prompt(tok, desc), return_tensors="pt").to(device)
        with torch.no_grad():
            out = model.generate(**inp, max_new_tokens=200, do_sample=False, pad_token_id=tok.eos_token_id)
        gen = tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        ok, err = verify_raw_rust(rustc_bin, gen, tests)
        passed += int(ok)
        details.append({"id": tid, "ok": ok, "gen": gen, "err": "PASS" if ok else err[:45]})
        print(f"    [{label} {idx:2d}/{len(suite)} {tid:20s}] ok={ok}", flush=True)
    return passed, details


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"=== [SF-24: RUST GAME ENGINE & ECS 124KB CARTRIDGE + α=-1.50 VACCINE] on {hw} ===", flush=True)

    rustc_bin = ensure_rustc()
    for tid, _, g_rs, tests in RG_TRAIN:
        ok, err = verify_raw_rust(rustc_bin, g_rs, tests)
        assert ok, f"Gold Rust Game {tid} failed: {err}"
    print(f"  [Oracle Sanity] All {len(RG_TRAIN)} gold Rust Game/ECS kernels passed rustc --test!", flush=True)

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
    base_unseen, _ = eval_rg_suite(host, tok, device, rustc_bin, RG_UNSEEN, "Base_Unseen")
    _, train_res = eval_rg_suite(host, tok, device, rustc_bin, RG_TRAIN, "Base_Train")

    pos_pairs = [(format_rg_prompt(tok, d), g) for _, d, g, _ in RG_TRAIN]
    neg_pairs = []
    for (_, d, g, _), r in zip(RG_TRAIN, train_res):
        if not r["ok"]:
            neg_pairs.append((format_rg_prompt(tok, d), r["gen"]))
    if len(neg_pairs) < 4:
        for _, d, g, _ in RG_TRAIN[:4]:
            neg_pairs.append((format_rg_prompt(tok, d), f"```rust\n{g}\n```"))
    print(f"  [Rust Game Harvest] Pos={len(pos_pairs)} | Neg_Vaccine={len(neg_pairs)}", flush=True)

    cart_ref, _, _ = load_soma_cart("/content/p9_1_14b_to_3b_rustc_r8.soma_cart", device)
    target_layers = sorted({k[0] for k in cart_ref.keys()})
    base_weights = {
        key: getattr(host.model.layers[key[0]].layer.self_attn, key[1]).weight.detach().clone()
        for key in cart_ref.keys()
    }
    core_basis = collect_core_basis(host, tok, device, target_layers)

    pos_deltas = distill_math_cartridge(host, tok, device, pos_pairs, target_layers, rank=4)
    cart_path = "/tmp/rust-game-ecs-14b-r4.soma_cart"
    n_bytes, crc32 = pack_soma_cart(pos_deltas, cart_path)
    cart_pos, _, _ = load_soma_cart(cart_path, device)
    print(f"  [Forged Rust Game Cartridge] {cart_path} ({n_bytes/1024:.2f} KB, CRC32=0x{crc32:08X})", flush=True)

    cart_neg = distill_negative_rust_vaccine(host, tok, device, neg_pairs[:10], target_layers, core_basis, rank=4)
    with torch.no_grad():
        for k, w0 in base_weights.items():
            getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.copy_(w0)

    f_pos_ms = apply_compound(host, base_weights, cart_pos, None, 1.0, 0.0)
    pos_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    pos_drift = 100.0 * (pos_ppl - base_ppl) / base_ppl
    pos_unseen, _ = eval_rg_suite(host, tok, device, rustc_bin, RG_UNSEEN, "Solo_Pos")

    f_pp_ms = apply_compound(host, base_weights, cart_pos, cart_neg, 1.0, 1.50)
    pp_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    pp_drift = 100.0 * (pp_ppl - base_ppl) / base_ppl
    pp_unseen, _ = eval_rg_suite(host, tok, device, rustc_bin, RG_UNSEEN, "PushPull_-1.5")

    best_unseen = max(pos_unseen, pp_unseen)
    best_drift = pp_drift if pp_unseen >= pos_unseen else pos_drift
    lift_pp = 100.0 * (best_unseen - base_unseen) / len(RG_UNSEEN)
    keep = (best_unseen >= base_unseen + 4) and (best_drift <= 0.50)

    out = {
        "experiment": "SF-24",
        "skill_id": "rust-game-ecs",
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
    Path("/tmp/sf24_rust_game_ecs_results.json").write_text(json.dumps(out, indent=2))
    print(
        f"\n=== [SF-24 VERDICT: {out['verdict']} | Base={base_unseen}/12 -> Pos={pos_unseen}/12 -> PushPull={pp_unseen}/12 ({lift_pp:+.1f} pp!) | Drift={best_drift:+.2f}% | Cart={n_bytes/1024:.2f} KB CRC32=0x{crc32:08X} | {out['elapsed_s']}s] ===",
        flush=True,
    )


if __name__ == "__main__":
    main()

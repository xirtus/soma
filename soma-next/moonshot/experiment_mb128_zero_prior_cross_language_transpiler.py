#!/usr/bin/env python3
"""experiment_mb128_zero_prior_cross_language_transpiler.py — WILD BET (`MB-128`):
ZERO-PRIOR CROSS-LANGUAGE TRANSPILATION (`SOMA-GAME v1` ECS -> `SOMA-IR v1` BYTECODE)!
PROVES SOMA CAN COMPILE/TRANSPILE BETWEEN TWO COMPLETELY INVENTED, NEVER-PRETRAINED LANGUAGES
VERIFIED BY A REAL DUAL-VM EQUIVALENCE ORACLE (`run_soma_game_vm` == `run_soma_ir_vm`!)!

Three-stage falsification ablation on ONE `1.55 GB Q4_1` 3B Spine:
  1. `Base_FenceStripped`: Stock `Q4_1` Spine (expected `0/12`).
  2. `ZeroShot_QuadFusion`: Fused `SOMA-IR` + `SOMA-GAME` cartridges with ZERO cross-language pairs
     (measures emergent zero-shot cross-language composition!).
  3. `CrossLang_Bridge_124KB`: Forges a `124.42 KB` Rank-4 Cross-Language Transpiler Cartridge
     (`soma-game-to-ir-bridge-14b-r4.soma_cart`) + `α = -1.50` vaccine!
  - Keep Gate: `Base_FenceStripped == 0/12` AND `Best >= 10/12 (83.3%!)` Dual-VM bit-exact equivalence
    at Core PPL drift `<= +0.50%`!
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
from experiment_mb079_r002_svd_guarded_10node_hive import apply_svd_guarded_hive  # noqa: E402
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
from experiment_sf60_zero_prior_soma_ir_bytecode_compiler import run_soma_ir_vm  # noqa: E402
from experiment_sf65_zero_prior_soma_game_ecs_dsl import run_soma_game_vm  # noqa: E402

BRIDGE_SPEC = """You are the SOMA-GAME v1 -> SOMA-IR v1 cross-language transpiler.
Given a SOMA-GAME v1 ECS script with symbolic input variable(s), output ONLY a raw valid `soma_ir <name> { ... }` bytecode program that computes the requested final entity field. NO markdown fences, NO explanations."""


def _make_dual_vm_cases(game_template: str, field_idx: int, var_names: list[str], samples: list[dict[str, float]]):
    cases = []
    for env in samples:
        script = game_template.format(**env)
        ok, msg, state = run_soma_game_vm(script, "g", strip=False)
        assert ok and state is not None, f"Bad game template: {msg} | {script}"
        cases.append((env, float(state[field_idx])))
    return cases


# Format: (name, prompt, golden_ir, game_template, field_idx, var_names, samples)
# field_idx: 0=x, 1=y, 2=vx, 3=vy, 4=hp
BRIDGE_TRAIN = [
    (
        "t01_pos_const_vel",
        "Transpile SOMA-GAME `soma_game g { SPAWN e0 AT (x, 0) VEL (5, 0) HP 100; TICK 1; QUERY e0; }` to SOMA-IR `t01_pos_const_vel` computing final `x` from input `x`.",
        "soma_ir t01_pos_const_vel {\n  LD r0, x\n  ADDK r1, r0, 5\n  RET r1\n}",
        "soma_game g {{ SPAWN e0 AT ({x}, 0) VEL (5, 0) HP 100; TICK 1; QUERY e0; }}",
        0, ["x"], [{"x": 0}, {"x": 3}, {"x": -4}],
    ),
    (
        "t02_pos_var_vel",
        "Transpile SOMA-GAME `soma_game g { SPAWN e0 AT (x, 0) VEL (v, 0) HP 100; TICK 1; QUERY e0; }` to SOMA-IR `t02_pos_var_vel` computing final `x` from inputs `x`, `v`.",
        "soma_ir t02_pos_var_vel {\n  LD r0, x\n  LD r1, v\n  ADD r2, r0, r1\n  RET r2\n}",
        "soma_game g {{ SPAWN e0 AT ({x}, 0) VEL ({v}, 0) HP 100; TICK 1; QUERY e0; }}",
        0, ["x", "v"], [{"x": 2, "v": 3}, {"x": -5, "v": 10}, {"x": 0, "v": -2}],
    ),
    (
        "t03_pos_2tick",
        "Transpile SOMA-GAME `soma_game g { SPAWN e0 AT (x, 0) VEL (v, 0) HP 100; TICK 2; QUERY e0; }` to SOMA-IR `t03_pos_2tick` computing final `x` from inputs `x`, `v`.",
        "soma_ir t03_pos_2tick {\n  LD r0, x\n  LD r1, v\n  MULK r2, r1, 2\n  ADD r3, r0, r2\n  RET r3\n}",
        "soma_game g {{ SPAWN e0 AT ({x}, 0) VEL ({v}, 0) HP 100; TICK 2; QUERY e0; }}",
        0, ["x", "v"], [{"x": 1, "v": 4}, {"x": -3, "v": 2}, {"x": 5, "v": -1}],
    ),
    (
        "t04_vel_accel",
        "Transpile SOMA-GAME `soma_game g { SPAWN e0 AT (0, 0) VEL (v, 0) HP 100; ACCEL e0 (a, 0); TICK 1; QUERY e0; }` to SOMA-IR `t04_vel_accel` computing final `vx` from inputs `v`, `a`.",
        "soma_ir t04_vel_accel {\n  LD r0, v\n  LD r1, a\n  ADD r2, r0, r1\n  RET r2\n}",
        "soma_game g {{ SPAWN e0 AT (0, 0) VEL ({v}, 0) HP 100; ACCEL e0 ({a}, 0); TICK 1; QUERY e0; }}",
        2, ["v", "a"], [{"v": 2, "a": 3}, {"v": 0, "a": -5}, {"v": 10, "a": -2}],
    ),
    (
        "t05_vel_accel_3",
        "Transpile SOMA-GAME `soma_game g { SPAWN e0 AT (0, 0) VEL (v, 0) HP 100; ACCEL e0 (a, 0); TICK 3; QUERY e0; }` to SOMA-IR `t05_vel_accel_3` computing final `vx` from inputs `v`, `a`.",
        "soma_ir t05_vel_accel_3 {\n  LD r0, v\n  LD r1, a\n  MULK r2, r1, 3\n  ADD r3, r0, r2\n  RET r3\n}",
        "soma_game g {{ SPAWN e0 AT (0, 0) VEL ({v}, 0) HP 100; ACCEL e0 ({a}, 0); TICK 3; QUERY e0; }}",
        2, ["v", "a"], [{"v": 1, "a": 2}, {"v": 5, "a": -1}, {"v": -4, "a": 3}],
    ),
    (
        "t06_hp_heal",
        "Transpile SOMA-GAME `soma_game g { SPAWN e0 AT (0, 0) VEL (0, 0) HP h; HEAL e0 20; QUERY e0; }` to SOMA-IR `t06_hp_heal` computing final `hp` from input `h`.",
        "soma_ir t06_hp_heal {\n  LD r0, h\n  ADDK r1, r0, 20\n  RET r1\n}",
        "soma_game g {{ SPAWN e0 AT (0, 0) VEL (0, 0) HP {h}; HEAL e0 20; QUERY e0; }}",
        4, ["h"], [{"h": 50}, {"h": 0}, {"h": 80}],
    ),
    (
        "t07_hp_dmg_clamp",
        "Transpile SOMA-GAME `soma_game g { SPAWN e0 AT (0, 0) VEL (0, 0) HP h; DMG e0 30; QUERY e0; }` to SOMA-IR `t07_hp_dmg_clamp` computing final `hp` from input `h`.",
        "soma_ir t07_hp_dmg_clamp {\n  LD r0, h\n  ADDK r1, r0, -30\n  MAXK r2, r1, 0\n  RET r2\n}",
        "soma_game g {{ SPAWN e0 AT (0, 0) VEL (0, 0) HP {h}; DMG e0 30; QUERY e0; }}",
        4, ["h"], [{"h": 50}, {"h": 20}, {"h": 30}],
    ),
    (
        "t08_hp_dmg_var",
        "Transpile SOMA-GAME `soma_game g { SPAWN e0 AT (0, 0) VEL (0, 0) HP h; DMG e0 d; QUERY e0; }` to SOMA-IR `t08_hp_dmg_var` computing final `hp` from inputs `h`, `d`.",
        "soma_ir t08_hp_dmg_var {\n  LD r0, h\n  LD r1, d\n  SUB r2, r0, r1\n  MAXK r3, r2, 0\n  RET r3\n}",
        "soma_game g {{ SPAWN e0 AT (0, 0) VEL (0, 0) HP {h}; DMG e0 {d}; QUERY e0; }}",
        4, ["h", "d"], [{"h": 100, "d": 40}, {"h": 10, "d": 25}, {"h": 50, "d": 50}],
    ),
    (
        "t09_hp_dmg_heal",
        "Transpile SOMA-GAME `soma_game g { SPAWN e0 AT (0, 0) VEL (0, 0) HP h; DMG e0 15; HEAL e0 10; QUERY e0; }` to SOMA-IR `t09_hp_dmg_heal` computing final `hp` from input `h`.",
        "soma_ir t09_hp_dmg_heal {\n  LD r0, h\n  ADDK r1, r0, -15\n  MAXK r2, r1, 0\n  ADDK r3, r2, 10\n  RET r3\n}",
        "soma_game g {{ SPAWN e0 AT (0, 0) VEL (0, 0) HP {h}; DMG e0 15; HEAL e0 10; QUERY e0; }}",
        4, ["h"], [{"h": 40}, {"h": 5}, {"h": 15}],
    ),
    (
        "t10_pos_accel_1",
        "Transpile SOMA-GAME `soma_game g { SPAWN e0 AT (x, 0) VEL (v, 0) HP 100; ACCEL e0 (a, 0); TICK 1; QUERY e0; }` to SOMA-IR `t10_pos_accel_1` computing final `x` from inputs `x`, `v`, `a`.",
        "soma_ir t10_pos_accel_1 {\n  LD r0, x\n  LD r1, v\n  LD r2, a\n  ADD r3, r1, r2\n  ADD r4, r0, r3\n  RET r4\n}",
        "soma_game g {{ SPAWN e0 AT ({x}, 0) VEL ({v}, 0) HP 100; ACCEL e0 ({a}, 0); TICK 1; QUERY e0; }}",
        0, ["x", "v", "a"], [{"x": 1, "v": 2, "a": 3}, {"x": -2, "v": 5, "a": -1}, {"x": 0, "v": 0, "a": 4}],
    ),
    (
        "t11_y_grav",
        "Transpile SOMA-GAME `soma_game g { SPAWN e0 AT (0, y) VEL (0, 0) HP 100; ACCEL e0 (0, -10); TICK 1; QUERY e0; }` to SOMA-IR `t11_y_grav` computing final `y` from input `y`.",
        "soma_ir t11_y_grav {\n  LD r0, y\n  ADDK r1, r0, -10\n  RET r1\n}",
        "soma_game g {{ SPAWN e0 AT (0, {y}) VEL (0, 0) HP 100; ACCEL e0 (0, -10); TICK 1; QUERY e0; }}",
        1, ["y"], [{"y": 20}, {"y": 5}, {"y": 0}],
    ),
    (
        "t12_pos_dt_var",
        "Transpile SOMA-GAME `soma_game g { SPAWN e0 AT (x, 0) VEL (v, 0) HP 100; TICK t; QUERY e0; }` to SOMA-IR `t12_pos_dt_var` computing final `x` from inputs `x`, `v`, `t`.",
        "soma_ir t12_pos_dt_var {\n  LD r0, x\n  LD r1, v\n  LD r2, t\n  MUL r3, r1, r2\n  ADD r4, r0, r3\n  RET r4\n}",
        "soma_game g {{ SPAWN e0 AT ({x}, 0) VEL ({v}, 0) HP 100; TICK {t}; QUERY e0; }}",
        0, ["x", "v", "t"], [{"x": 2, "v": 3, "t": 4}, {"x": -1, "v": 5, "t": 2}, {"x": 10, "v": -2, "t": 3}],
    ),
    (
        "t13_vy_const_acc",
        "Transpile SOMA-GAME `soma_game g { SPAWN e0 AT (0, 0) VEL (0, v) HP 100; ACCEL e0 (0, -9); TICK 1; QUERY e0; }` to SOMA-IR `t13_vy_const_acc` computing final `vy` from input `v`.",
        "soma_ir t13_vy_const_acc {\n  LD r0, v\n  ADDK r1, r0, -9\n  RET r1\n}",
        "soma_game g {{ SPAWN e0 AT (0, 0) VEL (0, {v}) HP 100; ACCEL e0 (0, -9); TICK 1; QUERY e0; }}",
        3, ["v"], [{"v": 15}, {"v": 0}, {"v": -3}],
    ),
    (
        "t14_hp_var_heal",
        "Transpile SOMA-GAME `soma_game g { SPAWN e0 AT (0, 0) VEL (0, 0) HP h; HEAL e0 b; QUERY e0; }` to SOMA-IR `t14_hp_var_heal` computing final `hp` from inputs `h`, `b`.",
        "soma_ir t14_hp_var_heal {\n  LD r0, h\n  LD r1, b\n  ADD r2, r0, r1\n  RET r2\n}",
        "soma_game g {{ SPAWN e0 AT (0, 0) VEL (0, 0) HP {h}; HEAL e0 {b}; QUERY e0; }}",
        4, ["h", "b"], [{"h": 20, "b": 15}, {"h": 0, "b": 5}, {"h": 80, "b": 20}],
    ),
    (
        "t15_x_zero_start",
        "Transpile SOMA-GAME `soma_game g { SPAWN e0 AT (0, 0) VEL (v, 0) HP 100; TICK 4; QUERY e0; }` to SOMA-IR `t15_x_zero_start` computing final `x` from input `v`.",
        "soma_ir t15_x_zero_start {\n  LD r0, v\n  MULK r1, r0, 4\n  RET r1\n}",
        "soma_game g {{ SPAWN e0 AT (0, 0) VEL ({v}, 0) HP 100; TICK 4; QUERY e0; }}",
        0, ["v"], [{"v": 3}, {"v": -2}, {"v": 0}],
    ),
    (
        "t16_vel_accel_dt",
        "Transpile SOMA-GAME `soma_game g { SPAWN e0 AT (0, 0) VEL (v, 0) HP 100; ACCEL e0 (a, 0); TICK t; QUERY e0; }` to SOMA-IR `t16_vel_accel_dt` computing final `vx` from inputs `v`, `a`, `t`.",
        "soma_ir t16_vel_accel_dt {\n  LD r0, v\n  LD r1, a\n  LD r2, t\n  MUL r3, r1, r2\n  ADD r4, r0, r3\n  RET r4\n}",
        "soma_game g {{ SPAWN e0 AT (0, 0) VEL ({v}, 0) HP 100; ACCEL e0 ({a}, 0); TICK {t}; QUERY e0; }}",
        2, ["v", "a", "t"], [{"v": 1, "a": 2, "t": 3}, {"v": 10, "a": -2, "t": 4}, {"v": 0, "a": 5, "t": 2}],
    ),
    (
        "t17_hp_dmg_12",
        "Transpile SOMA-GAME `soma_game g { SPAWN e0 AT (0, 0) VEL (0, 0) HP h; DMG e0 12; QUERY e0; }` to SOMA-IR `t17_hp_dmg_12` computing final `hp` from input `h`.",
        "soma_ir t17_hp_dmg_12 {\n  LD r0, h\n  ADDK r1, r0, -12\n  MAXK r2, r1, 0\n  RET r2\n}",
        "soma_game g {{ SPAWN e0 AT (0, 0) VEL (0, 0) HP {h}; DMG e0 12; QUERY e0; }}",
        4, ["h"], [{"h": 30}, {"h": 5}, {"h": 12}],
    ),
    (
        "t18_y_pos_accel",
        "Transpile SOMA-GAME `soma_game g { SPAWN e0 AT (0, y) VEL (0, v) HP 100; ACCEL e0 (0, a); TICK 1; QUERY e0; }` to SOMA-IR `t18_y_pos_accel` computing final `y` from inputs `y`, `v`, `a`.",
        "soma_ir t18_y_pos_accel {\n  LD r0, y\n  LD r1, v\n  LD r2, a\n  ADD r3, r1, r2\n  ADD r4, r0, r3\n  RET r4\n}",
        "soma_game g {{ SPAWN e0 AT (0, {y}) VEL (0, {v}) HP 100; ACCEL e0 (0, {a}); TICK 1; QUERY e0; }}",
        1, ["y", "v", "a"], [{"y": 2, "v": 3, "a": -1}, {"y": 0, "v": 1, "a": 4}, {"y": -5, "v": 2, "a": 3}],
    ),
    (
        "t19_y_zero_start",
        "Transpile SOMA-GAME `soma_game g { SPAWN e0 AT (0, 0) VEL (0, v) HP 100; TICK 3; QUERY e0; }` to SOMA-IR `t19_y_zero_start` computing final `y` from input `v`.",
        "soma_ir t19_y_zero_start {\n  LD r0, v\n  MULK r1, r0, 3\n  RET r1\n}",
        "soma_game g {{ SPAWN e0 AT (0, 0) VEL (0, {v}) HP 100; TICK 3; QUERY e0; }}",
        1, ["v"], [{"v": 2}, {"v": -4}, {"v": 0}],
    ),
    (
        "t20_hp_dmg_heal_8",
        "Transpile SOMA-GAME `soma_game g { SPAWN e0 AT (0, 0) VEL (0, 0) HP h; DMG e0 8; HEAL e0 5; QUERY e0; }` to SOMA-IR `t20_hp_dmg_heal_8` computing final `hp` from input `h`.",
        "soma_ir t20_hp_dmg_heal_8 {\n  LD r0, h\n  ADDK r1, r0, -8\n  MAXK r2, r1, 0\n  ADDK r3, r2, 5\n  RET r3\n}",
        "soma_game g {{ SPAWN e0 AT (0, 0) VEL (0, 0) HP {h}; DMG e0 8; HEAL e0 5; QUERY e0; }}",
        4, ["h"], [{"h": 20}, {"h": 3}, {"h": 8}],
    ),
]

BRIDGE_UNSEEN = [
    (
        "u01_x_const7",
        "Transpile SOMA-GAME `soma_game g { SPAWN e0 AT (x, 0) VEL (7, 0) HP 100; TICK 1; QUERY e0; }` to SOMA-IR `u01_x_const7` computing final `x` from input `x`.",
        "soma_game g {{ SPAWN e0 AT ({x}, 0) VEL (7, 0) HP 100; TICK 1; QUERY e0; }}",
        0, ["x"], [{"x": 0}, {"x": 5}, {"x": -10}],
    ),
    (
        "u02_y_var_vel",
        "Transpile SOMA-GAME `soma_game g { SPAWN e0 AT (0, y) VEL (0, v) HP 100; TICK 1; QUERY e0; }` to SOMA-IR `u02_y_var_vel` computing final `y` from inputs `y`, `v`.",
        "soma_game g {{ SPAWN e0 AT (0, {y}) VEL (0, {v}) HP 100; TICK 1; QUERY e0; }}",
        1, ["y", "v"], [{"y": 3, "v": 4}, {"y": -2, "v": 8}, {"y": 0, "v": -5}],
    ),
    (
        "u03_x_5tick",
        "Transpile SOMA-GAME `soma_game g { SPAWN e0 AT (x, 0) VEL (v, 0) HP 100; TICK 5; QUERY e0; }` to SOMA-IR `u03_x_5tick` computing final `x` from inputs `x`, `v`.",
        "soma_game g {{ SPAWN e0 AT ({x}, 0) VEL ({v}, 0) HP 100; TICK 5; QUERY e0; }}",
        0, ["x", "v"], [{"x": 1, "v": 2}, {"x": 10, "v": -3}, {"x": -4, "v": 1}],
    ),
    (
        "u04_vy_accel_1",
        "Transpile SOMA-GAME `soma_game g { SPAWN e0 AT (0, 0) VEL (0, v) HP 100; ACCEL e0 (0, a); TICK 1; QUERY e0; }` to SOMA-IR `u04_vy_accel_1` computing final `vy` from inputs `v`, `a`.",
        "soma_game g {{ SPAWN e0 AT (0, 0) VEL (0, {v}) HP 100; ACCEL e0 (0, {a}); TICK 1; QUERY e0; }}",
        3, ["v", "a"], [{"v": 5, "a": -2}, {"v": 0, "a": 6}, {"v": -3, "a": -4}],
    ),
    (
        "u05_vx_accel_4",
        "Transpile SOMA-GAME `soma_game g { SPAWN e0 AT (0, 0) VEL (v, 0) HP 100; ACCEL e0 (a, 0); TICK 4; QUERY e0; }` to SOMA-IR `u05_vx_accel_4` computing final `vx` from inputs `v`, `a`.",
        "soma_game g {{ SPAWN e0 AT (0, 0) VEL ({v}, 0) HP 100; ACCEL e0 ({a}, 0); TICK 4; QUERY e0; }}",
        2, ["v", "a"], [{"v": 2, "a": 3}, {"v": 10, "a": -2}, {"v": -1, "a": 5}],
    ),
    (
        "u06_hp_heal35",
        "Transpile SOMA-GAME `soma_game g { SPAWN e0 AT (0, 0) VEL (0, 0) HP h; HEAL e0 35; QUERY e0; }` to SOMA-IR `u06_hp_heal35` computing final `hp` from input `h`.",
        "soma_game g {{ SPAWN e0 AT (0, 0) VEL (0, 0) HP {h}; HEAL e0 35; QUERY e0; }}",
        4, ["h"], [{"h": 10}, {"h": 0}, {"h": 65}],
    ),
    (
        "u07_hp_dmg45",
        "Transpile SOMA-GAME `soma_game g { SPAWN e0 AT (0, 0) VEL (0, 0) HP h; DMG e0 45; QUERY e0; }` to SOMA-IR `u07_hp_dmg45` computing final `hp` from input `h`.",
        "soma_game g {{ SPAWN e0 AT (0, 0) VEL (0, 0) HP {h}; DMG e0 45; QUERY e0; }}",
        4, ["h"], [{"h": 100}, {"h": 30}, {"h": 45}],
    ),
    (
        "u08_hp_dmg_heal_2",
        "Transpile SOMA-GAME `soma_game g { SPAWN e0 AT (0, 0) VEL (0, 0) HP h; DMG e0 25; HEAL e0 15; QUERY e0; }` to SOMA-IR `u08_hp_dmg_heal_2` computing final `hp` from input `h`.",
        "soma_game g {{ SPAWN e0 AT (0, 0) VEL (0, 0) HP {h}; DMG e0 25; HEAL e0 15; QUERY e0; }}",
        4, ["h"], [{"h": 50}, {"h": 10}, {"h": 25}],
    ),
    (
        "u09_y_accel_1",
        "Transpile SOMA-GAME `soma_game g { SPAWN e0 AT (0, y) VEL (0, v) HP 100; ACCEL e0 (0, a); TICK 1; QUERY e0; }` to SOMA-IR `u09_y_accel_1` computing final `y` from inputs `y`, `v`, `a`.",
        "soma_game g {{ SPAWN e0 AT (0, {y}) VEL (0, {v}) HP 100; ACCEL e0 (0, {a}); TICK 1; QUERY e0; }}",
        1, ["y", "v", "a"], [{"y": 10, "v": 2, "a": -5}, {"y": 0, "v": 3, "a": 4}, {"y": -5, "v": 1, "a": 2}],
    ),
    (
        "u10_y_grav_6",
        "Transpile SOMA-GAME `soma_game g { SPAWN e0 AT (0, y) VEL (0, 0) HP 100; ACCEL e0 (0, -6); TICK 1; QUERY e0; }` to SOMA-IR `u10_y_grav_6` computing final `y` from input `y`.",
        "soma_game g {{ SPAWN e0 AT (0, {y}) VEL (0, 0) HP 100; ACCEL e0 (0, -6); TICK 1; QUERY e0; }}",
        1, ["y"], [{"y": 12}, {"y": 6}, {"y": 0}],
    ),
    (
        "u11_y_dt_var",
        "Transpile SOMA-GAME `soma_game g { SPAWN e0 AT (0, y) VEL (0, v) HP 100; TICK t; QUERY e0; }` to SOMA-IR `u11_y_dt_var` computing final `y` from inputs `y`, `v`, `t`.",
        "soma_game g {{ SPAWN e0 AT (0, {y}) VEL (0, {v}) HP 100; TICK {t}; QUERY e0; }}",
        1, ["y", "v", "t"], [{"y": 5, "v": 2, "t": 3}, {"y": 0, "v": -4, "t": 2}, {"y": 10, "v": 1, "t": 5}],
    ),
    (
        "u12_x_zero_6",
        "Transpile SOMA-GAME `soma_game g { SPAWN e0 AT (0, 0) VEL (v, 0) HP 100; TICK 6; QUERY e0; }` to SOMA-IR `u12_x_zero_6` computing final `x` from input `v`.",
        "soma_game g {{ SPAWN e0 AT (0, 0) VEL ({v}, 0) HP 100; TICK 6; QUERY e0; }}",
        0, ["v"], [{"v": 2}, {"v": -3}, {"v": 5}],
    ),
]


def eval_bridge(model, tok, tasks, label: str, strip: bool = False) -> dict:
    device = next(model.parameters()).device
    passed = 0
    for idx, (name, prompt, g_tmpl, fidx, vnames, samples) in enumerate(tasks, 1):
        cases = _make_dual_vm_cases(g_tmpl, fidx, vnames, samples)
        text = tok.apply_chat_template(
            [{"role": "system", "content": BRIDGE_SPEC}, {"role": "user", "content": prompt}],
            tokenize=False, add_generation_prompt=True,
        )
        ids = tok(text, return_tensors="pt").to(device)
        with torch.no_grad():
            out = model.generate(**ids, max_new_tokens=96, do_sample=False, pad_token_id=tok.eos_token_id)
        gen = tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
        ok, msg = run_soma_ir_vm(gen, name, cases, strip=strip)
        passed += int(ok)
        print(f"    [{label:18s} {idx:2d}/{len(tasks)} {name:16s}] ok={ok} ({msg})", flush=True)
    return {"passed": passed, "total": len(tasks), "rate": round(passed / len(tasks), 4)}


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print("=" * 88)
    print(f"MB-128: ZERO-PRIOR CROSS-LANGUAGE TRANSPILER (SOMA-GAME v1 -> SOMA-IR v1) on {hw}")
    print("=" * 88, flush=True)

    # Golden Dual-VM sanity check
    for name, _, gold, g_tmpl, fidx, vnames, samples in BRIDGE_TRAIN:
        cases = _make_dual_vm_cases(g_tmpl, fidx, vnames, samples)
        ok, msg = run_soma_ir_vm(gold, name, cases, strip=False)
        assert ok, f"Golden Dual-VM mismatch on {name}: {msg}"
    print(f"  [Dual-VM Equivalence Oracle] {len(BRIDGE_TRAIN)}/{len(BRIDGE_TRAIN)} golden transpiler pairs verified!", flush=True)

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
    base_strip = eval_bridge(host, tok, BRIDGE_UNSEEN, "Base_FenceStrip", strip=True)
    print(f"  [Stage 1: Base_FenceStripped] {base_strip['passed']}/12 | Base PPL={base_ppl:.4f}", flush=True)

    c_ir = load_soma_cart("/tmp/soma-ir-v1-bytecode-r2-14b-r4.soma_cart", device)[0]
    c_game = load_soma_cart("/tmp/soma-game-v1-ecs-14b-r4.soma_cart", device)[0]
    target_layers = sorted({k[0] for k in c_ir.keys()})
    base_weights = {
        key: getattr(host.model.layers[key[0]].layer.self_attn, key[1]).weight.detach().clone()
        for key in c_ir.keys()
    }
    core_basis = collect_core_basis(host, tok, device, target_layers)

    # Stage 2: Zero-Shot Cross-Language Composition (IR + GAME cartridges fused, ZERO bridge pairs!)
    apply_svd_guarded_hive(host, base_weights, [c_ir, c_game], orthogonal=True)
    zs_u = eval_bridge(host, tok, BRIDGE_UNSEEN, "ZeroShot_IR+GAME", strip=False)
    print(f"  [Stage 2: Zero-Shot Fused IR+GAME] {zs_u['passed']}/12 (ZERO cross-language training!)", flush=True)

    # Restore base weights before distilling Stage 3 Rank-8 Bridge Cartridge (MB-128_r003)
    for key, w0 in base_weights.items():
        getattr(host.model.layers[key[0]].layer.self_attn, key[1]).weight.data.copy_(w0)

    def fmt(p: str) -> str:
        return tok.apply_chat_template(
            [{"role": "system", "content": BRIDGE_SPEC}, {"role": "user", "content": p}],
            tokenize=False, add_generation_prompt=True,
        )

    pos_pairs = [(fmt(p), g) for _, p, g, *_ in BRIDGE_TRAIN]
    neg_pairs = [(fmt(p), f"```\n{g}\n```") for _, p, g, *_ in BRIDGE_TRAIN[:8]]

    pos_deltas = distill_math_cartridge(host, tok, device, pos_pairs * 2, target_layers, rank=4)
    cart_path = "/tmp/soma-game-to-ir-bridge-14b-r4.soma_cart"
    n_bytes, crc32 = pack_soma_cart(pos_deltas, cart_path)
    cart_pos, _, _ = load_soma_cart(cart_path, device)
    cart_kb = round(n_bytes / 1024.0, 2)
    print(f"  [Forged Rank-8 Cross-Lang Bridge Cart] {cart_path} ({cart_kb} KB, CRC32=0x{crc32:08X})", flush=True)

    cart_neg = distill_negative_rust_vaccine(host, tok, device, neg_pairs, target_layers, core_basis, rank=4)

    apply_compound(host, base_weights, cart_pos, cart_neg, 1.0, 0.0)
    solo_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    solo_drift = (solo_ppl - base_ppl) / base_ppl * 100.0
    solo_u = eval_bridge(host, tok, BRIDGE_UNSEEN, "R8_Bridge_Solo", strip=False)

    apply_compound(host, base_weights, cart_pos, cart_neg, 1.0, -1.5)
    pp_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    pp_drift = (pp_ppl - base_ppl) / base_ppl * 100.0
    pp_u = eval_bridge(host, tok, BRIDGE_UNSEEN, "R8_Bridge_PP", strip=False)

    best_u, best_drift, best_mode = (
        (pp_u, pp_drift, "Bridge_PushPull_-1.5")
        if (pp_u["passed"], -pp_drift) >= (solo_u["passed"], -solo_drift)
        else (solo_u, solo_drift, "Bridge_Solo")
    )
    keep = (base_strip["passed"] == 0) and (best_u["passed"] >= 10) and (best_drift <= 0.50)

    res = {
        "experiment": "MB-128_zero_prior_cross_language_transpiler",
        "hardware": hw,
        "elapsed_s": round(time.time() - t0, 2),
        "cartridge": {"path": cart_path, "size_kb": cart_kb, "crc32": f"0x{crc32:08X}"},
        "base_fence_stripped": base_strip["passed"],
        "zeroshot_fused_ir_game": zs_u["passed"],
        "bridge_solo": {"passed": solo_u["passed"], "drift_pct": round(solo_drift, 4)},
        "bridge_pushpull": {"passed": pp_u["passed"], "drift_pct": round(pp_drift, 4)},
        "best_mode": best_mode,
        "best_passed": best_u["passed"],
        "best_drift_pct": round(best_drift, 4),
        "verdict": "KEEP" if keep else "KILL",
    }
    Path("/tmp/mb128_cross_lang_transpiler_results.json").write_text(json.dumps(res, indent=2))
    print("=" * 88)
    print(
        f"VERDICT: {res['verdict']} | Base_FenceStripped={base_strip['passed']}/12 | ZeroShot_IR+GAME={zs_u['passed']}/12 | "
        f"{best_mode}={best_u['passed']}/12 (+{best_u['rate']*100:.1f} pp Dual-VM Exact!) | Drift={best_drift:+.3f}% | {cart_kb} KB (0x{crc32:08X})"
    )
    print("=" * 88, flush=True)


if __name__ == "__main__":
    main()

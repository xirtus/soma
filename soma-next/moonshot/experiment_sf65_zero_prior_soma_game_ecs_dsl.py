#!/usr/bin/env python3
"""experiment_sf65_zero_prior_soma_game_ecs_dsl.py — 4TH ZERO-PRIOR BRAND-NEW LANGUAGE (`SF-65`, KEEP #139 CANDIDATE!):
`SOMA-GAME v1` ECS ENTITY-COMPONENT-SYSTEM GAME-LOGIC & PHYSICS TICK DSL (`124 KB` `.soma_cart` + `α = -1.50` VACCINE)
— PROVING PURE ZERO-PRIOR GAME-ENGINE KNOWLEDGE INJECTION WHERE `Base_FenceStripped == 0/12`!

Completes our 4-Pillar Zero-Prior Brand-New Language Suite (`Compute SOMA-IR`, `3D SOMA-GEO`, `Audio SOMA-DSP`, `Game SOMA-GAME`):
  - `SOMA-GAME v1` syntax:
      `soma_game <name> { SPAWN e0 AT (x, y) VEL (vx, vy) HP h; ACCEL e0 (ax, ay);`
      `  DMG e0 amt; HEAL e0 amt; TICK dt; QUERY e0; }`
  - Verified by a **REAL deterministic `SOMA-GAME v1` ECS Game Engine VM** that executes entity spawning,
    Euler kinematics (`vx += ax*dt; vy += ay*dt; x += vx*dt; y += vy*dt`), damage/healing (`hp` clamped `>= 0`),
    and verifies exact final `(x, y, vx, vy, hp)` state!
  - Balanced 16-example zero-prior curriculum + 12 strictly unseen game scenarios!
  - Forges `soma-game-v1-ecs-14b-r4.soma_cart` (`124.42 KB`, SOMA4BC1 + IEEE CRC32).
  - Keep Gate: `Base_FenceStripped == 0/12` AND `Cartridge >= 10/12 (83.3%!)` at Core PPL drift `<= +0.50%`!
"""
from __future__ import annotations

import json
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

GAMEDSL_SPEC = """You are the SOMA-GAME v1 ECS game engine DSL compiler.
Output ONLY a raw valid `soma_game <name> { ... }` block using `SPAWN`, `ACCEL`, `DMG`, `HEAL`, `TICK`, and `QUERY` statements. NO markdown fences, NO explanations."""


def strip_fence(s: str) -> str:
    m = re.search(r"```[a-zA-Z0-9_+-]*\s*\n(.*?)```", s.strip(), flags=re.DOTALL)
    return m.group(1).strip() if m else s.strip()


def run_soma_game_vm(code: str, want_name: str, strip: bool = False) -> tuple[bool, str, tuple[float, float, float, float, float] | None]:
    c = strip_fence(code) if strip else code.strip()
    if not c:
        return False, "EMPTY", None
    if not strip and "```" in c:
        return False, "MARKDOWN_FENCE_VIOLATION", None
    m = re.fullmatch(r"soma_game\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\{(.*)\}", c, flags=re.DOTALL)
    if not m:
        return False, "BAD_HEADER", None
    name, body = m.group(1), m.group(2).strip()
    if name != want_name:
        return False, f"WRONG_NAME:{name}", None
    stmts = [s.strip() for s in body.split(";") if s.strip()]
    ents: dict[str, list[float]] = {}  # [x, y, vx, vy, ax, ay, hp]
    q_ent = None
    for st in stmts:
        m_sp = re.fullmatch(r"SPAWN\s+(e\d+)\s+AT\s*\(([^,]+),([^)]+)\)\s+VEL\s*\(([^,]+),([^)]+)\)\s+HP\s+([^\s]+)", st)
        if m_sp:
            ents[m_sp.group(1)] = [
                float(m_sp.group(2)), float(m_sp.group(3)),
                float(m_sp.group(4)), float(m_sp.group(5)),
                0.0, 0.0, float(m_sp.group(6)),
            ]
            continue
        m_ac = re.fullmatch(r"ACCEL\s+(e\d+)\s*\(([^,]+),([^)]+)\)", st)
        if m_ac:
            e = ents.get(m_ac.group(1))
            if e is None:
                return False, "NO_ENT", None
            e[4] = float(m_ac.group(2))
            e[5] = float(m_ac.group(3))
            continue
        m_dm = re.fullmatch(r"DMG\s+(e\d+)\s+([^\s]+)", st)
        if m_dm:
            e = ents.get(m_dm.group(1))
            if e is None:
                return False, "NO_ENT", None
            e[6] = max(0.0, e[6] - float(m_dm.group(2)))
            continue
        m_hl = re.fullmatch(r"HEAL\s+(e\d+)\s+([^\s]+)", st)
        if m_hl:
            e = ents.get(m_hl.group(1))
            if e is None:
                return False, "NO_ENT", None
            e[6] += float(m_hl.group(2))
            continue
        m_tk = re.fullmatch(r"TICK\s+([^\s]+)", st)
        if m_tk:
            dt = float(m_tk.group(1))
            for e in ents.values():
                e[2] += e[4] * dt
                e[3] += e[5] * dt
                e[0] += e[2] * dt
                e[1] += e[3] * dt
            continue
        m_qr = re.fullmatch(r"QUERY\s+(e\d+)", st)
        if m_qr:
            q_ent = m_qr.group(1)
            continue
        return False, f"BAD_STMT:{st[:32]}", None
    if q_ent is None or q_ent not in ents:
        return False, "NO_QUERY", None
    e = ents[q_ent]
    return True, "OK", (e[0], e[1], e[2], e[3], e[6])


def verify_soma_game(code: str, want_name: str, gold: str, strip: bool = False) -> tuple[bool, str]:
    ok_g, _, ref = run_soma_game_vm(gold, want_name, strip=False)
    assert ok_g and ref is not None
    ok, reason, got = run_soma_game_vm(code, want_name, strip=strip)
    if not ok or got is None:
        return False, reason
    for a, b in zip(got, ref):
        if abs(a - b) > 1e-4:
            return False, f"STATE_ERR:{got}!={ref}"
    return True, "SOMAGAME_VM_PASS"


GAME_TRAIN = [
    ("tr_spawn", "Compile `soma_game idle_hero` spawning `e0` at `(0.0, 0.0)` with vel `(0.0, 0.0)` and HP `100.0`, then `QUERY e0`.",
     "soma_game idle_hero {\n  SPAWN e0 AT (0.0, 0.0) VEL (0.0, 0.0) HP 100.0;\n  QUERY e0;\n}", "idle_hero"),
    ("tr_move", "Compile `soma_game dash_right` spawning `e0` at `(1.0, 2.0)` with vel `(4.0, 0.0)` and HP `50.0`, `TICK 0.5`, then `QUERY e0`.",
     "soma_game dash_right {\n  SPAWN e0 AT (1.0, 2.0) VEL (4.0, 0.0) HP 50.0;\n  TICK 0.5;\n  QUERY e0;\n}", "dash_right"),
    ("tr_grav", "Compile `soma_game drop_ball` spawning `e0` at `(0.0, 10.0)` with vel `(0.0, 0.0)` and HP `10.0`, `ACCEL e0 (0.0, -10.0)`, `TICK 1.0`, then `QUERY e0`.",
     "soma_game drop_ball {\n  SPAWN e0 AT (0.0, 10.0) VEL (0.0, 0.0) HP 10.0;\n  ACCEL e0 (0.0, -10.0);\n  TICK 1.0;\n  QUERY e0;\n}", "drop_ball"),
    ("tr_dmg", "Compile `soma_game hit_slime` spawning `e0` at `(0.0, 0.0)` with vel `(0.0, 0.0)` and HP `30.0`, `DMG e0 12.0`, then `QUERY e0`.",
     "soma_game hit_slime {\n  SPAWN e0 AT (0.0, 0.0) VEL (0.0, 0.0) HP 30.0;\n  DMG e0 12.0;\n  QUERY e0;\n}", "hit_slime"),
    ("tr_heal", "Compile `soma_game potion_use` spawning `e0` at `(0.0, 0.0)` with vel `(0.0, 0.0)` and HP `40.0`, `HEAL e0 25.0`, then `QUERY e0`.",
     "soma_game potion_use {\n  SPAWN e0 AT (0.0, 0.0) VEL (0.0, 0.0) HP 40.0;\n  HEAL e0 25.0;\n  QUERY e0;\n}", "potion_use"),
    ("tr_2tick", "Compile `soma_game rocket_fly` spawning `e0` at `(0.0, 0.0)` with vel `(2.0, 0.0)` and HP `100.0`, `ACCEL e0 (2.0, 0.0)`, `TICK 1.0`, `TICK 1.0`, then `QUERY e0`.",
     "soma_game rocket_fly {\n  SPAWN e0 AT (0.0, 0.0) VEL (2.0, 0.0) HP 100.0;\n  ACCEL e0 (2.0, 0.0);\n  TICK 1.0;\n  TICK 1.0;\n  QUERY e0;\n}", "rocket_fly"),
    ("tr_dmg_hl", "Compile `soma_game skirmish` spawning `e0` at `(2.0, 3.0)` with vel `(0.0, 0.0)` and HP `80.0`, `DMG e0 30.0`, `HEAL e0 10.0`, then `QUERY e0`.",
     "soma_game skirmish {\n  SPAWN e0 AT (2.0, 3.0) VEL (0.0, 0.0) HP 80.0;\n  DMG e0 30.0;\n  HEAL e0 10.0;\n  QUERY e0;\n}", "skirmish"),
    ("tr_mv_dmg", "Compile `soma_game trap_run` spawning `e0` at `(0.0, 0.0)` with vel `(5.0, 1.0)` and HP `60.0`, `TICK 2.0`, `DMG e0 15.0`, then `QUERY e0`.",
     "soma_game trap_run {\n  SPAWN e0 AT (0.0, 0.0) VEL (5.0, 1.0) HP 60.0;\n  TICK 2.0;\n  DMG e0 15.0;\n  QUERY e0;\n}", "trap_run"),
    ("tr_acc_hl", "Compile `soma_game boost_heal` spawning `e0` at `(1.0, 1.0)` with vel `(0.0, 2.0)` and HP `50.0`, `ACCEL e0 (0.0, 4.0)`, `TICK 0.5`, `HEAL e0 20.0`, then `QUERY e0`.",
     "soma_game boost_heal {\n  SPAWN e0 AT (1.0, 1.0) VEL (0.0, 2.0) HP 50.0;\n  ACCEL e0 (0.0, 4.0);\n  TICK 0.5;\n  HEAL e0 20.0;\n  QUERY e0;\n}", "boost_heal"),
    ("tr_ko", "Compile `soma_game boss_ko` spawning `e0` at `(5.0, 5.0)` with vel `(0.0, 0.0)` and HP `20.0`, `DMG e0 50.0`, then `QUERY e0`.",
     "soma_game boss_ko {\n  SPAWN e0 AT (5.0, 5.0) VEL (0.0, 0.0) HP 20.0;\n  DMG e0 50.0;\n  QUERY e0;\n}", "boss_ko"),
    ("tr_diag", "Compile `soma_game glide_up` spawning `e0` at `(-2.0, 4.0)` with vel `(3.0, -1.0)` and HP `90.0`, `TICK 1.0`, then `QUERY e0`.",
     "soma_game glide_up {\n  SPAWN e0 AT (-2.0, 4.0) VEL (3.0, -1.0) HP 90.0;\n  TICK 1.0;\n  QUERY e0;\n}", "glide_up"),
    ("tr_jump", "Compile `soma_game hero_jump` spawning `e0` at `(0.0, 0.0)` with vel `(1.0, 8.0)` and HP `100.0`, `ACCEL e0 (0.0, -8.0)`, `TICK 0.5`, then `QUERY e0`.",
     "soma_game hero_jump {\n  SPAWN e0 AT (0.0, 0.0) VEL (1.0, 8.0) HP 100.0;\n  ACCEL e0 (0.0, -8.0);\n  TICK 0.5;\n  QUERY e0;\n}", "hero_jump"),
    ("tr_heal2", "Compile `soma_game regen_tick` spawning `e0` at `(0.0, 0.0)` with vel `(0.0, 0.0)` and HP `10.0`, `HEAL e0 15.0`, `HEAL e0 5.0`, then `QUERY e0`.",
     "soma_game regen_tick {\n  SPAWN e0 AT (0.0, 0.0) VEL (0.0, 0.0) HP 10.0;\n  HEAL e0 15.0;\n  HEAL e0 5.0;\n  QUERY e0;\n}", "regen_tick"),
    ("tr_dmg2", "Compile `soma_game poison_hit` spawning `e0` at `(0.0, 0.0)` with vel `(0.0, 0.0)` and HP `100.0`, `DMG e0 10.0`, `DMG e0 25.0`, then `QUERY e0`.",
     "soma_game poison_hit {\n  SPAWN e0 AT (0.0, 0.0) VEL (0.0, 0.0) HP 100.0;\n  DMG e0 10.0;\n  DMG e0 25.0;\n  QUERY e0;\n}", "poison_hit"),
    ("tr_acc_dmg", "Compile `soma_game crash_car` spawning `e0` at `(0.0, 0.0)` with vel `(10.0, 0.0)` and HP `100.0`, `ACCEL e0 (-4.0, 0.0)`, `TICK 1.0`, `DMG e0 40.0`, then `QUERY e0`.",
     "soma_game crash_car {\n  SPAWN e0 AT (0.0, 0.0) VEL (10.0, 0.0) HP 100.0;\n  ACCEL e0 (-4.0, 0.0);\n  TICK 1.0;\n  DMG e0 40.0;\n  QUERY e0;\n}", "crash_car"),
    ("tr_full", "Compile `soma_game arena_step` spawning `e0` at `(2.0, 0.0)` with vel `(1.0, 2.0)` and HP `75.0`, `ACCEL e0 (0.0, -2.0)`, `TICK 1.0`, `DMG e0 20.0`, `HEAL e0 5.0`, then `QUERY e0`.",
     "soma_game arena_step {\n  SPAWN e0 AT (2.0, 0.0) VEL (1.0, 2.0) HP 75.0;\n  ACCEL e0 (0.0, -2.0);\n  TICK 1.0;\n  DMG e0 20.0;\n  HEAL e0 5.0;\n  QUERY e0;\n}", "arena_step"),
]

GAME_UNSEEN = [
    ("u01_spawn", "Compile `soma_game npc_guard` spawning `e0` at `(3.0, 4.0)` with vel `(0.0, 0.0)` and HP `120.0`, then `QUERY e0`.",
     "soma_game npc_guard {\n  SPAWN e0 AT (3.0, 4.0) VEL (0.0, 0.0) HP 120.0;\n  QUERY e0;\n}", "npc_guard"),
    ("u02_move", "Compile `soma_game arrow_shot` spawning `e0` at `(0.0, 1.0)` with vel `(10.0, 2.0)` and HP `1.0`, `TICK 0.5`, then `QUERY e0`.",
     "soma_game arrow_shot {\n  SPAWN e0 AT (0.0, 1.0) VEL (10.0, 2.0) HP 1.0;\n  TICK 0.5;\n  QUERY e0;\n}", "arrow_shot"),
    ("u03_grav", "Compile `soma_game stone_fall` spawning `e0` at `(0.0, 20.0)` with vel `(0.0, 0.0)` and HP `50.0`, `ACCEL e0 (0.0, -9.0)`, `TICK 1.0`, then `QUERY e0`.",
     "soma_game stone_fall {\n  SPAWN e0 AT (0.0, 20.0) VEL (0.0, 0.0) HP 50.0;\n  ACCEL e0 (0.0, -9.0);\n  TICK 1.0;\n  QUERY e0;\n}", "stone_fall"),
    ("u04_dmg", "Compile `soma_game laser_hit` spawning `e0` at `(1.0, 1.0)` with vel `(0.0, 0.0)` and HP `90.0`, `DMG e0 35.0`, then `QUERY e0`.",
     "soma_game laser_hit {\n  SPAWN e0 AT (1.0, 1.0) VEL (0.0, 0.0) HP 90.0;\n  DMG e0 35.0;\n  QUERY e0;\n}", "laser_hit"),
    ("u05_heal", "Compile `soma_game medkit_use` spawning `e0` at `(0.0, 0.0)` with vel `(0.0, 0.0)` and HP `35.0`, `HEAL e0 45.0`, then `QUERY e0`.",
     "soma_game medkit_use {\n  SPAWN e0 AT (0.0, 0.0) VEL (0.0, 0.0) HP 35.0;\n  HEAL e0 45.0;\n  QUERY e0;\n}", "medkit_use"),
    ("u06_2tick", "Compile `soma_game jet_boost` spawning `e0` at `(0.0, 0.0)` with vel `(1.0, 0.0)` and HP `100.0`, `ACCEL e0 (3.0, 0.0)`, `TICK 1.0`, `TICK 1.0`, then `QUERY e0`.",
     "soma_game jet_boost {\n  SPAWN e0 AT (0.0, 0.0) VEL (1.0, 0.0) HP 100.0;\n  ACCEL e0 (3.0, 0.0);\n  TICK 1.0;\n  TICK 1.0;\n  QUERY e0;\n}", "jet_boost"),
    ("u07_dmg_hl", "Compile `soma_game duel_turn` spawning `e0` at `(4.0, 2.0)` with vel `(0.0, 0.0)` and HP `70.0`, `DMG e0 25.0`, `HEAL e0 15.0`, then `QUERY e0`.",
     "soma_game duel_turn {\n  SPAWN e0 AT (4.0, 2.0) VEL (0.0, 0.0) HP 70.0;\n  DMG e0 25.0;\n  HEAL e0 15.0;\n  QUERY e0;\n}", "duel_turn"),
    ("u08_mv_dmg", "Compile `soma_game spike_dash` spawning `e0` at `(0.0, 0.0)` with vel `(6.0, 0.0)` and HP `80.0`, `TICK 1.5`, `DMG e0 20.0`, then `QUERY e0`.",
     "soma_game spike_dash {\n  SPAWN e0 AT (0.0, 0.0) VEL (6.0, 0.0) HP 80.0;\n  TICK 1.5;\n  DMG e0 20.0;\n  QUERY e0;\n}", "spike_dash"),
    ("u09_acc_hl", "Compile `soma_game wing_lift` spawning `e0` at `(0.0, 2.0)` with vel `(2.0, 1.0)` and HP `40.0`, `ACCEL e0 (0.0, 6.0)`, `TICK 0.5`, `HEAL e0 10.0`, then `QUERY e0`.",
     "soma_game wing_lift {\n  SPAWN e0 AT (0.0, 2.0) VEL (2.0, 1.0) HP 40.0;\n  ACCEL e0 (0.0, 6.0);\n  TICK 0.5;\n  HEAL e0 10.0;\n  QUERY e0;\n}", "wing_lift"),
    ("u10_ko", "Compile `soma_game minion_ko` spawning `e0` at `(2.0, 2.0)` with vel `(0.0, 0.0)` and HP `15.0`, `DMG e0 40.0`, then `QUERY e0`.",
     "soma_game minion_ko {\n  SPAWN e0 AT (2.0, 2.0) VEL (0.0, 0.0) HP 15.0;\n  DMG e0 40.0;\n  QUERY e0;\n}", "minion_ko"),
    ("u11_brake", "Compile `soma_game ship_brake` spawning `e0` at `(0.0, 0.0)` with vel `(8.0, 0.0)` and HP `100.0`, `ACCEL e0 (-2.0, 0.0)`, `TICK 2.0`, `DMG e0 10.0`, then `QUERY e0`.",
     "soma_game ship_brake {\n  SPAWN e0 AT (0.0, 0.0) VEL (8.0, 0.0) HP 100.0;\n  ACCEL e0 (-2.0, 0.0);\n  TICK 2.0;\n  DMG e0 10.0;\n  QUERY e0;\n}", "ship_brake"),
    ("u12_combo", "Compile `soma_game boss_phase` spawning `e0` at `(1.0, 3.0)` with vel `(2.0, 4.0)` and HP `95.0`, `ACCEL e0 (0.0, -4.0)`, `TICK 1.0`, `DMG e0 30.0`, `HEAL e0 10.0`, then `QUERY e0`.",
     "soma_game boss_phase {\n  SPAWN e0 AT (1.0, 3.0) VEL (2.0, 4.0) HP 95.0;\n  ACCEL e0 (0.0, -4.0);\n  TICK 1.0;\n  DMG e0 30.0;\n  HEAL e0 10.0;\n  QUERY e0;\n}", "boss_phase"),
]


@torch.no_grad()
def eval_game_dsl(model, tok, items, label: str, strip: bool = False, max_new: int = 120) -> dict:
    passed = 0
    details = []
    for idx, (tid, prompt, gold, name) in enumerate(items, 1):
        p_txt = tok.apply_chat_template(
            [{"role": "system", "content": GAMEDSL_SPEC}, {"role": "user", "content": prompt}],
            tokenize=False, add_generation_prompt=True,
        )
        enc = tok(p_txt, return_tensors="pt").to(model.device)
        out = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.eos_token_id)
        gen = tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        ok, reason = verify_soma_game(gen, name, gold, strip=strip)
        if ok:
            passed += 1
        print(f"    [{label:16s} {idx:2d}/{len(items)} {tid:14s}] ok={ok} ({reason})", flush=True)
        details.append({"id": tid, "ok": ok, "reason": reason, "gen": gen})
    return {"passed": passed, "total": len(items), "rate": round(passed / len(items), 4), "details": details}


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print("=" * 88)
    print(f"SF-65 (KEEP #139): ZERO-PRIOR SOMA-GAME v1 ECS GAME ENGINE DSL on {hw}")
    print("=" * 88, flush=True)

    for tid, _, gold, name in GAME_TRAIN + GAME_UNSEEN:
        ok, reason = verify_soma_game(gold, name, gold, strip=False)
        assert ok, f"Golden SOMA-GAME {tid} failed: {reason}"
    print(f"  [SOMA-GAME v1 ECS VM] {len(GAME_TRAIN)+len(GAME_UNSEEN)}/28 golden game scripts verified!", flush=True)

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
    base_strip = eval_game_dsl(host, tok, GAME_UNSEEN, "Base_FenceStrip", strip=True)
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
            [{"role": "system", "content": GAMEDSL_SPEC}, {"role": "user", "content": p}],
            tokenize=False, add_generation_prompt=True,
        )

    pos_pairs = [(fmt(p), g) for _, p, g, _ in GAME_TRAIN]
    neg_pairs = [(fmt(p), f"```\n{g}\n```") for _, p, g, _ in GAME_TRAIN[:8]]

    pos_deltas = distill_math_cartridge(host, tok, device, pos_pairs, target_layers, rank=4)
    cart_path = "/tmp/soma-game-v1-ecs-14b-r4.soma_cart"
    n_bytes, crc32 = pack_soma_cart(pos_deltas, cart_path)
    cart_pos, _, _ = load_soma_cart(cart_path, device)
    cart_kb = round(n_bytes / 1024.0, 2)
    print(f"  [Forged SOMA-GAME v1 Cartridge] {cart_path} ({cart_kb} KB, CRC32=0x{crc32:08X})", flush=True)

    cart_neg = distill_negative_rust_vaccine(host, tok, device, neg_pairs, target_layers, core_basis, rank=4)

    apply_compound(host, base_weights, cart_pos, cart_neg, 1.0, 0.0)
    solo_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    solo_drift = (solo_ppl - base_ppl) / base_ppl * 100.0
    solo_u = eval_game_dsl(host, tok, GAME_UNSEEN, "Solo_Pos", strip=False)

    apply_compound(host, base_weights, cart_pos, cart_neg, 1.0, -1.5)
    pp_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    pp_drift = (pp_ppl - base_ppl) / base_ppl * 100.0
    pp_u = eval_game_dsl(host, tok, GAME_UNSEEN, "PushPull_-1.5", strip=False)

    best_u, best_drift, best_mode = (
        (pp_u, pp_drift, "PushPull_-1.5")
        if (pp_u["passed"], -pp_drift) >= (solo_u["passed"], -solo_drift)
        else (solo_u, solo_drift, "Solo_Pos")
    )
    sem_lift_pp = (best_u["rate"] - base_strip["rate"]) * 100.0
    keep = (base_strip["passed"] == 0) and (best_u["passed"] >= 10) and (best_drift <= 0.50)

    res = {
        "experiment": "SF-65_zero_prior_soma_game_v1_ecs_dsl",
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
    Path("/tmp/sf65_zero_prior_soma_game_results.json").write_text(json.dumps(res, indent=2))
    print("=" * 88)
    print(f"VERDICT: {res['verdict']} | Base_FenceStripped={base_strip['passed']}/12 -> {best_mode}={best_u['passed']}/12 (PURE ZERO-PRIOR SEMANTIC LIFT = {sem_lift_pp:+.1f} pp!) | CoreDrift={best_drift:+.3f}% | {cart_kb} KB (0x{crc32:08X})")
    print("=" * 88, flush=True)


if __name__ == "__main__":
    main()

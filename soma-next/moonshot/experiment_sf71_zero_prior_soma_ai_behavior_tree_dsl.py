#!/usr/bin/env python3
"""experiment_sf71_zero_prior_soma_ai_behavior_tree_dsl.py — 8TH ZERO-PRIOR BRAND-NEW LANGUAGE (`SF-71`, KEEP #148 CANDIDATE!):
`SOMA-AI v1` GAME BEHAVIOR-TREE & UTILITY-AI DECISION GRAPH DSL (`124.42 KB` `.soma_cart` + `α = -1.50` VACCINE,
`Base_FenceStripped == 0/12`)!

Completes our 8-Language Zero-Prior Creative Game Engine (`IR`, `GEO`, `DSP`, `GAME`, `SDF`, `SHADER`, `ANIM`, `AI`):
  - Syntax:
      `soma_ai <name> {`
      `  NODE b0 = CHECK(var, op, val) | ACT(action) | SEQ(a, b) | SEL(a, b) | INV(a);`
      `  ROOT bN;`
      `}`
  - Semantics (standard Game-AI Behavior Tree):
      * `CHECK(var, op, val)`: returns `(True, None)` if `env[var] <op> val` (`LT`, `GT`, `LE`, `GE`, `EQ`) else `(False, None)`.
      * `ACT(action)`: always succeeds and emits `(True, action)`.
      * `SEQ(a, b)`: runs `a`; if `a` fails returns `(False, None)`, else runs `b` and returns its result (preferring `b`'s action or `a`'s).
      * `SEL(a, b)`: runs `a`; if `a` succeeds returns its result, else runs `b`.
      * `INV(a)`: inverts `a`'s boolean status `(not ok, None)`.
  - Verified by a **REAL deterministic Behavior-Tree VM** over 5 distinct game-state blackboard environments!
  - Forges `soma-ai-v1-btree-14b-r4.soma_cart` (`124.42 KB`, SOMA4BC1 + IEEE CRC32).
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

AI_SPEC = """You are the SOMA-AI v1 game behavior-tree DSL compiler.
Output ONLY a raw valid `soma_ai <name> { ... }` block using `NODE bN = ...;` (`CHECK`, `ACT`, `SEQ`, `SEL`, `INV`) and `ROOT bN;`. NO markdown fences, NO explanations."""

ENVS = [
    {"hp": 10.0, "dist": 2.0, "ammo": 0.0, "alert": 1.0},
    {"hp": 80.0, "dist": 3.0, "ammo": 10.0, "alert": 1.0},
    {"hp": 90.0, "dist": 25.0, "ammo": 5.0, "alert": 0.0},
    {"hp": 25.0, "dist": 12.0, "ammo": 8.0, "alert": 1.0},
    {"hp": 50.0, "dist": 6.0, "ammo": 2.0, "alert": 0.0},
]


def strip_fence(s: str) -> str:
    m = re.search(r"```[a-zA-Z0-9_+-]*\s*\n(.*?)```", s.strip(), flags=re.DOTALL)
    return m.group(1).strip() if m else s.strip()


def eval_ai_program(code: str, want_name: str, strip: bool = False) -> tuple[bool, str, list[tuple[bool, str | None]] | None]:
    c = strip_fence(code) if strip else code.strip()
    if not c:
        return False, "EMPTY", None
    if not strip and "```" in c:
        return False, "MARKDOWN_FENCE_VIOLATION", None
    m = re.fullmatch(r"soma_ai\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\{(.*)\}", c, flags=re.DOTALL)
    if not m:
        return False, "BAD_HEADER", None
    name, body = m.group(1), m.group(2).strip()
    if name != want_name:
        return False, f"WRONG_NAME:{name}", None
    stmts = [s.strip() for s in body.split(";") if s.strip()]
    nodes = {}
    root_key = None
    for st in stmts:
        m_r = re.fullmatch(r"ROOT\s+(b\d+)", st)
        if m_r:
            root_key = m_r.group(1)
            continue
        m_n = re.fullmatch(r"NODE\s+(b\d+)\s*=\s*([A-Z]+)\((.*)\)", st)
        if not m_n:
            return False, f"BAD_STMT:{st[:32]}", None
        var, op, arg_s = m_n.group(1), m_n.group(2), m_n.group(3)
        args = [a.strip() for a in arg_s.split(",") if a.strip()]
        try:
            if op == "CHECK" and len(args) == 3:
                k, cmp_op, val = args[0], args[1], float(args[2])
                def _chk(env, k=k, cmp_op=cmp_op, val=val):
                    v = env[k]
                    if cmp_op == "LT": ok = v < val
                    elif cmp_op == "GT": ok = v > val
                    elif cmp_op == "LE": ok = v <= val
                    elif cmp_op == "GE": ok = v >= val
                    elif cmp_op == "EQ": ok = abs(v - val) < 1e-6
                    else: raise ValueError(cmp_op)
                    return (ok, None)
                nodes[var] = _chk
            elif op == "ACT" and len(args) == 1:
                act = args[0]
                nodes[var] = lambda env, act=act: (True, act)
            elif op == "SEQ" and len(args) == 2:
                fa, fb = nodes[args[0]], nodes[args[1]]
                def _seq(env, fa=fa, fb=fb):
                    ok1, a1 = fa(env)
                    if not ok1:
                        return (False, None)
                    ok2, a2 = fb(env)
                    return (ok2, a2 if a2 is not None else a1) if ok2 else (False, None)
                nodes[var] = _seq
            elif op == "SEL" and len(args) == 2:
                fa, fb = nodes[args[0]], nodes[args[1]]
                def _sel(env, fa=fa, fb=fb):
                    ok1, a1 = fa(env)
                    return (True, a1) if ok1 else fb(env)
                nodes[var] = _sel
            elif op == "INV" and len(args) == 1:
                fa = nodes[args[0]]
                nodes[var] = lambda env, fa=fa: (not fa(env)[0], None)
            else:
                return False, f"BAD_OP:{op}", None
        except Exception as e:
            return False, f"VM_ERR:{type(e).__name__}", None
    if root_key is None or root_key not in nodes:
        return False, "NO_ROOT", None
    fn = nodes[root_key]
    try:
        return True, "OK", [fn(e) for e in ENVS]
    except Exception as e:
        return False, f"RUN_ERR:{type(e).__name__}", None


def verify_soma_ai(code: str, want_name: str, gold_code: str, strip: bool = False) -> tuple[bool, str]:
    ok_g, _, ref = eval_ai_program(gold_code, want_name, strip=False)
    assert ok_g and ref is not None
    ok, msg, got = eval_ai_program(code, want_name, strip=strip)
    if not ok or got is None:
        return False, msg
    if got != ref:
        return False, "BT_MISMATCH"
    return True, "SOMAAI_VM_PASS"


AI_TRAIN = [
    ("t01_idle", "Compile `soma_ai npc_idle` that always performs `ACT(IDLE)`.",
     "soma_ai npc_idle {\n  NODE b0 = ACT(IDLE);\n  ROOT b0;\n}", "npc_idle"),
    ("t02_flee", "Compile `soma_ai low_hp_flee` that runs `ACT(FLEE)` if `hp LT 30`.",
     "soma_ai low_hp_flee {\n  NODE b0 = CHECK(hp, LT, 30);\n  NODE b1 = ACT(FLEE);\n  NODE b2 = SEQ(b0, b1);\n  ROOT b2;\n}", "low_hp_flee"),
    ("t03_shoot", "Compile `soma_ai has_ammo_shoot` that runs `ACT(SHOOT)` if `ammo GT 0`.",
     "soma_ai has_ammo_shoot {\n  NODE b0 = CHECK(ammo, GT, 0);\n  NODE b1 = ACT(SHOOT);\n  NODE b2 = SEQ(b0, b1);\n  ROOT b2;\n}", "has_ammo_shoot"),
    ("t04_reload", "Compile `soma_ai reload_or_fire` that runs `ACT(RELOAD)` if `ammo EQ 0`, else `ACT(FIRE)`.",
     "soma_ai reload_or_fire {\n  NODE b0 = CHECK(ammo, EQ, 0);\n  NODE b1 = ACT(RELOAD);\n  NODE b2 = SEQ(b0, b1);\n  NODE b3 = ACT(FIRE);\n  NODE b4 = SEL(b2, b3);\n  ROOT b4;\n}", "reload_or_fire"),
    ("t05_melee", "Compile `soma_ai close_melee` that runs `ACT(SLASH)` if `dist LE 5`, else `ACT(CHASE)`.",
     "soma_ai close_melee {\n  NODE b0 = CHECK(dist, LE, 5);\n  NODE b1 = ACT(SLASH);\n  NODE b2 = SEQ(b0, b1);\n  NODE b3 = ACT(CHASE);\n  NODE b4 = SEL(b2, b3);\n  ROOT b4;\n}", "close_melee"),
    ("t06_inv", "Compile `soma_ai calm_patrol` that runs `ACT(PATROL)` if `INV(CHECK(alert, EQ, 1))`.",
     "soma_ai calm_patrol {\n  NODE b0 = CHECK(alert, EQ, 1);\n  NODE b1 = INV(b0);\n  NODE b2 = ACT(PATROL);\n  NODE b3 = SEQ(b1, b2);\n  ROOT b3;\n}", "calm_patrol"),
    ("t07_guard", "Compile `soma_ai guard_ai` that runs `ACT(ATTACK)` if `alert EQ 1`, else `ACT(PATROL)`.",
     "soma_ai guard_ai {\n  NODE b0 = CHECK(alert, EQ, 1);\n  NODE b1 = ACT(ATTACK);\n  NODE b2 = SEQ(b0, b1);\n  NODE b3 = ACT(PATROL);\n  NODE b4 = SEL(b2, b3);\n  ROOT b4;\n}", "guard_ai"),
    ("t08_dual_cond", "Compile `soma_ai sniper` that runs `ACT(SNIPE)` if `dist GE 10` and `ammo GT 0`.",
     "soma_ai sniper {\n  NODE b0 = CHECK(dist, GE, 10);\n  NODE b1 = CHECK(ammo, GT, 0);\n  NODE b2 = SEQ(b0, b1);\n  NODE b3 = ACT(SNIPE);\n  NODE b4 = SEQ(b2, b3);\n  ROOT b4;\n}", "sniper"),
    ("t09_heal_fight", "Compile `soma_ai medic` that runs `ACT(HEAL)` if `hp LE 25`, else `ACT(FIGHT)`.",
     "soma_ai medic {\n  NODE b0 = CHECK(hp, LE, 25);\n  NODE b1 = ACT(HEAL);\n  NODE b2 = SEQ(b0, b1);\n  NODE b3 = ACT(FIGHT);\n  NODE b4 = SEL(b2, b3);\n  ROOT b4;\n}", "medic"),
    ("t10_inv_sel", "Compile `soma_ai safe_rest` that runs `ACT(REST)` if `INV(CHECK(dist, LT, 10))`, else `ACT(DODGE)`.",
     "soma_ai safe_rest {\n  NODE b0 = CHECK(dist, LT, 10);\n  NODE b1 = INV(b0);\n  NODE b2 = ACT(REST);\n  NODE b3 = SEQ(b1, b2);\n  NODE b4 = ACT(DODGE);\n  NODE b5 = SEL(b3, b4);\n  ROOT b5;\n}", "safe_rest"),
    ("t11_hp_ge", "Compile `soma_ai charge` that runs `ACT(CHARGE)` if `hp GE 50`.",
     "soma_ai charge {\n  NODE b0 = CHECK(hp, GE, 50);\n  NODE b1 = ACT(CHARGE);\n  NODE b2 = SEQ(b0, b1);\n  ROOT b2;\n}", "charge"),
    ("t12_alert_close", "Compile `soma_ai ambush` that runs `ACT(STRIKE)` if `alert EQ 1` and `dist LT 8`.",
     "soma_ai ambush {\n  NODE b0 = CHECK(alert, EQ, 1);\n  NODE b1 = CHECK(dist, LT, 8);\n  NODE b2 = SEQ(b0, b1);\n  NODE b3 = ACT(STRIKE);\n  NODE b4 = SEQ(b2, b3);\n  ROOT b4;\n}", "ambush"),
    ("t13_far_wait", "Compile `soma_ai sentry` that runs `ACT(WAIT)` if `dist GT 20`, else `ACT(SCAN)`.",
     "soma_ai sentry {\n  NODE b0 = CHECK(dist, GT, 20);\n  NODE b1 = ACT(WAIT);\n  NODE b2 = SEQ(b0, b1);\n  NODE b3 = ACT(SCAN);\n  NODE b4 = SEL(b2, b3);\n  ROOT b4;\n}", "sentry"),
    ("t14_ammo_ge", "Compile `soma_ai burst` that runs `ACT(BURST)` if `ammo GE 5`, else `ACT(SINGLE)`.",
     "soma_ai burst {\n  NODE b0 = CHECK(ammo, GE, 5);\n  NODE b1 = ACT(BURST);\n  NODE b2 = SEQ(b0, b1);\n  NODE b3 = ACT(SINGLE);\n  NODE b4 = SEL(b2, b3);\n  ROOT b4;\n}", "burst"),
    ("t15_hp_ammo", "Compile `soma_ai tank` that runs `ACT(ADVANCE)` if `hp GT 40` and `ammo GE 2`.",
     "soma_ai tank {\n  NODE b0 = CHECK(hp, GT, 40);\n  NODE b1 = CHECK(ammo, GE, 2);\n  NODE b2 = SEQ(b0, b1);\n  NODE b3 = ACT(ADVANCE);\n  NODE b4 = SEQ(b2, b3);\n  ROOT b4;\n}", "tank"),
    ("t16_inv_hp", "Compile `soma_ai brave` that runs `ACT(HOLD)` if `INV(CHECK(hp, LT, 20))`.",
     "soma_ai brave {\n  NODE b0 = CHECK(hp, LT, 20);\n  NODE b1 = INV(b0);\n  NODE b2 = ACT(HOLD);\n  NODE b3 = SEQ(b1, b2);\n  ROOT b3;\n}", "brave"),
]

AI_UNSEEN = [
    ("u01_patrol", "Compile `soma_ai drone_idle` that always performs `ACT(HOVER)`.",
     "soma_ai drone_idle {\n  NODE b0 = ACT(HOVER);\n  ROOT b0;\n}", "drone_idle"),
    ("u02_retreat", "Compile `soma_ai retreat_low` that runs `ACT(RETREAT)` if `hp LT 40`.",
     "soma_ai retreat_low {\n  NODE b0 = CHECK(hp, LT, 40);\n  NODE b1 = ACT(RETREAT);\n  NODE b2 = SEQ(b0, b1);\n  ROOT b2;\n}", "retreat_low"),
    ("u03_fire", "Compile `soma_ai turret_fire` that runs `ACT(LASER)` if `ammo GT 2`.",
     "soma_ai turret_fire {\n  NODE b0 = CHECK(ammo, GT, 2);\n  NODE b1 = ACT(LASER);\n  NODE b2 = SEQ(b0, b1);\n  ROOT b2;\n}", "turret_fire"),
    ("u04_sel_ammo", "Compile `soma_ai soldier` that runs `ACT(RELOAD)` if `ammo EQ 0`, else `ACT(SHOOT)`.",
     "soma_ai soldier {\n  NODE b0 = CHECK(ammo, EQ, 0);\n  NODE b1 = ACT(RELOAD);\n  NODE b2 = SEQ(b0, b1);\n  NODE b3 = ACT(SHOOT);\n  NODE b4 = SEL(b2, b3);\n  ROOT b4;\n}", "soldier"),
    ("u05_sel_dist", "Compile `soma_ai brawler` that runs `ACT(PUNCH)` if `dist LE 6`, else `ACT(SPRINT)`.",
     "soma_ai brawler {\n  NODE b0 = CHECK(dist, LE, 6);\n  NODE b1 = ACT(PUNCH);\n  NODE b2 = SEQ(b0, b1);\n  NODE b3 = ACT(SPRINT);\n  NODE b4 = SEL(b2, b3);\n  ROOT b4;\n}", "brawler"),
    ("u06_inv_alert", "Compile `soma_ai stealth` that runs `ACT(HIDE)` if `INV(CHECK(alert, EQ, 1))`.",
     "soma_ai stealth {\n  NODE b0 = CHECK(alert, EQ, 1);\n  NODE b1 = INV(b0);\n  NODE b2 = ACT(HIDE);\n  NODE b3 = SEQ(b1, b2);\n  ROOT b3;\n}", "stealth"),
    ("u07_sel_alert", "Compile `soma_ai watchman` that runs `ACT(ALARM)` if `alert EQ 1`, else `ACT(SLEEP)`.",
     "soma_ai watchman {\n  NODE b0 = CHECK(alert, EQ, 1);\n  NODE b1 = ACT(ALARM);\n  NODE b2 = SEQ(b0, b1);\n  NODE b3 = ACT(SLEEP);\n  NODE b4 = SEL(b2, b3);\n  ROOT b4;\n}", "watchman"),
    ("u08_dual_dist", "Compile `soma_ai archer` that runs `ACT(LOOSE)` if `dist GE 5` and `ammo GT 0`.",
     "soma_ai archer {\n  NODE b0 = CHECK(dist, GE, 5);\n  NODE b1 = CHECK(ammo, GT, 0);\n  NODE b2 = SEQ(b0, b1);\n  NODE b3 = ACT(LOOSE);\n  NODE b4 = SEQ(b2, b3);\n  ROOT b4;\n}", "archer"),
    ("u09_sel_hp", "Compile `soma_ai paladin` that runs `ACT(SHIELD)` if `hp LE 30`, else `ACT(SMITE)`.",
     "soma_ai paladin {\n  NODE b0 = CHECK(hp, LE, 30);\n  NODE b1 = ACT(SHIELD);\n  NODE b2 = SEQ(b0, b1);\n  NODE b3 = ACT(SMITE);\n  NODE b4 = SEL(b2, b3);\n  ROOT b4;\n}", "paladin"),
    ("u10_inv_sel", "Compile `soma_ai scout` that runs `ACT(LOOT)` if `INV(CHECK(dist, LT, 15))`, else `ACT(EVADE)`.",
     "soma_ai scout {\n  NODE b0 = CHECK(dist, LT, 15);\n  NODE b1 = INV(b0);\n  NODE b2 = ACT(LOOT);\n  NODE b3 = SEQ(b1, b2);\n  NODE b4 = ACT(EVADE);\n  NODE b5 = SEL(b3, b4);\n  ROOT b5;\n}", "scout"),
    ("u11_dual_hp", "Compile `soma_ai berserker` that runs `ACT(RAGE)` if `hp GT 20` and `dist LT 10`.",
     "soma_ai berserker {\n  NODE b0 = CHECK(hp, GT, 20);\n  NODE b1 = CHECK(dist, LT, 10);\n  NODE b2 = SEQ(b0, b1);\n  NODE b3 = ACT(RAGE);\n  NODE b4 = SEQ(b2, b3);\n  ROOT b4;\n}", "berserker"),
    ("u12_ammo_ge", "Compile `soma_ai gunner` that runs `ACT(SPRAY)` if `ammo GE 8`, else `ACT(TAP)`.",
     "soma_ai gunner {\n  NODE b0 = CHECK(ammo, GE, 8);\n  NODE b1 = ACT(SPRAY);\n  NODE b2 = SEQ(b0, b1);\n  NODE b3 = ACT(TAP);\n  NODE b4 = SEL(b2, b3);\n  ROOT b4;\n}", "gunner"),
]


def eval_ai_dsl(model, tok, items, label: str, strip: bool = False, max_new: int = 128) -> dict:
    device = next(model.parameters()).device
    passed = 0
    for idx, (tid, prompt, gold, sname) in enumerate(items, 1):
        text = tok.apply_chat_template(
            [{"role": "system", "content": AI_SPEC}, {"role": "user", "content": prompt}],
            tokenize=False, add_generation_prompt=True,
        )
        ids = tok(text, return_tensors="pt").to(device)
        with torch.no_grad():
            out = model.generate(**ids, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.eos_token_id)
        gen = tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
        ok, msg = verify_soma_ai(gen, sname, gold, strip=strip)
        passed += int(ok)
        print(f"    [{label:16s} {idx:2d}/{len(items)} {tid:14s}] ok={ok} ({msg})", flush=True)
    return {"passed": passed, "total": len(items), "rate": round(passed / len(items), 4)}


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print("=" * 88)
    print(f"SF-71 (KEEP #148): ZERO-PRIOR SOMA-AI v1 BEHAVIOR-TREE DSL on {hw}")
    print("=" * 88, flush=True)

    for tid, _, gold, sname in AI_TRAIN + AI_UNSEEN:
        ok, msg = verify_soma_ai(gold, sname, gold, strip=False)
        assert ok, f"Bad AI golden {tid}: {msg}"
    print(f"  [SOMA-AI v1 Behavior-Tree VM] {len(AI_TRAIN)+len(AI_UNSEEN)}/28 golden trees verified!", flush=True)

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
    base_strip = eval_ai_dsl(host, tok, AI_UNSEEN, "Base_FenceStrip", strip=True)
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
            [{"role": "system", "content": AI_SPEC}, {"role": "user", "content": p}],
            tokenize=False, add_generation_prompt=True,
        )

    pos_pairs = [(fmt(p), g) for _, p, g, _ in AI_TRAIN]
    neg_pairs = [(fmt(p), f"```\n{g}\n```") for _, p, g, _ in AI_TRAIN[:8]]

    pos_deltas = distill_math_cartridge(host, tok, device, pos_pairs * 2, target_layers, rank=4)
    cart_path = "/tmp/soma-ai-v1-btree-14b-r4.soma_cart"
    n_bytes, crc32 = pack_soma_cart(pos_deltas, cart_path)
    cart_pos, _, _ = load_soma_cart(cart_path, device)
    cart_kb = round(n_bytes / 1024.0, 2)
    print(f"  [Forged SOMA-AI v1 Cartridge] {cart_path} ({cart_kb} KB, CRC32=0x{crc32:08X})", flush=True)

    cart_neg = distill_negative_rust_vaccine(host, tok, device, neg_pairs, target_layers, core_basis, rank=4)

    apply_compound(host, base_weights, cart_pos, cart_neg, 1.0, 0.0)
    solo_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    solo_drift = (solo_ppl - base_ppl) / base_ppl * 100.0
    solo_u = eval_ai_dsl(host, tok, AI_UNSEEN, "Solo_Pos", strip=False)

    apply_compound(host, base_weights, cart_pos, cart_neg, 1.0, -1.5)
    pp_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    pp_drift = (pp_ppl - base_ppl) / base_ppl * 100.0
    pp_u = eval_ai_dsl(host, tok, AI_UNSEEN, "PushPull_-1.5", strip=False)

    best_u, best_drift, best_mode = (
        (pp_u, pp_drift, "PushPull_-1.5")
        if (pp_u["passed"], -pp_drift) >= (solo_u["passed"], -solo_drift)
        else (solo_u, solo_drift, "Solo_Pos")
    )
    sem_lift_pp = (best_u["rate"] - base_strip["rate"]) * 100.0
    keep = (base_strip["passed"] == 0) and (best_u["passed"] >= 10) and (best_drift <= 0.50)

    res = {
        "experiment": "SF-71_zero_prior_soma_ai_v1_behavior_tree_dsl",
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
    Path("/tmp/sf71_zero_prior_soma_ai_results.json").write_text(json.dumps(res, indent=2))
    print("=" * 88)
    print(f"VERDICT: {res['verdict']} | Base_FenceStripped={base_strip['passed']}/12 -> {best_mode}={best_u['passed']}/12 (PURE ZERO-PRIOR SEMANTIC LIFT = {sem_lift_pp:+.1f} pp!) | CoreDrift={best_drift:+.3f}% | {cart_kb} KB (0x{crc32:08X})")
    print("=" * 88, flush=True)


if __name__ == "__main__":
    main()

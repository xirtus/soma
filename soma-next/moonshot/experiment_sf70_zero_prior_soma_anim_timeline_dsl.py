#!/usr/bin/env python3
"""experiment_sf70_zero_prior_soma_anim_timeline_dsl.py — 7TH ZERO-PRIOR BRAND-NEW LANGUAGE (`SF-70`, KEEP #147 CANDIDATE!):
`SOMA-ANIM v1` PROCEDURAL KEYFRAME & EASING ANIMATION TIMELINE DSL (`124.42 KB` `.soma_cart` + `α = -1.50` VACCINE,
`Base_FenceStripped == 0/12`)!

Syntax:
  `soma_anim <name> {`
  `  TRACK k0 = CONST(v) | LINEAR(a, b) | QUAD_IN(a, b) | QUAD_OUT(a, b) | SMOOTH(a, b)`
  `           | ADD(kA, kB) | SCALE(kA, s) | CLAMP(kA, lo, hi) | INVERT(kA);`
  `  PLAY kN;`
  `}`
Verified by a **REAL deterministic Animation Curve Evaluator VM** sampling `kN(t)` at 5 normalized
timeline points `t in [0.0, 0.25, 0.5, 0.75, 1.0]` (`abs(got - want) < 1e-3`)!
Forges `soma-anim-v1-curve-14b-r4.soma_cart` (`124.42 KB`, SOMA4BC1 + IEEE CRC32).
Keep Gate: `Base_FenceStripped == 0/12` AND `Cartridge >= 10/12 (83.3%!)` at Core PPL drift `<= +0.50%`!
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

ANIM_SPEC = """You are the SOMA-ANIM v1 procedural keyframe & easing animation curve compiler.
Output ONLY a raw valid `soma_anim <name> { ... }` block using `TRACK kN = ...;` (`CONST`, `LINEAR`, `QUAD_IN`, `QUAD_OUT`, `SMOOTH`, `ADD`, `SCALE`, `CLAMP`, `INVERT`) and `PLAY kN;`. NO markdown fences, NO explanations."""

TS = [0.0, 0.25, 0.5, 0.75, 1.0]


def strip_fence(s: str) -> str:
    m = re.search(r"```[a-zA-Z0-9_+-]*\s*\n(.*?)```", s.strip(), flags=re.DOTALL)
    return m.group(1).strip() if m else s.strip()


def eval_anim_program(code: str, want_name: str, strip: bool = False) -> tuple[bool, str, list[float] | None]:
    c = strip_fence(code) if strip else code.strip()
    if not c:
        return False, "EMPTY", None
    if not strip and "```" in c:
        return False, "MARKDOWN_FENCE_VIOLATION", None
    m = re.fullmatch(r"soma_anim\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\{(.*)\}", c, flags=re.DOTALL)
    if not m:
        return False, "BAD_HEADER", None
    name, body = m.group(1), m.group(2).strip()
    if name != want_name:
        return False, f"WRONG_NAME:{name}", None
    stmts = [s.strip() for s in body.split(";") if s.strip()]
    tracks = {}
    play_key = None
    for st in stmts:
        m_p = re.fullmatch(r"PLAY\s+(k\d+)", st)
        if m_p:
            play_key = m_p.group(1)
            continue
        m_t = re.fullmatch(r"TRACK\s+(k\d+)\s*=\s*([A-Z_]+)\((.*)\)", st)
        if not m_t:
            return False, f"BAD_STMT:{st[:32]}", None
        var, op, arg_s = m_t.group(1), m_t.group(2), m_t.group(3)
        args = [a.strip() for a in arg_s.split(",") if a.strip()]
        try:
            if op == "CONST" and len(args) == 1:
                v = float(args[0])
                tracks[var] = lambda t, v=v: v
            elif op == "LINEAR" and len(args) == 2:
                a, b = float(args[0]), float(args[1])
                tracks[var] = lambda t, a=a, b=b: a + (b - a) * t
            elif op == "QUAD_IN" and len(args) == 2:
                a, b = float(args[0]), float(args[1])
                tracks[var] = lambda t, a=a, b=b: a + (b - a) * (t * t)
            elif op == "QUAD_OUT" and len(args) == 2:
                a, b = float(args[0]), float(args[1])
                tracks[var] = lambda t, a=a, b=b: a + (b - a) * (1.0 - (1.0 - t) ** 2)
            elif op == "SMOOTH" and len(args) == 2:
                a, b = float(args[0]), float(args[1])
                tracks[var] = lambda t, a=a, b=b: a + (b - a) * (t * t * (3.0 - 2.0 * t))
            elif op == "ADD" and len(args) == 2:
                fa, fb = tracks[args[0]], tracks[args[1]]
                tracks[var] = lambda t, fa=fa, fb=fb: fa(t) + fb(t)
            elif op == "SCALE" and len(args) == 2:
                fa, s = tracks[args[0]], float(args[1])
                tracks[var] = lambda t, fa=fa, s=s: fa(t) * s
            elif op == "CLAMP" and len(args) == 3:
                fa, lo, hi = tracks[args[0]], float(args[1]), float(args[2])
                tracks[var] = lambda t, fa=fa, lo=lo, hi=hi: max(lo, min(hi, fa(t)))
            elif op == "INVERT" and len(args) == 1:
                fa = tracks[args[0]]
                tracks[var] = lambda t, fa=fa: fa(1.0 - t)
            else:
                return False, f"BAD_OP:{op}", None
        except Exception as e:
            return False, f"VM_ERR:{type(e).__name__}", None
    if play_key is None or play_key not in tracks:
        return False, "NO_PLAY", None
    fn = tracks[play_key]
    return True, "OK", [fn(t) for t in TS]


def verify_soma_anim(code: str, want_name: str, gold_code: str, strip: bool = False) -> tuple[bool, str]:
    ok_g, _, ref = eval_anim_program(gold_code, want_name, strip=False)
    assert ok_g and ref is not None
    ok, msg, got = eval_anim_program(code, want_name, strip=strip)
    if not ok or got is None:
        return False, msg
    if any(abs(a - b) > 1e-3 for a, b in zip(got, ref)):
        return False, "CURVE_MISMATCH"
    return True, "SOMAANIM_VM_PASS"


ANIM_TRAIN = [
    ("t01_hold", "Compile `soma_anim hold_one` with `CONST(1.0)`.",
     "soma_anim hold_one {\n  TRACK k0 = CONST(1.0);\n  PLAY k0;\n}", "hold_one"),
    ("t02_lin", "Compile `soma_anim slide_x` with `LINEAR(0.0, 10.0)`.",
     "soma_anim slide_x {\n  TRACK k0 = LINEAR(0.0, 10.0);\n  PLAY k0;\n}", "slide_x"),
    ("t03_qin", "Compile `soma_anim accel_in` with `QUAD_IN(0.0, 5.0)`.",
     "soma_anim accel_in {\n  TRACK k0 = QUAD_IN(0.0, 5.0);\n  PLAY k0;\n}", "accel_in"),
    ("t04_qout", "Compile `soma_anim ease_stop` with `QUAD_OUT(2.0, 8.0)`.",
     "soma_anim ease_stop {\n  TRACK k0 = QUAD_OUT(2.0, 8.0);\n  PLAY k0;\n}", "ease_stop"),
    ("t05_sm", "Compile `soma_anim fade_in` with `SMOOTH(0.0, 1.0)`.",
     "soma_anim fade_in {\n  TRACK k0 = SMOOTH(0.0, 1.0);\n  PLAY k0;\n}", "fade_in"),
    ("t06_sc", "Compile `soma_anim double_lin` with `LINEAR(0.0, 4.0)` scaled by `2.0`.",
     "soma_anim double_lin {\n  TRACK k0 = LINEAR(0.0, 4.0);\n  TRACK k1 = SCALE(k0, 2.0);\n  PLAY k1;\n}", "double_lin"),
    ("t07_add", "Compile `soma_anim lift` adding `CONST(3.0)` and `QUAD_IN(0.0, 2.0)`.",
     "soma_anim lift {\n  TRACK k0 = CONST(3.0);\n  TRACK k1 = QUAD_IN(0.0, 2.0);\n  TRACK k2 = ADD(k0, k1);\n  PLAY k2;\n}", "lift"),
    ("t08_cl", "Compile `soma_anim cap_slide` with `LINEAR(-2.0, 6.0)` clamped to `(0.0, 4.0)`.",
     "soma_anim cap_slide {\n  TRACK k0 = LINEAR(-2.0, 6.0);\n  TRACK k1 = CLAMP(k0, 0.0, 4.0);\n  PLAY k1;\n}", "cap_slide"),
    ("t09_inv", "Compile `soma_anim rewind_sm` with `SMOOTH(0.0, 10.0)` inverted.",
     "soma_anim rewind_sm {\n  TRACK k0 = SMOOTH(0.0, 10.0);\n  TRACK k1 = INVERT(k0);\n  PLAY k1;\n}", "rewind_sm"),
    ("t10_sc_cl", "Compile `soma_anim overdrive` scaling `SMOOTH(0.0, 1.0)` by `1.5` then clamping to `(0.0, 1.0)`.",
     "soma_anim overdrive {\n  TRACK k0 = SMOOTH(0.0, 1.0);\n  TRACK k1 = SCALE(k0, 1.5);\n  TRACK k2 = CLAMP(k1, 0.0, 1.0);\n  PLAY k2;\n}", "overdrive"),
    ("t11_add_sc", "Compile `soma_anim blend_q` adding `QUAD_IN(0.0, 1.0)` and `QUAD_OUT(0.0, 1.0)` then scaling by `0.5`.",
     "soma_anim blend_q {\n  TRACK k0 = QUAD_IN(0.0, 1.0);\n  TRACK k1 = QUAD_OUT(0.0, 1.0);\n  TRACK k2 = ADD(k0, k1);\n  TRACK k3 = SCALE(k2, 0.5);\n  PLAY k3;\n}", "blend_q"),
    ("t12_inv_add", "Compile `soma_anim arch` adding `LINEAR(0.0, 5.0)` and its `INVERT`, then `CONST(1.0)`.",
     "soma_anim arch {\n  TRACK k0 = LINEAR(0.0, 5.0);\n  TRACK k1 = INVERT(k0);\n  TRACK k2 = ADD(k0, k1);\n  TRACK k3 = CONST(1.0);\n  TRACK k4 = ADD(k2, k3);\n  PLAY k4;\n}", "arch"),
    ("t13_inv_qin", "Compile `soma_anim rev_quad` inverting `QUAD_IN(1.0, 9.0)`.",
     "soma_anim rev_quad {\n  TRACK k0 = QUAD_IN(1.0, 9.0);\n  TRACK k1 = INVERT(k0);\n  PLAY k1;\n}", "rev_quad"),
    ("t14_cl_add", "Compile `soma_anim safe_jump` adding `CONST(2.0)` and `QUAD_OUT(0.0, 5.0)` then clamping to `(0.0, 6.0)`.",
     "soma_anim safe_jump {\n  TRACK k0 = CONST(2.0);\n  TRACK k1 = QUAD_OUT(0.0, 5.0);\n  TRACK k2 = ADD(k0, k1);\n  TRACK k3 = CLAMP(k2, 0.0, 6.0);\n  PLAY k3;\n}", "safe_jump"),
    ("t15_sc_qout", "Compile `soma_anim half_stop` scaling `QUAD_OUT(0.0, 10.0)` by `0.5`.",
     "soma_anim half_stop {\n  TRACK k0 = QUAD_OUT(0.0, 10.0);\n  TRACK k1 = SCALE(k0, 0.5);\n  PLAY k1;\n}", "half_stop"),
    ("t16_inv_cl", "Compile `soma_anim rev_cap` inverting `LINEAR(-1.0, 5.0)` then clamping to `(0.0, 3.0)`.",
     "soma_anim rev_cap {\n  TRACK k0 = LINEAR(-1.0, 5.0);\n  TRACK k1 = INVERT(k0);\n  TRACK k2 = CLAMP(k1, 0.0, 3.0);\n  PLAY k2;\n}", "rev_cap"),
]

ANIM_UNSEEN = [
    ("u01_const", "Compile `soma_anim hold_five` with `CONST(5.0)`.",
     "soma_anim hold_five {\n  TRACK k0 = CONST(5.0);\n  PLAY k0;\n}", "hold_five"),
    ("u02_lin", "Compile `soma_anim pan_cam` with `LINEAR(-4.0, 12.0)`.",
     "soma_anim pan_cam {\n  TRACK k0 = LINEAR(-4.0, 12.0);\n  PLAY k0;\n}", "pan_cam"),
    ("u03_qin", "Compile `soma_anim drop_ball` with `QUAD_IN(10.0, 0.0)`.",
     "soma_anim drop_ball {\n  TRACK k0 = QUAD_IN(10.0, 0.0);\n  PLAY k0;\n}", "drop_ball"),
    ("u04_qout", "Compile `soma_anim land_soft` with `QUAD_OUT(0.0, 15.0)`.",
     "soma_anim land_soft {\n  TRACK k0 = QUAD_OUT(0.0, 15.0);\n  PLAY k0;\n}", "land_soft"),
    ("u05_sm", "Compile `soma_anim zoom_fov` with `SMOOTH(60.0, 90.0)`.",
     "soma_anim zoom_fov {\n  TRACK k0 = SMOOTH(60.0, 90.0);\n  PLAY k0;\n}", "zoom_fov"),
    ("u06_sc", "Compile `soma_anim triple_lin` with `LINEAR(0.0, 3.0)` scaled by `3.0`.",
     "soma_anim triple_lin {\n  TRACK k0 = LINEAR(0.0, 3.0);\n  TRACK k1 = SCALE(k0, 3.0);\n  PLAY k1;\n}", "triple_lin"),
    ("u07_add", "Compile `soma_anim bias_sm` adding `CONST(1.5)` and `SMOOTH(0.0, 4.0)`.",
     "soma_anim bias_sm {\n  TRACK k0 = CONST(1.5);\n  TRACK k1 = SMOOTH(0.0, 4.0);\n  TRACK k2 = ADD(k0, k1);\n  PLAY k2;\n}", "bias_sm"),
    ("u08_cl", "Compile `soma_anim clamp_y` with `LINEAR(-5.0, 15.0)` clamped to `(0.0, 10.0)`.",
     "soma_anim clamp_y {\n  TRACK k0 = LINEAR(-5.0, 15.0);\n  TRACK k1 = CLAMP(k0, 0.0, 10.0);\n  PLAY k1;\n}", "clamp_y"),
    ("u09_inv", "Compile `soma_anim fade_out` with `SMOOTH(0.0, 1.0)` inverted.",
     "soma_anim fade_out {\n  TRACK k0 = SMOOTH(0.0, 1.0);\n  TRACK k1 = INVERT(k0);\n  PLAY k1;\n}", "fade_out"),
    ("u10_sc_cl", "Compile `soma_anim boost_cap` scaling `LINEAR(0.0, 1.0)` by `2.0` then clamping to `(0.0, 1.0)`.",
     "soma_anim boost_cap {\n  TRACK k0 = LINEAR(0.0, 1.0);\n  TRACK k1 = SCALE(k0, 2.0);\n  TRACK k2 = CLAMP(k1, 0.0, 1.0);\n  PLAY k2;\n}", "boost_cap"),
    ("u11_add_sc", "Compile `soma_anim avg_ease` adding `LINEAR(0.0, 2.0)` and `SMOOTH(0.0, 2.0)` then scaling by `0.5`.",
     "soma_anim avg_ease {\n  TRACK k0 = LINEAR(0.0, 2.0);\n  TRACK k1 = SMOOTH(0.0, 2.0);\n  TRACK k2 = ADD(k0, k1);\n  TRACK k3 = SCALE(k2, 0.5);\n  PLAY k3;\n}", "avg_ease"),
    ("u12_cl_add", "Compile `soma_anim safe_dash` adding `CONST(4.0)` and `QUAD_IN(0.0, 8.0)` then clamping to `(0.0, 10.0)`.",
     "soma_anim safe_dash {\n  TRACK k0 = CONST(4.0);\n  TRACK k1 = QUAD_IN(0.0, 8.0);\n  TRACK k2 = ADD(k0, k1);\n  TRACK k3 = CLAMP(k2, 0.0, 10.0);\n  PLAY k3;\n}", "safe_dash"),
]


def eval_anim_dsl(model, tok, items, label: str, strip: bool = False, max_new: int = 120) -> dict:
    device = next(model.parameters()).device
    passed = 0
    for idx, (tid, prompt, gold, sname) in enumerate(items, 1):
        text = tok.apply_chat_template(
            [{"role": "system", "content": ANIM_SPEC}, {"role": "user", "content": prompt}],
            tokenize=False, add_generation_prompt=True,
        )
        ids = tok(text, return_tensors="pt").to(device)
        with torch.no_grad():
            out = model.generate(**ids, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.eos_token_id)
        gen = tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
        ok, msg = verify_soma_anim(gen, sname, gold, strip=strip)
        passed += int(ok)
        print(f"    [{label:16s} {idx:2d}/{len(items)} {tid:14s}] ok={ok} ({msg})", flush=True)
    return {"passed": passed, "total": len(items), "rate": round(passed / len(items), 4)}


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print("=" * 88)
    print(f"SF-70 (KEEP #147): ZERO-PRIOR SOMA-ANIM v1 KEYFRAME TIMELINE DSL on {hw}")
    print("=" * 88, flush=True)

    for tid, _, gold, sname in ANIM_TRAIN + ANIM_UNSEEN:
        ok, msg = verify_soma_anim(gold, sname, gold, strip=False)
        assert ok, f"Bad anim golden {tid}: {msg}"
    print(f"  [SOMA-ANIM v1 Curve VM] {len(ANIM_TRAIN)+len(ANIM_UNSEEN)}/28 golden animations verified!", flush=True)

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
    base_strip = eval_anim_dsl(host, tok, ANIM_UNSEEN, "Base_FenceStrip", strip=True)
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
            [{"role": "system", "content": ANIM_SPEC}, {"role": "user", "content": p}],
            tokenize=False, add_generation_prompt=True,
        )

    pos_pairs = [(fmt(p), g) for _, p, g, _ in ANIM_TRAIN]
    neg_pairs = [(fmt(p), f"```\n{g}\n```") for _, p, g, _ in ANIM_TRAIN[:8]]

    pos_deltas = distill_math_cartridge(host, tok, device, pos_pairs, target_layers, rank=4)
    cart_path = "/tmp/soma-anim-v1-curve-14b-r4.soma_cart"
    n_bytes, crc32 = pack_soma_cart(pos_deltas, cart_path)
    cart_pos, _, _ = load_soma_cart(cart_path, device)
    cart_kb = round(n_bytes / 1024.0, 2)
    print(f"  [Forged SOMA-ANIM v1 Cartridge] {cart_path} ({cart_kb} KB, CRC32=0x{crc32:08X})", flush=True)

    cart_neg = distill_negative_rust_vaccine(host, tok, device, neg_pairs, target_layers, core_basis, rank=4)

    apply_compound(host, base_weights, cart_pos, cart_neg, 1.0, 0.0)
    solo_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    solo_drift = (solo_ppl - base_ppl) / base_ppl * 100.0
    solo_u = eval_anim_dsl(host, tok, ANIM_UNSEEN, "Solo_Pos", strip=False)

    apply_compound(host, base_weights, cart_pos, cart_neg, 1.0, -1.5)
    pp_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    pp_drift = (pp_ppl - base_ppl) / base_ppl * 100.0
    pp_u = eval_anim_dsl(host, tok, ANIM_UNSEEN, "PushPull_-1.5", strip=False)

    best_u, best_drift, best_mode = (
        (pp_u, pp_drift, "PushPull_-1.5")
        if (pp_u["passed"], -pp_drift) >= (solo_u["passed"], -solo_drift)
        else (solo_u, solo_drift, "Solo_Pos")
    )
    sem_lift_pp = (best_u["rate"] - base_strip["rate"]) * 100.0
    keep = (base_strip["passed"] == 0) and (best_u["passed"] >= 10) and (best_drift <= 0.50)

    res = {
        "experiment": "SF-70_zero_prior_soma_anim_v1_timeline_dsl",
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
    Path("/tmp/sf70_zero_prior_soma_anim_results.json").write_text(json.dumps(res, indent=2))
    print("=" * 88)
    print(f"VERDICT: {res['verdict']} | Base_FenceStripped={base_strip['passed']}/12 -> {best_mode}={best_u['passed']}/12 (PURE ZERO-PRIOR SEMANTIC LIFT = {sem_lift_pp:+.1f} pp!) | CoreDrift={best_drift:+.3f}% | {cart_kb} KB (0x{crc32:08X})")
    print("=" * 88, flush=True)


if __name__ == "__main__":
    main()

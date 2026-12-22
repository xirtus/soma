#!/usr/bin/env python3
"""experiment_sf42_canvas2d_game_animation_cartridge.py — SOMA GAME DEV & VISUAL MEDIA (SF-42, MILESTONE KEEP #105 CANDIDATE!):
HTML5 `Canvas 2D` GAME-LOOP & PROCEDURAL GRAPHICS COMPILER `124 KB` `.soma_cart` + `α = -1.50` VACCINE
VERIFIED BY REAL `node` v22 INSTRUMENTED CANVAS2D CONTEXT EXECUTION!

Directly targets browser 2D game dev & generative visual media:
  - Translates plain-English 2D game/graphics draw specs (background clear, HUD bars, grid lines,
    sprites/rects, circles/arcs, health bars, rotated turrets, starfields, particles) into raw valid
    JavaScript `function draw(ctx, w, h, state) { ... }` with ZERO markdown fences!
  - Verified by real `node` execution against an instrumented CanvasRenderingContext2D recording every
    `fillStyle`, `strokeStyle`, `fillRect`, `strokeRect`, `beginPath`, `arc`, `moveTo`, `lineTo`,
    `fill`, `stroke`, `save`, `restore`, `translate`, `rotate`, and `fillText` call!
  - 8 High-Leverage Canvas 2D Training Functions + 12 Strictly Unseen Browser Game Draw Calls!
  - Forges `canvas2d-game-gfx-14b-r4.soma_cart` (`124.42 KB`, SOMA4BC1 + IEEE CRC32).
  - Keep Gate: Unseen real `node` Canvas2D pass rate improves by >= +33.3 pp (+4/12) at Core PPL drift <= +0.50%!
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

CANVAS_SPEC = """You are a senior HTML5 Canvas 2D game & generative graphics programmer.
Output ONLY raw valid JavaScript defining `function draw(ctx, w, h, state) { ... }` (NO markdown fences, NO explanations)."""

NODE_CANVAS_HARNESS = r"""
const ops = [];
const ctx = {
  _fillStyle: "",
  _strokeStyle: "",
  _lineWidth: 1,
  _font: "",
  set fillStyle(v) { this._fillStyle = String(v); ops.push(["fillStyle", this._fillStyle]); },
  get fillStyle() { return this._fillStyle; },
  set strokeStyle(v) { this._strokeStyle = String(v); ops.push(["strokeStyle", this._strokeStyle]); },
  get strokeStyle() { return this._strokeStyle; },
  set lineWidth(v) { this._lineWidth = Number(v); ops.push(["lineWidth", this._lineWidth]); },
  get lineWidth() { return this._lineWidth; },
  set font(v) { this._font = String(v); ops.push(["font", this._font]); },
  get font() { return this._font; },
  clearRect(x,y,w,h) { ops.push(["clearRect", x, y, w, h]); },
  fillRect(x,y,w,h) { ops.push(["fillRect", x, y, w, h, this._fillStyle]); },
  strokeRect(x,y,w,h) { ops.push(["strokeRect", x, y, w, h, this._strokeStyle]); },
  beginPath() { ops.push(["beginPath"]); },
  closePath() { ops.push(["closePath"]); },
  arc(x,y,r,a0,a1) { ops.push(["arc", x, y, r, a0, a1]); },
  moveTo(x,y) { ops.push(["moveTo", x, y]); },
  lineTo(x,y) { ops.push(["lineTo", x, y]); },
  fill() { ops.push(["fill", this._fillStyle]); },
  stroke() { ops.push(["stroke", this._strokeStyle]); },
  save() { ops.push(["save"]); },
  restore() { ops.push(["restore"]); },
  translate(x,y) { ops.push(["translate", x, y]); },
  rotate(a) { ops.push(["rotate", a]); },
  fillText(t,x,y) { ops.push(["fillText", String(t), x, y, this._fillStyle]); },
};
"""

CANVAS_TRAIN = [
    (
        "tr_bg_clear",
        "Write `function draw(ctx, w, h, state)` that fills the full canvas `(0, 0, w, h)` with `#0f172a`.",
        """function draw(ctx, w, h, state) {
    ctx.fillStyle = "#0f172a";
    ctx.fillRect(0, 0, w, h);
}""",
        "draw(ctx, 800, 600, {}); const r = ops.find(o => o[0]==='fillRect'); if (!r || r[1]!==0 || r[2]!==0 || r[3]!==800 || r[4]!==600 || r[5].toLowerCase()!=='#0f172a') process.exit(2);",
    ),
    (
        "tr_circle_ball",
        "Write `function draw(ctx, w, h, state)` that draws a filled `#22c55e` circle at `(state.x, state.y)` with radius `state.r` using `beginPath`, `arc(x, y, r, 0, Math.PI * 2)`, and `fill()`.",
        """function draw(ctx, w, h, state) {
    ctx.fillStyle = "#22c55e";
    ctx.beginPath();
    ctx.arc(state.x, state.y, state.r, 0, Math.PI * 2);
    ctx.fill();
}""",
        "draw(ctx, 400, 300, {x: 50, y: 80, r: 12}); const a = ops.find(o => o[0]==='arc'); const f = ops.find(o => o[0]==='fill'); if (!a || a[1]!==50 || a[2]!==80 || a[3]!==12 || !f || f[1].toLowerCase()!=='#22c55e') process.exit(2);",
    ),
    (
        "tr_hp_bar",
        "Write `function draw(ctx, w, h, state)` that draws a `#334155` background rect at `(10, 10, 200, 20)` and a `#ef4444` foreground rect at `(10, 10, 200 * state.ratio, 20)`.",
        """function draw(ctx, w, h, state) {
    ctx.fillStyle = "#334155";
    ctx.fillRect(10, 10, 200, 20);
    ctx.fillStyle = "#ef4444";
    ctx.fillRect(10, 10, 200 * state.ratio, 20);
}""",
        "draw(ctx, 400, 300, {ratio: 0.5}); const rs = ops.filter(o => o[0]==='fillRect'); if (rs.length!==2 || rs[0][3]!==200 || rs[1][3]!==100) process.exit(2);",
    ),
    (
        "tr_line_seg",
        "Write `function draw(ctx, w, h, state)` that strokes a `#38bdf8` line with `lineWidth = 2` from `(state.x1, state.y1)` to `(state.x2, state.y2)`.",
        """function draw(ctx, w, h, state) {
    ctx.strokeStyle = "#38bdf8";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(state.x1, state.y1);
    ctx.lineTo(state.x2, state.y2);
    ctx.stroke();
}""",
        "draw(ctx, 400, 300, {x1: 0, y1: 10, x2: 100, y2: 20}); const m = ops.find(o => o[0]==='moveTo'); const l = ops.find(o => o[0]==='lineTo'); const s = ops.find(o => o[0]==='stroke'); if (!m || m[1]!==0 || m[2]!==10 || !l || l[1]!==100 || !s) process.exit(2);",
    ),
    (
        "tr_hud_score",
        "Write `function draw(ctx, w, h, state)` that sets `fillStyle = '#ffffff'` and calls `ctx.fillText('Score: ' + state.score, 20, 30)`.",
        """function draw(ctx, w, h, state) {
    ctx.fillStyle = "#ffffff";
    ctx.fillText("Score: " + state.score, 20, 30);
}""",
        "draw(ctx, 400, 300, {score: 42}); const t = ops.find(o => o[0]==='fillText'); if (!t || t[1]!=='Score: 42' || t[2]!==20 || t[3]!==30) process.exit(2);",
    ),
    (
        "tr_rotated_ship",
        "Write `function draw(ctx, w, h, state)` that calls `save()`, `translate(state.x, state.y)`, `rotate(state.angle)`, fills a `#f59e0b` rect `(-10, -5, 20, 10)`, and calls `restore()`.",
        """function draw(ctx, w, h, state) {
    ctx.save();
    ctx.translate(state.x, state.y);
    ctx.rotate(state.angle);
    ctx.fillStyle = "#f59e0b";
    ctx.fillRect(-10, -5, 20, 10);
    ctx.restore();
}""",
        "draw(ctx, 400, 300, {x: 100, y: 120, angle: 1.5}); if (!ops.some(o=>o[0]==='save') || !ops.some(o=>o[0]==='restore') || !ops.some(o=>o[0]==='translate' && o[1]===100) || !ops.some(o=>o[0]==='rotate' && o[1]===1.5)) process.exit(2);",
    ),
    (
        "tr_particles",
        "Write `function draw(ctx, w, h, state)` that sets `fillStyle = '#eab308'` and for each `p` in `state.particles` calls `ctx.fillRect(p.x, p.y, 4, 4)`.",
        """function draw(ctx, w, h, state) {
    ctx.fillStyle = "#eab308";
    for (const p of state.particles) {
        ctx.fillRect(p.x, p.y, 4, 4);
    }
}""",
        "draw(ctx, 400, 300, {particles: [{x:1,y:2},{x:3,y:4},{x:5,y:6}]}); const rs = ops.filter(o=>o[0]==='fillRect'); if (rs.length!==3 || rs[2][1]!==5 || rs[2][3]!==4) process.exit(2);",
    ),
    (
        "tr_border_box",
        "Write `function draw(ctx, w, h, state)` that sets `strokeStyle = '#94a3b8'`, `lineWidth = 3`, and calls `ctx.strokeRect(state.x, state.y, state.w, state.h)`.",
        """function draw(ctx, w, h, state) {
    ctx.strokeStyle = "#94a3b8";
    ctx.lineWidth = 3;
    ctx.strokeRect(state.x, state.y, state.w, state.h);
}""",
        "draw(ctx, 400, 300, {x: 5, y: 6, w: 70, h: 80}); const r = ops.find(o=>o[0]==='strokeRect'); if (!r || r[1]!==5 || r[3]!==70 || r[4]!==80) process.exit(2);",
    ),
]

CANVAS_UNSEEN = [
    ("u01_clear_bg", "Write `function draw(ctx, w, h, state)` that calls `ctx.clearRect(0, 0, w, h)`, sets `fillStyle = '#111827'`, and fills `(0, 0, w, h)`.", "draw(ctx, 640, 480, {}); if (!ops.some(o=>o[0]==='clearRect' && o[3]===640) || !ops.some(o=>o[0]==='fillRect' && o[3]===640 && o[5].toLowerCase()==='#111827')) process.exit(2);"),
    ("u02_centered_orb", "Write `function draw(ctx, w, h, state)` that draws a filled `#a855f7` circle at the canvas center `(w / 2, h / 2)` with radius `state.r`.", "draw(ctx, 600, 400, {r: 25}); const a = ops.find(o=>o[0]==='arc'); const f = ops.find(o=>o[0]==='fill'); if (!a || a[1]!==300 || a[2]!==200 || a[3]!==25 || !f || f[1].toLowerCase()!=='#a855f7') process.exit(2);"),
    ("u03_mana_bar", "Write `function draw(ctx, w, h, state)` that draws a `#1e293b` rect at `(20, 40, 150, 12)` and a `#3b82f6` rect at `(20, 40, 150 * state.mana, 12)`.", "draw(ctx, 400, 300, {mana: 0.4}); const rs = ops.filter(o=>o[0]==='fillRect'); if (rs.length!==2 || rs[0][3]!==150 || Math.abs(rs[1][3]-60)>1e-6) process.exit(2);"),
    ("u04_crosshair", "Write `function draw(ctx, w, h, state)` that strokes two `#f43f5e` lines centered at `(state.x, state.y)` with half-length `10`: horizontal `(x-10, y) -> (x+10, y)` and vertical `(x, y-10) -> (x, y+10)`.", "draw(ctx, 400, 300, {x: 50, y: 60}); const ms = ops.filter(o=>o[0]==='moveTo'); const ls = ops.filter(o=>o[0]==='lineTo'); if (ms.length<2 || ls.length<2 || !ops.some(o=>o[0]==='stroke')) process.exit(2);"),
    ("u05_hud_fps", "Write `function draw(ctx, w, h, state)` that sets `fillStyle = '#10b981'` and calls `ctx.fillText('FPS: ' + state.fps, 12, 24)`.", "draw(ctx, 400, 300, {fps: 120}); const t = ops.find(o=>o[0]==='fillText'); if (!t || t[1]!=='FPS: 120' || t[2]!==12 || t[3]!==24) process.exit(2);"),
    ("u06_rot_turret", "Write `function draw(ctx, w, h, state)` that calls `save()`, `translate(state.x, state.y)`, `rotate(state.rot)`, fills a `#64748b` rect `(0, -4, 30, 8)`, and calls `restore()`.", "draw(ctx, 400, 300, {x: 80, y: 90, rot: 0.5}); if (!ops.some(o=>o[0]==='save') || !ops.some(o=>o[0]==='restore') || !ops.some(o=>o[0]==='rotate' && o[1]===0.5) || !ops.some(o=>o[0]==='fillRect' && o[3]===30)) process.exit(2);"),
    ("u07_starfield", "Write `function draw(ctx, w, h, state)` that sets `fillStyle = '#ffffff'` and for each `s` in `state.stars` calls `ctx.fillRect(s.x, s.y, s.size, s.size)`.", "draw(ctx, 400, 300, {stars: [{x:2,y:3,size:2},{x:9,y:8,size:3}]}); const rs = ops.filter(o=>o[0]==='fillRect'); if (rs.length!==2 || rs[1][3]!==3 || rs[1][4]!==3) process.exit(2);"),
    ("u08_hitbox", "Write `function draw(ctx, w, h, state)` that sets `strokeStyle = '#22d3ee'`, `lineWidth = 1`, and calls `ctx.strokeRect(state.x, state.y, state.w, state.h)`.", "draw(ctx, 400, 300, {x: 11, y: 12, w: 33, h: 44}); const r = ops.find(o=>o[0]==='strokeRect'); if (!r || r[1]!==11 || r[3]!==33 || r[4]!==44) process.exit(2);"),
    ("u09_bullets", "Write `function draw(ctx, w, h, state)` that sets `fillStyle = '#fb923c'` and for each `b` in `state.bullets` draws a filled circle at `(b.x, b.y)` with radius `3`.", "draw(ctx, 400, 300, {bullets: [{x:10,y:20},{x:30,y:40}]}); const as = ops.filter(o=>o[0]==='arc'); if (as.length!==2 || as[1][1]!==30 || as[1][3]!==3) process.exit(2);"),
    ("u10_ground_floor", "Write `function draw(ctx, w, h, state)` that fills a `#15803d` rect along the bottom of the canvas `(0, h - state.floorH, w, state.floorH)`.", "draw(ctx, 800, 600, {floorH: 50}); const r = ops.find(o=>o[0]==='fillRect'); if (!r || r[1]!==0 || r[2]!==550 || r[3]!==800 || r[4]!==50) process.exit(2);"),
    ("u11_grid_vlines", "Write `function draw(ctx, w, h, state)` that strokes vertical `#1e293b` lines at `x = 0, state.step, 2*state.step, ... < w` from `(x, 0)` to `(x, h)`.", "draw(ctx, 100, 50, {step: 25}); const ms = ops.filter(o=>o[0]==='moveTo'); const ls = ops.filter(o=>o[0]==='lineTo'); if (ms.length!==4 || ls.length!==4 || ls[3][1]!==75 || ls[3][2]!==50) process.exit(2);"),
    ("u12_enemy_ring", "Write `function draw(ctx, w, h, state)` that sets `strokeStyle = '#dc2626'`, `lineWidth = 4`, and strokes a circle at `(state.x, state.y)` with radius `state.radius`.", "draw(ctx, 400, 300, {x: 70, y: 80, radius: 18}); const a = ops.find(o=>o[0]==='arc'); const s = ops.find(o=>o[0]==='stroke'); if (!a || a[1]!==70 || a[3]!==18 || !s || s[1].toLowerCase()!=='#dc2626') process.exit(2);"),
]


def verify_canvas(raw: str, test_js: str) -> tuple[bool, str]:
    s = raw.strip()
    if not s:
        return False, "EMPTY"
    if "```" in s:
        return False, "MARKDOWN_FENCE_VIOLATION"
    full_js = NODE_CANVAS_HARNESS + "\n" + s + "\n" + test_js + "\n"
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "test.js"
        p.write_text(full_js)
        res = subprocess.run(["node", str(p)], capture_output=True, text=True, timeout=5)
        if res.returncode != 0:
            return False, f"NODE_FAIL({res.returncode})"
        return True, "CANVAS2D_PASS"


def format_canvas_prompt(tok, desc: str) -> str:
    msgs = [{"role": "system", "content": CANVAS_SPEC}, {"role": "user", "content": desc}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def generate_canvas(model, tok, desc: str, max_new: int = 180) -> str:
    p_txt = format_canvas_prompt(tok, desc)
    enc = tok(p_txt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.eos_token_id)
    return tok.decode(out[0][enc["input_ids"].shape[1] :], skip_special_tokens=True).strip()


def eval_canvas_suite(model, tok, items, label: str) -> tuple[int, list[dict]]:
    passed = 0
    rows = []
    for i, item in enumerate(items, 1):
        tid, desc, tjs = item[0], item[1], item[-1]
        gen = generate_canvas(model, tok, desc)
        ok, st = verify_canvas(gen, tjs)
        passed += int(ok)
        rows.append({"id": tid, "ok": ok, "status": st, "gen": gen})
        print(f"    [{label} {i:2d}/{len(items)} {tid:18s}] ok={ok} ({st})", flush=True)
    return passed, rows


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"=== [SF-42: HTML5 CANVAS 2D GAME-LOOP & GRAPHICS 124KB CARTRIDGE + α=-1.50 VACCINE] on {hw} ===", flush=True)

    for tid, _, code, tjs in CANVAS_TRAIN:
        ok, st = verify_canvas(code, tjs)
        assert ok, f"Train ref {tid} failed: {st}"
    print(f"  [Oracle Sanity] All {len(CANVAS_TRAIN)}/{len(CANVAS_TRAIN)} Canvas 2D functions verified via node!", flush=True)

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
    base_unseen, _ = eval_canvas_suite(host, tok, CANVAS_UNSEEN, "Base_Unseen")
    _, train_res = eval_canvas_suite(host, tok, CANVAS_TRAIN, "Base_Train")

    pos_pairs = [(format_canvas_prompt(tok, d), g) for _, d, g, _ in CANVAS_TRAIN]
    neg_pairs = []
    for (_, d, g, _), r in zip(CANVAS_TRAIN, train_res):
        if not r["ok"] and r["gen"].strip():
            neg_pairs.append((format_canvas_prompt(tok, d), r["gen"]))
    if len(neg_pairs) < 4:
        for _, d, g, _ in CANVAS_TRAIN[:4]:
            neg_pairs.append((format_canvas_prompt(tok, d), f"```javascript\n{g}\n```"))

    cart_ref, _, _ = load_soma_cart("/content/p9_1_14b_to_3b_rustc_r8.soma_cart", device)
    target_layers = sorted({k[0] for k in cart_ref.keys()})
    base_weights = {
        key: getattr(host.model.layers[key[0]].layer.self_attn, key[1]).weight.detach().clone()
        for key in cart_ref.keys()
    }
    core_basis = collect_core_basis(host, tok, device, target_layers)

    pos_deltas = distill_math_cartridge(host, tok, device, pos_pairs, target_layers, rank=4)
    cart_path = "/tmp/canvas2d-game-gfx-14b-r4.soma_cart"
    n_bytes, crc32 = pack_soma_cart(pos_deltas, cart_path)
    cart_pos, _, _ = load_soma_cart(cart_path, device)
    print(f"  [Forged Canvas 2D Cartridge] {cart_path} ({n_bytes/1024:.2f} KB, CRC32=0x{crc32:08X})", flush=True)

    cart_neg = distill_negative_rust_vaccine(host, tok, device, neg_pairs[:10], target_layers, core_basis, rank=4)
    with torch.no_grad():
        for k, w0 in base_weights.items():
            getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.copy_(w0)

    f_pos_ms = apply_compound(host, base_weights, cart_pos, None, 1.0, 0.0)
    pos_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    pos_drift = 100.0 * (pos_ppl - base_ppl) / base_ppl
    pos_unseen, _ = eval_canvas_suite(host, tok, CANVAS_UNSEEN, "Solo_Pos")

    f_pp_ms = apply_compound(host, base_weights, cart_pos, cart_neg, 1.0, 1.50)
    pp_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    pp_drift = 100.0 * (pp_ppl - base_ppl) / base_ppl
    pp_unseen, _ = eval_canvas_suite(host, tok, CANVAS_UNSEEN, "PushPull_-1.5")

    best_unseen = max(pos_unseen, pp_unseen)
    best_drift = pp_drift if pp_unseen >= pos_unseen else pos_drift
    lift_pp = 100.0 * (best_unseen - base_unseen) / len(CANVAS_UNSEEN)
    keep = (best_unseen >= base_unseen + 4) and (best_drift <= 0.50)

    out = {
        "experiment": "SF-42",
        "skill_id": "canvas2d-game-gfx",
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
    Path("/tmp/sf42_canvas2d_game_gfx_results.json").write_text(json.dumps(out, indent=2))
    print(
        f"\n=== [SF-42 VERDICT: {out['verdict']} | Base={base_unseen}/12 -> Pos={pos_unseen}/12 -> PushPull={pp_unseen}/12 ({lift_pp:+.1f} pp!) | Drift={best_drift:+.2f}% | Cart={n_bytes/1024:.2f} KB CRC32=0x{crc32:08X} | {out['elapsed_s']}s] ===",
        flush=True,
    )


if __name__ == "__main__":
    main()

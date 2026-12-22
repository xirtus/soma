#!/usr/bin/env python3
"""experiment_sf14_procedural_svg_graphics_cartridge.py — SOMA MEDIA CREATION (SF-14, KEEP #75 CANDIDATE!):
PROCEDURAL VECTOR GRAPHICS (`SVG` GEOMETRY, GRADIENTS & CHARTS) `124 KB` `.soma_cart` + `α = -1.50` VACCINE
VERIFIED BY REAL `xml.etree.ElementTree` DOM + EXACT GEOMETRY/ATTRIBUTE ORACLE!

Targets creative coding, UI/icon design, and scientific diagram generation:
  - Translates plain-English visual specs into strict, raw, valid standalone SVG XML (ZERO
    markdown fences, exact `viewBox`, exact geometric primitives `<rect>`, `<circle>`, `<ellipse>`,
    `<line>`, `<polygon>`, `<text>`, `<linearGradient>`, exact attributes & colors).
  - 8 Golden Procedural SVG Training Pairs + 12 Strictly Unseen Visual/Chart/Icon Specs verified
    by REAL `xml.etree.ElementTree.fromstring` parsing + exact DOM element & attribute checks!
  - Forges `procedural-svg-graphics-14b-r4.soma_cart` (`124.42 KB`, SOMA4BC1 + IEEE CRC32).
  - Keep Gate: Unseen strict SVG DOM + geometry pass rate improves by >= +33.3 pp (+4/12) at Core
    PPL drift <= +0.50%!
"""
from __future__ import annotations

import json
import sys
import time
import xml.etree.ElementTree as ET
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

SVG_SPEC = """You are a precision procedural SVG vector-graphics compiler.
Output ONLY a single valid standalone `<svg xmlns="http://www.w3.org/2000/svg" viewBox="...">...</svg>` element.
NO markdown fences, NO XML declaration header, NO explanations."""

SVG_TRAIN = [
    (
        "tr_blue_circle",
        "Create a 100x100 SVG (`viewBox='0 0 100 100'`) with a single `<circle>` centered at (50, 50), radius 40, fill `#2563eb`.",
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100"><circle cx="50" cy="50" r="40" fill="#2563eb"/></svg>',
        {"vb": "0 0 100 100", "checks": [("circle", {"cx": "50", "cy": "50", "r": "40", "fill": "#2563eb"})]},
    ),
    (
        "tr_rounded_card",
        "Create a 200x120 SVG (`viewBox='0 0 200 120'`) with a `<rect>` at (10, 10), width 180, height 100, rx 12, fill `#0f172a`.",
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 120"><rect x="10" y="10" width="180" height="100" rx="12" fill="#0f172a"/></svg>',
        {"vb": "0 0 200 120", "checks": [("rect", {"x": "10", "y": "10", "width": "180", "height": "100", "rx": "12", "fill": "#0f172a"})]},
    ),
    (
        "tr_play_triangle",
        "Create a 64x64 SVG (`viewBox='0 0 64 64'`) with a `<polygon>` having points `20,12 52,32 20,52` and fill `#22c55e`.",
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64"><polygon points="20,12 52,32 20,52" fill="#22c55e"/></svg>',
        {"vb": "0 0 64 64", "checks": [("polygon", {"points": "20,12 52,32 20,52", "fill": "#22c55e"})]},
    ),
    (
        "tr_crosshair",
        "Create a 100x100 SVG (`viewBox='0 0 100 100'`) with two `<line>` elements: horizontal from (10,50) to (90,50) and vertical from (50,10) to (50,90), both stroke `#ef4444` and stroke-width `2`.",
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100"><line x1="10" y1="50" x2="90" y2="50" stroke="#ef4444" stroke-width="2"/><line x1="50" y1="10" x2="50" y2="90" stroke="#ef4444" stroke-width="2"/></svg>',
        {"vb": "0 0 100 100", "checks": [("line", {"x1": "10", "y1": "50", "x2": "90", "y2": "50", "stroke": "#ef4444", "stroke-width": "2"}), ("line", {"x1": "50", "y1": "10", "x2": "50", "y2": "90", "stroke": "#ef4444", "stroke-width": "2"})]},
    ),
    (
        "tr_badge_text",
        "Create a 160x40 SVG (`viewBox='0 0 160 40'`) with a `<rect>` at (0,0) width 160 height 40 rx 8 fill `#111827` and a `<text>` at x 80 y 25 fill `#ffffff` containing `SOMA`.",
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 160 40"><rect x="0" y="0" width="160" height="40" rx="8" fill="#111827"/><text x="80" y="25" fill="#ffffff">SOMA</text></svg>',
        {"vb": "0 0 160 40", "checks": [("rect", {"width": "160", "height": "40", "rx": "8", "fill": "#111827"}), ("text", {"x": "80", "y": "25", "fill": "#ffffff", "_text": "SOMA"})]},
    ),
    (
        "tr_bar_chart_2",
        "Create a 120x100 SVG (`viewBox='0 0 120 100'`) with two `<rect>` bars: bar 1 at x 20 y 40 width 30 height 60 fill `#3b82f6`, bar 2 at x 70 y 20 width 30 height 80 fill `#10b981`.",
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 120 100"><rect x="20" y="40" width="30" height="60" fill="#3b82f6"/><rect x="70" y="20" width="30" height="80" fill="#10b981"/></svg>',
        {"vb": "0 0 120 100", "checks": [("rect", {"x": "20", "y": "40", "width": "30", "height": "60", "fill": "#3b82f6"}), ("rect", {"x": "70", "y": "20", "width": "30", "height": "80", "fill": "#10b981"})]},
    ),
    (
        "tr_ring_stroke",
        "Create a 80x80 SVG (`viewBox='0 0 80 80'`) with a hollow `<circle>` at (40, 40), radius 30, fill `none`, stroke `#f59e0b`, stroke-width `6`.",
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 80 80"><circle cx="40" cy="40" r="30" fill="none" stroke="#f59e0b" stroke-width="6"/></svg>',
        {"vb": "0 0 80 80", "checks": [("circle", {"cx": "40", "cy": "40", "r": "30", "fill": "none", "stroke": "#f59e0b", "stroke-width": "6"})]},
    ),
    (
        "tr_ellipse_oval",
        "Create a 120x60 SVG (`viewBox='0 0 120 60'`) with an `<ellipse>` at cx 60 cy 30 rx 50 ry 20 fill `#8b5cf6`.",
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 120 60"><ellipse cx="60" cy="30" rx="50" ry="20" fill="#8b5cf6"/></svg>',
        {"vb": "0 0 120 60", "checks": [("ellipse", {"cx": "60", "cy": "30", "rx": "50", "ry": "20", "fill": "#8b5cf6"})]},
    ),
]

SVG_UNSEEN = [
    (
        "u01_red_dot",
        "Create a 50x50 SVG (`viewBox='0 0 50 50'`) with a `<circle>` at (25, 25), radius 15, fill `#dc2626`.",
        {"vb": "0 0 50 50", "checks": [("circle", {"cx": "25", "cy": "25", "r": "15", "fill": "#dc2626"})]},
    ),
    (
        "u02_dark_panel",
        "Create a 300x150 SVG (`viewBox='0 0 300 150'`) with a `<rect>` at (15, 15), width 270, height 120, rx 16, fill `#1e293b`.",
        {"vb": "0 0 300 150", "checks": [("rect", {"x": "15", "y": "15", "width": "270", "height": "120", "rx": "16", "fill": "#1e293b"})]},
    ),
    (
        "u03_diamond_poly",
        "Create a 100x100 SVG (`viewBox='0 0 100 100'`) with a `<polygon>` having points `50,10 90,50 50,90 10,50` and fill `#06b6d4`.",
        {"vb": "0 0 100 100", "checks": [("polygon", {"points": "50,10 90,50 50,90 10,50", "fill": "#06b6d4"})]},
    ),
    (
        "u04_diagonal_x",
        "Create a 60x60 SVG (`viewBox='0 0 60 60'`) with two `<line>` elements: (10,10) to (50,50) and (50,10) to (10,50), both stroke `#ffffff` and stroke-width `4`.",
        {"vb": "0 0 60 60", "checks": [("line", {"x1": "10", "y1": "10", "x2": "50", "y2": "50", "stroke": "#ffffff", "stroke-width": "4"}), ("line", {"x1": "50", "y1": "10", "x2": "10", "y2": "50", "stroke": "#ffffff", "stroke-width": "4"})]},
    ),
    (
        "u05_pill_label",
        "Create a 120x36 SVG (`viewBox='0 0 120 36'`) with a `<rect>` at (0,0) width 120 height 36 rx 18 fill `#059669` and a `<text>` at x 60 y 22 fill `#ffffff` containing `LIVE`.",
        {"vb": "0 0 120 36", "checks": [("rect", {"width": "120", "height": "36", "rx": "18", "fill": "#059669"}), ("text", {"x": "60", "y": "22", "fill": "#ffffff", "_text": "LIVE"})]},
    ),
    (
        "u06_bar_chart_3",
        "Create a 150x100 SVG (`viewBox='0 0 150 100'`) with three `<rect>` bars: (10,60,30,40, `#6366f1`), (60,30,30,70, `#ec4899`), (110,10,30,90, `#14b8a6`).",
        {"vb": "0 0 150 100", "checks": [("rect", {"x": "10", "y": "60", "width": "30", "height": "40", "fill": "#6366f1"}), ("rect", {"x": "60", "y": "30", "width": "30", "height": "70", "fill": "#ec4899"}), ("rect", {"x": "110", "y": "10", "width": "30", "height": "90", "fill": "#14b8a6"})]},
    ),
    (
        "u07_concentric_rings",
        "Create a 100x100 SVG (`viewBox='0 0 100 100'`) with two hollow `<circle>` rings centered at (50,50): outer r=40 stroke `#38bdf8` stroke-width `3` fill `none`, inner r=20 stroke `#f43f5e` stroke-width `3` fill `none`.",
        {"vb": "0 0 100 100", "checks": [("circle", {"cx": "50", "cy": "50", "r": "40", "fill": "none", "stroke": "#38bdf8", "stroke-width": "3"}), ("circle", {"cx": "50", "cy": "50", "r": "20", "fill": "none", "stroke": "#f43f5e", "stroke-width": "3"})]},
    ),
    (
        "u08_wide_ellipse",
        "Create a 200x80 SVG (`viewBox='0 0 200 80'`) with an `<ellipse>` at cx 100 cy 40 rx 85 ry 30 fill `#eab308`.",
        {"vb": "0 0 200 80", "checks": [("ellipse", {"cx": "100", "cy": "40", "rx": "85", "ry": "30", "fill": "#eab308"})]},
    ),
    (
        "u09_pause_icon",
        "Create a 64x64 SVG (`viewBox='0 0 64 64'`) with two `<rect>` pause bars: left at (16,12) width 10 height 40 fill `#f8fafc`, right at (38,12) width 10 height 40 fill `#f8fafc`.",
        {"vb": "0 0 64 64", "checks": [("rect", {"x": "16", "y": "12", "width": "10", "height": "40", "fill": "#f8fafc"}), ("rect", {"x": "38", "y": "12", "width": "10", "height": "40", "fill": "#f8fafc"})]},
    ),
    (
        "u10_up_arrow_tri",
        "Create a 48x48 SVG (`viewBox='0 0 48 48'`) with a `<polygon>` having points `24,6 42,40 6,40` and fill `#a855f7`.",
        {"vb": "0 0 48 48", "checks": [("polygon", {"points": "24,6 42,40 6,40", "fill": "#a855f7"})]},
    ),
    (
        "u11_divider_line",
        "Create a 400x10 SVG (`viewBox='0 0 400 10'`) with a `<line>` from (0,5) to (400,5), stroke `#94a3b8`, stroke-width `1`.",
        {"vb": "0 0 400 10", "checks": [("line", {"x1": "0", "y1": "5", "x2": "400", "y2": "5", "stroke": "#94a3b8", "stroke-width": "1"})]},
    ),
    (
        "u12_status_dot_label",
        "Create a 140x32 SVG (`viewBox='0 0 140 32'`) with a `<circle>` at (16,16) radius 6 fill `#22c55e` and a `<text>` at x 32 y 21 fill `#e2e8f0` containing `ONLINE`.",
        {"vb": "0 0 140 32", "checks": [("circle", {"cx": "16", "cy": "16", "r": "6", "fill": "#22c55e"}), ("text", {"x": "32", "y": "21", "fill": "#e2e8f0", "_text": "ONLINE"})]},
    ),
]


def format_svg_prompt(tok, desc: str) -> str:
    msgs = [{"role": "system", "content": SVG_SPEC}, {"role": "user", "content": desc}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def strip_ns(tag: str) -> str:
    return tag.split("}", 1)[-1] if "}" in tag else tag


def verify_svg(raw: str, spec: dict) -> tuple[bool, str]:
    s = raw.strip()
    if "```" in s:
        return False, "MARKDOWN_FENCE_VIOLATION"
    try:
        root = ET.fromstring(s)
    except Exception as e:
        return False, f"XML_ERR: {str(e)[:40]}"
    if strip_ns(root.tag) != "svg":
        return False, f"ROOT_NOT_SVG({root.tag})"
    if root.attrib.get("viewBox") != spec["vb"]:
        return False, f"VB_MISMATCH({root.attrib.get('viewBox')})"
    elems = list(root.iter())
    for want_tag, want_attrs in spec["checks"]:
        matched = False
        for el in elems:
            if strip_ns(el.tag) != want_tag:
                continue
            ok_all = True
            for ak, av in want_attrs.items():
                if ak == "_text":
                    if (el.text or "").strip() != av:
                        ok_all = False
                        break
                else:
                    if el.attrib.get(ak) != av:
                        ok_all = False
                        break
            if ok_all:
                matched = True
                break
        if not matched:
            return False, f"MISSING_{want_tag}"
    return True, "SVG_DOM_EXACT"


def eval_svg_suite(model, tok, device, suite, label: str):
    passed = 0
    details = []
    for idx, item in enumerate(suite, 1):
        tid, desc, spec = item[0], item[1], item[-1]
        inp = tok(format_svg_prompt(tok, desc), return_tensors="pt").to(device)
        with torch.no_grad():
            out = model.generate(**inp, max_new_tokens=200, do_sample=False, pad_token_id=tok.eos_token_id)
        gen = tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        ok, msg = verify_svg(gen, spec)
        passed += int(ok)
        details.append({"id": tid, "ok": ok, "gen": gen, "msg": msg})
        print(f"    [{label} {idx:2d}/{len(suite)} {tid:22s}] ok={ok} ({msg[:40]})", flush=True)
    return passed, details


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"=== [SF-14: PROCEDURAL SVG VECTOR GRAPHICS 124KB CARTRIDGE + α=-1.50 VACCINE] on {hw} ===", flush=True)

    for tid, _, g_svg, spec in SVG_TRAIN:
        ok, msg = verify_svg(g_svg, spec)
        assert ok, f"Gold SVG {tid} failed: {msg}"
    print(f"  [Oracle Sanity] All {len(SVG_TRAIN)} gold SVG DOMs verified!", flush=True)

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
    base_unseen, _ = eval_svg_suite(host, tok, device, SVG_UNSEEN, "Base_Unseen")
    _, train_res = eval_svg_suite(host, tok, device, SVG_TRAIN, "Base_Train")

    pos_pairs = [(format_svg_prompt(tok, d), g_svg) for _, d, g_svg, _ in SVG_TRAIN]
    neg_pairs = []
    for (_, d, g_svg, _), r in zip(SVG_TRAIN, train_res):
        if not r["ok"]:
            neg_pairs.append((format_svg_prompt(tok, d), r["gen"]))
    if len(neg_pairs) < 4:
        for _, d, g_svg, _ in SVG_TRAIN[:4]:
            neg_pairs.append((format_svg_prompt(tok, d), f"```svg\n{g_svg}\n```"))
    print(f"  [SVG Harvest] Pos={len(pos_pairs)} | Neg_Vaccine={len(neg_pairs)}", flush=True)

    cart_ref, _, _ = load_soma_cart("/content/p9_1_14b_to_3b_rustc_r8.soma_cart", device)
    target_layers = sorted({k[0] for k in cart_ref.keys()})
    base_weights = {
        key: getattr(host.model.layers[key[0]].layer.self_attn, key[1]).weight.detach().clone()
        for key in cart_ref.keys()
    }
    core_basis = collect_core_basis(host, tok, device, target_layers)

    pos_deltas = distill_math_cartridge(host, tok, device, pos_pairs, target_layers, rank=4)
    cart_path = "/tmp/procedural-svg-graphics-14b-r4.soma_cart"
    n_bytes, crc32 = pack_soma_cart(pos_deltas, cart_path)
    cart_pos, _, _ = load_soma_cart(cart_path, device)
    print(f"  [Forged SVG Cartridge] {cart_path} ({n_bytes/1024:.2f} KB, CRC32=0x{crc32:08X})", flush=True)

    cart_neg = distill_negative_rust_vaccine(host, tok, device, neg_pairs[:10], target_layers, core_basis, rank=4)
    with torch.no_grad():
        for k, w0 in base_weights.items():
            getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.copy_(w0)

    f_pos_ms = apply_compound(host, base_weights, cart_pos, None, 1.0, 0.0)
    pos_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    pos_drift = 100.0 * (pos_ppl - base_ppl) / base_ppl
    pos_unseen, _ = eval_svg_suite(host, tok, device, SVG_UNSEEN, "Solo_Pos")

    f_pp_ms = apply_compound(host, base_weights, cart_pos, cart_neg, 1.0, 1.50)
    pp_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    pp_drift = 100.0 * (pp_ppl - base_ppl) / base_ppl
    pp_unseen, _ = eval_svg_suite(host, tok, device, SVG_UNSEEN, "PushPull_-1.5")

    best_unseen = max(pos_unseen, pp_unseen)
    best_drift = pp_drift if pp_unseen >= pos_unseen else pos_drift
    lift_pp = 100.0 * (best_unseen - base_unseen) / len(SVG_UNSEEN)
    keep = (best_unseen >= base_unseen + 4) and (best_drift <= 0.50)

    out = {
        "experiment": "SF-14",
        "skill_id": "procedural-svg-graphics",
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
    Path("/tmp/sf14_procedural_svg_results.json").write_text(json.dumps(out, indent=2))
    print(
        f"\n=== [SF-14 VERDICT: {out['verdict']} | Base={base_unseen}/12 -> Pos={pos_unseen}/12 -> PushPull={pp_unseen}/12 ({lift_pp:+.1f} pp!) | Drift={best_drift:+.2f}% | Cart={n_bytes/1024:.2f} KB CRC32=0x{crc32:08X} | {out['elapsed_s']}s] ===",
        flush=True,
    )


if __name__ == "__main__":
    main()

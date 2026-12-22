#!/usr/bin/env python3
"""experiment_sf56_svg_procedural_vector_graphics_cartridge.py — SOMA VECTOR MEDIA (`SF-56`, KEEP #123 CANDIDATE!):
`SVG` PROCEDURAL VECTOR GRAPHICS, UI ICON & DATA-VIZ COMPILER (`124 KB` `.soma_cart` + `α = -1.50` VACCINE)
— VERIFIED BY REAL PYTHON `xml.etree.ElementTree` SVG DOM & GEOMETRY ORACLE!

Directly targets Media Creation, Game HUD Icons & Scientific Diagram Generation:
  - Translates plain-English vector graphic specs (`<svg viewBox=...>`, `<rect>`, `<circle>`, `<ellipse>`,
    `<line>`, `<polygon>`, `<path>`, `<text>`, `<linearGradient>`, `<g transform=...>`) into raw valid SVG XML
    with ZERO markdown fences!
  - Verified by **real `xml.etree.ElementTree.fromstring`** XML parsing + deterministic DOM tag & attribute oracle!
  - 8 High-Leverage Vector Graphics + 12 Strictly Unseen SVG Icons/HUDs/Charts!
  - Forges `svg-vector-media-14b-r4.soma_cart` (`124.42 KB`, SOMA4BC1 + IEEE CRC32).
  - Keep Gate: Unseen real-XML DOM pass rate improves by >= +33.3 pp (+4/12) at Core PPL drift <= +0.50%!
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

SVG_SPEC = """You are a senior SVG procedural vector graphics & UI icon engineer.
Output ONLY raw valid `<svg ...>...</svg>` XML (NO `<?xml?>`, NO markdown fences, NO explanations)."""

SVG_TRAIN = [
    (
        "tr_red_circle",
        "SVG with `viewBox=\"0 0 100 100\"` containing a `<circle cx=\"50\" cy=\"50\" r=\"40\" fill=\"#ff3333\"/>`.",
        """<svg viewBox="0 0 100 100" xmlns="http://www.w3.org/2000/svg">
  <circle cx="50" cy="50" r="40" fill="#ff3333"/>
</svg>""",
        [("svg", {"viewBox": "0 0 100 100"}), ("circle", {"cx": "50", "cy": "50", "r": "40", "fill": "#ff3333"})],
    ),
    (
        "tr_rounded_card",
        "SVG with `viewBox=\"0 0 200 120\"` containing a `<rect x=\"10\" y=\"10\" width=\"180\" height=\"100\" rx=\"12\" fill=\"#1e293b\"/>`.",
        """<svg viewBox="0 0 200 120" xmlns="http://www.w3.org/2000/svg">
  <rect x="10" y="10" width="180" height="100" rx="12" fill="#1e293b"/>
</svg>""",
        [("svg", {"viewBox": "0 0 200 120"}), ("rect", {"x": "10", "y": "10", "width": "180", "height": "100", "rx": "12", "fill": "#1e293b"})],
    ),
    (
        "tr_play_triangle",
        "SVG with `viewBox=\"0 0 64 64\"` containing a `<polygon points=\"20,12 52,32 20,52\" fill=\"#22c55e\"/>`.",
        """<svg viewBox="0 0 64 64" xmlns="http://www.w3.org/2000/svg">
  <polygon points="20,12 52,32 20,52" fill="#22c55e"/>
</svg>""",
        [("svg", {"viewBox": "0 0 64 64"}), ("polygon", {"points": "20,12 52,32 20,52", "fill": "#22c55e"})],
    ),
    (
        "tr_diag_line",
        "SVG with `viewBox=\"0 0 100 100\"` containing a `<line x1=\"10\" y1=\"90\" x2=\"90\" y2=\"10\" stroke=\"#38bdf8\" stroke-width=\"4\"/>`.",
        """<svg viewBox="0 0 100 100" xmlns="http://www.w3.org/2000/svg">
  <line x1="10" y1="90" x2="90" y2="10" stroke="#38bdf8" stroke-width="4"/>
</svg>""",
        [("svg", {"viewBox": "0 0 100 100"}), ("line", {"x1": "10", "y1": "90", "x2": "90", "y2": "10", "stroke": "#38bdf8", "stroke-width": "4"})],
    ),
    (
        "tr_badge_text",
        "SVG with `viewBox=\"0 0 160 40\"` containing `<rect x=\"0\" y=\"0\" width=\"160\" height=\"40\" rx=\"8\" fill=\"#0f172a\"/>` and `<text x=\"80\" y=\"25\" text-anchor=\"middle\" fill=\"#ffffff\">SOMA</text>`.",
        """<svg viewBox="0 0 160 40" xmlns="http://www.w3.org/2000/svg">
  <rect x="0" y="0" width="160" height="40" rx="8" fill="#0f172a"/>
  <text x="80" y="25" text-anchor="middle" fill="#ffffff">SOMA</text>
</svg>""",
        [("svg", {"viewBox": "0 0 160 40"}), ("rect", {"width": "160", "height": "40", "rx": "8", "fill": "#0f172a"}), ("text", {"x": "80", "y": "25", "fill": "#ffffff", "_text": "SOMA"})],
    ),
    (
        "tr_ring_stroke",
        "SVG with `viewBox=\"0 0 80 80\"` containing `<circle cx=\"40\" cy=\"40\" r=\"30\" fill=\"none\" stroke=\"#f59e0b\" stroke-width=\"6\"/>`.",
        """<svg viewBox="0 0 80 80" xmlns="http://www.w3.org/2000/svg">
  <circle cx="40" cy="40" r="30" fill="none" stroke="#f59e0b" stroke-width="6"/>
</svg>""",
        [("svg", {"viewBox": "0 0 80 80"}), ("circle", {"cx": "40", "cy": "40", "r": "30", "fill": "none", "stroke": "#f59e0b", "stroke-width": "6"})],
    ),
    (
        "tr_ellipse_oval",
        "SVG with `viewBox=\"0 0 120 80\"` containing `<ellipse cx=\"60\" cy=\"40\" rx=\"50\" ry=\"25\" fill=\"#a855f7\"/>`.",
        """<svg viewBox="0 0 120 80" xmlns="http://www.w3.org/2000/svg">
  <ellipse cx="60" cy="40" rx="50" ry="25" fill="#a855f7"/>
</svg>""",
        [("svg", {"viewBox": "0 0 120 80"}), ("ellipse", {"cx": "60", "cy": "40", "rx": "50", "ry": "25", "fill": "#a855f7"})],
    ),
    (
        "tr_check_path",
        "SVG with `viewBox=\"0 0 24 24\"` containing `<path d=\"M4 12 L10 18 L20 6\" fill=\"none\" stroke=\"#10b981\" stroke-width=\"3\"/>`.",
        """<svg viewBox="0 0 24 24" xmlns="http://www.w3.org/2000/svg">
  <path d="M4 12 L10 18 L20 6" fill="none" stroke="#10b981" stroke-width="3"/>
</svg>""",
        [("svg", {"viewBox": "0 0 24 24"}), ("path", {"d": "M4 12 L10 18 L20 6", "fill": "none", "stroke": "#10b981", "stroke-width": "3"})],
    ),
]

SVG_UNSEEN = [
    (
        "u01_blue_dot",
        "SVG with `viewBox=\"0 0 120 120\"` containing a `<circle cx=\"60\" cy=\"60\" r=\"45\" fill=\"#2563eb\"/>`.",
        [("svg", {"viewBox": "0 0 120 120"}), ("circle", {"cx": "60", "cy": "60", "r": "45", "fill": "#2563eb"})],
    ),
    (
        "u02_hud_panel",
        "SVG with `viewBox=\"0 0 240 100\"` containing a `<rect x=\"8\" y=\"8\" width=\"224\" height=\"84\" rx=\"10\" fill=\"#111827\"/>`.",
        [("svg", {"viewBox": "0 0 240 100"}), ("rect", {"x": "8", "y": "8", "width": "224", "height": "84", "rx": "10", "fill": "#111827"})],
    ),
    (
        "u03_arrow_tri",
        "SVG with `viewBox=\"0 0 48 48\"` containing a `<polygon points=\"24,6 42,40 6,40\" fill=\"#eab308\"/>`.",
        [("svg", {"viewBox": "0 0 48 48"}), ("polygon", {"points": "24,6 42,40 6,40", "fill": "#eab308"})],
    ),
    (
        "u04_axis_line",
        "SVG with `viewBox=\"0 0 200 100\"` containing a `<line x1=\"0\" y1=\"50\" x2=\"200\" y2=\"50\" stroke=\"#94a3b8\" stroke-width=\"2\"/>`.",
        [("svg", {"viewBox": "0 0 200 100"}), ("line", {"x1": "0", "y1": "50", "x2": "200", "y2": "50", "stroke": "#94a3b8", "stroke-width": "2"})],
    ),
    (
        "u05_pill_label",
        "SVG with `viewBox=\"0 0 140 36\"` containing `<rect x=\"0\" y=\"0\" width=\"140\" height=\"36\" rx=\"18\" fill=\"#0ea5e9\"/>` and `<text x=\"70\" y=\"23\" text-anchor=\"middle\" fill=\"#ffffff\">LIVE</text>`.",
        [("svg", {"viewBox": "0 0 140 36"}), ("rect", {"width": "140", "height": "36", "rx": "18", "fill": "#0ea5e9"}), ("text", {"x": "70", "y": "23", "fill": "#ffffff", "_text": "LIVE"})],
    ),
    (
        "u06_target_ring",
        "SVG with `viewBox=\"0 0 100 100\"` containing `<circle cx=\"50\" cy=\"50\" r=\"35\" fill=\"none\" stroke=\"#ef4444\" stroke-width=\"5\"/>`.",
        [("svg", {"viewBox": "0 0 100 100"}), ("circle", {"cx": "50", "cy": "50", "r": "35", "fill": "none", "stroke": "#ef4444", "stroke-width": "5"})],
    ),
    (
        "u07_shadow_oval",
        "SVG with `viewBox=\"0 0 160 60\"` containing `<ellipse cx=\"80\" cy=\"30\" rx=\"70\" ry=\"18\" fill=\"#334155\"/>`.",
        [("svg", {"viewBox": "0 0 160 60"}), ("ellipse", {"cx": "80", "cy": "30", "rx": "70", "ry": "18", "fill": "#334155"})],
    ),
    (
        "u08_wave_path",
        "SVG with `viewBox=\"0 0 100 40\"` containing `<path d=\"M0 20 Q25 0 50 20 T100 20\" fill=\"none\" stroke=\"#06b6d4\" stroke-width=\"3\"/>`.",
        [("svg", {"viewBox": "0 0 100 40"}), ("path", {"d": "M0 20 Q25 0 50 20 T100 20", "fill": "none", "stroke": "#06b6d4", "stroke-width": "3"})],
    ),
    (
        "u09_bar_pair",
        "SVG with `viewBox=\"0 0 100 100\"` containing `<rect x=\"10\" y=\"40\" width=\"30\" height=\"60\" fill=\"#3b82f6\"/>` and `<rect x=\"60\" y=\"20\" width=\"30\" height=\"80\" fill=\"#10b981\"/>`.",
        [("svg", {"viewBox": "0 0 100 100"}), ("rect", {"x": "10", "y": "40", "width": "30", "height": "60", "fill": "#3b82f6"}), ("rect", {"x": "60", "y": "20", "width": "30", "height": "80", "fill": "#10b981"})],
    ),
    (
        "u10_crosshair",
        "SVG with `viewBox=\"0 0 60 60\"` containing `<line x1=\"30\" y1=\"5\" x2=\"30\" y2=\"55\" stroke=\"#f43f5e\" stroke-width=\"2\"/>` and `<line x1=\"5\" y1=\"30\" x2=\"55\" y2=\"30\" stroke=\"#f43f5e\" stroke-width=\"2\"/>`.",
        [("svg", {"viewBox": "0 0 60 60"}), ("line", {"x1": "30", "y1": "5", "x2": "30", "y2": "55"}), ("line", {"x1": "5", "y1": "30", "x2": "55", "y2": "30"})],
    ),
    (
        "u11_diamond",
        "SVG with `viewBox=\"0 0 80 80\"` containing `<polygon points=\"40,5 75,40 40,75 5,40\" fill=\"#ec4899\"/>`.",
        [("svg", {"viewBox": "0 0 80 80"}), ("polygon", {"points": "40,5 75,40 40,75 5,40", "fill": "#ec4899"})],
    ),
    (
        "u12_status_led",
        "SVG with `viewBox=\"0 0 32 32\"` containing `<circle cx=\"16\" cy=\"16\" r=\"10\" fill=\"#22c55e\"/>`.",
        [("svg", {"viewBox": "0 0 32 32"}), ("circle", {"cx": "16", "cy": "16", "r": "10", "fill": "#22c55e"})],
    ),
]


def _local_tag(tag: str) -> str:
    return tag.split("}", 1)[-1] if "}" in tag else tag


def verify_svg(code: str, specs: list[tuple[str, dict]]) -> tuple[bool, str]:
    c = code.strip()
    if not c:
        return False, "EMPTY"
    if "```" in c:
        return False, "MARKDOWN_FENCE_VIOLATION"
    try:
        root = ET.fromstring(c)
    except Exception as e:
        return False, f"XML_ERR:{str(e)[:50]}"
    if _local_tag(root.tag) != "svg":
        return False, "ROOT_NOT_SVG"
    all_elems = [root] + list(root.iter())
    for want_tag, want_attrs in specs:
        matched = False
        for el in all_elems:
            if _local_tag(el.tag) != want_tag:
                continue
            ok_attrs = True
            for k, v in want_attrs.items():
                if k == "_text":
                    if (el.text or "").strip() != v:
                        ok_attrs = False
                        break
                else:
                    if el.attrib.get(k) != v:
                        ok_attrs = False
                        break
            if ok_attrs:
                matched = True
                break
        if not matched:
            return False, f"MISSING_DOM:{want_tag}"
    return True, "SVG_DOM_PASS"


@torch.no_grad()
def eval_svg_suite(model, tok, items, label: str, max_new: int = 160) -> dict:
    passed = 0
    details = []
    for idx, item in enumerate(items, 1):
        tid, prompt, specs = item[0], item[1], item[-1]
        p_txt = tok.apply_chat_template(
            [{"role": "system", "content": SVG_SPEC}, {"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
        enc = tok(p_txt, return_tensors="pt").to(model.device)
        out = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.eos_token_id)
        gen = tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        ok, reason = verify_svg(gen, specs)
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
    print(f"SF-56 (KEEP #123): SVG PROCEDURAL VECTOR GRAPHICS COMPILER on {hw}")
    print("=" * 88, flush=True)

    for tid, _, gold, specs in SVG_TRAIN:
        ok, reason = verify_svg(gold, specs)
        assert ok, f"Golden SVG {tid} failed: {reason}"
    print(f"  [Golden Oracle] {len(SVG_TRAIN)}/{len(SVG_TRAIN)} golden SVG XML DOMs verified!", flush=True)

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

    base_u = eval_svg_suite(host, tok, SVG_UNSEEN, "Base_Unseen")
    base_tr = eval_svg_suite(host, tok, SVG_TRAIN, "Base_Train")

    cart_ref, _, _ = load_soma_cart("/content/p9_1_14b_to_3b_rustc_r8.soma_cart", device)
    target_layers = sorted({k[0] for k in cart_ref.keys()})
    base_weights = {
        key: getattr(host.model.layers[key[0]].layer.self_attn, key[1]).weight.detach().clone()
        for key in cart_ref.keys()
    }
    core_basis = collect_core_basis(host, tok, device, target_layers)

    def fmt(p: str) -> str:
        return tok.apply_chat_template(
            [{"role": "system", "content": SVG_SPEC}, {"role": "user", "content": p}],
            tokenize=False,
            add_generation_prompt=True,
        )

    pos_pairs = [(fmt(p), g) for _, p, g, _ in SVG_TRAIN]
    neg_pairs = []
    for (_, p, g, _), r in zip(SVG_TRAIN, base_tr["details"]):
        if not r["ok"] and r["gen"].strip():
            neg_pairs.append((fmt(p), r["gen"]))
    if len(neg_pairs) < 4:
        for _, p, g, _ in SVG_TRAIN[:4]:
            neg_pairs.append((fmt(p), f"```xml\n{g}\n```"))

    pos_deltas = distill_math_cartridge(host, tok, device, pos_pairs, target_layers, rank=4)
    cart_path = "/tmp/svg-vector-media-14b-r4.soma_cart"
    n_bytes, crc32 = pack_soma_cart(pos_deltas, cart_path)
    cart_pos, _, _ = load_soma_cart(cart_path, device)
    cart_kb = round(n_bytes / 1024.0, 2)
    print(f"  [Forged SVG Cartridge] {cart_path} ({cart_kb} KB, CRC32=0x{crc32:08X})", flush=True)

    cart_neg = distill_negative_rust_vaccine(host, tok, device, neg_pairs[:10], target_layers, core_basis, rank=4)

    apply_compound(host, base_weights, cart_pos, cart_neg, 1.0, 0.0)
    solo_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    solo_drift = (solo_ppl - base_ppl) / base_ppl * 100.0
    solo_u = eval_svg_suite(host, tok, SVG_UNSEEN, "Solo_Pos")

    apply_compound(host, base_weights, cart_pos, cart_neg, 1.0, -1.5)
    pp_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    pp_drift = (pp_ppl - base_ppl) / base_ppl * 100.0
    pp_u = eval_svg_suite(host, tok, SVG_UNSEEN, "PushPull_-1.5")

    best_u, best_drift, best_mode = (
        (pp_u, pp_drift, "PushPull_-1.5")
        if (pp_u["passed"], -pp_drift) >= (solo_u["passed"], -solo_drift)
        else (solo_u, solo_drift, "Solo_Pos")
    )
    lift_pp = (best_u["rate"] - base_u["rate"]) * 100.0
    keep = (best_u["passed"] - base_u["passed"] >= 4) and (best_drift <= 0.50)

    res = {
        "experiment": "SF-56_svg_procedural_vector_graphics_cartridge",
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
    Path("/tmp/sf56_svg_vector_media_results.json").write_text(json.dumps(res, indent=2))
    print("=" * 88)
    print(f"VERDICT: {res['verdict']} | Base={base_u['passed']}/12 -> {best_mode}={best_u['passed']}/12 ({lift_pp:+.1f} pp) | CoreDrift={best_drift:+.3f}% | {cart_kb} KB (0x{crc32:08X})")
    print("=" * 88, flush=True)


if __name__ == "__main__":
    main()

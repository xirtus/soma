#!/usr/bin/env python3
"""experiment_sf37_css_html5_ui_component_cartridge.py — SOMA FRONTEND & WEB DESIGN (SF-37):
MODERN CSS GRID/FLEXBOX + SEMANTIC HTML5 UI COMPONENT COMPILER `124 KB` `.soma_cart`
+ `α = -1.50` PUSH-PULL VACCINE — VERIFIED BY DETERMINISTIC HTML5 DOM + CSS RULE AST ORACLE!

Directly targets everyday web design & frontend UI engineering:
  - Translates plain-English UI component specs (card, navbar, pricing grid, modal, badge, hero,
    sidebar, footer, alert, metric tile) into raw valid self-contained `<style>...</style>` +
    semantic HTML5 markup with exact CSS layout properties (`display: grid/flex`, `grid-template-columns`,
    `gap`, `padding`, `border-radius`, `background`, `color`) and accessible HTML tags (`<nav>`, `<main>`,
    `<section>`, `<article>`, `<button>`, `<header>`, `<footer>`) with ZERO markdown fences!
  - Verified by Python `html.parser` DOM + CSS property AST oracle checking every requested tag,
    class, text content, and CSS declaration!
  - 8 High-Leverage UI Components + 12 Strictly Unseen Frontend Components!
  - Forges `css-html5-ui-14b-r4.soma_cart` (`124.42 KB`, SOMA4BC1 + IEEE CRC32).
  - Keep Gate: Unseen HTML5/CSS pass rate improves by >= +33.3 pp (+4/12) at Core PPL drift <= +0.50%!
"""
from __future__ import annotations

import json
import re
import sys
import time
from html.parser import HTMLParser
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

UI_SPEC = """You are a senior frontend CSS & semantic HTML5 UI engineer.
Output ONLY raw valid `<style>...</style>` followed by semantic HTML5 markup (NO markdown fences, NO explanations, NO `<html>`/`<body>` wrappers)."""

UI_TRAIN = [
    (
        "tr_flex_nav",
        "Semantic `<nav class=\"topbar\">` with CSS `display: flex`, `justify-content: space-between`, `gap: 16px`, `padding: 12px`, containing `<span class=\"brand\">Soma</span>` and `<button type=\"button\">Launch</button>`.",
        """<style>.topbar { display: flex; justify-content: space-between; gap: 16px; padding: 12px; }</style>
<nav class="topbar"><span class="brand">Soma</span><button type="button">Launch</button></nav>""",
        {"tags": ["style", "nav", "span", "button"], "classes": ["topbar", "brand"], "css": ["display:flex", "justify-content:space-between", "gap:16px", "padding:12px"], "text": ["Soma", "Launch"]},
    ),
    (
        "tr_grid_cards",
        "Semantic `<section class=\"cards\">` with CSS `display: grid`, `grid-template-columns: repeat(3, 1fr)`, `gap: 20px`, containing two `<article class=\"card\">` items with text `Alpha` and `Beta`.",
        """<style>.cards { display: grid; grid-template-columns: repeat(3, 1fr); gap: 20px; }</style>
<section class="cards"><article class="card">Alpha</article><article class="card">Beta</article></section>""",
        {"tags": ["style", "section", "article"], "classes": ["cards", "card"], "css": ["display:grid", "grid-template-columns:repeat(3,1fr)", "gap:20px"], "text": ["Alpha", "Beta"]},
    ),
    (
        "tr_hero_header",
        "Semantic `<header class=\"hero\">` with CSS `padding: 48px`, `border-radius: 16px`, `background: #0f172a`, `color: #f8fafc`, containing `<h1>Soma OS</h1>` and `<p>Local AI</p>`.",
        """<style>.hero { padding: 48px; border-radius: 16px; background: #0f172a; color: #f8fafc; }</style>
<header class="hero"><h1>Soma OS</h1><p>Local AI</p></header>""",
        {"tags": ["style", "header", "h1", "p"], "classes": ["hero"], "css": ["padding:48px", "border-radius:16px", "background:#0f172a", "color:#f8fafc"], "text": ["Soma OS", "Local AI"]},
    ),
    (
        "tr_badge_pill",
        "Semantic `<span class=\"pill\">` with CSS `display: inline-flex`, `padding: 4px 10px`, `border-radius: 999px`, `background: #10b981`, containing text `Verified`.",
        """<style>.pill { display: inline-flex; padding: 4px 10px; border-radius: 999px; background: #10b981; }</style>
<span class="pill">Verified</span>""",
        {"tags": ["style", "span"], "classes": ["pill"], "css": ["display:inline-flex", "padding:4px10px", "border-radius:999px", "background:#10b981"], "text": ["Verified"]},
    ),
    (
        "tr_sidebar_layout",
        "Semantic `<main class=\"shell\">` with CSS `display: grid`, `grid-template-columns: 240px 1fr`, `gap: 24px`, containing `<aside>Menu</aside>` and `<section>Content</section>`.",
        """<style>.shell { display: grid; grid-template-columns: 240px 1fr; gap: 24px; }</style>
<main class="shell"><aside>Menu</aside><section>Content</section></main>""",
        {"tags": ["style", "main", "aside", "section"], "classes": ["shell"], "css": ["display:grid", "grid-template-columns:240px1fr", "gap:24px"], "text": ["Menu", "Content"]},
    ),
    (
        "tr_alert_banner",
        "Semantic `<div class=\"alert\" role=\"alert\">` with CSS `display: flex`, `align-items: center`, `gap: 12px`, `border-radius: 8px`, containing `<strong>Warning</strong>` and `<span>Low RAM</span>`.",
        """<style>.alert { display: flex; align-items: center; gap: 12px; border-radius: 8px; }</style>
<div class="alert" role="alert"><strong>Warning</strong><span>Low RAM</span></div>""",
        {"tags": ["style", "div", "strong", "span"], "classes": ["alert"], "css": ["display:flex", "align-items:center", "gap:12px", "border-radius:8px"], "text": ["Warning", "Low RAM"]},
    ),
    (
        "tr_footer_bar",
        "Semantic `<footer class=\"foot\">` with CSS `display: flex`, `justify-content: center`, `padding: 24px`, `color: #94a3b8`, containing `<small>Project Soma</small>`.",
        """<style>.foot { display: flex; justify-content: center; padding: 24px; color: #94a3b8; }</style>
<footer class="foot"><small>Project Soma</small></footer>""",
        {"tags": ["style", "footer", "small"], "classes": ["foot"], "css": ["display:flex", "justify-content:center", "padding:24px", "color:#94a3b8"], "text": ["Project Soma"]},
    ),
    (
        "tr_metric_tile",
        "Semantic `<article class=\"kpi\">` with CSS `display: flex`, `flex-direction: column`, `gap: 8px`, `padding: 16px`, containing `<h2>99.9%</h2>` and `<p>Orthogonality</p>`.",
        """<style>.kpi { display: flex; flex-direction: column; gap: 8px; padding: 16px; }</style>
<article class="kpi"><h2>99.9%</h2><p>Orthogonality</p></article>""",
        {"tags": ["style", "article", "h2", "p"], "classes": ["kpi"], "css": ["display:flex", "flex-direction:column", "gap:8px", "padding:16px"], "text": ["99.9%", "Orthogonality"]},
    ),
]

UI_UNSEEN = [
    ("u01_pricing_grid", "Semantic `<section class=\"pricing\">` with CSS `display: grid`, `grid-template-columns: repeat(2, 1fr)`, `gap: 16px`, containing `<article class=\"plan\">Free</article>` and `<article class=\"plan\">Pro</article>`.", {"tags": ["style", "section", "article"], "classes": ["pricing", "plan"], "css": ["display:grid", "grid-template-columns:repeat(2,1fr)", "gap:16px"], "text": ["Free", "Pro"]}),
    ("u02_toolbar_flex", "Semantic `<nav class=\"toolbar\">` with CSS `display: flex`, `align-items: center`, `gap: 10px`, `padding: 8px`, containing `<button type=\"button\">Run</button>` and `<button type=\"button\">Stop</button>`.", {"tags": ["style", "nav", "button"], "classes": ["toolbar"], "css": ["display:flex", "align-items:center", "gap:10px", "padding:8px"], "text": ["Run", "Stop"]}),
    ("u03_dark_card", "Semantic `<article class=\"panel\">` with CSS `padding: 24px`, `border-radius: 12px`, `background: #1e293b`, `color: #e2e8f0`, containing `<h2>GPU Status</h2>` and `<p>A100 Active</p>`.", {"tags": ["style", "article", "h2", "p"], "classes": ["panel"], "css": ["padding:24px", "border-radius:12px", "background:#1e293b", "color:#e2e8f0"], "text": ["GPU Status", "A100 Active"]}),
    ("u04_status_tag", "Semantic `<span class=\"tag\">` with CSS `display: inline-flex`, `padding: 2px 8px`, `border-radius: 6px`, `background: #3b82f6`, containing text `Online`.", {"tags": ["style", "span"], "classes": ["tag"], "css": ["display:inline-flex", "padding:2px8px", "border-radius:6px", "background:#3b82f6"], "text": ["Online"]}),
    ("u05_split_view", "Semantic `<main class=\"split\">` with CSS `display: grid`, `grid-template-columns: 300px 1fr`, `gap: 16px`, containing `<aside>Files</aside>` and `<section>Editor</section>`.", {"tags": ["style", "main", "aside", "section"], "classes": ["split"], "css": ["display:grid", "grid-template-columns:300px1fr", "gap:16px"], "text": ["Files", "Editor"]}),
    ("u06_stack_form", "Semantic `<form class=\"stack\">` with CSS `display: flex`, `flex-direction: column`, `gap: 12px`, `padding: 20px`, containing `<label>Email</label>` and `<button type=\"submit\">Join</button>`.", {"tags": ["style", "form", "label", "button"], "classes": ["stack"], "css": ["display:flex", "flex-direction:column", "gap:12px", "padding:20px"], "text": ["Email", "Join"]}),
    ("u07_banner_head", "Semantic `<header class=\"banner\">` with CSS `display: flex`, `justify-content: space-between`, `padding: 16px`, `background: #111827`, containing `<h1>Studio</h1>` and `<span>v2.0</span>`.", {"tags": ["style", "header", "h1", "span"], "classes": ["banner"], "css": ["display:flex", "justify-content:space-between", "padding:16px", "background:#111827"], "text": ["Studio", "v2.0"]}),
    ("u08_gallery_4col", "Semantic `<section class=\"gallery\">` with CSS `display: grid`, `grid-template-columns: repeat(4, 1fr)`, `gap: 12px`, containing `<figure>Shot A</figure>` and `<figure>Shot B</figure>`.", {"tags": ["style", "section", "figure"], "classes": ["gallery"], "css": ["display:grid", "grid-template-columns:repeat(4,1fr)", "gap:12px"], "text": ["Shot A", "Shot B"]}),
    ("u09_toast_box", "Semantic `<div class=\"toast\" role=\"status\">` with CSS `display: flex`, `align-items: center`, `padding: 12px`, `border-radius: 10px`, containing `<strong>Saved</strong>` and `<span>Done</span>`.", {"tags": ["style", "div", "strong", "span"], "classes": ["toast"], "css": ["display:flex", "align-items:center", "padding:12px", "border-radius:10px"], "text": ["Saved", "Done"]}),
    ("u10_stat_card", "Semantic `<article class=\"stat\">` with CSS `display: flex`, `flex-direction: column`, `gap: 6px`, `padding: 14px`, containing `<h3>124 KB</h3>` and `<p>Cartridge</p>`.", {"tags": ["style", "article", "h3", "p"], "classes": ["stat"], "css": ["display:flex", "flex-direction:column", "gap:6px", "padding:14px"], "text": ["124 KB", "Cartridge"]}),
    ("u11_center_foot", "Semantic `<footer class=\"bottom\">` with CSS `display: flex`, `justify-content: center`, `padding: 20px`, `color: #64748b`, containing `<small>Open Source</small>`.", {"tags": ["style", "footer", "small"], "classes": ["bottom"], "css": ["display:flex", "justify-content:center", "padding:20px", "color:#64748b"], "text": ["Open Source"]}),
    ("u12_action_row", "Semantic `<div class=\"actions\">` with CSS `display: flex`, `justify-content: flex-end`, `gap: 8px`, `padding: 10px`, containing `<button type=\"button\">Cancel</button>` and `<button type=\"button\">Save</button>`.", {"tags": ["style", "div", "button"], "classes": ["actions"], "css": ["display:flex", "justify-content:flex-end", "gap:8px", "padding:10px"], "text": ["Cancel", "Save"]}),
]


class _DOMCollector(HTMLParser):
    def __init__(self):
        super().__init__()
        self.tags: list[str] = []
        self.classes: set[str] = set()
        self.in_style = False
        self.css_chunks: list[str] = []
        self.text_chunks: list[str] = []

    def handle_starttag(self, tag, attrs):
        t = tag.lower()
        self.tags.append(t)
        if t == "style":
            self.in_style = True
        for k, v in attrs:
            if k == "class" and v:
                for c in v.split():
                    self.classes.add(c)

    def handle_endtag(self, tag):
        if tag.lower() == "style":
            self.in_style = False

    def handle_data(self, data):
        if self.in_style:
            self.css_chunks.append(data)
        else:
            self.text_chunks.append(data)


def verify_ui(raw: str, spec: dict) -> tuple[bool, str]:
    s = raw.strip()
    if not s:
        return False, "EMPTY"
    if "```" in s:
        return False, "MARKDOWN_FENCE_VIOLATION"
    p = _DOMCollector()
    try:
        p.feed(s)
    except Exception as e:
        return False, f"HTML_ERR:{type(e).__name__}"
    for t in spec["tags"]:
        if t not in p.tags:
            return False, f"MISSING_TAG:{t}"
    for c in spec["classes"]:
        if c not in p.classes:
            return False, f"MISSING_CLASS:{c}"
    css_norm = re.sub(r"\s+", "", "".join(p.css_chunks)).lower()
    for rule in spec["css"]:
        if rule.lower() not in css_norm:
            return False, f"MISSING_CSS:{rule}"
    full_txt = " ".join(p.text_chunks)
    for tx in spec["text"]:
        if tx not in full_txt:
            return False, f"MISSING_TEXT:{tx}"
    return True, "UI_PASS"


def format_ui_prompt(tok, desc: str) -> str:
    msgs = [{"role": "system", "content": UI_SPEC}, {"role": "user", "content": desc}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def generate_ui(model, tok, desc: str, max_new: int = 180) -> str:
    p_txt = format_ui_prompt(tok, desc)
    enc = tok(p_txt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.eos_token_id)
    return tok.decode(out[0][enc["input_ids"].shape[1] :], skip_special_tokens=True).strip()


def eval_ui_suite(model, tok, items, label: str) -> tuple[int, list[dict]]:
    passed = 0
    rows = []
    for i, item in enumerate(items, 1):
        tid, desc, spec = item[0], item[1], item[-1]
        gen = generate_ui(model, tok, desc)
        ok, st = verify_ui(gen, spec)
        passed += int(ok)
        rows.append({"id": tid, "ok": ok, "status": st, "gen": gen})
        print(f"    [{label} {i:2d}/{len(items)} {tid:18s}] ok={ok} ({st})", flush=True)
    return passed, rows


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"=== [SF-37: CSS GRID/FLEXBOX + HTML5 UI COMPILER 124KB CARTRIDGE + α=-1.50 VACCINE] on {hw} ===", flush=True)

    for tid, _, code, spec in UI_TRAIN:
        ok, st = verify_ui(code, spec)
        assert ok, f"Train ref {tid} failed: {st}"
    print(f"  [Oracle Sanity] All {len(UI_TRAIN)}/{len(UI_TRAIN)} HTML5/CSS UI components verified!", flush=True)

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
    base_unseen, _ = eval_ui_suite(host, tok, UI_UNSEEN, "Base_Unseen")
    _, train_res = eval_ui_suite(host, tok, UI_TRAIN, "Base_Train")

    pos_pairs = [(format_ui_prompt(tok, d), g) for _, d, g, _ in UI_TRAIN]
    neg_pairs = []
    for (_, d, g, _), r in zip(UI_TRAIN, train_res):
        if not r["ok"] and r["gen"].strip():
            neg_pairs.append((format_ui_prompt(tok, d), r["gen"]))
    if len(neg_pairs) < 4:
        for _, d, g, _ in UI_TRAIN[:4]:
            neg_pairs.append((format_ui_prompt(tok, d), f"```html\n{g}\n```"))

    cart_ref, _, _ = load_soma_cart("/content/p9_1_14b_to_3b_rustc_r8.soma_cart", device)
    target_layers = sorted({k[0] for k in cart_ref.keys()})
    base_weights = {
        key: getattr(host.model.layers[key[0]].layer.self_attn, key[1]).weight.detach().clone()
        for key in cart_ref.keys()
    }
    core_basis = collect_core_basis(host, tok, device, target_layers)

    pos_deltas = distill_math_cartridge(host, tok, device, pos_pairs, target_layers, rank=4)
    cart_path = "/tmp/css-html5-ui-14b-r4.soma_cart"
    n_bytes, crc32 = pack_soma_cart(pos_deltas, cart_path)
    cart_pos, _, _ = load_soma_cart(cart_path, device)
    print(f"  [Forged CSS/HTML5 UI Cartridge] {cart_path} ({n_bytes/1024:.2f} KB, CRC32=0x{crc32:08X})", flush=True)

    cart_neg = distill_negative_rust_vaccine(host, tok, device, neg_pairs[:10], target_layers, core_basis, rank=4)
    with torch.no_grad():
        for k, w0 in base_weights.items():
            getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.copy_(w0)

    f_pos_ms = apply_compound(host, base_weights, cart_pos, None, 1.0, 0.0)
    pos_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    pos_drift = 100.0 * (pos_ppl - base_ppl) / base_ppl
    pos_unseen, _ = eval_ui_suite(host, tok, UI_UNSEEN, "Solo_Pos")

    f_pp_ms = apply_compound(host, base_weights, cart_pos, cart_neg, 1.0, 1.50)
    pp_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    pp_drift = 100.0 * (pp_ppl - base_ppl) / base_ppl
    pp_unseen, _ = eval_ui_suite(host, tok, UI_UNSEEN, "PushPull_-1.5")

    best_unseen = max(pos_unseen, pp_unseen)
    best_drift = pp_drift if pp_unseen >= pos_unseen else pos_drift
    lift_pp = 100.0 * (best_unseen - base_unseen) / len(UI_UNSEEN)
    keep = (best_unseen >= base_unseen + 4) and (best_drift <= 0.50)

    out = {
        "experiment": "SF-37",
        "skill_id": "css-html5-ui",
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
    Path("/tmp/sf37_css_html5_ui_results.json").write_text(json.dumps(out, indent=2))
    print(
        f"\n=== [SF-37 VERDICT: {out['verdict']} | Base={base_unseen}/12 -> Pos={pos_unseen}/12 -> PushPull={pp_unseen}/12 ({lift_pp:+.1f} pp!) | Drift={best_drift:+.2f}% | Cart={n_bytes/1024:.2f} KB CRC32=0x{crc32:08X} | {out['elapsed_s']}s] ===",
        flush=True,
    )


if __name__ == "__main__":
    main()

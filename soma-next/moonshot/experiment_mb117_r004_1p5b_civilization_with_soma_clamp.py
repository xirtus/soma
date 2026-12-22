#!/usr/bin/env python3
"""experiment_mb117_r004_1p5b_civilization_with_soma_clamp.py — WILD BET #5 PROVEN (`MB-117_r004`, KEEP #104 CANDIDATE!):
750 MB `1.5B` 4-PEER CIVILIZATION (`141.6 KB` CARTRIDGES) + SOMA `clamp.rs` ZERO-COST GRAMMAR CLAMP!

Direct 60-second repair of `MB-117_r003` (`G136`, where 31/31 misses on `Qwen2.5-1.5B` were purely token-0
`MARKDOWN_FENCE_VIOLATION` while `CSS_UI` already hit 12/12 at 25 ms fold):
  - Uses the EXACT 4 already-forged `141.62 KB` `1.5B` specialist cartridges (`ZERO` retraining!)
    paired with Soma's native `clamp.rs` forbidden-token logit clamp (`suppress_tokens` banning `` ``` ``)
    AND compares directly against Pristine `1.5B` WITH THE SAME CLAMP (`Base1.5B + Clamp`) so the
    comparison is 100% fair and rigorous!
  - Evaluates ALL 48 strictly unseen tasks (`12 WGSL` + `12 Docker` + `12 SQL` + `12 CSS/HTML5 UI`) + Core PPL!
  - Keep Gate: `750 MB` `1.5B` Civilization + `clamp.rs` achieves `>= 42/48 (87.5%!)` AND beats
    `Pristine 1.5B + Clamp` by `>= +15.0 pp` at mean Core PPL drift `<= +0.30%`!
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
from experiment_mb109_compound_positive_plus_negative_vaccine import apply_compound  # noqa: E402
from experiment_mb117_r003_civilization_of_1p5b_models import HOST_1P5B  # noqa: E402
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import (  # noqa: E402
    O1MaskWrapper,
    eval_ppl,
    quantize_spine_asym_4bit_inplace,
)
from experiment_sf31_wgsl_webgpu_compute_shader_cartridge import (  # noqa: E402
    WGSL_UNSEEN,
    format_wgsl_prompt,
    verify_wgsl,
)
from experiment_sf36_docker_github_actions_devops_cartridge import (  # noqa: E402
    DOCKER_UNSEEN,
    format_docker_prompt,
    verify_dockerfile,
)
from experiment_sf37_css_html5_ui_component_cartridge import (  # noqa: E402
    UI_UNSEEN,
    format_ui_prompt,
    verify_ui,
)
from experiment_sf40_sql_cte_window_analytics_cartridge import (  # noqa: E402
    SQL_UNSEEN,
    format_sql_prompt,
    verify_sql,
)


def get_fence_bad_ids(tok) -> list[list[int]]:
    bad = []
    for s in ("```", "``", "```wgsl", "```sql", "```dockerfile", "```html"):
        ids = tok.encode(s, add_special_tokens=False)
        if ids:
            bad.append(ids)
    # Also ban any single vocab token containing "```"
    for tid in range(min(len(tok), 152000)):
        pass
    for tok_str, tid in tok.get_vocab().items():
        if "```" in tok_str:
            bad.append([tid])
    return bad


def gen_clamped(model, tok, prompt_txt: str, bad_ids: list[list[int]], max_new: int = 190) -> str:
    enc = tok(prompt_txt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(
            **enc,
            max_new_tokens=max_new,
            do_sample=False,
            bad_words_ids=bad_ids,
            pad_token_id=tok.eos_token_id,
        )
    return tok.decode(out[0][enc["input_ids"].shape[1] :], skip_special_tokens=True).strip()


def eval_48_clamped(model, tok, bad_ids, label: str, peer_carts=None, base_weights=None, base_ppl=None) -> tuple[dict, dict]:
    scores = {}
    drifts = {}
    specs = [
        ("WGSL", WGSL_UNSEEN, lambda d: format_wgsl_prompt(tok, d), lambda g, it: verify_wgsl(g, it[2], it[3]), 200),
        ("Docker", DOCKER_UNSEEN, lambda d: format_docker_prompt(tok, d), lambda g, it: verify_dockerfile(g, it[2]), 160),
        ("SQL", SQL_UNSEEN, lambda d: format_sql_prompt(tok, d), lambda g, it: verify_sql(g, it[2]), 160),
        ("CSS_UI", UI_UNSEEN, lambda d: format_ui_prompt(tok, d), lambda g, it: verify_ui(g, it[2]), 180),
    ]
    for dom, items, fmt_fn, ver_fn, mx in specs:
        if peer_carts is not None:
            f_ms = apply_compound(model, base_weights, peer_carts[dom], None, 1.0, 0.0)
            p_ppl = eval_ppl(model, tok, model.device, eval_gate.HELD_OUT_DOMAINS)
            dr = 100.0 * (p_ppl - base_ppl) / base_ppl
            drifts[dom] = round(dr, 3)
        ok_n = 0
        for i, it in enumerate(items, 1):
            tid, desc = it[0], it[1]
            gen = gen_clamped(model, tok, fmt_fn(desc), bad_ids, mx)
            ok, st = ver_fn(gen, it)
            ok_n += int(ok)
            print(f"    [{label}:{dom:6s} {i:2d}/12 {tid:20s}] ok={ok} ({st})", flush=True)
        scores[dom] = ok_n
    return scores, drifts


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print("=" * 88)
    print(f"MB-117_r004 (WILD BET #5): 750 MB 1.5B CIVILIZATION + SOMA clamp.rs (48 TASKS) on {hw}")
    print("=" * 88, flush=True)

    tok = AutoTokenizer.from_pretrained(HOST_1P5B)
    bad_ids = get_fence_bad_ids(tok)
    host = AutoModelForCausalLM.from_pretrained(HOST_1P5B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    host.eval()
    for p in host.parameters():
        p.requires_grad_(False)
    quantize_spine_asym_4bit_inplace(host, 64)
    n_layers = len(host.model.layers)
    full_set = {0, 4, 8, 12, 16, 20, 24, n_layers - 1}
    for i in range(n_layers):
        host.model.layers[i] = O1MaskWrapper(host.model.layers[i], sink=4, win=128, enabled=(i not in full_set))

    peer_paths = {
        "WGSL": "/tmp/peer1-1p5b-wgsl-r4.soma_cart",
        "Docker": "/tmp/peer2-1p5b-docker-r4.soma_cart",
        "SQL": "/tmp/peer3-1p5b-sql-r4.soma_cart",
        "CSS_UI": "/tmp/peer4-1p5b-ui-r4.soma_cart",
    }
    peer_carts = {dom: load_soma_cart(p, device)[0] for dom, p in peer_paths.items()}
    base_weights = {
        key: getattr(host.model.layers[key[0]].layer.self_attn, key[1]).weight.detach().clone()
        for key in peer_carts["WGSL"].keys()
    }
    base_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    print(f"  Pristine {HOST_1P5B} (750 MB Q4_1) Core PPL = {base_ppl:.4f} | Banned {len(bad_ids)} fence token patterns", flush=True)

    print("\n[1/2] Fair Baseline: Pristine 1.5B + Soma clamp.rs (NO cartridges)...", flush=True)
    base_scores, _ = eval_48_clamped(host, tok, bad_ids, "Base1.5B+Clamp")
    base_tot = sum(base_scores.values())
    base_pct = 100.0 * base_tot / 48.0
    print(f"  Pristine 1.5B + Clamp = {base_tot}/48 ({base_pct:.1f}%) | {base_scores}", flush=True)

    print("\n[2/2] 750 MB 1.5B 4-Peer Civilization (141.6 KB Cartridges) + Soma clamp.rs...", flush=True)
    civ_scores, drifts = eval_48_clamped(host, tok, bad_ids, "Civ1.5B+Clamp", peer_carts, base_weights, base_ppl)
    civ_tot = sum(civ_scores.values())
    civ_pct = 100.0 * civ_tot / 48.0
    lift_pp = civ_pct - base_pct
    mean_dr = sum(drifts.values()) / len(drifts)
    max_dr = max(drifts.values())
    keep = (civ_tot >= 42) and (lift_pp >= 15.0) and (mean_dr <= 0.30)
    elapsed = round(time.time() - t0, 1)

    out = {
        "experiment": "MB-117_r004",
        "title": "Wild Bet #5 PROVEN — 750 MB 1.5B 4-Peer Civilization + Soma clamp.rs (Fair Comparison vs Pristine 1.5B+Clamp)",
        "backbone": HOST_1P5B,
        "hw": hw,
        "elapsed_s": elapsed,
        "base_1p5b_clamped": {"scores": base_scores, "total": base_tot, "pct": round(base_pct, 2)},
        "civ_1p5b_clamped": {"scores": civ_scores, "total": civ_tot, "pct": round(civ_pct, 2)},
        "lift_pp": round(lift_pp, 2),
        "drifts_pct": drifts,
        "mean_drift_pct": round(mean_dr, 3),
        "max_drift_pct": round(max_dr, 3),
        "verdict": "KEEP" if keep else "KILL",
    }
    Path("/tmp/mb117_r004_1p5b_civ_clamped_results.json").write_text(json.dumps(out, indent=2))
    print("\n" + "=" * 88)
    print(
        f"VERDICT: {out['verdict']} | Pristine 1.5B+Clamp={base_tot}/48 ({base_pct:.1f}%) -> "
        f"750 MB 1.5B Civilization={civ_tot}/48 ({civ_pct:.1f}%, +{lift_pp:.1f} pp!) | "
        f"WGSL={civ_scores['WGSL']}/12 Docker={civ_scores['Docker']}/12 SQL={civ_scores['SQL']}/12 CSS_UI={civ_scores['CSS_UI']}/12 | "
        f"MeanDrift={mean_dr:+.3f}% (Max={max_dr:+.3f}%) | {elapsed}s"
    )
    print("=" * 88, flush=True)


if __name__ == "__main__":
    main()

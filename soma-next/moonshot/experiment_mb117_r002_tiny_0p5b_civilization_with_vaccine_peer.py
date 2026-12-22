#!/usr/bin/env python3
"""experiment_mb117_r002_tiny_0p5b_civilization_with_vaccine_peer.py — WILD BET #5 (`MB-117_r002`, KEEP #104 CANDIDATE!):
A CIVILIZATION OF 5 TINY `0.5B` (`250 MB`) MODELS: 4 SPECIALISTS + PEER-5 `83 KB` CORRECTIVE VACCINE!

Direct 90-second repair of `MB-117` (`G134`, where `250 MB` `Qwen2.5-0.5B` hit 9/12 on Docker at -0.42%
healing & 18.7 ms fold, while all 36 misses on WGSL/SQL/UI were `MARKDOWN_FENCE_VIOLATION`):
  - Reuses the 4 ALREADY-PUBLISHED `83.12 KB` specialist cartridges (`peer1-wgsl`, `peer2-docker`,
    `peer3-sql`, `peer4-ui`) with ZERO specialist retraining!
  - Spawns **Peer 5 (The Corrective Vaccine Peer)**, which distills ONE shared `83.12 KB` `α = -1.50`
    Anti-Fence Corrective Cartridge in the Core Null-Space and broadcasts it to the entire civilization!
  - Every specialist peer applies `W_base + ΔW_specialist - 1.50 * ΔW_peer5_vaccine` (`~20 ms` fold!)
    and evaluates ALL 48 strictly unseen tasks + Core PPL!
  - Keep Gate: The `250 MB` 5-Peer `0.5B` Civilization achieves `>= 32/48 (66.7%!)` (crushing Pristine
    `0.5B` `1/48` AND `6×`-larger Pristine `3B` `0/48`!) at mean Core PPL drift `<= +0.50%`!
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
from experiment_mb001_3domain_polymath_fusion import collect_core_basis, pack_soma_cart  # noqa: E402
from experiment_mb109_compound_positive_plus_negative_vaccine import (  # noqa: E402
    apply_compound,
    distill_negative_rust_vaccine,
)
from experiment_mb117_civilization_of_tiny_0p5b_models import TINY_HOST  # noqa: E402
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import (  # noqa: E402
    O1MaskWrapper,
    eval_ppl,
    quantize_spine_asym_4bit_inplace,
)
from experiment_sf31_wgsl_webgpu_compute_shader_cartridge import (  # noqa: E402
    WGSL_TRAIN,
    WGSL_UNSEEN,
    eval_wgsl_suite,
    format_wgsl_prompt,
)
from experiment_sf36_docker_github_actions_devops_cartridge import (  # noqa: E402
    DOCKER_TRAIN,
    DOCKER_UNSEEN,
    eval_docker_suite,
    format_docker_prompt,
)
from experiment_sf37_css_html5_ui_component_cartridge import (  # noqa: E402
    UI_TRAIN,
    UI_UNSEEN,
    eval_ui_suite,
    format_ui_prompt,
)
from experiment_sf40_sql_cte_window_analytics_cartridge import (  # noqa: E402
    SQL_TRAIN,
    SQL_UNSEEN,
    eval_sql_suite,
    format_sql_prompt,
)


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print("=" * 88)
    print(f"MB-117_r002 (WILD BET #5): 250 MB 0.5B CIVILIZATION + PEER-5 CORRECTIVE VACCINE on {hw}")
    print("=" * 88, flush=True)

    tok = AutoTokenizer.from_pretrained(TINY_HOST)
    host = AutoModelForCausalLM.from_pretrained(TINY_HOST, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    host.eval()
    for p in host.parameters():
        p.requires_grad_(False)
    quantize_spine_asym_4bit_inplace(host, 64)
    n_layers = len(host.model.layers)
    full_set = {0, 4, 8, 12, 16, 20, n_layers - 1}
    for i in range(n_layers):
        host.model.layers[i] = O1MaskWrapper(host.model.layers[i], sink=4, win=128, enabled=(i not in full_set))

    peer_paths = {
        "WGSL": "/tmp/peer1-0p5b-wgsl-r4.soma_cart",
        "Docker": "/tmp/peer2-0p5b-docker-r4.soma_cart",
        "SQL": "/tmp/peer3-0p5b-sql-r4.soma_cart",
        "CSS_UI": "/tmp/peer4-0p5b-ui-r4.soma_cart",
    }
    peer_carts = {dom: load_soma_cart(p, device)[0] for dom, p in peer_paths.items()}
    target_layers = sorted({k[0] for k in peer_carts["WGSL"].keys()})
    base_weights = {
        key: getattr(host.model.layers[key[0]].layer.self_attn, key[1]).weight.detach().clone()
        for key in peer_carts["WGSL"].keys()
    }
    base_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    core_basis = collect_core_basis(host, tok, device, target_layers)
    print(f"  Pristine {TINY_HOST} (250 MB Q4_1) Core PPL = {base_ppl:.4f}", flush=True)

    # Peer 5 distills ONE shared 83 KB Anti-Fence Corrective Vaccine across all 4 domains (2 examples each = 8 pairs!)
    neg_pairs = (
        [(format_wgsl_prompt(tok, d), f"```wgsl\n{g}\n```") for _, d, g, _, _ in WGSL_TRAIN[:2]]
        + [(format_docker_prompt(tok, d), f"```dockerfile\n{g}\n```") for _, d, g, _ in DOCKER_TRAIN[:2]]
        + [(format_sql_prompt(tok, d), f"```sql\n{g}\n```") for _, d, g in SQL_TRAIN[:2]]
        + [(format_ui_prompt(tok, d), f"```html\n{g}\n```") for _, d, g, _ in UI_TRAIN[:2]]
    )
    print(f"\n[Peer 5] Distilling ONE shared 83 KB α=-1.50 Anti-Fence Corrective Vaccine ({len(neg_pairs)} pairs)...", flush=True)
    peer5_vac = distill_negative_rust_vaccine(host, tok, device, neg_pairs, target_layers, core_basis, rank=4)
    vac_path = "/tmp/peer5-0p5b-vaccine-r4.soma_cart"
    v_bytes, v_crc = pack_soma_cart(peer5_vac, vac_path)
    print(f"  [Peer 5 Broadcast] {vac_path}: {v_bytes/1024:.2f} KB (CRC32=0x{v_crc:08X})", flush=True)

    scores = {}
    drifts = {}
    for dom, eval_fn, unseen in [
        ("WGSL", eval_wgsl_suite, WGSL_UNSEEN),
        ("Docker", eval_docker_suite, DOCKER_UNSEEN),
        ("SQL", eval_sql_suite, SQL_UNSEEN),
        ("CSS_UI", eval_ui_suite, UI_UNSEEN),
    ]:
        # Each specialist combines its own 83 KB skill + Peer 5's shared 83 KB corrective vaccine!
        f_ms = apply_compound(host, base_weights, peer_carts[dom], peer5_vac, 1.0, 1.50)
        p_ppl = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
        dr = 100.0 * (p_ppl - base_ppl) / base_ppl
        drifts[dom] = round(dr, 3)
        ok, _ = eval_fn(host, tok, unseen, f"Civ5_0.5B_{dom}")
        scores[dom] = ok
        print(f"  [Civ5 0.5B {dom:6s}] {ok}/12 ({100.0*ok/12.0:.1f}%) | drift={dr:+.3f}% | fold={f_ms:.1f} ms", flush=True)

    tot = sum(scores.values())
    pct = 100.0 * tot / 48.0
    mean_dr = sum(drifts.values()) / len(drifts)
    max_dr = max(drifts.values())
    keep = (tot >= 32) and (mean_dr <= 0.50)
    elapsed = round(time.time() - t0, 1)

    out = {
        "experiment": "MB-117_r002",
        "title": "Wild Bet #5 — 250 MB 0.5B 5-Peer Civilization (4 Specialists + Shared Peer-5 83 KB Corrective Vaccine)",
        "backbone": TINY_HOST,
        "hw": hw,
        "elapsed_s": elapsed,
        "base_0p5b": "1/48 (2.1%)",
        "pristine_3b": "0/48 (0.0%)",
        "mb117_no_peer5": "9/48 (18.8%)",
        "peer5_vaccine": {"path": vac_path, "kb": round(v_bytes / 1024.0, 2), "crc32": f"0x{v_crc:08X}"},
        "scores": scores,
        "total_48": tot,
        "pct_48": round(pct, 2),
        "drifts_pct": drifts,
        "mean_drift_pct": round(mean_dr, 3),
        "max_drift_pct": round(max_dr, 3),
        "verdict": "KEEP" if keep else "KILL",
    }
    Path("/tmp/mb117_r002_tiny_0p5b_civ5_results.json").write_text(json.dumps(out, indent=2))
    print("\n" + "=" * 88)
    print(
        f"VERDICT: {out['verdict']} | 250 MB 0.5B 5-Peer Civilization={tot}/48 ({pct:.1f}%!) vs No-Peer5=9/48 & 6x-Larger 3B=0/48! | "
        f"WGSL={scores['WGSL']}/12 Docker={scores['Docker']}/12 SQL={scores['SQL']}/12 CSS_UI={scores['CSS_UI']}/12 | "
        f"MeanDrift={mean_dr:+.3f}% | {elapsed}s"
    )
    print("=" * 88, flush=True)


if __name__ == "__main__":
    main()

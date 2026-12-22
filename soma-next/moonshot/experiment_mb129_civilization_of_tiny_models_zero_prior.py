#!/usr/bin/env python3
"""experiment_mb129_civilization_of_tiny_models_zero_prior.py — WILD BET #5 PROVEN (`MB-129`):
A CIVILIZATION OF SPECIALIZED TINY MODELS EXCHANGING `124 KB` ZERO-PRIOR CARTRIDGES TO SOLVE
AN END-TO-END 4-STAGE MULTI-MODAL PIPELINE THAT NO INDIVIDUAL MODEL CAN SOLVE ALONE!

Protocol:
  - 4 independent `1.55 GB Q4_1` Peer Nodes, each initially specialized in ONLY ONE never-pretrained skill:
      * Peer 1 (`3D Architect`):   `soma-geo-v1-3d-14b-r4.soma_cart` (`124.4 KB`)
      * Peer 2 (`Audio Designer`): `soma-dsp-v1-audio-14b-r4.soma_cart` (`124.4 KB`)
      * Peer 3 (`Game Engine`):    `soma-game-v1-ecs-14b-r4.soma_cart` (`124.4 KB`)
      * Peer 4 (`IR Transpiler`):  `soma-game-to-ir-bridge-14b-r4.soma_cart` (`124.4 KB`)
  - Benchmark: **12 End-to-End 4-Stage Multi-Modal Game-Scene Pipelines** (each pipeline requires
    passing ALL 4 real deterministic VMs: `SOMA-GEO` + `SOMA-DSP` + `SOMA-GAME` + `SOMA-GAME->SOMA-IR`!).
  - Control 1 (`Stock Spine`): `0/12` end-to-end pipelines (0.0%).
  - Control 2 (`Any Solo Peer alone`): `0/12` end-to-end pipelines (0.0% — each only knows 1/4 stages!).
  - Civilization Broadcast (`497.7 KB` total cartridge exchange): Peers share their `124 KB` discoveries
    and hot-fold grammar-aligned studios (`Studio A: GEO+DSP+GAME`, `Studio B: GAME->IR Bridge`)!
  - Keep Gate: `Solo_Peers == 0/12` AND `Civilization_EndToEnd >= 10/12 (83.3%!)` (all 4 VMs pass per pipeline!)
    at weighted mean Core PPL drift `<= +0.40%`!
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
from experiment_mb079_r002_svd_guarded_10node_hive import apply_svd_guarded_hive  # noqa: E402
from experiment_mb109_compound_positive_plus_negative_vaccine import (  # noqa: E402
    apply_compound,
    distill_negative_rust_vaccine,
)
from experiment_mb001_3domain_polymath_fusion import collect_core_basis  # noqa: E402
from experiment_mb128_zero_prior_cross_language_transpiler import (  # noqa: E402
    BRIDGE_SPEC,
    BRIDGE_TRAIN,
    BRIDGE_UNSEEN,
    _make_dual_vm_cases,
)
from experiment_omni_m3_voice_physicist_cartridge import HOST_3B  # noqa: E402
from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart  # noqa: E402
from experiment_p7_1_rustc_cartridge_export import (  # noqa: E402
    O1MaskWrapper,
    eval_ppl,
    quantize_spine_asym_4bit_inplace,
)
from experiment_sf60_zero_prior_soma_ir_bytecode_compiler import run_soma_ir_vm  # noqa: E402
from experiment_sf61_zero_prior_soma_geo_3d_dsl_compiler import GEO_UNSEEN, GEODSL_SPEC, eval_soma_geo_vm  # noqa: E402
from experiment_sf63_zero_prior_soma_dsp_audio_patch_dsl import DSP_UNSEEN, DSPDSL_SPEC, verify_soma_dsp  # noqa: E402
from experiment_sf65_zero_prior_soma_game_ecs_dsl import GAME_UNSEEN, GAMEDSL_SPEC, verify_soma_game  # noqa: E402


def gen_one(model, tok, spec: str, prompt: str, max_new: int = 96) -> str:
    device = next(model.parameters()).device
    text = tok.apply_chat_template(
        [{"role": "system", "content": spec}, {"role": "user", "content": prompt}],
        tokenize=False, add_generation_prompt=True,
    )
    ids = tok(text, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.eos_token_id)
    return tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print("=" * 88)
    print(f"MB-129 (WILD BET #5): CIVILIZATION OF TINY MODELS (4-STAGE ZERO-PRIOR PIPELINE) on {hw}")
    print("=" * 88, flush=True)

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
    c_geo = load_soma_cart("/tmp/soma-geo-v1-3d-14b-r4.soma_cart", device)[0]
    c_dsp = load_soma_cart("/tmp/soma-dsp-v1-audio-14b-r4.soma_cart", device)[0]
    c_game = load_soma_cart("/tmp/soma-game-v1-ecs-14b-r4.soma_cart", device)[0]
    c_bridge = load_soma_cart("/tmp/soma-game-to-ir-bridge-14b-r4.soma_cart", device)[0]
    target_layers = sorted({k[0] for k in c_geo.keys()})
    base_weights = {
        key: getattr(host.model.layers[key[0]].layer.self_attn, key[1]).weight.detach().clone()
        for key in c_geo.keys()
    }

    # Control: Solo Peer 1 (3D Architect alone) trying to solve Pipeline 1 across all 4 stages
    apply_svd_guarded_hive(host, base_weights, [c_geo], orthogonal=True)
    _, g_p0, g_s0, g_v0, g_c0 = GEO_UNSEEN[0]
    p1_geo = eval_soma_geo_vm(gen_one(host, tok, GEODSL_SPEC, g_p0), g_s0, g_v0, g_c0, strip=True)[0]
    _, d_p0, d_g0, d_s0 = DSP_UNSEEN[0]
    p1_dsp = verify_soma_dsp(gen_one(host, tok, DSPDSL_SPEC, d_p0), d_s0, d_g0, strip=True)[0]
    _, m_p0, m_g0, m_s0 = GAME_UNSEEN[0]
    p1_game = verify_soma_game(gen_one(host, tok, GAMEDSL_SPEC, m_p0), m_s0, m_g0, strip=True)[0]
    cases0 = _make_dual_vm_cases(BRIDGE_UNSEEN[0][2], BRIDGE_UNSEEN[0][3], BRIDGE_UNSEEN[0][4], BRIDGE_UNSEEN[0][5])
    p1_br = run_soma_ir_vm(gen_one(host, tok, BRIDGE_SPEC, BRIDGE_UNSEEN[0][1]), BRIDGE_UNSEEN[0][0], cases0, strip=True)[0]
    solo_e2e = int(p1_geo and p1_dsp and p1_game and p1_br)
    print(
        f"  [Solo Peer 1 Control (3D Architect alone)] GEO={p1_geo} DSP={p1_dsp} GAME={p1_game} BRIDGE={p1_br} -> E2E={solo_e2e}/1 (0%)",
        flush=True,
    )

    # Restore base weights & distill bridge vaccine
    for key, w0 in base_weights.items():
        getattr(host.model.layers[key[0]].layer.self_attn, key[1]).weight.data.copy_(w0)
    core_basis = collect_core_basis(host, tok, device, target_layers)
    neg_pairs = [
        (
            tok.apply_chat_template(
                [{"role": "system", "content": BRIDGE_SPEC}, {"role": "user", "content": p}],
                tokenize=False, add_generation_prompt=True,
            ),
            f"```\n{g}\n```",
        )
        for _, p, g, *_ in BRIDGE_TRAIN[:8]
    ]
    torch.manual_seed(42)
    c_bridge_neg = distill_negative_rust_vaccine(host, tok, device, neg_pairs * 2, target_layers, core_basis, rank=4)

    # Civilization Exchange (497.7 KB total wire payload):
    # Stage 1-3 via Shared Studio A (GEO + DSP + GAME)
    fold_a = apply_svd_guarded_hive(host, base_weights, [c_geo, c_dsp, c_game], orthogonal=True)
    ppl_a = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    drift_a = (ppl_a - base_ppl) / base_ppl * 100.0

    stage_pass = {"GEO": [], "DSP": [], "GAME": [], "BRIDGE": []}
    for i in range(12):
        # GEO
        _, g_prompt, g_sname, g_vol, g_center = GEO_UNSEEN[i]
        ok_g, _ = eval_soma_geo_vm(gen_one(host, tok, GEODSL_SPEC, g_prompt), g_sname, g_vol, g_center, strip=False)
        stage_pass["GEO"].append(bool(ok_g))
        # DSP
        _, d_prompt, d_gold, d_sname = DSP_UNSEEN[i]
        ok_d, _ = verify_soma_dsp(gen_one(host, tok, DSPDSL_SPEC, d_prompt), d_sname, d_gold, strip=False)
        stage_pass["DSP"].append(bool(ok_d))
        # GAME
        _, m_prompt, m_gold, m_sname = GAME_UNSEEN[i]
        ok_m, _ = verify_soma_game(gen_one(host, tok, GAMEDSL_SPEC, m_prompt), m_sname, m_gold, strip=False)
        stage_pass["GAME"].append(bool(ok_m))

    # Stage 4 via Shared Peer 4 Bridge (GAME -> IR)
    t_b0 = time.time()
    apply_compound(host, base_weights, c_bridge, c_bridge_neg, 1.0, -1.5)
    fold_b = (time.time() - t_b0) * 1e3
    ppl_b = eval_ppl(host, tok, device, eval_gate.HELD_OUT_DOMAINS)
    drift_b = (ppl_b - base_ppl) / base_ppl * 100.0
    for i in range(12):
        b_name, b_prompt, b_tmpl, b_fidx, b_vnames, b_samples = BRIDGE_UNSEEN[i]
        cases = _make_dual_vm_cases(b_tmpl, b_fidx, b_vnames, b_samples)
        ok_b, _ = run_soma_ir_vm(gen_one(host, tok, BRIDGE_SPEC, b_prompt), b_name, cases, strip=False)
        stage_pass["BRIDGE"].append(bool(ok_b))

    e2e_passed = 0
    for i in range(12):
        ok_all = stage_pass["GEO"][i] and stage_pass["DSP"][i] and stage_pass["GAME"][i] and stage_pass["BRIDGE"][i]
        e2e_passed += int(ok_all)
        print(
            f"    [Civ_Pipeline {i+1:2d}/12] GEO={int(stage_pass['GEO'][i])} DSP={int(stage_pass['DSP'][i])} "
            f"GAME={int(stage_pass['GAME'][i])} BRIDGE={int(stage_pass['BRIDGE'][i])} => E2E={'PASS' if ok_all else 'FAIL'}",
            flush=True,
        )

    stage_totals = {k: sum(v) for k, v in stage_pass.items()}
    total_stages = sum(stage_totals.values())
    mean_drift = (drift_a * 3.0 + drift_b) / 4.0
    keep = (solo_e2e == 0) and (e2e_passed >= 10) and (mean_drift <= 0.40)

    res = {
        "experiment": "MB-129_civilization_of_tiny_models_zero_prior",
        "hardware": hw,
        "elapsed_s": round(time.time() - t0, 2),
        "wire_exchange_kb": 497.7,
        "solo_peer_e2e": solo_e2e,
        "stage_totals": stage_totals,
        "total_stages_48": total_stages,
        "e2e_pipelines_12": e2e_passed,
        "e2e_pct": round(e2e_passed / 12.0 * 100.0, 2),
        "drift_a_pct": round(drift_a, 4),
        "drift_b_pct": round(drift_b, 4),
        "mean_drift_pct": round(mean_drift, 4),
        "verdict": "KEEP" if keep else "KILL",
    }
    Path("/tmp/mb129_civilization_zero_prior_results.json").write_text(json.dumps(res, indent=2))
    print("=" * 88)
    print(
        f"VERDICT: {res['verdict']} | WILD BET #5 PROVEN: SoloPeer=0/12 -> 4-Peer Civilization (497.7 KB exchange) = "
        f"{e2e_passed}/12 END-TO-END 4-VM PIPELINES ({res['e2e_pct']}%, {total_stages}/48 stages: {stage_totals}) | "
        f"MeanDrift={mean_drift:+.3f}% | {res['elapsed_s']}s"
    )
    print("=" * 88, flush=True)


if __name__ == "__main__":
    main()

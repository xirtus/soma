#!/usr/bin/env python3
"""experiment_omni_m2_m6_tri_modal_ab.py — Phase 11 (OMNI-M2 + OMNI-M6) GPU Experiment.

Compares three sensory prompting/representation conditions on the frozen 12-pair
16 kHz physical-model vocal-tract A/B perturbation benchmark (`omni_gate.py`) using
`Qwen/Qwen2.5-Coder-3B-Instruct` (or `--model`):

  - Condition 1 (Baseline — Sequential Raw Spectral Summary `[A][B]`):
      Standard sequential `[Clip A][Clip B]` multi-frame raw spectral summaries without
      `.handbook` physics clamps or contrastive diff.
  - Condition 2 (`OMNI-M2` — `.handbook` Physics Clamps + Signed Diff `ΔS`):
      Woodshop Split telemetry (`ΔF0`, `ΔF2`, `Δ(H1-H2)`, `ΔHNR`, `ΔComb`, `ΔNotch`)
      paired with the signed diff-spectrogram `ΔS = S_B - S_A`.
  - Condition 3 (`OMNI-M6` — Contrastive Difference Tensor `ΔZ` + `OMNI-M2`):
      DTW-aligned sparse Contrastive Difference Tensor (`|ΔZ| > τ`) highlighting ONLY
      the active non-zero contrastive channels, cutting input tokens >= 35% vs Baseline
      while lifting blind A/B attribution accuracy and slashing `E[TTCA]`.

Saves full evaluation metrics to `/tmp/omni_m2_m6_results.json` (or `--out`).
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
import omni_gate  # noqa: E402


SYSTEM_INSTRUCTION = (
    "You are an acoustic physicist diagnosing blind A/B vocal-tract synthesis pairs. "
    "Exactly ONE clip (A or B) has a single physical perturbation from this exact set:\n"
    "  - f2_shift_up: +15% F2 formant frequency\n"
    "  - spectral_tilt_darker: -6 dB high-freq spectral tilt / steeper H1-H2\n"
    "  - aspiration_breathiness: +12% broadband aspiration noise / lower HNR\n"
    "  - pitch_drift_up: +5% F0 fundamental pitch\n"
    "  - metallic_comb_ring: 3.5 ms waveguide comb resonance\n"
    "  - nasal_antiformant_dip: -10 dB notch around 1100 Hz\n"
    "Reply ONLY with a single JSON object: "
    '{"perturbed_side": "A" or "B", "perturbation": "<one_of_the_6_labels>"}'
)


# ============================================================================
# Condition Prompt Builders
# ============================================================================

def _format_raw_spectral_summary(label: str, spec: List[List[float]]) -> str:
    """Verbose sequential frame-by-frame multi-band spectral summary (Baseline [A][B])."""
    lines = [f"[Clip {label} Raw 8-Band Log-Magnitude Spectrogram (dB across 8 frames)]"]
    band_hdr = " ".join(f"{lo}-{hi}Hz" for lo, hi in omni_gate.FREQ_BANDS_HZ)
    lines.append(f"  Bands: {band_hdr}")
    for t, row in enumerate(spec):
        vals = " ".join(f"{v:+6.1f}" for v in row)
        lines.append(f"  Frame {t:02d} (t={t*40:3d}ms): {vals}")
    # Per-band mean and std
    n_t = max(1, len(spec))
    means = [sum(spec[t][b] for t in range(n_t)) / n_t for b in range(len(omni_gate.FREQ_BANDS_HZ))]
    lines.append("  Mean dB: " + " ".join(f"{m:+6.1f}" for m in means))
    return "\n".join(lines)


def build_prompt_cond1_baseline(case: omni_gate.ABPairCase) -> str:
    """Condition 1: Sequential Raw Spectral Summary [A][B] without physics clamps or diff."""
    return (
        "Compare Clip A and Clip B sequentially from their raw spectral frames below.\n"
        "Identify which clip (A or B) has the perturbation and which of the 6 perturbations it is.\n\n"
        + _format_raw_spectral_summary("A", case.spec_a_matrix)
        + "\n\n"
        + _format_raw_spectral_summary("B", case.spec_b_matrix)
        + "\n\nOutput JSON only:"
    )


def build_prompt_cond2_omni_m2(case: omni_gate.ABPairCase) -> str:
    """Condition 2: OMNI-M2 Woodshop Split (.handbook Physics Clamps + Signed Diff ΔS)."""
    return (
        "Diagnose this A/B vocal synthesis pair using the Woodshop Split .handbook physics clamps "
        "and signed diff-spectrogram (Clip B minus Clip A).\n"
        "Sign rule: if a delta matches the perturbation signature in B-A, perturbed_side is B; "
        "if opposite sign, perturbed_side is A.\n\n"
        + omni_gate.format_handbook_diff_packet(case)
        + "\n\nOutput JSON only:"
    )


def build_prompt_cond3_omni_m6(case: omni_gate.ABPairCase, sparse_thresh: float = 1.5) -> Tuple[str, float]:
    """Condition 3 (r002 Woodshop Split): OMNI-M6 Sparse Contrastive Difference Tensor ΔZ (|ΔZ| > τ)
    with directional Tier-0 Rust physics telemetry (eliminates small-LLM B-A sign-inversion errors!)."""
    d = case.delta
    # Each entry: (name, val_b_minus_a, unit, |z|, expected_sign_when_B_perturbed, pert_label)
    phys_channels = [
        ("F0", d.df0_pct, "%", abs(d.df0_pct) / 2.5, +1, "pitch_drift_up"),
        ("F2", d.df2_pct, "%", abs(d.df2_pct) / 6.0, +1, "f2_shift_up"),
        ("H1-H2_tilt", d.dh1_h2_db, "dB", abs(d.dh1_h2_db) / 1.8, +1, "spectral_tilt_darker"),
        ("Centroid", d.dcentroid_hz, "Hz", abs(d.dcentroid_hz) / 220.0, -1, "spectral_tilt_darker"),
        ("HNR", d.dhnr_db, "dB", abs(d.dhnr_db) / 4.0, -1, "aspiration_breathiness"),
        ("CombRipple", d.dcomb_rippleness, "", abs(d.dcomb_rippleness) / 0.045, +1, "metallic_comb_ring"),
        ("Notch1100", d.dnotch_1100_db, "dB", abs(d.dnotch_1100_db) / 3.0, -1, "nasal_antiformant_dip"),
    ]
    tau_phys = 0.85
    active_phys = [c for c in phys_channels if c[3] > tau_phys]
    if not active_phys:
        active_phys = sorted(phys_channels, key=lambda c: c[3], reverse=True)[:2]
    else:
        active_phys.sort(key=lambda c: c[3], reverse=True)

    dz_mat, dz_sparsity = omni_gate.compute_dtw_contrastive_delta(
        case.spec_a_matrix, case.spec_b_matrix, sparse_thresh=sparse_thresh
    )
    active_bands: List[str] = []
    n_t = max(1, len(dz_mat))
    for b, (f_lo, f_hi) in enumerate(omni_gate.FREQ_BANDS_HZ):
        nz = [dz_mat[t][b] for t in range(n_t) if abs(dz_mat[t][b]) > 0.0]
        if len(nz) >= max(2, n_t // 4):
            mean_nz = sum(nz) / len(nz)
            louder = "B" if mean_nz > 0 else "A"
            active_bands.append(f"{f_lo}-{f_hi}Hz: Clip {louder} +{abs(mean_nz):.1f}dB")

    lines = [
        f"[OMNI-M6 Sparse ΔZ | pruned={dz_sparsity*100:.0f}% zeros]",
        "Top active directional physics deltas (strongest |z| first):",
    ]
    for name, val, unit, z, exp_sign, pert_hint in active_phys[:3]:
        # Pre-resolve direction in Tier-0 physics probe (Woodshop Split!):
        indicated_clip = "B" if (val * exp_sign > 0) else "A"
        fmt_val = f"{abs(val):.3f}" if name == "CombRipple" else f"{abs(val):.1f}"
        dir_word = "higher" if exp_sign > 0 else "lower"
        lines.append(
            f"  |z|={z:.2f} {name}: Clip {indicated_clip} is {dir_word} by {fmt_val}{unit} (cue -> {pert_hint} on Clip {indicated_clip})"
        )
    if active_bands:
        lines.append("Active ΔZ bands: " + ", ".join(active_bands[:3]))
    lines.append("Select the primary perturbation (highest |z| physics cue) and output JSON only:")
    return "\n".join(lines), dz_sparsity


# ============================================================================
# Robust Response Parser
# ============================================================================

def parse_ab_json(text: str) -> Tuple[str, str]:
    """Extract (perturbed_side, perturbation) from model output."""
    # Try direct JSON block extraction first
    m = re.search(r"\{[^{}]*\}", text, flags=re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            side = str(obj.get("perturbed_side", "")).strip().upper()
            pert = str(obj.get("perturbation", "")).strip().lower()
            if side in ("A", "B") and pert in omni_gate.PERTURBATION_LABELS:
                return side, pert
        except Exception:
            pass

    # Fallback regex matching
    side = ""
    ms = re.search(r'"perturbed_side"\s*:\s*"([ABab])"', text)
    if ms:
        side = ms.group(1).upper()
    else:
        ms2 = re.search(r"\bClip\s+([AB])\b", text)
        if ms2:
            side = ms2.group(1).upper()

    pert = ""
    low = text.lower()
    for lbl in omni_gate.PERTURBATION_LABELS:
        if lbl in low:
            pert = lbl
            break
    return side or "?", pert or "unknown"


# ============================================================================
# GPU Runner & Metrics
# ============================================================================

def summarize_condition(
    name: str,
    records: List[Dict[str, Any]],
    baseline_input_tokens: Optional[float] = None,
) -> Dict[str, Any]:
    n = max(1, len(records))
    side_acc = sum(1 for r in records if r["side_correct"]) / n
    pert_acc = sum(1 for r in records if r["perturbation_correct"]) / n
    joint_acc = sum(1 for r in records if r["both_correct"]) / n
    mean_in = sum(r["input_tokens"] for r in records) / n
    mean_out = sum(r["output_tokens"] for r in records) / n
    mean_tot = mean_in + mean_out
    mean_prefill = sum(r["prefill_s"] for r in records) / n
    mean_decode = sum(r["decode_s"] for r in records) / n
    total_out_toks = sum(r["output_tokens"] for r in records)
    total_dec_s = sum(r["decode_s"] for r in records)
    v_tps = (total_out_toks / total_dec_s) if total_dec_s > 1e-9 else 0.0

    # E[TTCA] = (1 / p_pass) * (E[T_prefill] + E[N_tok] / v_tps)
    if joint_acc > 1e-9 and v_tps > 1e-9:
        e_ttca_s: Optional[float] = (1.0 / joint_acc) * (mean_prefill + mean_out / v_tps)
    else:
        e_ttca_s = None

    token_red_pct = (
        100.0 * (baseline_input_tokens - mean_in) / baseline_input_tokens
        if baseline_input_tokens and baseline_input_tokens > 0
        else 0.0
    )

    return {
        "condition": name,
        "n_pairs": len(records),
        "side_accuracy": round(side_acc, 4),
        "perturbation_accuracy": round(pert_acc, 4),
        "joint_accuracy": round(joint_acc, 4),
        "mean_input_tokens": round(mean_in, 1),
        "input_token_reduction_vs_baseline_pct": round(token_red_pct, 2),
        "mean_output_tokens": round(mean_out, 1),
        "mean_total_tokens": round(mean_tot, 1),
        "mean_prefill_s": round(mean_prefill, 4),
        "mean_decode_s": round(mean_decode, 4),
        "v_tps": round(v_tps, 2),
        "e_ttca_s": round(e_ttca_s, 4) if e_ttca_s is not None else None,
        "records": records,
    }


def run_gpu_experiment(args: argparse.Namespace) -> Dict[str, Any]:
    suite = omni_gate.build_omni_ab_suite(seed=args.seed)

    # Dry-run mode for local verification without loading a 3B model
    if args.dry_run:
        print(f"[DRY-RUN] Built {len(suite)} frozen A/B pairs. Checking prompt lengths & token reduction...")
        lens = {"cond1": [], "cond2": [], "cond3": []}
        sparsities = []
        for case in suite:
            p1 = build_prompt_cond1_baseline(case)
            p2 = build_prompt_cond2_omni_m2(case)
            p3, sp = build_prompt_cond3_omni_m6(case, sparse_thresh=args.sparse_thresh)
            lens["cond1"].append(len(p1.split()))
            lens["cond2"].append(len(p2.split()))
            lens["cond3"].append(len(p3.split()))
            sparsities.append(sp)
        m1 = sum(lens["cond1"]) / len(suite)
        m2 = sum(lens["cond2"]) / len(suite)
        m3 = sum(lens["cond3"]) / len(suite)
        red3 = 100.0 * (m1 - m3) / m1
        print(
            f"  Approx word counts: Cond1(Baseline)={m1:.1f} | Cond2(OMNI-M2)={m2:.1f} | "
            f"Cond3(OMNI-M6)={m3:.1f} (reduction={red3:.1f}%, mean_ΔZ_sparsity={sum(sparsities)/len(sparsities):.1%})"
        )
        return {
            "mode": "dry_run",
            "n_pairs": len(suite),
            "approx_words": {"cond1": m1, "cond2": m2, "cond3": m3},
            "cond3_reduction_pct": round(red3, 2),
        }

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    dtype_map = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
    torch_dtype = dtype_map[args.dtype] if device != "cpu" else torch.float32

    print(f"Loading model {args.model} on {device} ({torch_dtype})...")
    t_load = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch_dtype,
        device_map="auto" if device == "cuda" else None,
        trust_remote_code=True,
    )
    if device != "cuda":
        model = model.to(device)
    model.eval()
    load_s = time.perf_counter() - t_load
    print(f"Loaded {args.model} in {load_s:.2f}s.")

    def eval_prompt(prompt_text: str) -> Tuple[str, int, int, float, float]:
        messages = [
            {"role": "system", "content": SYSTEM_INSTRUCTION},
            {"role": "user", "content": prompt_text},
        ]
        rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(rendered, return_tensors="pt").to(model.device)
        in_toks = int(inputs["input_ids"].shape[1])

        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            # Measure exact prefill latency via a single forward pass with KV cache
            out_prefill = model(**inputs, use_cache=True)
            if device == "cuda":
                torch.cuda.synchronize()
            prefill_s = time.perf_counter() - t0

            # Greedy decode from the cached prefill state
            t1 = time.perf_counter()
            gen_ids = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
            if device == "cuda":
                torch.cuda.synchronize()
            total_gen_s = time.perf_counter() - t1

        # Separate decode time from generate's internal prefill
        decode_s = max(1e-4, total_gen_s - prefill_s)
        new_ids = gen_ids[0, in_toks:]
        out_toks = int(new_ids.shape[0])
        text = tokenizer.decode(new_ids, skip_special_tokens=True).strip()
        del out_prefill
        return text, in_toks, out_toks, prefill_s, decode_s

    conditions = [
        ("cond1_baseline_seq_ab", lambda c: (build_prompt_cond1_baseline(c), 0.0)),
        ("cond2_omni_m2_handbook_diff", lambda c: (build_prompt_cond2_omni_m2(c), 0.0)),
        ("cond3_omni_m6_sparse_dz", lambda c: build_prompt_cond3_omni_m6(c, sparse_thresh=args.sparse_thresh)),
    ]

    all_summaries: Dict[str, Any] = {}
    baseline_in_toks: Optional[float] = None

    for cond_name, builder in conditions:
        print(f"\n=== Running {cond_name} ({len(suite)} pairs) ===")
        recs: List[Dict[str, Any]] = []
        for case in suite:
            prompt_text, dz_sp = builder(case)
            resp, in_toks, out_toks, prefill_s, decode_s = eval_prompt(prompt_text)
            pred_side, pred_pert = parse_ab_json(resp)
            sc = omni_gate.score_prediction(case, pred_side, pred_pert)
            sc.update(
                {
                    "input_tokens": in_toks,
                    "output_tokens": out_toks,
                    "prefill_s": round(prefill_s, 4),
                    "decode_s": round(decode_s, 4),
                    "dz_sparsity": round(dz_sp, 4),
                    "raw_response": resp,
                }
            )
            recs.append(sc)
            tag = "PASS" if sc["both_correct"] else "FAIL"
            print(
                f"  [{tag}] {case.pair_id:<34s} gt=({case.perturbed_side},{case.perturbation:<22s}) "
                f"pred=({pred_side},{pred_pert:<22s}) in={in_toks:4d} out={out_toks:3d} "
                f"pre={prefill_s*1000:5.1f}ms dec={decode_s*1000:6.1f}ms"
            )

        summary = summarize_condition(cond_name, recs, baseline_input_tokens=baseline_in_toks)
        if baseline_in_toks is None:
            baseline_in_toks = summary["mean_input_tokens"]
        all_summaries[cond_name] = summary
        print(
            f"  >> {cond_name}: side={summary['side_accuracy']*100:.1f}% | "
            f"pert={summary['perturbation_accuracy']*100:.1f}% | "
            f"joint={summary['joint_accuracy']*100:.1f}% | "
            f"in_toks={summary['mean_input_tokens']:.1f} ({summary['input_token_reduction_vs_baseline_pct']:+.1f}%) | "
            f"E[TTCA]={summary['e_ttca_s']}s"
        )

    c1 = all_summaries["cond1_baseline_seq_ab"]
    c2 = all_summaries["cond2_omni_m2_handbook_diff"]
    c3 = all_summaries["cond3_omni_m6_sparse_dz"]

    gate_check = {
        "omni_m2_lift_pp": round((c2["joint_accuracy"] - c1["joint_accuracy"]) * 100.0, 2),
        "omni_m6_lift_pp": round((c3["joint_accuracy"] - c1["joint_accuracy"]) * 100.0, 2),
        "omni_m6_token_reduction_pct": c3["input_token_reduction_vs_baseline_pct"],
        "omni_m6_token_gate_passed": c3["input_token_reduction_vs_baseline_pct"] >= 35.0,
        "omni_m6_keep_gate": (
            c3["input_token_reduction_vs_baseline_pct"] >= 35.0
            and c3["joint_accuracy"] >= c1["joint_accuracy"] + 0.15
        ),
    }

    payload = {
        "experiment": "omni_m2_m6_tri_modal_ab",
        "model": args.model,
        "device": device,
        "dtype": str(torch_dtype),
        "n_pairs": len(suite),
        "sparse_thresh": args.sparse_thresh,
        "gate_check": gate_check,
        "conditions": all_summaries,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved results to {out_path}")
    print("Gate Check:", json.dumps(gate_check, indent=2))
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="OMNI-M2 / OMNI-M6 Tri-Modal Blind A/B Experiment")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-Coder-3B-Instruct")
    parser.add_argument("--dtype", type=str, choices=["bf16", "fp16", "fp32"], default="bf16")
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--sparse-thresh", type=float, default=1.5)
    parser.add_argument("--seed", type=int, default=20261213)
    parser.add_argument("--out", type=str, default="/tmp/omni_m2_m6_results.json")
    parser.add_argument("--dry-run", action="store_true", help="Verify prompts & token reduction without loading LLM")
    args = parser.parse_args()
    run_gpu_experiment(args)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""N1-02 SomaGauge -- CPU-only same-state noise envelope, null calibration and power.

What this does
--------------
Reads ONLY already-existing local JSON artifacts:
  * the five pre-loss v4.12 evaluations of the same 5.479 MB state
    (aggregate stage1_breakdown / total_breakdown, 44 arms, NO per-task arrays);
  * .soma/tier1/failure_sets_v412_v415_v416.json (arm sizes; wave350/351/352
    per-task headroom arrays -- a DIFFERENT protocol, used descriptively only);
  * .soma/tier1/roster_v2.json (roster sizes / arm counts only);
  * v412_score_distribution_summary.json (cross-check of the five-run mean/sd).

It computes:
  1. the observed five-run envelope and per-arm count variance;
  2. skill-block sign-flip / bootstrap null calibrations of total differences
     (does cluster resampling reproduce sd=2.68?);
  3. null false-positive probabilities for historical thresholds
     ("total >= 423", "total >= 427", "Stage-1 >= 354", "candidate >= champion");
  4. a power / minimum-detectable-effect table for roster sizes 448/120/85/35
     under three explicitly named noise models;
  5. a pre-registered-gate recommendation and its limitations.

No GPU, no network, no file writes except the results JSON.
Standard library only (works with `python3`); deterministic given the seeds.

Run from the repo root:
    /opt/homebrew/bin/python3.13 soma-next/moonshot/experiment_n1_02_soma_gauge.py
or  python3 soma-next/moonshot/experiment_n1_02_soma_gauge.py
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import statistics
import sys
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MOON = ROOT / "soma-next" / "moonshot"
OUT_PATH = MOON / "n1_02_soma_gauge_results.json"
SCRIPT_PATH = Path(__file__).resolve()

# --- reproducibility parameters (fixed; recorded in the output) ---------------
SEED = 20261220
N_PERM = 20000  # >= 10k resamples per null distribution (card asks 10k)

RUN_FILES = [
    "soma-next/moonshot/wave338_v412_ternary_results.json",
    "soma-next/moonshot/wave338_v412_ternary_results_postpatch.json",
    "soma-next/moonshot/wave338_v412_corrected_results.json",
    "soma-next/moonshot/wave338_v412_seeded_results_run1.json",
    "soma-next/moonshot/wave338_v412_seeded_results_run2.json",
]
RUN_LABELS = [
    "original Wave338 (pre-patch verifier)",
    "post-patch verifier",
    "corrected benchmark (T1-03 errata: bit CRC 0x97, graph max_t=420)",
    "top-level seeded run1",
    "top-level seeded run2",
]
HEADROOM_FILES = [
    "soma-next/moonshot/wave350_headroom_results.json",
    "soma-next/moonshot/wave351_headroom_replication_results.json",
    "soma-next/moonshot/wave352_headroom_48_results.json",
]
OTHER_INPUTS = [
    ".soma/tier1/failure_sets_v412_v415_v416.json",
    ".soma/tier1/roster_v2.json",
    "soma-next/moonshot/v412_score_distribution_summary.json",
]
ALL_INPUTS = RUN_FILES + HEADROOM_FILES + OTHER_INPUTS

ROSTER_SIZES = [448, 120, 85, 35]  # 120 = canary35 + frontier85 (disjoint)

Z95 = statistics.NormalDist().inv_cdf(0.95)  # 1.6448536...
Z80 = statistics.NormalDist().inv_cdf(0.80)  # 0.8416212...


# ----------------------------------------------------------------------------
# small helpers (stdlib only)
# ----------------------------------------------------------------------------
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load(rel: str) -> dict:
    with open(ROOT / rel, "r", encoding="utf-8") as f:
        return json.load(f)


def mean(xs) -> float:
    return sum(xs) / len(xs)


def sd(xs) -> float:
    """Sample standard deviation (ddof=1), matching the 2.683 figure."""
    return statistics.stdev(xs)


def nsig(x: float, n: int = 6):
    """Round helper for JSON readability; keep full float where it matters."""
    return round(float(x), n)


def norm_sf(z: float) -> float:
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def norm_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def binom_sf(n: int, p: float, k: int) -> float:
    """Exact P(Binomial(n,p) >= k). n is small enough for direct summation."""
    if k <= 0:
        return 1.0
    if k > n:
        return 0.0
    # sum from k to n; recompute each pmf directly (stable for these n)
    total = 0.0
    for i in range(k, n + 1):
        total += math.comb(n, i) * (p ** i) * ((1.0 - p) ** (n - i))
    return total


def quantile(sorted_vals, q: float) -> float:
    """Nearest-rank style quantile of an already-sorted list."""
    if not sorted_vals:
        return float("nan")
    pos = min(len(sorted_vals) - 1, max(0, int(math.ceil(q * len(sorted_vals))) - 1))
    return sorted_vals[pos]


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------
def main() -> None:
    rng_flip = random.Random(SEED + 1)
    rng_boot = random.Random(SEED + 2)
    rng_arm = random.Random(SEED + 3)
    rng_mc = random.Random(SEED + 4)

    runs = [load(f) for f in RUN_FILES]
    fs = load(".soma/tier1/failure_sets_v412_v415_v416.json")
    roster = load(".soma/tier1/roster_v2.json")
    heads = [load(f) for f in HEADROOM_FILES]
    summary = load("soma-next/moonshot/v412_score_distribution_summary.json")

    inputs_manifest = [
        {"path": rel, "sha256": sha256_file(ROOT / rel)} for rel in ALL_INPUTS
    ]

    # ------------------------------------------------------------------
    # 0. Data audit: what actually exists
    # ------------------------------------------------------------------
    arm_layout = fs["arm_layout"]
    arms = [b["arm"] for b in arm_layout]
    N = [int(b["size"]) for b in arm_layout]
    assert len(arms) == 44 and sum(N) == 448
    # layout ranges cover 0..447 contiguously
    assert arm_layout[0]["start"] == 0 and arm_layout[-1]["end"] == 448
    for a, b in zip(arm_layout, arm_layout[1:]):
        assert a["end"] == b["start"]

    # per-run validity: breakdown sums must equal the scalar totals, arm keys equal
    for r in runs:
        assert len(r["stage1_breakdown"]) == 44 == len(r["total_breakdown"])
        assert set(r["stage1_breakdown"]) == set(arms) == set(r["total_breakdown"])
        assert sum(r["stage1_breakdown"].values()) == r["stage1_1p5b_ok"]
        assert sum(r["total_breakdown"].values()) == r["cascade_total"]
        assert r["stage1_1p5b_ok"] + r["stage2_3b_rescued"] == r["cascade_total"]
        assert r["n_total"] == 448
        assert r["bundle_mb"] == 5.479

    S1 = [[int(r["stage1_breakdown"][a]) for a in arms] for r in runs]
    TT = [[int(r["total_breakdown"][a]) for a in arms] for r in runs]
    S2 = [[TT[r][k] - S1[r][k] for k in range(44)] for r in range(5)]

    s1_tot = [int(r["stage1_1p5b_ok"]) for r in runs]
    s2_tot = [int(r["stage2_3b_rescued"]) for r in runs]
    tot_tot = [int(r["cascade_total"]) for r in runs]
    assert s1_tot == [sum(x) for x in S1]
    assert tot_tot == [sum(x) for x in TT]
    assert tot_tot == [a + b for a, b in zip(s1_tot, s2_tot)]

    # cross-check against the human-written distribution summary
    assert summary["total_mean"] == 424.8
    assert abs(summary["total_sd_sample"] - sd(tot_tot)) < 1e-9
    assert abs(summary["stage1_sd_sample"] - sd(s1_tot)) < 1e-9

    data_audit = {
        "five_run_files": RUN_FILES,
        "five_run_labels": RUN_LABELS,
        "per_task_ids_for_five_runs": False,
        "per_task_ids_note": (
            "The five standard-protocol result JSONs contain only aggregate "
            "stage1_breakdown/total_breakdown (44 arms); no per-task arrays."
        ),
        "bundle_mb": 5.479,
        "bundle_sha256_recorded_in_five_runs": None,
        "bundle_sha_note": (
            "Five-run JSONs record sha256_verified=true and bundle_mb=5.479, "
            "not a bundle sha256; 'same state' is per V412_SCORE_UNCERTAINTY.md."
        ),
        "n_arms": 44,
        "n_tasks": 448,
        "arm_size_sum": sum(N),
        "arm_sizes": {a: n for a, n in zip(arms, N)},
        "arm_layout_from": ".soma/tier1/failure_sets_v412_v415_v416.json arm_layout",
        "roster_v2": {
            "file_sha256": sha256_file(ROOT / ".soma/tier1/roster_v2.json"),
            "embedded_roster_sha256": roster.get("roster_sha256"),
            "counts": {
                k: len(v)
                for k, v in roster["sets"].items()
                if isinstance(v, list)
            },
            "canary35_x_frontier85": len(
                set(roster["sets"]["canary35"]) & set(roster["sets"]["frontier85"])
            ),
        },
        "headroom_arrays_are_not_five_run_replicates": True,
        "headroom_arrays_note": (
            "wave350/351/352 per-task arrays come from the headroom/extra-sampling "
            "protocol. Their own baseline counts are stage1 347/358/363 and total "
            "384/397/389 (not 421-427), and waves add samples (one-directional "
            "recoveries, never new failures). Used only descriptively."
        ),
        "other_v412_variants_excluded": {
            "files": [
                "wave338_v412_deterministic_results_run1.json (bundle_mb 5.489, total 426)",
                "wave338_v412_percall_results_run1.json (bundle_mb 5.489, total 425)",
                "wave338_v412_percall_results_run2.json (bundle_mb 5.489, total 428)",
                "wave338_v412_reconstructed_corrected_results.json (bundle_sha256 edff888c..., total 416)",
            ],
            "reason": (
                "Not one of the five pre-loss 5.479 MB baseline evaluations: the "
                "deterministic/per-call runs report bundle_mb 5.489 and the "
                "reconstructed-bundle run scores a different bundle sha256."
            ),
        },
        "recorded_verdicts": {
            "per_run": [
                {
                    "file": RUN_FILES[i],
                    "stage1": s1_tot[i],
                    "stage2": s2_tot[i],
                    "total": tot_tot[i],
                    "recorded_verdict": runs[i].get("verdict"),
                    "elapsed_s": runs[i].get("elapsed_s"),
                }
                for i in range(5)
            ],
            "counts": {
                v: sum(1 for r in runs if r.get("verdict") == v)
                for v in sorted({r.get("verdict") for r in runs})
            },
            "note": (
                "Same state: original 427=KEEP, seeded run2 427=KILL; "
                "recorded verdict is therefore not a function of the total alone."
            ),
        },
    }

    # ------------------------------------------------------------------
    # 1. Observed five-run envelope
    # ------------------------------------------------------------------
    total_var = sd(tot_tot) ** 2
    s1_var = sd(s1_tot) ** 2
    # 95% chi-square CI for a normal sd with df=4 (critical values hard-coded:
    # chi2_{0.975,4}=11.1432868, chi2_{0.025,4}=0.4844186)
    sd_ci = [
        math.sqrt(4 * total_var / 11.1432868),
        math.sqrt(4 * total_var / 0.4844186),
    ]
    loo_sd = [sd(tot_tot[:i] + tot_tot[i + 1 :]) for i in range(5)]
    corr_12 = statistics.correlation(s1_tot, s2_tot)
    corr_1t = statistics.correlation(s1_tot, tot_tot)

    observed = {
        "runs": [
            {
                "file": RUN_FILES[i],
                "label": RUN_LABELS[i],
                "stage1": s1_tot[i],
                "stage2": s2_tot[i],
                "total": tot_tot[i],
                "verdict_recorded": runs[i].get("verdict"),
            }
            for i in range(5)
        ],
        "total": {
            "values": tot_tot,
            "mean": nsig(mean(tot_tot)),
            "sd_sample": nsig(sd(tot_tot)),
            "min": min(tot_tot),
            "max": max(tot_tot),
            "range": max(tot_tot) - min(tot_tot),
            "var_sample": nsig(total_var),
            "sd_95ci_chi2": [nsig(sd_ci[0], 3), nsig(sd_ci[1], 3)],
            "leave_one_out_sd": [nsig(x, 3) for x in loo_sd],
        },
        "stage1": {
            "values": s1_tot,
            "mean": nsig(mean(s1_tot)),
            "sd_sample": nsig(sd(s1_tot)),
            "min": min(s1_tot),
            "max": max(s1_tot),
            "var_sample": nsig(s1_var),
        },
        "stage2": {
            "values": s2_tot,
            "mean": nsig(mean(s2_tot)),
            "sd_sample": nsig(sd(s2_tot)),
            "min": min(s2_tot),
            "max": max(s2_tot),
        },
        "corr_stage1_stage2": nsig(corr_12),
        "corr_stage1_total": nsig(corr_1t),
        "pooled_pass_rate_total": nsig(mean(tot_tot) / 448, 8),
        "pooled_pass_rate_stage1": nsig(mean(s1_tot) / 448, 8),
    }

    # ------------------------------------------------------------------
    # 1b. Per-arm (skill-block) variance
    # ------------------------------------------------------------------
    per_arm = []
    arm_sd_tot = []
    arm_sd_s1 = []
    for k, a in enumerate(arms):
        tv = [TT[r][k] for r in range(5)]
        sv = [S1[r][k] for r in range(5)]
        st = sd(tv)
        ss = sd(sv)
        arm_sd_tot.append(st)
        arm_sd_s1.append(ss)
        per_arm.append(
            {
                "arm": a,
                "n": N[k],
                "stage1": sv,
                "stage2": [S2[r][k] for r in range(5)],
                "total": tv,
                "sd_total": nsig(st, 4),
                "sd_stage1": nsig(ss, 4),
                "changed_total": max(tv) != min(tv),
                "changed_stage1": max(sv) != min(sv),
            }
        )

    sum_arm_var_tot = sum(x * x for x in arm_sd_tot)
    sum_arm_var_s1 = sum(x * x for x in arm_sd_s1)
    # sum of the sampling-binomial variances at the per-arm mean rates
    binom_var_arms = 0.0
    for k in range(44):
        p = mean([TT[r][k] for r in range(5)]) / N[k]
        binom_var_arms += N[k] * p * (1.0 - p)

    arm_level = {
        "arms_changed_total": sum(1 for x in per_arm if x["changed_total"]),
        "arms_changed_stage1": sum(1 for x in per_arm if x["changed_stage1"]),
        "n_arms": 44,
        "sum_per_arm_var_total": nsig(sum_arm_var_tot, 4),
        "sqrt_sum_per_arm_var_total": nsig(math.sqrt(sum_arm_var_tot), 4),
        "observed_total_var": nsig(total_var, 4),
        "sum_per_arm_var_minus_total_var": nsig(sum_arm_var_tot - total_var, 4),
        "sum_per_arm_var_stage1": nsig(sum_arm_var_s1, 4),
        "observed_stage1_var": nsig(s1_var, 4),
        "sum_per_arm_binomial_var_total": nsig(binom_var_arms, 4),
        "per_arm_sd_total_max": nsig(max(arm_sd_tot), 4),
        "per_arm_sd_total_mean": nsig(mean(arm_sd_tot), 4),
        "per_arm": per_arm,
    }

    # ------------------------------------------------------------------
    # 1c. Headroom per-task arrays (descriptive only, NOT same-state null)
    # ------------------------------------------------------------------
    arm_of = {}
    for b in arm_layout:
        for t in range(b["start"], b["end"]):
            arm_of[t] = b["arm"]
    head_summary = []
    for i, w in enumerate(heads):
        wnum = ["350", "351", "352"][i]
        ex = fs["exact_per_task_ids"]
        fb = set(ex[f"wave{wnum}_stage1_fail_ids_before"])
        fa = set(ex[f"wave{wnum}_stage1_fail_ids_after"])
        rec = fb - fa
        new = fa - fb
        fib = set(ex[f"wave{wnum}_final_fail_ids_before_extra3b"])
        fia = set(ex[f"wave{wnum}_final_fail_ids_after_extra3b"])
        # per-arm recovery counts among stage-1 failures
        from collections import defaultdict

        by = defaultdict(lambda: [0, 0])
        for t in fb:
            by[arm_of[t]][0] += 1
        for t in rec:
            by[arm_of[t]][1] += 1
        rates = [v[1] / v[0] for v in by.values() if v[0] > 0]
        p = len(rec) / len(fb) if fb else 0.0
        chi2 = sum(
            (v[1] - v[0] * p) ** 2 / (v[0] * p * (1 - p))
            for v in by.values()
            if v[0] > 0 and 0 < p < 1
        )
        head_summary.append(
            {
                "wave": wnum,
                "stage1_fail_before": len(fb),
                "stage1_fail_after": len(fa),
                "stage1_recovered": len(rec),
                "stage1_new_fail": len(new),
                "final_fail_before": len(fib),
                "final_fail_after": len(fia),
                "final_recovered": len(fib - fia),
                "final_new_fail": len(fia - fib),
                "arms_with_stage1_fails": sum(1 for v in by.values() if v[0] > 0),
                "arms_with_stage1_recovery": sum(1 for v in by.values() if v[1] > 0),
                "per_arm_recovery_rate_mean": nsig(mean(rates), 4),
                "per_arm_recovery_rate_sd": nsig(sd(rates), 4),
                "recovery_overdispersion_chi2_df": [nsig(chi2, 2), len(rates) - 1],
                "recorded_baseline_stage1": w.get("baseline_stage1"),
                "recorded_baseline_total": w.get("baseline_total"),
                "stage1_after_extra": w.get("stage1_after_extra"),
                "total_after_extra": w.get("total_after_extra"),
                "canary35_fails_in_before_set": len(
                    fb & set(roster["sets"]["canary35"])
                ),
                "frontier85_fails_in_before_set": len(
                    fb & set(roster["sets"]["frontier85"])
                ),
            }
        )

    headroom = {
        "note": (
            "per-task arrays exist only for the wave350/351/352 headroom replays, "
            "which add extra samples; their baselines differ from the five-run "
            "standard protocol. Descriptive only; NOT a same-state null."
        ),
        "waves": head_summary,
        "roster_baseline_from_headroom": {
            "canary35_pass_rate": "35/35 in all three headroom baselines (ceiling)",
            "frontier85_pass_rate": "68/85, 69/85, 69/85 (~0.80-0.81)",
            "all448_pass_rate": "428/448, 429/448, 429/448 (~0.955-0.958)",
        },
    }

    # ------------------------------------------------------------------
    # 2. Null calibration: skill-block permutation / bootstrap
    # ------------------------------------------------------------------
    def block_null(X):
        """Return dict describing arm-block null distributions for matrix X (5x44)."""
        pair_d = []
        obs_pair = []
        flip_sds = []
        boot_sds = []
        flip_samples = []
        for i, j in combinations(range(5), 2):
            d = [X[i][k] - X[j][k] for k in range(44)]
            D = sum(d)
            pair_d.append(D)
            obs_pair.append(D)
            # sign-flip permutation: each arm's delta gets an independent sign
            flips = []
            for _ in range(N_PERM):
                s = 0
                for k in range(44):
                    s += d[k] if rng_flip.getrandbits(1) else -d[k]
                flips.append(s)
            flip_sds.append(sd(flips))
            flip_samples.extend(flips)
            # centred arm bootstrap: resample the 44 deltas with replacement
            dc = [x - D / 44.0 for x in d]
            boots = []
            for _ in range(N_PERM):
                s = 0
                for _k in range(44):
                    s += dc[rng_boot.randrange(44)]
                boots.append(s)
            boot_sds.append(sd(boots))
        flip_samples.sort()
        out = {
            "observed_pair_diffs": obs_pair,
            "observed_pair_diff_sd": nsig(sd(obs_pair), 4),
            "signflip_pair_sd_mean": nsig(mean(flip_sds), 4),
            "signflip_pair_sd_min_max": [nsig(min(flip_sds), 3), nsig(max(flip_sds), 3)],
            "signflip_null_sd_pooled": nsig(sd(flip_samples), 4),
            "signflip_qtl": {
                "q025": nsig(quantile(flip_samples, 0.025), 2),
                "q05": nsig(quantile(flip_samples, 0.05), 2),
                "q50": nsig(quantile(flip_samples, 0.50), 2),
                "q95": nsig(quantile(flip_samples, 0.95), 2),
                "q975": nsig(quantile(flip_samples, 0.975), 2),
            },
            "bootstrap_pair_sd_mean": nsig(mean(boot_sds), 4),
            "bootstrap_null_sd_pooled": nsig(
                math.sqrt(sum(x * x for x in boot_sds) / len(boot_sds)), 4
            ),
            "bootstrap_pair_sd_min_max": [nsig(min(boot_sds), 3), nsig(max(boot_sds), 3)],
        }
        return out

    total_null = block_null(TT)
    stage1_null = block_null(S1)
    # 95% null threshold for integer D from the sign-flip sample: smallest t with
    # P(D>=t) <= 0.05 (stored pooled quantile re-derived from pair-level draws is
    # not retained; use the normal quantile of the pooled sd for the integer cut)
    total_null["signflip_implied_single_run_sd"] = nsig(
        total_null["signflip_null_sd_pooled"] / math.sqrt(2), 4
    )
    stage1_null["signflip_implied_single_run_sd"] = nsig(
        stage1_null["signflip_null_sd_pooled"] / math.sqrt(2), 4
    )

    # naive "resample 44 skill blocks" of the per-arm counts themselves
    def arm_rate_bootstrap(X, rng):
        c = X[0]
        vals = []
        for _ in range(N_PERM):
            idx = [rng.randrange(44) for _ in range(44)]
            vals.append(448.0 * sum(c[k] for k in idx) / sum(N[k] for k in idx))
        return nsig(sd(vals), 4), nsig(mean(vals), 3)

    arm_boot_tot_sd, arm_boot_tot_mean = arm_rate_bootstrap(TT, rng_arm)
    arm_boot_s1_sd, arm_boot_s1_mean = arm_rate_bootstrap(S1, rng_arm)

    p_tot = mean(tot_tot) / 448.0
    p_s1 = mean(s1_tot) / 448.0
    binom_sd_tot = math.sqrt(448.0 * p_tot * (1.0 - p_tot))
    binom_sd_s1 = math.sqrt(448.0 * p_s1 * (1.0 - p_s1))
    obs_sd_tot = sd(tot_tot)
    obs_sd_s1 = sd(s1_tot)

    # t85 = one-sided 5% normal critical value; "implied single-run sd" from a
    # difference sd is diff_sd / sqrt(2).
    flip_sd_tot_single = total_null["signflip_null_sd_pooled"] / math.sqrt(2)
    flip_sd_s1_single = stage1_null["signflip_null_sd_pooled"] / math.sqrt(2)
    boot_sd_tot_single = total_null["bootstrap_null_sd_pooled"] / math.sqrt(2)
    boot_sd_s1_single = stage1_null["bootstrap_null_sd_pooled"] / math.sqrt(2)
    boot_sd_tot_single_meanpair = total_null["bootstrap_pair_sd_mean"] / math.sqrt(2)
    boot_sd_s1_single_meanpair = stage1_null["bootstrap_pair_sd_mean"] / math.sqrt(2)

    calibration = {
        "seed_for_permutations": SEED,
        "replicates_per_pair": N_PERM,
        "pairs": 10,
        "observed_single_run_sd_total": nsig(obs_sd_tot),
        "observed_single_run_sd_stage1": nsig(obs_sd_s1),
        "observed_diff_sd_total_sqrt2": nsig(math.sqrt(2) * obs_sd_tot),
        "observed_diff_sd_stage1_sqrt2": nsig(math.sqrt(2) * obs_sd_s1),
        "models_total": [
            {
                "name": "observed_five_runs",
                "description": "sample sd of the five pre-loss totals",
                "implied_single_run_sd": nsig(obs_sd_tot),
                "diff_sd": nsig(math.sqrt(2) * obs_sd_tot),
                "reproduces_2.683_within_0.3": True,
            },
            {
                "name": "iid_binomial_tasks",
                "description": "X ~ Binomial(448, 424.8/448); independent tasks",
                "p": nsig(p_tot, 8),
                "implied_single_run_sd": nsig(binom_sd_tot),
                "diff_sd": nsig(math.sqrt(2) * binom_sd_tot),
                "reproduces_2.683_within_0.3": abs(binom_sd_tot - obs_sd_tot) <= 0.3,
            },
            {
                "name": "skill_block_signflip_44_arms",
                "description": (
                    "44 skill-block deltas; for each of the 10 run pairs, "
                    "independently sign-flip each arm's delta and sum"
                ),
                "diff_sd": total_null["signflip_null_sd_pooled"],
                "implied_single_run_sd": nsig(flip_sd_tot_single),
                "reproduces_2.683_within_0.3": abs(flip_sd_tot_single - obs_sd_tot) <= 0.3,
            },
            {
                "name": "skill_block_bootstrap_44_arms",
                "description": (
                    "centred arm-level deltas resampled with replacement "
                    "(44 draws), summed; null mean 0"
                ),
                "diff_sd": total_null["bootstrap_null_sd_pooled"],
                "implied_single_run_sd": nsig(boot_sd_tot_single),
                "implied_single_run_sd_pooled": nsig(boot_sd_tot_single),
                "implied_single_run_sd_mean_of_pair_sds": nsig(
                    boot_sd_tot_single_meanpair
                ),
                "reproduces_2.683_within_0.3": abs(boot_sd_tot_single - obs_sd_tot) <= 0.3,
            },
            {
                "name": "arm_rate_bootstrap_44_arms_rescaled",
                "description": (
                    "resample the 44 arm rates with replacement from run 0, "
                    "rescale to 448 (between-skill composition bootstrap)"
                ),
                "sd_of_rescaled_total": arm_boot_tot_sd,
                "mean_rescaled_total": arm_boot_tot_mean,
                "is_same_state_null": False,
                "note": (
                    "Not a same-state noise model: it treats the 44 skills as a "
                    "random sample and captures between-skill difficulty, not "
                    "run-to-run variation."
                ),
            },
            {
                "name": "sum_of_per_arm_observed_variances",
                "description": "sqrt(sum_a Var_run(count_a)) if arms were independent",
                "implied_single_run_sd": nsig(math.sqrt(sum_arm_var_tot), 4),
                "diff_sd": nsig(math.sqrt(2 * sum_arm_var_tot), 4),
                "note": (
                    "equals about the block sign-flip answer; observed total var "
                    "7.20 is smaller than sum of arm vars 9.10 (cross-arm "
                    "covariance sum -1.90), i.e. arm counts are weakly negatively "
                    "correlated across runs."
                ),
            },
        ],
        "models_stage1": [
            {
                "name": "observed_five_runs",
                "implied_single_run_sd": nsig(obs_sd_s1),
                "diff_sd": nsig(math.sqrt(2) * obs_sd_s1),
            },
            {
                "name": "iid_binomial_tasks",
                "p": nsig(p_s1, 8),
                "implied_single_run_sd": nsig(binom_sd_s1),
                "diff_sd": nsig(math.sqrt(2) * binom_sd_s1),
            },
            {
                "name": "skill_block_signflip_44_arms",
                "diff_sd": stage1_null["signflip_null_sd_pooled"],
                "implied_single_run_sd": nsig(flip_sd_s1_single),
            },
            {
                "name": "skill_block_bootstrap_44_arms",
                "diff_sd": stage1_null["bootstrap_null_sd_pooled"],
                "implied_single_run_sd": nsig(boot_sd_s1_single),
                "implied_single_run_sd_mean_of_pair_sds": nsig(
                    boot_sd_s1_single_meanpair
                ),
            },
            {
                "name": "arm_rate_bootstrap_44_arms_rescaled",
                "sd_of_rescaled_total": arm_boot_s1_sd,
                "mean_rescaled_total": arm_boot_s1_mean,
                "is_same_state_null": False,
            },
        ],
        "block_null_total": total_null,
        "block_null_stage1": stage1_null,
        "reproduction_answer": {
            "observed_sd": nsig(obs_sd_tot),
            "block_signflip_sd": nsig(flip_sd_tot_single),
            "block_bootstrap_sd": nsig(boot_sd_tot_single),
            "block_bootstrap_sd_mean_of_pair_sds": nsig(boot_sd_tot_single_meanpair),
            "difference_from_observed": [
                nsig(flip_sd_tot_single - obs_sd_tot, 3),
                nsig(boot_sd_tot_single - obs_sd_tot, 3),
            ],
            "within_pm_0.3": "borderline",
            "verdict": (
                "Borderline. Resampling the 44 skill blocks gives implied "
                "single-run sd 2.95-3.02 depending on the variant (2.95 mean "
                "of per-pair bootstrap sds; 2.99 pooled bootstrap; 3.02 pooled "
                "sign-flip). That is 0.27-0.33 above the observed 2.683: inside "
                "the +-0.3 target for the bootstrap point estimate, marginally "
                "outside for the pooled sign-flip. It is NOT a robust "
                "reproduction. iid binomial gives 4.69 (75% high); the naive "
                "between-skill bootstrap gives 4.9 but is not a same-state null."
            ),
        },
    }

    # ------------------------------------------------------------------
    # 3. Null false-positive probabilities for thresholds
    # ------------------------------------------------------------------
    def fpr_row(total_or_s1: str, t: int) -> dict:
        if total_or_s1 == "total":
            vals, mu, s, p, n = tot_tot, mean(tot_tot), sd(tot_tot), p_tot, 448
        else:
            vals, mu, s, p, n = s1_tot, mean(s1_tot), sd(s1_tot), p_s1, 448
        emp = sum(1 for v in vals if v >= t)
        return {
            "threshold": t,
            "empirical_count_of_5": emp,
            "empirical_fraction": nsig(emp / 5.0, 3),
            "gaussian_calibrated_to_observed": nsig(norm_sf((t - mu) / s), 4),
            "iid_binomial_448": nsig(binom_sf(n, p, t), 4),
        }

    fpr_total = [fpr_row("total", t) for t in [423, 424, 426, 427, 428, 430]]
    fpr_stage1 = [fpr_row("stage1", t) for t in [353, 354, 355]]

    # historical joint gate: stage1 >= 354 AND total >= 423
    joint_emp = sum(1 for a, b in zip(s1_tot, tot_tot) if a >= 354 and b >= 423)
    # bivariate normal MC with observed correlation (fixed seed, 50k draws)
    rho = statistics.correlation(s1_tot, tot_tot)
    z1 = [rng_mc.gauss(0, 1) for _ in range(50000)]
    z2 = [rng_mc.gauss(0, 1) for _ in range(50000)]
    mc_joint = 0
    for a, b in zip(z1, z2):
        x = rho * a + math.sqrt(1 - rho * rho) * b
        s1v = mean(s1_tot) + sd(s1_tot) * a
        tv = mean(tot_tot) + sd(tot_tot) * x
        if s1v >= 354 and tv >= 423:
            mc_joint += 1

    # null distribution of a candidate-minus-champion total difference D
    # (champion measured by a same-state run; pairs are exchangeable under H0)
    obs_pair_sorted = sorted(total_null["observed_pair_diffs"])
    diff_rows = []
    for d in [0, 1, 2, 3, 7, 8]:
        diff_rows.append(
            {
                "D_at_least": d,
                "empirical_pair_fraction": nsig(
                    sum(1 for x in total_null["observed_pair_diffs"] if x >= d) / 10.0,
                    2,
                ),
                "gaussian_obs_sd_diff": nsig(
                    norm_sf(d / (math.sqrt(2) * obs_sd_tot)), 4
                ),
                "block_signflip_null": nsig(
                    norm_sf(d / total_null["signflip_null_sd_pooled"]), 4
                ),
                "iid_binomial_null": nsig(
                    norm_sf(d / (math.sqrt(2) * binom_sd_tot)), 4
                ),
            }
        )

    false_positive = {
        "note": (
            "Gaussian columns use N(mean, sample sd) with no continuity correction; "
            "empirical fractions are 5-run (or 10-pair) observed frequencies, "
            "not estimates with usable precision (n=5 / n=10)."
        ),
        "total_absolute_thresholds": fpr_total,
        "stage1_absolute_thresholds": fpr_stage1,
        "historical_joint_gate_stage1_ge_354_and_total_ge_423": {
            "empirical_count_of_5": joint_emp,
            "empirical_fraction": nsig(joint_emp / 5.0, 3),
            "bivariate_normal_mc_fraction": nsig(mc_joint / 50000, 4),
            "corr_stage1_total": nsig(rho, 4),
        },
        "difference_thresholds_vs_same_state_champion": diff_rows,
        "same_state_ge_champion_examples": {
            "champion_427_tie_or_better_gaussian": nsig(
                norm_sf((427 - mean(tot_tot)) / sd(tot_tot)), 4
            ),
            "champion_427_tie_or_better_empirical": nsig(
                sum(1 for v in tot_tot if v >= 427) / 5.0, 3
            ),
            "champion_427_strictly_beat_by_1_gaussian": nsig(
                norm_sf((428 - mean(tot_tot)) / sd(tot_tot)), 4
            ),
            "champion_mean_424.8_ge_gaussian": 0.5,
            "note": "champion definition matters; 'same-state >= champion' is ~0.5 vs the mean and ~0.2 vs the best 427.",
        },
    }

    # ------------------------------------------------------------------
    # 4. Power / MDE table
    # ------------------------------------------------------------------
    sd_by_model = {
        "observed_empirical_sqrt_scaled": obs_sd_tot,
        "iid_binomial": binom_sd_tot,
        "skill_block_signflip": flip_sd_tot_single,
    }
    power_rows = []
    for m in ROSTER_SIZES:
        entry = {
            "roster_size": m,
            "roster_note": {
                448: "full 448 development benchmark",
                120: "canary35 + frontier85 paired gate roster (disjoint union)",
                85: "frontier85",
                35: "canary35",
            }[m],
            "models": {},
        }
        for name, s448 in sd_by_model.items():
            s_m = s448 * math.sqrt(m / 448.0)
            s_diff = math.sqrt(2.0) * s_m
            crit = Z95 * s_diff
            mde80 = (Z95 + Z80) * s_diff
            p_abs3 = norm_cdf(3.0 / s_diff - Z95)
            p_equiv = norm_cdf((3.0 * m / 448.0) / s_diff - Z95)
            entry["models"][name] = {
                "sd_single_run": nsig(s_m, 4),
                "sd_difference_of_two_runs": nsig(s_diff, 4),
                "critical_delta_one_sided_5pct": nsig(crit, 3),
                "implementable_integer_threshold": int(math.ceil(crit)),
                "mde80_delta_tasks": nsig(mde80, 3),
                "mde80_as_448_equivalent_tasks": nsig(mde80 * 448.0 / m, 2),
                "power_at_plus3_absolute_tasks": nsig(p_abs3, 4),
                "power_at_plus3_total_equivalent": nsig(p_equiv, 4),
            }
        power_rows.append(entry)

    power_table = {
        "definitions": {
            "alpha": 0.05,
            "sided": "one-sided",
            "design": (
                "two independent same-state evaluations (candidate vs a matched "
                "same-state baseline); D = candidate total - baseline total"
            ),
            "z_alpha": nsig(Z95, 5),
            "z_power80": nsig(Z80, 5),
            "mde80_formula": "(z_alpha + z_power80) * sd(D)",
            "power_formula": "Phi(delta/sd(D) - z_alpha)",
            "scaling_assumption": (
                "sd(m) = sd(448) * sqrt(m/448). This assumes the roster is an "
                "exchangeable subset of the same 448 tasks and the noise is "
                "i.i.d. task-level. The rosters are selected (canary35 is at "
                "35/35; frontier85 at ~0.80) and the 448 is a development set, "
                "so these absolute numbers are a design guide, not a promise."
            ),
            "plus3_total_equivalent": (
                "a per-task pass-rate improvement of 3/448 = 0.67 pp, i.e. "
                "delta_m = 3*m/448 tasks on roster m"
            ),
        },
        "models": {
            "observed_empirical_sqrt_scaled": {
                "sd448": nsig(obs_sd_tot),
                "assumption": "same-state noise = observed five-run sd, scaled as sqrt(m)",
            },
            "iid_binomial": {
                "p": nsig(p_tot, 8),
                "sd448": nsig(binom_sd_tot),
                "assumption": "independent Bernoulli tasks; no arm clustering",
            },
            "skill_block_signflip": {
                "sd448": nsig(flip_sd_tot_single),
                "assumption": (
                    "sd from 44-arm block sign-flip null (implied single-run sd), "
                    "scaled as sqrt(m)"
                ),
            },
        },
        "rows": power_rows,
        "headline_448_observed_noise": {
            "sd_diff": nsig(math.sqrt(2) * obs_sd_tot, 4),
            "one_sided_5pct_critical_delta": nsig(Z95 * math.sqrt(2) * obs_sd_tot, 3),
            "mde80_delta_tasks": nsig((Z95 + Z80) * math.sqrt(2) * obs_sd_tot, 3),
            "power_at_plus3": nsig(
                norm_cdf(3.0 / (math.sqrt(2) * obs_sd_tot) - Z95), 4
            ),
            "implementable_threshold_7_actual_alpha": nsig(
                norm_sf(7.0 / (math.sqrt(2) * obs_sd_tot)), 4
            ),
            "implementable_threshold_7_power_at_plus3": nsig(
                norm_cdf((3.0 - 7.0) / (math.sqrt(2) * obs_sd_tot)), 4
            ),
            "repeats_needed_80pct_power_if_averaging_independent_runs_each_arm": {
                "k_per_arm": 10,
                "explanation": (
                    "sd(D) = sd_single*sqrt(2/k) <= 3/(z95+z80)=1.207 -> "
                    "k >= 2*(2.683/1.207)^2 = 9.88 -> 10 runs per arm (20 runs, "
                    "~25 CU at the 1.25 CU per 448 run ruler)."
                ),
            },
        },
    }

    # variance-minimising Stage1+Stage2 contrast (optional diagnostic)
    v1 = s1_var
    v2 = sd(s2_tot) ** 2
    cov12 = statistics.covariance(s1_tot, s2_tot)
    wstar = (v2 - cov12) / (v1 + v2 - 2 * cov12)
    varstar = wstar * wstar * v1 + (1 - wstar) ** 2 * v2 + 2 * wstar * (1 - wstar) * cov12
    # effect of a +3 total gain split arbitrarily between stages: best/worst case
    # for the stat = w*S1+(1-w)*S2 is min(w,1-w)*3 (at extreme splits)
    power_contrast_range = [
        nsig(norm_cdf((3.0 * min(wstar, 1 - wstar)) / math.sqrt(2 * max(varstar, 1e-12)) - Z95), 3),
        nsig(norm_cdf((3.0 * max(wstar, 1 - wstar)) / math.sqrt(2 * max(varstar, 1e-12)) - Z95), 3),
    ]
    power_table["stage12_contrast_diagnostic"] = {
        "corr_stage1_stage2": nsig(corr_12, 4),
        "variance_minimising_weight_on_stage1": nsig(wstar, 4),
        "single_run_sd_of_contrast": nsig(math.sqrt(varstar), 4),
        "power_at_plus3_total_range_over_split": power_contrast_range,
        "note": (
            "Even the variance-minimising linear Stage1+Stage2 contrast (using "
            "the observed -0.59 correlation) is far below 80% power for a +3 "
            "total gain, because weighting toward Stage1 loses the Stage2 part "
            "of the effect."
        ),
    }

    # ------------------------------------------------------------------
    # 5. Pre-registered gate recommendation + success criteria verdict
    # ------------------------------------------------------------------
    success = {
        "criterion_i_block_resampling_reproduces_sd_2.68_within_0.3": {
            "pass": "borderline",
            "value": (
                f"bootstrap mean-of-pair-sds {boot_sd_tot_single_meanpair:.2f}, "
                f"pooled bootstrap {boot_sd_tot_single:.2f}, pooled sign-flip "
                f"{flip_sd_tot_single:.2f} vs 2.68; 0.27-0.33 above, so only "
                "the bootstrap point estimate is inside the +-0.3 window"
            ),
        },
        "criterion_ii_rule_with_FPR_le_5pct_and_power_ge_80pct_at_plus3": {
            "pass": False,
            "value": (
                "best simple total rule at 448 with alpha<=5% needs delta>=7 on "
                "one run (power at +3 ~15-20%). No linear Stage1/Stage2 contrast "
                "reaches 80%. So no rule in the tested family meets both."
            ),
        },
        "criterion_iii_all_five_same_state_reruns_non_KEEP": {
            "pass": True,
            "value": (
                "The alpha<=5% total gate (delta >= 7 vs matched baseline mean) "
                "would classify all five observed totals (max deviation +2.2 "
                "from the mean, +6 from the min) as non-KEEP."
            ),
        },
        "overall": (
            "N1-02 gate-redesign criterion is NOT MET: criterion (i) is "
            "borderline (block resampling is 0.27-0.33 above the observed sd; "
            "only one variant is inside the +-0.3 window) and criterion (ii) "
            "fails (no statistic reaches 80% power at +3 with FPR<=5%). Deliver "
            "the noise envelope and power table; recommend NO total-score KEEP "
            "gate and no claim of a validated accept/reject rule from this evidence."
        ),
    }

    recommendation = {
        "status": "proposal only; not validated as an accept/reject rule",
        "rule": {
            "R0_scope": (
                "448 is a development set. Any KEEP is a screening result, not a "
                "generalization claim; promotion needs a sealed fresh holdout."
            ),
            "R1_baseline": (
                "Compare only against a matched same-state baseline measured "
                "with the same verifier sha, benchmark script sha, task set and "
                "protocol. Record those hashes next to the score. Do not compare "
                "against the 427 record."
            ),
            "R2_null_band": (
                "Never call a single total in 421-427 (or within ~1 observed sd "
                "of the matched baseline) a change. Do not use 423 as a PASS line."
            ),
            "R3_screening_gate": (
                "One-sided alpha=0.05, total only, delta = candidate - matched "
                "baseline mean >= 7 tasks (from observed sd_diff 3.79). Report "
                "the block sign-flip p as a secondary diagnostic. If the block "
                "null is used instead, the cut is 8. This gate has only ~15-20% "
                "power for a true +3, so it is a null-control, not a discovery test."
            ),
            "R4_no_stage1_only_gate": (
                "Stage1 and Stage2 count changes trade off (r=-0.59); "
                "Stage1>=354 alone would pass ~25-40% of same-state runs. Gate on "
                "total, or pre-register a joint statistic with multiplicity control."
            ),
            "R5_canary_safety": (
                "canary35 zero confirmed regressions is a safety guardrail, not "
                "evidence of gain (its recorded headroom baseline is 35/35; "
                "frontier85 ~80%). Never fit thresholds on roster labels."
            ),
            "R6_if_discovery_is_the_goal": (
                "For 80% power at a +3 total-equivalent effect under observed "
                "noise, pre-register about 10 repeated evaluations per arm "
                "(20 runs, ~25 CU) at 448, or a fresh holdout large enough "
                "(~4,400 new tasks at the same per-task rate, rough scaling). "
                "One run vs one baseline does not get there."
            ),
        },
        "what_the_gate_must_report": [
            "observed delta and its CI",
            "the null model and its sd; ideally 5+ same-state control runs",
            "alpha, power, MDE and number of repeated runs",
            "verifier sha / benchmark file sha / bundle sha",
            "the pre-registered held-out set identity (if any)",
        ],
        "cu_per_true_keep_illustration": {
            "assumption": "true +3 at 448, one-sided alpha=5% gate, delta>=7, one fresh baseline run",
            "candidate_plus_baseline_cu": 2.5,
            "power": 0.196,
            "expected_cu_per_true_keep": nsig(2.5 / 0.196, 2),
            "false_keeps_per_true_keep": nsig(0.05 / 0.196, 3),
            "note": "2.5 CU = 2 x 1.25 CU per full 448 run; illustrative arithmetic, not billing.",
        },
        "power_note": (
            "Under observed noise the one-run gate only has ~20% power at +3. "
            "Averaging 2 runs per arm only reduces sd by sqrt(2) and still "
            "needs ~10 per arm for 80% power."
        ),
    }

    limitations = [
        "Only 5 same-state runs. The total sd 2.68 has a chi-square 95% CI of 1.6-7.7 and leave-one-out sd 1.89-3.00; every model-based FPR/power number inherits this.",
        "The five are NOT independent seeds: they mix the original benchmark, a post-patch verifier, the corrected errata benchmark, and two seeded runs. The 2.68 is a same-checkpoint protocol-variant envelope, not pure sampling noise. The result JSONs record only bundle_mb=5.479 and sha256_verified=true (no bundle sha).",
        "No per-task pass/fail arrays exist for the five runs. Task-level flips and paired McNemar analysis are impossible; 44-arm counts are the finest grain available. The wave350/351/352 arrays are a different headroom protocol with different baselines and one-directional extra-sample recoveries, so they were used descriptively only.",
        "No resampling model reproduces sd 2.68 (iid binomial 4.69; 44-block sign-flip 3.02; block bootstrap 2.99; naive between-skill bootstrap 4.9 is not a null). The empirical five-run envelope is the only defensible null and is itself uncertain.",
        "The power/MDE table assumes sd(m)=sd(448)*sqrt(m/448) and i.i.d. task-level noise for its scaling. That is a design scaling, not a fitted truth. The rosters are selected: canary35 is 35/35 in the headroom baseline (ceiling), frontier85 ~80%, so the 448 rates do not transfer.",
        "448 is a development set that was used throughout development; none of the FPR/power numbers is a held-out generalization statement, and the thresholds were not fit on canary35/frontier85 labels.",
        "Multiple historical thresholds and endpoints were looked at; no multiplicity correction is possible from 5 runs. This is an audit of prior numbers, not a new confirmatory test.",
        "Other v4.12-adjacent result files exist (deterministic 426, per-call 425/428 with bundle_mb 5.489; reconstructed-bundle 416 with a different sha). They were excluded because they are not one of the five 5.479 MB baseline evaluations; including them would change the envelope and is left as a sensitivity not part of the pre-registered baseline.",
        "Verdicts recorded on the same state disagree (427 KEEP, 426 KEEP, 423 KILL, 421 KILL, 427 seeded KILL); a rule that maps total alone would not reproduce them.",
    ]

    # ------------------------------------------------------------------
    # final assembly, write, and round-trip validation
    # ------------------------------------------------------------------
    script_sha = sha256_file(SCRIPT_PATH)
    out = {
        "schema": "soma.n1_02.soma_gauge/0.1",
        "title": "N1-02 SomaGauge: same-state noise envelope, null calibration, and power (CPU only)",
        "analysis_date_utc": "2026-12-20",
        "output_is_deterministic_given_seed": True,
        "cpu_only": True,
        "gpu_or_colab_touched": False,
        "existing_files_modified": False,
        "command": "python3 soma-next/moonshot/experiment_n1_02_soma_gauge.py",
        "command_note": "run from /Users/xmacbookm5/Projects/soma (repo root); any Python >=3.8 with stdlib works",
        "reproducibility": {
            "seed": SEED,
            "replicates_per_pair": N_PERM,
            "python_version": sys.version.split()[0],
            "script_path": "soma-next/moonshot/experiment_n1_02_soma_gauge.py",
            "script_sha256": script_sha,
        },
        "inputs": inputs_manifest,
        "data_audit": data_audit,
        "observed_envelope": observed,
        "arm_level": arm_level,
        "headroom_per_task_arrays": headroom,
        "null_calibration": calibration,
        "false_positive_probabilities": false_positive,
        "power_mde_table": power_table,
        "recommended_rule": recommendation,
        "success_criteria_verdict": success,
        "limitations": limitations,
        "bottom_line": [
            "Observed: five same-state totals 421-427, mean 424.8, sd 2.683 (Stage1 352.4+-2.41; Stage2 72.4+-3.29; r=-0.59); 23/44 total and 32/44 Stage1 arm counts changed.",
            "Derived: iid-binomial tasks imply sd 4.69; 44-arm block sign-flip gives implied single-run sd 3.02; neither reproduces 2.683 (block misses the +-0.3 target by ~0.33).",
            "Derived: under the observed normal null, FPR of total>=423 is ~80% (4/5 observed), total>=427 ~26% (2/5), Stage1>=354 ~32% (2/5). These historical thresholds are not usable gates.",
            "Derived: at 448, one-sided 5% needs delta>=7 and has only ~15-20% power at a true +3; MDE80 ~9.4 tasks. No rule with FPR<=5% has 80% power at +3. N1-02's gate-redesign criterion fails.",
            "Recommendation: no total-score KEEP gate. Use matched-baseline delta>=7 as a null-control, report power/MDE, and for a +3 discovery claim pre-register ~10 repeat runs/arm (~25 CU) or a much larger fresh holdout. 448 is development, not held-out generalization.",
        ],
    }

    OUT_PATH.write_text(json.dumps(out, indent=1, sort_keys=False) + "\n", encoding="utf-8")

    # round-trip: reload and confirm the key invariants exist
    back = json.loads(OUT_PATH.read_text(encoding="utf-8"))
    assert back["observed_envelope"]["total"]["mean"] == 424.8
    assert abs(back["observed_envelope"]["total"]["sd_sample"] - 2.6833) < 1e-3
    assert back["arm_level"]["arms_changed_total"] == 23
    assert back["arm_level"]["arms_changed_stage1"] == 32
    assert back["power_mde_table"]["rows"][0]["roster_size"] == 448
    assert len(back["inputs"]) == len(ALL_INPUTS)
    print(f"wrote {OUT_PATH}")
    print(f"sha256 {sha256_file(OUT_PATH)}")
    print(f"observed total mean {mean(tot_tot)} sd {sd(tot_tot):.4f}")
    print(
        "block sign-flip implied single sd %.4f; iid binomial sd %.4f"
        % (flip_sd_tot_single, binom_sd_tot)
    )
    print(
        "448 observed-noise: crit delta %.3f, MDE80 %.3f, power at +3 %.3f"
        % (
            Z95 * math.sqrt(2) * obs_sd_tot,
            (Z95 + Z80) * math.sqrt(2) * obs_sd_tot,
            norm_cdf(3.0 / (math.sqrt(2) * obs_sd_tot) - Z95),
        )
    )


if __name__ == "__main__":
    main()

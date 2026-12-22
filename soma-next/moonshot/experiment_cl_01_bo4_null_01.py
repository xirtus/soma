#!/usr/bin/env python3
"""experiment_cl_01_bo4_null_01.py — CL-01 BO4_NULL_01 (repeatability / decision-noise audit).

Pre-registration / design: docs/soma-journal/CL_01_BO4_NULL_DESIGN.md

Question: how much of a small single-run BO4 difference on a 10-task panel is
just a fresh-seed lottery?

Protocol (frozen from the queue):
  * Host: the bare, frozen 1.5B Q4_1 + O(1)-KV host used by Wave 300.
    `Qwen/Qwen2.5-Coder-1.5B-Instruct` -> `quantize_spine_asym_4bit_inplace(host, 64)`
    -> O1MaskWrapper(sink=4, win=128) on every layer except {0,4,8,12,16,20,24,n-1}.
    NO cartridge and NO adapter are mounted.
  * Eval path: Wave 300's inline `eval_arm_tasks` (NOT the engine's
    `eval_tasks_batched`, which uses temperature 0.55): DSU_UNSEEN_10 first,
    then queue_stack UNSEEN_10; max_new_tokens=220; greedy generation; then, for
    the greedy failures only, 3 stochastic samples with do_sample=True,
    temperature=0.72, top_p=0.92, num_return_sequences=3.  Bo4 = greedy pass or
    at least one of those three samples passing.  Verification goes through the
    W300-time `verify_c99_fenced` snapshot (soma_v2_engine.py.pre_t1_03).
  * 20 pre-registered fresh seeds, one per full DSU-then-queue repeat.
  * Per-seed Bo4 totals, per-task greedy/Bo4 arrays, per-task pass frequencies,
    mean/SD/95% interval, P(two identical arms differ by >=2 tasks).
  * Pre-registered gate: sample SD (ddof=1) of the per-seed Bo4 total on either
    10-task panel >= 1.5 -> ALARM_CONFIRMED (single-run 10-task BO4 deltas < 2
    tasks are uninformative; require repeat-seed or paired tests for KEEPs).
    Both panel SDs < 1.5 -> ALARM_RETIRED.

Run on an L4 (from the repo root; stdout is unbuffered via -u):
  python -u soma-next/moonshot/experiment_cl_01_bo4_null_01.py \
      --out /tmp/cl_01_bo4_null_01_results.json

CPU self-test / no-GPU dry run (only stdlib imports, no torch needed):
  python3 soma-next/moonshot/experiment_cl_01_bo4_null_01.py --dry-run \
      --out /tmp/cl_01_bo4_null_01_dryrun.json

State-only preflight (no GPU / no torch):
  python3 soma-next/moonshot/experiment_cl_01_bo4_null_01.py --state-check

The optional "5 seeds on one recent KEEP and one KILL" arm is BLOCKED: the
wave-326 sort KEEP cartridge is preserved locally but the two wave-326 sort
KILL cartridges are not, and wave-326 used a different host / task / verifier
path.  See the design doc for receipts.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
import json
import math
import os
import random
import statistics
import sys
import time
import zlib
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

HOST_1P5B = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
DEFAULT_OUT = "/tmp/cl_01_bo4_null_01_results.json"
DEFAULT_DRY_RUN_OUT = "/tmp/cl_01_bo4_null_01_dryrun.json"
PANELS = ("dsu_graph_c99", "queue_stack_c99")
PANEL_ORDER_DESCRIPTION = "dsu_graph_c99 UNSEEN_10, then queue_stack_c99 UNSEEN_10"
MAX_NEW_TOKENS = 220
BO4_TEMPERATURE = 0.72
BO4_TOP_P = 0.92
BO4_NUM_RETURN_SEQUENCES = 3
GATE_SD_THRESHOLD = 1.5

# Pre-registered 2026-12-20.  Generated once with
#   random.Random(20261220).sample(range(1, 2**31 - 1), 20)
# so the numbers are unrelated to the earlier probe seed 20261218.  The list is
# hardcoded so the protocol cannot silently drift.
PRE_REGISTERED_SEEDS = [
    1304797486,
    192787458,
    1149745061,
    2049454160,
    204016648,
    622763151,
    2146365482,
    830877061,
    1195197034,
    631001812,
    486207006,
    1210339744,
    759582540,
    1300243243,
    1916453168,
    33370286,
    1294980868,
    350533080,
    1164433271,
    51911614,
]

# The verifier used by Wave 300 (before the T1-03 / D12-11 hardening rounds)
# is preserved as a byte-identical snapshot next to soma_v2_engine.py.
VERIFIER_FILES = {
    "w300": HERE / "soma_v2_engine.py.pre_t1_03",
    "current": HERE / "soma_v2_engine.py",
}
EXPECTED_VERIFIER_SHA256 = {
    "w300": "2e6ead6bf3e99126d419635306bfb0719889edbf88011e1543bfcd615ee404f7",
    "current": "d89ac6e63c33b85d065ea7b38839fcc0a138607e65e3d7d34d8afb285d99bba5",
}
VERIFIER_LABEL = {
    "w300": "w300_pre_t1_03_snapshot",
    "current": "current_soma_v2_engine",
}

TASK_SOURCES = {
    "dsu_graph_c99": (
        HERE / "experiment_wave275_dsu_graph_c99_rsi.py",
        "DSU_SYS",
        "DSU_UNSEEN_10",
    ),
    "queue_stack_c99": (
        HERE / "experiment_wave269_queue_stack_c99_rsi.py",
        "QS_SYS",
        "QS_UNSEEN_10",
    ),
}

OPTIONAL_KEEP_CART = (
    HERE
    / "teacher_carts"
    / "rsi-sortc99-14bteacher-1p5b-gen1-r4.keep_20261220.soma_cart"
)
OPTIONAL_KEEP_CRC32 = 0xAE4928AE
OPTIONAL_KILL_CRCS = {
    "wave326_attempt4_kill": 0x718AC47A,
    "wave326_attempt5_kill": 0x7E1EEF5F,
}
OPTIONAL_BLOCK_REASON = (
    "BLOCKED: the recent small wave-326 big-teacher-sort regeneration pair is "
    "not jointly accessible. The KEEP cartridge (crc32 0xAE4928AE) survives in "
    "teacher_carts/, but neither KILL cartridge (crc32 0x718AC47A / "
    "0x7E1EEF5F) exists in the workspace or the colab bundle listings. Wave-326 "
    "also ran on a QERA-healed host with SORT_UNSEEN_10 via run_str_c_test, not "
    "on this frozen CL-01 host / W300 eval path."
)


# ---------------------------------------------------------------------------
# Small pure-Python statistics helpers (no numpy / torch; dry-run friendly).
# ---------------------------------------------------------------------------


def _quantile_linear(xs, q: float) -> float:
    """Linear-interpolation quantile (same convention as numpy's default)."""
    ys = sorted(float(x) for x in xs)
    if not ys:
        raise ValueError("empty sample")
    if len(ys) == 1:
        return ys[0]
    pos = (len(ys) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return ys[lo]
    return ys[lo] + (ys[hi] - ys[lo]) * (pos - lo)


# Two-sided 97.5% Student-t critical values for df 1..30.  df=19 is the
# pre-registered n=20 case (2.093024...).  Values above 30 use a simple
# asymptotic approximation only for optional non-default seed counts.
_T975 = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447,
    7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179,
    13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101,
    19: 2.093, 20: 2.086, 21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064,
    25: 2.060, 26: 2.056, 27: 2.052, 28: 2.048, 29: 2.045, 30: 2.042,
}


def _t_critical_975(df: int) -> float:
    if df < 1:
        return float("inf")
    if df in _T975:
        return _T975[df]
    return 1.96 + 2.4 / df  # approximation; only used for non-default n


def _poisson_binomial_pmf(ps):
    """Exact total-pass-count PMF for independent Bernoulli tasks."""
    pmf = [1.0]
    for p in ps:
        p = min(1.0, max(0.0, float(p)))
        nxt = [0.0] * (len(pmf) + 1)
        for k, v in enumerate(pmf):
            nxt[k] += v * (1.0 - p)
            nxt[k + 1] += v * p
        pmf = nxt
    return pmf


def _p_diff_ge2_poisson_binomial(ps) -> float:
    pmf = _poisson_binomial_pmf(ps)
    p = 0.0
    for i, pi in enumerate(pmf):
        for j, pj in enumerate(pmf):
            if abs(i - j) >= 2:
                p += pi * pj
    return float(p)


def _panel_stats(bo4_matrix, greedy_matrix, n_tasks: int) -> dict:
    """Summarise one panel: matrix is seeds x tasks of booleans."""
    n_seeds = len(bo4_matrix)
    if n_seeds == 0:
        raise ValueError("no seed records")
    if any(len(row) != n_tasks for row in bo4_matrix):
        raise ValueError("inconsistent task-array width")
    totals = [int(sum(1 for x in row if x)) for row in bo4_matrix]
    greedy_totals = [int(sum(1 for x in row if x)) for row in greedy_matrix]
    mean = sum(totals) / n_seeds
    sd = statistics.stdev(totals) if n_seeds > 1 else 0.0
    median = float(statistics.median(totals))
    tcrit = _t_critical_975(n_seeds - 1)
    half = tcrit * sd / math.sqrt(n_seeds) if n_seeds > 1 else 0.0

    per_task_counts = [int(sum(1 for s in range(n_seeds) if bo4_matrix[s][t]))
                       for t in range(n_tasks)]
    per_task_freq = [c / n_seeds for c in per_task_counts]
    greedy_task_counts = [int(sum(1 for s in range(n_seeds) if greedy_matrix[s][t]))
                          for t in range(n_tasks)]
    greedy_task_freq = [c / n_seeds for c in greedy_task_counts]
    greedy_consistent = all(row == greedy_matrix[0] for row in greedy_matrix)

    n_ordered = n_seeds * n_seeds
    n_diff_ge2 = sum(
        1
        for a in totals
        for b in totals
        if abs(a - b) >= 2
    )
    p_empirical = n_diff_ge2 / n_ordered
    p_pb = _p_diff_ge2_poisson_binomial(per_task_freq)
    p_normal = math.erfc(1.0 / sd) if sd > 0 else 0.0

    histogram = {str(k): totals.count(k) for k in range(n_tasks + 1)}

    return {
        "n_tasks": n_tasks,
        "n_seeds": n_seeds,
        # greedy is deterministic in principle; we still record it for every
        # seed because every seed runs the exact W300 greedy-then-Bo4 path.
        "greedy_per_task_seed0": [bool(x) for x in greedy_matrix[0]],
        "greedy_total_seed0": greedy_totals[0],
        "greedy_total_per_seed": greedy_totals,
        "greedy_consistent_across_seeds": bool(greedy_consistent),
        "per_task_greedy_pass_count": greedy_task_counts,
        "per_task_greedy_pass_freq": greedy_task_freq,
        "per_task_bo4_pass_count": per_task_counts,
        "per_task_bo4_pass_freq": per_task_freq,
        "per_seed_bo4_totals": totals,
        "bo4_total_mean": mean,
        "bo4_total_sd": sd,
        "bo4_total_median": median,
        "bo4_total_min": int(min(totals)),
        "bo4_total_max": int(max(totals)),
        "bo4_total_histogram": histogram,
        "ci95_mean_t": [mean - half, mean + half],
        "ci95_mean_t_critical": tcrit,
        "interval95_score_empirical": [
            _quantile_linear(totals, 0.025),
            _quantile_linear(totals, 0.975),
        ],
        "normal_approx_95pct_score_interval": [
            max(0.0, mean - 1.96 * sd),
            min(float(n_tasks), mean + 1.96 * sd),
        ],
        "p_identical_arms_differ_ge2": {
            "primary_empirical_with_replacement": p_empirical,
            "ordered_pairs_with_abs_diff_ge2": n_diff_ge2,
            "ordered_pairs_total": n_ordered,
            "secondary_poisson_binomial_independent_tasks": p_pb,
            "normal_approximation_no_continuity": p_normal,
        },
    }


def _gate(per_panel: dict) -> dict:
    sds = {p: float(per_panel[p]["bo4_total_sd"]) for p in per_panel}
    mx = max(sds.values()) if sds else 0.0
    confirmed = mx >= GATE_SD_THRESHOLD
    per_panel_ge = {p: bool(v >= GATE_SD_THRESHOLD) for p, v in sds.items()}
    if confirmed:
        verdict = "ALARM_CONFIRMED"
        rule = (
            "SD >= 1.5 on at least one 10-task panel: mark single-run 10-task "
            "BO4 deltas < 2 tasks UNINFORMATIVE and require a repeat-seed or "
            "paired-test rule for future KEEPs."
        )
    else:
        verdict = "ALARM_RETIRED"
        rule = (
            "Both pre-registered 10-task panel SDs are < 1.5: the specific "
            "single-run BO4 alarm is NOT confirmed for this host/panel/verifier "
            "(this is not evidence that BO4 is deterministic)."
        )
    return {
        "pre_registered": True,
        "threshold_sd_tasks": GATE_SD_THRESHOLD,
        "statistic": "sample SD (ddof=1) of per-seed Bo4 total on each 10-task panel",
        "panel_sd": sds,
        "panel_sd_ge_threshold": per_panel_ge,
        "max_panel_sd": mx,
        "verdict": verdict,
        "rule": rule,
    }


def summarize_records(records, seeds) -> dict:
    if len(records) != len(seeds):
        raise ValueError("record/seed count mismatch")
    n_seeds = len(seeds)
    matrices = {}
    greedy_matrices = {}
    for panel in PANELS:
        matrices[panel] = [
            [bool(x) for x in records[i]["panels"][panel]["bo4"]]
            for i in range(n_seeds)
        ]
        greedy_matrices[panel] = [
            [bool(x) for x in records[i]["panels"][panel]["greedy"]]
            for i in range(n_seeds)
        ]
        # Load-bearing shape checks so a truncated record cannot silently pass.
        n_tasks = len(matrices[panel][0])
        if n_tasks != 10:
            raise ValueError(f"{panel}: expected 10 tasks, got {n_tasks}")
        if any(len(r) != n_tasks for r in matrices[panel]):
            raise ValueError(f"{panel}: inconsistent per-seed task arrays")
        if any(len(r) != n_tasks for r in greedy_matrices[panel]):
            raise ValueError(f"{panel}: inconsistent greedy task arrays")

    per_panel = {
        panel: _panel_stats(
            matrices[panel], greedy_matrices[panel], len(matrices[panel][0])
        )
        for panel in PANELS
    }
    pooled_matrix = [
        matrices["dsu_graph_c99"][i] + matrices["queue_stack_c99"][i]
        for i in range(n_seeds)
    ]
    pooled_greedy = [
        greedy_matrices["dsu_graph_c99"][i] + greedy_matrices["queue_stack_c99"][i]
        for i in range(n_seeds)
    ]
    pooled = _panel_stats(pooled_matrix, pooled_greedy, 20)
    return {
        "n_seeds": n_seeds,
        "per_panel": per_panel,
        "pooled_20": pooled,
        "gate": _gate(per_panel),
    }


# ---------------------------------------------------------------------------
# Preflight / state checks.
# ---------------------------------------------------------------------------


def _sha256_file(path: Path):
    if not path.exists():
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _soma_cart_crc32(path: Path):
    """The .soma_cart trailer is a little-endian crc32 over all preceding bytes."""
    if not path.exists():
        return None
    b = path.read_bytes()
    if len(b) < 4:
        return None
    return zlib.crc32(b[:-4]) & 0xFFFFFFFF


def _task_panel_lengths_from_source():
    """Read task list lengths via AST only (no torch import; dry-run safe)."""
    out = {}
    for panel, (src, _sys_name, list_name) in TASK_SOURCES.items():
        try:
            tree = ast.parse(src.read_text())
            found = None
            for node in tree.body:
                if isinstance(node, ast.Assign) and any(
                    isinstance(t, ast.Name) and t.id == list_name
                    for t in node.targets
                ):
                    found = len(ast.literal_eval(node.value))
                    break
            out[panel] = found
        except Exception as exc:  # pragma: no cover - diagnostic only
            out[panel] = f"error: {exc}"
    return out


def preflight_state() -> dict:
    host_slug = "models--" + HOST_1P5B.replace("/", "--")
    cache_roots = []
    for env_name in ("HF_HOME", "HUGGINGFACE_HUB_CACHE", "TRANSFORMERS_CACHE"):
        v = os.environ.get(env_name)
        if v:
            p = Path(v)
            if env_name == "HF_HOME":
                p = p / "hub"
            if p not in cache_roots:
                cache_roots.append(p)
    default_cache = Path.home() / ".cache" / "huggingface" / "hub"
    if default_cache not in cache_roots:
        cache_roots.append(default_cache)
    host_candidates = [str(p / host_slug) for p in cache_roots]
    host_cached = any((p / host_slug).exists() for p in cache_roots)

    verifier_info = {}
    for mode, path in VERIFIER_FILES.items():
        sha = _sha256_file(path)
        verifier_info[mode] = {
            "path": str(path),
            "present": path.exists(),
            "sha256": sha,
            "expected_sha256": EXPECTED_VERIFIER_SHA256[mode],
            "matches_expected": sha == EXPECTED_VERIFIER_SHA256[mode],
        }

    task_sources = {}
    for panel, (path, _sys_name, list_name) in TASK_SOURCES.items():
        task_sources[panel] = {
            "path": str(path),
            "present": path.exists(),
            "sha256": _sha256_file(path),
            "task_list_name": list_name,
        }

    keep_crc = _soma_cart_crc32(OPTIONAL_KEEP_CART)
    optional = {
        "status": "BLOCKED",
        "reason": OPTIONAL_BLOCK_REASON,
        "wave326_keep_cart": {
            "path": str(OPTIONAL_KEEP_CART),
            "present": OPTIONAL_KEEP_CART.exists(),
            "bytes": OPTIONAL_KEEP_CART.stat().st_size if OPTIONAL_KEEP_CART.exists() else None,
            "crc32": f"0x{keep_crc:08X}" if keep_crc is not None else None,
            "expected_crc32": f"0x{OPTIONAL_KEEP_CRC32:08X}",
            "matches_wave326_keep": keep_crc == OPTIONAL_KEEP_CRC32,
        },
        "wave326_kill_carts": {
            "checked_crc32": {k: f"0x{v:08X}" for k, v in OPTIONAL_KILL_CRCS.items()},
            "found_in_workspace_scan": False,
        },
        "note_preserved_keep_cart_does_not_unblock_pair": True,
    }

    v47_cascade = HERE / "soma_v47_ternary_44skill.soma_cascade"
    return {
        "host_model_id": HOST_1P5B,
        "host_model_local_cache_found": bool(host_cached),
        "host_model_cache_candidates": host_candidates,
        "python": sys.version.split()[0],
        "torch_installed_in_this_python": importlib.util.find_spec("torch") is not None,
        "transformers_installed_in_this_python": (
            importlib.util.find_spec("transformers") is not None
        ),
        "verifier_files": verifier_info,
        "task_sources": task_sources,
        "task_panel_lengths": _task_panel_lengths_from_source(),
        "v47_cascade_present_but_unused": {
            "path": str(v47_cascade),
            "present": v47_cascade.exists(),
        },
        "optional_keep_kill": optional,
    }


# ---------------------------------------------------------------------------
# Verifier loading (exact W300-time snapshot or current engine).
# ---------------------------------------------------------------------------


def load_verifier(mode: str):
    path = VERIFIER_FILES[mode]
    if not path.exists():
        raise SystemExit(
            f"verifier file missing: {path}. "
            "The default --verifier w300 needs soma_v2_engine.py.pre_t1_03; "
            "use --verifier current only if you deliberately want to audit the "
            "current hardened verifier instead of the W300-time path."
        )
    if mode == "w300":
        modname = "_cl01_soma_v2_engine_w300_snapshot"
        # The snapshot filename ends in '.pre_t1_03', which importlib's suffix
        # registry does not recognize (spec_from_file_location returns None).
        # Load it explicitly with SourceFileLoader by path.
        import importlib.machinery
        loader = importlib.machinery.SourceFileLoader(modname, str(path))
        spec = importlib.util.spec_from_loader(modname, loader)
        if spec is None or spec.loader is None:
            raise SystemExit(f"cannot load verifier snapshot: {path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[modname] = module
        loader.exec_module(module)
    else:
        import soma_v2_engine as module
    fn = getattr(module, "verify_c99_fenced")
    info = {
        "selector": mode,
        "label": VERIFIER_LABEL[mode],
        "path": str(path),
        "sha256": _sha256_file(path),
        "expected_sha256": EXPECTED_VERIFIER_SHA256[mode],
        "matches_expected": _sha256_file(path) == EXPECTED_VERIFIER_SHA256[mode],
    }
    return fn, info


# ---------------------------------------------------------------------------
# Exact Wave-300 eval path, adapted only to return per-task outcomes.
# ---------------------------------------------------------------------------


def _eval_arm_w300(torch, model, tok, device, arm_name, sys_p, items, max_t, verifier):
    """Returns per-task greedy + Bo4 lists.  Mirrors W300 eval_arm_tasks.

    W300 lines 69-125: batched greedy over all 10 prompts; then only the
    greedy failures are sampled (3 per prompt, temperature .72, top_p .92).
    The first success among the 3 makes the task pass Bo4.
    """
    def fmt(u: str) -> str:
        return tok.apply_chat_template(
            [{"role": "system", "content": sys_p}, {"role": "user", "content": u}],
            tokenize=False,
            add_generation_prompt=True,
        )

    prompts = [fmt(it[0]) for it in items]
    targets = [it[1] for it in items]
    old_side = tok.padding_side
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    enc = tok(prompts, return_tensors="pt", padding=True).to(device)
    in_len = enc["input_ids"].shape[1]

    with torch.no_grad():
        out_g = model.generate(
            **enc,
            max_new_tokens=max_t,
            do_sample=False,
            pad_token_id=tok.eos_token_id,
        )
    greedy = []
    for i in range(len(items)):
        ok, _ = verifier(
            tok.decode(out_g[i][in_len:], skip_special_tokens=True), targets[i]
        )
        greedy.append(bool(ok))

    pass_at = [0 if ok else None for ok in greedy]
    rem = [i for i, ok in enumerate(greedy) if not ok]
    if rem:
        enc_r = tok([prompts[i] for i in rem], return_tensors="pt", padding=True).to(device)
        in_len_r = enc_r["input_ids"].shape[1]
        with torch.no_grad():
            out_s = model.generate(
                **enc_r,
                max_new_tokens=max_t,
                do_sample=True,
                temperature=BO4_TEMPERATURE,
                top_p=BO4_TOP_P,
                num_return_sequences=BO4_NUM_RETURN_SEQUENCES,
                pad_token_id=tok.eos_token_id,
            )
        for j, idx in enumerate(rem):
            for k in range(BO4_NUM_RETURN_SEQUENCES):
                ok, _ = verifier(
                    tok.decode(out_s[j * 3 + k][in_len_r:], skip_special_tokens=True),
                    targets[idx],
                )
                if ok:
                    pass_at[idx] = k + 1
                    break
    tok.padding_side = old_side

    bo4 = [p is not None for p in pass_at]
    return {
        "greedy": greedy,
        "greedy_total": int(sum(greedy)),
        "bo4": bo4,
        "bo4_total": int(sum(bo4)),
        "bo4_pass_at": pass_at,
        "samples_tried_per_task": [
            0 if p == 0 else (p if p is not None else BO4_NUM_RETURN_SEQUENCES)
            for p in pass_at
        ],
    }


def _load_task_panels():
    """Import the original task constants + system prompts used by W300."""
    from experiment_wave275_dsu_graph_c99_rsi import DSU_SYS, DSU_UNSEEN_10
    from experiment_wave269_queue_stack_c99_rsi import QS_SYS, QS_UNSEEN_10

    return {
        "dsu_graph_c99": (DSU_SYS, DSU_UNSEEN_10, 220),
        "queue_stack_c99": (QS_SYS, QS_UNSEEN_10, 220),
    }


def _write_json(path, obj) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    tmp.replace(p)


# ---------------------------------------------------------------------------
# Actual GPU run.
# ---------------------------------------------------------------------------


def run_gpu(args, seeds, out_path) -> None:
    t0 = time.time()
    preflight = preflight_state()
    print("=" * 94, flush=True)
    print("[CL01] BO4_NULL_01 — frozen 1.5B Q4_1/O(1)-KV host, W300 eval path, 20 fresh seeds", flush=True)
    print(f"[CL01] host={HOST_1P5B}  verifier_mode={args.verifier}  out={out_path}", flush=True)
    print(f"[CL01] order: {PANEL_ORDER_DESCRIPTION}; temperature={BO4_TEMPERATURE} top_p={BO4_TOP_P} Bo4", flush=True)
    print(f"[CL01] seeds ({len(seeds)}): {seeds}", flush=True)
    print("=" * 94, flush=True)
    if not preflight["host_model_local_cache_found"]:
        print("[CL01] host model is NOT in a local HF cache; will download from the Hub.", flush=True)
    if args.verifier == "w300":
        print(
            "[CL01] primary verifier = W300-time snapshot "
            f"({preflight['verifier_files']['w300']['sha256']})",
            flush=True,
        )

    import torch  # noqa: F401
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from experiment_p7_1_rustc_cartridge_export import (
        O1MaskWrapper,
        quantize_spine_asym_4bit_inplace,
    )

    if not torch.cuda.is_available():
        raise SystemExit("[CL01] CUDA is not available; use --dry-run on CPU.")

    verifier, vinfo = load_verifier(args.verifier)
    print(
        f"[CL01] verifier loaded: {vinfo['label']} sha256={vinfo['sha256']} "
        f"matches_expected={vinfo['matches_expected']}",
        flush=True,
    )

    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    gpu_name = torch.cuda.get_device_name(0)
    print(
        f"[CL01] GPU={gpu_name} dtype={dtype} torch={torch.__version__} "
        f"transformers={transformers.__version__} cuda={torch.version.cuda}",
        flush=True,
    )

    tok = AutoTokenizer.from_pretrained(HOST_1P5B)
    print(f"[CL01] tokenizer loaded ({time.time() - t0:.1f}s)", flush=True)
    host = AutoModelForCausalLM.from_pretrained(
        HOST_1P5B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0}
    )
    host.eval()
    for p in host.parameters():
        p.requires_grad_(False)
    n_params = sum(p.numel() for p in host.parameters())
    print(f"[CL01] host loaded: {n_params/1e9:.3f}B parameters ({time.time() - t0:.1f}s)", flush=True)

    n_q4 = quantize_spine_asym_4bit_inplace(host, 64)
    n_layers = len(host.model.layers)
    full_layers = sorted({0, 4, 8, 12, 16, 20, 24, n_layers - 1})
    for i in range(n_layers):
        host.model.layers[i] = O1MaskWrapper(
            host.model.layers[i], sink=4, win=128, enabled=(i not in full_layers)
        )
    o1_layers = [i for i in range(n_layers) if i not in full_layers]
    print(
        f"[CL01] host state ready: Q4_1 group=64 on {n_q4} matrices; "
        f"O1-KV sink=4 win=128 on {len(o1_layers)}/{n_layers} layers; "
        f"full layers={full_layers}; NO cartridge/adapter",
        flush=True,
    )

    tasks = _load_task_panels()
    for panel in PANELS:
        _sys, items, _mt = tasks[panel]
        if len(items) != 10:
            raise RuntimeError(f"{panel}: expected 10 tasks, got {len(items)}")
    print(f"[CL01] task panels loaded: DSU_UNSEEN_10={len(tasks['dsu_graph_c99'][1])}, "
          f"QS_UNSEEN_10={len(tasks['queue_stack_c99'][1])}", flush=True)
    print(f"[CL01] setup complete in {time.time() - t0:.1f}s; starting 20 fresh-seed repeats", flush=True)

    host_commit = getattr(getattr(host, "config", None), "_commit_hash", None)
    tok_commit = getattr(tok, "init_kwargs", {}).get("_commit_hash")

    records = []
    for si, seed in enumerate(seeds, 1):
        # One fresh seed per full DSU-then-queue repeat, applied before the
        # first greedy call; greedy consumes no RNG, Bo4 sampling does.
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        seed_t0 = time.time()
        print(
            f"[CL01] seed {si:02d}/{len(seeds)} id={seed} START "
            f"(elapsed={time.time() - t0:.1f}s)",
            flush=True,
        )
        rec = {"seed": int(seed), "panels": {}}
        for panel in PANELS:
            sys_p, items, max_t = tasks[panel]
            print(
                f"[CL01] seed {si:02d}/{len(seeds)} id={seed} {panel} begin "
                f"(greedy -> Bo4 x3 only on greedy failures)",
                flush=True,
            )
            res = _eval_arm_w300(
                torch, host, tok, device, panel, sys_p, items, max_t, verifier
            )
            rec["panels"][panel] = res
            print(
                f"[CL01] seed {si:02d}/{len(seeds)} id={seed} {panel} "
                f"greedy={res['greedy_total']}/10 bo4={res['bo4_total']}/10 "
                f"pass_at={res['bo4_pass_at']} elapsed={time.time() - t0:.1f}s",
                flush=True,
            )
        rec["pooled_bo4_total"] = sum(
            rec["panels"][p]["bo4_total"] for p in PANELS
        )
        rec["elapsed_s"] = round(time.time() - seed_t0, 2)
        records.append(rec)
        print(
            f"[CL01] seed {si:02d}/{len(seeds)} id={seed} DONE "
            f"dsu={rec['panels']['dsu_graph_c99']['bo4_total']}/10 "
            f"qs={rec['panels']['queue_stack_c99']['bo4_total']}/10 "
            f"pooled={rec['pooled_bo4_total']}/20 elapsed={time.time() - t0:.1f}s",
            flush=True,
        )

    summary = summarize_records(records, seeds)

    print("=" * 94, flush=True)
    print("[CL01] SUMMARY (per-seed Bo4 totals on each 10-task panel)", flush=True)
    for panel in PANELS:
        s = summary["per_panel"][panel]
        p2 = s["p_identical_arms_differ_ge2"]
        print(
            f"[CL01] {panel}: greedy={s['greedy_total_seed0']}/10 "
            f"bo4_mean={s['bo4_total_mean']:.3f} sd={s['bo4_total_sd']:.3f} "
            f"median={s['bo4_total_median']:.1f} "
            f"95%score_interval={s['interval95_score_empirical']} "
            f"P(|diff|>=2)={p2['primary_empirical_with_replacement']:.3f}",
            flush=True,
        )
        print(
            f"[CL01] {panel}: per_seed_totals={s['per_seed_bo4_totals']} "
            f"per_task_bo4_freq={[round(x,2) for x in s['per_task_bo4_pass_freq']]}",
            flush=True,
        )
        print(
            f"[CL01] {panel}: greedy_total_per_seed_all_equal="
            f"{s['greedy_consistent_across_seeds']} "
            f"greedy_per_task={s['greedy_per_task_seed0']}",
            flush=True,
        )
    ps = summary["pooled_20"]
    print(
        f"[CL01] pooled_20: bo4_mean={ps['bo4_total_mean']:.3f} "
        f"sd={ps['bo4_total_sd']:.3f} "
        f"95%score_interval={ps['interval95_score_empirical']} "
        f"P(|diff|>=2)={ps['p_identical_arms_differ_ge2']['primary_empirical_with_replacement']:.3f}",
        flush=True,
    )
    g = summary["gate"]
    print(f"[CL01] GATE: {g['verdict']} | {g['rule']}", flush=True)
    print(f"[CL01] GATE panel SDs: {g['panel_sd']} (threshold {GATE_SD_THRESHOLD})", flush=True)
    print("=" * 94, flush=True)

    out = {
        "audit": "CL-01_BO4_NULL_01",
        "schema": "soma.cl01.bo4_null.v1",
        "dry_run": False,
        "status": "completed",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "host": HOST_1P5B,
        "host_revision": {
            "model_commit_hash": host_commit,
            "tokenizer_commit_hash": tok_commit,
            "note": "W300 did not pin a revision; recorded here after from_pretrained.",
        },
        "device": {
            "name": gpu_name,
            "capability": list(torch.cuda.get_device_capability(0)),
            "dtype": str(dtype),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "cuda": torch.version.cuda,
            "peak_gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 3),
        },
        "host_state": {
            "description": "bare frozen 1.5B Q4_1 / O(1)-KV host; NO cartridge and NO adapter",
            "quantization": {
                "function": "quantize_spine_asym_4bit_inplace",
                "group_size": 64,
                "matrices_quantized": n_q4,
                "q4_group_16levels": True,
            },
            "o1_kv": {
                "class": "O1MaskWrapper",
                "sink": 4,
                "win": 128,
                "enabled_layers": o1_layers,
                "full_layers": full_layers,
                "n_layers": n_layers,
            },
            "cartridge": None,
            "adapter": None,
            "trainable_params": 0,
            "n_params": int(n_params),
        },
        "protocol": {
            "source": "docs/soma-journal/CL_01_BO4_NULL_DESIGN.md",
            "order": list(PANELS),
            "order_description": PANEL_ORDER_DESCRIPTION,
            "max_new_tokens": MAX_NEW_TOKENS,
            "greedy_do_sample": False,
            "bo4": {
                "definition": "greedy pass OR any of 3 fresh samples passes; samples generated only for greedy failures",
                "temperature": BO4_TEMPERATURE,
                "top_p": BO4_TOP_P,
                "num_return_sequences": BO4_NUM_RETURN_SEQUENCES,
            },
            "seeds": [int(s) for s in seeds],
            "seeds_are_pre_registered": list(seeds) == list(PRE_REGISTERED_SEEDS),
            "seed_scope": "one seed set once before the DSU->queue repeat (greedy uses no RNG)",
            "verifier": vinfo,
            "task_sources": preflight["task_sources"],
            "task_panel_lengths": {
                p: len(tasks[p][1]) for p in PANELS
            },
            "task_system_prompts": {p: tasks[p][0] for p in PANELS},
            "checkpoint_or_bundle_needed": False,
        },
        "preflight": preflight,
        "optional_keep_kill": preflight["optional_keep_kill"],
        "records": records,
        "summary": summary,
        "elapsed_s": round(time.time() - t0, 2),
        "notes": [
            "Same reused panels as the original skill-graph probe; this is a noise audit, not a fresh-holdout claim.",
            "Default --verifier w300 uses the W300-time verifier snapshot, not today's hardened verifier; use --verifier current for a separate sensitivity run.",
            "Optional wave-326 KEEP/KILL re-score is BLOCKED (see optional_keep_kill).",
        ],
    }
    _write_json(out_path, out)
    print(f"[CL01] WROTE {out_path} ({time.time() - t0:.1f}s total)", flush=True)


# ---------------------------------------------------------------------------
# CPU dry-run / self-test (no torch, no GPU, synthetic data only).
# ---------------------------------------------------------------------------


def _synthetic_records(seeds):
    """Generate synthetic booleans to exercise every summary code path."""
    rng = random.Random(20261220)
    p_dsu = [1.0, 0.95, 0.9, 0.8, 0.7, 0.5, 0.35, 0.2, 0.1, 0.02]
    p_qs = [1.0, 0.9, 0.85, 0.75, 0.6, 0.5, 0.4, 0.3, 0.15, 0.05]
    out = []
    for seed in seeds:
        rec = {"seed": int(seed), "panels": {}, "elapsed_s": 0.0}
        for panel, ps in (("dsu_graph_c99", p_dsu), ("queue_stack_c99", p_qs)):
            bo4 = [rng.random() < p for p in ps]
            # Synthetic greedy: first four tasks pass; the rest are Bo4-only.
            greedy = [i < 4 for i in range(10)]
            rec["panels"][panel] = {
                "greedy": greedy,
                "greedy_total": int(sum(greedy)),
                "bo4": bo4,
                "bo4_total": int(sum(bo4)),
                "bo4_pass_at": [0 if g else (1 if b else None)
                                for g, b in zip(greedy, bo4)],
                "samples_tried_per_task": [0 if g else 3 for g in greedy],
            }
        rec["pooled_bo4_total"] = sum(
            rec["panels"][p]["bo4_total"] for p in PANELS
        )
        out.append(rec)
    return out


def run_dry_run(args, seeds, out_path) -> None:
    preflight = preflight_state()
    print("[CL01][dry-run] BO4_NULL_01 synthetic self-test (NO torch, NO GPU, NO inference)", flush=True)
    print(f"[CL01][dry-run] seeds={len(seeds)} distinct={len(set(seeds)) == len(seeds)} "
          f"pre_registered={list(seeds) == list(PRE_REGISTERED_SEEDS)}", flush=True)
    print(f"[CL01][dry-run] task panel lengths via AST: {preflight['task_panel_lengths']}", flush=True)
    print(f"[CL01][dry-run] host locally cached: {preflight['host_model_local_cache_found']}", flush=True)
    print(f"[CL01][dry-run] verifier w300 snapshot present: "
          f"{preflight['verifier_files']['w300']['present']} "
          f"sha_match={preflight['verifier_files']['w300']['matches_expected']}", flush=True)
    print(f"[CL01][dry-run] optional KEEP/KILL: {preflight['optional_keep_kill']['status']}", flush=True)

    records = _synthetic_records(seeds)
    summary = summarize_records(records, seeds)

    checks = {}
    for panel in PANELS:
        s = summary["per_panel"][panel]
        tot = s["per_seed_bo4_totals"]
        checks[f"{panel}_histogram_sums_to_n"] = (
            sum(s["bo4_total_histogram"].values()) == len(tot)
        )
        checks[f"{panel}_freq_range"] = all(
            0.0 <= x <= 1.0 for x in s["per_task_bo4_pass_freq"]
        )
        checks[f"{panel}_mean_matches"] = abs(
            s["bo4_total_mean"] - sum(tot) / len(tot)
        ) < 1e-12
        p2 = s["p_identical_arms_differ_ge2"]
        checks[f"{panel}_p_range"] = (
            0.0 <= p2["primary_empirical_with_replacement"] <= 1.0
            and 0.0 <= p2["secondary_poisson_binomial_independent_tasks"] <= 1.0
        )
    # Degenerate distribution => SD 0 and P(|diff|>=2) 0.
    deg = [[True] * 4 + [False] * 6 for _ in range(len(seeds))]
    deg_summary = _panel_stats(deg, deg, 10)
    checks["degenerate_sd_zero"] = deg_summary["bo4_total_sd"] == 0.0
    checks["degenerate_p_zero"] = (
        deg_summary["p_identical_arms_differ_ge2"]["primary_empirical_with_replacement"] == 0.0
    )
    checks["task_lengths_ten"] = preflight["task_panel_lengths"] == {
        "dsu_graph_c99": 10, "queue_stack_c99": 10
    }
    checks["seeds_20_distinct"] = len(seeds) == 20 and len(set(seeds)) == 20
    checks["seeds_pre_registered"] = list(seeds) == list(PRE_REGISTERED_SEEDS)
    checks["old_seed_absent"] = 20261218 not in seeds
    checks["p_poisson_binomial_trivial"] = (
        abs(_p_diff_ge2_poisson_binomial([0.0] * 10)) < 1e-15
    )
    failed = [k for k, v in checks.items() if not v]
    if failed:
        raise SystemExit(f"[CL01][dry-run] SELF-TEST FAILED: {failed}")
    print(f"[CL01][dry-run] SELF-TEST PASS ({len(checks)} checks)", flush=True)
    for panel in PANELS:
        s = summary["per_panel"][panel]
        p2 = s["p_identical_arms_differ_ge2"]
        print(
            f"[CL01][dry-run] synthetic {panel}: mean={s['bo4_total_mean']:.3f} "
            f"sd={s['bo4_total_sd']:.3f} score95={s['interval95_score_empirical']} "
            f"P(|diff|>=2)={p2['primary_empirical_with_replacement']:.3f}",
            flush=True,
        )
    print(f"[CL01][dry-run] synthetic gate={summary['gate']['verdict']} "
          f"panel_sd={summary['gate']['panel_sd']}", flush=True)

    out = {
        "audit": "CL-01_BO4_NULL_01",
        "schema": "soma.cl01.bo4_null.v1",
        "dry_run": True,
        "warning": "SYNTHETIC SELF-TEST DATA — NOT AN EXPERIMENT RESULT",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "preflight": preflight,
        "summary": summary,
        "selftest": {
            "checks": checks,
            "n_checks_passed": len(checks),
            "seeds": list(seeds),
        },
    }
    _write_json(out_path, out)
    print(f"[CL01][dry-run] WROTE {out_path}", flush=True)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=None,
                    help=f"output JSON (default: {DEFAULT_OUT}; dry-run default: {DEFAULT_DRY_RUN_OUT})")
    ap.add_argument("--dry-run", action="store_true",
                    help="CPU synthetic self-test; no torch/GPU/model load")
    ap.add_argument("--state-check", action="store_true",
                    help="print local model/verifier/state availability as JSON and exit")
    ap.add_argument("--verifier", choices=["w300", "current"], default="w300",
                    help="w300 = pre-T1-03 snapshot (default; exact W300 path); "
                         "current = today's hardened soma_v2_engine verifier")
    ap.add_argument("--seeds", default=None,
                    help="comma-separated integer seed override (default: the 20 pre-registered seeds)")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    seeds = list(PRE_REGISTERED_SEEDS)
    if args.seeds:
        seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
        if len(seeds) < 2 or len(set(seeds)) != len(seeds):
            raise SystemExit("--seeds needs at least two distinct integers")
    if args.state_check:
        print(json.dumps(preflight_state(), indent=2))
        return 0
    if args.out:
        out_path = Path(args.out)
    elif args.dry_run:
        out_path = Path(DEFAULT_DRY_RUN_OUT)
    else:
        out_path = Path(DEFAULT_OUT)
    if args.dry_run:
        run_dry_run(args, seeds, out_path)
    else:
        run_gpu(args, seeds, out_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())

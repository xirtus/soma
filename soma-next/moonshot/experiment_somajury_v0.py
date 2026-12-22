#!/usr/bin/env python3
"""experiment_somajury_v0.py -- SomaJury v0 (independent-arbiter skill ensemble).

Design + pre-registration: docs/soma-journal/SOMAJURY_V0_DESIGN_2026-12-21.md

What this is
------------
A pre-registered *development pilot* of a genuinely new acceptance mechanism for hard
C tasks.  For every task in a frozen hard panel, TWO different v4.12 skill cartridges
(arm A = the family specialist, arm B = a semantically adjacent partner skill) each
produce ONE candidate implementation, independently (no context or feedback shared
between the arms).  The checker then builds a sealed battery of inputs -- SomaFuzz
boundary cases plus fresh-seed random cases -- that the generator never saw, and runs
both candidates on it.  A candidate is accepted only when:

  * at least one arm's candidate passes the task's canonical C99 harness
    (soma_v2_engine.verify_c99_fenced), AND
  * BOTH candidates are oracle-clean on the sealed battery (they agree with the
    independent SomaFuzz prompt-spec oracle on every battery case; hence they also
    agree with each other), AND
  * their per-case outputs are identical on every battery case.

A same-harness pass ALONE is never a win here.  The primary comparators, run on the
same panel with the same frozen generation protocol and equal-or-smaller budgets:

  B1  best single arm   : the better of arm A / arm B, ONE sampled candidate,
                           accept iff the canonical harness passes (status quo).
  B2  equal-budget retry: the same arm, budget of TWO samples: sample 1, and if the
                           harness rejects it, one feedback retry sample; accept iff
                           either harness passes.
  B3  same-gate single  : one arm, accept iff harness passes AND its sealed battery is
                           oracle-clean.  (diagnostic: isolates the oracle-battery gate
                           from the two-arm ensemble)
  B4  agreement-only    : both arms' candidates agree on the battery (no oracle
                           expectations), at least one passes the harness. (diagnostic)
  B5  no-harness jury   : both battery-oracle-clean, no harness requirement. (diagnostic)

The gate, the task panel, the arm pairs, the battery seed and the exact scoring are
frozen in this file and in the design note BEFORE any generation.  Until a fresh seed
replicates the result this is EXPLORATORY ONLY: the panel is built from already-consumed
Succession v0.1 / v0.2 tasks and can make no generalisation claim.

Usage
-----
  python3 experiment_somajury_v0.py --selftest      # pure-CPU logic/oracle tests
  python3 experiment_somajury_v0.py --dry-run       # CPU preflight (default; no torch)
  python3 experiment_somajury_v0.py --battery-reference-check   # CPU, ~1-3 min
  python3 experiment_somajury_v0.py --write-protocol /tmp/sj0_protocol.json
  python3 experiment_somajury_v0.py --yes-run-gpu   # the one pre-registered GPU pass

Without --yes-run-gpu nothing is generated and no model is loaded.  --yes-run-gpu
refuses to overwrite an existing results/prereg file (one pass only; no re-roll).
All inputs are read-only; this script never modifies an existing file.  All inputs are
resolved as flat siblings of this script (the T4 staging pattern).
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import importlib.util
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

# --------------------------------------------------------------------------- #
# Identity / schema
# --------------------------------------------------------------------------- #
EXPERIMENT = "somajury-v0"
EVALUATOR_VERSION = "somajury-v0/1.0.0"
SCHEMA = "soma.somajury.v0/1"
PREREG_SCHEMA = "soma.somajury.v0.preregistration/1"
POLICY_ID = "somajury-v0-dev"

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent

COHORTS = ("v01", "v02")
C_FAMILIES = ("math_int_c99", "matrix_c99", "graph_bfs_c99", "color_pixel_c99",
              "ringbuf_c99", "rle_hist_c99")
RUNG_RANK = {"base": 0, "invariant": 1, "coverage": 2, "silent_change": 3}
FAMILY_RANK = {f: i for i, f in enumerate(C_FAMILIES)}

TASKS_FILE = {"v01": "succession_v01_tasks.json", "v02": "succession_v02_tasks.json"}
LEDGER_FILE = {
    "v01": ".soma-colab-runtime/wave338-recovery/succession_v01_results.ledger.jsonl",
    "v02": ".soma-colab-runtime/wave338-recovery/succession_v02_results.ledger.jsonl",
}
BENCHMARK_FILENAME = "experiment_wave338_soma_v412_corrected_benchmark.py"
ENGINE_FILENAME = "soma_v2_engine.py"
SF0_FILENAME = "experiment_somafuzz_v0.py"
SF1_FILENAME = "experiment_somafuzz_v01_audit.py"
SF2_FILENAME = "experiment_somafuzz_v02_audit.py"

# Sealed-input battery (checker-chosen; never shown to the model).
SEAL_SEED_TEMPLATE = "somajury-v0-seal|20261221|{issue}|{variant}"
SEAL_N_RAND = 24
BATTERY_VERSION = "sj0-battery-v1"
EVAL_N_RAND = 80  # the published SomaFuzz audit corpus (seed 20261221)
TIMEOUT_S = 10.0
VALUE_MODES = ("clang_O2", "gcc15_O2")
SAN_MODE = "clang_san"

# Frozen generation protocol (v4.12 Stage-1 state, sampled, no router).
GEN_TEMPERATURE = 0.55
GEN_TOP_P = 0.92
GEN_SEED_BASE = 20261221
FEEDBACK_TAIL = (
    "\n\nPrevious attempt failed verification with:\n{err}\n\n"
    "Fix it. Output ONLY valid raw output with zero markdown fences."
)
HOST_1P5B = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
EXPECTED_N_ARMS = 44
EXPECTED_ARMS = (
    "bug", "rs_alg", "py_alg", "sql", "json", "math", "regex", "bash", "c99", "awk",
    "proto", "graph_dp", "num_c", "sed", "dsc", "repo_edit", "bit_c99", "ringbuf_c99",
    "vec_c99", "str_c99", "sort_c99", "toml_py", "crypto_c99", "matrix_c99",
    "stats_prob_c99", "hash_bloom_c99", "fixed_q16_c99", "endian_pack_c99",
    "interval_sched_c99", "arena_alloc_c99", "math_int_c99", "simd_swar_c99",
    "graph_bfs_c99", "codec_c99", "parse_lex_c99", "pid_ctrl_c99", "dsp_filter_c99",
    "physics_sim_c99", "queue_stack_c99", "color_pixel_c99", "dsu_graph_c99",
    "rle_hist_c99", "sparse_csr_c99", "img_conv_c99",
)

# Frozen arm pairs, chosen a priori for semantic relatedness and diversity.
# arm A = family specialist (also the family's v4.12 router skill); arm B = partner.
ARM_PAIR_BY_KIND = {
    "is_prime": ("math_int_c99", "bit_c99"),
    "sum_multiples": ("math_int_c99", "bit_c99"),
    "collatz": ("math_int_c99", "bit_c99"),
    "digit_sum": ("math_int_c99", "bit_c99"),
    "isqrt": ("math_int_c99", "bit_c99"),
    "boundary_sum": ("matrix_c99", "vec_c99"),  # border sum of a rows x cols matrix
    "matvec": ("matrix_c99", "vec_c99"),
    "diag_skew": ("matrix_c99", "vec_c99"),
    "prefix_sum": ("matrix_c99", "vec_c99"),
    "rotate": ("matrix_c99", "vec_c99"),
    "has_cycle": ("graph_bfs_c99", "dsu_graph_c99"),
    "count_reachable": ("graph_bfs_c99", "dsu_graph_c99"),
    "flood_fill": ("graph_bfs_c99", "dsu_graph_c99"),
    "bfs_farthest": ("graph_bfs_c99", "dsu_graph_c99"),
    "count_components": ("graph_bfs_c99", "dsu_graph_c99"),
    "pack_rgb565": ("color_pixel_c99", "img_conv_c99"),
    "alpha_blend": ("color_pixel_c99", "img_conv_c99"),
    "add_rgb888": ("color_pixel_c99", "img_conv_c99"),
    "checkerboard": ("color_pixel_c99", "img_conv_c99"),
    "luma": ("color_pixel_c99", "img_conv_c99"),
    "ringbuf_oldest_k_sum": ("ringbuf_c99", "queue_stack_c99"),
    "ringbuf_count_ge": ("ringbuf_c99", "queue_stack_c99"),
    "ringbuf_push_evict": ("ringbuf_c99", "queue_stack_c99"),
    "ringbuf_rotate": ("ringbuf_c99", "queue_stack_c99"),
    "ringbuf_at": ("ringbuf_c99", "queue_stack_c99"),
    "rle_encode_runs": ("rle_hist_c99", "codec_c99"),
    "rle_decode_runs": ("rle_hist_c99", "codec_c99"),
    "rle_longest_run": ("rle_hist_c99", "codec_c99"),
    "hist_lower_median": ("rle_hist_c99", "stats_prob_c99"),
    "hist_count_ge": ("rle_hist_c99", "stats_prob_c99"),
}

# Frozen input identities (sha256 of the files as read at design time).
EXPECTED_FILE_SHA256 = {
    "succession_v01_tasks.json":
        "1f88addc5093dd4135851bb336f7991d3f35af53a05072ebcbde4903fad46c0a",
    "succession_v02_tasks.json":
        "f671d389b38738035e7b1208a7de7d50edced860edeceed4c030b49845b1b393",
    "succession_v01_results.ledger.jsonl":
        "c9a7e3eccc8936b386d8ab81fdb54068555cfeae8e49d9e58abc5a28bb64b60a",
    "succession_v02_results.ledger.jsonl":
        "f2795836f966e71d74a31748888e05a13e7257afa2e3a2a04a94c665e2af74e7",
    BENCHMARK_FILENAME:
        "450571895658a5aa1a5def9357bd049b8f8470f993b61c0d3f9662e3013fbafa",
    ENGINE_FILENAME:
        "d89ac6e63c33b85d065ea7b38839fcc0a138607e65e3d7d34d8afb285d99bba5",
    SF0_FILENAME:
        "eedc364fcf731deb0b4ac6955e54e451878f401f9c67b180ef980917a513e1ab",
    SF1_FILENAME:
        "cd46a7ba37cd2a681bb68e7ca87b8219aebe88011098f43515db3f10964e6c0e",
    SF2_FILENAME:
        "10590b472aa5e88604395f38e7350d60030d9050f51146a1a461072dd0c09fb2",
}
EXPECTED_PANEL_COUNTS = {"v01": 28, "v02": 41, "total": 69}
EXPECTED_PANEL_SHA256 = "23238a31506cd297e8d39850000fd21358e76f35ea73017aef1f8a9d5dd86d2c"
EXPECTED_BATTERY_SHA256 = "f586b2e60f716fd0d6ea9af8e2c28143d03a2b33b300762d12c21d212970b226"
EXPECTED_N_BATTERY_CASES = 5949
EXPECTED_N_EVAL_CASES = 9705

DEFAULT_OUT = HERE / "somajury_v0_results.json"
DEFAULT_PREREG = HERE / "somajury_v0_prereg.json"

MAX_CLIP = 3000


# --------------------------------------------------------------------------- #
# Small stdlib helpers
# --------------------------------------------------------------------------- #
def utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_text(s: str) -> str:
    return sha256_bytes(s.encode("utf-8"))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def canonical_json_sha256(obj: Any) -> str:
    return sha256_bytes(canonical_json_bytes(obj))


def clip(s: Any, n: int = MAX_CLIP) -> str:
    s = "" if s is None else str(s)
    return s if len(s) <= n else s[:n] + "...[clipped]"


def atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def atomic_write_jsonl(path: Path, rows: Sequence[Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def log(msg: str) -> None:
    print(f"[SOMAJURY] {msg}", flush=True)


def git_state(start_dir: Path) -> Tuple[Optional[str], Optional[bool]]:
    try:
        p = subprocess.run(["git", "-C", str(start_dir), "rev-parse", "HEAD"],
                           capture_output=True, text=True, timeout=10)
        if p.returncode != 0:
            return None, None
        head = p.stdout.strip()
        s = subprocess.run(["git", "-C", str(start_dir), "status", "--porcelain"],
                           capture_output=True, text=True, timeout=10)
        return head, bool(s.stdout.strip())
    except Exception:  # noqa: BLE001
        return None, None


def wilson_interval(k: int, n: int, z: float = 1.959963984540054) -> Optional[List[float]]:
    if n <= 0:
        return None
    p = k / n
    den = 1.0 + z * z / n
    c = (p + z * z / (2 * n)) / den
    hw = z * ((p * (1 - p) + z * z / (4 * n)) / n) ** 0.5 / den
    return [round(max(0.0, c - hw), 4), round(min(1.0, c + hw), 4)]


def exact_mcnemar_one_sided(b: int, c: int) -> Optional[float]:
    """Exact one-sided McNemar: P(Bin(b+c, .5) >= b) where b is the wins of the first arm."""
    try:
        from math import comb
    except Exception:  # noqa: BLE001
        return None
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(comb(n, i) for i in range(b, n + 1))
    return round(tail / (2 ** n), 6)


# --------------------------------------------------------------------------- #
# SomaFuzz modules (read-only) and task-panel construction
# --------------------------------------------------------------------------- #
_SF_CACHE: Dict[str, Any] = {}


def load_somafuzz(flat_dir: Path):
    """Import the three read-only SomaFuzz audit modules exactly as the v0.2 audit does."""
    key = str(flat_dir.resolve())
    if key in _SF_CACHE:
        return _SF_CACHE[key]
    p = flat_dir.resolve() / SF2_FILENAME
    spec = importlib.util.spec_from_file_location("experiment_somafuzz_v02_audit", p)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot import {p}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["experiment_somafuzz_v02_audit"] = mod
    spec.loader.exec_module(mod)
    sf2 = mod
    sf1 = sf2.sfv1
    sf0 = sf2.sfv0
    _SF_CACHE[key] = (sf0, sf1, sf2)
    return sf0, sf1, sf2


def resolve_flat(args: argparse.Namespace) -> Path:
    return Path(args.flat_dir).expanduser().resolve() if args.flat_dir else HERE


def input_paths(flat_dir: Path) -> Dict[str, Path]:
    out = {"flat_dir": flat_dir}
    for coh in COHORTS:
        out[f"tasks_{coh}"] = flat_dir / TASKS_FILE[coh]
        out[f"ledger_{coh}"] = REPO / LEDGER_FILE[coh]
        if not out[f"ledger_{coh}"].exists():
            # staged flat layout: the ledger may sit beside the script
            out[f"ledger_{coh}"] = flat_dir / Path(LEDGER_FILE[coh]).name
    out["benchmark"] = flat_dir / BENCHMARK_FILENAME
    out["engine"] = flat_dir / ENGINE_FILENAME
    out["sf0"] = flat_dir / SF0_FILENAME
    out["sf1"] = flat_dir / SF1_FILENAME
    out["sf2"] = flat_dir / SF2_FILENAME
    # filename-keyed aliases (used by the hash manifest / info["inputs"])
    out[BENCHMARK_FILENAME] = out["benchmark"]
    out[ENGINE_FILENAME] = out["engine"]
    out[SF0_FILENAME] = out["sf0"]
    out[SF1_FILENAME] = out["sf1"]
    out[SF2_FILENAME] = out["sf2"]
    for coh in COHORTS:
        out[TASKS_FILE[coh]] = out[f"tasks_{coh}"]
        out[Path(LEDGER_FILE[coh]).name] = out[f"ledger_{coh}"]
    return out


def check_input_hashes(paths: Dict[str, Path]) -> List[str]:
    problems: List[str] = []
    for name in (SF0_FILENAME, SF1_FILENAME, SF2_FILENAME, BENCHMARK_FILENAME,
                 ENGINE_FILENAME, TASKS_FILE["v01"], TASKS_FILE["v02"],
                 Path(LEDGER_FILE["v01"]).name, Path(LEDGER_FILE["v02"]).name):
        p = paths.get(name)
        if p is None:
            continue
        if not p.exists():
            problems.append(f"missing input: {name} (looked at {p})")
            continue
        want = EXPECTED_FILE_SHA256.get(name)
        got = sha256_file(p)
        if want and got != want:
            problems.append(f"sha256 mismatch for {name}: got {got}, expected {want}")
    return problems


def _kind_maps(sf1, sf2) -> Tuple[Dict[str, str], Dict[str, str]]:
    return dict(sf1.ISSUE_KIND), dict(sf2.ISSUE_KIND)


def build_panel(flat_dir: Path) -> Dict[str, Any]:
    """Return the frozen DEV hard panel: all C tasks the v4.12 v0.1/v0.2 runs failed."""
    paths = input_paths(flat_dir)
    _, sf1, sf2 = load_somafuzz(flat_dir)
    kind_v01, kind_v02 = _kind_maps(sf1, sf2)
    tasks: List[dict] = []
    cohorts_info: Dict[str, Any] = {}
    for coh in COHORTS:
        doc = json.loads(paths[f"tasks_{coh}"].read_text(encoding="utf-8"))
        rows = [json.loads(l) for l in paths[f"ledger_{coh}"].read_text(encoding="utf-8").splitlines() if l.strip()]
        by_id = {t["task_id"]: t for t in doc["tasks"]}
        hard = [r for r in rows if r.get("family") in C_FAMILIES and int(r.get("pass", 0)) == 0]
        for r in hard:
            t = by_id[r["task_id"]]
            fam = t["family"]
            issue = t["issue_id"]
            kind = (kind_v01 if coh == "v01" else kind_v02)[issue]
            if kind not in ARM_PAIR_BY_KIND:
                raise KeyError(f"no frozen arm pair for kind {kind!r} ({coh} {issue})")
            a, b = ARM_PAIR_BY_KIND[kind]
            if a not in EXPECTED_ARMS or b not in EXPECTED_ARMS:
                raise KeyError(f"arm pair not in v4.12 ARMS: {a}, {b}")
            tasks.append({
                "cohort": coh,
                "task_id": t["task_id"],
                "issue_id": issue,
                "rung": t["rung"],
                "family": fam,
                "kind": kind,
                "variant": "silent" if t["rung"] == "silent_change" else "normal",
                "arm_a": a,
                "arm_b": b,
                "entry_function": t["entry_function"],
                "signature": t["signature"],
                "max_new_tokens": int(t["max_new_tokens"]),
                "prompt": t["prompt"],
                "system_prompt": t["system_prompt"],
                "harness_c": t["harness_c"],
                "reference_solution_c": t.get("reference_solution_c", ""),
            })
        cohorts_info[coh] = {
            "n_tasks_manifest": len(doc["tasks"]),
            "n_c_tasks": sum(1 for r in rows if r.get("family") in C_FAMILIES),
            "n_c_pass": sum(1 for r in rows if r.get("family") in C_FAMILIES and int(r.get("pass", 0)) == 1),
            "n_hard_selected": len(hard),
            "n_rungs": len({r["rung"] for r in hard}),
        }
    tasks.sort(key=lambda x: (COHORTS.index(x["cohort"]), FAMILY_RANK.get(x["family"], 9),
                              x["issue_id"], RUNG_RANK.get(x["rung"], 9)))
    fam_counts: Dict[str, int] = defaultdict(int)
    rung_counts: Dict[str, int] = defaultdict(int)
    for t in tasks:
        fam_counts[t["family"]] += 1
        rung_counts[t["rung"]] += 1
    return {
        "tasks": tasks,
        "cohorts": cohorts_info,
        "counts": {"total": len(tasks), "by_family": dict(sorted(fam_counts.items())),
                   "by_rung": dict(sorted(rung_counts.items()))},
        "panel_sha256": canonical_json_sha256(
            [[t["cohort"], t["task_id"], t["kind"], t["arm_a"], t["arm_b"]] for t in tasks]),
        "frame_sha256": canonical_json_sha256(
            [[t["cohort"], t["task_id"], t["prompt"], t["system_prompt"], t["harness_c"]]
             for t in tasks]),
    }


def corpus_key(t: dict) -> str:
    return f"{t['cohort']}:{t['issue_id']}:{t['variant']}"


def _jsonable(x: Any) -> Any:
    if isinstance(x, tuple):
        return [_jsonable(v) for v in x]
    if isinstance(x, list):
        return [_jsonable(v) for v in x]
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    return x


def build_sealed_battery(panel: Dict[str, Any], flat_dir: Path) -> Dict[str, Any]:
    """Build the checker-chosen sealed battery and the fixed published evaluation corpus.

    Battery per (cohort, issue, variant): make_cases(kind, variant, fresh-seed rng, 24)
    = the generator's full boundary block + 24 fresh random cases.  Fresh seed is the
    frozen SEAL_SEED_TEMPLATE; never shown in a prompt.
    Evaluation corpus per task: the published SomaFuzz v0.1/v0.2 corpus
    (make_cases(..., random.Random("20261221:issue:variant"), 80)), i.e. the exact
    corpus used by the SomaFuzz audits.
    """
    sf0, sf1, sf2 = load_somafuzz(flat_dir)
    paths = input_paths(flat_dir)
    corpora: Dict[str, Dict[str, Any]] = {}
    views: Dict[str, Dict[str, Any]] = {}
    # eval task objects are built once per cohort (all tasks; fast)
    eval_all: Dict[str, Dict[str, Any]] = {}
    for coh in COHORTS:
        doc = json.loads(paths[f"tasks_{coh}"].read_text(encoding="utf-8"))
        eval_all[coh] = (sf1 if coh == "v01" else sf2).build_tasks(doc, EVAL_N_RAND)

    for t in panel["tasks"]:
        ck = corpus_key(t)
        mod = sf1 if t["cohort"] == "v01" else sf2
        ev = eval_all[t["cohort"]][t["task_id"]]
        if ck not in corpora:
            rng = random.Random(SEAL_SEED_TEMPLATE.format(issue=t["issue_id"], variant=t["variant"]))
            battery = mod.make_cases(t["kind"], t["variant"], rng, SEAL_N_RAND)
            # Every battery case must be accepted by the prompt-spec oracle (no ORACLE_ERROR).
            for args, _tag in battery:
                mod.oracle(t["kind"], t["variant"], args)  # raises if the generator is invalid
            battery_args = {repr(a) for a, _tg in battery}
            eval_args = {repr(a) for a, _tg in ev.cases}
            corpora[ck] = {
                "cohort": t["cohort"], "issue_id": t["issue_id"], "variant": t["variant"],
                "kind": t["kind"],
                "battery_cases": battery,
                "battery_text": sf0.cases_to_text(battery),
                "eval_text": sf0.cases_to_text(ev.cases),
                "n_battery": len(battery),
                "n_battery_boundary": sum(1 for _a, tg in battery if tg != "rand"),
                "n_battery_rand": sum(1 for _a, tg in battery if tg == "rand"),
                "n_eval": len(ev.cases),
                "n_overlap_args": len(battery_args & eval_args),
                "battery_sha256": canonical_json_sha256([
                    [_jsonable(a), tg] for a, tg in battery]),
            }
        c = corpora[ck]
        # Driver body / prototype differ per rung (baseline entry function names can
        # differ, e.g. SX1-06: flood_fill_area vs region_area) so the AuditTask view
        # MUST be built per task, sharing only the case list per corpus.
        views[t["task_id"]] = {
            "task_id": t["task_id"], "cohort": t["cohort"], "corpus_key": ck,
            "battery_task": dataclasses.replace(ev, cases=c["battery_cases"]),
            "eval_task": ev,
            "battery_text": c["battery_text"], "eval_text": c["eval_text"],
        }
    # Deterministic global manifest for the commitment.
    manifest = {
        "schema": "soma.somajury.v0.battery/" + BATTERY_VERSION,
        "seal_seed_template": SEAL_SEED_TEMPLATE,
        "seal_n_rand": SEAL_N_RAND,
        "eval_n_rand": EVAL_N_RAND,
        "corpora": {
            ck: {
                "kind": c["kind"], "cohort": c["cohort"], "issue_id": c["issue_id"],
                "variant": c["variant"],
                "battery_sha256": c["battery_sha256"], "n_battery": c["n_battery"],
                "n_battery_boundary": c["n_battery_boundary"],
                "n_battery_rand": c["n_battery_rand"],
                "n_eval": c["n_eval"], "n_overlap_args": c["n_overlap_args"],
            } for ck, c in sorted(corpora.items())
        },
    }
    return {"corpora": corpora, "views": views, "manifest": manifest,
            "battery_sha256": canonical_json_sha256(manifest)}


def corpus_hashes(battery: Dict[str, Any]) -> Dict[str, str]:
    return {ck: c["battery_sha256"] for ck, c in sorted(battery["corpora"].items())}


# --------------------------------------------------------------------------- #
# Acceptance rules (pure boolean logic; unit-tested by --selftest)
# --------------------------------------------------------------------------- #
def pick_jury_candidate(hA: bool, hB: bool) -> Optional[str]:
    """Pre-registered tie rule: arm A's candidate when both pass the harness."""
    if hA:
        return "A"
    if hB:
        return "B"
    return None


def jury_primary_accept(hA: bool, hB: bool, agree: bool,
                        clean_bat_a: bool, clean_bat_b: bool) -> bool:
    """SomaJury v0 primary acceptance (SJ-O): harness pass on some arm, both battery
    oracle-clean and the two candidates' sealed-battery outputs identical."""
    return bool((hA or hB) and clean_bat_a and clean_bat_b and agree)


def jury_agree_only_accept(hA: bool, hB: bool, agree: bool) -> bool:
    """SJ-A (diagnostic): agreement on the sealed battery only, no oracle expectations."""
    return bool((hA or hB) and agree)


def samegate_single_accept(h: bool, clean_bat: bool) -> bool:
    """B3 diagnostic: one arm, harness pass AND its sealed battery oracle-clean."""
    return bool(h and clean_bat)


def jury_no_harness_accept(agree: bool, clean_bat_a: bool, clean_bat_b: bool) -> bool:
    """B5 diagnostic: both battery-oracle-clean; official harness not required."""
    return bool(agree and clean_bat_a and clean_bat_b)


# --------------------------------------------------------------------------- #
# Candidate evaluation over a case corpus (battery or full audit corpus)
# --------------------------------------------------------------------------- #
def _safe_tag(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", s)[:80]


def evaluate_candidate_cases(task: Any, code: str, cases_text: str,
                             modes: Sequence[Any], tmp_root: Path,
                             timeout_s: float, tag: str = "cand") -> dict:
    """Compile + run one candidate over ``task.cases`` in every mode.

    Mirrors the verdict semantics of experiment_somafuzz_v01_audit.evaluate_code,
    but also keeps a sha256 signature of the full output vector per value mode so
    that two candidates' outputs can be compared for agreement.  A value mode is
    'complete' only when the candidate compiled, exited 0, answered every case,
    did not time out and did not leave driver tokens unconsumed.
    """
    sf0, _sf1, _sf2 = _SF_CACHE_CURRENT
    code_sha = sha256_text(code)
    safe = _safe_tag(f"{task.task_id}__{tag}__{code_sha[:10]}")
    cdir = tmp_root / safe
    mode_states: Dict[str, dict] = {}
    for mode in modes:
        mode_states[mode.name] = sf0.run_candidate_mode(
            task, code, cases_text, mode, cdir / mode.name, timeout_s=timeout_s)

    value_fail_indices: set = set()
    fail_examples: Dict[int, dict] = {}
    oracle_errors: List[dict] = []
    crashes: List[dict] = []
    timeouts: List[dict] = []
    san_hits: List[dict] = []
    output_sigs: Dict[str, Optional[str]] = {}
    value_complete: Dict[str, bool] = {}

    for name, st in mode_states.items():
        if not st.get("compiled"):
            if not name.endswith("_san"):
                value_complete[name] = False
                output_sigs[name] = None
            continue
        got = st.pop("_got", {})
        begun = st.pop("_begun", [])
        is_san = name.endswith("_san")
        if not is_san:
            complete = bool(not st.get("timed_out") and st.get("exit_code") == 0
                            and st.get("answered") == len(task.cases)
                            and not st.get("unconsumed_tokens"))
            value_complete[name] = complete
            if complete:
                vec = [list(got[i]) for i in range(len(task.cases))]
                output_sigs[name] = sha256_text(
                    json.dumps(vec, separators=(",", ":"), ensure_ascii=False))
            else:
                output_sigs[name] = None
        for idx in sorted(got):
            if idx >= len(task.cases):
                continue
            args, ctag = task.cases[idx]
            ok, msg = task.check(args, got[idx])
            if ok:
                continue
            if msg.startswith("ORACLE_ERROR"):
                oracle_errors.append({"idx": idx, "mode": name, "msg": clip(msg, 400)})
                continue
            if is_san:
                continue
            value_fail_indices.add(idx)
            if idx not in fail_examples:
                try:
                    exp = list(_oracle_of(task, args))
                except Exception:  # noqa: BLE001
                    exp = None
                fail_examples[idx] = {
                    "idx": idx, "tag": ctag, "args": _jsonable(args),
                    "expected": _jsonable(exp), "got": _jsonable(list(got[idx])),
                    "modes": [name],
                }
            else:
                fail_examples[idx]["modes"].append(name)
        if is_san:
            if st.get("sanitizer_hit"):
                report = ""
                for ln in (st.get("stderr_tail") or "").splitlines():
                    if any(m in ln for m in sf0.SAN_MARKERS):
                        report = ln.strip()
                        break
                san_hits.append({
                    "mode": name, "case_index": begun[-1] if begun else st.get("last_begin"),
                    "report": clip(report, 500), "exit_code": st.get("exit_code"),
                    "timed_out": bool(st.get("timed_out")),
                })
            continue
        if st.get("timed_out"):
            lb = st.get("last_begin")
            timeouts.append({
                "mode": name, "case_index": lb,
                "tag": (task.cases[lb][1] if lb is not None and 0 <= lb < len(task.cases) else None),
                "answered": st.get("answered"),
            })
        elif st.get("exit_code") not in (0, None):
            crashes.append({"mode": name, "exit_code": st.get("exit_code"),
                            "case_index": st.get("last_begin"),
                            "stderr_tail": clip(st.get("stderr_tail"), 400)})
        elif st.get("answered", 0) != len(task.cases):
            crashes.append({"mode": name, "exit_code": st.get("exit_code"),
                            "case_index": st.get("last_begin"),
                            "answered": st.get("answered"), "expected": len(task.cases),
                            "stderr_tail": clip(st.get("stderr_tail"), 400)})

    compiled_value = any(bool(st.get("compiled")) for nm, st in mode_states.items()
                         if not nm.endswith("_san"))
    compiled_san = any(bool(st.get("compiled")) for nm, st in mode_states.items()
                       if nm.endswith("_san"))
    any_timeout = bool(timeouts)
    any_crash = bool(crashes)
    any_san = bool(san_hits)

    if not compiled_value and not compiled_san:
        verdict = "COMPILE_FAIL"
    elif value_fail_indices:
        verdict = "VALUE_WRONG"
    elif any_timeout:
        verdict = "TIMEOUT"
    elif any_crash or not compiled_value:
        verdict = "CRASH_OR_INCOMPLETE"
    elif any_san:
        verdict = "SANITIZER_ONLY"
    else:
        verdict = "CLEAN"

    unconsumed_modes = [nm for nm, st in mode_states.items() if st.get("unconsumed_tokens")]
    if unconsumed_modes:
        verdict = "DRIVER_TOKEN_MISMATCH"

    for st in mode_states.values():
        for k in ("stdout_tail", "stderr_tail"):
            if k in st and not st.get(k):
                del st[k]

    rec = {
        "task_id": task.task_id,
        "kind": task.kind,
        "variant": task.variant,
        "role": tag,
        "text_sha256": code_sha,
        "n_cases": len(task.cases),
        "verdict": verdict,
        "value_wrong": bool(value_fail_indices),
        "value_fail_count": len(value_fail_indices),
        "value_failure_examples": [fail_examples[i] for i in sorted(value_fail_indices)[:3]],
        "timeouts": timeouts[:3],
        "crashes": crashes[:3],
        "sanitizer_hits": san_hits[:3],
        "oracle_errors": oracle_errors[:3],
        "compiled_value": compiled_value,
        "compiled_san": compiled_san,
        "unconsumed_token_modes": unconsumed_modes,
        "value_complete": value_complete,
        "output_signatures": output_sigs,
    }
    return rec


def _oracle_of(task: Any, args: tuple):
    """The v0.2 audit oracle dispatches both the inherited v0.1 kinds and its new kinds
    (sfv1.oracle is monkey-patched to sfv2.oracle on import)."""
    return _SF_CACHE_CURRENT[2].oracle(task.kind, task.variant, args)


_SF_CACHE_CURRENT: Tuple[Any, Any, Any] = (None, None, None)


def set_current_sf(flat_dir: Path) -> Tuple[Any, Any, Any]:
    global _SF_CACHE_CURRENT
    sf0, sf1, sf2 = load_somafuzz(flat_dir)
    _SF_CACHE_CURRENT = (sf0, sf1, sf2)
    return sf0, sf1, sf2


def agreement_between(rec_a: dict, rec_b: dict) -> bool:
    """True iff both candidates completed both value modes with identical outputs."""
    if not rec_a.get("compiled_value") or not rec_b.get("compiled_value"):
        return False
    for name in VALUE_MODES:
        if not rec_a.get("value_complete", {}).get(name):
            return False
        if not rec_b.get("value_complete", {}).get(name):
            return False
        sa = rec_a.get("output_signatures", {}).get(name)
        sb = rec_b.get("output_signatures", {}).get(name)
        if not sa or not sb or sa != sb:
            return False
    return True


def battery_summary(rec: dict) -> dict:
    """Small serializable view of a battery evaluation for the results JSON."""
    return {
        "verdict": rec["verdict"], "value_wrong": rec["value_wrong"],
        "value_fail_count": rec["value_fail_count"],
        "value_failure_examples": rec["value_failure_examples"],
        "timeouts": rec["timeouts"], "crashes": rec["crashes"],
        "sanitizer_hits": rec["sanitizer_hits"], "oracle_errors": rec["oracle_errors"],
        "compiled_value": rec["compiled_value"], "compiled_san": rec["compiled_san"],
        "value_complete": rec["value_complete"],
        "output_signatures": rec["output_signatures"],
        "unconsumed_token_modes": rec["unconsumed_token_modes"],
    }


# --------------------------------------------------------------------------- #
# Compilers / modes
# --------------------------------------------------------------------------- #
def compiler_report() -> Dict[str, Any]:
    return {
        "clang": shutil.which("clang"),
        "gcc-15": shutil.which("gcc-15"),
        "cc": shutil.which("cc"),
    }


# --------------------------------------------------------------------------- #
# Preflight / dry run (pure CPU; never imports torch)
# --------------------------------------------------------------------------- #
def preflight(flat_dir: Path, args: argparse.Namespace) -> Tuple[Dict[str, Any], List[str]]:
    problems: List[str] = []
    paths = input_paths(flat_dir)
    problems += check_input_hashes(paths)
    if problems:
        return {"schema": SCHEMA + ".preflight", "flat_dir": str(flat_dir)}, problems

    sf0, sf1, sf2 = set_current_sf(flat_dir)
    panel = build_panel(flat_dir)
    battery = build_sealed_battery(panel, flat_dir)

    counts = panel["counts"]
    if counts["total"] != EXPECTED_PANEL_COUNTS["total"]:
        problems.append(f"panel size {counts['total']} != {EXPECTED_PANEL_COUNTS['total']}")
    for coh in COHORTS:
        if panel["cohorts"][coh]["n_hard_selected"] != EXPECTED_PANEL_COUNTS[coh]:
            problems.append(f"panel {coh} size {panel['cohorts'][coh]['n_hard_selected']} "
                            f"!= {EXPECTED_PANEL_COUNTS[coh]}")
    if EXPECTED_PANEL_SHA256 and panel["panel_sha256"] != EXPECTED_PANEL_SHA256:
        problems.append(f"panel sha256 {panel['panel_sha256']} != frozen {EXPECTED_PANEL_SHA256}")
    if EXPECTED_BATTERY_SHA256 and battery["battery_sha256"] != EXPECTED_BATTERY_SHA256:
        problems.append(f"battery sha256 {battery['battery_sha256']} != frozen "
                        f"{EXPECTED_BATTERY_SHA256}")

    n_bat_corpora = len(battery["corpora"])
    n_bat_distinct = sum(c["n_battery"] for c in battery["corpora"].values())
    n_bat_task = sum(battery["corpora"][corpus_key(t)]["n_battery"] for t in panel["tasks"])
    n_eval_distinct = sum(c["n_eval"] for c in battery["corpora"].values())
    n_eval_task = sum(battery["corpora"][corpus_key(t)]["n_eval"] for t in panel["tasks"])
    n_overlap = sum(c["n_overlap_args"] for c in battery["corpora"].values())
    n_overlap_task = sum(battery["corpora"][corpus_key(t)]["n_overlap_args"]
                         for t in panel["tasks"])
    if EXPECTED_N_BATTERY_CASES and n_bat_task != EXPECTED_N_BATTERY_CASES:
        problems.append(f"battery task-case total {n_bat_task} != {EXPECTED_N_BATTERY_CASES}")
    if EXPECTED_N_EVAL_CASES and n_eval_task != EXPECTED_N_EVAL_CASES:
        problems.append(f"eval task-case total {n_eval_task} != {EXPECTED_N_EVAL_CASES}")

    comps = compiler_report()
    if not comps["clang"]:
        problems.append("clang not on PATH (SomaFuzz value/sanitizer builds need it)")
    if not comps["gcc-15"]:
        problems.append("gcc-15 not on PATH (SomaFuzz GCC value build needs it)")

    arms_used = sorted({a for t in panel["tasks"] for a in (t["arm_a"], t["arm_b"])})
    for a in arms_used:
        if a not in EXPECTED_ARMS:
            problems.append(f"arm {a!r} is not one of the 44 v4.12 arms")

    out_path = Path(args.out).expanduser().resolve() if getattr(args, "out", None) else None
    prereg_path = Path(args.prereg).expanduser().resolve() if getattr(args, "prereg", None) else None
    if out_path and out_path.exists():
        problems.append(f"--out already exists: {out_path} (one pass only; refusing to overwrite)")
    if prereg_path and prereg_path.exists():
        problems.append(f"--prereg already exists: {prereg_path}")

    per_cohort = {}
    for coh in COHORTS:
        ids = [t["task_id"] for t in panel["tasks"] if t["cohort"] == coh]
        cks = sorted({corpus_key(t) for t in panel["tasks"] if t["cohort"] == coh})
        per_cohort[coh] = {
            "n_tasks": len(ids),
            "task_ids": ids,
            "n_corpora": len(cks),
            "n_battery_task_cases": sum(battery["corpora"][corpus_key(t)]["n_battery"]
                                        for t in panel["tasks"] if t["cohort"] == coh),
            "n_eval_task_cases": sum(battery["corpora"][corpus_key(t)]["n_eval"]
                                     for t in panel["tasks"] if t["cohort"] == coh),
        }

    inputs = {}
    for name in (SF0_FILENAME, SF1_FILENAME, SF2_FILENAME, BENCHMARK_FILENAME,
                 ENGINE_FILENAME, TASKS_FILE["v01"], TASKS_FILE["v02"],
                 Path(LEDGER_FILE["v01"]).name, Path(LEDGER_FILE["v02"]).name):
        p = paths[name]
        inputs[name] = {"path": str(p), "sha256": sha256_file(p)}
    try:
        script_sha = sha256_file(Path(__file__).resolve())
    except Exception:  # noqa: BLE001
        script_sha = None

    info: Dict[str, Any] = {
        "schema": SCHEMA + ".preflight",
        "experiment": EXPERIMENT,
        "evaluator_version": EVALUATOR_VERSION,
        "checked_utc": utcnow(),
        "flat_dir": str(flat_dir),
        "script": {"path": str(Path(__file__).resolve()), "sha256": script_sha},
        "inputs": inputs,
        "panel": {
            "counts": counts,
            "cohorts": panel["cohorts"],
            "panel_sha256": panel["panel_sha256"],
            "frame_sha256": panel["frame_sha256"],
            "per_cohort": per_cohort,
            "definition": "all C tasks in Succession v0.1/v0.2 whose frozen v4.12 ledger row has pass==0",
            "exploratory_only": True,
        },
        "battery": {
            "version": BATTERY_VERSION,
            "seal_seed_template": SEAL_SEED_TEMPLATE,
            "seal_n_rand": SEAL_N_RAND,
            "eval_n_rand": EVAL_N_RAND,
            "sha256": battery["battery_sha256"],
            "n_corpora": n_bat_corpora,
            "n_battery_cases_distinct": n_bat_distinct,
            "n_battery_cases_task_total": n_bat_task,
            "n_eval_cases_distinct": n_eval_distinct,
            "n_eval_cases_task_total": n_eval_task,
            "n_overlap_args_distinct": n_overlap,
            "n_overlap_args_task_total": n_overlap_task,
            "overlap_note": ("battery boundary inputs are the generator's deterministic boundary "
                             "block and overlap the published audit corpus; the 24 fresh random "
                             "cases per corpus use a new seed and are not in the audit corpus"),
            "corpus_manifest": battery["manifest"]["corpora"],
        },
        "arms": {"pairs_by_kind": ARM_PAIR_BY_KIND, "arms_used": arms_used,
                 "n_arms_used": len(arms_used)},
        "compilers": comps,
        "outputs": {"out": str(out_path) if out_path else None,
                    "prereg": str(prereg_path) if prereg_path else None,
                    "out_exists": bool(out_path and out_path.exists()),
                    "prereg_exists": bool(prereg_path and prereg_path.exists())},
    }
    return info, problems


def _print_preflight(info: Dict[str, Any], problems: List[str], json_mode: bool) -> None:
    if json_mode:
        print(json.dumps({"info": info, "problems": problems}, ensure_ascii=False, indent=1))
        return
    print("=" * 88)
    print("SomaJury v0 -- CPU PREFLIGHT / DRY RUN (no --yes-run-gpu: nothing was generated)")
    print("=" * 88)
    print(f"flat dir: {info.get('flat_dir')}")
    print(f"script sha256: {info.get('script', {}).get('sha256')}")
    for name, meta in (info.get("inputs") or {}).items():
        print(f"  input {name:<58} {meta['sha256'][:16]}...")
    p = info.get("panel", {})
    if p:
        print(f"panel: {p['counts']['total']} hard C tasks (v01={p['cohorts']['v01']['n_hard_selected']}, "
              f"v02={p['cohorts']['v02']['n_hard_selected']})  sha256={p['panel_sha256']}")
        print(f"  by family: {p['counts']['by_family']}")
        print(f"  by rung:   {p['counts']['by_rung']}")
    b = info.get("battery", {})
    if b:
        print(f"sealed battery: sha256={b['sha256']}  corpora={b['n_corpora']} "
              f"cases(task total)={b['n_battery_cases_task_total']} "
              f"distinct={b['n_battery_cases_distinct']}")
        print(f"  eval corpus: task total={b['n_eval_cases_task_total']} distinct={b['n_eval_cases_distinct']}; "
              f"boundary overlap args distinct={b['n_overlap_args_distinct']}")
    a = info.get("arms", {})
    if a:
        print(f"arms used ({a['n_arms_used']}): {a['arms_used']}")
    print(f"compilers: {info.get('compilers')}")
    print(f"outputs: {info.get('outputs')}")
    if problems:
        print(f"PREFLIGHT PROBLEMS ({len(problems)}):")
        for x in problems:
            print("  -", x)
        print("PREFLIGHT_FAILED")
    else:
        print("PREFLIGHT_OK")


def write_protocol(info: Dict[str, Any], out_path: Path) -> None:
    """Write the frozen protocol commitment (panel, battery hash, arm pairs, gate)."""
    protocol = {
        "schema": SCHEMA + ".protocol/1",
        "experiment": EXPERIMENT,
        "evaluator_version": EVALUATOR_VERSION,
        "written_utc": utcnow(),
        "status": "DESIGN_ONLY_EXPLORATORY_DEV_PILOT",
        "exploratory_only": True,
        "generalisation_claim": False,
        "panel_sha256": info["panel"]["panel_sha256"],
        "frame_sha256": info["panel"]["frame_sha256"],
        "panel_counts": info["panel"]["counts"],
        "per_cohort": info["panel"]["per_cohort"],
        "battery_sha256": info["battery"]["sha256"],
        "battery": {k: info["battery"][k] for k in (
            "version", "seal_seed_template", "seal_n_rand", "eval_n_rand", "n_corpora",
            "n_battery_cases_distinct", "n_battery_cases_task_total",
            "n_eval_cases_distinct", "n_eval_cases_task_total",
            "n_overlap_args_distinct", "n_overlap_args_task_total")},
        "arms_pairs_by_kind": ARM_PAIR_BY_KIND,
        "generation": {
            "host": HOST_1P5B, "decode": "sampled", "temperature": GEN_TEMPERATURE,
            "top_p": GEN_TOP_P, "max_new_tokens": "task.max_new_tokens (220 for all C tasks)",
            "seed_base": GEN_SEED_BASE,
            "carts": "frozen v4.12 reconstructed bundle; prepared by benchmark.prepare_cascade",
            "router": "none: the arm pair is fixed per issue kind",
            "budget_per_task": {"single_arm": 1, "retry": 2, "jury": 2},
            "retry": "same arm, prompt + harness-error feedback, T=0.55 top_p=0.92, n=1",
        },
        "acceptance": {
            "SJ-O_primary": "agree on sealed battery AND both battery-oracle-clean AND at least one harness pass",
            "SJ-A_diagnostic": "agree on sealed battery AND at least one harness pass (no oracle expectations)",
            "B3_samegate": "one arm: harness pass AND its sealed battery oracle-clean",
            "B5_no_harness": "both battery-oracle-clean AND agree (harness not required)",
            "candidate_tiebreak": "arm A if hA, else arm B if hB",
        },
        "gate_dev": GATE_DOC,
        "fresh_replication_required": FRESH_REPLICATION_REQUIRED,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(out_path, protocol)


GATE_DOC = {
    "primary_metric": "oracle_clean_solves = # tasks whose accepted answer is CLEAN on the full SomaFuzz audit corpus (verdict==CLEAN)",
    "false_accept": "accepted but full-audit verdict != CLEAN",
    "pass_if_all": [
        "clean(SJ-O) > clean(single_A) and > clean(single_B)   [best single arm, harness gate]",
        "clean(SJ-O) > clean(retry_A) and > clean(retry_B)    [equal-budget retry, harness gate]",
        "clean(SJ-O) > clean(samegate_A) and > clean(samegate_B)  [same sealed-battery gate, one arm: ensemble attribution]",
        "false_accept(SJ-O) <= min(false_accept over single_A, single_B, retry_A, retry_B)  [no extra false accepts]",
    ],
    "otherwise": "KILL / NO-GO for SomaJury v0 at this budget",
    "exploratory": "development panel is consumed v0.1/v0.2 tasks: no generalisation claim; PASS only unlocks a fresh replication",
}

FRESH_REPLICATION_REQUIRED = {
    "needed_for_any_claim": True,
    "min_tasks": 30,
    "requirements": [
        "newly minted oracle-labelled C tasks (new seed, new issues; no v0.1/v0.2 task text copied)",
        "frozen before generation: manifest hash, arm pairs, battery seed + battery hash, gate",
        "checker-chosen sealed battery built at mint time from an independent prompt-spec oracle; never shown to the model",
        "same protocol/gate; additionally clean(SJ-O) - max(clean single, clean retry) >= 3, and exact one-sided McNemar p <= 0.05",
        "no extra false accepts: false_accept(SJ-O) <= every baseline false accepts",
    ],
    "prior_outcomes": "consumed v0.1/v0.2 tasks are allowed only as this exploratory dev pilot",
}


# --------------------------------------------------------------------------- #
# CPU reference validation of the sealed battery (optional preflight stage)
# --------------------------------------------------------------------------- #
def battery_reference_check(flat_dir: Path, limit: Optional[int] = None) -> Dict[str, Any]:
    """Run every panel task's reference_solution_c through the sealed battery.

    This is a false-rejection sanity check of the checker-chosen battery, not part of
    the SomaJury gate.  Expected: all references CLEAN (known v0.2 reference defect
    SX2-01/base|invariant|coverage is not in the hard panel).
    """
    sf0, sf1, sf2 = set_current_sf(flat_dir)
    panel = build_panel(flat_dir)
    battery = build_sealed_battery(panel, flat_dir)
    modes = sf0.discover_modes(include_gcc15=True)
    tmp = Path(tempfile.mkdtemp(prefix="somajury_refcheck_"))
    out: List[dict] = []
    try:
        tasks = panel["tasks"][:limit] if limit else panel["tasks"]
        for k, t in enumerate(tasks, 1):
            v = battery["views"][t["task_id"]]
            code = sf0.candidate_code(t["reference_solution_c"])
            rec = evaluate_candidate_cases(v["battery_task"], code, v["battery_text"],
                                           modes, tmp, TIMEOUT_S, tag="ref")
            small = {"task_id": t["task_id"], "verdict": rec["verdict"],
                     "value_fail_count": rec["value_fail_count"],
                     "value_failure_examples": rec["value_failure_examples"][:1],
                     "crashes": rec["crashes"][:1], "timeouts": rec["timeouts"][:1],
                     "sanitizer_hits": rec["sanitizer_hits"][:1]}
            out.append(small)
            print(f"[{k}/{len(tasks)}] REF {t['task_id']:<22} {rec['verdict']}"
                  f" vf={rec['value_fail_count']}", flush=True)
    finally:
        if not os.environ.get("SOMAJURY_KEEP_TMP"):
            shutil.rmtree(tmp, ignore_errors=True)
    clean = sum(1 for r in out if r["verdict"] == "CLEAN")
    return {"schema": SCHEMA + ".battery_reference_check/1", "checked_utc": utcnow(),
            "battery_sha256": battery["battery_sha256"], "n": len(out),
            "n_clean": clean, "n_not_clean": len(out) - clean,
            "records": out}


# --------------------------------------------------------------------------- #
# Selftest (pure CPU)
# --------------------------------------------------------------------------- #
def selftest(flat_dir: Path) -> int:
    checks: List[Tuple[str, bool, str]] = []

    def ck(name: str, cond: bool, detail: str = "") -> None:
        checks.append((name, bool(cond), detail))

    # 1. acceptance truth table -------------------------------------------------
    ck("jury_primary accepts harness+agree+clean", jury_primary_accept(True, False, True, True, True))
    ck("jury_primary rejects harness-only", not jury_primary_accept(True, False, True, False, False))
    ck("jury_primary rejects disagree", not jury_primary_accept(True, True, False, True, True))
    ck("jury_primary rejects both fail harness", not jury_primary_accept(False, False, True, True, True))
    ck("jury_primary accepts B-only harness", jury_primary_accept(False, True, True, True, True))
    ck("agree_only accepts agree+harness", jury_agree_only_accept(True, False, True))
    ck("agree_only rejects harness-only", not jury_agree_only_accept(True, False, False))
    ck("agree_only rejects both harness fail", not jury_agree_only_accept(False, False, True))
    ck("samegate_single needs both", samegate_single_accept(True, True)
       and not samegate_single_accept(True, False) and not samegate_single_accept(False, True))
    ck("no_harness needs both clean", jury_no_harness_accept(True, True, True)
       and not jury_no_harness_accept(True, True, False))
    ck("tie rule prefers A", pick_jury_candidate(True, True) == "A"
       and pick_jury_candidate(False, True) == "B" and pick_jury_candidate(False, False) is None)
    _fl = {"hA": True, "hB": False, "hA_retry": False, "hB_retry": True,
           "clean_bat_A": True, "clean_bat_B": False, "agree": False}
    _pk = {"A": "A", "B": "B", "A_retry": "A_retry", "B_retry": "B_retry"}
    _cd = build_conditions(_fl, _pk)
    ck("build_conditions single_A/B", _cd["single_A"] == "A" and _cd["single_B"] is None)
    ck("build_conditions retry_B uses retry candidate", _cd["retry_B"] == "B_retry")
    ck("build_conditions jury needs agreement+battery",
       _cd["jury"] is None and _cd["samegate_A"] == "A" and _cd["jury_agree_only"] is None)

    # 2. hashing helpers --------------------------------------------------------
    ck("canonical json stable", canonical_json_sha256({"a": 1, "b": [1, 2]})
       == canonical_json_sha256({"b": [1, 2], "a": 1}))
    ck("wilson interval sane", wilson_interval(30, 69) is not None
       and wilson_interval(0, 0) is None)
    ck("mcnemar one-sided", abs(exact_mcnemar_one_sided(5, 0) - 0.03125) < 1e-9)

    # 3. SomaFuzz oracle selftests ---------------------------------------------
    sf0, sf1, sf2 = set_current_sf(flat_dir)
    rc = sf2.run_selftests()
    ck("SomaFuzz oracle selftests (218 + 74)", rc == 0, f"rc={rc}")

    # 4. panel / battery integrity ---------------------------------------------
    panel = build_panel(flat_dir)
    battery = build_sealed_battery(panel, flat_dir)
    ck("panel size 69", panel["counts"]["total"] == EXPECTED_PANEL_COUNTS["total"],
       str(panel["counts"]))
    ck("panel v01/v02 sizes", panel["cohorts"]["v01"]["n_hard_selected"] == EXPECTED_PANEL_COUNTS["v01"]
       and panel["cohorts"]["v02"]["n_hard_selected"] == EXPECTED_PANEL_COUNTS["v02"])
    if EXPECTED_PANEL_SHA256:
        ck("panel sha256 frozen", panel["panel_sha256"] == EXPECTED_PANEL_SHA256,
           panel["panel_sha256"])
    if EXPECTED_BATTERY_SHA256:
        ck("battery sha256 frozen", battery["battery_sha256"] == EXPECTED_BATTERY_SHA256,
           battery["battery_sha256"])
    ck("battery has corpora", len(battery["corpora"]) > 0)
    ck("all battery cases oracle-valid", all(c["n_battery"] >= c["n_battery_rand"] > 0
                                             for c in battery["corpora"].values()))
    ck("battery determinism", canonical_json_sha256(build_sealed_battery(panel, flat_dir)["manifest"])
       == battery["battery_sha256"])
    ck("battery views are per task (entry function)",
       all(battery["views"][t["task_id"]]["battery_task"].entry_function == t["entry_function"]
           for t in panel["tasks"]))
    ck("battery views keep the rung-specific driver",
       all(battery["views"][t["task_id"]]["battery_task"].body
           == battery["views"][t["task_id"]]["eval_task"].body for t in panel["tasks"]))

    # 5. a compiled reference is battery-CLEAN; agreement with itself is True -----
    modes = sf0.discover_modes(include_gcc15=True)
    ck("compiler modes present", len(modes) == 3 and
       {m.name for m in modes} >= {"clang_O2", "gcc15_O2", "clang_san"})
    tmp = Path(tempfile.mkdtemp(prefix="somajury_selftest_"))
    try:
        t = panel["tasks"][0]
        v = battery["views"][t["task_id"]]
        code = sf0.candidate_code(t["reference_solution_c"])
        rec = evaluate_candidate_cases(v["battery_task"], code, v["battery_text"],
                                       modes, tmp, TIMEOUT_S, tag="selftest_ref")
        ck("first panel reference battery-CLEAN", rec["verdict"] == "CLEAN",
           f"{t['task_id']} {rec['verdict']} vf={rec['value_fail_count']}")
        ck("self agreement true", agreement_between(rec, rec) is True)
        bad = dict(rec)
        bad["output_signatures"] = {k: ("0" * 64) for k in rec["output_signatures"]}
        ck("different signatures do not agree", agreement_between(rec, bad) is False)
        ck("value mode completeness", all(rec["value_complete"].get(m) for m in VALUE_MODES))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    failed = [c for c in checks if not c[1]]
    for name, ok, detail in checks:
        print(("PASS " if ok else "FAIL ") + name + ((" -- " + detail) if (detail and not ok) else ""))
    print(f"SomaJury v0 selftest: {len(checks) - len(failed)}/{len(checks)} passed")
    return 0 if not failed else 1


# --------------------------------------------------------------------------- #
# Benchmark import (same pattern as experiment_succession_v02_eval.py)
# --------------------------------------------------------------------------- #
def import_benchmark(benchmark_path: Path, engine_path: Path):
    for d in (str(engine_path.parent), str(benchmark_path.parent)):
        if d not in sys.path:
            sys.path.insert(0, d)
    name = "somajury_v0_wave338_corrected_benchmark"
    spec = importlib.util.spec_from_file_location(name, str(benchmark_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot import benchmark from {benchmark_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    eng = sys.modules.get("soma_v2_engine")
    if eng is None:
        raise ImportError("benchmark did not import soma_v2_engine")
    return mod, eng


# --------------------------------------------------------------------------- #
# Conditions -> accepted candidate (pure stdlib; unit-testable)
# --------------------------------------------------------------------------- #
CONDITIONS = ("single_A", "single_B", "retry_A", "retry_B", "samegate_A", "samegate_B",
              "jury", "jury_agree_only", "jury_no_harness")


def build_conditions(flags: Dict[str, bool], picks: Dict[str, str]) -> Dict[str, Optional[str]]:
    """Map acceptance flags to the candidate id accepted by each condition.

    ``picks`` gives the candidate key for each arm role: "A" and "B" for the first
    sample, "A_retry"/"B_retry" for the feedback retry.  Returns condition -> key|None.
    The tie rule for Jury is fixed: arm A's candidate if hA, else arm B's.
    """
    hA, hB = flags["hA"], flags["hB"]
    rA, rB = flags["hA_retry"], flags["hB_retry"]
    cleanA, cleanB, agree = flags["clean_bat_A"], flags["clean_bat_B"], flags["agree"]
    out: Dict[str, Optional[str]] = {}
    out["single_A"] = picks["A"] if hA else None
    out["single_B"] = picks["B"] if hB else None
    out["retry_A"] = picks["A"] if hA else (picks["A_retry"] if rA else None)
    out["retry_B"] = picks["B"] if hB else (picks["B_retry"] if rB else None)
    out["samegate_A"] = picks["A"] if samegate_single_accept(hA, cleanA) else None
    out["samegate_B"] = picks["B"] if samegate_single_accept(hB, cleanB) else None
    if jury_primary_accept(hA, hB, agree, cleanA, cleanB):
        out["jury"] = picks["A"] if hA else picks["B"]
    else:
        out["jury"] = None
    if jury_agree_only_accept(hA, hB, agree):
        out["jury_agree_only"] = picks["A"] if hA else picks["B"]
    else:
        out["jury_agree_only"] = None
    out["jury_no_harness"] = picks["A"] if jury_no_harness_accept(agree, cleanA, cleanB) else None
    return out


# --------------------------------------------------------------------------- #
# GPU run
# --------------------------------------------------------------------------- #
def run_gpu(flat_dir: Path, args: argparse.Namespace, info: Dict[str, Any]) -> int:
    try:
        import torch
        import torch.nn.functional as F
    except Exception as e:  # noqa: BLE001
        raise SystemExit(
            f"[SOMAJURY] --yes-run-gpu needs an importable GPU torch environment, but importing "
            f"torch failed: {type(e).__name__}: {e}. Nothing was run.")

    torch.set_grad_enabled(False)
    if not torch.cuda.is_available():
        raise SystemExit("[SOMAJURY] --yes-run-gpu given but torch.cuda.is_available() is False; "
                         "refusing to run the model pass on CPU. Nothing was run.")

    out_path = Path(args.out).expanduser().resolve()
    prereg_path = Path(args.prereg).expanduser().resolve()
    for p in (out_path, prereg_path):
        if p.exists():
            raise SystemExit(f"[SOMAJURY] refusing to run: {p} already exists. One pre-registered "
                             "pass only; do not re-roll it.")
    paths = input_paths(flat_dir)
    bad = check_input_hashes(paths)
    if bad:
        raise SystemExit("[SOMAJURY] input hash problem: " + "; ".join(bad))

    t_all = time.time()
    sf0, sf1, sf2 = set_current_sf(flat_dir)
    panel = build_panel(flat_dir)
    battery = build_sealed_battery(panel, flat_dir)
    if panel["panel_sha256"] != info["panel"]["panel_sha256"]:
        raise SystemExit("[SOMAJURY] panel sha changed between preflight and GPU run")
    if battery["battery_sha256"] != info["battery"]["sha256"]:
        raise SystemExit("[SOMAJURY] battery sha changed between preflight and GPU run")
    tasks = panel["tasks"]
    n_tasks = len(tasks)

    B, eng = import_benchmark(paths["benchmark"], paths["engine"])
    if sha256_file(Path(eng.__file__).resolve()) != info["inputs"][ENGINE_FILENAME]["sha256"]:
        raise SystemExit("[SOMAJURY] imported engine sha differs from preflight")
    if sha256_file(paths["benchmark"]) != info["inputs"][BENCHMARK_FILENAME]["sha256"]:
        raise SystemExit("[SOMAJURY] benchmark sha differs from preflight")
    if getattr(B, "verify_c99_fenced", None) is not getattr(eng, "verify_c99_fenced", None):
        raise SystemExit("[SOMAJURY] B.verify_c99_fenced is not soma_v2_engine.verify_c99_fenced")
    verify_c99_fenced = eng.verify_c99_fenced
    if [str(x) for x in B.ARMS] != list(EXPECTED_ARMS):
        raise SystemExit(f"[SOMAJURY] B.ARMS differs from the frozen 44-arm list: {list(B.ARMS)}")

    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    log(f"GPU={hw} torch={torch.__version__} dtype={dtype} n_tasks={n_tasks}")

    # ---- 1. ordered arms / roles -------------------------------------------- #
    needed = sorted({a for t in tasks for a in (t["arm_a"], t["arm_b"])})
    role_of: Dict[Tuple[int, str], str] = {}
    for i, t in enumerate(tasks):
        role_of[(i, "A")] = t["arm_a"]
        role_of[(i, "B")] = t["arm_b"]
    arm_groups: Dict[str, List[Tuple[int, str]]] = defaultdict(list)
    for i in range(n_tasks):
        arm_groups[tasks[i]["arm_a"]].append((i, "A"))
        arm_groups[tasks[i]["arm_b"]].append((i, "B"))

    # ---- 2. exact v4.12 reconstructed bundle state --------------------------- #
    recovery_dir = Path(args.recovery_dir).expanduser().resolve() if args.recovery_dir \
        else Path(tempfile.mkdtemp(prefix="somajury-v0-recovery-"))
    recovery_dir.mkdir(parents=True, exist_ok=True)
    staging_dir = Path(args.staging_dir).expanduser().resolve() if args.staging_dir \
        else Path(tempfile.mkdtemp(prefix="somajury-v0-staging-"))
    staging_dir.mkdir(parents=True, exist_ok=True)
    log(f"prepare_cascade(recovery_dir={recovery_dir}, staging_dir={staging_dir}) ...")
    t_prep = time.time()
    p15_map, p3_map, fp16_arms_prep, prepared_mb, prepared_sha_ret = \
        B.prepare_cascade(recovery_dir, staging_dir)
    bundle_path = recovery_dir / "soma_v412_reconstructed_ternary_44skill.soma_cascade"
    prepared_sha = sha256_file(bundle_path)
    if prepared_sha != prepared_sha_ret:
        raise SystemExit("[SOMAJURY] prepare_cascade sha mismatch")
    missing_arms = [a for a in needed if a not in p15_map]
    if missing_arms:
        raise SystemExit(f"[SOMAJURY] arms missing from p15_map: {missing_arms}")
    prep_s = time.time() - t_prep
    log(f"bundle sha256={prepared_sha} mb={prepared_mb} prep={prep_s:.1f}s; "
        f"arms needed={len(needed)}")

    # ---- 3. pre-registration BEFORE the first token ------------------------- #
    commit, dirty = git_state(Path(__file__).resolve().parent)
    script_sha = sha256_file(Path(__file__).resolve())
    run_id = "somajury-v0-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    registered_utc = utcnow()
    prereg: Dict[str, Any] = {
        "schema": PREREG_SCHEMA,
        "experiment": EXPERIMENT,
        "evaluator_version": EVALUATOR_VERSION,
        "run_id": run_id,
        "registered_utc": registered_utc,
        "status": "EXPLORATORY_DEV_PILOT_ONLY",
        "exploratory_only": True,
        "generalisation_claim": False,
        "policy": {
            "policy_id": POLICY_ID,
            "host": HOST_1P5B,
            "exact_state": "frozen wave338 v4.12 Stage-1: 1.5B host, 4-bit spine (group 64), "
                           "O1Mask(sink=4,win=128), reconstructed per-arm DoRA carts from "
                           "benchmark.prepare_cascade; no router (arm pair fixed per kind)",
            "decode": {"do_sample": True, "temperature": GEN_TEMPERATURE, "top_p": GEN_TOP_P,
                       "num_return_sequences": 1, "max_new_tokens": "task.max_new_tokens (220)"},
            "seed_scheme": "torch.manual_seed(GEN_SEED_BASE + 1000*attempt + arm_index)",
            "attempt_1": "one sampled candidate per arm (temperature 0.55, top_p 0.92)",
            "attempt_2_retry": "only for arms whose attempt-1 candidate failed the canonical "
                               "harness: prompt + FEEDBACK_TAIL(harness error), T=0.55 top_p=0.92; "
                               "no cross-arm context",
            "budget_per_task": {"best_single_arm": 1, "equal_budget_retry": 2, "soma_jury": 2},
            "arms": "arm A = family specialist; arm B = semantically adjacent partner; "
                    "frozen per-kind table in this script",
            "independence": "different skill cartridges; generation-independent (no shared "
                            "context, no feedback, no candidate sees the other)",
        },
        "arm_pairs_by_kind": ARM_PAIR_BY_KIND,
        "arms_used": needed,
        "panel": {
            "definition": "all C tasks in Succession v0.1/v0.2 with frozen-v4.12 ledger pass==0",
            "counts": panel["counts"], "cohorts": panel["cohorts"],
            "panel_sha256": panel["panel_sha256"], "frame_sha256": panel["frame_sha256"],
            "task_ids": [t["task_id"] for t in tasks],
        },
        "battery": {
            "sha256": battery["battery_sha256"],
            "version": BATTERY_VERSION, "seal_seed_template": SEAL_SEED_TEMPLATE,
            "seal_n_rand": SEAL_N_RAND, "eval_n_rand": EVAL_N_RAND,
            "n_corpora": len(battery["corpora"]),
            "n_task_battery_cases": info["battery"]["n_battery_cases_task_total"],
            "n_overlap_args_distinct": info["battery"]["n_overlap_args_distinct"],
            "note": "checker builds these; never included in a prompt; committed before generation",
        },
        "acceptance": {
            "SJ_O_primary": "at least one canonical harness pass AND both candidates match the "
                            "SomaFuzz oracle on the sealed battery AND their outputs agree on it",
            "SJ_A_diagnostic": "agreement only on sealed battery + at least one harness pass",
            "samegate_single_diagnostic": "one arm: harness pass AND its battery oracle-clean",
            "no_harness_diagnostic": "both battery-oracle-clean AND agree (harness not required)",
            "tiebreak": "if both harness pass choose arm A's candidate",
            "oracle_clean": "full published SomaFuzz v0.1/v0.2 corpus verdict == CLEAN",
            "false_accept": "accepted but full-audit verdict != CLEAN",
        },
        "gate_dev": GATE_DOC,
        "fresh_replication_required": FRESH_REPLICATION_REQUIRED,
        "script": {"path": str(Path(__file__).resolve()), "sha256": script_sha},
        "inputs": info["inputs"],
        "bundle": {"recovery_dir": str(recovery_dir), "staging_dir": str(staging_dir),
                   "bundle_path": str(bundle_path), "bundle_sha256": prepared_sha,
                   "bundle_mb": float(prepared_mb)},
        "environment": {"python": sys.version.split()[0], "platform": sys.platform,
                        "torch": getattr(torch, "__version__", None), "cuda_device": hw,
                        "dtype": str(dtype), "git_commit": commit, "git_dirty": dirty,
                        "registered_utc": registered_utc},
        "note": "Written BEFORE the first token is generated. One pass only; no re-roll.",
    }
    atomic_write_json(prereg_path, prereg)
    log(f"pre-registered: {prereg_path} run_id={run_id} script_sha={script_sha[:12]}")

    # ---- 4. tokenizer + prompts ----------------------------------------------- #
    tok = B.AutoTokenizer.from_pretrained(HOST_1P5B)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    def fmt(sys_p: str, usr_p: str) -> str:
        return tok.apply_chat_template(
            [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}],
            tokenize=False, add_generation_prompt=True)

    ev_txt = [fmt(t["system_prompt"], t["prompt"]) for t in tasks]

    # ---- 5. Stage-1 1.5B host + cart weights --------------------------------- #
    log("loading Stage-1 1.5B host ...")
    m15 = B.AutoModelForCausalLM.from_pretrained(
        HOST_1P5B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    m15.eval()
    B.quantize_spine_asym_4bit_inplace(m15, 64)
    n15 = len(m15.model.layers)
    full15 = {0, 4, 8, 12, 16, 20, 24, n15 - 1}
    for i in range(n15):
        m15.model.layers[i] = B.O1MaskWrapper(m15.model.layers[i], sink=4, win=128,
                                              enabled=(i not in full15))
    if "None" in str(fp16_arms_prep):
        raise SystemExit("[SOMAJURY] fp16_arms_prep looks invalid")

    carts15 = {}
    for arm, p in p15_map.items():
        if arm not in needed:
            continue
        if arm in fp16_arms_prep:
            carts15[arm] = B.load_soma_cart(p, device)[0]
        else:
            carts15[arm] = B.pack_ternary_bytes(B.load_soma_cart(p, device)[0],
                                                tau=(0.55 if arm == "simd_swar_c99" else 0.9))[1]
    if sorted(carts15) != needed:
        raise SystemExit(f"[SOMAJURY] carts loaded for {sorted(carts15)} != needed {needed}")
    keys15 = sorted(set().union(*[c.keys() for c in carts15.values()]))
    bw15 = {k: getattr(m15.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone()
            for k in keys15}
    rn15 = {k: w.float().norm(dim=1, keepdim=True).clamp_min(1e-8) for k, w in bw15.items()}
    dora_w15 = {}
    for arm in needed:
        a_scale = B.ALPHA_15_MAP.get(arm, 1.0)
        B.apply_svd_guarded_hive(m15, bw15, [carts15[arm]], orthogonal=True)
        dora_w15[arm] = {
            k: (rn15[k] * F.normalize(
                bw15[k].float() + a_scale * (
                    getattr(m15.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().float()
                    - bw15[k].float()), dim=1, eps=1e-8)).to(bw15[k].dtype)
            for k in keys15
        }
    log(f"Stage-1 carts loaded for {len(carts15)} arms; dora weights for {len(dora_w15)} arms")

    # ---- 6. sampled generation (attempt 1 + feedback retry) ------------------ #
    attempts: List[dict] = []          # flat list of every generation attempt
    cand: Dict[Tuple[int, str], dict] = {}   # (task_idx, role) -> attempt record
    gen_tokens = [0] * n_tasks
    gen_seconds = [0.0] * n_tasks

    def _seed_for(arm: str, attempt: int) -> int:
        return GEN_SEED_BASE + 1000 * attempt + EXPECTED_ARMS.index(arm)

    def generate_group(arm: str, items: List[Tuple[int, str]], attempt: int,
                       prompt_texts: List[str]) -> None:
        for k, w in dora_w15[arm].items():
            getattr(m15.model.layers[k[0]].layer.self_attn, k[1]).weight.copy_(w)
        max_t = max(tasks[i]["max_new_tokens"] for i, _r in items)
        enc = tok(prompt_texts, return_tensors="pt", padding=True).to(device)
        in_len = enc["input_ids"].shape[1]
        seed = _seed_for(arm, attempt)
        torch.manual_seed(seed)
        try:
            torch.cuda.manual_seed_all(seed)
        except Exception:  # noqa: BLE001
            pass
        t_gen = time.time()
        out = m15.generate(**enc, max_new_tokens=max_t, do_sample=True,
                           temperature=GEN_TEMPERATURE, top_p=GEN_TOP_P,
                           num_return_sequences=1, pad_token_id=tok.eos_token_id)
        dt = time.time() - t_gen
        share = dt / max(1, len(items))
        for row, (i, role) in zip(out, items):
            raw = tok.decode(row[in_len:], skip_special_tokens=True)
            ntok = int(row.shape[0]) - in_len
            tv = time.time()
            ok, err = verify_c99_fenced(raw, tasks[i]["harness_c"])
            vdt = time.time() - tv
            rec = {
                "task_idx": i, "task_id": tasks[i]["task_id"], "role": role,
                "attempt": attempt, "arm": arm, "seed": seed,
                "raw": raw, "raw_sha256": sha256_text(raw),
                "harness_pass": bool(ok), "harness_error": clip(err, 600),
                "tokens": int(ntok), "seconds": round(share + vdt, 3),
            }
            attempts.append(rec)
            gen_tokens[i] += int(ntok)
            gen_seconds[i] += share + vdt
            if attempt == 1:
                cand[(i, role)] = rec
            else:
                cand[(i, role + "_retry")] = rec

    log("attempt 1: one sampled candidate per arm per task ...")
    t_g = time.time()
    for arm in needed:
        items = arm_groups[arm]
        generate_group(arm, items, 1, [ev_txt[i] for i, _r in items])
    gen1_s = time.time() - t_g
    log(f"attempt 1 done ({len(attempts)} generations, {gen1_s:.1f}s)")

    log("attempt 2: feedback retry for harness failures ...")
    t_r = time.time()
    n_retry = 0
    for arm in needed:
        items = [(i, r) for (i, r) in arm_groups[arm] if not cand[(i, r)]["harness_pass"]]
        if not items:
            continue
        texts = [fmt(tasks[i]["system_prompt"],
                     tasks[i]["prompt"] + FEEDBACK_TAIL.format(err=cand[(i, r)]["harness_error"]))
                 for i, r in items]
        generate_group(arm, items, 2, texts)
        n_retry += len(items)
    gen_retry_s = time.time() - t_r
    log(f"attempt 2 done ({n_retry} retries, {gen_retry_s:.1f}s)")

    # ---- 7. sealed-battery evaluation of both first-sample candidates -------- #
    log("evaluating the sealed battery for all arm-A / arm-B candidates ...")
    modes = sf0.discover_modes(include_gcc15=True)
    mode_names = [m.name for m in modes]
    if "gcc15_O2" not in mode_names or "clang_O2" not in mode_names or SAN_MODE not in mode_names:
        raise SystemExit(f"[SOMAJURY] unexpected compiler modes: {mode_names}")
    tmp_root = Path(tempfile.mkdtemp(prefix="somajury_v0_"))
    try:
        bat: Dict[Tuple[int, str], dict] = {}
        t_b = time.time()
        for i, t in enumerate(tasks):
            v = battery["views"][t["task_id"]]
            for role in ("A", "B"):
                raw = cand[(i, role)]["raw"]
                code = sf0.candidate_code(raw)
                bat[(i, role)] = evaluate_candidate_cases(
                    v["battery_task"], code, v["battery_text"], modes, tmp_root, TIMEOUT_S,
                    tag="battery_" + role)
        bat_eval_s = time.time() - t_b
        log(f"battery evaluation done ({bat_eval_s:.1f}s)")

        # flags / accepted-candidate ids per condition
        task_rows: List[dict] = []
        accepted: Dict[str, Dict[int, dict]] = {c: {} for c in CONDITIONS}
        for i, t in enumerate(tasks):
            ra, rb = cand[(i, "A")], cand[(i, "B")]
            ba, bb = bat[(i, "A")], bat[(i, "B")]
            agree = agreement_between(ba, bb)
            flags = {
                "hA": bool(ra["harness_pass"]), "hB": bool(rb["harness_pass"]),
                "hA_retry": bool(cand.get((i, "A_retry"), {}).get("harness_pass", False)),
                "hB_retry": bool(cand.get((i, "B_retry"), {}).get("harness_pass", False)),
                "clean_bat_A": ba["verdict"] == "CLEAN",
                "clean_bat_B": bb["verdict"] == "CLEAN",
                "agree": bool(agree),
            }
            keys = {"A": "A", "B": "B", "A_retry": "A_retry", "B_retry": "B_retry"}
            picks = build_conditions(flags, keys)
            for cond, key in picks.items():
                if key is None:
                    continue
                rc = cand[(i, key)]
                accepted[cond][i] = {"raw": rc["raw"], "raw_sha256": rc["raw_sha256"],
                                     "attempt_key": key, "arm": rc["arm"]}
            task_rows.append({
                "task_id": t["task_id"], "cohort": t["cohort"], "family": t["family"],
                "rung": t["rung"], "kind": t["kind"], "arm_a": t["arm_a"], "arm_b": t["arm_b"],
                "flags": flags,
                "accepted_keys": {cond: (picks[cond] if picks[cond] else None)
                                  for cond in CONDITIONS},
                "arm_a_raw_sha256": ra["raw_sha256"], "arm_b_raw_sha256": rb["raw_sha256"],
                "arm_a_tokens": ra["tokens"], "arm_b_tokens": rb["tokens"],
                "battery_A": battery_summary(ba), "battery_B": battery_summary(bb),
                "battery_agree": bool(agree),
            })

        # ---- 8. full-audit scoring of every accepted candidate --------------- #
        log("full SomaFuzz audit scoring of accepted candidates ...")
        uniq: Dict[Tuple[int, str], str] = {}
        for cond in CONDITIONS:
            for i, acc in accepted[cond].items():
                code = sf0.candidate_code(acc["raw"])
                uniq[(i, sha256_text(code))] = code
        log(f"unique accepted candidates to audit: {len(uniq)} "
            f"(conditions total {sum(len(v) for v in accepted.values())})")
        audit: Dict[Tuple[int, str], dict] = {}
        t_a = time.time()
        for k, ((i, csha), code) in enumerate(uniq.items(), 1):
            t = tasks[i]
            v = battery["views"][t["task_id"]]
            rec = sf1.evaluate_code(v["eval_task"], code, "accepted", "somajury_v0", modes,
                                    tmp_root, TIMEOUT_S, v["eval_text"])
            audit[(i, csha)] = {
                "verdict": rec["verdict"], "value_wrong": rec["value_wrong"],
                "value_fail_count": rec["value_fail_count"],
                "value_failure_examples": rec["value_failure_examples"][:2],
                "timeouts": rec["timeouts"][:2], "crashes": rec["crashes"][:1],
                "sanitizer_hits": rec["sanitizer_hits"][:1],
                "compiled_value": rec["compiled_value"],
                "compiled_san": rec["compiled_san"],
            }
            if k % 10 == 0 or k == len(uniq):
                log(f"  audited {k}/{len(uniq)} ({time.time() - t_a:.0f}s)")
        audit_s = time.time() - t_a
    finally:
        if not (args.keep_tmp or os.environ.get("SOMAJURY_KEEP_TMP")):
            shutil.rmtree(tmp_root, ignore_errors=True)

    # ---- 9. condition scoring ---------------------------------------------- #
    def _accepted_sha(acc: dict) -> str:
        return sha256_text(sf0.candidate_code(acc["raw"]))

    cond_stats: Dict[str, dict] = {}
    cond_clean_sets: Dict[str, set] = {}
    for cond in CONDITIONS:
        clean_ids: List[str] = []
        fa_ids: List[str] = []
        vc: Dict[str, int] = defaultdict(int)
        acc_rows: List[dict] = []
        for i, acc in sorted(accepted[cond].items()):
            csha = _accepted_sha(acc)
            v = audit[(i, csha)]["verdict"]
            vc[v] += 1
            if v == "CLEAN":
                clean_ids.append(tasks[i]["task_id"])
            else:
                fa_ids.append({"task_id": tasks[i]["task_id"], "verdict": v})
            acc_rows.append({"task_id": tasks[i]["task_id"], "verdict": v,
                             "raw_sha256": acc["raw_sha256"], "attempt_key": acc["attempt_key"],
                             "arm": acc["arm"]})
        cond_stats[cond] = {
            "accepted": len(accepted[cond]),
            "oracle_clean_solves": len(clean_ids),
            "false_accepts": len(fa_ids),
            "verdict_counts": dict(sorted(vc.items())),
            "clean_task_ids": clean_ids,
            "false_accept_tasks": fa_ids,
            "accepted_rows": acc_rows,
            "clean_wilson95": wilson_interval(len(clean_ids), n_tasks),
        }
        cond_clean_sets[cond] = set(clean_ids)

    clean = {c: cond_stats[c]["oracle_clean_solves"] for c in CONDITIONS}
    fa = {c: cond_stats[c]["false_accepts"] for c in CONDITIONS}
    best_single_arm = "A" if clean["single_A"] >= clean["single_B"] else "B"
    best_retry_arm = "A" if clean["retry_A"] >= clean["retry_B"] else "B"

    gate_checks = {
        "beats_single_A": clean["jury"] > clean["single_A"],
        "beats_single_B": clean["jury"] > clean["single_B"],
        "beats_retry_A": clean["jury"] > clean["retry_A"],
        "beats_retry_B": clean["jury"] > clean["retry_B"],
        "beats_samegate_A": clean["jury"] > clean["samegate_A"],
        "beats_samegate_B": clean["jury"] > clean["samegate_B"],
        "no_extra_false_accepts": fa["jury"] <= min(fa["single_A"], fa["single_B"],
                                                    fa["retry_A"], fa["retry_B"]),
    }
    gate_pass = all(gate_checks.values())
    gate_verdict = ("PASS_TO_FRESH_REPLICATION" if gate_pass else "KILL_NO_GO")

    def _mcnemar(a: str, b: str) -> dict:
        sa, sb = cond_clean_sets[a], cond_clean_sets[b]
        return {"b_jury_only": len(sa - sb), "c_control_only": len(sb - sa),
                "exact_one_sided_p": exact_mcnemar_one_sided(len(sa - sb), len(sb - sa))}

    # error-correlation diagnostics on the sealed battery (all 69 tasks)
    a_bat = [bat[(i, "A")]["verdict"] == "CLEAN" for i in range(n_tasks)]
    b_bat = [bat[(i, "B")]["verdict"] == "CLEAN" for i in range(n_tasks)]
    n11 = sum(1 for x, y in zip(a_bat, b_bat) if x and y)
    n10 = sum(1 for x, y in zip(a_bat, b_bat) if x and not y)
    n01 = sum(1 for x, y in zip(a_bat, b_bat) if (not x) and y)
    n00 = sum(1 for x, y in zip(a_bat, b_bat) if (not x) and (not y))
    union_fail = n10 + n01 + n00
    diag = {
        "battery_clean_2x2": {"both": n11, "only_A": n10, "only_B": n01, "neither": n00},
        "cond_prob_B_fail_given_A_fail": round((n01 + n00) / max(1, n10 + n01 + n00), 4),
        "cond_prob_B_fail_given_A_clean": round(n10 / max(1, n11 + n10), 4),
        "cond_prob_both_fail_given_any_fail": round(n00 / max(1, union_fail), 4),
        "agreement_count": sum(1 for r in task_rows if r["battery_agree"]),
        "agree_and_clean_count": n11,
        "agree_but_not_clean_count": sum(
            1 for i in range(n_tasks)
            if agreement_between(bat[(i, "A")], bat[(i, "B")])
            and not (a_bat[i] and b_bat[i])),
        "veto_single_false_accepts": len(
            {r["task_id"] for c in ("single_A", "single_B") for r in cond_stats[c]["false_accept_tasks"]}
            - set(cond_stats["jury"]["clean_task_ids"]) - {
                x["task_id"] for x in cond_stats["jury"]["false_accept_tasks"]}),
    }

    finished_utc = utcnow()
    result = {
        "schema": SCHEMA,
        "experiment": EXPERIMENT,
        "evaluator_version": EVALUATOR_VERSION,
        "run_id": run_id,
        "status": "COMPLETE_EXPLORATORY_DEV_PILOT",
        "exploratory_only": True,
        "generalisation_claim": False,
        "preregistration": prereg,
        "run": {
            "registered_utc": registered_utc, "finished_utc": finished_utc,
            "elapsed_s": round(time.time() - t_all, 2),
            "prepare_s": round(prep_s, 2), "generation_attempt1_s": round(gen1_s, 2),
            "generation_retry_s": round(gen_retry_s, 2), "battery_s": round(bat_eval_s, 2),
            "audit_s": round(audit_s, 2), "gpu": hw, "n_tasks": n_tasks,
            "n_generations": len(attempts), "n_retry_generations": n_retry,
            "tokens_generated": int(sum(gen_tokens)),
        },
        "gate_dev": GATE_DOC,
        "gate_checks": gate_checks,
        "gate_pass": bool(gate_pass),
        "gate_verdict": gate_verdict,
        "exploratory_conclusion": ("DEV GATE PASS: only unlock a fresh replication; "
                                   "no generalisation claim"
                                   if gate_pass else
                                   "DEV GATE FAIL: KILL / NO-GO for SomaJury v0 at this budget"),
        "conditions": cond_stats,
        "comparisons": {
            "best_single_arm": {"arm": best_single_arm,
                                "clean": clean["single_" + best_single_arm],
                                "fa": fa["single_" + best_single_arm]},
            "best_retry_arm": {"arm": best_retry_arm,
                               "clean": clean["retry_" + best_retry_arm],
                               "fa": fa["retry_" + best_retry_arm]},
            "jury_vs_best_single": _mcnemar("jury", "single_" + best_single_arm),
            "jury_vs_best_retry": _mcnemar("jury", "retry_" + best_retry_arm),
            "jury_vs_samegate_best": _mcnemar(
                "jury", "samegate_" + ("A" if clean["samegate_A"] >= clean["samegate_B"] else "B")),
        },
        "diagnostics": diag,
        "tasks": task_rows,
        "audit": [{"task_id": tasks[i]["task_id"], "code_sha256": csha, **rec}
                  for (i, csha), rec in audit.items()],
        "attempts": attempts,
        "limitations": [
            "EXPLORATORY ONLY: the 69-task hard panel is built from already-consumed "
            "Succession v0.1/v0.2 tasks; no fresh-task generalisation claim can be made.",
            "battery boundary inputs overlap the published SomaFuzz audit corpus boundary block; "
            "the 24 fresh random cases per corpus do not.  The full published corpus remains "
            "the scoring metric, so accepted-but-non-clean answers are still possible.",
            "arm independence is generation-level only (different cartridges on the same frozen "
            "1.5B host and the same prompt); the two arms' errors may be correlated.",
            "one host, one decoding protocol, one sampled candidate per arm; no temperature or "
            "budget tuning; no re-roll.",
            "same-run GPU nondeterminism is possible; seeds are logged.",
            "the gate is a point comparison on a small dev panel; exact McNemar p-values are "
            "descriptive only.  A dev PASS is not a capability claim.",
        ],
        "artifacts": {"preregistration": str(prereg_path), "out": str(out_path),
                      "recovery_dir": str(recovery_dir), "staging_dir": str(staging_dir),
                      "bundle_path": str(bundle_path)},
    }
    atomic_write_json(out_path, result)
    log("=" * 88)
    for c in CONDITIONS:
        log(f"{c:<16} accepted={cond_stats[c]['accepted']:>3} "
            f"clean={cond_stats[c]['oracle_clean_solves']:>3} "
            f"fa={cond_stats[c]['false_accepts']:>3} "
            f"verdicts={cond_stats[c]['verdict_counts']}")
    log(f"gate checks: {gate_checks}")
    log(f"GATE: {gate_verdict}")
    log(f"result: {out_path} elapsed={result['run']['elapsed_s']}s")
    return 0


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="SomaJury v0 -- independent-arbiter skill ensemble (dev pilot; CPU dry-run "
                    "by default).")
    p.add_argument("--selftest", action="store_true",
                   help="pure-CPU logic + oracle + battery selftests and exit")
    p.add_argument("--dry-run", action="store_true",
                   help="CPU preflight only (this is also the default without --yes-run-gpu)")
    p.add_argument("--battery-reference-check", action="store_true",
                   help="CPU: run each panel task's reference through the sealed battery")
    p.add_argument("--limit", type=int, default=None,
                   help="with --battery-reference-check: only the first N panel tasks")
    p.add_argument("--write-protocol", type=Path, default=None,
                   help="write the frozen protocol commitment JSON to this path and exit")
    p.add_argument("--json", action="store_true", help="dry-run: machine-readable output")
    p.add_argument("--flat-dir", type=Path, default=None,
                   help="directory holding the flat sibling inputs (default: this script's dir)")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT,
                   help="result JSON path (default: somajury_v0_results.json next to this script)")
    p.add_argument("--prereg", type=Path, default=DEFAULT_PREREG,
                   help="pre-registration JSON path (written before the first generated token)")
    p.add_argument("--yes-run-gpu", action="store_true",
                   help="perform the one pre-registered GPU pass (refuses existing out/prereg)")
    p.add_argument("--recovery-dir", type=Path, default=None)
    p.add_argument("--staging-dir", type=Path, default=None)
    p.add_argument("--keep-tmp", action="store_true")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    flat_dir = resolve_flat(args)

    if args.selftest:
        return selftest(flat_dir)

    if args.battery_reference_check:
        res = battery_reference_check(flat_dir, limit=args.limit)
        print(f"battery reference check: {res['n_clean']}/{res['n']} CLEAN "
              f"(battery sha {res['battery_sha256'][:16]}...)")
        for r in res["records"]:
            if r["verdict"] != "CLEAN":
                print("  NOT CLEAN:", r["task_id"], r["verdict"], r["value_fail_count"])
        return 0 if res["n_clean"] == res["n"] else 1

    if args.write_protocol is not None:
        info, problems = preflight(flat_dir, args)
        if problems:
            _print_preflight(info, problems, args.json)
            return 1
        write_protocol(info, Path(args.write_protocol).expanduser().resolve())
        print(f"wrote frozen protocol commitment: {args.write_protocol}")
        print(f"panel_sha256={info['panel']['panel_sha256']}")
        print(f"battery_sha256={info['battery']['sha256']}")
        return 0

    info, problems = preflight(flat_dir, args)
    if not args.yes_run_gpu:
        _print_preflight(info, problems, args.json)
        if not problems and not args.json:
            print("This is DESIGN + CPU PREFLIGHT only. Run with --yes-run-gpu on the T4 "
                  "staging for the single pre-registered pass.")
        return 0 if not problems else 1

    if problems:
        _print_preflight(info, problems, args.json)
        print(f"[SOMAJURY] preflight failed with {len(problems)} problem(s); nothing was run.")
        return 1
    return run_gpu(flat_dir, args, info)


if __name__ == "__main__":
    raise SystemExit(main())

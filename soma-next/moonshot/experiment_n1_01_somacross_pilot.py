#!/usr/bin/env python3
"""experiment_n1_01_somacross_pilot.py — N1-01 SomaCross pilot (13 residual tasks x 44 arms).

After a verified Stage-1 failure, try the other 43 skill arms on the same task.
For each of the 13 residual ids (``.soma/tier1/roster_v2.json`` -> ``sets.residual13``)
and each of the 44 arms, do ONE greedy generation at the task's benchmark ``max_t``
and run the existing benchmark verifier.  No retries, no feedback, no sampling,
no Stage-2 / 3B calls.

What is replicated from
``experiment_wave338_soma_v412_corrected_benchmark.py`` (imported, never edited):
  * the full 448-task ``eval_items`` and 360-task ``train_items`` constructors;
  * tokenizer / chat template, Qwen2.5-Coder-1.5B-Instruct Stage-1 dtype choice,
    ``quantize_spine_asym_4bit_inplace(m15, 64)`` and the ``O1MaskWrapper`` layers;
  * the exact TF-IDF + embedding ridge router (``pred15`` -> standard routed arm);
  * the per-arm DoRA state formula: ``ALPHA_15_MAP`` + ``apply_svd_guarded_hive``;
  * the benchmark ``verify(arm, raw, target)`` dispatcher (which calls
    ``soma_v2_engine.verify_c99_fenced`` for the C99 arms).

Cartridge loading is the EXACT benchmark Stage-1 cart state: call the benchmark's own
``prepare_cascade(output_dir, fresh staging_dir)`` (its ``--recovery-dir`` main path), which
restores the 44 fp16 1.5B source carts from the v4.7 cascade + 3 teacher carts into staging
(``p15_map``), then build ``carts15`` with benchmark lines 429-436: fp16 arms via
``load_soma_cart(...)[0]``; ternary arms via ``pack_ternary_bytes(load_soma_cart(...)[0],
tau=0.9)`` except ``simd_swar_c99`` at tau 0.55.  No 3B member is read.

Safety: without ``--yes-run-gpu`` this is a DRY RUN only (no model, no CUDA).
With ``--yes-run-gpu`` it refuses to continue unless CUDA is available and the
soma_v2_engine.py sha256 matches the expected prefix (default ``d89ac6e6``).

Output: a JSON file with the 13x44 outcome matrix, per-task and per-arm summaries,
pre-registered gate numbers, provenance hashes and errors/partial-arm records.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import random
import sys
import tarfile
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

EXPERIMENT = "N1-01-somacross-pilot"
SCHEMA = "soma.n1_01.somacross-pilot/1"
HOST_1P5B = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
BENCHMARK_FILENAME = "experiment_wave338_soma_v412_corrected_benchmark.py"
DEFAULT_ENGINE_SHA_PREFIX = "d89ac6e6"
V47_BUNDLE_FILENAME = "soma_v47_ternary_44skill.soma_cascade"
EXPECTED_V47_BUNDLE_SHA256 = (
    "99efe3bce9874a657dc9e8410c1c292ffb3adbbfad3889c701950f52bec88b79"
)
# sha256 of the three teacher carts benchmark prepare_cascade requires in <benchmark dir>/teacher_carts/
TEACHER_CART_SHA256 = {
    "rsi-dsuc99-14bteacher-1p5b-gen1-r4.soma_cart": "748e66ef8007246deeed26cda8e2af664d3cceaae60a8ba30529927ae5373c28",
    "rsi-rlec99-14bteacher-1p5b-gen1-r4.soma_cart": "b975cbfe7c6c6853021e9af16704c30ab45f11c11c97b0e462e90589dc6f7130",
    "rsi-sortc99-14bteacher-1p5b-gen1-r4.soma_cart": "7ca3e9165ea0fccb20aa463371a54df523d153e175f971515b5f23bf6a4cdbac",
}
# Informational only: the sha of the reconstructed v4.12 bundle produced by the 2026-12-20 recovery.
# prepare_cascade may write a different gzip container (mtime) with identical members/manifest.
EXPECTED_RECONSTRUCTED_V412_BUNDLE_SHA256 = (
    "048ce0ea81baafda3239af165842a7dd6f97ce8fdc049cffe078897a66b632f7"
)
EXPECTED_RECONSTRUCTED_V412_MANIFEST_CANONICAL_SHA256 = (
    "13f398441f12185ba57fc6482d70dc3842e4e5ace1dd3b96bc824ef4d755759c"
)
EXPECTED_ROSTER_V2_FILE_SHA256 = (
    "cfc34ffccd06c9dffe29a31628179865d3e80dc2a4ad0c62a5f201645bed18a1"
)
MAX_VERIFY_ERROR_CHARS = 2000
PRE_REGISTERED_PILOT_THRESHOLD = 2  # >=2 of the 13 residual tasks newly solved by a non-routed arm

# Canonical arm order == benchmark.ARMS (asserted against the imported benchmark module).
ARM_ORDER: List[str] = [
    "bug", "rs_alg", "py_alg", "sql", "json", "math", "regex", "bash", "c99", "awk",
    "proto", "graph_dp", "num_c", "sed", "dsc", "repo_edit", "bit_c99", "ringbuf_c99",
    "vec_c99", "str_c99", "sort_c99", "toml_py", "crypto_c99", "matrix_c99",
    "stats_prob_c99", "hash_bloom_c99", "fixed_q16_c99", "endian_pack_c99",
    "interval_sched_c99", "arena_alloc_c99", "math_int_c99", "simd_swar_c99",
    "graph_bfs_c99", "codec_c99", "parse_lex_c99", "pid_ctrl_c99", "dsp_filter_c99",
    "physics_sim_c99", "queue_stack_c99", "color_pixel_c99", "dsu_graph_c99",
    "rle_hist_c99", "sparse_csr_c99", "img_conv_c99",
]

# benchmark fp16_arms set (15 arms; everything else in the 1.5B bundle is ternary).
FP16_ARMS = {
    "repo_edit", "bit_c99", "ringbuf_c99", "str_c99", "sort_c99", "toml_py",
    "math_int_c99", "graph_bfs_c99", "parse_lex_c99", "physics_sim_c99",
    "color_pixel_c99", "dsu_graph_c99", "rle_hist_c99", "sparse_csr_c99", "img_conv_c99",
}

# Order of the per-arm UNSEEN blocks inside the benchmark's eval_items list.
# (arm, unseen list name, block length).  Must align 1:1 with benchmark.ARMS.
EVAL_SOURCE_LAYOUT: List[Tuple[str, str, int]] = [
    ("bug", "RSI_UNSEEN_16", 16), ("rs_alg", "ALGO_UNSEEN_12", 12),
    ("py_alg", "PY_UNSEEN_10", 10), ("sql", "SQL_UNSEEN_10", 10),
    ("json", "JSON_UNSEEN_10", 10), ("math", "MATH_UNSEEN_10", 10),
    ("regex", "REGEX_UNSEEN_10", 10), ("bash", "BASH_UNSEEN_10", 10),
    ("c99", "C_UNSEEN_10", 10), ("awk", "AWK_UNSEEN_10", 10),
    ("proto", "PROTO_UNSEEN_10", 10), ("graph_dp", "GDP_UNSEEN_10", 10),
    ("num_c", "NUM_UNSEEN_10", 10), ("sed", "SED_UNSEEN_10", 10),
    ("dsc", "DSC_UNSEEN_10", 10), ("repo_edit", "REPO_10", 10),
    ("bit_c99", "BIT_UNSEEN_10", 10), ("ringbuf_c99", "RING_UNSEEN_10", 10),
    ("vec_c99", "VEC_UNSEEN_10", 10), ("str_c99", "STR_UNSEEN_10", 10),
    ("sort_c99", "SORT_UNSEEN_10", 10), ("toml_py", "CFG_UNSEEN_10", 10),
    ("crypto_c99", "CRYPTO_UNSEEN_10", 10), ("matrix_c99", "MAT_UNSEEN_10", 10),
    ("stats_prob_c99", "STATS_UNSEEN_10", 10), ("hash_bloom_c99", "HASH_UNSEEN_10", 10),
    ("fixed_q16_c99", "Q16_UNSEEN_10", 10), ("endian_pack_c99", "END_UNSEEN_10", 10),
    ("interval_sched_c99", "INTV_UNSEEN_10", 10), ("arena_alloc_c99", "ARENA_UNSEEN_10", 10),
    ("math_int_c99", "MI_UNSEEN_10", 10), ("simd_swar_c99", "SWAR_UNSEEN_10", 10),
    ("graph_bfs_c99", "GRAPH_UNSEEN_10", 10), ("codec_c99", "CODEC_UNSEEN_10", 10),
    ("parse_lex_c99", "LEX_UNSEEN_10", 10), ("pid_ctrl_c99", "PID_UNSEEN_10", 10),
    ("dsp_filter_c99", "DSP_UNSEEN_10", 10), ("physics_sim_c99", "PHYS_UNSEEN_10", 10),
    ("queue_stack_c99", "QS_UNSEEN_10", 10), ("color_pixel_c99", "PIX_UNSEEN_10", 10),
    ("dsu_graph_c99", "DSU_UNSEEN_10", 10), ("rle_hist_c99", "RLE_UNSEEN_10", 10),
    ("sparse_csr_c99", "CSR_UNSEEN_10", 10), ("img_conv_c99", "CONV_UNSEEN_10", 10),
]


# --------------------------------------------------------------------------- #
# Small utilities
# --------------------------------------------------------------------------- #
def log(msg: str) -> None:
    print(f"[N1-01] {msg}", flush=True)


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _canonical_target_blob(target: Any) -> str:
    return json.dumps(target, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=repr)


def target_fingerprint(target: Any) -> str:
    return sha256_text(_canonical_target_blob(target))


def eval_items_fingerprint(eval_items: List[Tuple[Any, ...]], ids=None) -> str:
    """sha256 over a canonical, index-labelled projection of (arm_idx, sys, user, target, max_t)."""
    seq = list(range(len(eval_items))) if ids is None else list(ids)
    rows = [[i] + list(eval_items[i]) for i in seq]
    blob = json.dumps(rows, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=repr)
    return sha256_text(blob)


def atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def _first_existing(candidates: List[Path]) -> Path:
    for c in candidates:
        if c.exists():
            return c
    return candidates[0]


def resolve_paths(args: argparse.Namespace) -> Dict[str, Path]:
    here = Path(__file__).resolve().parent
    repo_root = here.parents[1]  # .../soma
    roster_candidates = [repo_root / ".soma/tier1/roster_v2.json", Path("/content/roster_v2.json")]
    engine_candidates = [here / "soma_v2_engine.py", repo_root / "soma_v2_engine.py",
                         Path("/content/soma_v2_engine.py")]
    benchmark_candidates = [here / BENCHMARK_FILENAME, Path("/content") / BENCHMARK_FILENAME]
    benchmark = (Path(args.benchmark).expanduser().resolve() if args.benchmark
                 else _first_existing(benchmark_candidates))
    paths = {
        "roster": Path(args.roster).expanduser().resolve() if args.roster else _first_existing(roster_candidates),
        "engine": Path(args.engine).expanduser().resolve() if args.engine else _first_existing(engine_candidates),
        "benchmark": benchmark,
        "out": Path(args.out).expanduser() if args.out else Path("n1_01_somacross_results.json"),
        "recovery_dir": (Path(args.recovery_dir).expanduser().resolve()
                         if getattr(args, "recovery_dir", None) else None),
    }
    # benchmark.prepare_cascade(output_dir, staging_dir) requires these next to the benchmark module.
    paths["v47_bundle"] = benchmark.parent / V47_BUNDLE_FILENAME
    paths["teacher_carts"] = benchmark.parent / "teacher_carts"
    return paths


def _require_paths(paths: Dict[str, Path]) -> List[str]:
    problems = []
    for k in ("roster", "engine", "benchmark"):
        if not paths[k].is_file():
            problems.append(f"missing {k}: {paths[k]}")
    v47 = paths.get("v47_bundle")
    if v47 is None or not v47.is_file():
        problems.append(f"missing benchmark prepare_cascade input: {v47}")
    tdir = paths.get("teacher_carts")
    if tdir is None or not tdir.is_dir():
        problems.append(f"missing benchmark teacher_carts dir: {tdir}")
    else:
        for fn in TEACHER_CART_SHA256:
            if not (tdir / fn).is_file():
                problems.append(f"missing teacher cart: {tdir / fn}")
    return problems


# --------------------------------------------------------------------------- #
# Roster / bundle validation (stdlib only, shared by dry run and GPU run)
# --------------------------------------------------------------------------- #
def load_roster(roster_path: Path) -> Tuple[dict, List[str]]:
    roster = json.loads(roster_path.read_text())
    problems: List[str] = []
    residual = roster.get("sets", {}).get("residual13")
    if not isinstance(residual, list) or len(residual) != 13:
        problems.append(f"roster sets.residual13 is not a 13-element list: {residual!r}")
        residual = []
    if len(set(residual)) != len(residual):
        problems.append("roster residual13 has duplicates")
    for tid in residual:
        if not isinstance(tid, int) or not (0 <= tid < 448):
            problems.append(f"residual id out of range: {tid!r}")
        if str(tid) not in roster.get("arm_map", {}):
            problems.append(f"roster arm_map missing residual id {tid}")
    bad_arm_values = sorted({v for v in roster.get("arm_map", {}).values() if v not in ARM_ORDER})
    if bad_arm_values:
        problems.append(f"roster arm_map has unknown arm values: {bad_arm_values}")
    return roster, problems


def read_bundle_manifest(bundle_path: Path) -> Tuple[dict, str, List[str]]:
    """Read manifest only; return (manifest, canonical manifest sha, problems)."""
    with tarfile.open(bundle_path, "r:gz") as tf:
        names = set(tf.getnames())
        if "manifest.json" not in names:
            raise ValueError("bundle has no manifest.json")
        manifest = json.loads(tf.extractfile("manifest.json").read().decode("utf-8"))
    canon = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
    problems: List[str] = []
    if manifest.get("n_skills") != 44:
        problems.append(f"manifest n_skills={manifest.get('n_skills')} != 44")
    if list(manifest.get("arms", [])) != ARM_ORDER:
        problems.append("manifest arms != canonical ARM_ORDER")
    if set(manifest.get("fp16_arms", [])) != FP16_ARMS:
        problems.append("manifest fp16_arms != benchmark fp16_arms set")
    files = manifest.get("files", {})
    for arm in ARM_ORDER:
        want_fp16 = arm in FP16_ARMS
        fn = f"1p5b_{arm}.{'soma_cart' if want_fp16 else 'tcart'}"
        meta = files.get(fn)
        if meta is None:
            problems.append(f"manifest missing 1.5B member {fn}")
            continue
        want_fmt = "fp16" if want_fp16 else "ternary_1p58b"
        if meta.get("format") != want_fmt:
            problems.append(f"{fn}: manifest format {meta.get('format')!r} != {want_fmt!r}")
        if fn not in names:
            problems.append(f"tar member missing: {fn}")
    for fn in files:
        if fn.startswith("1p5b_") and fn not in names:
            problems.append(f"backing tar member missing: {fn}")
    return manifest, sha256_bytes(canon), problems


def verify_bundle_1p5b_members(bundle_path: Path, manifest: dict) -> Tuple[int, int, List[str]]:
    """Check sha256/bytes of the 44 1.5B members (and count 3B members untouched)."""
    files = manifest.get("files", {})
    n_ok = 0
    bytes_ok = 0
    problems: List[str] = []
    with tarfile.open(bundle_path, "r:gz") as tf:
        for fn, meta in files.items():
            if not fn.startswith("1p5b_"):
                continue
            raw = tf.extractfile(fn).read()
            if sha256_bytes(raw) == meta.get("sha256"):
                n_ok += 1
            else:
                problems.append(f"sha256 mismatch: {fn}")
            if len(raw) == int(meta.get("bytes", -1)):
                bytes_ok += 1
            else:
                problems.append(f"size mismatch: {fn}")
    return n_ok, bytes_ok, problems


# --------------------------------------------------------------------------- #
# Benchmark-recovery cartridge loading (exact Stage-1 cart state)
# --------------------------------------------------------------------------- #
def load_recovery_carts(B, p15_map: Dict[str, str], fp16_arms, device):
    """Build carts15 exactly as benchmark lines 429-436, from the recovery staging fp16 carts.

    p15_map comes from benchmark.prepare_cascade(output_dir, staging_dir) in --recovery-dir mode:
    its staging entries were restored from the v4.7 cascade as fp16 soma_carts.  This function
    then applies the benchmark's own re-ternarization:
      fp16 arm        -> load_soma_cart(p, device)[0]
      ternary arm     -> pack_ternary_bytes(load_soma_cart(p, device)[0], tau=0.9)[1]
      simd_swar_c99   -> ... tau=0.55 (the only exception)
    A per-arm exception is recorded; it does not abort the other arms.
    """
    carts: Dict[str, dict] = {}
    errors: Dict[str, str] = {}
    loads_meta: Dict[str, dict] = {}
    fp16 = set(fp16_arms)
    for arm in ARM_ORDER:
        p = p15_map.get(arm)
        rec: Dict[str, Any] = {"path_name": Path(p).name if p else None,
                               "fp16": arm in fp16}
        try:
            if p is None:
                raise KeyError(f"p15_map has no entry for {arm}")
            base_cart = B.load_soma_cart(p, device)[0]
            if arm in fp16:
                cart = base_cart
            else:
                tau = 0.55 if arm == "simd_swar_c99" else 0.9
                rec["retau"] = tau
                cart = B.pack_ternary_bytes(base_cart, tau=tau)[1]
                del base_cart
            if not isinstance(cart, dict) or not cart:
                raise ValueError("decoded cart is empty / not a dict")
            carts[arm] = cart
            rec["loaded"] = True
        except Exception as e:  # noqa: BLE001 - record, keep going
            errors[arm] = f"{type(e).__name__}: {e}"
            rec["loaded"] = False
            rec["error"] = errors[arm]
            log(f"CART LOAD FAILED arm={arm} path={p}: {errors[arm]}")
        loads_meta[arm] = rec
    return carts, errors, loads_meta


# --------------------------------------------------------------------------- #
# Benchmark import and replicated item constructors
# --------------------------------------------------------------------------- #
def import_benchmark(benchmark_path: Path, engine_path: Path):
    """Import the (unmodified) benchmark module and the soma_v2_engine it bound."""
    for d in (str(engine_path.parent), str(benchmark_path.parent)):
        if d not in sys.path:
            sys.path.insert(0, d)
    name = "soma_n1_01_wave338_corrected_benchmark"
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


def build_train_items(B) -> List[Tuple[int, str, str]]:
    train_items: List[Tuple[int, str, str]] = (
        [(0, B.RSI_RUST_SYS, p) for _tid, p, _h in B.RSI_TRAIN_16]
        + [(1, B.ALGO_SYS, p) for p, _h in B.ALGO_TRAIN_8]
        + [(2, B.PY_SYS, p) for p, _h in B.PY_TRAIN_8]
        + [(3, B.SQL_SYS, p) for p, _e in B.SQL_TRAIN_8]
        + [(4, B.JSON_SYS, p) for p, _c in B.JSON_TRAIN_8]
        + [(5, B.MATH_SYS, p) for p, _v in B.MATH_TRAIN_8]
        + [(6, B.REGEX_SYS, p) for p, _p, _n in B.REGEX_TRAIN_8]
        + [(7, B.BASH_SYS, p) for p, _f, _e in B.BASH_TRAIN_8]
        + [(8, B.C_SYS, p) for p, _h in B.C_TRAIN_8]
        + [(9, B.AWK_SYS, p) for p, _fl, _si, _ex in B.AWK_TRAIN_8]
        + [(10, B.PROTO_SYS, p) for p, _h in B.PROTO_TRAIN_8]
        + [(11, B.GDP_SYS, p) for p, _h in B.GDP_TRAIN_8]
        + [(12, B.NUM_SYS, p) for p, _h in B.NUM_TRAIN_8]
        + [(13, B.SED_SYS, p) for p, _fl, _si, _ex in B.SED_TRAIN_8]
        + [(14, B.DSC_SYS, p) for p, _h in B.DSC_TRAIN_8]
        + [(15, B.FILE_SYS, B.fmt_repo_usr(files, hint)) for files, _tc, hint in B.REPO_TRAIN_8]
        + [(16, B.BIT_SYS, p) for p, _tc in B.BIT_TRAIN_8]
        + [(17, B.RING_SYS, p) for p, _tc in B.RING_TRAIN_8]
        + [(18, B.VEC_SYS, p) for p, _tc in B.VEC_TRAIN_8]
        + [(19, B.STR_SYS, p) for p, _tc in B.STR_TRAIN_8]
        + [(20, B.SORT_SYS, p) for p, _tc in B.SORT_TRAIN_8]
        + [(21, B.CFG_SYS, p) for p, _tc in B.CFG_TRAIN_8]
        + [(22, B.CRYPTO_SYS, p) for p, _tc in B.CRYPTO_TRAIN_8]
        + [(23, B.MAT_SYS, p) for p, _tc in B.MAT_TRAIN_8]
        + [(24, B.STATS_SYS, p) for p, _tc in B.STATS_TRAIN_8]
        + [(25, B.HASH_SYS, p) for p, _tc in B.HASH_TRAIN_8]
        + [(26, B.Q16_SYS, p) for p, _tc in B.Q16_TRAIN_8]
        + [(27, B.END_SYS, p) for p, _tc in B.END_TRAIN_8]
        + [(28, B.INTV_SYS, p) for p, _tc in B.INTV_TRAIN_8]
        + [(29, B.ARENA_SYS, p) for p, _tc in B.ARENA_TRAIN_8]
        + [(30, B.MI_SYS, p) for p, _tc in B.MI_TRAIN_8]
        + [(31, B.SWAR_SYS, p) for p, _tc in B.SWAR_TRAIN_8]
        + [(32, B.GRAPH_SYS, p) for p, _tc in B.GRAPH_TRAIN_8]
        + [(33, B.CODEC_SYS, p) for p, _tc in B.CODEC_TRAIN_8]
        + [(34, B.LEX_SYS, p) for p, _tc in B.LEX_TRAIN_8]
        + [(35, B.PID_SYS, p) for p, _tc in B.PID_TRAIN_8]
        + [(36, B.DSP_SYS, p) for p, _tc in B.DSP_TRAIN_8]
        + [(37, B.PHYS_SYS, p) for p, _tc in B.PHYS_TRAIN_8]
        + [(38, B.QS_SYS, p) for p, _tc in B.QS_TRAIN_8]
        + [(39, B.PIX_SYS, p) for p, _tc in B.PIX_TRAIN_8]
        + [(40, B.DSU_SYS, p) for p, _tc in B.DSU_TRAIN_8]
        + [(41, B.RLE_SYS, p) for p, _tc in B.RLE_TRAIN_8]
        + [(42, B.CSR_SYS, p) for p, _tc in B.CSR_TRAIN_8]
        + [(43, B.CONV_SYS, p) for p, _tc in B.CONV_TRAIN_8]
    )
    return train_items


def build_eval_items(B) -> List[Tuple[int, str, str, object, int]]:
    eval_items: List[Tuple[int, str, str, object, int]] = (
        [(0, B.RSI_RUST_SYS, p, h, 128) for _tid, p, h in B.RSI_UNSEEN_16]
        + [(1, B.ALGO_SYS, p, h, 220) for p, h in B.ALGO_UNSEEN_12]
        + [(2, B.PY_SYS, p, h, 200) for p, h in B.PY_UNSEEN_10]
        + [(3, B.SQL_SYS, p, e, 160) for p, e in B.SQL_UNSEEN_10]
        + [(4, B.JSON_SYS, p, c, 128) for p, c in B.JSON_UNSEEN_10]
        + [(5, B.MATH_SYS, p, v, 120) for p, v in B.MATH_UNSEEN_10]
        + [(6, B.REGEX_SYS, p, (pos, neg), 96) for p, pos, neg in B.REGEX_UNSEEN_10]
        + [(7, B.BASH_SYS, p, (files, exp), 96) for p, files, exp in B.BASH_UNSEEN_10]
        + [(8, B.C_SYS, p, h, 160) for p, h in B.C_UNSEEN_10]
        + [(9, B.AWK_SYS, p, (fl, sin, exp), 80) for p, fl, sin, exp in B.AWK_UNSEEN_10]
        + [(10, B.PROTO_SYS, p, h, 160) for p, h in B.PROTO_UNSEEN_10]
        + [(11, B.GDP_SYS, p, h, 220) for p, h in B.GDP_UNSEEN_10]
        + [(12, B.NUM_SYS, p, h, 160) for p, h in B.NUM_UNSEEN_10]
        + [(13, B.SED_SYS, p, (fl, sin, exp), 64) for p, fl, sin, exp in B.SED_UNSEEN_10]
        + [(14, B.DSC_SYS, p, h, 160) for p, h in B.DSC_UNSEEN_10]
        + [(15, B.FILE_SYS, B.fmt_repo_usr(files, hint), (files, tcode), 220) for files, tcode, hint in B.REPO_10]
        + [(16, B.BIT_SYS, p, tcode, 220) for p, tcode in B.BIT_UNSEEN_10]
        + [(17, B.RING_SYS, p, tcode, 220) for p, tcode in B.RING_UNSEEN_10]
        + [(18, B.VEC_SYS, p, tcode, 220) for p, tcode in B.VEC_UNSEEN_10]
        + [(19, B.STR_SYS, p, tcode, 220) for p, tcode in B.STR_UNSEEN_10]
        + [(20, B.SORT_SYS, p, tcode, 220) for p, tcode in B.SORT_UNSEEN_10]
        + [(21, B.CFG_SYS, p, tcode, 220) for p, tcode in B.CFG_UNSEEN_10]
        + [(22, B.CRYPTO_SYS, p, tcode, 220) for p, tcode in B.CRYPTO_UNSEEN_10]
        + [(23, B.MAT_SYS, p, tcode, 220) for p, tcode in B.MAT_UNSEEN_10]
        + [(24, B.STATS_SYS, p, tcode, 220) for p, tcode in B.STATS_UNSEEN_10]
        + [(25, B.HASH_SYS, p, tcode, 220) for p, tcode in B.HASH_UNSEEN_10]
        + [(26, B.Q16_SYS, p, tcode, 220) for p, tcode in B.Q16_UNSEEN_10]
        + [(27, B.END_SYS, p, tcode, 220) for p, tcode in B.END_UNSEEN_10]
        + [(28, B.INTV_SYS, p, tcode, 220) for p, tcode in B.INTV_UNSEEN_10]
        + [(29, B.ARENA_SYS, p, tcode, 220) for p, tcode in B.ARENA_UNSEEN_10]
        + [(30, B.MI_SYS, p, tcode, 220) for p, tcode in B.MI_UNSEEN_10]
        + [(31, B.SWAR_SYS, p, tcode, 220) for p, tcode in B.SWAR_UNSEEN_10]
        + [(32, B.GRAPH_SYS, p, tcode, 420) for p, tcode in B.GRAPH_UNSEEN_10]
        + [(33, B.CODEC_SYS, p, tcode, 240) for p, tcode in B.CODEC_UNSEEN_10]
        + [(34, B.LEX_SYS, p, tcode, 240) for p, tcode in B.LEX_UNSEEN_10]
        + [(35, B.PID_SYS, p, tcode, 220) for p, tcode in B.PID_UNSEEN_10]
        + [(36, B.DSP_SYS, p, tcode, 220) for p, tcode in B.DSP_UNSEEN_10]
        + [(37, B.PHYS_SYS, p, tcode, 220) for p, tcode in B.PHYS_UNSEEN_10]
        + [(38, B.QS_SYS, p, tcode, 220) for p, tcode in B.QS_UNSEEN_10]
        + [(39, B.PIX_SYS, p, tcode, 220) for p, tcode in B.PIX_UNSEEN_10]
        + [(40, B.DSU_SYS, p, tcode, 220) for p, tcode in B.DSU_UNSEEN_10]
        + [(41, B.RLE_SYS, p, tcode, 220) for p, tcode in B.RLE_UNSEEN_10]
        + [(42, B.CSR_SYS, p, tcode, 220) for p, tcode in B.CSR_UNSEEN_10]
        + [(43, B.CONV_SYS, p, tcode, 220) for p, tcode in B.CONV_UNSEEN_10]
    )
    return eval_items


def _eval_source_for(task_id: int) -> Tuple[str, str, int]:
    off = 0
    for arm, list_name, n in EVAL_SOURCE_LAYOUT:
        if task_id < off + n:
            return arm, list_name, task_id - off
        off += n
    raise IndexError(f"task id {task_id} outside the eval layout ({off} tasks)")


def validate_items(B, roster: dict, train_items, eval_items) -> Tuple[dict, List[str]]:
    problems: List[str] = []
    if len(train_items) != 360:
        problems.append(f"len(train_items)={len(train_items)} != 360")
    if len(eval_items) != 448:
        problems.append(f"len(eval_items)={len(eval_items)} != 448")
    if list(B.ARMS) != ARM_ORDER:
        problems.append("benchmark.ARMS != canonical ARM_ORDER")
    layout_arms = [a for a, _nm, n in EVAL_SOURCE_LAYOUT for _ in range(n)]
    if len(ARM_ORDER) != 44:
        problems.append(f"ARM_ORDER length {len(ARM_ORDER)} != 44")
    if len(EVAL_SOURCE_LAYOUT) != len(ARM_ORDER):
        problems.append("EVAL_SOURCE_LAYOUT length != 44")
    if sum(n for _a, _nm, n in EVAL_SOURCE_LAYOUT) != 448:
        problems.append("EVAL_SOURCE_LAYOUT does not sum to 448")
    layout_matches = False
    if list(B.ARMS) == ARM_ORDER and len(eval_items) == 448:
        eval_arms = [B.ARMS[c] for c, _s, _u, _t, _m in eval_items]
        layout_matches = eval_arms == layout_arms
        if not layout_matches:
            problems.append("eval_items arm labels do not match EVAL_SOURCE_LAYOUT order")
    for i, (c, s, u, t, m) in enumerate(eval_items):
        if not (isinstance(s, str) and isinstance(u, str) and isinstance(m, int)):
            problems.append(f"eval_items[{i}] has unexpected tuple types: "
                            f"{type(s).__name__},{type(u).__name__},{type(m).__name__}")
            break
    residual = [int(x) for x in roster["sets"]["residual13"]]
    arm_map = roster.get("arm_map", {})
    for tid in residual:
        if str(tid) not in arm_map:
            problems.append(f"arm_map missing residual {tid}")
            continue
        if B.ARMS[eval_items[tid][0]] != arm_map[str(tid)]:
            problems.append(f"roster arm_map[{tid}]={arm_map[str(tid)]!r} != eval_items arm {B.ARMS[eval_items[tid][0]]!r}")
    checks = {
        "n_train_items": len(train_items),
        "n_eval_items": len(eval_items),
        "arm_order_matches_benchmark": list(B.ARMS) == ARM_ORDER,
        "eval_source_layout_matches_eval_items_arms": layout_matches,
        "alpha_arms_missing_from_map_default_1.0": sorted(a for a in ARM_ORDER if a not in B.ALPHA_15_MAP),
        "bit_errata_0x97u_present": ("0x97u" in B.BIT_UNSEEN_10[8][1]),
        "bit_errata_0x95u_absent": ("0x95u" not in B.BIT_UNSEEN_10[8][1]),
    }
    return checks, problems


def describe_task(B, eval_items, idx: int, roster: dict) -> dict:
    arm_i, sysp, user, target, max_t = eval_items[idx]
    layout_arm, list_name, off = _eval_source_for(idx)
    return {
        "task_id": int(idx),
        "benchmark_arm_index": int(arm_i),
        "dataset_arm": B.ARMS[arm_i],
        "gold_arm_from_roster_arm_map": roster.get("arm_map", {}).get(str(idx)),
        "unseen_list": list_name,
        "unseen_index": int(off),
        "eval_layout_arm_consistent": layout_arm == B.ARMS[arm_i],
        "max_t": int(max_t),
        "system_sha256": sha256_text(sysp),
        "user_prompt_sha256": sha256_text(user),
        "user_prompt_chars": len(user),
        "target_sha256": target_fingerprint(target),
        "target_type": type(target).__name__,
        "prompt_source": f"benchmark eval_items[{idx}].system+user; {list_name}[{off}]; dataset arm={B.ARMS[arm_i]}",
        "target_source": f"benchmark eval_items[{idx}][3] (verifier target of {list_name}[{off}])",
    }


# --------------------------------------------------------------------------- #
# Dry run (no CUDA / no model)
# --------------------------------------------------------------------------- #
def dry_run(args, paths: Dict[str, Path]) -> int:
    print("=" * 88)
    print("N1-01 SomaCross pilot — DRY RUN (no --yes-run-gpu given)")
    print("=" * 88, flush=True)
    problems = _require_paths(paths)
    if problems:
        for p in problems:
            print("[N1-01] MISSING: " + p)
        print("[N1-01] dry run failed: required inputs missing. Nothing was run.")
        return 1
    print(f"[N1-01] roster    : {paths['roster']}")
    print(f"[N1-01] benchmark : {paths['benchmark']}")
    print(f"[N1-01] engine    : {paths['engine']}")
    print(f"[N1-01] v47 bundle: {paths['v47_bundle']}")
    print(f"[N1-01] teachers  : {paths['teacher_carts']}")
    print(f"[N1-01] out       : {paths['out']}")
    print(f"[N1-01] recovery-dir: {paths['recovery_dir'] or '<fresh temp dir at GPU run>'}")

    roster, rproblems = load_roster(paths["roster"])
    print(f"[N1-01] roster resident_sha={roster.get('roster_sha256')} file_sha={sha256_file(paths['roster'])}")
    print(f"[N1-01] residual13={roster.get('sets', {}).get('residual13')}")
    if rproblems:
        for p in rproblems:
            print("[N1-01] ROSTER PROBLEM: " + p)
        return 1

    # benchmark.prepare_cascade(output_dir, staging_dir) in --recovery-dir mode reads the v4.7
    # cascade + 3 teacher carts from the benchmark's own directory and restores the 44 fp16
    # 1.5B source carts into its staging dir; this is the exact Stage-1 cart source.
    manifest, manifest_canon_sha, mproblems = read_bundle_manifest(paths["v47_bundle"])
    bsha = sha256_file(paths["v47_bundle"])
    print(f"[N1-01] v47_bundle_sha={bsha} manifest_sha={manifest_canon_sha} "
          f"version={manifest.get('version')} n_skills={manifest.get('n_skills')} "
          f"fp16={len(manifest.get('fp16_arms', []))}")
    print(f"[N1-01] v47 bundle sha == expected 99efe3bc...: {bsha == EXPECTED_V47_BUNDLE_SHA256}")
    if bsha != EXPECTED_V47_BUNDLE_SHA256:
        print("[N1-01] V47 BUNDLE PROBLEM: sha differs from benchmark prepare_cascade's verify_sha256; GPU run would fail")
        return 1
    if mproblems:
        for p in mproblems:
            print("[N1-01] MANIFEST PROBLEM: " + p)
        return 1
    n_ok, bytes_ok, bproblems = verify_bundle_1p5b_members(paths["v47_bundle"], manifest)
    print(f"[N1-01] v47 1.5B members sha256-verified={n_ok}/44 size-verified={bytes_ok}/44")
    if bproblems:
        for p in bproblems[:20]:
            print("[N1-01] V47 BUNDLE PROBLEM: " + p)
        return 1
    t_ok = 0
    for fn, exp in TEACHER_CART_SHA256.items():
        got = sha256_file(paths["teacher_carts"] / fn)
        if got == exp:
            t_ok += 1
        else:
            print(f"[N1-01] TEACHER CART PROBLEM: {fn} sha={got} != {exp}")
    print(f"[N1-01] teacher carts sha-verified={t_ok}/3")
    if t_ok != 3:
        return 1
    print("[N1-01] GPU run will call benchmark.prepare_cascade(output_dir, fresh_staging_dir) and then build "
          "carts15 exactly as benchmark lines 429-436 (fp16 load_soma_cart; ternary pack_ternary_bytes "
          "tau=0.9, simd_swar_c99 tau=0.55) -- the exact benchmark Stage-1 cart state.")
    print(f"[N1-01] prior recovered v4.12 bundle sha (informational only): "
          f"{EXPECTED_RECONSTRUCTED_V412_BUNDLE_SHA256}")

    eng_sha = sha256_file(paths["engine"])
    prefix_ok = eng_sha.startswith(args.expected_engine_sha_prefix) if args.expected_engine_sha_prefix else True
    print(f"[N1-01] engine_sha={eng_sha} expected_prefix={args.expected_engine_sha_prefix!r} ok={prefix_ok}")
    if not prefix_ok:
        print("[N1-01] engine sha prefix mismatch — GPU run would refuse to start. "
              "Pass --expected-engine-sha-prefix '' to override deliberately.")
        return 1
    print(f"[N1-01] benchmark_sha={sha256_file(paths['benchmark'])}")

    # Static checks are always available; full item construction needs torch/sklearn/transformers.
    try:
        B, eng = import_benchmark(paths["benchmark"], paths["engine"])
    except Exception as e:  # noqa: BLE001
        print(f"[N1-01] dry-run benchmark import SKIPPED: {type(e).__name__}: {e}")
        print("[N1-01] expected on a CPU-only box without torch/sklearn/transformers. Static preflight done; "
              "no model was loaded and no GPU work was done.")
        return 0
    if Path(eng.__file__).resolve() != paths["engine"].resolve():
        print(f"[N1-01] WARNING: imported soma_v2_engine from {eng.__file__}, expected {paths['engine']}")
        return 1
    print(f"[N1-01] verify_c99_fenced identity (benchmark is engine): "
          f"{getattr(B, 'verify_c99_fenced', None) is getattr(eng, 'verify_c99_fenced', None)}; "
          f"module={getattr(getattr(eng, 'verify_c99_fenced', None), '__module__', None)}")
    train_items = build_train_items(B)
    eval_items = build_eval_items(B)
    checks, iproblems = validate_items(B, roster, train_items, eval_items)
    print("[N1-01] train_items=%d eval_items=%d alpha_default_arms=%s" %
          (checks["n_train_items"], checks["n_eval_items"], checks["alpha_arms_missing_from_map_default_1.0"]))
    print(f"[N1-01] bit_errata_0x97u_present={checks['bit_errata_0x97u_present']} "
          f"0x95u_absent={checks['bit_errata_0x95u_absent']}")
    ids = [int(x) for x in roster["sets"]["residual13"]]
    print(f"[N1-01] eval_items[448] sha256={eval_items_fingerprint(eval_items)}")
    print(f"[N1-01] eval_items[residual13] sha256={eval_items_fingerprint(eval_items, ids)}")
    print("[N1-01] residual plan: " + ", ".join(
        f"{t}:{describe_task(B, eval_items, t, roster)['dataset_arm']}/max_t={eval_items[t][4]}" for t in ids))
    if iproblems:
        for p in iproblems:
            print("[N1-01] ITEM PROBLEM: " + p)
        return 1
    print("[N1-01] dry run OK. To run for real on an L4 (CUDA required):")
    print("[N1-01]   python -u experiment_n1_01_somacross_pilot.py "
          "--roster <roster_v2.json> --recovery-dir /content/n1_01_recovery "
          "--out /content/n1_01_somacross_results.json --yes-run-gpu")
    return 0


# --------------------------------------------------------------------------- #
# GPU run
# --------------------------------------------------------------------------- #
def run_pilot(args, paths: Dict[str, Path], t_start: float) -> int:
    try:
        import torch
        import torch.nn.functional as F
    except Exception as e:  # noqa: BLE001
        raise SystemExit(
            f"[N1-01] --yes-run-gpu needs a CUDA PyTorch environment, but importing torch failed: "
            f"{type(e).__name__}: {e}. Nothing was run. Omit --yes-run-gpu for the CPU dry run."
        )

    engine_sha = sha256_file(paths["engine"])
    if args.expected_engine_sha_prefix and not engine_sha.startswith(args.expected_engine_sha_prefix):
        raise SystemExit(
            f"[N1-01] soma_v2_engine sha256={engine_sha} does not start with expected "
            f"{args.expected_engine_sha_prefix!r}. Refusing to run. (Override deliberately with "
            f"--expected-engine-sha-prefix ''.)"
        )
    if not torch.cuda.is_available():
        raise SystemExit(
            "[N1-01] --yes-run-gpu was given but torch.cuda.is_available() is False. "
            "This pilot is designed for a CUDA L4 and refuses to run on CPU. Nothing was run. "
            "Use the default (no --yes-run-gpu) for the dry-run preflight."
        )

    try:
        B, eng = import_benchmark(paths["benchmark"], paths["engine"])
    except Exception as e:  # noqa: BLE001
        raise SystemExit(
            f"[N1-01] --yes-run-gpu could not import the benchmark / its dependencies "
            f"(torch, transformers, scikit-learn, ~60 sibling modules): {type(e).__name__}: {e}. "
            "Nothing was run."
        )
    imported_engine = Path(eng.__file__).resolve()
    if imported_engine != paths["engine"].resolve():
        raise SystemExit(f"[N1-01] imported soma_v2_engine from {imported_engine}, expected {paths['engine']}")
    if sha256_file(imported_engine) != engine_sha:
        raise SystemExit("[N1-01] imported engine sha differs from the pre-computed engine sha")

    verify_c99 = getattr(eng, "verify_c99_fenced", None)
    verify_c99_identity_ok = (
        callable(verify_c99)
        and getattr(B, "verify_c99_fenced", None) is verify_c99
        and getattr(verify_c99, "__module__", "") == "soma_v2_engine"
    )
    if not verify_c99_identity_ok:
        raise SystemExit("[N1-01] benchmark.verify_c99_fenced is not soma_v2_engine.verify_c99_fenced")

    roster, rproblems = load_roster(paths["roster"])
    if rproblems:
        raise SystemExit("[N1-01] roster validation failed: " + "; ".join(rproblems))
    residual_ids = [int(x) for x in roster["sets"]["residual13"]]

    v47_sha = sha256_file(paths["v47_bundle"])
    if v47_sha != EXPECTED_V47_BUNDLE_SHA256:
        raise SystemExit(
            "[N1-01] v47 bundle sha mismatch: benchmark.prepare_cascade would reject it. "
            f"got {v47_sha}, expected {EXPECTED_V47_BUNDLE_SHA256}")
    v47_manifest, v47_manifest_sha, v47problems = read_bundle_manifest(paths["v47_bundle"])
    if v47problems:
        raise SystemExit("[N1-01] v47 bundle manifest validation failed: " + "; ".join(v47problems))
    teacher_sha_record = {}
    for _fn, _exp in TEACHER_CART_SHA256.items():
        _got = sha256_file(paths["teacher_carts"] / _fn)
        if _got != _exp:
            raise SystemExit(f"[N1-01] teacher cart sha mismatch: {_fn} got {_got}, expected {_exp}")
        teacher_sha_record[_fn] = _got
    bench_sha = sha256_file(paths["benchmark"])
    roster_file_sha = sha256_file(paths["roster"])

    device = torch.device("cuda")
    cap = torch.cuda.get_device_capability(0)
    dtype = torch.bfloat16 if cap[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    print("=" * 94)
    log(f"SomaCross pilot: 13 residual tasks x 44 arms on {hw}; dtype={dtype}; seed={args.seed}")
    log(f"v47 bundle={paths['v47_bundle']} sha256={v47_sha}")
    log(f"v47 manifest sha256={v47_manifest_sha} version={v47_manifest.get('version')} "
        f"members={len(v47_manifest.get('files', {}))}")
    log(f"teacher carts sha-verified: {len(teacher_sha_record)}/3")
    log(f"engine={paths['engine']} sha256={engine_sha}")
    log(f"benchmark sha256={bench_sha} roster file sha256={roster_file_sha}")
    log("No Stage-2 / 3B calls: the pilot only uses the 1.5B host and benchmark prepare_cascade staging carts.")
    print("=" * 94, flush=True)

    B.ensure_rustc()

    tok = B.AutoTokenizer.from_pretrained(HOST_1P5B)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    def fmt(sys_p: str, usr_p: str) -> str:
        return tok.apply_chat_template(
            [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}],
            tokenize=False, add_generation_prompt=True)

    train_items = build_train_items(B)
    eval_items = build_eval_items(B)
    checks, iproblems = validate_items(B, roster, train_items, eval_items)
    if iproblems:
        raise SystemExit("[N1-01] eval_items validation failed: " + "; ".join(iproblems))
    log(f"eval_items={len(eval_items)} train_items={len(train_items)} "
        f"residual13={residual_ids}")

    tr_txt = [fmt(s, u) for _c, s, u in train_items]
    ev_txt = [fmt(s, u) for _c, s, u, _t, _m in eval_items]
    tr_sys = [s for _c, s, _u in train_items]
    ev_sys = [s for _c, s, _u, _t, _m in eval_items]
    tr_usr = [u for _c, _s, u in train_items]
    ev_usr = [u for _c, _s, u, _t, _m in eval_items]
    ytr = torch.tensor([c for c, _s, _u in train_items], device=device)

    vec_sys = B.TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
    Xtr_sys = torch.tensor(vec_sys.fit_transform(tr_sys).toarray(), device=device, dtype=torch.float32)
    Xev_sys = torch.tensor(vec_sys.transform(ev_sys).toarray(), device=device, dtype=torch.float32)

    vec_uw = B.TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True,
                               token_pattern=r"[A-Za-z0-9_]+")
    Xtr_uw = torch.tensor(vec_uw.fit_transform(tr_usr).toarray(), device=device, dtype=torch.float32)
    Xev_uw = torch.tensor(vec_uw.transform(ev_usr).toarray(), device=device, dtype=torch.float32)

    vec_uc = B.TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
    Xtr_uc = torch.tensor(vec_uc.fit_transform(tr_usr).toarray(), device=device, dtype=torch.float32)
    Xev_uc = torch.tensor(vec_uc.transform(ev_usr).toarray(), device=device, dtype=torch.float32)

    # STAGE 1 (benchmark lines 411-427): 1.5B + Dual-TFIDF Ridge + per-arm DoRA alpha.
    m15 = B.AutoModelForCausalLM.from_pretrained(
        HOST_1P5B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    m15.eval()
    B.quantize_spine_asym_4bit_inplace(m15, 64)
    n15 = len(m15.model.layers)
    full15 = {0, 4, 8, 12, 16, 20, 24, n15 - 1}
    for i in range(n15):
        m15.model.layers[i] = B.O1MaskWrapper(m15.model.layers[i], sink=4, win=128, enabled=(i not in full15))
    log(f"host loaded: layers={n15}; 4bit spine group=64; O1Mask full={sorted(full15)}")

    emb15 = m15.get_input_embeddings()
    with torch.no_grad():
        Etr_15 = torch.stack([F.normalize(emb15(tok(t, return_tensors="pt").input_ids.to(device)).float().mean(dim=1).squeeze(0), dim=0) for t in tr_txt])
        Eev_15 = torch.stack([F.normalize(emb15(tok(t, return_tensors="pt").input_ids.to(device)).float().mean(dim=1).squeeze(0), dim=0) for t in ev_txt])
        Xtr_15 = F.normalize(torch.cat([Etr_15, 1.5 * Xtr_sys, 1.5 * Xtr_uw, 1.2 * Xtr_uc], dim=1), dim=1)
        Xev_15 = F.normalize(torch.cat([Eev_15, 1.5 * Xev_sys, 1.5 * Xev_uw, 1.2 * Xev_uc], dim=1), dim=1)
        W15 = B.fit_ridge(Xtr_15, ytr, len(B.ARMS), lam=0.005)
        pred15 = (Xev_15 @ W15).argmax(dim=1).tolist()

    standard_router_arm = {tid: B.ARMS[pred15[tid]] for tid in residual_ids}
    arm_map = roster.get("arm_map", {})
    rm = [(int(k), v, B.ARMS[pred15[int(k)]]) for k, v in arm_map.items()]
    n_arm_map = len(rm)
    n_arm_map_match = sum(1 for _i, gold, routed in rm if gold == routed)
    log(f"router fitted: train={len(train_items)} eval={len(eval_items)}; "
        f"roster arm_map agreement (gold dataset arm vs router) = {n_arm_map_match}/{n_arm_map}")
    for tid in residual_ids:
        gold = arm_map.get(str(tid))
        log(f"  router task={tid} standard_router_arm={standard_router_arm[tid]} gold_arm={gold} "
            f"agree={standard_router_arm[tid] == gold}")

    # ------------------------------------------------------------------ #
    # Exact benchmark Stage-1 cart state: benchmark.prepare_cascade(...)
    # ------------------------------------------------------------------ #
    recovery_dir_arg = paths.get("recovery_dir")
    _tmp_out_ctx = None
    if recovery_dir_arg is not None:
        recovery_out_dir = Path(recovery_dir_arg)
        recovery_out_dir.mkdir(parents=True, exist_ok=True)
    else:
        _tmp_out_ctx = tempfile.TemporaryDirectory(prefix="n1-01-recovery-out-")
        recovery_out_dir = Path(_tmp_out_ctx.name)
    try:
        with tempfile.TemporaryDirectory(prefix="n1-01-staging-") as _stage_tmp:
            log(f"benchmark.prepare_cascade(output_dir={recovery_out_dir}, staging_dir=<fresh temp>) ...")
            (p15_map, p3_map, fp16_arms_prep, prepared_bundle_mb,
             prepared_bundle_sha_ret) = B.prepare_cascade(recovery_out_dir, Path(_stage_tmp))
            prepared_bundle_path = recovery_out_dir / "soma_v412_reconstructed_ternary_44skill.soma_cascade"
            prepared_bundle_sha = sha256_file(prepared_bundle_path)
            if prepared_bundle_sha != prepared_bundle_sha_ret:
                raise SystemExit("[N1-01] prepare_cascade bundle sha differs from the returned sha")
            if set(fp16_arms_prep) != FP16_ARMS:
                raise SystemExit("[N1-01] prepare_cascade fp16_arms != benchmark fp16 arm set")
            _gm, generated_manifest_sha, _gmproblems = read_bundle_manifest(prepared_bundle_path)
            if _gmproblems:
                raise SystemExit("[N1-01] prepared bundle manifest validation failed: " + "; ".join(_gmproblems))
            log(f"prepared reconstructed v4.12 bundle: {prepared_bundle_path} sha256={prepared_bundle_sha} "
                f"mb={prepared_bundle_mb} manifest_sha256={generated_manifest_sha}")
            log(f"prepared bundle sha == prior recovered sha: "
                f"{prepared_bundle_sha == EXPECTED_RECONSTRUCTED_V412_BUNDLE_SHA256}; "
                f"manifest sha == prior: {generated_manifest_sha == EXPECTED_RECONSTRUCTED_V412_MANIFEST_CANONICAL_SHA256}")
            carts15, cart_errors, cart_loads_meta = load_recovery_carts(
                B, p15_map, fp16_arms_prep, device)
            recovery_info = {
                "output_dir": str(recovery_out_dir),
                "bundle_path": str(prepared_bundle_path),
                "bundle_sha256": prepared_bundle_sha,
                "bundle_mb": float(prepared_bundle_mb),
                "manifest_canonical_sha256": generated_manifest_sha,
                "equals_prior_reconstructed_v412_sha":
                    prepared_bundle_sha == EXPECTED_RECONSTRUCTED_V412_BUNDLE_SHA256,
                "manifest_equals_prior_reconstructed_v412_sha":
                    generated_manifest_sha == EXPECTED_RECONSTRUCTED_V412_MANIFEST_CANONICAL_SHA256,
                "fp16_arms": sorted(fp16_arms_prep),
                "n_p15_map": len(p15_map),
                "n_p3_map": len(p3_map),
            }
    finally:
        if _tmp_out_ctx is not None:
            _tmp_out_ctx.cleanup()
    log(f"1.5B carts loaded={len(carts15)}/44 cart_errors={len(cart_errors)} from exact benchmark Stage-1 cart state")

    keys15 = sorted(set().union(*[c.keys() for c in carts15.values()])) if carts15 else []
    cart_keyset_sizes = sorted({len(c) for c in carts15.values()})
    cart_keysets_identical = len({frozenset(c.keys()) for c in carts15.values()}) == 1
    if not cart_keysets_identical:
        log(f"WARNING: loaded cart key sets differ (sizes={cart_keyset_sizes}); arm-specific DORA failures will be recorded")
    bw15 = {k: getattr(m15.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone() for k in keys15}
    rn15 = {k: w.float().norm(dim=1, keepdim=True).clamp_min(1e-8) for k, w in bw15.items()}
    alpha_values = {arm: float(B.ALPHA_15_MAP.get(arm, 1.0)) for arm in B.ARMS}
    log(f"cart keys={len(keys15)}; alpha values: "
        f"{ {a: round(alpha_values[a], 4) for a in B.ARMS if a not in B.ALPHA_15_MAP} } are default 1.0")

    # Task metadata (provenance / prompt & target sources)
    task_desc: Dict[int, dict] = {tid: describe_task(B, eval_items, tid, roster) for tid in residual_ids}
    for tid in residual_ids:
        task_desc[tid]["prompt_sha256"] = sha256_text(ev_txt[tid])
        task_desc[tid]["prompt_chars"] = len(ev_txt[tid])
        task_desc[tid]["standard_router_arm"] = standard_router_arm[tid]

    result: Dict[str, Any] = {
        "schema": SCHEMA,
        "experiment": EXPERIMENT,
        "status": "running",
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t_start)),
        "argv": sys.argv,
        "seed": int(args.seed),
        "host_model": HOST_1P5B,
        "stage2_3b_calls": 0,
        "stage2_used": False,
        "device": {"type": "cuda", "name": hw, "capability": [int(cap[0]), int(cap[1])], "dtype": str(dtype)},
        "versions": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "transformers": getattr(B, "__dict__", {}).get("__version__", None) or _safe_version("transformers"),
            "sklearn": _safe_version("sklearn"),
        },
        "provenance": {
            "benchmark": {"path": str(paths["benchmark"]), "sha256": bench_sha},
            "roster": {"path": str(paths["roster"]), "file_sha256": roster_file_sha,
                       "roster_sha256_field": roster.get("roster_sha256"),
                       "roster_id": roster.get("roster_id")},
            "v47_bundle": {"path": str(paths["v47_bundle"]), "sha256": v47_sha},
            "teacher_carts": teacher_sha_record,
            "recovery": {
                "mode": "benchmark.prepare_cascade(output_dir, fresh temp staging_dir), same as benchmark main --recovery-dir",
                **recovery_info,
            },
            "engine": {"path": str(paths["engine"]), "sha256": engine_sha,
                       "expected_sha_prefix": args.expected_engine_sha_prefix,
                       "verify_c99_fenced_module": getattr(verify_c99, "__module__", None),
                       "verify_c99_fenced_is_benchmark_symbol": verify_c99_identity_ok},
            "cart_state_source": (
                "benchmark.prepare_cascade staging p15_map -> benchmark carts15 lines 429-436: "
                "15 fp16 arms load_soma_cart(...)[0]; 29 ternary arms pack_ternary_bytes("
                "load_soma_cart(...)[0], tau=0.9) except simd_swar_c99 tau=0.55. "
                "This is the EXACT benchmark Stage-1 cart state."),
            "alpha_source": "benchmark.ALPHA_15_MAP (missing -> 1.0, exactly as benchmark line 442)",
            "alpha_values": alpha_values,
            "alpha_default_arms": sorted(a for a in ARM_ORDER if a not in B.ALPHA_15_MAP),
            "eval_items_fingerprint_448": eval_items_fingerprint(eval_items),
            "eval_items_fingerprint_residual13": eval_items_fingerprint(eval_items, residual_ids),
            "arm_order": list(ARM_ORDER),
            "fp16_arms": sorted(FP16_ARMS),
        },
        "checks": {
            **checks,
            "residual13": residual_ids,
            "residual13_arm_map_matches_dataset_arm": all(
                arm_map.get(str(tid)) == B.ARMS[eval_items[tid][0]] for tid in residual_ids),
            "roster_arm_map_is_dataset_gold_arm_not_router_prediction": True,
            "router_arm_map_agreement": {"n_ids": n_arm_map, "n_match": n_arm_map_match},
            "cart_keyset_sizes": cart_keyset_sizes,
            "cart_keysets_identical": cart_keysets_identical,
            "cart_keys": [list(k) for k in keys15],
            "cart_load_errors": cart_errors,
            "cart_loads": cart_loads_meta,
        },
        "items": [task_desc[tid] for tid in residual_ids],
        "router": {
            "model": "TF-IDF(char_wb 3-5 sys) + TF-IDF(word 1-2 user) + TF-IDF(char_wb 3-5 user) + host embedding mean; F.normalize; Ridge lam=0.005",
            "note": "standard_router_arm = ARMS[pred15[task_id]] recomputed exactly as benchmark lines 391-427. "
                    "roster arm_map is the dataset/gold arm, not a router prediction (do not use it as standard_router_arm).",
            "residual_standard_router_arms": {str(t): standard_router_arm[t] for t in residual_ids},
            "residual_gold_arms": {str(t): arm_map.get(str(t)) for t in residual_ids},
            "arm_map_agreement_all_available": {"n_ids": n_arm_map, "n_match": n_arm_map_match},
        },
        "matrix": [],
        "progress": {"arms_done": 0, "cells_done": 0},
    }

    out_path: Path = paths["out"]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(out_path, result)
    log(f"writing partial/final result to {out_path}")

    matrix: List[dict] = []
    arms_done = 0
    t_loop = time.time()
    try:
        with torch.no_grad():
            for ai, arm in enumerate(B.ARMS):
                arm_t0 = time.time()
                a_scale = B.ALPHA_15_MAP.get(arm, 1.0)
                arm_cart = carts15.get(arm)
                dora_ok = False
                err_label = None
                dora: Dict[Any, Any] = {}
                if arm_cart is None:
                    err_label = "CART_LOAD_ERROR: " + cart_errors.get(arm, "cart not loaded")
                else:
                    try:
                        B.apply_svd_guarded_hive(m15, bw15, [arm_cart], orthogonal=True)
                        dora = {
                            k: (rn15[k] * F.normalize(
                                bw15[k].float() + a_scale * (
                                    getattr(m15.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().float()
                                    - bw15[k].float()), dim=1, eps=1e-8)).to(bw15[k].dtype)
                            for k in keys15
                        }
                        for k, w in dora.items():
                            getattr(m15.model.layers[k[0]].layer.self_attn, k[1]).weight.copy_(w)
                        dora_ok = True
                    except Exception as e:  # noqa: BLE001
                        err_label = f"DORA_ERROR {type(e).__name__}: {e}"
                        log(f"DORA FAILED arm={arm}: {err_label}")

                for tid in residual_ids:
                    max_t = int(eval_items[tid][4])
                    std_arm = standard_router_arm[tid]
                    desc = task_desc[tid]
                    row = {
                        "task_id": int(tid),
                        "arm": arm,
                        "arm_index": int(ai),
                        "standard_router_arm": std_arm,
                        "arm_pass": False,
                        "gen_sha256": None,
                        "gen_chars": None,
                        "verify_error": None,
                        "verify_error_truncated": False,
                        "max_t": max_t,
                        "prompt_sha256": desc["prompt_sha256"],
                        "target_sha256": desc["target_sha256"],
                        "system_sha256": desc["system_sha256"],
                        "prompt_source": desc["prompt_source"],
                        "target_source": desc["target_source"],
                        "gold_arm_from_roster_arm_map": desc["gold_arm_from_roster_arm_map"],
                        "is_standard_router_arm": arm == std_arm,
                        "row_status": "evaluated",
                        "elapsed_s": None,
                    }
                    cell_t0 = time.time()
                    if not dora_ok:
                        row["verify_error"] = err_label
                        row["row_status"] = "cart_load_error" if arm_cart is None else "dora_error"
                    else:
                        try:
                            enc = tok([ev_txt[tid]], return_tensors="pt", padding=True).to(device)
                            in_len = enc["input_ids"].shape[1]
                            out = m15.generate(**enc, max_new_tokens=max_t, do_sample=False,
                                               pad_token_id=tok.eos_token_id)
                            raw = tok.decode(out[0][in_len:], skip_special_tokens=True)
                            row["gen_sha256"] = sha256_text(raw)
                            row["gen_chars"] = len(raw)
                            try:
                                ok, err = B.verify(arm, raw, eval_items[tid][3])
                                ok = bool(ok)
                                err_s = "" if err is None else str(err)
                            except Exception as e:  # noqa: BLE001
                                ok = False
                                err_s = f"VERIFY_EXCEPTION {type(e).__name__}: {e}"
                            row["arm_pass"] = ok
                            if len(err_s) > MAX_VERIFY_ERROR_CHARS:
                                row["verify_error_truncated"] = True
                                err_s = err_s[:MAX_VERIFY_ERROR_CHARS] + "…[truncated]"
                            row["verify_error"] = err_s
                        except Exception as e:  # noqa: BLE001
                            row["row_status"] = "generation_error"
                            row["verify_error"] = f"GENERATION_ERROR {type(e).__name__}: {e}"
                    row["elapsed_s"] = round(time.time() - cell_t0, 3)
                    matrix.append(row)
                    if not row["arm_pass"]:
                        short_err = (row["verify_error"] or "").replace("\n", " ")[:110]
                    else:
                        short_err = "ok"
                    print(f"[N1-01] arm {ai + 1:02d}/44 {arm:<16s} | task {tid:3d} max_t={max_t:3d} | "
                          f"pass={int(bool(row['arm_pass']))} | nonrouted={int(arm != std_arm)} | "
                          f"{row['elapsed_s']:.2f}s | {short_err}", flush=True)

                arms_done = ai + 1
                n_arm_pass = sum(1 for r in matrix if r["arm"] == arm and r["arm_pass"])
                log(f"arm {arms_done:02d}/44 {arm:<16s} done: {n_arm_pass}/13 pass | "
                    f"arm_s={time.time() - arm_t0:.1f} elapsed_s={time.time() - t_start:.1f}")
                result["matrix"] = matrix
                result["progress"] = {"arms_done": arms_done, "cells_done": len(matrix)}
                atomic_write_json(out_path, result)
    except Exception as e:  # noqa: BLE001
        result["status"] = "aborted"
        result["matrix"] = matrix
        result["abort_error"] = f"{type(e).__name__}: {e}"
        result["progress"] = {"arms_done": arms_done, "cells_done": len(matrix)}
        result["elapsed_s"] = round(time.time() - t_start, 1)
        atomic_write_json(out_path, result)
        raise

    _finalize_result(result, matrix, residual_ids, standard_router_arm, task_desc, t_start, t_loop)
    result["status"] = "complete"
    atomic_write_json(out_path, result)

    _print_summary(result)
    log(f"result_json={out_path}")
    return 0


def _safe_version(module_name: str):
    try:
        import importlib
        return getattr(importlib.import_module(module_name), "__version__", None)
    except Exception:  # noqa: BLE001
        return None


def _finalize_result(result, matrix, residual_ids, standard_router_arm, task_desc,
                     t_start: float, t_loop: float):
    index = {(r["task_id"], r["arm"]): r for r in matrix}
    for r in matrix:
        routed = index.get((r["task_id"], r["standard_router_arm"]))
        r["routed_arm_pass"] = bool(routed["arm_pass"]) if routed is not None else None
        r["newly_solved_by_this_arm"] = bool(
            r["arm_pass"] and r["arm"] != r["standard_router_arm"] and r["routed_arm_pass"] is False)

    by_task: Dict[int, List[dict]] = {int(t): [] for t in residual_ids}
    for r in matrix:
        by_task[int(r["task_id"])].append(r)

    per_task = []
    n_newly = 0
    n_routed_pass = 0
    n_any_pass = 0
    for tid in residual_ids:
        rows = by_task[int(tid)]
        std = standard_router_arm[int(tid)]
        routed_pass = bool(index[(int(tid), std)]["arm_pass"]) if (int(tid), std) in index else None
        passing = [r["arm"] for r in rows if r["arm_pass"]]
        nonrouted_passing = [a for a in passing if a != std]
        newly_solved = (routed_pass is False) and bool(nonrouted_passing)
        if newly_solved:
            n_newly += 1
        if routed_pass:
            n_routed_pass += 1
        if passing:
            n_any_pass += 1
        per_task.append({
            "task_id": int(tid),
            "standard_router_arm": std,
            "gold_arm_from_roster_arm_map": task_desc[int(tid)].get("gold_arm_from_roster_arm_map"),
            "max_t": task_desc[int(tid)].get("max_t"),
            "routed_arm_pass": bool(routed_pass) if routed_pass is not None else None,
            "newly_solved_by_nonrouted_arm": bool(newly_solved),
            "n_arms_pass": len(passing),
            "n_nonrouted_arms_pass": len(nonrouted_passing),
            "passing_arms": passing,
            "nonrouted_passing_arms": nonrouted_passing,
            "prompt_sha256": task_desc[int(tid)].get("prompt_sha256"),
            "target_sha256": task_desc[int(tid)].get("target_sha256"),
            "prompt_source": task_desc[int(tid)].get("prompt_source"),
            "target_source": task_desc[int(tid)].get("target_source"),
        })

    per_arm = []
    for arm in ARM_ORDER:
        rows = [r for r in matrix if r["arm"] == arm]
        n_pass = sum(1 for r in rows if r["arm_pass"])
        n_routed_tasks = sum(1 for r in rows if r["is_standard_router_arm"])
        # Keep this per-arm count separate from the task-level gate count
        # ``n_routed_pass``; reusing the name shadowed the gate total with the
        # last arm's value (lead erratum 2026-12-20 after the first run).
        n_routed_pass_arm = sum(1 for r in rows if r["is_standard_router_arm"] and r["arm_pass"])
        new_tasks = [int(r["task_id"]) for r in rows
                     if r["arm_pass"] and not r["routed_arm_pass"] and r["arm"] != standard_router_arm[r["task_id"]]]
        per_arm.append({
            "arm": arm,
            "n_arm_pass_on_residual13": n_pass,
            "n_tasks_where_this_arm_is_standard_router_arm": n_routed_tasks,
            "n_routed_task_passes": n_routed_pass_arm,
            "n_newly_solved_tasks_if_nonrouted": len(new_tasks),
            "newly_solved_tasks_if_nonrouted": new_tasks,
        })

    if n_newly >= PRE_REGISTERED_PILOT_THRESHOLD:
        verdict = "PASS_PILOT__PROCEED_TO_FRONTIER85_CONFIRMATION"
        verdict_short = "PASS"
    elif n_newly == 1:
        verdict = "ONE_NEW_SOLVE__INFORMATION_ONLY_NO_PROMOTION"
        verdict_short = "INFO_ONLY"
    else:
        verdict = "KILL__ZERO_NEW_SOLVES"
        verdict_short = "KILL"

    errors = []
    for r in matrix:
        if r["row_status"] != "evaluated":
            errors.append({"task_id": r["task_id"], "arm": r["arm"], "kind": r["row_status"],
                           "error": r["verify_error"]})
    unresolved = {
        "cart_load_error_arms": sorted(set(r["arm"] for r in matrix if r["row_status"] == "cart_load_error")),
        "dora_error_arms": sorted(set(r["arm"] for r in matrix if r["row_status"] == "dora_error")),
        "generation_error_cells": sum(1 for r in matrix if r["row_status"] == "generation_error"),
        "n_rows": len(matrix),
    }
    gate_issues = []
    if unresolved["cart_load_error_arms"] or unresolved["dora_error_arms"]:
        gate_issues.append("some arms failed to load/dora; matrix is incomplete (not interpretable as the 44-arm gate)")
    if unresolved["generation_error_cells"]:
        gate_issues.append("some generation cells errored")
    if n_routed_pass > 0:
        gate_issues.append(f"standard routed arm passed {n_routed_pass}/13 tasks in this bundle state "
                           f"(these tasks were residual13 under the benchmark protocol)")

    result["matrix"] = matrix
    result["per_task"] = per_task
    result["per_arm"] = per_arm
    result["gates"] = {
        "pre_registered_criteria": {
            "pilot_stage": "at least 2 of residual13 newly pass via a non-routed arm on one greedy sample",
            "pilot_threshold_newly_solved_tasks": PRE_REGISTERED_PILOT_THRESHOLD,
            "confirmation_not_run_in_pilot": "frontier85 wins-losses >= 3 AND one-sided exact McNemar p <= 0.05 "
                                             "AND canary35 confirmed regressions == 0",
            "if_one_new_solve": "information only, no promotion",
            "if_zero_new_solves": "KILL",
            "definition_newly_solved": "routed_arm_pass == False AND exists arm != standard_router_arm with arm_pass == True "
                                      "(one greedy sample per (task, arm), no retries/feedback)",
        },
        "n_tasks": len(residual_ids),
        "n_arms": len(ARM_ORDER),
        "n_generations_attempted": len(matrix),
        "n_arm_task_passes": sum(1 for r in matrix if r["arm_pass"]),
        "n_routed_arm_pass_tasks": n_routed_pass,
        "n_any_arm_pass_tasks": n_any_pass,
        "n_newly_solved_tasks": n_newly,
        "newly_solved_tasks": [int(p["task_id"]) for p in per_task if p["newly_solved_by_nonrouted_arm"]],
        "pilot_gate_threshold_met": n_newly >= PRE_REGISTERED_PILOT_THRESHOLD,
        "pilot_verdict": verdict,
        "pilot_verdict_short": verdict_short,
        "pilot_gate_interpretable": len(gate_issues) == 0,
        "pilot_gate_issues": gate_issues,
        "frontier85_confirmation_evaluated": False,
        "frontier85_confirmation_required": {"wins_minus_losses_ge": 3, "one_sided_exact_mcnemar_p_le": 0.05,
                                              "canary35_confirmed_regressions_eq": 0},
        "canary35_evaluated": False,
    }
    result["unresolved"] = unresolved
    result["errors"] = errors
    result["elapsed_s"] = round(time.time() - t_start, 1)
    result["loop_s"] = round(time.time() - t_loop, 1)


def _print_summary(result: dict) -> None:
    log("================ N1-01 SomaCross pilot summary ================")
    log(f"cells={len(result['matrix'])}  arm_task_passes={result['gates']['n_arm_task_passes']}  "
        f"routed_pass_tasks={result['gates']['n_routed_arm_pass_tasks']}/13  "
        f"newly_solved={result['gates']['n_newly_solved_tasks']}/13")
    for p in result["per_task"]:
        arms = ",".join(p["nonrouted_passing_arms"][:6])
        if len(p["nonrouted_passing_arms"]) > 6:
            arms += ",..."
        log(f"task {p['task_id']:3d} std={p['standard_router_arm']:<15s} routed_pass={p['routed_arm_pass']} "
            f"newly_solved={p['newly_solved_by_nonrouted_arm']} n_nonrouted_pass={p['n_nonrouted_arms_pass']} "
            f"arms=[{arms}]")
    top = sorted(result["per_arm"], key=lambda a: (-a["n_newly_solved_tasks_if_nonrouted"], -a["n_arm_pass_on_residual13"]))[:8]
    log("top arms by newly-solved tasks: " + ", ".join(
        f"{a['arm']}={a['n_newly_solved_tasks_if_nonrouted']}/{a['n_arm_pass_on_residual13']}" for a in top))
    g = result["gates"]
    log(f"PRE-REGISTERED PILOT GATE: >=2/13 newly solved by a non-routed arm -> "
        f"{g['n_newly_solved_tasks']}/13 => {g['pilot_verdict']}")
    log("Confirmation NOT run here: frontier85 wins-losses>=3, one-sided exact McNemar p<=0.05, "
        "canary35 confirmed regressions==0.")
    for issue in g["pilot_gate_issues"]:
        log("GATE ISSUE: " + issue)
    log(f"elapsed_s={result.get('elapsed_s')}")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--recovery-dir", type=Path, default=None,
                   help="output dir for benchmark.prepare_cascade's reconstructed v4.12 bundle "
                        "(default: fresh temp dir). Its staging fp16 carts are the exact benchmark "
                        "Stage-1 cart source. The benchmark dir must hold the v4.7 bundle + teacher_carts/.")
    p.add_argument("--roster", type=Path, default=None, help=".soma/tier1/roster_v2.json")
    p.add_argument("--benchmark", type=Path, default=None,
                   help="experiment_wave338_soma_v412_corrected_benchmark.py (default: sibling of this script)")
    p.add_argument("--engine", type=Path, default=None, help="soma_v2_engine.py (default: sibling / repo root)")
    p.add_argument("--out", type=Path, default=Path("n1_01_somacross_results.json"),
                   help="output JSON path (default: ./n1_01_somacross_results.json)")
    p.add_argument("--yes-run-gpu", action="store_true",
                   help="REQUIRED to load the model and generate; without it this is a dry-run preflight only")
    p.add_argument("--expected-engine-sha-prefix", default=DEFAULT_ENGINE_SHA_PREFIX,
                   help="soma_v2_engine.py sha256 must start with this (default d89ac6e6); pass '' to override")
    p.add_argument("--seed", type=int, default=0,
                   help="torch/python seed (greedy decoding is deterministic; seed is recorded for provenance)")
    return p.parse_args(argv)


def main(argv=None) -> int:
    t_start = time.time()
    args = parse_args(argv)
    paths = resolve_paths(args)
    if not args.yes_run_gpu:
        return dry_run(args, paths)
    missing = _require_paths(paths)
    if missing:
        raise SystemExit("[N1-01] missing inputs: " + "; ".join(missing))
    return run_pilot(args, paths, t_start)


if __name__ == "__main__":
    raise SystemExit(main())

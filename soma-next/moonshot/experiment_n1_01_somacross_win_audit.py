#!/usr/bin/env python3
"""experiment_n1_01_somacross_win_audit.py — audit the N1-01 SomaCross pilot's 10 passing cells.

WHY THIS EXISTS
---------------
The pilot (experiment_n1_01_somacross_pilot.py) called

    B.verify(alt_arm, raw, target)

for every (task, arm) cell.  ``B.verify`` dispatches on the ARM NAME, not on the
task's dataset arm, so a passing cross-arm cell may have been accepted by a
different (often weaker) verifier family than the task's canonical/dataset arm.
The pilot saved only ``gen_sha256``/``gen_chars`` (not raw text), so the win
audit could not be done from the result JSON after the fact.

This script re-runs ONLY the 10 passing (task, arm) cells (9 newly-solved cells
plus the routed 336/graph_bfs_c99 pass; total 10 rows with arm_pass=True in the
pilot matrix).  For each cell it:
  * reproduces the pilot's greedy generation with the same inputs:
      - benchmark.prepare_cascade(...) -> pilot.load_recovery_carts(...)
        (fp16 direct; ternary tau=0.9 except simd_swar_c99 tau=0.55)
      - B.ALPHA_15_MAP + apply_svd_guarded_hive + the pilot's own DoRA formula
      - Qwen2.5-Coder-1.5B-Instruct, 4-bit spine, O1MaskWrapper layers
      - batch=1, tokenizer chat template (add_generation_prompt=True),
        max_new_tokens=eval_items[tid][4] (per-task max_t), do_sample=False
      - the same process-level seed semantics (--seed 0: random.seed,
        torch.manual_seed, torch.cuda.manual_seed_all; no per-cell reseed)
  * compares sha256(raw) (and len(raw)) with the pilot row's gen_sha256/gen_chars;
  * re-runs BOTH the alt-arm verifier and the dataset-arm verifier on the SAME
    raw + target:
        alt:     B.verify(arm, raw, target)                  (pilot's call)
        dataset: B.verify(B.ARMS[eval_items[tid][0]], raw, target)
    and reports whether the two verdicts agree;
  * saves the raw text (clipped at --max-raw-chars; full sha still recorded).

It also writes a readable side file with the exact prompt (system + user), the
target/harness passed to both verifiers, the verifier families, the reproduced
raw text and the two verdicts — so a human can inspect whether a cross-family
pass is a genuine solve of the task harness or a verifier-provenance artifact.

The verifier-family map is derived WITHOUT importing torch by following the
literal ``verify`` dispatch chain in the benchmark's source (the same chain the
pilot's B.verify uses).  This dispatch resolution, prompt/target hash checks
against the pilot, and all input sha256 checks run in the dry run (default,
no --yes-run-gpu) on a CPU-only box.

SAFETY / SCOPE
--------------
  * Without --yes-run-gpu this is a DRY RUN only: no torch import, no model,
    no CUDA, no benchmark import, no writes except an optional prompt side file.
  * With --yes-run-gpu it requires CUDA and the pinned d89ac6e6 engine; it
    loads only the 1.5B host and 10 (task, arm) generations.  No router fit,
    no 3B / Stage-2, no full benchmark, no retries/feedback.
  * It never writes the pilot/confirm result files and never touches Colab.

USAGE
-----
  python3 -B soma-next/moonshot/experiment_n1_01_somacross_win_audit.py \
      --pilot-results soma-next/moonshot/n1_01_somacross_results.json \
      --benchmark soma-next/moonshot/experiment_wave338_soma_v412_corrected_benchmark.py \
      --engine soma-next/moonshot/soma_v2_engine.py \
      --roster .soma/tier1/roster_v2.json
  ... add --yes-run-gpu (and --recovery-dir DIR --out FILE --side-out FILE) to run.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
import json
import os
import random
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

EXPERIMENT = "N1-01-somacross-win-audit"
SCHEMA = "soma.n1_01.somacross-win-audit/1"
PILOT_SCHEMA = "soma.n1_01.somacross-pilot/1"
HOST_1P5B = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
DEFAULT_ENGINE_SHA_PREFIX = "d89ac6e6"
MAX_RAW_CHARS = 24000
MAX_VERIFY_ERROR_CHARS = 4000

# The pilot matrix has exactly these 10 arm_pass=True rows.
EXPECTED_PASSING_CELLS: List[Tuple[int, str]] = [
    (176, "proto"), (176, "dsc"), (176, "simd_swar_c99"), (176, "parse_lex_c99"),
    (243, "bit_c99"),
    (308, "vec_c99"), (308, "crypto_c99"), (308, "endian_pack_c99"), (308, "pid_ctrl_c99"),
    (336, "graph_bfs_c99"),  # routed pass, not a new solve
]

# Static reading of the benchmark verify chain (sha256-pinned by the pilot).
# The dry run re-derives this map from source and fails if it disagrees.
KNOWN_VERIFIER_FAMILY = {
    "proto": "run_c_test",
    "dsc": "run_c_test",
    "bit_c99": "run_c_test",
    "vec_c99": "run_vec_c_test",
    "simd_swar_c99": "verify_c99_fenced",
    "parse_lex_c99": "verify_c99_fenced",
    "crypto_c99": "verify_c99_fenced",
    "matrix_c99": "verify_c99_fenced",
    "math_int_c99": "verify_c99_fenced",
    "endian_pack_c99": "verify_c99_fenced",
    "pid_ctrl_c99": "verify_c99_fenced",
    "graph_bfs_c99": "verify_c99_fenced",
}

VERIFIER_FAMILY_NOTES = {
    "run_c_test": (
        "legacy C harness: rejects raw text containing a ``` markdown fence (markdown_fence_violation); "
        "prepends <assert.h>/<stddef.h>/<stdint.h>; concatenates raw + harness unchanged and compiles "
        "with `cc -std=c99 -O2`; accepts on return code 0 only (no accept nonce, no exit/asm bans)."
    ),
    "run_vec_c_test": (
        "legacy vector-C harness: strips #include lines from raw and harness; prepends "
        "<assert.h>/<stdbool.h>/<stddef.h>/<stdint.h>/<stdio.h>; concatenates raw + harness, "
        "`cc -std=c99 -O2`; accepts on return code 0 only. No fence extraction, no nonce."
    ),
    "verify_c99_fenced": (
        "hardened C harness (soma_v2_engine.verify_c99_fenced): extracts a ```-fenced block if present; "
        "bans constructor/destructor/exit/abort/asm/syscall/assert-override and most preprocessor "
        "directives; hoists standard includes; renames candidate/harness main; accepts only when the "
        "harness main returns 0 AND a random accept nonce is printed."
    ),
}


# --------------------------------------------------------------------------- #
# Small utilities
# --------------------------------------------------------------------------- #
def log(msg: str) -> None:
    print(f"[N1-01-AUDIT] {msg}", flush=True)


def _now_utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _clip(s: str, n: int) -> Tuple[str, bool]:
    if len(s) <= n:
        return s, False
    return s[:n], True


def _md_fence(text: str, lang: str = "") -> str:
    """Return a markdown code fence whose delimiter is longer than any run in text."""
    runs = [len(m.group(0)) for m in re.finditer(r"`+", text)]
    n = max(3, (max(runs) + 1) if runs else 3)
    return ("`" * n) + lang + "\n" + text.rstrip("\n") + "\n" + ("`" * n)


# --------------------------------------------------------------------------- #
# Pilot module import + paths
# --------------------------------------------------------------------------- #
def load_pilot_module(pilot_script: Path):
    if not pilot_script.is_file():
        raise SystemExit(f"[N1-01-AUDIT] missing pilot script: {pilot_script}")
    name = "soma_n1_01_somacross_pilot_helpers_for_win_audit"
    spec = importlib.util.spec_from_file_location(name, str(pilot_script))
    if spec is None or spec.loader is None:
        raise SystemExit(f"[N1-01-AUDIT] cannot import pilot helper module: {pilot_script}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _here() -> Path:
    return Path(__file__).resolve().parent


def _repo_root() -> Path:
    return _here().parents[1]


def resolve_paths(args: argparse.Namespace, pilot_mod) -> Dict[str, Any]:
    here = _here()
    repo = _repo_root()
    benchmark = (Path(args.benchmark).expanduser().resolve() if args.benchmark
                 else (here / "experiment_wave338_soma_v412_corrected_benchmark.py"))
    engine = (Path(args.engine).expanduser().resolve() if args.engine
              else (here / "soma_v2_engine.py"))
    roster = (Path(args.roster).expanduser().resolve() if args.roster
              else (repo / ".soma/tier1/roster_v2.json"))
    pilot_results = (Path(args.pilot_results).expanduser().resolve() if args.pilot_results
                     else (here / "n1_01_somacross_results.json"))
    pilot_script = (Path(args.pilot_script).expanduser().resolve() if args.pilot_script
                    else (here / "experiment_n1_01_somacross_pilot.py"))
    paths: Dict[str, Any] = {
        "benchmark": benchmark,
        "engine": engine,
        "roster": roster,
        "pilot_results": pilot_results,
        "pilot_script": pilot_script,
        "out": Path(args.out).expanduser(),
        "side_out": Path(args.side_out).expanduser(),
        "recovery_dir": (Path(args.recovery_dir).expanduser().resolve()
                         if getattr(args, "recovery_dir", None) else None),
    }
    # benchmark.prepare_cascade(output_dir, staging_dir) requires these next to the benchmark module.
    paths["v47_bundle"] = benchmark.parent / pilot_mod.V47_BUNDLE_FILENAME
    paths["teacher_carts"] = benchmark.parent / "teacher_carts"
    return paths


def _check_output_paths(paths: Dict[str, Any], pilot_mod) -> List[str]:
    problems: List[str] = []
    out = Path(paths["out"]).resolve()
    side = Path(paths["side_out"]).resolve()
    pilot = Path(paths["pilot_results"]).resolve()
    if out == pilot:
        problems.append("--out must not be the pilot results JSON (read-only evidence)")
    if side == pilot:
        problems.append("--side-out must not be the pilot results JSON (read-only evidence)")
    if out == side:
        problems.append("--out and --side-out must be different paths")
    # best-effort guard against the (live) confirm result file names
    for p in (out, side):
        if p.name in ("n1_01_somacross_confirm_results.json",):
            problems.append(f"refusing to write to the confirm result path: {p}")
    return problems


# --------------------------------------------------------------------------- #
# Static verifier-dispatch resolution (source only; no torch import)
# --------------------------------------------------------------------------- #
def _parse_verify_imports(source: str) -> Dict[str, Tuple[str, str]]:
    """Return local-name -> (module, original-name) for top-level from-imports."""
    out: Dict[str, Tuple[str, str]] = {}
    for m in re.finditer(r"^from\s+([A-Za-z_][\w\.]*)\s+import\s+(\([^)]*\)|[^\n]*)",
                         source, re.M):
        mod = m.group(1)
        raw = m.group(2)
        if raw.startswith("("):
            raw = raw[1:-1]
        raw = "\n".join(line.split("#")[0] for line in raw.splitlines())
        for part in raw.split(","):
            part = part.strip()
            if not part:
                continue
            if " as " in part:
                a, b = [x.strip() for x in part.split(" as ", 1)]
                out[b] = (mod, a)
            else:
                out[part] = (mod, part)
    return out


def _extract_verify_body(source: str) -> Optional[str]:
    m = re.search(r"^def verify\s*\(", source, re.M)
    if not m:
        return None
    nxt = re.search(r"^(?:def |class )", source[m.end():], re.M)
    return source[m.start(): m.end() + nxt.start()] if nxt else source[m.start():]


def resolve_verify_dispatch(benchmark_path: Path, arms: Sequence[str]):
    """Follow the literal benchmark verify chain and return arm -> terminal callable name.

    Only reads source text (no imports executed).  Returns (mapping, chain, conditions)
    where chain is a list of {'path','sha256'} dicts.
    """
    directory = benchmark_path.parent
    pending = set(arms)
    mapping: Dict[str, str] = {}
    chain: List[dict] = []
    conditions: List[dict] = []
    current = benchmark_path
    for _depth in range(64):
        if not pending:
            break
        if not current.is_file():
            raise RuntimeError(f"verify-dispatch source not found: {current}")
        src = current.read_text(encoding="utf-8")
        chain.append({"path": str(current), "sha256": hashlib.sha256(src.encode("utf-8")).hexdigest()})
        imports = _parse_verify_imports(src)
        body = _extract_verify_body(src)
        if body is None:
            # A wrapper module with no local def verify: follow its imported `verify`.
            cands = [(local, mod, orig) for local, (mod, orig) in imports.items() if orig == "verify"]
            if not cands:
                raise RuntimeError(f"no local verify and no imported verify in {current}")
            local, mod, orig = cands[0]
            nxt = directory / (mod.replace(".", "/") + ".py")
            if not nxt.is_file():
                raise RuntimeError(f"cannot follow verify import {mod!r} from {current}")
            current = nxt
            continue

        lines = body.splitlines()
        default = None
        for i, line in enumerate(lines):
            stripped = line.strip()
            m_eq = re.match(r'^if\s+arm\s*==\s*"([^"]+)"\s*:$', stripped)
            m_in = re.match(r"^if\s+arm\s+in\s*\(([^)]*)\)\s*:$", stripped)
            if m_eq or m_in:
                names = [m_eq.group(1)] if m_eq else re.findall(r'"([^"]+)"', m_in.group(1))
                j = i + 1
                while j < len(lines) and not lines[j].strip():
                    j += 1
                ret = lines[j].strip() if j < len(lines) else ""
                mm = re.match(r"^return\s+([A-Za-z_]\w*)\s*\(", ret)
                if not mm:
                    raise RuntimeError(f"cannot parse verify condition at {current}: {stripped}")
                callee = mm.group(1)
                for nm in names:
                    if nm in pending:
                        mapping[nm] = callee
                        pending.discard(nm)
                        conditions.append({"file": current.name, "arm": nm, "family": callee})
                continue
            # top-level (4-space indent) final fallback return
            if re.match(r"^    return\s+[A-Za-z_]\w*\s*\(", line) and not line.startswith("        "):
                mm = re.match(r"^    return\s+([A-Za-z_]\w*)\s*\(", line)
                default = mm.group(1)
        if not pending:
            break
        if default is None:
            raise RuntimeError(f"no fallback return found in verify at {current}")
        if default in imports:
            mod, orig = imports[default]
            if orig == "verify":
                nxt = directory / (mod.replace(".", "/") + ".py")
                if not nxt.is_file():
                    raise RuntimeError(f"cannot follow verify fallback {default!r} from {current}")
                current = nxt
                continue
            # imported terminal verifier (e.g. verify_c99_fenced)
            for a in list(pending):
                mapping[a] = default
            pending.clear()
            break
        for a in list(pending):
            mapping[a] = default
        pending.clear()
        break
    if pending:
        raise RuntimeError(f"unresolved verify dispatch arms: {sorted(pending)}")
    return mapping, chain, conditions


# --------------------------------------------------------------------------- #
# Static prompt / target extraction (AST; no torch)
# --------------------------------------------------------------------------- #
class StaticPromptError(RuntimeError):
    pass


def _literal_assignment(path: Path, name: str) -> Any:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in tree.body:
        targets: List[ast.AST] = []
        value: Optional[ast.AST] = None
        if isinstance(node, ast.Assign):
            targets = list(node.targets)
            value = node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets = [node.target]
            value = node.value
        if value is not None and any(isinstance(t, ast.Name) and t.id == name for t in targets):
            try:
                return ast.literal_eval(value)
            except Exception as e:  # noqa: BLE001
                raise StaticPromptError(f"{path.name}:{name} is not a literal: {e}")
    raise StaticPromptError(f"{path.name}: no top-level literal assignment {name}")


def _find_literal_assignment_module(search_dir: Path, name: str) -> Path:
    """Find the one experiment_*.py whose top-level assignment for `name` is a literal."""
    hits: List[Path] = []
    for p in sorted(search_dir.glob("experiment_*.py")):
        try:
            txt = p.read_text(encoding="utf-8")
        except OSError:
            continue
        if not re.search(r"^" + re.escape(name) + r"\s*(?::[^=\n]+)?=", txt, re.M):
            continue
        try:
            _literal_assignment(p, name)
        except Exception:  # noqa: BLE001
            continue
        hits.append(p)
    if len(hits) != 1:
        raise StaticPromptError(f"expected exactly 1 literal module for {name}, got {[p.name for p in hits]}")
    return hits[0]


def static_extract_task_prompts(pilot_mod, benchmark_dir: Path, tid: int, item: dict) -> dict:
    """Extract (system, user, target) for one task from source literals and verify pilot hashes."""
    arm_name, list_name, off = pilot_mod._eval_source_for(tid)
    mod_path = _find_literal_assignment_module(benchmark_dir, list_name)
    lst = _literal_assignment(mod_path, list_name)
    if not isinstance(lst, list) or not (0 <= off < len(lst)):
        raise StaticPromptError(f"{mod_path.name}:{list_name}[{off}] out of range")
    user, target = lst[off]
    errata_applied = False
    want_target = item.get("target_sha256")
    if pilot_mod.target_fingerprint(target) != want_target and isinstance(target, str) and "0x95u" in target:
        # T1-03 benchmark errata (benchmark lines 121-124): BIT_UNSEEN_10[8].replace("0x95u", "0x97u")
        cand = target.replace("0x95u", "0x97u")
        if pilot_mod.target_fingerprint(cand) == want_target:
            target = cand
            errata_applied = True
    # find system string in the same module by pilot hash (prefer prefix name)
    want_sys = item.get("system_sha256")
    tree = ast.parse(mod_path.read_text(encoding="utf-8"), filename=str(mod_path))
    strings = []
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            nm = node.targets[0].id if isinstance(node.targets[0], ast.Name) else None
            strings.append((nm, node.value.value))
    system = None
    for nm, val in strings:
        if nm and list_name.startswith(nm.replace("_SYS", "_UNSEEN_")) and pilot_mod.sha256_text(val) == want_sys:
            system = val
            break
    if system is None:
        for nm, val in strings:
            if pilot_mod.sha256_text(val) == want_sys:
                system = val
                break
    if system is None:
        raise StaticPromptError(f"could not find system prompt matching pilot hash for task {tid} in {mod_path.name}")

    checks = {
        "system_sha256_matches_pilot": pilot_mod.sha256_text(system) == item.get("system_sha256"),
        "user_prompt_sha256_matches_pilot": pilot_mod.sha256_text(user) == item.get("user_prompt_sha256"),
        "target_sha256_matches_pilot": pilot_mod.target_fingerprint(target) == item.get("target_sha256"),
    }
    return {
        "task_id": int(tid),
        "source_module": str(mod_path),
        "source_module_name": mod_path.name,
        "list_name": list_name,
        "unseen_index": int(off),
        "layout_arm": arm_name,
        "system_prompt": system,
        "user_prompt": user,
        "target": target,
        "errata_applied": errata_applied,
        "system_sha256": pilot_mod.sha256_text(system),
        "user_prompt_sha256": pilot_mod.sha256_text(user),
        "target_sha256": pilot_mod.target_fingerprint(target),
        "checks": checks,
    }


# --------------------------------------------------------------------------- #
# Preflight (shared by dry run and GPU run; never imports torch)
# --------------------------------------------------------------------------- #
def preflight(pilot_mod, paths: Dict[str, Any], args: argparse.Namespace) -> Dict[str, Any]:
    problems: List[str] = []
    warnings: List[str] = []
    checks: Dict[str, Any] = {}

    problems.extend(pilot_mod._require_paths(paths))
    for key in ("pilot_results", "pilot_script"):
        if not Path(paths[key]).is_file():
            problems.append(f"missing {key}: {paths[key]}")
    problems.extend(_check_output_paths(paths, pilot_mod))
    if problems:
        return {"problems": problems, "warnings": warnings, "checks": checks,
                "cells": [], "dispatch": {}, "static": {}, "pilot": None}

    pilot_path = Path(paths["pilot_results"])
    pilot = json.loads(pilot_path.read_text(encoding="utf-8"))
    checks["pilot_schema_ok"] = pilot.get("schema") == PILOT_SCHEMA
    checks["pilot_status"] = pilot.get("status")
    if pilot.get("schema") != PILOT_SCHEMA:
        problems.append(f"pilot results schema {pilot.get('schema')!r} != {PILOT_SCHEMA}")
    if pilot.get("status") != "complete":
        problems.append(f"pilot results status {pilot.get('status')!r} != 'complete'")
    matrix = pilot.get("matrix") or []
    checks["pilot_matrix_rows"] = len(matrix)
    if len(matrix) != 572:
        warnings.append(f"pilot matrix has {len(matrix)} rows, expected 572 (13x44)")

    pass_rows = [r for r in matrix if r.get("arm_pass") is True]
    checks["n_pilot_arm_pass_rows"] = len(pass_rows)
    got = {(int(r["task_id"]), str(r["arm"])) for r in pass_rows}
    want = set(EXPECTED_PASSING_CELLS)
    checks["passing_cells_match_expected"] = (got == want)
    if got != want:
        problems.append(f"pilot passing-cell set differs from the 10 expected: missing={sorted(want - got)} "
                        f"extra={sorted(got - want)}")

    items = {int(it["task_id"]): it for it in (pilot.get("items") or [])}
    arm_order = list(pilot_mod.ARM_ORDER)
    checks["arm_order_matches_pilot_module"] = list(pilot.get("provenance", {}).get("arm_order", arm_order)) == arm_order

    # Order cells by (task_id, canonical arm index)
    arm_index = {a: i for i, a in enumerate(arm_order)}
    pass_rows.sort(key=lambda r: (int(r["task_id"]), arm_index.get(str(r["arm"]), 999)))
    cells: List[dict] = []
    for r in pass_rows:
        tid = int(r["task_id"])
        arm = str(r["arm"])
        it = items.get(tid)
        if it is None:
            problems.append(f"pilot items has no record for task {tid}")
            continue
        dataset_arm = str(it.get("dataset_arm"))
        bai = int(it.get("benchmark_arm_index"))
        if dataset_arm != arm_order[bai]:
            problems.append(f"task {tid}: pilot items dataset_arm {dataset_arm!r} != ARM_ORDER[{bai}]={arm_order[bai]!r}")
        if str(r.get("standard_router_arm")) != dataset_arm:
            warnings.append(f"task {tid}: row standard_router_arm {r.get('standard_router_arm')!r} != "
                            f"items dataset_arm {dataset_arm!r} (dataset arm below comes from eval_items[tid][0])")
        if int(r.get("max_t", -1)) != int(it.get("max_t", -2)):
            problems.append(f"task {tid}: row max_t {r.get('max_t')} != items max_t {it.get('max_t')}")
        if str(r.get("target_sha256")) != str(it.get("target_sha256")):
            problems.append(f"task {tid}: row target_sha256 != item target_sha256")
        cells.append({
            "task_id": tid,
            "arm": arm,
            "arm_index": int(r.get("arm_index", arm_index.get(arm, -1))),
            "dataset_arm": dataset_arm,
            "dataset_arm_index": bai,
            "standard_router_arm": r.get("standard_router_arm"),
            "is_routed": bool(arm == r.get("standard_router_arm")),
            "newly_solved_by_this_arm": bool(r.get("newly_solved_by_this_arm", False)),
            "max_t": int(r["max_t"]),
            "pilot_arm_pass": True,
            "pilot_gen_sha256": r.get("gen_sha256"),
            "pilot_gen_chars": r.get("gen_chars"),
            "pilot_verify_error": r.get("verify_error"),
            "pilot_verify_error_truncated": bool(r.get("verify_error_truncated", False)),
            "pilot_prompt_sha256": r.get("prompt_sha256"),
            "pilot_target_sha256": r.get("target_sha256"),
            "pilot_system_sha256": r.get("system_sha256"),
            "item": it,
        })

    checks["n_audit_cells"] = len(cells)
    checks["n_newly_solved_cells"] = sum(1 for c in cells if c["newly_solved_by_this_arm"])
    checks["n_routed_pass_cells"] = sum(1 for c in cells if c["is_routed"])
    routed = [c["task_id"] for c in cells if c["is_routed"]]
    if routed != [336]:
        warnings.append(f"expected the only routed-pass cell to be task 336; got {routed}")
    checks["routed_pass_tasks"] = routed

    # ---- input sha256 checks against the pilot's recorded provenance ----
    prov = pilot.get("provenance", {})
    got_bench = pilot_mod.sha256_file(paths["benchmark"])
    got_eng = pilot_mod.sha256_file(paths["engine"])
    got_roster = pilot_mod.sha256_file(paths["roster"])
    got_v47 = pilot_mod.sha256_file(paths["v47_bundle"])
    checks["benchmark_sha256"] = got_bench
    checks["engine_sha256"] = got_eng
    checks["roster_file_sha256"] = got_roster
    checks["v47_bundle_sha256"] = got_v47
    checks["benchmark_sha_matches_pilot"] = got_bench == prov.get("benchmark", {}).get("sha256")
    checks["engine_sha_matches_pilot"] = got_eng == prov.get("engine", {}).get("sha256")
    checks["roster_sha_matches_pilot"] = got_roster == prov.get("roster", {}).get("file_sha256")
    checks["v47_bundle_sha_matches_pilot"] = got_v47 == prov.get("v47_bundle", {}).get("sha256")
    for key in ("benchmark_sha_matches_pilot", "engine_sha_matches_pilot",
                "roster_sha_matches_pilot", "v47_bundle_sha_matches_pilot"):
        if not checks[key]:
            problems.append(f"{key} is False")
    prefix = str(args.expected_engine_sha_prefix or "")
    checks["engine_sha_starts_with_expected_prefix"] = (not prefix) or got_eng.startswith(prefix)
    if not checks["engine_sha_starts_with_expected_prefix"]:
        problems.append(f"engine sha {got_eng} does not start with {prefix!r} (pilot used d89ac6e6)")
    checks["expected_engine_sha_prefix"] = prefix

    teacher_prov = prov.get("teacher_carts", {}) or {}
    teacher_ok = True
    for fn, exp in teacher_prov.items():
        p = Path(paths["teacher_carts"]) / fn
        if not p.is_file():
            problems.append(f"missing teacher cart: {p}")
            teacher_ok = False
            continue
        if pilot_mod.sha256_file(p) != exp:
            problems.append(f"teacher cart sha mismatch: {fn}")
            teacher_ok = False
    checks["teacher_carts_match_pilot"] = teacher_ok
    if teacher_prov:
        checks["n_teacher_carts_checked"] = len(teacher_prov)

    # v47 bundle manifest + 1.5B member hashes (exactly the pilot's prepare_cascade input)
    try:
        _manifest, manifest_sha, mproblems = pilot_mod.read_bundle_manifest(paths["v47_bundle"])
        checks["v47_manifest_problems"] = mproblems
        checks["v47_manifest_canonical_sha256"] = manifest_sha
        if mproblems:
            problems.extend("v47 manifest: " + p for p in mproblems)
        n_ok, bytes_ok, bproblems = pilot_mod.verify_bundle_1p5b_members(paths["v47_bundle"], _manifest)
        checks["v47_1p5b_members_sha_ok"] = n_ok
        checks["v47_1p5b_members_size_ok"] = bytes_ok
        if bproblems:
            problems.extend("v47 bundle: " + p for p in bproblems[:10])
        checks["v47_bundle_ok"] = (n_ok == 44 and bytes_ok == 44 and not bproblems and not mproblems)
    except Exception as e:  # noqa: BLE001
        problems.append(f"v47 bundle check failed: {type(e).__name__}: {e}")

    roster, rproblems = pilot_mod.load_roster(Path(paths["roster"]))
    checks["roster_problems"] = rproblems
    if rproblems:
        problems.extend("roster: " + p for p in rproblems)
    checks["residual13"] = roster.get("sets", {}).get("residual13")
    residual = set(roster.get("sets", {}).get("residual13") or [])
    if any(c["task_id"] not in residual for c in cells):
        problems.append("some audit task is not in roster residual13")

    # ---- verifier family resolution (static, source only) ----
    needed_arms = sorted({c["arm"] for c in cells} | {c["dataset_arm"] for c in cells})
    dispatch: Dict[str, str] = {}
    chain: List[dict] = []
    conds: List[dict] = []
    try:
        dispatch, chain, conds = resolve_verify_dispatch(Path(paths["benchmark"]), needed_arms)
        checks["verify_dispatch_resolved"] = True
        bad = {a: dispatch.get(a) for a in needed_arms if dispatch.get(a) != KNOWN_VERIFIER_FAMILY.get(a)}
        checks["verify_dispatch_matches_known_map"] = not bad
        if bad:
            problems.append(f"resolved verifier family differs from known map: {bad}")
    except Exception as e:  # noqa: BLE001
        checks["verify_dispatch_resolved"] = False
        problems.append(f"verify dispatch resolution failed: {type(e).__name__}: {e}")
    checks["verify_dispatch_chain"] = chain
    checks["verify_dispatch_conditions"] = conds

    for c in cells:
        c["alt_verifier_family"] = dispatch.get(c["arm"])
        c["dataset_verifier_family"] = dispatch.get(c["dataset_arm"])
        c["cross_family"] = bool(c["alt_verifier_family"] != c["dataset_verifier_family"])
    checks["n_cross_family_cells"] = sum(1 for c in cells if c["cross_family"])
    checks["cross_family_cells"] = [[c["task_id"], c["arm"], c["alt_verifier_family"], c["dataset_verifier_family"]]
                                    for c in cells if c["cross_family"]]

    # ---- static prompt/target extraction + pilot hash verification ----
    static: Dict[int, dict] = {}
    for tid in sorted({c["task_id"] for c in cells}):
        try:
            st = static_extract_task_prompts(pilot_mod, Path(paths["benchmark"]).parent, tid, items[tid])
            static[tid] = st
            for k, v in st["checks"].items():
                if not v:
                    problems.append(f"task {tid}: static prompt check failed: {k}")
        except Exception as e:  # noqa: BLE001
            problems.append(f"task {tid}: static prompt/target extraction failed: {type(e).__name__}: {e}")
    checks["static_prompt_hash_checks"] = {
        str(t): bool(all(static[t]["checks"].values())) for t in static
    }
    checks["static_prompt_extraction_ok"] = len(static) == len({c["task_id"] for c in cells})
    checks["errata_applied_tasks"] = [t for t, s in static.items() if s.get("errata_applied")]

    checks["pilot_results_sha256"] = hashlib.sha256(pilot_path.read_bytes()).hexdigest()
    checks["pilot_script_sha256"] = pilot_mod.sha256_file(Path(paths["pilot_script"]))
    checks["argv"] = sys.argv

    return {
        "problems": problems,
        "warnings": warnings,
        "checks": checks,
        "cells": cells,
        "dispatch": dispatch,
        "dispatch_chain": chain,
        "dispatch_conditions": conds,
        "static": static,
        "pilot": pilot,
        "items": items,
    }


# --------------------------------------------------------------------------- #
# Readable side file (prompt + target/harness + raw + verdicts)
# --------------------------------------------------------------------------- #
def build_side_markdown(pilot_mod, pre: Dict[str, Any], audit_doc: Optional[dict],
                        mode: str, generated_utc: str) -> str:
    cells = pre["cells"]
    static = pre["static"]
    lines: List[str] = []
    a = lines.append
    a("# N1-01 SomaCross win audit — prompt & target/harness exposure")
    a("")
    a(f"Generated: {generated_utc} · mode: {mode}")
    a("")
    a("This is the readable side file for the N1-01 SomaCross pilot win audit "
      "(`experiment_n1_01_somacross_win_audit.py`). For every audited cell it exposes the exact "
      "system/user prompt and the exact target/harness string passed to `B.verify(arm, raw, target)`. "
      "The point is to let a human (or agent) judge whether a cross-family pass is a genuine solve "
      "of the task's own harness, or a verifier-provenance artifact caused by dispatching by ARM name.")
    a("")
    a("- Dataset arm: `B.ARMS[eval_items[tid][0]]` (the task's original/canonical arm).")
    a("- Alt arm: the arm whose greedy generation passed under the pilot's `B.verify(alt_arm, raw, target)`.")
    a("- Verifier family: the terminal callable reached by the literal `verify` dispatch chain "
      "(`run_c_test`, `run_vec_c_test`, `verify_c99_fenced`, ...). The map is re-derived from the "
      "benchmark source by the script without importing torch.")
    a("")

    # ---- summary table ----
    audit_cells = {}
    if audit_doc:
        audit_cells = {(int(c["task_id"]), c["arm"]): c for c in audit_doc.get("cells", [])}
    a("## Summary")
    a("")
    a("| task | alt arm | dataset arm | alt verifier | dataset verifier | cross-family | max_t | pilot gen_sha256 | pilot chars |")
    a("|---|---|---|---|---|---|---|---|---|")
    for c in cells:
        a(f"| {c['task_id']} | `{c['arm']}` | `{c['dataset_arm']}` | `{c['alt_verifier_family']}` | "
          f"`{c['dataset_verifier_family']}` | {'YES' if c['cross_family'] else 'no'} | {c['max_t']} | "
          f"`{str(c['pilot_gen_sha256'])[:16]}…` | {c['pilot_gen_chars']} |")
    a("")
    a(f"Cross-family cells: {pre['checks'].get('n_cross_family_cells', 0)} of {len(cells)}. "
      "Same-family cells call the SAME terminal verifier function on the same raw + target, so the two "
      "verdicts are mechanically identical (barring nondeterministic verifier side effects). "
      "Cross-family cells are the actual audit question.")
    a("")
    if audit_doc and audit_doc.get("cells"):
        a("| task | alt arm | gen_sha256 reproduces | alt verdict | dataset verdict | agree | outcome |")
        a("|---|---|---|---|---|---|---|")
        for c in audit_doc.get("cells", []):
            a(f"| {c['task_id']} | `{c['arm']}` | {c.get('reproducibility_status', '?')} | "
              f"{c.get('alt_verdict')} | {c.get('dataset_verdict')} | {c.get('verdicts_agree')} | "
              f"{c.get('outcome')} |")
        a("")
    else:
        a("**No GPU audit results yet** (this file was written by the dry-run static exposure). The pilot "
          "saved only `gen_sha256`/`gen_chars`, so no raw text exists for these cells until the audit is "
          "actually run with `--yes-run-gpu` (10 oneshot greedy re-generations).")
        a("")

    # ---- family notes ----
    a("## Verifier-family notes (read from the current, hash-pinned sources)")
    a("")
    fams = sorted({c["alt_verifier_family"] for c in cells if c.get("alt_verifier_family")} |
                  {c["dataset_verifier_family"] for c in cells if c.get("dataset_verifier_family")})
    for f in fams:
        if f in VERIFIER_FAMILY_NOTES:
            a(f"- **`{f}`** — {VERIFIER_FAMILY_NOTES[f]}")
    a("")
    a("Dispatch chain followed (file: sha256):")
    a("")
    for ch in pre.get("checks", {}).get("verify_dispatch_chain", []):
        a(f"- `{Path(ch['path']).name}` — `{ch['sha256'][:16]}…`")
    a("")

    # ---- per task prompt/target/raw ----
    tasks = sorted({c["task_id"] for c in cells})
    for tid in tasks:
        st = static.get(tid)
        tcells = [c for c in cells if c["task_id"] == tid]
        item = pre["items"][tid]
        a(f"## Task {tid} — dataset arm `{tcells[0]['dataset_arm']}` — `{item.get('unseen_list')}[{item.get('unseen_index')}]` — max_t {tcells[0]['max_t']}")
        a("")
        a("Cells audited for this task: " + ", ".join(
            f"`{c['arm']}` (alt verifier `{c['alt_verifier_family']}`)" for c in tcells))
        a("")
        if st is None:
            a("**Static prompt/target extraction unavailable.**")
            a("")
            continue
        a(f"Source: `{st['source_module_name']}` · list `{st['list_name']}[{st['unseen_index']}]` "
          f"(layout arm `{st['layout_arm']}`).")
        a("")
        a(f"### System prompt (sha256 `{st['system_sha256']}`, {len(st['system_prompt'])} chars)")
        a("")
        a(_md_fence(st["system_prompt"], "text"))
        a("")
        a(f"### User prompt (sha256 `{st['user_prompt_sha256']}`, {len(st['user_prompt'])} chars)")
        a("")
        a(_md_fence(st["user_prompt"], "text"))
        a("")
        a(f"### Target / harness (sha256 `{st['target_sha256']}`, {len(st['target'])} chars)")
        a("")
        if st.get("errata_applied"):
            a("The T1-03 benchmark errata was applied to this target (`0x95u` → `0x97u`); this is the "
              "exact string in `eval_items[tid][3]` and it matches the pilot's target_sha256.")
            a("")
        a("This exact target/harness string is passed unchanged to BOTH verifiers "
          "(`B.verify(alt_arm, raw, target)` and `B.verify(dataset_arm, raw, target)`).")
        a("")
        a(_md_fence(str(st["target"]) if not isinstance(st["target"], str) else st["target"], "c"))
        a("")
        a("### Cells")
        a("")
        for c in tcells:
            key = (tid, c["arm"])
            ac = audit_cells.get(key) if audit_cells else None
            a(f"#### Cell task {tid} / arm `{c['arm']}`")
            a("")
            a(f"- alt verifier: `{c['alt_verifier_family']}` · dataset verifier: `{c['dataset_verifier_family']}` · "
              f"cross-family: {c['cross_family']}")
            a(f"- pilot arm_pass: {c['pilot_arm_pass']} · pilot gen_sha256: `{c['pilot_gen_sha256']}` · "
              f"pilot gen_chars: {c['pilot_gen_chars']}")
            if ac is None:
                a("- reproduced raw: **not yet produced** (dry run; pilot did not save raw text).")
                a("")
                continue
            a(f"- reproduced gen_sha256: `{ac.get('gen_sha256')}` · chars: {ac.get('gen_chars')} · "
              f"reproducibility: **{ac.get('reproducibility_status')}**")
            a(f"- alt verdict: `{ac.get('alt_verdict')}` (error: {ac.get('alt_error')!r})")
            a(f"- dataset verdict: `{ac.get('dataset_verdict')}` (error: {ac.get('dataset_error')!r})")
            a(f"- verdicts agree: `{ac.get('verdicts_agree')}` · outcome: `{ac.get('outcome')}`")
            a("")
            a("<details><summary>reproduced raw output (clipped at max-raw-chars if huge)</summary>")
            a("")
            a(_md_fence(ac.get("raw_text", ""), "text"))
            a("")
            a("</details>")
            a("")

    a("## What this exposes / does not prove")
    a("")
    a("- A pass accepted by the alt-arm verifier but rejected by the dataset-arm verifier is a "
      "verifier-provenance artifact: the task's own verifier does not certify it. Do not count it.")
    a("- A pass accepted by BOTH verifiers on this raw is certified by the task harness.")
    a("- Agreement for one raw does NOT prove the two verifier families are equivalent in general. "
      "It is evidence for this reproduced output only. Same-family cells are identical calls by construction.")
    a("- If gen_sha256 does not match the pilot row, the re-generation is not the pilot output: "
      "report reproducibility failure; no conclusion about the pilot's verdict follows from that raw.")
    a("")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- #
# Dry run (no torch import, no GPU)
# --------------------------------------------------------------------------- #
def dry_run(args, paths, pilot_mod, pre, t_start) -> int:
    print("=" * 96)
    print("N1-01 SomaCross WIN AUDIT — DRY RUN (no --yes-run-gpu; no torch / model / CUDA)")
    print("=" * 96, flush=True)
    for key in ("pilot_results", "pilot_script", "benchmark", "engine", "roster", "v47_bundle", "teacher_carts"):
        print(f"[N1-01-AUDIT] {key:13s}: {paths[key]}")
    print(f"[N1-01-AUDIT] out          : {paths['out']}")
    print(f"[N1-01-AUDIT] side_out     : {paths['side_out']}")
    print(f"[N1-01-AUDIT] recovery_dir : {paths.get('recovery_dir') or '<fresh temp dir at GPU run>'}")
    print(f"[N1-01-AUDIT] pilot_results_sha256={pre['checks'].get('pilot_results_sha256')}")
    print(f"[N1-01-AUDIT] pilot_script_sha256={pre['checks'].get('pilot_script_sha256')}")
    print(f"[N1-01-AUDIT] engine_sha256={pre['checks'].get('engine_sha256')} "
          f"(pilot match={pre['checks'].get('engine_sha_matches_pilot')})")
    print(f"[N1-01-AUDIT] benchmark_sha256={pre['checks'].get('benchmark_sha256')} "
          f"(pilot match={pre['checks'].get('benchmark_sha_matches_pilot')})")
    print(f"[N1-01-AUDIT] roster_sha256={pre['checks'].get('roster_file_sha256')} "
          f"(pilot match={pre['checks'].get('roster_sha_matches_pilot')})")
    print(f"[N1-01-AUDIT] v47_bundle_sha256={pre['checks'].get('v47_bundle_sha256')} "
          f"(pilot match={pre['checks'].get('v47_bundle_sha_matches_pilot')})")
    print(f"[N1-01-AUDIT] v47_1p5b_members sha_ok={pre['checks'].get('v47_1p5b_members_sha_ok')}/44 "
          f"size_ok={pre['checks'].get('v47_1p5b_members_size_ok')}/44; teacher_carts_match={pre['checks'].get('teacher_carts_match_pilot')}")
    print(f"[N1-01-AUDIT] residual13={pre['checks'].get('residual13')}")
    print(f"[N1-01-AUDIT] n_audit_cells={len(pre['cells'])} "
          f"newly_solved_cells={pre['checks'].get('n_newly_solved_cells')} "
          f"routed_pass_cells={pre['checks'].get('n_routed_pass_cells')} tasks={sorted({c['task_id'] for c in pre['cells']})}")
    print("[N1-01-AUDIT] cells (task / alt arm / dataset arm / alt verifier / dataset verifier / cross-family / max_t / pilot sha):")
    for c in pre["cells"]:
        print(f"[N1-01-AUDIT]   {c['task_id']:3d} {c['arm']:<16s} ds={c['dataset_arm']:<14s} "
              f"alt={str(c['alt_verifier_family']):<17s} ds={str(c['dataset_verifier_family']):<17s} "
              f"cross={str(c['cross_family']):<5s} max_t={c['max_t']:3d} "
              f"pilot_sha={str(c['pilot_gen_sha256'])[:16]} chars={c['pilot_gen_chars']}")
    print(f"[N1-01-AUDIT] verify_dispatch_resolved={pre['checks'].get('verify_dispatch_resolved')} "
          f"matches_known_map={pre['checks'].get('verify_dispatch_matches_known_map')} "
          f"chain_files={len(pre['checks'].get('verify_dispatch_chain', []))}")
    print(f"[N1-01-AUDIT] cross_family_cells={pre['checks'].get('n_cross_family_cells')}: "
          f"{pre['checks'].get('cross_family_cells')}")
    print(f"[N1-01-AUDIT] static_prompt_target_check_ok={pre['checks'].get('static_prompt_extraction_ok')} "
          f"errata_applied_tasks={pre['checks'].get('errata_applied_tasks')}")
    for w in pre.get("warnings", []):
        print("[N1-01-AUDIT] WARNING: " + w)
    if pre.get("problems"):
        for p in pre["problems"]:
            print("[N1-01-AUDIT] PROBLEM: " + p)
        print("[N1-01-AUDIT] DRY RUN FAILED. Nothing was run.")
        return 1

    print("[N1-01-AUDIT] Native-input checks OK (no torch import, no benchmark import, no model, no GPU).")
    print("[N1-01-AUDIT] Static prompt/target hash checks vs the pilot:")
    for tid, st in sorted(pre["static"].items()):
        print(f"[N1-01-AUDIT]   task {tid:3d} {st['source_module_name']}:{st['list_name']}[{st['unseen_index']}] "
              f"system={st['checks']['system_sha256_matches_pilot']} "
              f"user={st['checks']['user_prompt_sha256_matches_pilot']} "
              f"target={st['checks']['target_sha256_matches_pilot']} errata={st['errata_applied']}")

    if args.dry_run_write_side_file:
        md = build_side_markdown(pilot_mod, pre, None, "DRY RUN — static prompt/target exposure (no GPU run)",
                                 _now_utc())
        _atomic_write_text(Path(paths["side_out"]), md)
        print(f"[N1-01-AUDIT] wrote static prompt/target side file: {paths['side_out']} ({len(md)} chars)")
    else:
        print("[N1-01-AUDIT] side file not written in dry run (pass --dry-run-write-side-file to write it).")

    print("[N1-01-AUDIT] DRY RUN OK. To run the 10-cell GPU audit on a CUDA host (loads 1.5B only, 10 generations):")
    print("[N1-01-AUDIT]   python3 -u experiment_n1_01_somacross_win_audit.py \\")
    print("[N1-01-AUDIT]     --pilot-results <n1_01_somacross_results.json> \\")
    print("[N1-01-AUDIT]     --benchmark <experiment_wave338_soma_v412_corrected_benchmark.py> \\")
    print("[N1-01-AUDIT]     --engine <soma_v2_engine.py> --roster <roster_v2.json> \\")
    print("[N1-01-AUDIT]     --recovery-dir <dir> --out <audit_results.json> --side-out <audit_prompts.md> \\")
    print("[N1-01-AUDIT]     --yes-run-gpu")
    print(f"[N1-01-AUDIT] elapsed_s={round(time.time() - t_start, 2)}")
    return 0


# --------------------------------------------------------------------------- #
# GPU audit
# --------------------------------------------------------------------------- #
def _verify_call(B, arm: str, raw: str, target) -> Tuple[bool, str]:
    try:
        ok, err = B.verify(arm, raw, target)
        return bool(ok), ("" if err is None else str(err))
    except Exception as e:  # noqa: BLE001
        return False, f"VERIFY_EXCEPTION {type(e).__name__}: {e}"


def _classify_outcome(repro_status: str, alt_ok: bool, ds_ok: bool) -> str:
    if repro_status != "match":
        return "REPRODUCIBILITY_FAIL"
    if alt_ok and ds_ok:
        return "BOTH_VERIFIERS_PASS"
    if alt_ok and not ds_ok:
        return "ALT_PASS_DATASET_FAIL"
    if (not alt_ok) and ds_ok:
        return "ALT_FAIL_DATASET_PASS"
    return "BOTH_VERIFIERS_FAIL"


def _summarize(cells: List[dict]) -> dict:
    n = len(cells)
    repro = [c for c in cells if c.get("reproducibility_ok") is True]
    repro_fail = [c for c in cells if c.get("reproducibility_ok") is False]
    agree = sum(1 for c in cells if c.get("verdicts_agree") is True)
    disagree = [c for c in cells if c.get("verdicts_agree") is False]
    alt_pass_ds_fail = [(c["task_id"], c["arm"]) for c in cells
                        if c.get("alt_verdict") is True and c.get("dataset_verdict") is False]
    cross = [c for c in cells if c.get("cross_family")]
    cross_disagree = [(c["task_id"], c["arm"]) for c in cross if c.get("verdicts_agree") is False]
    return {
        "n_cells": n,
        "n_reproducibility_match": len(repro),
        "n_reproducibility_mismatch": len(repro_fail),
        "reproducibility_failures": [[c["task_id"], c["arm"]] for c in repro_fail],
        "reproducibility_all_ok": len(repro_fail) == 0,
        "n_alt_verdict_pass": sum(1 for c in cells if c.get("alt_verdict") is True),
        "n_dataset_verdict_pass": sum(1 for c in cells if c.get("dataset_verdict") is True),
        "n_verdicts_agree": agree,
        "n_verdicts_disagree": len(disagree),
        "verdict_agreement_all": len(disagree) == 0,
        "verdict_disagreement_cells": [[c["task_id"], c["arm"], c.get("alt_verdict"), c.get("dataset_verdict")]
                                       for c in disagree],
        "n_alt_pass_dataset_fail": len(alt_pass_ds_fail),
        "alt_pass_dataset_fail_cells": alt_pass_ds_fail,
        "n_cross_family_cells": len(cross),
        "n_cross_family_verdicts_disagree": len(cross_disagree),
        "cross_family_verdict_disagreement_cells": cross_disagree,
        "n_alt_verdict_matches_pilot_arm_pass": sum(
            1 for c in cells if c.get("alt_verdict_matches_pilot") is True),
        "alt_verdict_mismatches_pilot_arm_pass": [[c["task_id"], c["arm"]]
                                                  for c in cells if c.get("alt_verdict_matches_pilot") is False],
    }


def run_gpu_audit(args, paths, pilot_mod, pre, t_start) -> int:
    try:
        import torch
        import torch.nn.functional as F
    except Exception as e:  # noqa: BLE001
        raise SystemExit(
            f"[N1-01-AUDIT] --yes-run-gpu needs a CUDA PyTorch environment, but importing torch failed: "
            f"{type(e).__name__}: {e}. Nothing was run. Omit --yes-run-gpu for the CPU dry run."
        )
    if not torch.cuda.is_available():
        raise SystemExit(
            "[N1-01-AUDIT] --yes-run-gpu was given but torch.cuda.is_available() is False. "
            "This audit is designed for a CUDA L4 and refuses to run on CPU. Nothing was run."
        )
    # preflight problems were already surfaced by main() ; keep a defensive copy here
    if pre.get("problems"):
        raise SystemExit("[N1-01-AUDIT] preflight problems: " + "; ".join(pre["problems"]))

    engine_sha = pilot_mod.sha256_file(paths["engine"])
    if args.expected_engine_sha_prefix and not engine_sha.startswith(args.expected_engine_sha_prefix):
        raise SystemExit(f"[N1-01-AUDIT] engine sha {engine_sha} does not start with {args.expected_engine_sha_prefix!r}")

    B, eng = pilot_mod.import_benchmark(paths["benchmark"], paths["engine"])
    imported_engine = Path(eng.__file__).resolve()
    if imported_engine != Path(paths["engine"]).resolve():
        raise SystemExit(f"[N1-01-AUDIT] imported engine {imported_engine} != {paths['engine']}")
    if pilot_mod.sha256_file(imported_engine) != engine_sha:
        raise SystemExit("[N1-01-AUDIT] imported engine sha differs from precomputed engine sha")
    verify_c99 = getattr(eng, "verify_c99_fenced", None)
    if not (callable(verify_c99) and getattr(B, "verify_c99_fenced", None) is verify_c99
            and getattr(verify_c99, "__module__", "") == "soma_v2_engine"):
        raise SystemExit("[N1-01-AUDIT] benchmark.verify_c99_fenced is not soma_v2_engine.verify_c99_fenced")

    roster, rproblems = pilot_mod.load_roster(paths["roster"])
    if rproblems:
        raise SystemExit("[N1-01-AUDIT] roster validation failed: " + "; ".join(rproblems))

    # same process-level seed semantics as the pilot (once, before the model is built)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    cap = torch.cuda.get_device_capability(0)
    dtype = torch.bfloat16 if cap[0] >= 8 else torch.float16
    hw = torch.cuda.get_device_name(0)
    device = torch.device("cuda")

    print("=" * 96)
    log(f"SomaCross WIN AUDIT: {len(pre['cells'])} cells, 1.5B host only, seed={args.seed}, device={hw}, dtype={dtype}")
    log(f"engine_sha={engine_sha} benchmark_sha={pre['checks']['benchmark_sha256']} "
        f"roster_sha={pre['checks']['roster_file_sha256']}")
    log("No router fit, no 3B / Stage-2, no full benchmark; only the 10 passing (task, arm) cells.")
    print("=" * 96, flush=True)

    train_items = pilot_mod.build_train_items(B)
    eval_items = pilot_mod.build_eval_items(B)
    item_checks, iproblems = pilot_mod.validate_items(B, roster, train_items, eval_items)
    if iproblems:
        raise SystemExit("[N1-01-AUDIT] eval_items validation failed: " + "; ".join(iproblems))
    fp448 = pilot_mod.eval_items_fingerprint(eval_items)
    if fp448 != pre["pilot"].get("provenance", {}).get("eval_items_fingerprint_448"):
        raise SystemExit("[N1-01-AUDIT] eval_items fingerprint differs from pilot provenance (inputs changed?)")
    log(f"eval_items={len(eval_items)} train_items={len(train_items)} fingerprint_448={fp448}")

    # Re-check the exact dataset arm from eval_items[tid][0] / B.ARMS for every cell.
    for c in pre["cells"]:
        tid = c["task_id"]
        arm_i, sysp, user, target, max_t = eval_items[tid]
        ds_arm = B.ARMS[arm_i]
        if ds_arm != c["dataset_arm"]:
            raise SystemExit(f"[N1-01-AUDIT] task {tid}: eval_items dataset arm {ds_arm} != pilot item {c['dataset_arm']}")
        if int(max_t) != c["max_t"]:
            raise SystemExit(f"[N1-01-AUDIT] task {tid}: eval_items max_t {max_t} != pilot max_t {c['max_t']}")
        if pilot_mod.target_fingerprint(target) != c["pilot_target_sha256"]:
            raise SystemExit(f"[N1-01-AUDIT] task {tid}: eval_items target hash != pilot row target_sha256")
        c["dataset_arm_from_eval_items"] = ds_arm
        c["dataset_arm_index_from_eval_items"] = int(arm_i)

    try:
        B.ensure_rustc()
    except Exception as e:  # noqa: BLE001
        log(f"WARNING: B.ensure_rustc() raised {type(e).__name__}: {e} (continuing; C verifiers use gcc)")
    cc = shutil.which("gcc") or shutil.which("cc")
    log(f"c_compiler={cc}")
    if cc is None:
        log("WARNING: no gcc/cc found; all C-family verifier calls will fail with 'no_c_compiler'")

    tok = B.AutoTokenizer.from_pretrained(HOST_1P5B)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    def fmt(sys_p: str, usr_p: str) -> str:
        return tok.apply_chat_template(
            [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}],
            tokenize=False, add_generation_prompt=True)

    tids = sorted({c["task_id"] for c in pre["cells"]})
    ev_txt: Dict[int, str] = {}
    prompt_sha_checks: Dict[str, bool] = {}
    for tid in tids:
        _ai, sysp, user, _target, _mt = eval_items[tid]
        ev_txt[tid] = fmt(sysp, user)
        prompt_sha_checks[str(tid)] = (pilot_mod.sha256_text(ev_txt[tid]) ==
                                       pre["items"][tid].get("prompt_sha256"))
    log(f"prompt_sha256 chat-template check: {prompt_sha_checks}")

    m15 = B.AutoModelForCausalLM.from_pretrained(
        HOST_1P5B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0})
    m15.eval()
    B.quantize_spine_asym_4bit_inplace(m15, 64)
    n15 = len(m15.model.layers)
    full15 = {0, 4, 8, 12, 16, 20, 24, n15 - 1}
    for i in range(n15):
        m15.model.layers[i] = B.O1MaskWrapper(m15.model.layers[i], sink=4, win=128, enabled=(i not in full15))
    log(f"host loaded: layers={n15}; 4bit spine group=64; O1Mask full={sorted(full15)}")

    # Exact benchmark Stage-1 cart state: benchmark.prepare_cascade(output_dir, fresh staging_dir)
    recovery_dir_arg = paths.get("recovery_dir")
    _tmp_out_ctx = None
    if recovery_dir_arg is not None:
        recovery_out_dir = Path(recovery_dir_arg)
        recovery_out_dir.mkdir(parents=True, exist_ok=True)
    else:
        _tmp_out_ctx = tempfile.TemporaryDirectory(prefix="n1-01-audit-recovery-out-")
        recovery_out_dir = Path(_tmp_out_ctx.name)
    carts15 = {}
    cart_errors = {}
    try:
        with tempfile.TemporaryDirectory(prefix="n1-01-audit-staging-") as stage_tmp:
            log(f"benchmark.prepare_cascade(output_dir={recovery_out_dir}, staging_dir=<fresh temp>) ...")
            (p15_map, p3_map, fp16_arms_prep, prepared_bundle_mb,
             prepared_bundle_sha_ret) = B.prepare_cascade(recovery_out_dir, Path(stage_tmp))
            prepared_bundle_path = recovery_out_dir / "soma_v412_reconstructed_ternary_44skill.soma_cascade"
            prepared_bundle_sha = pilot_mod.sha256_file(prepared_bundle_path)
            if prepared_bundle_sha != prepared_bundle_sha_ret:
                raise SystemExit("[N1-01-AUDIT] prepare_cascade bundle sha differs from returned sha")
            if set(fp16_arms_prep) != set(pilot_mod.FP16_ARMS):
                raise SystemExit("[N1-01-AUDIT] prepare_cascade fp16_arms != benchmark fp16 arm set")
            log(f"prepared v4.12 bundle: sha256={prepared_bundle_sha} mb={prepared_bundle_mb}")
            carts15, cart_errors, _cart_loads_meta = pilot_mod.load_recovery_carts(
                B, p15_map, fp16_arms_prep, device)
    finally:
        if _tmp_out_ctx is not None:
            _tmp_out_ctx.cleanup()

    needed_arms = sorted({c["arm"] for c in pre["cells"]})
    missing_arms = [a for a in needed_arms if a not in carts15]
    if missing_arms:
        raise SystemExit(f"[N1-01-AUDIT] cart load failed for needed arms {missing_arms}: {cart_errors}")
    log(f"1.5B carts loaded={len(carts15)}/44; needed arms present={len(needed_arms)}; cart_errors={len(cart_errors)}")

    keys15 = sorted(set().union(*[c.keys() for c in carts15.values()]))
    bw15 = {k: getattr(m15.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone()
            for k in keys15}
    rn15 = {k: w.float().norm(dim=1, keepdim=True).clamp_min(1e-8) for k, w in bw15.items()}
    alpha_values = {arm: float(B.ALPHA_15_MAP.get(arm, 1.0)) for arm in needed_arms}

    result: Dict[str, Any] = {
        "schema": SCHEMA,
        "experiment": EXPERIMENT,
        "status": "running",
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t_start)),
        "argv": sys.argv,
        "mode": "gpu_audit",
        "seed": int(args.seed),
        "host_model": HOST_1P5B,
        "stage2_3b_calls": 0,
        "stage2_used": False,
        "device": {"type": "cuda", "name": hw, "capability": [int(cap[0]), int(cap[1])], "dtype": str(dtype)},
        "pilot_results": {"path": str(paths["pilot_results"]), "sha256": pre["checks"]["pilot_results_sha256"]},
        "provenance": {
            "benchmark": {"path": str(paths["benchmark"]), "sha256": pre["checks"]["benchmark_sha256"]},
            "engine": {"path": str(paths["engine"]), "sha256": engine_sha,
                       "expected_sha_prefix": args.expected_engine_sha_prefix,
                       "verify_c99_fenced_module": getattr(verify_c99, "__module__", None),
                       "verify_c99_fenced_is_benchmark_symbol": True},
            "roster": {"path": str(paths["roster"]), "file_sha256": pre["checks"]["roster_file_sha256"]},
            "v47_bundle": {"path": str(paths["v47_bundle"]), "sha256": pre["checks"]["v47_bundle_sha256"]},
            "teacher_carts": dict(pre["pilot"].get("provenance", {}).get("teacher_carts", {})),
            "recovery": {"mode": "benchmark.prepare_cascade(output_dir, fresh temp staging_dir); "
                                 "pilot.load_recovery_carts (fp16 direct; tau 0.9; simd_swar_c99 tau 0.55)",
                         "output_dir": str(recovery_out_dir)},
            "alpha_source": "benchmark.ALPHA_15_MAP (missing -> 1.0), same as pilot",
            "alpha_values_for_audited_arms": alpha_values,
            "cart_state_source": "benchmark.prepare_cascade staging p15_map -> pilot.load_recovery_carts",
            "eval_items_fingerprint_448": fp448,
            "arm_order": list(pilot_mod.ARM_ORDER),
            "verifier_dispatch_chain": pre["checks"].get("verify_dispatch_chain", []),
            "verifier_dispatch_conditions": pre["checks"].get("verify_dispatch_conditions", []),
            "notes": [
                "Same deterministic greedy settings as the pilot: batch=1, do_sample=False, "
                "max_new_tokens=eval_items[tid][4], tokenizer chat template with add_generation_prompt=True.",
                "Seed semantics: random.seed(0)+torch.manual_seed(0)+torch.cuda.manual_seed_all(0) once "
                "before model build; no per-cell reseed (same as pilot).",
                "No router fit: the dataset/standard arm is known from the pilot evidence; "
                "dataset_arm is re-derived from B.ARMS[eval_items[tid][0]].",
            ],
        },
        "checks": {
            **{k: v for k, v in pre["checks"].items()
               if k not in ("verify_dispatch_chain", "verify_dispatch_conditions")},
            "prompt_sha256_chat_template_matches_pilot": prompt_sha_checks,
            "item_checks": item_checks,
            "c_compiler": cc,
            "carts_needed_present": True,
        },
        "cells": [],
    }
    out_path = Path(paths["out"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pilot_mod.atomic_write_json(out_path, result)

    cell_lookup = {(c["task_id"], c["arm"]): c for c in pre["cells"]}
    by_arm: Dict[str, List[dict]] = {}
    for c in pre["cells"]:
        by_arm.setdefault(c["arm"], []).append(c)

    t_loop = time.time()
    try:
        with torch.no_grad():
            for arm in pilot_mod.ARM_ORDER:
                if arm not in by_arm:
                    continue
                arm_t0 = time.time()
                arm_cart = carts15[arm]
                a_scale = float(B.ALPHA_15_MAP.get(arm, 1.0))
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

                for c in by_arm[arm]:
                    tid = c["task_id"]
                    cell_t0 = time.time()
                    max_t = int(eval_items[tid][4])
                    enc = tok([ev_txt[tid]], return_tensors="pt", padding=True).to(device)
                    in_len = enc["input_ids"].shape[1]
                    out = m15.generate(**enc, max_new_tokens=max_t, do_sample=False,
                                       pad_token_id=tok.eos_token_id)
                    raw = tok.decode(out[0][in_len:], skip_special_tokens=True)
                    gen_sha = pilot_mod.sha256_text(raw)
                    gen_chars = len(raw)
                    target = eval_items[tid][3]
                    dataset_arm = B.ARMS[eval_items[tid][0]]

                    pilot_sha = c.get("pilot_gen_sha256")
                    pilot_chars = c.get("pilot_gen_chars")
                    if pilot_sha is None:
                        repro_status = "pilot_hash_unavailable"
                        repro_ok = None
                    elif gen_sha == pilot_sha and gen_chars == pilot_chars:
                        repro_status = "match"
                        repro_ok = True
                    else:
                        repro_status = "mismatch"
                        repro_ok = False

                    alt_ok, alt_err = _verify_call(B, arm, raw, target)
                    ds_ok, ds_err = _verify_call(B, dataset_arm, raw, target)
                    alt_err, alt_tr = _clip(alt_err, MAX_VERIFY_ERROR_CHARS)
                    ds_err, ds_tr = _clip(ds_err, MAX_VERIFY_ERROR_CHARS)
                    raw_saved, raw_tr = _clip(raw, int(args.max_raw_chars))

                    rec = {
                        "task_id": int(tid),
                        "arm": arm,
                        "arm_index": int(c.get("arm_index", -1)),
                        "dataset_arm": dataset_arm,
                        "dataset_arm_index": int(eval_items[tid][0]),
                        "standard_router_arm": c.get("standard_router_arm"),
                        "is_routed": bool(c.get("is_routed")),
                        "newly_solved_by_this_arm": bool(c.get("newly_solved_by_this_arm")),
                        "max_t": max_t,
                        "pilot_arm_pass": True,
                        "pilot_gen_sha256": pilot_sha,
                        "pilot_gen_chars": pilot_chars,
                        "gen_sha256": gen_sha,
                        "gen_chars": gen_chars,
                        "reproducibility_ok": repro_ok,
                        "reproducibility_status": repro_status,
                        "raw_sha256": gen_sha,
                        "raw_text": raw_saved,
                        "raw_saved_chars": len(raw_saved),
                        "raw_truncated": bool(raw_tr),
                        "max_raw_chars": int(args.max_raw_chars),
                        "alt_verifier_family": c.get("alt_verifier_family"),
                        "dataset_verifier_family": c.get("dataset_verifier_family"),
                        "cross_family": bool(c.get("cross_family")),
                        "alt_verdict": alt_ok,
                        "alt_error": alt_err,
                        "alt_error_truncated": bool(alt_tr),
                        "dataset_verdict": ds_ok,
                        "dataset_error": ds_err,
                        "dataset_error_truncated": bool(ds_tr),
                        "verdicts_agree": bool(alt_ok == ds_ok),
                        "alt_verdict_matches_pilot_arm_pass": bool(alt_ok == bool(c.get("pilot_arm_pass"))),
                        "alt_pass_dataset_fail": bool(alt_ok and not ds_ok),
                        "outcome": _classify_outcome(repro_status, alt_ok, ds_ok),
                        "elapsed_s": round(time.time() - cell_t0, 3),
                    }
                    result["cells"].append(rec)
                    result["progress"] = {"cells_done": len(result["cells"]), "cells_total": len(pre["cells"])}
                    pilot_mod.atomic_write_json(out_path, result)
                    print(f"[N1-01-AUDIT] task {tid:3d} arm {arm:<16s} ds={dataset_arm:<14s} "
                          f"repro={repro_status:<8s} alt={int(alt_ok)} ds_v={int(ds_ok)} "
                          f"agree={int(alt_ok == ds_ok)} cross={int(bool(c.get('cross_family')))} "
                          f"{rec['outcome']} | {rec['elapsed_s']:.2f}s", flush=True)
                    if repro_status == "mismatch":
                        log(f"REPRODUCIBILITY FAIL task {tid} arm {arm}: pilot={pilot_sha} got={gen_sha} "
                            f"(chars pilot={pilot_chars} got={gen_chars})")
                log(f"arm {arm:<16s} done in {time.time() - arm_t0:.1f}s")
    except Exception as e:  # noqa: BLE001
        result["status"] = "aborted"
        result["abort_error"] = f"{type(e).__name__}: {e}"
        result["elapsed_s"] = round(time.time() - t_start, 1)
        pilot_mod.atomic_write_json(out_path, result)
        raise

    summary = _summarize(result["cells"])
    result["summary"] = summary
    result["status"] = "complete"
    result["elapsed_s"] = round(time.time() - t_start, 1)
    result["loop_s"] = round(time.time() - t_loop, 1)
    pilot_mod.atomic_write_json(out_path, result)

    md = build_side_markdown(pilot_mod, pre, result, "GPU AUDIT — re-generated raw + both verifier verdicts",
                             _now_utc())
    _atomic_write_text(Path(paths["side_out"]), md)
    log(f"wrote results: {out_path}")
    log(f"wrote prompt/target/raw side file: {paths['side_out']}")

    log("================ N1-01 SomaCross WIN AUDIT summary ================")
    for c in result["cells"]:
        log(f"task {c['task_id']:3d} arm {c['arm']:<16s} dataset={c['dataset_arm']:<14s} "
            f"repro={c['reproducibility_status']:<8s} alt={c['alt_verdict']} dataset_v={c['dataset_verdict']} "
            f"agree={c['verdicts_agree']} cross={c['cross_family']} -> {c['outcome']}")
    log(json.dumps(summary, sort_keys=True))
    if not summary["reproducibility_all_ok"]:
        log("RESULT: REPRODUCIBILITY_FAIL — raw output does not match pilot gen_sha256 for at least one cell.")
    if summary["n_verdicts_disagree"]:
        log("RESULT: VERIFIER_VERDICT_DISAGREEMENT — alt-arm pass is NOT confirmed by the dataset-arm verifier "
            "for the listed cell(s).")
    else:
        log("RESULT: all reproduced raw outputs get the same verdict from alt-arm and dataset-arm verifiers.")
    log(f"elapsed_s={result['elapsed_s']}")
    return 0 if summary["reproducibility_all_ok"] else 3


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def parse_args(argv=None) -> argparse.Namespace:
    here = _here()
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pilot-results", type=Path, default=here / "n1_01_somacross_results.json",
                   help="pilot result JSON (read-only; default sibling n1_01_somacross_results.json)")
    p.add_argument("--pilot-script", type=Path, default=here / "experiment_n1_01_somacross_pilot.py",
                   help="pilot script whose helpers are reused (read-only)")
    p.add_argument("--benchmark", type=Path, default=None,
                   help="experiment_wave338_soma_v412_corrected_benchmark.py (default sibling)")
    p.add_argument("--engine", type=Path, default=None, help="soma_v2_engine.py (default sibling)")
    p.add_argument("--roster", type=Path, default=None, help=".soma/tier1/roster_v2.json (default repo path)")
    p.add_argument("--recovery-dir", type=Path, default=None,
                   help="output dir for benchmark.prepare_cascade's reconstructed v4.12 bundle "
                        "(default: fresh temp dir)")
    p.add_argument("--out", type=Path, default=Path("n1_01_somacross_win_audit_results.json"),
                   help="audit results JSON path (new file; default ./n1_01_somacross_win_audit_results.json)")
    p.add_argument("--side-out", type=Path, default=Path("n1_01_somacross_win_audit_prompts.md"),
                   help="readable prompt/target/raw side file (new file)")
    p.add_argument("--max-raw-chars", type=int, default=MAX_RAW_CHARS,
                   help="clip stored raw text at this many characters (full sha always recorded)")
    p.add_argument("--seed", type=int, default=0,
                   help="same process-level seed semantics as pilot (greedy decoding; default 0)")
    p.add_argument("--expected-engine-sha-prefix", default=DEFAULT_ENGINE_SHA_PREFIX,
                   help="soma_v2_engine.py sha256 must start with this (default d89ac6e6); '' to override")
    p.add_argument("--yes-run-gpu", action="store_true",
                   help="REQUIRED to load the 1.5B model and run the 10 greedy generations; without it: dry run")
    p.add_argument("--dry-run-write-side-file", action="store_true",
                   help="dry run only: also write the static prompt/target side file (no raw yet)")
    return p.parse_args(argv)


def main(argv=None) -> int:
    t_start = time.time()
    args = parse_args(argv)
    here = _here()
    pilot_script = (Path(args.pilot_script).expanduser().resolve()
                    if args.pilot_script else (here / "experiment_n1_01_somacross_pilot.py"))
    pilot_mod = load_pilot_module(pilot_script)
    paths = resolve_paths(args, pilot_mod)
    pre = preflight(pilot_mod, paths, args)
    if pre.get("problems"):
        for p in pre["problems"]:
            print("[N1-01-AUDIT] PROBLEM: " + p)
        print("[N1-01-AUDIT] preflight failed; nothing was run.")
        return 1
    if not args.yes_run_gpu:
        return dry_run(args, paths, pilot_mod, pre, t_start)
    return run_gpu_audit(args, paths, pilot_mod, pre, t_start)


if __name__ == "__main__":
    raise SystemExit(main())

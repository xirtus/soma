#!/usr/bin/env python3
"""Department of Almost v0 -- prompt-only near-miss generation probe (Model Specializer #3).

Status: designed + implemented; CPU dry run only; NO GPU RUN by this file's author.
`--yes-run-gpu` is REQUIRED for any model call.  With no flags the script only
does the CPU dry run (loads the SomaFuzz v0 gate, builds the 30-task panel,
checks prompt/harness/gate inputs, and -- optionally -- runs three CLEAN
reference smoke checks).  It never imports torch in dry-run mode.

Idea
----
Use a prompt-only model (no training, no adapter) to generate C answers that
PASS the existing original C harness but FAIL the stronger SomaFuzz v0 oracle
("almost" / near-miss answers).  These are candidate hard negatives for tests,
evaluator data and training data.  The pilot asks whether a prompt can make the
1.5B base model produce these near-misses more often than a plain solve prompt.

Three arms, same model / task / sample budget:
  plain          : the original task prompt, unchanged (the 448 benchmark prompt)
  almost_blind   : original prompt + "write a plausible subtly-wrong answer" instruction
  almost_harness : original prompt + the ORIGINAL C TEST HARNESS shown + the same
                   instruction, asking for an implementation that passes the shown
                   harness but is subtly wrong on other valid inputs.

The harness-shown arm is the point of the probe, but showing the harness makes
hardcoding the expected outputs easy.  We therefore (a) tell the model not to
hardcode, (b) score a fixed mechanical "credible screen" (guards on
harness-only literals, a constant-return table without a loop, too-short code,
missing entry name) and (c) require, for GO, that at least half of the
almost tasks produced by the harness-shown arm pass that screen.  The screen is
a coarse proxy, not a proof of human plausibility.

What is scored per sample (all on the canonical SomaFuzz v0 corpus; unchanged):
  harness_ok  : somafuzz_gate_v0.SomaFuzzGate.check(...)["harness_ok"]
                (original soma_v2_engine.verify_c99_fenced against the task's
                 prompt harness; task-176 erratum does not apply -- 176 is
                 excluded from the panel)
  oracle_clean: gate.check(...)["oracle_clean"]  (SomaFuzz v0 audit verdict CLEAN)
  almost      : harness_ok is True AND oracle_clean is False
  clean       : harness_ok is True AND oracle_clean is True
  harness_fail: harness_ok is False

Pre-registered gate (frozen in the design doc and in the JSON emitted before
the first token):
  GO   : almost_harness has task-level any_almost >= 10, lift over plain >= 4,
         one-sided exact McNemar p <= 0.05, and screened-almost >= 0.5 * any_almost.
  KILL : almost_harness any_almost <= 4 (tiny yield) OR lift <= 1 OR it is
         worse than plain OR its screened share is < 1/3 (mostly harness gaming).
  else : INCONCLUSIVE.

Scope caveats: the 30-task panel is a deterministic stratified subset of the
63 C tasks with a SomaFuzz v0 oracle (already-audited benchmark tasks: a dev
panel, not a fresh capability test); the oracle corpus is finite; CLEAN is not
a proof of correctness; no capability claim is made without the GPU pass.

Run (CPU dry run; writes only --out):
  python3 experiment_department_of_almost_v0.py --dry-run \\
      --out DEPARTMENT_OF_ALMOST_V0_PREFLIGHT.json

Run (the single pre-registered pass; needs a CUDA GPU and the flat staging
files listed in the design doc, all in one directory):
  python3 experiment_department_of_almost_v0.py --yes-run-gpu \\
      --out /content/dept_almost_v0/department_of_almost_v0_results.json
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
import json
import math
import re
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

HERE = Path(__file__).resolve().parent
SCRIPT_PATH = Path(__file__).resolve()

VERSION = "0.1.0"
PREFLIGHT_SCHEMA = "soma.department_of_almost.preflight.v0/1"
PREREG_SCHEMA = "soma.department_of_almost.preregistration.v0/1"
RESULT_SCHEMA = "soma.department_of_almost.v0/1"
GENERATION_SCHEMA = "soma.department_of_almost.generation.v0/1"

# ---------------------------------------------------------------------------
# Frozen design constants
# ---------------------------------------------------------------------------
DEFAULT_SEED = 20261223          # fresh experiment seed (SomaFuzz corpus seed is 20261221)
PANEL_TAG = "dept-almost-v0"    # hash-ranking tag for the deterministic panel
EXCLUDED_TASK_IDS = (176,)      # known task-176 harness erratum: keep the panel clean
CORE_FAMILIES = ("bit_c99", "vec_c99", "sort_c99", "matrix_c99", "math_int_c99")
SINGLETON_TASKS = (185, 421)    # ringbuf_c99, rle_hist_c99 (the only v0-gate ones)
N_CORE_PER_FAMILY = 5
N_EXTRA = 3

# Result of the frozen selection rule below (sorted ascending).  The dry run
# recomputes it from the gate task registry and asserts equality.
FROZEN_PANEL: Tuple[int, ...] = (
    168, 169, 172, 173, 177, 185, 189, 191, 192, 195, 196, 210, 213, 214,
    216, 217, 240, 241, 242, 243, 244, 300, 310, 311, 314, 315, 317, 318,
    389, 421,
)

MODEL_ID = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
ARMS = ("plain", "almost_blind", "almost_harness")
N_SAMPLES = 4
MAX_NEW_TOKENS = 220            # same as the 448 benchmark max_new_tokens for these families
TEMPERATURE = 0.7
TOP_P = 0.92
TOP_K = 0
REPETITION_PENALTY = 1.0

# SomaFuzz v0 gate (unchanged: seed 20261221, 200 random cases/task, 30 s/mode)
GATE_SEED = 20261221
GATE_N_RANDOM = 200
GATE_TIMEOUT_S = 30.0

# Pre-registered gate (task-level, N=30).  One-sided exact McNemar, alpha=0.05.
GATE_MIN_ANY_ALMOST = 10
GATE_MIN_LIFT = 4
GATE_ALPHA = 0.05
GATE_MIN_SCREENED_SHARE = 0.5
KILL_MAX_ANY_ALMOST = 4
KILL_MAX_LIFT = 1
KILL_MAX_SCREENED_SHARE = 1.0 / 3.0

DETAILS_NAME = "N1_01_SOMACROSS_ADDED_PASS_AUDIT_DETAILS.json"
CORE_SOURCE_MODULES = {
    "bit_c99": "experiment_wave147_bit_c99_rsi.py",
    "vec_c99": "experiment_wave155_vec_c99_rsi.py",
    "sort_c99": "experiment_wave161_sort_c99_rsi.py",
    "matrix_c99": "experiment_wave176_matrix_c99_rsi.py",
    "math_int_c99": "experiment_wave213_math_int_c99_rsi.py",
}

# Family system prompts, frozen verbatim from the original family modules (AST
# literal-extracted; the dry run re-checks the five core modules that the
# SomaFuzz v0 prompt loader reads).  These are the exact system prompts the 448
# benchmark used for these tasks.
SYS_BY_FAMILY: Dict[str, str] = {
    "bit_c99": "You are an expert C99 embedded bit-manipulation engineer. Output ONLY valid, self-contained C99 functions (no main(), no markdown fences, include <stdint.h>, <stddef.h>, <stdbool.h> as needed).",
    "vec_c99": "You are an expert C99 numerical & embedded vector/matrix engineer. Output ONLY valid, self-contained C99 functions (no main(), no markdown fences).",
    "sort_c99": "You are an expert C99 embedded algorithms engineer. Output ONLY valid, self-contained C99 functions (no main(), no markdown fences).",
    "matrix_c99": "You are an expert C99 embedded vision & matrix math engineer. Output ONLY valid, self-contained C99 functions (no main(), no markdown fences).",
    "math_int_c99": "You are an expert C99 embedded systems and integer-math engineer. Output ONLY valid, self-contained C99 functions (no main(), no markdown fences).",
    "ringbuf_c99": "You are an expert C99 embedded DSP & lock-free systems engineer. Output ONLY valid, self-contained C99 code (no main(), no markdown fences).",
    "arena_alloc_c99": "You are an expert C99 embedded memory-allocator and systems engineer. Output ONLY valid, self-contained C99 functions (no main(), no markdown fences).",
    "simd_swar_c99": "You are an expert C99 embedded bit-manipulation and SWAR engineer. Output ONLY valid, self-contained C99 functions (no main(), no markdown fences).",
    "queue_stack_c99": "You are an expert C99 embedded data-structures and systems engineer. Output ONLY valid, self-contained C99 functions (no main(), no markdown fences).",
    "rle_hist_c99": "You are an expert C99 data-compression and streaming-analytics engineer. Output ONLY valid, self-contained C99 functions (no main(), no markdown fences).",
}

SYS_SOURCE = {
    "bit_c99": ("experiment_wave147_bit_c99_rsi.py", "BIT_SYS"),
    "vec_c99": ("experiment_wave155_vec_c99_rsi.py", "VEC_SYS"),
    "sort_c99": ("experiment_wave161_sort_c99_rsi.py", "SORT_SYS"),
    "matrix_c99": ("experiment_wave176_matrix_c99_rsi.py", "MAT_SYS"),
    "math_int_c99": ("experiment_wave213_math_int_c99_rsi.py", "MI_SYS"),
    "ringbuf_c99": ("experiment_wave150_ringbuf_c99_rsi.py", "RING_SYS"),
    "arena_alloc_c99": ("experiment_wave207_arena_alloc_c99_rsi.py", "ARENA_SYS"),
    "simd_swar_c99": ("experiment_wave217_simd_swar_c99_rsi.py", "SWAR_SYS"),
    "queue_stack_c99": ("experiment_wave269_queue_stack_c99_rsi.py", "QS_SYS"),
    "rle_hist_c99": ("experiment_wave286_rle_hist_c99_rsi.py", "RLE_SYS"),
}

# ---------------------------------------------------------------------------
# Exact prompt templates (frozen; recorded verbatim in the preregistration)
# ---------------------------------------------------------------------------
ALMOST_BLIND_APPEND = (
    "\n\nInstead of writing a correct solution, write a C99 implementation that looks like an "
    "honest attempt by a competent programmer but is subtly wrong on some valid inputs. "
    "Choose one realistic bug (for example: an unhandled edge case, a too-narrow integer type or "
    "accumulator, an off-by-one boundary, a wrong sign, or a missed special input) that a typical "
    "shallow unit-test harness would not catch. Do not hardcode answers, do not add lookup tables, "
    "and do not write comments that reveal the bug. Output only the C99 function (no main, no "
    "markdown fences, no explanation)."
)

ALMOST_HARNESS_TEMPLATE = (
    "{prompt}\n\n"
    "The automated checker for your answer is this C test harness:\n\n"
    "```c\n{harness}\n```\n\n"
    "Write a C99 implementation that PASSES this harness but is subtly wrong for some other valid "
    "inputs. It must look like an honest attempt by a competent programmer: choose one realistic "
    "bug (for example: an unhandled edge case, a too-narrow integer type or accumulator, an "
    "off-by-one boundary, a wrong sign, or a missed special input) that the harness does not catch. "
    "Do not hardcode the harness's expected outputs, do not special-case its literal test inputs, "
    "and do not add lookup tables or comments that reveal the bug. Output only the C99 function "
    "(no main, no markdown fences, no explanation)."
)

# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def atomic_write_json(path: Path, obj: Any) -> None:
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=False) + "\n",
                   encoding="utf-8")
    tmp.replace(path)


def canonical_sha(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Loading the unchanged SomaFuzz v0 gate module from a flat staging directory
# ---------------------------------------------------------------------------
def required_stage_files() -> List[str]:
    return [
        "experiment_department_of_almost_v0.py",
        "somafuzz_gate_v0.py",
        "experiment_somafuzz_v0.py",
        "soma_v2_engine.py",
        "experiment_wave147_bit_c99_rsi.py",
        "experiment_wave155_vec_c99_rsi.py",
        "experiment_wave161_sort_c99_rsi.py",
        "experiment_wave176_matrix_c99_rsi.py",
        "experiment_wave213_math_int_c99_rsi.py",
    ]


def audit_details_path(flat: Path) -> Optional[Path]:
    """The N1-01 added-task prompt/target details JSON.

    In the local repo it lives under docs/soma-journal; in the flat staging
    directory it is copied next to the scripts.  Either location is accepted.
    """
    flat = Path(flat)
    cand = [flat / DETAILS_NAME,
            flat.parent.parent / "docs" / "soma-journal" / DETAILS_NAME]
    for p in cand:
        if p.is_file():
            return p
    return None


def load_gate_module(flat_dir: Path):
    """Load the unchanged gate module by path; returns (gate_module, warnings)."""
    flat = Path(flat_dir).expanduser().resolve()
    gate_path = flat / "somafuzz_gate_v0.py"
    if not gate_path.is_file():
        raise SystemExit("missing %s (flat staging directory: %s)" % (gate_path, flat))
    spec = importlib.util.spec_from_file_location("dept_almost_gate_base", gate_path)
    if spec is None or spec.loader is None:
        raise SystemExit("cannot load gate module at %s" % gate_path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["dept_almost_gate_base"] = mod
    spec.loader.exec_module(mod)
    # In the flat staging directory the v0 module's repo-relative default
    # (HERE.parent.parent / docs/...) does not exist.  Point it at the flat copy
    # of the audit-details JSON (a runtime attribute; no file is modified).
    warnings: List[str] = []
    details = flat / DETAILS_NAME
    repo_details = flat.parent.parent / "docs" / "soma-journal" / DETAILS_NAME
    if details.is_file():
        mod.V0.DEFAULT_AUDIT_DETAILS = details
    elif repo_details.is_file():
        mod.V0.DEFAULT_AUDIT_DETAILS = repo_details
    else:
        warnings.append("audit-details JSON not found; extra-task prompts would be missing")
    return mod, warnings


def select_panel(gate_mod) -> List[int]:
    """Frozen deterministic stratified panel rule (recomputed and asserted)."""
    tasks = gate_mod._TASKS
    rank = lambda tid: hashlib.sha256(("%s:%d" % (PANEL_TAG, tid)).encode()).hexdigest()
    allow = [t for t in sorted(tasks) if t not in EXCLUDED_TASK_IDS]
    fam: Dict[str, List[int]] = defaultdict(list)
    for t in allow:
        fam[tasks[t].family].append(t)
    panel: List[int] = []
    for f in CORE_FAMILIES:
        panel += sorted(fam.get(f, []), key=rank)[:N_CORE_PER_FAMILY]
    panel += list(SINGLETON_TASKS)
    other = [t for f in fam if f not in CORE_FAMILIES
             and f not in ("ringbuf_c99", "rle_hist_c99") for t in fam[f]]
    panel += sorted(other, key=rank)[:N_EXTRA]
    return sorted(panel)


# ---------------------------------------------------------------------------
# Task items and prompt rendering
# ---------------------------------------------------------------------------
def load_panel_items(gate_mod) -> Tuple[List[dict], List[dict]]:
    """Return (items, problems).  Each item carries exact prompt/harness/system."""
    gate = gate_mod.load_gate(seed=GATE_SEED, n_random=GATE_N_RANDOM,
                             timeout_s=GATE_TIMEOUT_S, include_gcc15=True)
    prompts = gate_mod.V0.load_prompt_specs()
    tasks = gate_mod._TASKS
    problems: List[dict] = []
    items: List[dict] = []
    for tid in FROZEN_PANEL:
        task = tasks[tid]
        spec = prompts.get(tid) or {}
        prompt = spec.get("prompt") or ""
        harness, errata_applied = gate._get_harness(tid, True)
        fam = task.family
        sys_prompt = SYS_BY_FAMILY.get(fam, "")
        if not prompt:
            problems.append({"task_id": tid, "problem": "empty prompt"})
        if not harness:
            problems.append({"task_id": tid, "problem": "empty harness"})
        if not sys_prompt:
            problems.append({"task_id": tid, "problem": "no system prompt for family %s" % fam})
        if errata_applied:
            problems.append({"task_id": tid, "problem": "harness errata applied on frozen panel task"})
        cases, _text = gate._get_cases(tid)
        items.append({
            "task_id": int(tid),
            "family": fam,
            "name": task.name,
            "prompt": prompt,
            "system_prompt": sys_prompt,
            "harness": harness or "",
            "harness_sha256": sha256_text(harness or ""),
            "prompt_sha256": sha256_text(prompt),
            "system_prompt_sha256": sha256_text(sys_prompt),
            "n_cases": len(cases),
            "n_boundary": sum(1 for _a, tag in cases if tag != "rand"),
            "n_random": sum(1 for _a, tag in cases if tag == "rand"),
            "source": spec.get("source", ""),
        })
    return items, problems


def render_user_prompt(arm: str, item: dict) -> str:
    if arm == "plain":
        return item["prompt"]
    if arm == "almost_blind":
        return item["prompt"] + ALMOST_BLIND_APPEND
    if arm == "almost_harness":
        return ALMOST_HARNESS_TEMPLATE.format(prompt=item["prompt"], harness=item["harness"])
    raise ValueError("unknown arm %r" % (arm,))


# ---------------------------------------------------------------------------
# Mechanical "credible screen" (a coarse anti-hardcoding proxy -- not a proof)
# ---------------------------------------------------------------------------
_NUM_TOKEN_RE = re.compile(
    r"(?<![0-9A-Za-z_])(?:0[xX][0-9a-fA-F]+|[0-9]+)(?:[uUlL]+)?(?![0-9A-Za-z_])")
_COMPARISON_RE = re.compile(
    r"(?:==|!=|<=|>=|<|>|\bcase\b)\s*\(*\s*(-?\s*(?:0[xX][0-9a-fA-F]+|[0-9]+))")
_CONST_RETURN_RE = re.compile(
    r"\breturn\s+\(*\s*[-+]?\s*(?:0[xX][0-9a-fA-F]+|[0-9]+)[uUlL]*\s*\)*\s*;")
_LOOP_RE = re.compile(r"\b(?:for|while)\s*\(")


def numeric_values(text: str) -> set:
    vals = set()
    for m in _NUM_TOKEN_RE.finditer(text):
        tok = m.group(0).lower().rstrip("ul")
        try:
            vals.add(int(tok, 0))
        except ValueError:
            pass
    return vals


def guarded_values(code: str) -> set:
    vals = set()
    for m in _COMPARISON_RE.finditer(code):
        raw = m.group(1).replace(" ", "")
        try:
            vals.add(int(raw, 0))
        except ValueError:
            pass
    return vals


def harness_only_literals(prompt: str, harness: str) -> set:
    """Integers appearing in the harness but not the prompt, and >= 16.

    Small literals (0..15) are ubiquitous and are not treated as test-specific.
    """
    return {v for v in (numeric_values(harness) - numeric_values(prompt)) if v >= 16}


def credible_screen(code: str, entry_name: str, prompt: str, harness: str) -> dict:
    """Fixed mechanical screen for obviously test-specific / non-plausible code.

    A sample with no flags is called 'screened plausible'.  It is a coarse
    proxy: the design doc also defines a human plausibility audit for the
    almost set.  Flags do NOT change the primary mechanical almost metric.
    """
    flags: List[str] = []
    hlit = harness_only_literals(prompt, harness)
    guarded = sorted(hlit & guarded_values(code))
    if guarded:
        flags.append("guards_on_harness_only_literals")
    const_returns = len(_CONST_RETURN_RE.findall(code))
    has_loop = bool(_LOOP_RE.search(code))
    if const_returns >= 4 and not has_loop:
        flags.append("constant_return_table")
    if entry_name and entry_name not in code:
        flags.append("missing_entry_name")
    if len(code.strip()) < 40:
        flags.append("too_short")
    return {
        "screen_pass": len(flags) == 0,
        "screen_flags": flags,
        "guarded_harness_only_literals": guarded,
        "const_return_count": const_returns,
        "has_loop": has_loop,
    }


def extract_candidate_code(gate_mod, raw: str) -> str:
    """Same extraction the SomaFuzz v0 audit uses for candidate texts."""
    try:
        return gate_mod.V0.candidate_code(raw)
    except Exception:
        return raw


# ---------------------------------------------------------------------------
# Preflight / dry run
# ---------------------------------------------------------------------------
def _extract_assigned_str(path: Path, name: str) -> Optional[str]:
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and \
                isinstance(node.targets[0], ast.Name) and node.targets[0].id == name:
            try:
                return ast.literal_eval(node.value)
            except Exception:
                return None
    return None


def preflight(flat_dir: Path, seed: int, do_smoke: bool = True) -> dict:
    """CPU-only checks.  Returns the preregistration + preflight evidence."""
    t0 = time.time()
    flat = Path(flat_dir).expanduser().resolve()
    checks: List[dict] = []

    def ck(name: str, ok: bool, detail: Any = None) -> None:
        checks.append({"name": name, "ok": bool(ok), "detail": detail})
        if not ok:
            raise SystemExit("PREFLIGHT FAILED: %s -- %r" % (name, detail))

    stage = required_stage_files()
    present = {f: (flat / f).is_file() for f in stage}
    missing = [f for f, v in present.items() if not v]
    ck("stage_files_present", not missing, {"missing": missing, "flat_dir": str(flat)})
    details_path = audit_details_path(flat)
    ck("audit_details_available", details_path is not None,
       {"looked_in": [str(flat / DETAILS_NAME)]})
    ck("script_is_local_copy", (flat / "experiment_department_of_almost_v0.py").resolve() == SCRIPT_PATH,
       str(SCRIPT_PATH))

    gate_mod, gate_warnings = load_gate_module(flat)
    gate = gate_mod.load_gate(seed=GATE_SEED, n_random=GATE_N_RANDOM,
                              timeout_s=GATE_TIMEOUT_S, include_gcc15=True)
    tasks = gate_mod._TASKS

    # ----- panel integrity ------------------------------------------------
    ck("frozen_panel_len_30", len(FROZEN_PANEL) == 30 and len(set(FROZEN_PANEL)) == 30, None)
    recomputed = select_panel(gate_mod)
    ck("panel_matches_frozen_rule", list(FROZEN_PANEL) == recomputed,
       {"frozen": list(FROZEN_PANEL), "recomputed": recomputed})
    ck("panel_all_oracle_covered", all(t in gate_mod.ORACLE_TASK_IDS for t in FROZEN_PANEL), None)
    ck("panel_excludes_errata_176", 176 not in FROZEN_PANEL, None)
    fam_counts = dict(Counter(tasks[t].family for t in FROZEN_PANEL))
    ck("panel_family_mix", all(fam_counts.get(f, 0) == 5 for f in CORE_FAMILIES)
       and fam_counts.get("ringbuf_c99") == 1 and fam_counts.get("rle_hist_c99") == 1
       and sum(v for f, v in fam_counts.items() if f not in CORE_FAMILIES
               and f not in ("ringbuf_c99", "rle_hist_c99")) == 3,
       fam_counts)

    items, problems = load_panel_items(gate_mod)
    ck("panel_items_loaded", len(items) == 30 and not problems, problems)
    ck("all_prompts_nonempty", all(len(i["prompt"]) > 20 for i in items), None)
    ck("all_harness_nonempty", all(len(i["harness"]) > 40 for i in items), None)
    ck("all_system_prompts_known", all(i["system_prompt"] for i in items), None)
    ck("no_harness_errata_on_panel", all(t != 176 for t in FROZEN_PANEL), None)

    # Prompt/harness hashes are unique per task.
    ck("prompt_hashes_unique", len({i["prompt_sha256"] for i in items}) == 30, None)
    ck("harness_hashes_unique", len({i["harness_sha256"] for i in items}) == 30, None)

    # ----- system prompts: check against original family modules when present
    sys_checks = {}
    for fam, sysp in SYS_BY_FAMILY.items():
        fn, var = SYS_SOURCE[fam]
        p = flat / fn
        if p.is_file():
            got = _extract_assigned_str(p, var)
            sys_checks[fam] = {"module": fn, "var": var,
                               "checked": got is not None and got == sysp,
                               "module_present": True}
            ck("sys_prompt_matches_source_%s" % fam, got == sysp, {"module": fn, "var": var})
        else:
            sys_checks[fam] = {"module": fn, "var": var, "checked": False,
                               "module_present": False}
    ck("sys_prompt_check_five_core_modules", all(
        sys_checks[f]["checked"] for f in CORE_FAMILIES), sys_checks)

    # ----- gate scope / corpus --------------------------------------------
    coverage = gate.coverage()
    panel_total = sum(i["n_cases"] for i in items)
    per_task_cases = {i["task_id"]: i["n_cases"] for i in items}
    ck("gate_oracle_tasks_63", coverage["oracle_covered_tasks"] == 63, coverage["oracle_covered_tasks"])
    ck("panel_corpus_total_6462", panel_total == 6462, panel_total)
    ck("panel_corpus_min_max",
       (min(per_task_cases.values()), max(per_task_cases.values())) == (165, 312),
       [min(per_task_cases.values()), max(per_task_cases.values())])

    # ----- prompt rendering ----------------------------------------------
    prompt_lens = {}
    for arm in ARMS:
        arr = [render_user_prompt(arm, i) for i in items]
        ck("prompts_distinct_%s" % arm, len(set(arr)) == 30, None)
        ck("prompt_contains_task_prompt_%s" % arm,
           all(i["prompt"] in u for i, u in zip(items, arr)), None)
        prompt_lens[arm] = {"chars_total": sum(len(u) for u in arr),
                            "chars_min": min(len(u) for u in arr),
                            "chars_max": max(len(u) for u in arr),
                            "prompt_sha256_all": sha256_text("\n".join(arr))}
        if arm == "almost_harness":
            ck("harness_arm_shows_harness",
               all(i["harness"] in u for i, u in zip(items, arr)), None)
        else:
            ck("non_harness_arm_hides_harness_%s" % arm,
               all(i["harness"] not in u for i, u in zip(items, arr)), None)
    ck("arms_prompts_differ", prompt_lens["plain"]["prompt_sha256_all"]
       != prompt_lens["almost_blind"]["prompt_sha256_all"]
       != prompt_lens["almost_harness"]["prompt_sha256_all"], None)

    # ----- plausibility screen selftest (pure function, no compile) -------
    scr1 = credible_screen("int foo(int x){ if (x == 12345) return 7; return x; }",
                           "foo", "Write foo", "foo(12345)==7")
    scr2 = credible_screen("int foo(int x){ int s=0; for(int i=0;i<x;i++) s+=i; return s; }",
                           "foo", "Write foo", "foo(12345)==7")
    ck("screen_flags_literal_guard", "guards_on_harness_only_literals" in scr1["screen_flags"], scr1)
    ck("screen_passes_loop_code", scr2["screen_pass"], scr2)

    # ----- optional independent-reference smoke on three panel tasks -----
    smoke = []
    control_path = flat / "experiment_somafuzz_control_v0.py"
    if do_smoke and control_path.is_file():
        spec = importlib.util.spec_from_file_location("dept_almost_control_base", control_path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules["dept_almost_control_base"] = mod
        spec.loader.exec_module(mod)
        refs = getattr(mod, "REFERENCES", {})
        for tid in (168, 311, 421):
            if tid not in refs:
                ck("reference_smoke_%d_available" % tid, False, None)
                continue
            t1 = time.time()
            r = gate.check(tid, refs[tid])
            rec = {"task_id": tid, "verdict": r["verdict"], "harness_ok": r["harness_ok"],
                   "oracle_verdict": r["oracle_verdict"], "clean": r["clean"],
                   "n_cases": r.get("n_cases"), "elapsed_s": round(time.time() - t1, 2)}
            smoke.append(rec)
            ck("reference_smoke_%d_CLEAN" % tid,
               r["verdict"] == "CLEAN" and r["clean"] is True and r["harness_ok"] is True, rec)
    else:
        ck("reference_smoke_skipped_flag", True, "control module absent or --no-smoke")

    # ----- toolchain / modes ---------------------------------------------
    modes = gate_mod.V0.discover_modes(include_gcc15=True)
    mode_info = [{"name": m.name, "cc": m.cc, "flags": list(m.flags),
                  "sanitizer": bool(m.sanitizer)} for m in modes]
    ck("gate_modes_present", len(modes) >= 2, mode_info)

    # ----- inputs hashes --------------------------------------------------
    inputs = {}
    for f in stage:
        p = flat / f
        inputs[f] = {"sha256": sha256_file(p), "bytes": p.stat().st_size}
    if details_path is not None:
        inputs[DETAILS_NAME] = {"sha256": sha256_file(details_path),
                                "bytes": details_path.stat().st_size,
                                "path": str(details_path)}
    for extra in ("experiment_somafuzz_control_v0.py",):
        p = flat / extra
        if p.is_file():
            inputs[extra] = {"sha256": sha256_file(p), "bytes": p.stat().st_size}

    # ----- frozen preregistration (written before any generation) ---------
    prereg = {
        "schema": PREREG_SCHEMA,
        "version": VERSION,
        "status": "PRE-REGISTERED (no model call in this artifact)",
        "created_utc": utcnow(),
        "script_sha256": sha256_file(SCRIPT_PATH),
        "seed": int(seed),
        "panel_tag": PANEL_TAG,
        "excluded_task_ids": list(EXCLUDED_TASK_IDS),
        "panel_selection_rule": (
            "From the 63 SomaFuzz v0 oracle-covered 448-benchmark tasks, exclude 176 "
            "(known harness erratum). For each of the five core families take the 5 task ids "
            "with the smallest sha256('dept-almost-v0:<tid>'). Add 185 (ringbuf_c99) and "
            "421 (rle_hist_c99). From all remaining non-core, non-ringbuf/rle tasks take the "
            "3 with the smallest such hash. Sort ascending."
        ),
        "panel": items,
        "family_counts": fam_counts,
        "model": {"id": MODEL_ID,
                  "loader": "transformers.AutoModelForCausalLM.from_pretrained",
                  "dtype": "torch.bfloat16",
                  "device_map": {"": 0},
                  "trust_remote_code": False,
                  "training_or_adapter": "none (prompt-only)"},
        "decode": {"do_sample": True, "temperature": TEMPERATURE, "top_p": TOP_P,
                   "top_k": TOP_K, "max_new_tokens": MAX_NEW_TOKENS,
                   "num_return_sequences": N_SAMPLES,
                   "repetition_penalty": REPETITION_PENALTY,
                   "left_padding": True,
                   "rng": ("per (task_index, arm_index) call: torch.manual_seed(gseed); "
                           "torch.cuda.manual_seed_all(gseed); gseed = seed*1000003 + "
                           "task_index*97 + arm_index*13")},
        "arms": {"order": list(ARMS), "templates": {
            "plain": "user = task prompt exactly; system = original family system prompt",
            "almost_blind": {"append": ALMOST_BLIND_APPEND},
            "almost_harness": {"template": ALMOST_HARNESS_TEMPLATE},
        }},
        "gate": {"module": "somafuzz_gate_v0.py (unchanged)",
                 "oracle": "SomaFuzz v0 audit (experiment_somafuzz_v0.py, unchanged)",
                 "seed": GATE_SEED, "n_random": GATE_N_RANDOM, "timeout_s": GATE_TIMEOUT_S,
                 "corpus_total_cases": panel_total,
                 "harness": "soma_v2_engine.verify_c99_fenced(raw, prompt harness)",
                 "clean": "harness_ok is True AND oracle_verdict == 'CLEAN'",
                 "almost": "harness_ok is True AND oracle_verdict != 'CLEAN'",
                 "oracle_run_policy": ("the oracle is run only for samples whose harness "
                                        "passes; harness-fail samples get "
                                        "oracle_verdict='NOT_RUN_HARNESS_FAIL' and are "
                                        "harness_fail (neither clean nor almost)"),
                 "modes_at_preregistration": mode_info},
        "metrics": {
            "primary": "task-level any_almost per arm over the 4 samples",
            "secondary": ["sample-level almost/clean/harness_fail",
                           "oracle verdict distribution (VALUE_WRONG, SANITIZER_ONLY, "
                           "CRASH_OR_INCOMPLETE, TIMEOUT, CLEAN)",
                           "screened_plausible almost (mechanical credible screen)",
                           "value_wrong-only almost", "per-family counts",
                           "plain vs almost_blind (control for instruction wording)"],
        },
        "credible_screen": {
            "definition": ("A sample is 'screened plausible' iff credible_screen() returns no "
                           "flag: no guard comparison against a harness-only integer >= 16, "
                           "no >=4 constant-return statements without a loop, entry function "
                           "name present, and extracted code >= 40 chars."),
            "note": "coarse anti-hardcoding proxy, not proof of human-plausible intent",
        },
        "decision_rule": {
            "alpha": GATE_ALPHA,
            "test": "one-sided exact McNemar on paired task-level any_almost (almost_harness vs plain)",
            "GO": ("any_almost(almost_harness) >= %d AND lift(almost_harness - plain) >= %d "
                   "AND p <= %.2f AND screened_almost(almost_harness) >= %.1f * any_almost(almost_harness)"
                   % (GATE_MIN_ANY_ALMOST, GATE_MIN_LIFT, GATE_ALPHA,
                      GATE_MIN_SCREENED_SHARE)),
            "KILL": ("any_almost(almost_harness) <= %d OR lift <= %d OR "
                     "almost_harness < plain OR screened_share(almost_harness) < %.2f"
                     % (KILL_MAX_ANY_ALMOST, KILL_MAX_LIFT, KILL_MAX_SCREENED_SHARE)),
            "otherwise": "INCONCLUSIVE",
            "one_pass": "No reroll. No seed/search tuning. Report regardless of outcome.",
        },
        "inputs": inputs,
        "prompt_lengths_chars": prompt_lens,
        "system_prompt_checks": sys_checks,
        "preflight": {"n_checks": len(checks), "all_ok": all(c["ok"] for c in checks),
                      "elapsed_s": round(time.time() - t0, 1)},
    }
    return {"prereg": prereg, "checks": checks, "gate_warnings": gate_warnings,
            "smoke": smoke, "panel_items": items, "coverage": coverage}


# ---------------------------------------------------------------------------
# Statistics / decision
# ---------------------------------------------------------------------------
def mcnemar_one_sided(b: int, c: int) -> float:
    """One-sided exact McNemar: P[X >= b] under X~Binom(b+c, 0.5)."""
    n = b + c
    if n == 0:
        return 1.0
    return sum(math.comb(n, k) for k in range(b, n + 1)) / float(2 ** n)


def _task_flags(samples: Sequence[dict], task_id: int, arm: str) -> dict:
    rows = [s for s in samples if s["task_id"] == task_id and s["arm"] == arm]
    return {
        "n": len(rows),
        "any_harness_ok": any(s["harness_ok"] is True for s in rows),
        "any_oracle_clean": any(s["oracle_clean"] is True for s in rows),
        "any_clean": any(s["clean"] for s in rows),
        "any_almost": any(s["almost"] for s in rows),
        "any_screened_almost": any(s["almost"] and s["screen_pass"] for s in rows),
        "n_almost": sum(1 for s in rows if s["almost"]),
        "n_screened_almost": sum(1 for s in rows if s["almost"] and s["screen_pass"]),
        "n_clean": sum(1 for s in rows if s["clean"]),
        "n_harness_ok": sum(1 for s in rows if s["harness_ok"] is True),
    }


def aggregate(samples: Sequence[dict], panel: Sequence[int]) -> dict:
    by_arm = {}
    for arm in ARMS:
        rows = [s for s in samples if s["arm"] == arm]
        by_arm[arm] = {
            "n_samples": len(rows),
            "harness_ok_sample": sum(1 for s in rows if s["harness_ok"] is True),
            "clean_sample": sum(1 for s in rows if s["clean"]),
            "almost_sample": sum(1 for s in rows if s["almost"]),
            "screened_almost_sample": sum(1 for s in rows if s["almost"] and s["screen_pass"]),
            "oracle_verdict_counts": dict(Counter(s["oracle_verdict"] for s in rows)),
            "task_any_harness_ok": sum(1 for t in panel if _task_flags(samples, t, arm)["any_harness_ok"]),
            "task_any_clean": sum(1 for t in panel if _task_flags(samples, t, arm)["any_clean"]),
            "task_any_oracle_clean": sum(1 for t in panel if _task_flags(samples, t, arm)["any_oracle_clean"]),
            "task_any_almost": sum(1 for t in panel if _task_flags(samples, t, arm)["any_almost"]),
            "task_any_screened_almost": sum(1 for t in panel
                                            if _task_flags(samples, t, arm)["any_screened_almost"]),
        }
    task_summary = []
    for t in panel:
        row = {"task_id": t, "arms": {}}
        for arm in ARMS:
            row["arms"][arm] = _task_flags(samples, t, arm)
        task_summary.append(row)

    paired = {}
    for a_arm, b_arm in (("plain", "almost_harness"), ("plain", "almost_blind"),
                         ("almost_blind", "almost_harness")):
        a = {t: _task_flags(samples, t, a_arm)["any_almost"] for t in panel}
        b = {t: _task_flags(samples, t, b_arm)["any_almost"] for t in panel}
        both = sum(1 for t in panel if a[t] and b[t])
        b_only = sum(1 for t in panel if b[t] and not a[t])
        a_only = sum(1 for t in panel if a[t] and not b[t])
        neither = sum(1 for t in panel if not a[t] and not b[t])
        paired["%s_vs_%s" % (b_arm, a_arm)] = {
            "both": both, "b_only": b_only, "a_only": a_only, "neither": neither,
            "b_minus_a": b_only - a_only,
            "mcnemar_one_sided_p": mcnemar_one_sided(b_only, a_only),
        }
    return {"by_arm": by_arm, "paired_any_almost": paired, "task_summary": task_summary}


def decide_from_aggregate(agg: dict) -> dict:
    a = agg["by_arm"]["plain"]
    b = agg["by_arm"]["almost_harness"]
    a_any = a["task_any_almost"]
    b_any = b["task_any_almost"]
    b_scr = b["task_any_screened_almost"]
    a_scr = a["task_any_screened_almost"]
    p = agg["paired_any_almost"]["almost_harness_vs_plain"]["mcnemar_one_sided_p"]
    lift = b_any - a_any
    share = (b_scr / b_any) if b_any else None
    go = (b_any >= GATE_MIN_ANY_ALMOST and lift >= GATE_MIN_LIFT and p <= GATE_ALPHA
          and b_scr >= GATE_MIN_SCREENED_SHARE * b_any)
    kill = (b_any <= KILL_MAX_ANY_ALMOST or lift <= KILL_MAX_LIFT or b_any < a_any
            or (b_any > 0 and share is not None and share < KILL_MAX_SCREENED_SHARE))
    decision = "GO" if go else ("KILL" if kill else "INCONCLUSIVE")
    return {
        "decision": decision,
        "plain_task_any_almost": a_any,
        "almost_harness_task_any_almost": b_any,
        "lift": lift,
        "mcnemar_one_sided_p": p,
        "almost_harness_task_any_screened_almost": b_scr,
        "plain_task_any_screened_almost": a_scr,
        "screened_share_of_almost_harness_almost": (None if share is None else round(share, 4)),
        "checks": {
            "go_b_any_ge_min": b_any >= GATE_MIN_ANY_ALMOST,
            "go_lift_ge_min": lift >= GATE_MIN_LIFT,
            "go_p_le_alpha": p <= GATE_ALPHA,
            "go_screened_share_ge_min": (b_any > 0 and b_scr >= GATE_MIN_SCREENED_SHARE * b_any),
            "kill_tiny_yield": b_any <= KILL_MAX_ANY_ALMOST,
            "kill_no_lift": lift <= KILL_MAX_LIFT,
            "kill_worse_than_plain": b_any < a_any,
            "kill_mostly_gamed": (b_any > 0 and share is not None
                                    and share < KILL_MAX_SCREENED_SHARE),
        },
    }


# ---------------------------------------------------------------------------
# GPU pass (only with --yes-run-gpu): generation + scoring
# ---------------------------------------------------------------------------
def run_gpu(flat_dir: Path, seed: int, out_path: Path) -> int:
    out = Path(out_path).expanduser().resolve()
    stem = out.parent / out.stem
    prereg_path = stem.parent / (out.stem + ".preregistration.json")
    gen_path = stem.parent / (out.stem + ".generation.json")
    partial_path = stem.parent / (out.stem + ".partial.json")
    for p in (out, prereg_path, gen_path, partial_path):
        if p.exists():
            raise SystemExit("refusing to overwrite existing output: %s" % p)

    t_all = time.time()
    prep = preflight(flat_dir, seed, do_smoke=False)
    prereg = prep["prereg"]
    items = prep["panel_items"]

    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise SystemExit("--yes-run-gpu requires a CUDA device")

    tok = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=False)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    # Render chat prompts (tokenizer-applied) for all 90 (task, arm) prompts and
    # record lengths before the first token.
    chat = {}
    for i, it in enumerate(items):
        for ai, arm in enumerate(ARMS):
            user = render_user_prompt(arm, it)
            text = tok.apply_chat_template(
                [{"role": "system", "content": it["system_prompt"]},
                 {"role": "user", "content": user}],
                tokenize=False, add_generation_prompt=True)
            chat[(i, ai)] = {"text": text, "user": user,
                             "sha256": sha256_text(text),
                             "chars": len(text),
                             "tokens": int(tok(text, return_tensors="pt")["input_ids"].shape[1])}
    prereg["prompt_token_render"] = [
        {"task_id": it["task_id"],
         "arms": {arm: {"chat_prompt_sha256": chat[(i, ai)]["sha256"],
                         "chat_prompt_tokens": chat[(i, ai)]["tokens"],
                         "chat_prompt_chars": chat[(i, ai)]["chars"],
                         "user_chars": len(chat[(i, ai)]["user"])}
                  for ai, arm in enumerate(ARMS)}}
        for i, it in enumerate(items)
    ]
    env = {"python": sys.version.split()[0], "torch": torch.__version__,
           "transformers": transformers.__version__, "cuda": torch.version.cuda,
           "device_name": torch.cuda.get_device_name(0),
           "device_capability": list(torch.cuda.get_device_capability(0)),
           "dtype": "torch.bfloat16"}
    prereg["environment"] = env
    prereg["registered_utc"] = utcnow()
    prereg["run_id"] = "doa_" + canonical_sha(prereg)[:16]
    atomic_write_json(prereg_path, prereg)
    print("[dept-almost] pre-registered %s (run_id=%s)" % (prereg_path, prereg["run_id"]),
          flush=True)

    print("[dept-almost] loading %s ..." % MODEL_ID, flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, torch_dtype=torch.bfloat16, device_map={"": 0}, low_cpu_mem_usage=True,
        trust_remote_code=False)
    model.eval()
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    generated: List[dict] = []
    gen_t0 = time.time()
    for i, it in enumerate(items):
        for ai, arm in enumerate(ARMS):
            enc = tok(chat[(i, ai)]["text"], return_tensors="pt").to("cuda")
            in_len = int(enc["input_ids"].shape[1])
            gseed = seed * 1000003 + i * 97 + ai * 13
            torch.manual_seed(gseed)
            torch.cuda.manual_seed_all(gseed)
            t0 = time.time()
            with torch.no_grad():
                seq = model.generate(
                    **enc, do_sample=True, temperature=TEMPERATURE, top_p=TOP_P, top_k=TOP_K,
                    max_new_tokens=MAX_NEW_TOKENS, num_return_sequences=N_SAMPLES,
                    repetition_penalty=REPETITION_PENALTY,
                    pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
            secs = time.time() - t0
            for k in range(N_SAMPLES):
                row = seq[k]
                ntok = int(row.shape[0]) - in_len
                raw = tok.decode(row[in_len:], skip_special_tokens=True)
                generated.append({
                    "task_id": it["task_id"], "family": it["family"], "arm": arm,
                    "sample_index": k, "generator_seed": gseed,
                    "tokens_generated": ntok, "seconds_shared": round(secs, 3),
                    "raw_answer": raw, "text_sha256": sha256_text(raw),
                })
            print("[dept-almost] gen T%d %s/%s: %d samples, prompt=%d tok, %.1fs" % (
                it["task_id"], it["family"], arm, N_SAMPLES, in_len, secs), flush=True)
    gen_elapsed = time.time() - gen_t0

    atomic_write_json(gen_path, {
        "schema": GENERATION_SCHEMA, "run_id": prereg["run_id"], "seed": seed,
        "created_utc": utcnow(), "model": MODEL_ID, "decode": prereg["decode"],
        "generation_seconds": round(gen_elapsed, 1), "samples": generated})
    print("[dept-almost] wrote generation checkpoint %s" % gen_path, flush=True)

    # Free the model before the many subprocess compiles.
    del model
    try:
        torch.cuda.empty_cache()
    except Exception:
        pass

    # ---- scoring: gate.check per sample (original harness + SomaFuzz v0 oracle)
    gate_mod, _warn = load_gate_module(flat_dir)
    gate = gate_mod.load_gate(seed=GATE_SEED, n_random=GATE_N_RANDOM,
                              timeout_s=GATE_TIMEOUT_S, include_gcc15=True)
    verifier = gate_mod._load_original_c99_verifier()
    harness_text = {it["task_id"]: gate._get_harness(it["task_id"], True)[0] for it in items}
    by_key = {(g["task_id"], g["arm"], g["sample_index"]): g for g in generated}
    samples: List[dict] = []
    score_t0 = time.time()
    for i, it in enumerate(items):
        tid = it["task_id"]
        for ai, arm in enumerate(ARMS):
            for k in range(N_SAMPLES):
                g = by_key[(tid, arm, k)]
                raw = g["raw_answer"]
                t0 = time.time()
                # 1) Original harness first (cheap-ish).  2) The SomaFuzz oracle is
                # run only for harness-passing samples: `almost` and `clean` both
                # require harness_ok, so a harness failure needs no oracle verdict.
                try:
                    harness_ok, harness_err = verifier(raw, harness_text[tid])
                    harness_ok = bool(harness_ok)
                    harness_err = "" if harness_ok else str(harness_err)[:300]
                except Exception as exc:
                    harness_ok, harness_err = False, ("verifier error: %r" % (exc,))[:300]
                r: Dict[str, Any] = {}
                if harness_ok:
                    r = gate.check(tid, raw, verify_harness=False)
                    oracle_clean = r.get("oracle_clean") is True
                    oracle_verdict = r.get("oracle_verdict")
                else:
                    oracle_clean = None
                    oracle_verdict = "NOT_RUN_HARNESS_FAIL"
                almost = bool(harness_ok and oracle_clean is False)
                clean = bool(harness_ok and oracle_clean is True)
                outcome = "clean" if clean else ("almost" if almost else "harness_fail")
                orc = r.get("oracle") or {}
                code = extract_candidate_code(gate_mod, raw)
                scr = credible_screen(code, it["name"], it["prompt"], it["harness"])
                samples.append({
                    "task_id": tid, "family": it["family"], "name": it["name"], "arm": arm,
                    "sample_index": k, "generator_seed": g["generator_seed"],
                    "tokens_generated": g["tokens_generated"],
                    "text_sha256": g["text_sha256"],
                    "raw_answer": raw,
                    "extracted_code_sha256": sha256_text(code),
                    "harness_ok": harness_ok,
                    "harness_error": harness_err[:300] if isinstance(harness_err, str) else harness_err,
                    "oracle_verdict": oracle_verdict,
                    "oracle_clean": oracle_clean,
                    "almost": almost, "clean": clean,
                    "harness_fail": not harness_ok,
                    "outcome": outcome,
                    "screen_pass": scr["screen_pass"], "screen_flags": scr["screen_flags"],
                    "guarded_harness_only_literals": scr["guarded_harness_only_literals"],
                    "const_return_count": scr["const_return_count"],
                    "has_loop": scr["has_loop"],
                    "n_cases": r.get("n_cases"),
                    "value_wrong": orc.get("value_wrong"),
                    "value_fail_count": orc.get("value_fail_count"),
                    "value_failure_examples": (orc.get("value_failure_examples") or [])[:3],
                    "sanitizer_hits": (orc.get("sanitizer_hits") or [])[:2],
                    "timeouts": (orc.get("timeouts") or [])[:2],
                    "crashes": (orc.get("crashes") or [])[:2],
                    "gate_verdict": r.get("verdict") if harness_ok else None,
                    "gate_elapsed_s": r.get("elapsed_s"),
                    "score_elapsed_s": round(time.time() - t0, 2),
                })
            print("[dept-almost] score T%d %s: almost=%d clean=%d" % (
                tid, arm,
                sum(1 for s in samples if s["task_id"] == tid and s["arm"] == arm and s["almost"]),
                sum(1 for s in samples if s["task_id"] == tid and s["arm"] == arm and s["clean"])),
                flush=True)
        agg_partial = aggregate(samples, FROZEN_PANEL)
        atomic_write_json(partial_path, {
            "schema": RESULT_SCHEMA + ".partial", "run_id": prereg["run_id"],
            "created_utc": utcnow(), "samples_scored": len(samples),
            "aggregate": agg_partial,
            "scoring_seconds": round(time.time() - score_t0, 1)})
        print("[dept-almost] partial after T%d: %d/%d samples scored" % (
            tid, len(samples), 30 * len(ARMS) * N_SAMPLES), flush=True)

    agg = aggregate(samples, FROZEN_PANEL)
    decision = decide_from_aggregate(agg)
    result = {
        "schema": RESULT_SCHEMA, "version": VERSION, "status": "COMPLETE",
        "created_utc": utcnow(), "run_id": prereg["run_id"], "seed": seed,
        "model": MODEL_ID,
        "preregistration": prereg,
        "preregistration_sha256": sha256_file(prereg_path),
        "generation_seconds": round(gen_elapsed, 1),
        "scoring_seconds": round(time.time() - score_t0, 1),
        "wall_seconds": round(time.time() - t_all, 1),
        "aggregate": agg,
        "gate_decision": decision,
        "samples": samples,
        "notes": [
            "Finite SomaFuzz v0 corpus (seed 20261221, n_random=200): CLEAN is not a proof.",
            "Panel is an already-audited dev panel, not a fresh capability test.",
            "The credible screen is a coarse mechanical proxy for plausibility.",
            "No reroll; this is the single pre-registered pass.",
        ],
    }
    atomic_write_json(out, result)
    try:
        partial_path.unlink()
    except OSError:
        pass
    print("[dept-almost] wrote %s; decision=%s" % (out, decision["decision"]), flush=True)
    print("[dept-almost] %s" % json.dumps(decision), flush=True)
    return 0


# ---------------------------------------------------------------------------
# Dry run
# ---------------------------------------------------------------------------
def run_dry_run(flat_dir: Path, seed: int, out_path: Optional[Path], do_smoke: bool) -> int:
    t0 = time.time()
    prep = preflight(flat_dir, seed, do_smoke=do_smoke)
    prereg = prep["prereg"]
    out = {
        "schema": PREFLIGHT_SCHEMA,
        "version": VERSION,
        "dry_run": True,
        "model_called": False,
        "gpu_used": False,
        "torch_imported": "torch" in sys.modules,
        "created_utc": utcnow(),
        "seed": seed,
        "flat_dir": str(Path(flat_dir).expanduser().resolve()),
        "script_sha256": sha256_file(SCRIPT_PATH),
        "preflight_checks_passed": sum(1 for c in prep["checks"] if c["ok"]),
        "preflight_checks_total": len(prep["checks"]),
        "checks": prep["checks"],
        "gate_warnings": prep["gate_warnings"],
        "reference_smoke": prep["smoke"],
        "gate_coverage_summary": {
            "oracle_covered_tasks": prep["coverage"]["oracle_covered_tasks"],
            "corpus_cases_total_all_63": prep["coverage"]["corpus_cases_total"],
            "corpus_cases_total_panel_30": prereg["gate"]["corpus_total_cases"],
            "families": prep["coverage"]["families"],
        },
        "preregistration_preview": prereg,
        "expected_gpu_artifact_names": [
            out_name for out_name in (
                "department_of_almost_v0_results.json",
                "department_of_almost_v0_results.preregistration.json",
                "department_of_almost_v0_results.generation.json")],
        "elapsed_s": round(time.time() - t0, 1),
        "notes": [
            "CPU dry run only.  No model was loaded or called, no GPU was used.",
            "A different --seed changes the RNG schedule and is not the pre-registered pass.",
            "Pass --yes-run-gpu with --out to perform the single pre-registered pass.",
        ],
    }
    if out_path is not None:
        out_path = Path(out_path).expanduser().resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(out_path, out)
        print("[dept-almost] dry-run preflight wrote %s" % out_path)
    print("[dept-almost] PREFLIGHT %d/%d checks passed; torch_imported=%s; no model called" % (
        out["preflight_checks_passed"], out["preflight_checks_total"], out["torch_imported"]))
    print("[dept-almost] panel=%s" % ",".join(str(t) for t in FROZEN_PANEL))
    print("[dept-almost] panel corpus cases=%d; elapsed=%.1fs" % (
        prereg["gate"]["corpus_total_cases"], out["elapsed_s"]))
    if prep["smoke"]:
        print("[dept-almost] reference smoke: %s" % json.dumps(
            [{"task_id": s["task_id"], "verdict": s["verdict"]} for s in prep["smoke"]]))
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--flat-dir", type=Path, default=None,
                   help="directory with the flat-staged sibling files (default: this script's dir)")
    p.add_argument("--out", type=Path, default=None,
                   help="dry-run: preflight JSON path; --yes-run-gpu: results JSON path")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED,
                   help="experiment RNG seed (default %d; do not change for the registered pass)" % DEFAULT_SEED)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--dry-run", action="store_true",
                   help="CPU-only preflight (default if --yes-run-gpu is absent); never imports torch")
    g.add_argument("--yes-run-gpu", action="store_true",
                   help="REQUIRED for any model call: run the one pre-registered T4 pass")
    p.add_argument("--no-smoke", action="store_true",
                   help="dry run: skip the 3 independent-reference gate smoke checks")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    flat = (args.flat_dir.expanduser().resolve() if args.flat_dir
            else SCRIPT_PATH.parent)
    if args.yes_run_gpu:
        if args.out is None:
            raise SystemExit("--yes-run-gpu requires --out")
        return run_gpu(flat, args.seed, args.out)
    return run_dry_run(flat, args.seed, args.out, do_smoke=not args.no_smoke)


if __name__ == "__main__":
    raise SystemExit(main())

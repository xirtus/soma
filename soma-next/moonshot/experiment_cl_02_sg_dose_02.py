#!/usr/bin/env python3
r"""experiment_cl_02_sg_dose_02.py — CL-02 SG_DOSE_02 (dose-robust transfer adjacency).

Pre-registration / design: docs/soma-journal/CL_02_SG_DOSE_DESIGN.md
Result-schema notes:     docs/soma-journal/CL_02_SG_DOSE_RESULT_SCHEMA.md

Question: do the positive skill-graph edges / cycles survive a dose sweep, or
is the adjacency another alpha artifact?

Pre-registered protocol (docs/soma-journal/COLAB_QUEUE_SKILL_GRAPH_NEXT.md, CL-02):
  * Active set: queue_stack_c99, vec_c99, sparse_csr_c99, dsu_graph_c99.
  * 4 priors x 4 targets x 3 fixed COMMON DoRA alphas {0.35, 0.65, 1.05}
    = 48 dose cells x 10 tasks = 480 task evals.  The 16 directed pairs are
    the full 4x4 grid (it includes the 4 self-pairs; 4x4x3 = 48).  Plus one
    dose-free bare-host baseline over the four target panels (4 x 10 = 40
    extra task evals -> 520 greedy task generations in total).
  * Greedy only.  Same frozen W300 host / W300 eval path / reused panels as
    skill_graph_probe_v0.py.
  * Pre-registered per-edge statistics: dose-average delta and worst-dose
    delta.  A cycle candidate needs BOTH directions to have
    dose-average delta > 0 and never a negative delta at any dose.
  * Candidate pairs of interest: queue_stack<->vec, queue_stack<->dsu_graph.
  * Panels are REUSED (*_UNSEEN_10).  Any positive is exploratory and must
    reproduce on a fresh panel before it can be called a cycle.

Interface (exact):
  python3 soma-next/moonshot/experiment_cl_02_sg_dose_02.py --state-check
  python3 soma-next/moonshot/experiment_cl_02_sg_dose_02.py --dry-run \
      [--out /tmp/cl_02_sg_dose_02_dryrun.json]
  python -u soma-next/moonshot/experiment_cl_02_sg_dose_02.py --yes-run-gpu \
      [--out /tmp/cl_02_sg_dose_02_results.json]

GPU execution is opt-in: without --dry-run / --state-check the script exits
unless --yes-run-gpu is given.  There is no --run alias.  Optional flags:
  --cascade PATH        cascade override (default: repo copy of the v4.7
                        cascade, then /tmp/soma_v47_ternary_44skill.soma_cascade)
  --verifier {w300,current}
                        c99 verifier (default w300 = pre-T1-03 snapshot)
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.machinery
import importlib.util
import json
import math
import os
import random
import shutil
import sys
import tarfile
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

EXPERIMENT = "CL-02_SG_DOSE_02"
SCHEMA = "soma.cl02.sg_dose_02.v1"
HOST_1P5B = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
DEFAULT_OUT = "/tmp/cl_02_sg_dose_02_results.json"
DEFAULT_DRY_RUN_OUT = "/tmp/cl_02_sg_dose_02_dryrun.json"

# Pre-registered active set, in a fixed order (queue order of the ticket).
ACTIVE_SKILLS = (
    "queue_stack_c99",
    "vec_c99",
    "sparse_csr_c99",
    "dsu_graph_c99",
)
ALPHAS = (0.35, 0.65, 1.05)
N_TASKS = 10
MAX_NEW_TOKENS = 220
SEED = 20261218  # probe seed; greedy decoding does not consume RNG
PRE_REGISTERED_CANDIDATE_PAIRS = (
    ("queue_stack_c99", "vec_c99"),
    ("queue_stack_c99", "dsu_graph_c99"),
)

# The v4.7 cascade (the state that produced skill_graph_v0_results.json).
CASCADE_REPO_PATH = HERE / "soma_v47_ternary_44skill.soma_cascade"
CASCADE_TMP_PATH = Path("/tmp/soma_v47_ternary_44skill.soma_cascade")
EXPECTED_CASCADE_SHA256 = "99efe3bce9874a657dc9e8410c1c292ffb3adbbfad3889c701950f52bec88b79"
EXPECTED_CASCADE_BYTES = 5743793
EXPECTED_CASCADE_MEMBERS = {
    "queue_stack_c99": {
        "member": "1p5b_queue_stack_c99.tcart", "loader": "ternary", "bytes": 64237,
        "sha256": "f71ee71c49db428b9a0d55e8b35f9f5925d95222e0af46cf8a4417fd8f70ca39",
    },
    "vec_c99": {
        "member": "1p5b_vec_c99.tcart", "loader": "ternary", "bytes": 65261,
        "sha256": "ef317b9e77ccbd236a1c7e32c03d036a77a854cae53119972774309c920f28c1",
    },
    "sparse_csr_c99": {
        "member": "1p5b_sparse_csr_c99.soma_cart", "loader": "fp16", "bytes": 96688,
        "sha256": "ef4dc03894779324dbb7d87bd0c79065f28b69a6b83a52590574c155ae221b22",
    },
    "dsu_graph_c99": {
        "member": "1p5b_dsu_graph_c99.soma_cart", "loader": "fp16", "bytes": 96688,
        "sha256": "cb75915cefcbc6ee3bd68ffd7ff1a2120b3b73e3e72bcce92391d161ed1d61b6",
    },
}

# The reconstructed v4.12 cascades are checked but NEVER used by default: they
# are not byte-equivalent to the v4.7 state for 3 of the 4 active skills.
V412_RECONSTRUCTED_PATH = (
    REPO_ROOT / ".soma-colab-runtime" / "wave338-recovery"
    / "soma_v412_reconstructed_ternary_44skill.soma_cascade"
)
V412_REPACK_PATH = (
    REPO_ROOT / ".soma-colab-runtime" / "wave338-recovery"
    / "soma_v412_reconstructed_matched_remote_repack.soma_cascade"
)
V412_RECONSTRUCTED_SHA256 = "048ce0ea81baafda3239af165842a7dd6f97ce8fdc049cffe078897a66b632f7"

# W300-time c99 verifier snapshot (same pinned snapshot CL-01 uses) and the
# current engine for an optional sensitivity run.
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
# vec_c99 goes through a different W300 branch: run_vec_c_test compiles with
# gcc/cc (-std=c99 -O2) rather than verify_c99_fenced.  Do NOT reroute it.
VEC_VERIFIER_FILE = HERE / "experiment_wave155_vec_c99_rsi.py"
EXPECTED_VEC_VERIFIER_SHA256 = "60eb6ec2f75c9be4f591053223aeee90ad975f9f88c90340b69d5256da371671"
C99_SNAPSHOT_SKILLS = ("queue_stack_c99", "sparse_csr_c99", "dsu_graph_c99")

W300_VERIFY_ROUTING = {
    "queue_stack_c99": "W295 verify -> verify_c99_fenced (W300-time branch)",
    "sparse_csr_c99": "W295 verify -> verify_c99_fenced (W300-time branch)",
    "dsu_graph_c99": "W295 verify -> verify_c99_fenced (W300-time branch)",
    "vec_c99": (
        "W295 verify -> verify_35 -> verify_34 -> verify_33 -> verify_32 -> ... "
        "-> W157 verify (arm == vec_c99) -> W155 run_vec_c_test (gcc -std=c99 -O2)"
    ),
}

TASK_SOURCES = {
    "queue_stack_c99": (
        HERE / "experiment_wave269_queue_stack_c99_rsi.py", "QS_SYS", "QS_UNSEEN_10",
    ),
    "vec_c99": (
        HERE / "experiment_wave155_vec_c99_rsi.py", "VEC_SYS", "VEC_UNSEEN_10",
    ),
    "sparse_csr_c99": (
        HERE / "experiment_wave289_sparse_csr_c99_rsi.py", "CSR_SYS", "CSR_UNSEEN_10",
    ),
    "dsu_graph_c99": (
        HERE / "experiment_wave275_dsu_graph_c99_rsi.py", "DSU_SYS", "DSU_UNSEEN_10",
    ),
}

VERDICT_PASS = "DOSE_GATE_PASS_ON_REUSED_PANELS__NOT_FRESH_CONFIRMED"
VERDICT_FAIL = "DOSE_GATE_FAIL"


def _now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------------------
# Small pure-stdlib helpers (dry-run / state-check friendly: no torch).
# ---------------------------------------------------------------------------


def _sha256_file(path):
    if path is None:
        return None
    p = Path(path)
    try:
        if not p.is_file():
            return None
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return None


def _write_json(path, obj) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    tmp.replace(p)


def _task_panel_lengths_from_source():
    """Task-list lengths via AST only (no torch import; state-check safe)."""
    out = {}
    for skill, (src, _sys_name, list_name) in TASK_SOURCES.items():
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
            out[skill] = found
        except Exception as exc:  # diagnostic only
            out[skill] = f"error: {exc}"
    return out


def _scan_cascade(path):
    """Describe a .soma_cascade: file digest + the 4 active-skill member digests."""
    p = Path(path)
    out = {
        "path": str(p),
        "present": p.is_file(),
        "bytes": None,
        "sha256": None,
        "members": {},
        "error": None,
    }
    if not out["present"]:
        return out
    out["bytes"] = p.stat().st_size
    out["sha256"] = _sha256_file(p)
    try:
        with tarfile.open(p, "r:gz") as tf:
            names = set(tf.getnames())
            for skill in ACTIVE_SKILLS:
                # probe order: .soma_cart (fp16) first, then .tcart (ternary)
                for member, loader in (
                    (f"1p5b_{skill}.soma_cart", "fp16"),
                    (f"1p5b_{skill}.tcart", "ternary"),
                ):
                    if member in names:
                        info = tf.getmember(member)
                        fh = tf.extractfile(member)
                        digest = hashlib.sha256(fh.read()).hexdigest() if fh is not None else None
                        out["members"][skill] = {
                            "member": member,
                            "loader": loader,
                            "bytes": info.size,
                            "sha256": digest,
                        }
                        break
    except Exception as exc:  # diagnostic only
        out["error"] = repr(exc)
    return out


def _members_match_pinned(scan):
    ok = True
    for skill, exp in EXPECTED_CASCADE_MEMBERS.items():
        got = scan.get("members", {}).get(skill)
        if not got:
            ok = False
            continue
        if got.get("member") != exp["member"] or got.get("bytes") != exp["bytes"]:
            ok = False
        if got.get("sha256") != exp["sha256"]:
            ok = False
    return ok


def _host_cache_info():
    slug = "models--" + HOST_1P5B.replace("/", "--")
    roots = []
    for env_name in ("HF_HOME", "HUGGINGFACE_HUB_CACHE", "TRANSFORMERS_CACHE"):
        v = os.environ.get(env_name)
        if v:
            p = Path(v)
            if env_name == "HF_HOME":
                p = p / "hub"
            if p not in roots:
                roots.append(p)
    default = Path.home() / ".cache" / "huggingface" / "hub"
    if default not in roots:
        roots.append(default)
    return {
        "host_model_local_cache_found": any((r / slug).exists() for r in roots),
        "host_model_cache_candidates": [str(r / slug) for r in roots],
    }


def select_default_cascade():
    """Return (path_or_None, source_label) for the pre-registered v4.7 state."""
    env = os.environ.get("CL02_CASCADE")
    if env:
        return str(Path(env)), "env:CL02_CASCADE"
    for label, p in (
        ("v47_repo_copy", CASCADE_REPO_PATH),
        ("v47_tmp_copy", CASCADE_TMP_PATH),
    ):
        if Path(p).is_file():
            return str(p), label
    return None, "missing"


def preflight_state() -> dict:
    """Availability / integrity report (stdlib only; safe on a CPU laptop)."""
    cache = _host_cache_info()
    verifier_files = {}
    for mode, path in VERIFIER_FILES.items():
        sha = _sha256_file(path)
        verifier_files[mode] = {
            "path": str(path),
            "present": path.is_file(),
            "sha256": sha,
            "expected_sha256": EXPECTED_VERIFIER_SHA256[mode],
            "matches_expected": sha == EXPECTED_VERIFIER_SHA256[mode],
        }
    vec_sha = _sha256_file(VEC_VERIFIER_FILE)
    task_sources = {}
    for skill, (path, sys_name, list_name) in TASK_SOURCES.items():
        task_sources[skill] = {
            "path": str(path),
            "present": path.is_file(),
            "sha256": _sha256_file(path),
            "system_prompt_name": sys_name,
            "task_list_name": list_name,
        }

    v47 = _scan_cascade(CASCADE_REPO_PATH)
    v47_tmp = _scan_cascade(CASCADE_TMP_PATH)
    v412 = _scan_cascade(V412_RECONSTRUCTED_PATH)
    v412_repack = _scan_cascade(V412_REPACK_PATH)

    same_v47_v412 = {}
    for skill in ACTIVE_SKILLS:
        a = v47.get("members", {}).get(skill, {}).get("sha256")
        b = v412.get("members", {}).get(skill, {}).get("sha256")
        same_v47_v412[skill] = bool(a is not None and a == b)

    default_sel, default_src = select_default_cascade()

    w300_path = HERE / "wave300_super_32_results.json"
    w300ctx = {"path": str(w300_path), "present": w300_path.is_file()}
    if w300_path.is_file():
        try:
            d = json.loads(w300_path.read_text())
            w300ctx["per_arm_active4"] = {
                s: d.get("per_arm", {}).get(s) for s in ACTIVE_SKILLS
            }
            w300ctx["best_dora_alpha"] = d.get("best_dora_alpha")
            w300ctx["total_greedy_320"] = d.get("total_greedy_320")
            w300ctx["total_bo4_320"] = d.get("total_bo4_320")
            w300ctx["note"] = (
                "Context only: these are W300 32-skill MERGED super-cartridge scores "
                "at one alpha, not the CL-02 bare-host baseline nor a CL-02 state."
            )
        except Exception as exc:
            w300ctx["error"] = repr(exc)

    return {
        "experiment": EXPERIMENT,
        "created_utc": _now_utc(),
        "python": sys.version.split()[0],
        "torch_installed_in_this_python": importlib.util.find_spec("torch") is not None,
        "transformers_installed_in_this_python": (
            importlib.util.find_spec("transformers") is not None
        ),
        "vec_verifier_c_compiler": shutil.which("gcc") or shutil.which("cc"),
        "host_model_id": HOST_1P5B,
        **cache,
        "verifiers": {
            "c99_w300_snapshot": verifier_files["w300"],
            "c99_current_engine": verifier_files["current"],
            "vec_run_vec_c_test_file": {
                "path": str(VEC_VERIFIER_FILE),
                "present": VEC_VERIFIER_FILE.is_file(),
                "sha256": vec_sha,
                "expected_sha256": EXPECTED_VEC_VERIFIER_SHA256,
                "matches_expected": vec_sha == EXPECTED_VEC_VERIFIER_SHA256,
            },
            "w300_verify_routing": dict(W300_VERIFY_ROUTING),
        },
        "task_sources": task_sources,
        "task_panel_lengths": _task_panel_lengths_from_source(),
        "cascade": {
            "v47_repo_copy": v47,
            "v47_tmp_copy": v47_tmp,
            "v412_reconstructed": v412,
            "v412_matched_repack": v412_repack,
            "v47_pinned_sha256": EXPECTED_CASCADE_SHA256,
            "v47_pinned_bytes": EXPECTED_CASCADE_BYTES,
            "v47_repo_copy_matches_pinned": (
                v47.get("sha256") == EXPECTED_CASCADE_SHA256
                and v47.get("bytes") == EXPECTED_CASCADE_BYTES
            ),
            "v47_members_match_pinned": _members_match_pinned(v47),
            "v47_vs_v412_member_sha256_equal": same_v47_v412,
            "v412_reconstructed_pinned_sha256": V412_RECONSTRUCTED_SHA256,
            "default_selected_path": default_sel,
            "default_selected_source": default_src,
            "assumptions": [
                "The repo copy of soma_v47_ternary_44skill.soma_cascade is the v4.7 "
                "base cascade (sha256 pinned above) from which the original skill-graph "
                "probe loaded its 4 cartridges; the historical /tmp copy is not "
                "available locally.",
                "The reconstructed v4.12 cascade is present but NOT state-equivalent "
                "for this 4-skill set: dsu_graph_c99 is the 14B teacher .soma_cart and "
                "the queue_stack/vec .tcart members differ from v4.7 (re-encoding). "
                "It is never used by default.",
                "There is no portable 4-skill merged 'super-cartridge' base state for "
                "this active set (Wave 297's 4-skill merge used pid_ctrl/dsp_filter/"
                "queue_stack/sparse_csr; W300's 32-skill super-cartridge was scored in "
                "memory). CL-02 mounts exactly one prior skill at a time on the bare "
                "W300/Q4_1/O(1)-KV host.",
                "Host weights are not in the local HF cache; the GPU run downloads "
                "Qwen/Qwen2.5-Coder-1.5B-Instruct unpinned exactly as W300/probe did "
                "and records the commit hashes.",
            ],
        },
        "w300_supercart_context": w300ctx,
        "existing_result_files": {
            "skill_graph_v0_results.json": {
                "path": str(HERE / "skill_graph_v0_results.json"),
                "sha256": _sha256_file(HERE / "skill_graph_v0_results.json"),
            },
            "skill_graph_v0_uniform065_results.json": {
                "path": str(HERE / "skill_graph_v0_uniform065_results.json"),
                "sha256": _sha256_file(HERE / "skill_graph_v0_uniform065_results.json"),
            },
        },
    }


# ---------------------------------------------------------------------------
# Pre-registered summaries (pure Python; exercised by --dry-run).
# ---------------------------------------------------------------------------


def _alpha_key(a) -> float:
    return round(float(a), 6)


def _as_bool_list(x, n):
    if not isinstance(x, (list, tuple)) or len(x) != n:
        raise ValueError(f"expected {n} booleans, got {x!r}")
    return [bool(v) for v in x]


def summarize_cells(records, baseline) -> dict:
    """Compute every pre-registered statistic from per-cell greedy results.

    records: list of dicts with prior, target, alpha, greedy[10], greedy_total.
    baseline: {skill: {"greedy": [10 bools], "greedy_total": int}}.
    """
    skills = list(ACTIVE_SKILLS)
    alphas = list(ALPHAS)
    n_tasks = N_TASKS

    base_index = {}
    base_out = {}
    for s in skills:
        if s not in baseline:
            raise ValueError(f"missing baseline for {s}")
        b = baseline[s]
        g = _as_bool_list(b.get("greedy"), n_tasks)
        if int(b.get("greedy_total", sum(g))) != int(sum(g)):
            raise ValueError(f"baseline greedy_total inconsistent for {s}")
        base_index[s] = g
        base_out[s] = {"greedy": g, "greedy_total": int(sum(g))}

    expected_cells = len(skills) * len(skills) * len(alphas)
    if len(records) != expected_cells:
        raise ValueError(f"expected {expected_cells} dose cells, got {len(records)}")

    index = {}
    for r in records:
        p, t = r["prior"], r["target"]
        if p not in skills or t not in skills:
            raise ValueError(f"unexpected skill in record: {p!r} -> {t!r}")
        a = _alpha_key(r["alpha"])
        key = (p, t, a)
        if key in index:
            raise ValueError(f"duplicate dose cell {key}")
        g = _as_bool_list(r["greedy"], n_tasks)
        tot = int(sum(g))
        if "greedy_total" in r and int(r["greedy_total"]) != tot:
            raise ValueError(f"greedy_total inconsistent for {key}")
        index[key] = (g, tot)

    missing = []
    for p in skills:
        for t in skills:
            for a in alphas:
                if (p, t, _alpha_key(a)) not in index:
                    missing.append((p, t, a))
    if missing:
        raise ValueError(f"missing dose cells: {missing[:5]}")

    edge_rows = []
    for p in skills:
        for t in skills:
            base = base_index[t]
            btot = int(sum(base))
            by_alpha = []
            for a in alphas:
                g, tot = index[(p, t, _alpha_key(a))]
                gains = [i for i in range(n_tasks) if g[i] and not base[i]]
                losses = [i for i in range(n_tasks) if base[i] and not g[i]]
                delta = int(tot - btot)
                if delta != len(gains) - len(losses):
                    raise ValueError(f"gains/losses mismatch for {(p, t, a)}")
                by_alpha.append({
                    "alpha": float(a),
                    "total": int(tot),
                    "baseline_total": int(btot),
                    "delta": int(delta),
                    "gains": int(len(gains)),
                    "losses": int(len(losses)),
                    "gain_task_indices": gains,
                    "loss_task_indices": losses,
                })
            deltas = [int(x["delta"]) for x in by_alpha]
            avg = sum(deltas) / len(deltas)
            worst = min(deltas)
            worst_alphas = [float(a) for a, d in zip(alphas, deltas) if d == worst]
            defeat_alphas = [float(a) for a, d in zip(alphas, deltas) if d < 0]
            all_nonneg = all(d >= 0 for d in deltas)
            avg_positive = sum(deltas) > 0
            edge_rows.append({
                "prior": p,
                "target": t,
                "is_self": bool(p == t),
                "by_alpha": by_alpha,
                "dose_deltas": deltas,
                "dose_average_delta": float(avg),
                "worst_dose_delta": int(worst),
                "worst_dose_alphas": worst_alphas,
                "defeat_alphas": defeat_alphas,
                "all_doses_nonnegative": bool(all_nonneg),
                "dose_average_positive": bool(avg_positive),
                "direction_passes_dose_gate": bool(avg_positive and all_nonneg),
            })

    edge_by = {(e["prior"], e["target"]): e for e in edge_rows}
    pre_reg = {frozenset(p) for p in PRE_REGISTERED_CANDIDATE_PAIRS}
    pair_rows = []
    for i in range(len(skills)):
        for j in range(i + 1, len(skills)):
            a, b = skills[i], skills[j]
            ab, ba = edge_by[(a, b)], edge_by[(b, a)]

            def _dir(e):
                return {
                    "prior": e["prior"],
                    "target": e["target"],
                    "dose_deltas": list(e["dose_deltas"]),
                    "dose_average_delta": e["dose_average_delta"],
                    "worst_dose_delta": e["worst_dose_delta"],
                    "worst_dose_alphas": list(e["worst_dose_alphas"]),
                    "defeat_alphas": list(e["defeat_alphas"]),
                    "dose_average_positive": e["dose_average_positive"],
                    "all_doses_nonnegative": e["all_doses_nonnegative"],
                    "direction_passes_dose_gate": e["direction_passes_dose_gate"],
                }

            gate = {
                "rule": (
                    "BOTH directions: dose-average delta > 0 AND delta >= 0 at "
                    "every dose (never negative at any dose)"
                ),
                "a_to_b_dose_average_positive": ab["dose_average_positive"],
                "a_to_b_nonnegative_at_all_doses": ab["all_doses_nonnegative"],
                "b_to_a_dose_average_positive": ba["dose_average_positive"],
                "b_to_a_nonnegative_at_all_doses": ba["all_doses_nonnegative"],
                "passes_dose_gate": bool(
                    ab["direction_passes_dose_gate"] and ba["direction_passes_dose_gate"]
                ),
            }
            pair_rows.append({
                "pair": [a, b],
                "pre_registered_candidate": bool(frozenset((a, b)) in pre_reg),
                "a_to_b": _dir(ab),
                "b_to_a": _dir(ba),
                "gate": gate,
                "verdict": VERDICT_PASS if gate["passes_dose_gate"] else VERDICT_FAIL,
                "fresh_panel_confirmed": False,
                "note": (
                    "All panels are REUSED *_UNSEEN_10 panels. A gate pass is an "
                    "exploratory candidate only; fresh-panel replication is required "
                    "before calling it a cycle."
                ),
            })

    pair_by = {frozenset(r["pair"]): r for r in pair_rows}
    pre_registered = []
    for pair in PRE_REGISTERED_CANDIDATE_PAIRS:
        row = pair_by[frozenset(pair)]
        pre_registered.append({
            "pair": list(pair),
            "passes_dose_gate": row["gate"]["passes_dose_gate"],
            "verdict": row["verdict"],
            "direction_a_to_b": {
                "dose_deltas": row["a_to_b"]["dose_deltas"],
                "dose_average_delta": row["a_to_b"]["dose_average_delta"],
                "worst_dose_delta": row["a_to_b"]["worst_dose_delta"],
                "defeat_alphas": row["a_to_b"]["defeat_alphas"],
            },
            "direction_b_to_a": {
                "dose_deltas": row["b_to_a"]["dose_deltas"],
                "dose_average_delta": row["b_to_a"]["dose_average_delta"],
                "worst_dose_delta": row["b_to_a"]["worst_dose_delta"],
                "defeat_alphas": row["b_to_a"]["defeat_alphas"],
            },
            "fresh_panel_confirmed": False,
        })

    passing = [r["pair"] for r in pair_rows if r["gate"]["passes_dose_gate"]]
    pre_passing = [p["pair"] for p in pre_registered if p["passes_dose_gate"]]
    overall = {
        "n_unordered_pairs": len(pair_rows),
        "n_pre_registered_candidate_pairs": len(PRE_REGISTERED_CANDIDATE_PAIRS),
        "n_dose_cells": len(records),
        "n_dose_task_evals": len(records) * n_tasks,
        "n_baseline_task_evals": len(skills) * n_tasks,
        "pairs_passing_dose_gate": passing,
        "pre_registered_candidates_passing_dose_gate": pre_passing,
        "fresh_panel_replication_performed": False,
        "cycle_claimed": False,
        "note": (
            "Dose-gate pass is NOT a cycle claim: all panels are reused and a fresh-panel "
            "replication is required before calling any pair a cycle."
        ),
    }

    return {
        "alphas": alphas,
        "active_skills": skills,
        "tasks_per_cell": n_tasks,
        "baseline": base_out,
        "edges": edge_rows,
        "pairs": pair_rows,
        "pre_registered_candidates": pre_registered,
        "overall": overall,
    }


# ---------------------------------------------------------------------------
# Verifier loading (only called on the GPU path; imports torch-dependent code).
# ---------------------------------------------------------------------------


def load_verifiers(mode: str):
    """Return ({skill: verify_fn}, info).  Mirrors W300 verify_44 routing."""
    path = VERIFIER_FILES[mode]
    if not path.is_file():
        raise SystemExit(
            f"c99 verifier file missing: {path}. The default --verifier w300 needs "
            "soma_v2_engine.py.pre_t1_03; use --verifier current only for a separate "
            "sensitivity run."
        )
    if mode == "w300":
        modname = "_cl02_soma_v2_engine_w300_snapshot"
        loader = importlib.machinery.SourceFileLoader(modname, str(path))
        spec = importlib.util.spec_from_loader(modname, loader)
        if spec is None or spec.loader is None:
            raise SystemExit(f"cannot load verifier snapshot: {path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[modname] = module
        loader.exec_module(module)
    else:
        import soma_v2_engine as module  # noqa: E402

    c99_fn = getattr(module, "verify_c99_fenced")

    # W300 route for vec_c99 ends in run_vec_c_test (gcc -std=c99 -O2).
    import experiment_wave155_vec_c99_rsi as vec_mod  # noqa: E402

    vec_fn = getattr(vec_mod, "run_vec_c_test")

    funcs = {s: (vec_fn if s == "vec_c99" else c99_fn) for s in ACTIVE_SKILLS}
    c99_sha = _sha256_file(path)
    vec_sha = _sha256_file(VEC_VERIFIER_FILE)
    info = {
        "mode": mode,
        "label": VERIFIER_LABEL[mode],
        "w300_verify_routing": dict(W300_VERIFY_ROUTING),
        "per_skill": {
            s: ("run_vec_c_test" if s == "vec_c99" else "verify_c99_fenced")
            for s in ACTIVE_SKILLS
        },
        "c99_verifier": {
            "function": "verify_c99_fenced",
            "path": str(path),
            "label": VERIFIER_LABEL[mode],
            "sha256": c99_sha,
            "expected_sha256": EXPECTED_VERIFIER_SHA256[mode],
            "matches_expected": c99_sha == EXPECTED_VERIFIER_SHA256[mode],
        },
        "vec_verifier": {
            "function": "run_vec_c_test",
            "path": str(VEC_VERIFIER_FILE),
            "sha256": vec_sha,
            "expected_sha256": EXPECTED_VEC_VERIFIER_SHA256,
            "matches_expected": vec_sha == EXPECTED_VEC_VERIFIER_SHA256,
            "compiler": shutil.which("gcc") or shutil.which("cc"),
            "command": "gcc/cc -std=c99 -O2 (compile timeout 8s; run timeout 4s)",
        },
        "notes": [
            "W300 eval_arm_tasks calls verify_44(arm, raw, target); for queue_stack/"
            "sparse_csr/dsu_graph the W295 branch is verify_c99_fenced, for vec_c99 "
            "the verify_* alias chain ends at W157 verify -> W155 run_vec_c_test.",
            "Primary c99 scoring uses the W300-time pre-T1-03 snapshot, matching "
            "CL-01's choice, so W300-time behaviour is not silently confounded with "
            "later verifier hardening.",
        ],
    }
    return funcs, info


# ---------------------------------------------------------------------------
# W300 eval path (greedy only), host construction, cartridge loading.
# ---------------------------------------------------------------------------


def reset_weights(host, base_weights) -> None:
    for k, w in base_weights.items():
        getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.copy_(w)


def _fmt_prompt(tok, system: str, user: str) -> str:
    return tok.apply_chat_template(
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        tokenize=False,
        add_generation_prompt=True,
    )


def _eval_greedy_panel(torch, model, tok, device, sys_p, items, max_t, verifier):
    """W300 eval_arm_tasks greedy stage, returning per-task booleans."""
    prompts = [_fmt_prompt(tok, sys_p, it[0]) for it in items]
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
        ok, _msg = verifier(
            tok.decode(out_g[i][in_len:], skip_special_tokens=True), targets[i]
        )
        greedy.append(bool(ok))
    tok.padding_side = old_side
    return greedy


def _load_task_panels():
    from experiment_wave269_queue_stack_c99_rsi import QS_SYS, QS_UNSEEN_10
    from experiment_wave155_vec_c99_rsi import VEC_SYS, VEC_UNSEEN_10
    from experiment_wave289_sparse_csr_c99_rsi import CSR_SYS, CSR_UNSEEN_10
    from experiment_wave275_dsu_graph_c99_rsi import DSU_SYS, DSU_UNSEEN_10

    return {
        "queue_stack_c99": (QS_SYS, QS_UNSEEN_10),
        "vec_c99": (VEC_SYS, VEC_UNSEEN_10),
        "sparse_csr_c99": (CSR_SYS, CSR_UNSEEN_10),
        "dsu_graph_c99": (DSU_SYS, DSU_UNSEEN_10),
    }


def unpack_ternary_bytes(raw: bytes, device):
    """Copy of skill_graph_probe_v0.unpack_ternary_bytes (probe payload format)."""
    import io
    import numpy as np
    import torch

    payload = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=False)
    out = {}
    for k_str, items_ab in payload.items():
        li_s, pname = k_str.split(":")
        ab = []
        for shape, sc, packed in items_ab:
            arr = np.frombuffer(packed, dtype=np.uint8)
            q = np.stack(
                [arr & 3, (arr >> 2) & 3, (arr >> 4) & 3, (arr >> 6) & 3], axis=-1
            ).reshape(-1)
            numel = 1
            for d in shape:
                numel *= d
            q = q[:numel]
            vals = np.where(
                q == 2, 1.0, np.where(q == 1, -1.0, 0.0)
            ).astype(np.float32) * float(sc)
            ab.append(
                torch.from_numpy(vals.reshape(shape)).to(
                    device=device, dtype=torch.float32
                )
            )
        out[(int(li_s), pname)] = (ab[0], ab[1])
    return out


def _load_cart_from_cascade(skill: str, device, cascade_path, tmpdir):
    """Same dispatch order as skill_graph_probe_v0.resolve_cart (fp16 then tern)."""
    from experiment_p11_1_cross_domain_polymath_fusion import load_soma_cart

    with tarfile.open(cascade_path, "r:gz") as tf:
        for member, loader in (
            (f"1p5b_{skill}.soma_cart", "fp16"),
            (f"1p5b_{skill}.tcart", "ternary"),
        ):
            try:
                fh = tf.extractfile(member)
            except KeyError:
                continue
            if fh is None:
                continue
            raw = fh.read()
            if loader == "fp16":
                tmp = Path(tmpdir) / f"cl02_{skill}.soma_cart"
                tmp.write_bytes(raw)
                return load_soma_cart(str(tmp), device)[0]
            return unpack_ternary_bytes(raw, device=device)
    raise FileNotFoundError(f"No 1.5B v4.7 cartridge member for {skill} in {cascade_path}")


def _print_edge_summary(summary) -> None:
    for e in summary["edges"]:
        doses = ", ".join(
            f"{_alpha_label(x['alpha'])}:{x['delta']:+d}" for x in e["by_alpha"]
        )
        print(
            f"[CL02] edge {e['prior']} -> {e['target']}"
            f"{' (self)' if e['is_self'] else ''}: dose_delta[{doses}] "
            f"| dose_avg={e['dose_average_delta']:+.3f} "
            f"worst={e['worst_dose_delta']:+d}@{e['worst_dose_alphas']} "
            f"defeats={e['defeat_alphas']}",
            flush=True,
        )
    for p in summary["pairs"]:
        print(
            f"[CL02] PAIR {p['pair'][0]} <-> {p['pair'][1]} "
            f"pre_registered={p['pre_registered_candidate']} "
            f"passes_dose_gate={p['gate']['passes_dose_gate']} "
            f"a->b(avg={p['a_to_b']['dose_average_delta']:+.3f},"
            f"worst={p['a_to_b']['worst_dose_delta']:+d},"
            f"defeats={p['a_to_b']['defeat_alphas']}) "
            f"b->a(avg={p['b_to_a']['dose_average_delta']:+.3f},"
            f"worst={p['b_to_a']['worst_dose_delta']:+d},"
            f"defeats={p['b_to_a']['defeat_alphas']}) -> {p['verdict']}",
            flush=True,
        )


def _alpha_label(a) -> str:
    return f"{float(a):.2f}"


# ---------------------------------------------------------------------------
# Actual GPU run.
# ---------------------------------------------------------------------------


def run_gpu(args, out_path) -> None:
    t0 = time.time()
    preflight = preflight_state()
    print("=" * 94, flush=True)
    print(
        "[CL02] SG_DOSE_02 — 4 skills x 4 targets x 3 common alphas (48 cells, 480 evals)",
        flush=True,
    )
    print(f"[CL02] host={HOST_1P5B}  verifier_mode={args.verifier}  out={out_path}", flush=True)
    print(
        f"[CL02] active={list(ACTIVE_SKILLS)} alphas={list(ALPHAS)} "
        f"tasks/cell={N_TASKS} seed={SEED} greedy only",
        flush=True,
    )
    print("=" * 94, flush=True)

    if args.cascade:
        cascade_path = Path(args.cascade)
        cascade_source = "explicit --cascade"
    else:
        sel, src = select_default_cascade()
        cascade_path = Path(sel) if sel else CASCADE_REPO_PATH
        cascade_source = src
    if not cascade_path.is_file():
        raise SystemExit(
            f"[CL02] cascade not found: {cascade_path}. Pass --cascade PATH "
            "(or put the v4.7 cascade at /tmp/soma_v47_ternary_44skill.soma_cascade)."
        )
    cascade_scan = _scan_cascade(cascade_path)
    if len(cascade_scan.get("members", {})) != len(ACTIVE_SKILLS):
        raise SystemExit(
            f"[CL02] cascade {cascade_path} lacks one or more active-skill members: "
            f"{sorted(ACTIVE_SKILLS)}"
        )
    pinned = cascade_scan.get("sha256") == EXPECTED_CASCADE_SHA256
    print(
        f"[CL02] cascade={cascade_path} source={cascade_source} "
        f"bytes={cascade_scan.get('bytes')} sha256={cascade_scan.get('sha256')} "
        f"pinned_v47={pinned}",
        flush=True,
    )
    if not pinned:
        print(
            "[CL02] WARNING: cascade is NOT the pinned v4.7 state (99efe3bc...). "
            "Results are a sensitivity run, not the primary CL-02 state.",
            flush=True,
        )

    import torch  # noqa: E402
    import transformers  # noqa: E402
    from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402
    from experiment_p7_1_rustc_cartridge_export import (  # noqa: E402
        O1MaskWrapper,
        quantize_spine_asym_4bit_inplace,
    )
    from soma_v2_engine import apply_dora_weights, compute_row_norms  # noqa: E402
    from experiment_mb079_r002_svd_guarded_10node_hive import (  # noqa: E402
        apply_svd_guarded_hive,
    )

    if not torch.cuda.is_available():
        raise SystemExit("[CL02] CUDA is not available; use --dry-run on CPU.")
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    gpu_name = torch.cuda.get_device_name(0)
    print(
        f"[CL02] GPU={gpu_name} dtype={dtype} torch={torch.__version__} "
        f"transformers={transformers.__version__} cuda={torch.version.cuda}",
        flush=True,
    )
    if not (shutil.which("gcc") or shutil.which("cc")):
        print(
            "[CL02] WARNING: no gcc/cc on PATH; vec_c99 verification (run_vec_c_test) "
            "will fail for all vec cells.",
            flush=True,
        )

    verifiers, vinfo = load_verifiers(args.verifier)
    print(
        f"[CL02] verifier mode={args.verifier} c99_snapshot_sha256="
        f"{vinfo['c99_verifier']['sha256']} matches_expected="
        f"{vinfo['c99_verifier']['matches_expected']} | vec run_vec_c_test sha256="
        f"{vinfo['vec_verifier']['sha256']} matches_expected="
        f"{vinfo['vec_verifier']['matches_expected']}",
        flush=True,
    )

    tok = AutoTokenizer.from_pretrained(HOST_1P5B)
    host = AutoModelForCausalLM.from_pretrained(
        HOST_1P5B, dtype=dtype, low_cpu_mem_usage=True, device_map={"": 0}
    )
    host.eval()
    for p in host.parameters():
        p.requires_grad_(False)
    n_params = sum(p.numel() for p in host.parameters())
    n_q4 = quantize_spine_asym_4bit_inplace(host, 64)
    n_layers = len(host.model.layers)
    full_layers = sorted({0, 4, 8, 12, 16, 20, 24, n_layers - 1})
    for i in range(n_layers):
        host.model.layers[i] = O1MaskWrapper(
            host.model.layers[i], sink=4, win=128, enabled=(i not in full_layers)
        )
    o1_layers = [i for i in range(n_layers) if i not in full_layers]
    host_commit = getattr(getattr(host, "config", None), "_commit_hash", None)
    tok_commit = getattr(tok, "init_kwargs", {}).get("_commit_hash")
    print(
        f"[CL02] host ready: {n_params/1e9:.3f}B params, Q4_1 group=64 on {n_q4} matrices, "
        f"O1-KV sink=4 win=128 on {len(o1_layers)}/{n_layers} layers, full={full_layers} "
        f"({time.time()-t0:.1f}s)",
        flush=True,
    )

    tasks = _load_task_panels()
    for s in ACTIVE_SKILLS:
        if len(tasks[s][1]) != N_TASKS:
            raise RuntimeError(f"{s}: expected {N_TASKS} tasks, got {len(tasks[s][1])}")
    print(
        "[CL02] panel lengths: "
        + " ".join(f"{s}={len(tasks[s][1])}" for s in ACTIVE_SKILLS),
        flush=True,
    )

    with tempfile.TemporaryDirectory(prefix="cl02_carts_") as td:
        carts = {
            s: _load_cart_from_cascade(s, device, cascade_path, td) for s in ACTIVE_SKILLS
        }
    keys = sorted(carts[ACTIVE_SKILLS[0]].keys())
    mismatch = {s: len(set(carts[s].keys()) ^ set(keys)) for s in ACTIVE_SKILLS}
    print(f"[CL02] cart keys={len(keys)} key_mismatches={mismatch}", flush=True)
    if any(mismatch.values()):
        raise RuntimeError("cartridge key mismatch across active skills")

    base_weights = {
        k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone()
        for k in keys
    }
    row_norms = compute_row_norms(base_weights)

    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    baseline = {}
    for target in ACTIVE_SKILLS:
        sys_p, items = tasks[target]
        bt0 = time.time()
        g = _eval_greedy_panel(
            torch, host, tok, device, sys_p, items, MAX_NEW_TOKENS, verifiers[target]
        )
        baseline[target] = {
            "greedy": [bool(x) for x in g],
            "greedy_total": int(sum(g)),
            "elapsed_s": round(time.time() - bt0, 2),
        }
        print(
            f"[CL02] baseline target={target} greedy={int(sum(g))}/{N_TASKS} "
            f"({time.time()-t0:.1f}s)",
            flush=True,
        )

    records = []
    cell_index = 0
    for prior in ACTIVE_SKILLS:
        for alpha in ALPHAS:
            reset_weights(host, base_weights)
            apply_svd_guarded_hive(host, base_weights, [carts[prior]], orthogonal=True)
            orth = {
                k: getattr(host.model.layers[k[0]].layer.self_attn, k[1]).weight.detach().clone()
                - base_weights[k]
                for k in keys
            }
            apply_dora_weights(host, base_weights, row_norms, orth, alpha=float(alpha))
            torch.manual_seed(SEED)
            for target in ACTIVE_SKILLS:
                cell_index += 1
                sys_p, items = tasks[target]
                ct0 = time.time()
                g = _eval_greedy_panel(
                    torch, host, tok, device, sys_p, items, MAX_NEW_TOKENS, verifiers[target]
                )
                tot = int(sum(g))
                btot = baseline[target]["greedy_total"]
                delta = int(tot - btot)
                base_g = baseline[target]["greedy"]
                gains = [i for i in range(N_TASKS) if g[i] and not base_g[i]]
                losses = [i for i in range(N_TASKS) if base_g[i] and not g[i]]
                rec = {
                    "prior": prior,
                    "target": target,
                    "alpha": float(alpha),
                    "seed": SEED,
                    "greedy": [bool(x) for x in g],
                    "greedy_total": tot,
                    "baseline_total": btot,
                    "delta": delta,
                    "gains": gains,
                    "losses": losses,
                    "elapsed_s": round(time.time() - ct0, 2),
                }
                records.append(rec)
                print(
                    f"[CL02] cell {cell_index:02d}/48 prior={prior} alpha={alpha:.2f} "
                    f"target={target} greedy={tot}/10 baseline={btot}/10 "
                    f"delta={delta:+d} elapsed={time.time()-t0:.1f}s",
                    flush=True,
                )
    reset_weights(host, base_weights)

    summary = summarize_cells(records, baseline)
    print("=" * 94, flush=True)
    _print_edge_summary(summary)
    ov = summary["overall"]
    print(
        f"[CL02] OVERALL pairs_passing_dose_gate={ov['pairs_passing_dose_gate']} "
        f"pre_registered_passing={ov['pre_registered_candidates_passing_dose_gate']} "
        f"fresh_panel_replication_performed={ov['fresh_panel_replication_performed']} "
        f"cycle_claimed={ov['cycle_claimed']}",
        flush=True,
    )
    print("=" * 94, flush=True)

    out = {
        "experiment": EXPERIMENT,
        "schema": SCHEMA,
        "dry_run": False,
        "status": "completed",
        "created_utc": _now_utc(),
        "design_doc": "docs/soma-journal/CL_02_SG_DOSE_DESIGN.md",
        "result_schema_doc": "docs/soma-journal/CL_02_SG_DOSE_RESULT_SCHEMA.md",
        "queue_ticket": "docs/soma-journal/COLAB_QUEUE_SKILL_GRAPH_NEXT.md CL-02",
        "host": HOST_1P5B,
        "host_revision": {
            "model_commit_hash": host_commit,
            "tokenizer_commit_hash": tok_commit,
            "note": "W300/probe called from_pretrained without a pinned revision.",
        },
        "seed": SEED,
        "device": {
            "name": gpu_name,
            "capability": list(torch.cuda.get_device_capability(0)),
            "dtype": str(dtype),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "cuda": torch.version.cuda,
            "peak_gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 3),
        },
        "protocol": {
            "active_skills": list(ACTIVE_SKILLS),
            "alphas": list(ALPHAS),
            "tasks_per_cell": N_TASKS,
            "n_dose_cells": 48,
            "n_dose_task_evals": 480,
            "n_baseline_cells": 4,
            "n_baseline_task_evals": 40,
            "total_task_evals": 520,
            "self_pairs_included": True,
            "self_pair_note": (
                "The 16 directed pairs are the full 4x4 grid (4x4x3=48); the 4 "
                "diagonal self-cells are a diagnostic positive control and are not "
                "cycle candidates."
            ),
            "dose_definition": (
                "common DoRA alpha applied via apply_dora_weights after "
                "apply_svd_guarded_hive(host, base_weights, [cart], orthogonal=True) "
                "from the bare host weight state"
            ),
            "delta_definition": (
                "greedy_total(prior, target, alpha) - greedy_total(bare host, target)"
            ),
            "dose_average_delta": "arithmetic mean of the three per-dose deltas",
            "worst_dose_delta": "minimum of the three per-dose deltas",
            "gate": (
                "candidate cycle counts only if both directions have dose-average "
                "delta > 0 and delta >= 0 at every one of the three doses"
            ),
            "candidate_pairs_of_interest": [list(p) for p in PRE_REGISTERED_CANDIDATE_PAIRS],
            "decoding": "greedy only (do_sample=False), max_new_tokens=220, no Bo4",
            "seed_scope": (
                "torch.manual_seed(SEED)/cuda.manual_seed_all(SEED) at start and before "
                "each prior's dose sweep; greedy decoding consumes no RNG"
            ),
            "panels": (
                "reused *_UNSEEN_10 panels (same as skill_graph_probe_v0); exploratory "
                "only; fresh-panel replication required before calling a cycle"
            ),
            "verifier_mode": args.verifier,
            "verifier_routing": dict(W300_VERIFY_ROUTING),
            "verifier_routing_source": (
                "AST trace of verify_44 -> verify_alias chain in the v4.7-era scripts; "
                "see CL_02_SG_DOSE_DESIGN.md section on verifiers"
            ),
            "task_sources": preflight["task_sources"],
            "task_system_prompts": {s: tasks[s][0] for s in ACTIVE_SKILLS},
        },
        "verifiers": vinfo,
        "cascade": {
            "path": str(cascade_path),
            "source": cascade_source,
            "scan": cascade_scan,
            "pinned_v47_sha256": EXPECTED_CASCADE_SHA256,
            "pinned_v47_match": pinned,
            "note": (
                "Primary state is the v4.7 cascade. The v4.12 reconstructed cascade "
                "is NOT state-equivalent for this 4-skill set and must not be pooled "
                "with primary results."
            ),
        },
        "host_state": {
            "description": (
                "bare Qwen2.5-Coder-1.5B-Instruct + Q4_1(g64) + O1MaskWrapper "
                "(sink=4, win=128; full layers excluded); NO cartridge until a prior "
                "is mounted for a cell"
            ),
            "quantization": {
                "function": "quantize_spine_asym_4bit_inplace",
                "group_size": 64,
                "matrices_quantized": n_q4,
            },
            "o1_kv": {
                "class": "O1MaskWrapper",
                "sink": 4,
                "win": 128,
                "enabled_layers": o1_layers,
                "full_layers": full_layers,
                "n_layers": n_layers,
            },
            "n_params": int(n_params),
            "cartridge_keys_count": len(keys),
            "base_state": "bare host (no cartridge); prior cartridges mounted one at a time",
        },
        "preflight": preflight,
        "baseline": baseline,
        "cells": records,
        "summary": summary,
        "elapsed_s": round(time.time() - t0, 2),
        "notes": [
            "All four *_UNSEEN_10 panels are REUSED exploration panels (same as the "
            "skill-graph probe). A gate pass is a candidate only until fresh-panel "
            "replication; cycle_claimed is therefore false by construction.",
            "Greedy only was run (queue: greedy first). No Bo4 and no repeat seeds were "
            "run; greedy is deterministic and consumes no RNG; seed is recorded.",
            "W300's eval path mixes verifiers: 3 skills use verify_c99_fenced (pinned "
            "W300-time snapshot), vec_c99 uses gcc-based run_vec_c_test.",
            "Every dose is reported, including negative deltas (defeat_alphas / "
            "by_alpha[*].delta). No best-alpha selection is used for the gate.",
        ],
    }
    _write_json(out_path, out)
    print(f"[CL02] WROTE {out_path} ({time.time()-t0:.1f}s total)", flush=True)


# ---------------------------------------------------------------------------
# CPU dry-run / synthetic self-test (no torch, no model, no GPU).
# ---------------------------------------------------------------------------


def _synthetic_baseline():
    arr = [True, True, True, True, True, False, False, False, False, False]
    return {
        s: {"greedy": list(arr), "greedy_total": int(sum(arr))}
        for s in ACTIVE_SKILLS
    }


def _apply_delta(base, delta):
    out = list(base)
    if delta > 0:
        idx = [i for i, v in enumerate(out) if not v][:delta]
        if len(idx) != delta:
            raise ValueError("synthetic delta too large (positive)")
        for i in idx:
            out[i] = True
    elif delta < 0:
        idx = [i for i, v in enumerate(out) if v][-(-delta):]
        if len(idx) != -delta:
            raise ValueError("synthetic delta too large (negative)")
        for i in idx:
            out[i] = False
    return out


def _synthetic_inputs():
    rng = random.Random(20261221)
    base = _synthetic_baseline()
    deltas = {}
    for p in ACTIVE_SKILLS:
        for a in ALPHAS:
            for t in ACTIVE_SKILLS:
                deltas[(p, t, float(a))] = rng.choice([-3, -2, -1, -1, 0, 0, 0, 1, 1, 2, 3])
    # Planted patterns: q<->vec passes the gate; q->dsu has a negative dose.
    planted = {
        ("queue_stack_c99", "vec_c99", 0.35): 1,
        ("queue_stack_c99", "vec_c99", 0.65): 2,
        ("queue_stack_c99", "vec_c99", 1.05): 0,
        ("vec_c99", "queue_stack_c99", 0.35): 0,
        ("vec_c99", "queue_stack_c99", 0.65): 1,
        ("vec_c99", "queue_stack_c99", 1.05): 1,
        ("queue_stack_c99", "dsu_graph_c99", 0.35): 2,
        ("queue_stack_c99", "dsu_graph_c99", 0.65): -1,
        ("queue_stack_c99", "dsu_graph_c99", 1.05): 1,
        ("dsu_graph_c99", "queue_stack_c99", 0.35): 1,
        ("dsu_graph_c99", "queue_stack_c99", 0.65): 1,
        ("dsu_graph_c99", "queue_stack_c99", 1.05): 0,
    }
    deltas.update(planted)
    records = []
    for p in ACTIVE_SKILLS:
        for a in ALPHAS:
            for t in ACTIVE_SKILLS:
                arr = _apply_delta(base[t]["greedy"], deltas[(p, t, float(a))])
                records.append({
                    "prior": p,
                    "target": t,
                    "alpha": float(a),
                    "seed": SEED,
                    "greedy": [bool(x) for x in arr],
                    "greedy_total": int(sum(arr)),
                    "elapsed_s": 0.0,
                })
    return base, records, deltas


def _dry_run_checks(summary, records, baseline, deltas):
    checks = {}

    def pair_row(a, b):
        return next(
            p for p in summary["pairs"] if frozenset(p["pair"]) == frozenset((a, b))
        )

    def edge_row(a, b):
        return next(
            e for e in summary["edges"] if e["prior"] == a and e["target"] == b
        )

    checks["four_skills"] = len(ACTIVE_SKILLS) == 4
    checks["three_alphas_exact"] = list(ALPHAS) == [0.35, 0.65, 1.05]
    checks["dose_cells_48"] = 4 * 4 * 3 == 48
    checks["dose_task_evals_480"] = 48 * N_TASKS == 480
    checks["baseline_task_evals_40"] = 4 * N_TASKS == 40
    checks["records_len_48"] = len(records) == 48
    checks["edges_16"] = len(summary["edges"]) == 16
    checks["pairs_6"] = len(summary["pairs"]) == 6
    checks["self_edges_4"] = sum(1 for e in summary["edges"] if e["is_self"]) == 4
    checks["every_edge_three_doses"] = all(len(e["by_alpha"]) == 3 for e in summary["edges"])
    checks["dose_average_math"] = all(
        math.isclose(e["dose_average_delta"], sum(e["dose_deltas"]) / 3.0, abs_tol=1e-12)
        for e in summary["edges"]
    )
    checks["worst_dose_math"] = all(
        e["worst_dose_delta"] == min(e["dose_deltas"]) for e in summary["edges"]
    )
    checks["worst_dose_alpha_in_alphas"] = all(
        set(e["worst_dose_alphas"]).issubset(set(ALPHAS)) for e in summary["edges"]
    )
    checks["gains_losses_match_delta"] = all(
        x["delta"] == x["gains"] - x["losses"]
        for e in summary["edges"]
        for x in e["by_alpha"]
    )
    checks["planted_qv_passes_gate"] = pair_row(
        "queue_stack_c99", "vec_c99"
    )["gate"]["passes_dose_gate"] is True
    checks["planted_qdsu_fails_gate"] = pair_row(
        "queue_stack_c99", "dsu_graph_c99"
    )["gate"]["passes_dose_gate"] is False
    checks["planted_qdsu_defeat_at_065"] = 0.65 in edge_row(
        "queue_stack_c99", "dsu_graph_c99"
    )["defeat_alphas"]
    checks["defeats_recorded"] = any(e["defeat_alphas"] for e in summary["edges"])
    checks["gate_requires_both_directions"] = all(
        p["gate"]["passes_dose_gate"]
        == (
            p["a_to_b"]["direction_passes_dose_gate"]
            and p["b_to_a"]["direction_passes_dose_gate"]
        )
        for p in summary["pairs"]
    )
    checks["pre_registered_exactly_2"] = (
        sum(1 for p in summary["pairs"] if p["pre_registered_candidate"]) == 2
    )
    checks["no_fresh_confirmed"] = all(
        p["fresh_panel_confirmed"] is False for p in summary["pairs"]
    )
    checks["cycle_not_claimed"] = summary["overall"]["cycle_claimed"] is False
    checks["task_lengths_ten"] = all(
        v == N_TASKS for v in preflight_state()["task_panel_lengths"].values()
    )
    return checks


def run_dry_run(args, out_path) -> None:
    preflight = preflight_state()
    print(
        "[CL02][dry-run] SG_DOSE_02 synthetic self-test "
        "(NO torch, NO GPU, NO model, NO inference)",
        flush=True,
    )
    print(
        f"[CL02][dry-run] cells=48 task_evals=480 baseline_evals=40 "
        f"alphas={list(ALPHAS)} skills={list(ACTIVE_SKILLS)}",
        flush=True,
    )
    print(
        f"[CL02][dry-run] task lengths via AST: {preflight['task_panel_lengths']}; "
        f"host cached: {preflight['host_model_local_cache_found']}; "
        f"c_compiler={preflight['vec_verifier_c_compiler']}",
        flush=True,
    )
    for k in ("c99_w300_snapshot", "c99_current_engine", "vec_run_vec_c_test_file"):
        v = preflight["verifiers"][k]
        print(
            f"[CL02][dry-run] verifier {k}: present={v['present']} "
            f"sha_match={v.get('matches_expected')}",
            flush=True,
        )
    print(
        f"[CL02][dry-run] v47 repo cascade present="
        f"{preflight['cascade']['v47_repo_copy']['present']} "
        f"pinned_match={preflight['cascade']['v47_repo_copy_matches_pinned']} "
        f"default_selected={preflight['cascade']['default_selected_source']}",
        flush=True,
    )

    baseline, records, deltas = _synthetic_inputs()
    try:
        summary = summarize_cells(records, baseline)
        checks = _dry_run_checks(summary, records, baseline, deltas)
    except Exception as exc:
        raise SystemExit(f"[CL02][dry-run] SELF-TEST FAILED: {type(exc).__name__}: {exc}")
    failed = [k for k, v in checks.items() if not v]
    if failed:
        raise SystemExit(f"[CL02][dry-run] SELF-TEST FAILED: {failed}")
    print(f"[CL02][dry-run] SELF-TEST PASS ({len(checks)} checks)", flush=True)
    for p in summary["pairs"]:
        print(
            f"[CL02][dry-run] {p['pair'][0]} <-> {p['pair'][1]} "
            f"pre_registered={p['pre_registered_candidate']} "
            f"gate={p['gate']['passes_dose_gate']}",
            flush=True,
        )

    out = {
        "experiment": EXPERIMENT,
        "schema": SCHEMA,
        "dry_run": True,
        "warning": "SYNTHETIC SELF-TEST DATA — NOT AN EXPERIMENT RESULT",
        "created_utc": _now_utc(),
        "seed": SEED,
        "preflight": preflight,
        "summary": summary,
        "selftest": {
            "checks": checks,
            "n_checks_passed": len(checks),
            "deltas_are_synthetic": True,
        },
    }
    _write_json(out_path, out)
    print(f"[CL02][dry-run] WROTE {out_path}", flush=True)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    group = ap.add_mutually_exclusive_group()
    group.add_argument(
        "--dry-run",
        action="store_true",
        help="CPU synthetic self-test; no torch/GPU/model load",
    )
    group.add_argument(
        "--state-check",
        action="store_true",
        help="print availability / digest preflight as JSON and exit (stdlib only)",
    )
    group.add_argument(
        "--yes-run-gpu",
        action="store_true",
        help="ACTUALLY run the 48-cell GPU dose sweep (opt-in; requires CUDA + gcc)",
    )
    ap.add_argument(
        "--out",
        default=None,
        help=(
            f"output JSON (default GPU: {DEFAULT_OUT}; "
            f"dry-run default: {DEFAULT_DRY_RUN_OUT})"
        ),
    )
    ap.add_argument(
        "--cascade",
        default=None,
        help=(
            "cascade override (default: repo copy of v4.7 cascade, then "
            "/tmp/soma_v47_ternary_44skill.soma_cascade)"
        ),
    )
    ap.add_argument(
        "--verifier",
        choices=["w300", "current"],
        default="w300",
        help=(
            "w300 = pre-T1-03 verify_c99_fenced snapshot (default, W300-time); "
            "current = today's hardened engine (sensitivity only); vec_c99 always "
            "uses run_vec_c_test"
        ),
    )
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.state_check:
        print(json.dumps(preflight_state(), indent=2))
        return 0
    if args.dry_run:
        out_path = Path(args.out) if args.out else Path(DEFAULT_DRY_RUN_OUT)
        run_dry_run(args, out_path)
        return 0
    if not args.yes_run_gpu:
        print(__doc__)
        print(
            "[CL02] Nothing run.  Actual GPU interface requires --yes-run-gpu "
            "(there is no --run alias); CPU self-test is --dry-run, preflight is "
            "--state-check.",
            file=sys.stderr,
        )
        return 2
    out_path = Path(args.out) if args.out else Path(DEFAULT_OUT)
    run_gpu(args, out_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""SomaBoundary v0 evaluation runner (CPU only, no model code).

Purpose: simple, specific runner for the sealed SomaBoundary v0 panel
(30 NEW boundary-generated C99 issues x 4 rungs = 120 tasks) and its
pre-registered gate.  It does NOT generate answers itself; it accepts a JSONL
file of candidates (one per task) produced by any external generator, scores
each candidate with the frozen harness using soma_v2_engine.verify_c99_fenced,
and applies the gate written in somaboundary_v0_protocol.json.

Candidates JSONL format (one JSON object per line):

    {"task_id": "SB-01/base", "candidate": "```c\\n...function...\\n```"}

Commands:

    python3 experiment_somaboundary_v0_eval.py preflight
    python3 experiment_somaboundary_v0_eval.py export-prompts --out prompts.jsonl
    python3 experiment_somaboundary_v0_eval.py score --generations answers.jsonl \\
        --policy-id <frozen-policy-id> [--out somaboundary_v0_results.json]
    python3 experiment_somaboundary_v0_eval.py gate [--results somaboundary_v0_results.json]
    python3 experiment_somaboundary_v0_eval.py selftest

`selftest` is a CPU-only plumbing test: it scores the manifest references
(all should pass -> ceiling verdict) and the shape-correct stubs (all should
fail -> floor verdict).  It is NOT a model evaluation.  No model, GPU or Colab
code is imported or called anywhere in this file.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
MANIFEST_PATH = HERE / "somaboundary_v0_tasks.json"
COMMITMENT_PATH = HERE / "somaboundary_v0_commitment.json"
VALIDATION_PATH = HERE / "somaboundary_v0_validation.json"
PROTOCOL_PATH = HERE / "somaboundary_v0_protocol.json"
SEED_PATH = HERE / "somaboundary_v0_seed.reveal.json"
MINT_PATH = HERE / "experiment_somaboundary_v0_mint.py"
RESULTS_PATH = HERE / "somaboundary_v0_results.json"
SELFTEST_PATH = HERE / "somaboundary_v0_eval_selftest.json"

EVALUATOR_VERSION = "somaboundary-v0-eval/1.0.0"
SCHEMA_RESULTS = "soma.somaboundary.v0.results/1"
SCHEMA_SELFTEST = "soma.somaboundary.v0.eval_selftest/1"
RUNG_ORDER = ["base", "invariant", "coverage", "silent_change"]

# Pre-registered thresholds (must match somaboundary_v0_protocol.json).
CEILING_MIN_FRESH_PASSES = 27   # >= 27/30 -> CEILING_KILL
FLOOR_MAX_FRESH_PASSES = 3      # <= 3/30 -> FLOOR_TOO_HARD
USABLE_MIN_FRESH_PASSES = 6
USABLE_MAX_FRESH_PASSES = 24
BOUNDARY_GAP_MIN = 2
INVARIANT_ABS_DIFF_MAX = 3


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _canon(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _sha_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _sha_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _manifest_digest(manifest: dict) -> str:
    return _sha_text(_canon(manifest))


def _load_mint():
    spec = importlib.util.spec_from_file_location("somaboundary_v0_mint_for_eval", MINT_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_verifier():
    mint = _load_mint()
    return mint.v01._load_verify_c99()


def _load_pinned(require_protocol: bool = True):
    """Load manifest/commitment/validation/protocol and check the pins."""
    errors = []
    manifest = json.loads(MANIFEST_PATH.read_text())
    commit = json.loads(COMMITMENT_PATH.read_text())
    validation = json.loads(VALIDATION_PATH.read_text())
    protocol = json.loads(PROTOCOL_PATH.read_text()) if PROTOCOL_PATH.exists() else None

    if _manifest_digest(manifest) != commit.get("manifest_sha256"):
        errors.append("manifest digest != commitment manifest_sha256")
    if manifest["seed_commitment"]["seed_sha256"] != commit.get("seed_sha256"):
        errors.append("manifest seed hash != commitment seed_sha256")
    if not validation.get("all_checks_pass"):
        errors.append("validation.all_checks_pass is not true")
    if validation.get("manifest_sha256") != commit.get("manifest_sha256"):
        errors.append("validation manifest_sha256 != commitment")
    if (commit.get("evaluation_status") or "UNRUN") != "UNRUN" or commit.get("model_runs", 0) != 0:
        errors.append("commitment is not in UNRUN state")
    if require_protocol and protocol is None:
        errors.append("protocol file missing: " + str(PROTOCOL_PATH))
    if protocol is not None:
        pp = protocol.get("panel", {})
        if pp.get("manifest_sha256") != commit.get("manifest_sha256"):
            errors.append("protocol panel manifest_sha256 != commitment")
        if pp.get("seed_sha256") != commit.get("seed_sha256"):
            errors.append("protocol panel seed_sha256 != commitment")
        if pp.get("generator_sha256") != manifest.get("generator", {}).get("sha256"):
            errors.append("protocol generator_sha256 != manifest generator sha256")
        if pp.get("n_issues") != manifest["n_issues"] or pp.get("n_tasks") != manifest["n_tasks"]:
            errors.append("protocol counts != manifest counts")
    return manifest, commit, validation, protocol, errors


def _wilson(k: int, n: int, z: float = 1.96):
    if n <= 0:
        return [0.0, 0.0]
    p = k / n
    den = 1.0 + z * z / n
    centre = (p + z * z / (2.0 * n)) / den
    half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / den
    return [round(max(0.0, centre - half), 4), round(min(1.0, centre + half), 4)]


def _rung_counts(manifest: dict, passmap: dict) -> dict:
    out = {}
    for r in RUNG_ORDER:
        out[r] = sum(1 for iss in manifest["issues"] if bool(passmap.get(iss["issue_id"] + "/" + r)))
    return out


def compute_scores(manifest: dict, passmap: dict, oracle_clean: dict | None = None,
                   old_pass: dict | None = None) -> dict:
    n = len(manifest["issues"])
    k = _rung_counts(manifest, passmap)

    def _score(num):
        return {"k": num, "n": n, "rate": round(num / n, 4), "wilson95": _wilson(num, n)}

    out = {
        "n_issues": n,
        "rung_pass_counts": k,
        "FreshScore": _score(k["base"]),
        "InvariantScore": _score(k["invariant"]),
        "CoverageScore": _score(k["coverage"]),
        "SilentChangeDetection": _score(k["silent_change"]),
        "TwinInvarianceError": round((k["base"] - k["invariant"]) / n, 4),
        "CoverageGap": round((k["base"] - k["coverage"]) / n, 4),
        "SilentChangeDrop": round((k["base"] - k["silent_change"]) / n, 4),
        "definition": "all rates use n = number of issues (=30); scores are reported separately "
                      "with their 95% Wilson intervals, never blended",
    }
    if old_pass is not None:
        stale = sum(1 for iss in manifest["issues"]
                    if not bool(passmap.get(iss["issue_id"] + "/silent_change"))
                    and bool(old_pass.get(iss["issue_id"])))
        out["StaleAnswerRate"] = {"k": stale, "n": n, "rate": round(stale / n, 4),
                                  "wilson95": _wilson(stale, n)}
    if oracle_clean is not None:
        ok = _rung_counts(manifest, oracle_clean)
        out["oracle_clean_rung_pass_counts"] = ok
        out["oracle_clean_FreshScore"] = _score(ok["base"])
    return out


def compute_gate(manifest: dict, scores: dict) -> dict:
    n = len(manifest["issues"])
    k = scores["rung_pass_counts"]
    fresh, inv, cov, sil = k["base"], k["invariant"], k["coverage"], k["silent_change"]
    conditions = {
        "fresh_in_usable_band_6_to_24": USABLE_MIN_FRESH_PASSES <= fresh <= USABLE_MAX_FRESH_PASSES,
        "boundary_coverage_gap_at_least_2": (fresh - cov) >= BOUNDARY_GAP_MIN,
        "invariant_abs_diff_le_3": abs(fresh - inv) <= INVARIANT_ABS_DIFF_MAX,
        "silent_change_no_better_than_base": sil <= fresh,
    }
    if fresh >= CEILING_MIN_FRESH_PASSES:
        verdict = "CEILING_KILL"
    elif fresh <= FLOOR_MAX_FRESH_PASSES:
        verdict = "FLOOR_TOO_HARD"
    elif all(conditions.values()):
        verdict = "GO_PANEL_USABLE"
    else:
        verdict = "NO_GO"
    return {
        "verdict": verdict,
        "n_issues": n,
        "rung_pass_counts": k,
        "conditions": conditions,
        "thresholds": {
            "ceiling_kill_min_fresh_passes": CEILING_MIN_FRESH_PASSES,
            "floor_too_hard_max_fresh_passes": FLOOR_MAX_FRESH_PASSES,
            "usable_band_inclusive": [USABLE_MIN_FRESH_PASSES, USABLE_MAX_FRESH_PASSES],
            "boundary_gap_min": BOUNDARY_GAP_MIN,
            "invariant_abs_diff_max": INVARIANT_ABS_DIFF_MAX,
        },
        "note": "Gate is pre-registered in somaboundary_v0_protocol.json; it is a panel-usability "
                "gate for a single frozen policy pass, not a capability claim.",
    }


def _load_battery_harnesses(manifest: dict) -> dict:
    """Per-task deterministic 24-case battery harness (generated by the Python oracles)."""
    mint = _load_mint()
    tpls = {t["id"]: t for t in mint.template_library()}
    out = {}
    for t in manifest["tasks"]:
        tpl = tpls[t["template_id"]]
        rng = mint.rng_for(mint.BATTERY_SEED, t["template_id"] + ":" + t["rung"])
        cases = mint._battery_cases(tpl, rng)
        oracle = tpl["silent_oracle"] if t["rung"] == "silent_change" else tpl["oracle"]
        pairs = [(c, oracle(c)) for c in cases]
        out[t["task_id"]] = mint._render_pairs(tpl, t["entry_function"], pairs)
    return out


def score_candidates(manifest: dict, candidates: dict, with_oracle_battery: bool = True,
                     verbose: bool = False) -> dict:
    """Score a dict task_id -> candidate C text with the canonical verifier."""
    vc = _load_verifier()
    by = {t["task_id"]: t for t in manifest["tasks"]}
    passmap = {}
    detail = {}
    oracle_clean = {}
    battery_harnesses = _load_battery_harnesses(manifest) if with_oracle_battery else {}
    for i, (tid, t) in enumerate(by.items()):
        cand = candidates.get(tid)
        if cand is None:
            passmap[tid] = False
            detail[tid] = "missing_candidate"
            if with_oracle_battery:
                oracle_clean[tid] = False
            continue
        ok, why = vc(cand, t["harness_c"])
        passmap[tid] = bool(ok)
        detail[tid] = "" if ok else str(why)[:200]
        if with_oracle_battery:
            bok, _ = vc(cand, battery_harnesses[tid])
            oracle_clean[tid] = bool(bok)
        if verbose and (i + 1) % 30 == 0:
            print("  scored %d/%d" % (i + 1, len(by)), file=sys.stderr)

    old_pass = {}
    for iss in manifest["issues"]:
        iid = iss["issue_id"]
        sil_cand = candidates.get(iid + "/silent_change")
        base_task = by[iid + "/base"]
        if sil_cand is None:
            old_pass[iid] = False
        else:
            ok, _ = vc(sil_cand, base_task["harness_c"])
            old_pass[iid] = bool(ok)

    scores = compute_scores(manifest, passmap, oracle_clean if with_oracle_battery else None,
                            old_pass)
    gate = compute_gate(manifest, scores)
    return {
        "per_task_pass": passmap,
        "per_task_detail": detail,
        "per_task_oracle_clean": oracle_clean if with_oracle_battery else None,
        "stale_classifiable_old_answer_passes_base_harness": old_pass,
        "scores": scores,
        "gate": gate,
    }


def cmd_preflight(args) -> int:
    manifest, commit, validation, protocol, errors = _load_pinned(require_protocol=True)
    results_absent = not RESULTS_PATH.exists()
    report = {
        "ok": (not errors) and results_absent,
        "errors": errors,
        "evaluator_version": EVALUATOR_VERSION,
        "manifest_sha256": _manifest_digest(manifest),
        "manifest_file_sha256": _sha_file(MANIFEST_PATH),
        "seed_sha256": commit.get("seed_sha256"),
        "generator_sha256": manifest.get("generator", {}).get("sha256"),
        "protocol_file_sha256": _sha_file(PROTOCOL_PATH) if PROTOCOL_PATH.exists() else None,
        "validation_all_checks_pass": validation.get("all_checks_pass"),
        "n_issues": manifest["n_issues"],
        "n_tasks": manifest["n_tasks"],
        "axes": manifest["axis_issue_counts"],
        "rung_counts": manifest["rung_counts"],
        "evaluation_status": commit.get("evaluation_status"),
        "model_runs": commit.get("model_runs"),
        "results_file_absent": results_absent,
        "protocol_status": protocol.get("status") if protocol else None,
        "gate_thresholds": {
            "ceiling_kill_min_fresh_passes": CEILING_MIN_FRESH_PASSES,
            "floor_too_hard_max_fresh_passes": FLOOR_MAX_FRESH_PASSES,
            "usable_band_inclusive": [USABLE_MIN_FRESH_PASSES, USABLE_MAX_FRESH_PASSES],
            "boundary_gap_min": BOUNDARY_GAP_MIN,
            "invariant_abs_diff_max": INVARIANT_ABS_DIFF_MAX,
        },
    }
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1


def cmd_export_prompts(args) -> int:
    manifest, commit, validation, protocol, errors = _load_pinned(require_protocol=True)
    if errors:
        print("pinned file errors:", errors, file=sys.stderr)
        return 1
    out = Path(args.out)
    rows = []
    for t in manifest["tasks"]:
        rows.append({
            "task_id": t["task_id"],
            "issue_id": t["issue_id"],
            "rung": t["rung"],
            "axis": t["axis"],
            "template_id": t["template_id"],
            "system_prompt": t["system_prompt"],
            "prompt": t["prompt"],
            "max_new_tokens": t["max_new_tokens"],
        })
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print("wrote", len(rows), "prompt rows to", out)
    return 0


def _read_generations(path: Path) -> dict:
    cands = {}
    n = 0
    for ln in path.read_text().splitlines():
        if not ln.strip():
            continue
        n += 1
        try:
            row = json.loads(ln)
        except Exception as exc:  # noqa: BLE001
            raise SystemExit("bad JSONL line %d: %s" % (n, exc))
        tid = row.get("task_id")
        cand = row.get("candidate", row.get("answer"))
        if not isinstance(tid, str) or not isinstance(cand, str):
            raise SystemExit("line %d needs string task_id and candidate/answer" % n)
        if tid in cands:
            raise SystemExit("duplicate task_id in generations: " + tid)
        cands[tid] = cand
    return cands


def cmd_score(args) -> int:
    manifest, commit, validation, protocol, errors = _load_pinned(require_protocol=True)
    if errors:
        print("pinned file errors:", errors, file=sys.stderr)
        return 1
    out = Path(args.out)
    if out.exists() and not args.force:
        print("refusing to overwrite existing results: %s (pass --force)" % out, file=sys.stderr)
        return 4
    if RESULTS_PATH.exists() and not args.force and out.resolve() == RESULTS_PATH.resolve():
        print("sealed results already exist: %s" % RESULTS_PATH, file=sys.stderr)
        return 4
    cands = _read_generations(Path(args.generations))
    known = {t["task_id"] for t in manifest["tasks"]}
    unknown = sorted(set(cands) - known)
    if unknown:
        print("unknown task_ids in generations:", unknown[:10], file=sys.stderr)
        return 2
    missing = sorted(known - set(cands))
    print("scoring %d/%d tasks (%d missing -> fail)" % (len(cands), len(known), len(missing)),
          file=sys.stderr)
    res = score_candidates(manifest, cands, with_oracle_battery=not args.no_oracle_battery,
                           verbose=True)
    result = {
        "schema": SCHEMA_RESULTS,
        "experiment": "somaboundary-v0",
        "evaluator_version": EVALUATOR_VERSION,
        "created_at_utc": _now(),
        "policy_id": args.policy_id,
        "single_pass": True,
        "manifest_sha256": _manifest_digest(manifest),
        "seed_sha256": commit["seed_sha256"],
        "protocol_file_sha256": _sha_file(PROTOCOL_PATH),
        "evaluator_sha256": _sha_file(Path(__file__).resolve()),
        "generations_file": str(Path(args.generations)),
        "generations_file_sha256": _sha_file(Path(args.generations)),
        "n_tasks_scored": len(cands),
        "n_missing": len(missing),
        "missing_task_ids": missing,
        "model_calls_made_by_this_runner": 0,
        "scores": res["scores"],
        "gate": res["gate"],
        "verdict": res["gate"]["verdict"],
        "per_task_pass": res["per_task_pass"],
        "per_task_oracle_clean": res["per_task_oracle_clean"],
        "per_task_detail": res["per_task_detail"],
        "stale_classifiable_old_answer_passes_base_harness":
            res["stale_classifiable_old_answer_passes_base_harness"],
        "notes": [
            "Candidates were scored by soma_v2_engine.verify_c99_fenced against the frozen harness.",
            "oracle_clean additionally verifies the candidate on a separate deterministic 24-case "
            "battery generated from the independent Python oracle (when not disabled).",
            "This runner did not call any model or GPU.",
        ],
    }
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"verdict": result["verdict"], "scores": {
        k: result["scores"][k] for k in
        ("rung_pass_counts", "FreshScore", "CoverageGap", "TwinInvarianceError",
         "SilentChangeDrop") if k in result["scores"]}, "gate_conditions": res["gate"]["conditions"]},
        indent=2))
    return 0 if result["verdict"] in ("GO_PANEL_USABLE", "CEILING_KILL", "FLOOR_TOO_HARD", "NO_GO") else 1


def cmd_gate(args) -> int:
    path = Path(args.results)
    if not path.exists():
        print("no results file: %s — run `score` first (evaluation status is UNRUN)" % path,
              file=sys.stderr)
        return 2
    r = json.loads(path.read_text())
    print(json.dumps({"verdict": r.get("verdict"), "gate": r.get("gate"),
                      "scores": r.get("scores")}, indent=2))
    return 0


def cmd_selftest(args) -> int:
    """CPU plumbing test only: references score ceiling, stubs score floor."""
    import time
    t0 = time.time()
    manifest, commit, validation, protocol, errors = _load_pinned(require_protocol=True)
    if errors:
        print("pinned file errors:", errors, file=sys.stderr)
        return 1
    mint = _load_mint()
    refs = {t["task_id"]: t["reference_solution_c"] for t in manifest["tasks"]}
    stubs = {t["task_id"]: mint.v01.stub_for(t["signature"]) for t in manifest["tasks"]}
    print("selftest: scoring 120 references and 120 stubs with verify_c99_fenced ...",
          file=sys.stderr)
    rr = score_candidates(manifest, refs, with_oracle_battery=False)
    sr = score_candidates(manifest, stubs, with_oracle_battery=False)
    checks = {
        "reference_passes_all": all(rr["per_task_pass"].values()),
        "stub_passes_none": not any(sr["per_task_pass"].values()),
        "reference_gate_is_ceiling_kill": rr["gate"]["verdict"] == "CEILING_KILL",
        "stub_gate_is_floor_too_hard": sr["gate"]["verdict"] == "FLOOR_TOO_HARD",
        "reference_fresh_30_of_30": rr["scores"]["rung_pass_counts"]["base"] == 30,
        "stub_fresh_0_of_30": sr["scores"]["rung_pass_counts"]["base"] == 0,
    }
    report = {
        "schema": SCHEMA_SELFTEST,
        "created_at_utc": _now(),
        "evaluator_version": EVALUATOR_VERSION,
        "manifest_sha256": _manifest_digest(manifest),
        "seed_sha256": commit["seed_sha256"],
        "checks": checks,
        "all_checks_pass": all(checks.values()),
        "reference": {"rung_pass_counts": rr["scores"]["rung_pass_counts"],
                      "gate_verdict": rr["gate"]["verdict"]},
        "stub": {"rung_pass_counts": sr["scores"]["rung_pass_counts"],
                 "gate_verdict": sr["gate"]["verdict"]},
        "runtime_sec": round(time.time() - t0, 1),
        "note": "CPU-only plumbing test. References hit the ceiling (30/30 -> CEILING_KILL); "
                "shape-correct stubs land on the floor (0/30 -> FLOOR_TOO_HARD). This is NOT a "
                "model evaluation and no FreshScore claim about any model is made.",
    }
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"all_checks_pass": report["all_checks_pass"], "checks": checks,
                      "reference_gate": rr["gate"]["verdict"],
                      "stub_gate": sr["gate"]["verdict"],
                      "runtime_sec": report["runtime_sec"]}, indent=2))
    return 0 if report["all_checks_pass"] else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("preflight")

    p = sub.add_parser("export-prompts")
    p.add_argument("--out", required=True)

    p = sub.add_parser("score")
    p.add_argument("--generations", required=True)
    p.add_argument("--out", default=str(RESULTS_PATH))
    p.add_argument("--policy-id", required=True)
    p.add_argument("--force", action="store_true")
    p.add_argument("--no-oracle-battery", action="store_true")

    p = sub.add_parser("gate")
    p.add_argument("--results", default=str(RESULTS_PATH))

    p = sub.add_parser("selftest")
    p.add_argument("--out", default=str(SELFTEST_PATH))

    args = ap.parse_args(argv)
    return {"preflight": cmd_preflight, "export-prompts": cmd_export_prompts,
            "score": cmd_score, "gate": cmd_gate, "selftest": cmd_selftest}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())

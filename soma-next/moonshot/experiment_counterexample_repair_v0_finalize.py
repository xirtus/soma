"""Recover the final repair-pilot result from its saved partial + preregistration.

The one allowed generation pass completed (96 samples, generation.json) and all 12 task
outcomes were checkpointed in partial.json.  The original run then crashed before writing
the final result because a local `out` Tensor shadowed the output Path (fixed in the main
script).  This finalizer performs no generation and changes no gate: it only re-aggregates
the saved task_outcomes with the script's own `_aggregate_result` and writes the result.

Run: python3 experiment_counterexample_repair_v0_finalize.py --partial PARTIAL \
     --prereg PREREG --out RESULT
"""
import argparse, json, sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import experiment_counterexample_repair_v0 as R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--partial", type=Path, required=True)
    ap.add_argument("--prereg", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    pre = json.loads(a.prereg.read_text())
    part = json.loads(a.partial.read_text())
    assert part["run_id"] == pre["run_id"], (part["run_id"], pre["run_id"])
    assert part["n_tasks_scored"] == 12
    for t in part["task_outcomes"]:
        assert t["text_sha256"] and len(t["conditions"]) == 2
    by, gate = R._aggregate_result(part["task_outcomes"])

    def dt(s):
        return datetime.fromisoformat(s.replace("Z", "+00:00"))
    t0 = dt(pre["registered_utc"]); t1 = dt(part["created_utc"])
    modes = [{"name": n, "cc": m["cc"], "flags": m["flags"], "sanitizer": bool(m.get("sanitizer"))}
             for n, m in pre["toolchain_at_preflight"]["modes"].items()]
    result = {
        "schema": R.RESULT_SCHEMA, "pilot_version": R.PILOT_VERSION,
        "experiment": R.EXPERIMENT, "run_id": pre["run_id"],
        "created_utc": part["created_utc"], "seed": pre["seed"],
        "preregistration": pre,
        "preregistration_sha256": R.canonical_sha(pre),
        "preregistration_file": "counterexample_repair_v0_results.preregistration.json",
        "environment": pre["environment"],
        "script_sha256": pre.get("script_sha256"),
        "postprocess_script_sha256": R.sha256_file(Path(__file__).resolve().parent / "experiment_counterexample_repair_v0.py"),
        "elapsed_s": {"note": "reconstructed from saved checkpoints after the final-write crash",
                      "registered_to_partial_s": round((t1 - t0).total_seconds(), 1)},
        "scoring": {
            "heldout_seed": pre["seed"], "heldout_n_random": R.HELDOUT_N_RANDOM,
            "modes": modes, "verify_c99_source_sha256": pre["engine_source_sha256"],
            "harness_verifiers": pre["gates"].get("harness_verifiers"),
            "audit_timeout_s": R.AUDIT_TIMEOUT_S,
            "clean_definition": "harness_pass AND oracle verdict CLEAN on held-out (witness excluded)",
            "repaired_clean_definition": "clean AND changed_from_original",
        },
        "task_outcomes": part["task_outcomes"], "aggregate": by, "gate": gate,
        "recovery_note": ("The one allowed generation pass (96 samples) and all 12 scored task outcomes "
                          "were saved before a local-variable shadowing bug crashed the final write. "
                          "This file is re-aggregated from those checkpoints with no new generation."),
        "limitations": [
            "Reconstructed from partial checkpoint after a no-regeneration final-write crash.",
            "12 rows (11 tasks; task 421 twice), one witness each, 4 samples per arm, one generation pass.",
            "Clean = original harness AND SomaFuzz-v0 oracle CLEAN on held-out (witness excluded).",
            "After witness exclusion the original accepted texts for 238,242,308,437 are already CLEAN; "
            "the primary repaired_clean metric requires changed_from_original.",
            "changed_from_original is whitespace/comment-normalised text comparison, not a C proof.",
            "Task 308's witness hard-fails (SIGFPE) on the remote compiler rather than returning 0; "
            "accepted as witness failure in the amended pre-generation preflight.",
        ],
    }
    a.out.write_text(json.dumps(result, indent=1) + "\n")
    print("wrote", a.out, "verdict", gate["verdict"], "repaired_clean W/C", gate["witness_tasks_repaired_clean"], gate["control_tasks_repaired_clean"])

if __name__ == "__main__":
    main()

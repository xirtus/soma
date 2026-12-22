#!/usr/bin/env python3
"""Build SomaCleanroom v0.2 as a new, separately frozen seed.

Reads v0.1 task JSON read-only, replaces the blocked histogram replacement with
a genuinely new matrix-chain task, and updates provenance/hash metadata.
It never writes into v0 or v0.1.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
V01_TASKS = ROOT / "soma-next" / "moonshot" / "somac_cleanroom_v0_1" / "somac_v01_tasks.json"
V01_TASKS_SHA256 = "f9146b70f5e560f9f2e61662b80abe8be68e8bd344358e88537ccfbf7b18b22d"
CREATED_UTC = "2026-12-21T14:00:55Z"
AUTHORING_NONCE_HEX = "4a8c20a2ec8b321c6e1590631bea51ba"
TEST_RNG_SEED_HEX = "1a55c796a68b158cebb6b81b67c4c9ec"


def sha_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def refresh_hashes(task: dict) -> None:
    task["hashes"] = {
        "prompt_sha256": sha_text(task["prompt"]),
        "reference_solution_sha256": sha_text(task["reference_solution"]),
        "oracle_a_sha256": sha_text(task["oracle_a"]),
        "oracle_b_sha256": sha_text(task["oracle_b"]),
    }


REFERENCE = r'''
#include <stddef.h>
#include <stdint.h>

int64_t scr_matrix_chain_min_ops(const int32_t *dims, size_t n) {
    int64_t dp[64][64];
    size_t length;
    size_t i;
    size_t k;
    if (n == 1U) {
        return 0;
    }
    for (i = 0U; i < n; ++i) {
        dp[i][i] = 0;
    }
    for (length = 2U; length <= n; ++length) {
        for (i = 0U; i + length <= n; ++i) {
            size_t j = i + length - 1U;
            int64_t best = INT64_MAX;
            for (k = i; k < j; ++k) {
                int64_t candidate = dp[i][k] + dp[k + 1U][j] +
                    (int64_t)dims[i] * (int64_t)dims[k + 1U] *
                    (int64_t)dims[j + 1U];
                if (candidate < best) {
                    best = candidate;
                }
            }
            dp[i][j] = best;
        }
    }
    return dp[0][n - 1U];
}
'''


ORACLE_A = r'''
#include <stddef.h>
#include <stdint.h>

static int64_t scr_matrix_chain_min_ops_oa_rec(const int32_t *dims, size_t i,
                                                size_t j, int64_t memo[64][64],
                                                unsigned char seen[64][64]) {
    int64_t best = INT64_MAX;
    size_t k;
    if (i == j) {
        return 0;
    }
    if (seen[i][j]) {
        return memo[i][j];
    }
    for (k = i; k < j; ++k) {
        int64_t candidate =
            scr_matrix_chain_min_ops_oa_rec(dims, i, k, memo, seen) +
            scr_matrix_chain_min_ops_oa_rec(dims, k + 1U, j, memo, seen) +
            (int64_t)dims[i] * (int64_t)dims[k + 1U] * (int64_t)dims[j + 1U];
        if (candidate < best) {
            best = candidate;
        }
    }
    seen[i][j] = 1U;
    memo[i][j] = best;
    return best;
}

int64_t scr_matrix_chain_min_ops_oa(const int32_t *dims, size_t n) {
    int64_t memo[64][64];
    unsigned char seen[64][64];
    size_t i;
    size_t j;
    for (i = 0U; i < 64U; ++i) {
        for (j = 0U; j < 64U; ++j) {
            memo[i][j] = 0;
            seen[i][j] = 0U;
        }
    }
    return scr_matrix_chain_min_ops_oa_rec(dims, 0U, n - 1U, memo, seen);
}
'''


ORACLE_B = r'''
#include <stddef.h>
#include <stdint.h>

static int64_t scr_matrix_chain_min_ops_ob_rec(const int32_t *dims, size_t i,
                                                size_t j) {
    int64_t best = INT64_MAX;
    size_t k;
    if (i == j) {
        return 0;
    }
    for (k = i; k < j; ++k) {
        int64_t candidate =
            scr_matrix_chain_min_ops_ob_rec(dims, i, k) +
            scr_matrix_chain_min_ops_ob_rec(dims, k + 1U, j) +
            (int64_t)dims[i] * (int64_t)dims[k + 1U] * (int64_t)dims[j + 1U];
        if (candidate < best) {
            best = candidate;
        }
    }
    return best;
}

int64_t scr_matrix_chain_min_ops_ob(const int32_t *dims, size_t n) {
    return scr_matrix_chain_min_ops_ob_rec(dims, 0U, n - 1U);
}
'''


def make_matrix_chain() -> dict:
    prompt = """
Write a C99 function named `scr_matrix_chain_min_ops` with exactly this
signature:

    int64_t scr_matrix_chain_min_ops(const int32_t *dims, size_t n);

Preconditions: `1 <= n <= 64`; `dims` points to `n + 1` positive signed
32-bit integers, each in `[1, 1000]`. Interpret `n` matrices in order:
matrix `i` has `dims[i]` rows and `dims[i + 1]` columns. A parenthesization
determines the order in which adjacent matrix dimensions are multiplied; the
cost of multiplying a `p x q` result by a `q x r` matrix is `p * q * r` scalar
multiplications. Return the minimum total scalar-multiplication cost over all
parenthesizations. For `n == 1`, return `0`. The minimum fits in `int64_t`
under these preconditions; compute the cost in 64-bit arithmetic. The arrays
contain dimensions only (no matrix element values). Do not modify `dims`.
""".strip() + "\n"
    task = {
        "id": "scr_matrix_chain_min_ops",
        "title": "Minimum scalar multiplications for an ordered matrix chain",
        "signature": "int64_t scr_matrix_chain_min_ops(const int32_t *dims, size_t n)",
        "prompt": prompt,
        "reference_entry": "scr_matrix_chain_min_ops",
        "oracle_a_entry": "scr_matrix_chain_min_ops_oa",
        "oracle_b_entry": "scr_matrix_chain_min_ops_ob",
        "reference_solution": REFERENCE.strip() + "\n",
        "oracle_a": ORACLE_A.strip() + "\n",
        "oracle_b": ORACLE_B.strip() + "\n",
        "oracle_strategy": (
            "Reference fills the classic interval DP bottom-up by chain length. "
            "Oracle A is a top-down memoized recurrence over the same split "
            "choices with independently initialized memo state. Oracle B is a "
            "memo-free exhaustive enumeration of all recursive parenthesizations "
            "(Catalan many), an independent brute-force oracle used only for "
            "n <= 10. It is not a layout variant of the reference table."
        ),
        "oracle_limits": (
            "Oracle B enumerates all parenthesizations recursively without "
            "memoization and is invoked only for n <= 10; reference, oracle A "
            "and Python cover the full stated domain."
        ),
        "boundary_vectors": [
            {"input": {"dims": [7, 9], "n": 1}, "expected": 0},
            {"input": {"dims": [10, 30, 5, 60], "n": 3}, "expected": 4500},
            {"input": {"dims": [1, 2, 3, 4], "n": 3}, "expected": 18},
            {"input": {"dims": [40, 20, 30, 10, 30], "n": 4}, "expected": 26000},
            {"input": {"dims": [1, 1000, 1, 1000, 1], "n": 4}, "expected": 2001},
            {"input": {"dims": [1, 2, 1, 2, 1, 2], "n": 5}, "expected": 7},
            {"input": {"dims": [1] * 65, "n": 64}, "expected": 63},
            {"input": {"dims": [1000] * 65, "n": 64}, "expected": 63000000000},
        ],
        "property_family": (
            "For 200 seeded samples use n=1..20 and random dimensions in 1..50; "
            "compare reference, oracle A and an independent Python interval DP. "
            "Use oracle B when n <= 10. Add n=64 all-one, all-1000 and random "
            "dimension boundaries."
        ),
    }
    refresh_hashes(task)
    return task


def main() -> None:
    assert hashlib.sha256(V01_TASKS.read_bytes()).hexdigest() == V01_TASKS_SHA256
    document = json.loads(V01_TASKS.read_text(encoding="utf-8"))
    tasks = [copy.deepcopy(task) for task in document["tasks"]]
    old = {task["id"]: task for task in tasks}
    if "scr_histogram_max_rectangle" not in old:
        raise SystemExit("expected blocked histogram task in v0.1")
    tasks[tasks.index(old["scr_histogram_max_rectangle"])] = make_matrix_chain()

    task_hashes = {
        task["id"]: hashlib.sha256(canonical(task).encode("utf-8")).hexdigest()
        for task in tasks
    }
    new_document = copy.deepcopy(document)
    new_document["schema"] = "somac-cleanroom-v0.2-tasks"
    new_document["version"] = "0.2.0"
    new_document["status"] = (
        "FROZEN-SEED-ONLY; v0.1 re-audit B-01 repair; no candidate/model/GPU "
        "run; no capability claim"
    )
    new_document["supersedes"] = {
        "version": "v0.1",
        "tasks_sha256": V01_TASKS_SHA256,
        "audit_verdict": "SEED_AUDIT_FAIL",
        "audit_document": "docs/soma-journal/SOMACLEANROOM_V0_1_AUDIT_2026-12-21.md",
        "migration_rule": "v0.1 files were read only; v0.2 is new, separately "
                          "hashed, and never edits v0.1 in place",
    }
    new_document["previous_versions"] = {"v0.1": new_document["supersedes"]}
    new_document["authoring"]["agent_id"] = "somac-cleanroom-v0.2-author"
    new_document["authoring"]["source_basis"] = [
        "the two close-out files permitted for v0",
        "the v0 and v0.1 independent audit documents",
        "the author's own immutable v0/v0.1 seed files",
        "the 10 old Soma task-bank JSON files, read solely for the directed "
        "v0.2 full old-bank overlap check",
    ]
    new_document["authoring"]["clean_room_attestation"] = (
        "v0.2 is a revision of this author's own immutable v0.1 seed. For this "
        "revision the author was explicitly directed by the lead to run a full "
        "old-bank overlap check, so it read the ten named old task-bank JSON "
        "files for that check and no prompt-spec generator, prior result log, "
        "or candidate answer. No candidate model, GPU, or capability trial was run."
    )
    new_document["seed"] = {
        "authoring_nonce_hex": AUTHORING_NONCE_HEX,
        "test_rng_seed_hex": TEST_RNG_SEED_HEX,
        "created_utc": CREATED_UTC,
        "task_order": "frozen list order, 1..16",
        "test_rng_rule": (
            "For each task id, seed = first 16 bytes of SHA-256("
            "\"somac-v0.2|\" + test_rng_seed_hex + \"|\" + task_id), "
            "interpreted big-endian; use Python random.Random(seed)."
        ),
    }
    new_document["v01_audit_resolutions"] = {
        "B-01": {
            "status": "fixed",
            "finding": "scr_histogram_max_rectangle duplicated old "
                       "cl02_fresh_dev_qs_03 / max_hist_rect_area_i64",
            "change": "histogram identity retired from the active 16; replaced "
                      "by scr_matrix_chain_min_ops (ordered matrix-chain scalar "
                      "multiplication minimum), with fresh prompt/reference and "
                      "two independent oracles",
            "old_corpus_record": "cl02_fresh_tasks.json :: cl02_fresh_dev_qs_03 "
                                 "(symbol max_hist_rect_area_i64)",
            "overlap_check_required": "full 10-bank comparison for all 16 active "
                                      "tasks including cl02_fresh_tasks.json",
        },
        "N-01": {
            "status": "fixed-by-removal",
            "finding": "histogram prompt said width = count * height",
            "change": "blocked histogram prompt is not in v0.2; its identity is "
                      "retired. No ambiguous histogram wording remains.",
        },
        "oracle-independence": {
            "status": "retained from v0.1",
            "note": "merge A DSU, schedule B start-sorted suffix DP, edit B "
                    "memo-free alignment; v0.2 matrix-chain also has three "
                    "different implementations (interval DP, memo recursion, "
                    "exhaustive parenthesizations), not a copied table layout",
        },
        "protocol": {
            "status": "retained from v0.1, unchanged except version paths",
            "note": "anchor/correctness rule, 4 strong mutants, G4a/G4b, "
                    "identity/leak controls, submission format/time, G0 hash "
                    "window all remain; see SOMACLEANROOM_V02_PROTOCOL.md",
        },
        "caveats": [
            "No new independent audit has occurred yet.",
            "The full old-bank overlap check is an automated retrieval plus "
            "source review by the author; it must be independently re-audited.",
            "No model-independent reviewer or candidate run exists; G0 STOP.",
        ],
    }
    new_document["retired_tasks_from_v01"] = [
        {
            "id": "scr_histogram_max_rectangle",
            "class": "exact old-bank problem-identity duplicate",
            "old_match": "cl02_fresh_tasks.json :: cl02_fresh_dev_qs_03 / "
                         "max_hist_rect_area_i64",
            "replacement": "scr_matrix_chain_min_ops",
            "audit_finding": "v0.1 re-audit B-01",
        }
    ]
    new_document["overlap_audit"] = {
        "status": "required-before-scoring; v0.2 report generated separately",
        "old_bank_files": [
            "succession_v0_tasks.json", "succession_v01_tasks.json",
            "succession_v02_tasks.json", "cl02_fresh_tasks.json",
            "cc_graph_fresh_tasks.json", "somaboundary_v0_tasks.json",
            "somawitness_v0_trial_tasks.json",
            "somawitness_v0_1_trial_tasks.json",
            "somasynth_v0_1_fresh_tasks.json", "somasynth_v0_2_tasks.json",
        ],
        "old_task_records": 506,
        "old_distinct_prompts": 391,
        "report_artifacts": [
            "somac_v02_overlap_check.py",
            "somac_v02_overlap_check.json",
            "somac_v02_overlap_check.md",
        ],
        "scope": "all 16 v0.2 active tasks, including cl02_fresh_tasks.json",
        "cannot_prove_semantic_novelty": "the report classifies retrieved "
            "nearest old tasks; fresh independent re-audit remains required",
    }
    new_document["freeze"] = {"task_record_sha256": task_hashes}
    new_document["tasks"] = tasks
    new_document["task_count"] = len(tasks)
    raw = json.dumps(new_document, indent=2, ensure_ascii=False) + "\n"
    out = HERE / "somac_v02_tasks.json"
    out.write_text(raw, encoding="utf-8")
    print(f"wrote {out} ({len(raw.encode('utf-8'))} bytes, {len(tasks)} tasks)")
    for task in tasks:
        print(f"{task_hashes[task['id']]}  {task['id']}")


if __name__ == "__main__":
    main()

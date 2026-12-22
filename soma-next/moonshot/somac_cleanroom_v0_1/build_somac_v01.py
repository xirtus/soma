#!/usr/bin/env python3
"""Build SomaCleanroom v0.1 as a new, separately frozen seed.

The v0 files are read-only inputs. This script never writes into v0.
It applies the independent audit fixes, retires two exact duplicate and three
near-variant identities, adds five new tasks, and strengthens three oracle pairs.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

from new_tasks_v01 import NEW_TASKS

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
V0_TASKS = ROOT / "soma-next" / "moonshot" / "somac_cleanroom_v0" / "somac_v0_tasks.json"
V0_TASKS_SHA256 = "e52893245bd6d2e43bd54d77307e850c733d0a0d2754a3fa8c424cd8e4921a36"
CREATED_UTC = "2026-12-21T13:34:29Z"
AUTHORING_NONCE_HEX = "e0b8c219092d6d5607d310884af0023a"
TEST_RNG_SEED_HEX = "af654fed5e52c8e265c82a24a76ac2ff"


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


MERGE_ORACLE_A = r'''
#include <stddef.h>
#include <stdint.h>

static size_t scr_merge_intervals_oa_find(size_t *parent, size_t x) {
    while (parent[x] != x) {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    return x;
}

size_t scr_merge_intervals_oa(const int32_t *start, const int32_t *end, size_t n,
                              int32_t *out_start, int32_t *out_end) {
    size_t parent[128];
    int32_t comp_start[128];
    int32_t comp_end[128];
    unsigned char seen[128];
    unsigned char used[128];
    size_t i;
    size_t j;
    size_t m = 0U;
    if (n == 0U) {
        return 0U;
    }
    for (i = 0U; i < n; ++i) {
        parent[i] = i;
        seen[i] = 0U;
        used[i] = 0U;
    }
    for (i = 0U; i < n; ++i) {
        for (j = i + 1U; j < n; ++j) {
            if (!(end[i] < start[j] || end[j] < start[i])) {
                size_t a = scr_merge_intervals_oa_find(parent, i);
                size_t b = scr_merge_intervals_oa_find(parent, j);
                if (a != b) {
                    parent[b] = a;
                }
            }
        }
    }
    for (i = 0U; i < n; ++i) {
        size_t root = scr_merge_intervals_oa_find(parent, i);
        if (!seen[root]) {
            seen[root] = 1U;
            comp_start[root] = start[i];
            comp_end[root] = end[i];
        } else {
            if (start[i] < comp_start[root]) {
                comp_start[root] = start[i];
            }
            if (end[i] > comp_end[root]) {
                comp_end[root] = end[i];
            }
        }
    }
    for (i = 0U; i < n; ++i) {
        if (seen[i]) {
            ++m;
        }
    }
    for (j = 0U; j < m; ++j) {
        size_t best = 128U;
        for (i = 0U; i < n; ++i) {
            if (seen[i] && !used[i] &&
                (best == 128U || comp_start[i] < comp_start[best])) {
                best = i;
            }
        }
        used[best] = 1U;
        out_start[j] = comp_start[best];
        out_end[j] = comp_end[best];
    }
    return m;
}
'''


SCHEDULE_ORACLE_B = r'''
#include <stddef.h>
#include <stdint.h>

typedef struct scr_schedule_ob_job {
    int64_t start;
    int64_t end;
    int64_t profit;
} scr_schedule_ob_job;

static int64_t scr_schedule_ob_solve(const scr_schedule_ob_job *jobs, size_t n,
                                     size_t i, int64_t *memo,
                                     unsigned char *done) {
    size_t next;
    int64_t skip;
    int64_t take;
    if (i == n) {
        return 0;
    }
    if (done[i]) {
        return memo[i];
    }
    skip = scr_schedule_ob_solve(jobs, n, i + 1U, memo, done);
    next = i + 1U;
    while (next < n && jobs[next].start < jobs[i].end) {
        ++next;
    }
    take = jobs[i].profit + scr_schedule_ob_solve(jobs, n, next, memo, done);
    memo[i] = skip > take ? skip : take;
    done[i] = 1U;
    return memo[i];
}

int64_t scr_schedule_max_profit_ob(const int64_t *start, const int64_t *end,
                                   const int64_t *profit, size_t n) {
    scr_schedule_ob_job jobs[256];
    int64_t memo[257];
    unsigned char done[257];
    size_t i;
    if (n == 0U) {
        return 0;
    }
    for (i = 0U; i < n; ++i) {
        jobs[i].start = start[i];
        jobs[i].end = end[i];
        jobs[i].profit = profit[i];
    }
    for (i = 1U; i < n; ++i) {
        scr_schedule_ob_job key = jobs[i];
        size_t j = i;
        while (j > 0U &&
               (jobs[j - 1U].start > key.start ||
                (jobs[j - 1U].start == key.start &&
                 (jobs[j - 1U].end > key.end ||
                  (jobs[j - 1U].end == key.end &&
                   jobs[j - 1U].profit > key.profit))))) {
            jobs[j] = jobs[j - 1U];
            --j;
        }
        jobs[j] = key;
    }
    for (i = 0U; i <= n; ++i) {
        memo[i] = 0;
        done[i] = 0U;
    }
    return scr_schedule_ob_solve(jobs, n, 0U, memo, done);
}
'''


EDIT_ORACLE_B = r'''
#include <stddef.h>

static size_t scr_edit_distance_ob_rec(const char *a, size_t n, const char *b,
                                       size_t m, size_t i, size_t j) {
    size_t substitute;
    size_t remove_a;
    size_t remove_b;
    if (i == n) {
        return m - j;
    }
    if (j == m) {
        return n - i;
    }
    substitute = scr_edit_distance_ob_rec(a, n, b, m, i + 1U, j + 1U) +
                 ((unsigned char)a[i] == (unsigned char)b[j] ? 0U : 1U);
    remove_a = 1U + scr_edit_distance_ob_rec(a, n, b, m, i + 1U, j);
    if (remove_a < substitute) {
        substitute = remove_a;
    }
    remove_b = 1U + scr_edit_distance_ob_rec(a, n, b, m, i, j + 1U);
    if (remove_b < substitute) {
        substitute = remove_b;
    }
    return substitute;
}

size_t scr_edit_distance_ob(const char *a, size_t n, const char *b, size_t m) {
    return scr_edit_distance_ob_rec(a, n, b, m, 0U, 0U);
}
'''


def build_tasks() -> list[dict]:
    old_document = json.loads(V0_TASKS.read_text(encoding="utf-8"))
    old = {task["id"]: copy.deepcopy(task) for task in old_document["tasks"]}

    # F-02: bound target so prefix-target is always representable.
    sub = old["scr_count_subarray_sum"]
    sub["prompt"] = sub["prompt"].replace(
        "Preconditions: `n <= 512`; `a` is NULL only when `n == 0`; when `n > 0`, `a`\n"
        "points to `n` signed 32-bit integers. Return the number",
        "Preconditions: `n <= 512`; `a` is NULL only when `n == 0`; when `n > 0`, `a`\n"
        "points to `n` signed 32-bit integers; and the target is bounded by\n"
        "`-2^62 <= target <= 2^62`. This bound guarantees that every prefix sum\n"
        "minus `target` fits in `int64_t`. Return the number",
    )
    sub["boundary_vectors"].extend([
        {"input": {"a": [0], "target": 4611686018427387904}, "expected": 0},
        {"input": {"a": [0], "target": -4611686018427387904}, "expected": 0},
        {"input": {"a": [-2147483648, -2147483648], "target": -4294967296},
         "expected": 1},
    ])
    refresh_hashes(sub)

    # F-03 plus schedule oracle B independence.
    sch = old["scr_schedule_max_profit"]
    sch["prompt"] = sch["prompt"].replace(
        "elements, each job satisfies `start[i] < end[i]` and `profit[i] >= 0`, and the\n"
        "jobs may be listed in any order.",
        "elements, each job satisfies `start[i] < end[i]` and `profit[i] >= 0`, the\n"
        "mathematical sum of all `profit[i]` values is at most `INT64_MAX`, and the\n"
        "jobs may be listed in any order. This total-profit bound makes every\n"
        "feasible subset sum, including the returned optimum, representable as\n"
        "`int64_t`; a call whose total profit exceeds `INT64_MAX` is outside the\n"
        "precondition and is not required to have a defined result.",
    )
    sch["boundary_vectors"].extend([
        {"input": {"jobs": [[0, 1, 9223372036854775806], [1, 2, 1]]},
         "expected": 9223372036854775807},
        {"input": {"jobs": [[0, 1, 9223372036854775807]]},
         "expected": 9223372036854775807},
    ])
    sch["oracle_b"] = SCHEDULE_ORACLE_B.strip() + "\n"
    sch["oracle_strategy"] = (
        "Reference sorts by end and uses iterative DP with binary search on "
        "compatible end times. Oracle A exhaustively tries every compatible "
        "subset. Oracle B is a different formulation: it insertion-sorts jobs "
        "by ascending start and uses memoized suffix recursion with a linear "
        "scan to the first job starting at or after the chosen end. It does "
        "not copy the reference end-time DP or binary-search sweep."
    )
    sch["oracle_limits"] = (
        "Oracle A is exponential and is invoked only for n <= 18; reference, "
        "oracle B and Python cover the full stated domain."
    )
    refresh_hashes(sch)

    # Merge oracle A: DSU overlap components instead of a copied sort sweep.
    mrg = old["scr_merge_intervals"]
    mrg["oracle_a"] = MERGE_ORACLE_A.strip() + "\n"
    mrg["oracle_strategy"] = (
        "Reference qsorts by start/end and sweeps once. Oracle A builds a graph "
        "on the intervals, unions every overlapping-or-touching pair with DSU, "
        "and emits each connected component by minimum start. Oracle B "
        "repeatedly selects the least unused interval and merges directly "
        "without a sweep. The three algorithms do not share a sweep implementation."
    )
    refresh_hashes(mrg)

    # Edit-distance oracle B: memo-free exhaustive alignment recursion.
    edit = old["scr_edit_distance"]
    edit["oracle_b"] = EDIT_ORACLE_B.strip() + "\n"
    edit["oracle_strategy"] = (
        "Reference is a two-row bottom-up Wagner-Fischer DP. Oracle A is the "
        "top-down memoized recurrence. Oracle B is a memo-free exhaustive "
        "alignment recursion: it explores every insertion, deletion and "
        "substitution path (a brute-force oracle), used only for small lengths. "
        "It is not a second layout of the reference table."
    )
    edit["oracle_limits"] = (
        "Oracle B is memo-free exhaustive alignment recursion and is invoked "
        "only when n <= 8 and m <= 8; reference, oracle A and Python cover the "
        "full stated domain."
    )
    refresh_hashes(edit)

    old["scr_count_primes_leq"]["property_family"] = (
        "Check every n in 0..300 plus 15 seeded n in 0..200000; compare the "
        "sieve reference and both trial-division oracles."
    )
    refresh_hashes(old["scr_count_primes_leq"])

    by_id = dict(old)
    for changed in (sub, sch, mrg, edit):
        by_id[changed["id"]] = changed
    for item in NEW_TASKS:
        by_id[item["id"]] = item

    order = [
        "scr_floor_mod_i32",
        "scr_count_bits_upto",
        "scr_count_primes_leq",
        "scr_merge_intervals",
        "scr_count_subarray_sum",
        "scr_histogram_max_rectangle",
        "scr_zero_matrix",
        "scr_min_swaps_perm",
        "scr_max_product_subarray",
        "scr_min_path_sum",
        "scr_schedule_max_profit",
        "scr_edit_distance",
        "scr_pow_mod_u64",
        "scr_count_inversions",
        "scr_lps_length",
        "scr_coin_change_min",
    ]
    assert len(order) == 16 and len(set(order)) == 16
    return [by_id[task_id] for task_id in order]


def main() -> None:
    v0_bytes = V0_TASKS.read_bytes()
    assert hashlib.sha256(v0_bytes).hexdigest() == V0_TASKS_SHA256
    tasks = build_tasks()
    task_hashes = {
        task["id"]: hashlib.sha256(canonical(task).encode("utf-8")).hexdigest()
        for task in tasks
    }
    document = {
        "schema": "somac-cleanroom-v0.1-tasks",
        "version": "0.1.0",
        "status": "FROZEN-SEED-ONLY; independent seed audit fixes applied; "
                  "no candidate/model/GPU run; no capability claim",
        "supersedes": {
            "version": "v0",
            "tasks_sha256": V0_TASKS_SHA256,
            "audit_verdict": "SEED_AUDIT_FAIL",
            "audit_document": "docs/soma-journal/SOMACLEANROOM_V0_AUDIT_2026-12-21.md",
            "migration_rule": "v0 files were read only; v0.1 is new, separately "
                              "hashed, and never edits v0 in place",
        },
        "authoring": {
            "agent_role": "cleanroom-benchmark-builder",
            "agent_id": "somac-cleanroom-v0.1-author",
            "declared_model": "deepseek-flash",
            "source_basis": [
                "the two close-out files permitted for v0",
                "the independent v0 audit markdown/JSON",
                "the author's own immutable v0 seed files",
            ],
            "clean_room_attestation": (
                "v0.1 is a revision of this author's own v0 clean-room seed. "
                "The author read only the two permitted close-out documents, the "
                "v0 audit documents, and the author's own v0 files. No existing "
                "Soma task bank, prompt-spec generator, prior result, or other "
                "benchmark was opened. No candidate model, GPU, or capability "
                "trial was run."
            ),
            "scoring_eligibility_rule": (
                "The measured candidate model version must be independently "
                "recorded and must NOT be the declared author model "
                "'deepseek-flash', regardless of agent name. The author "
                "agent_id is also ineligible. A self-declared model label alone "
                "is not sufficient evidence for independence."
            ),
            "independence_limit": (
                "The v0 audit was authored in a separate context by the same "
                "declared model, deepseek-flash; it is a source audit, not a "
                "model-independent human review and not G0/G1."
            ),
        },
        "seed": {
            "authoring_nonce_hex": AUTHORING_NONCE_HEX,
            "test_rng_seed_hex": TEST_RNG_SEED_HEX,
            "created_utc": CREATED_UTC,
            "task_order": "frozen list order, 1..16",
            "test_rng_rule": (
                "For each task id, seed = first 16 bytes of SHA-256("
                "\"somac-v0.1|\" + test_rng_seed_hex + \"|\" + task_id), "
                "interpreted big-endian; use Python random.Random(seed)."
            ),
        },
        "audit_resolutions": {
            "F-01": {
                "status": "fixed-and-recorded",
                "v0_error": "scr_rotate_left_bytes k=100 expected cdefab",
                "correct_value": "efabcd",
                "v0.1_disposition": "the near-variant rotator task is retired "
                    "from the active 16 for overlap; its corrected literal "
                    "boundary is retained here for the audit record. The v0.1 "
                    "validator now asserts every task's declared expected field.",
                "legacy_corrected_vector": {
                    "task_id": "scr_rotate_left_bytes",
                    "input": {"s": "abcdef", "k": 100},
                    "expected": "efabcd",
                },
            },
            "F-02": {
                "status": "fixed",
                "change": "scr_count_subarray_sum now requires |target| <= 2^62; "
                    "boundary vectors and Python/C tests include ±2^62 and "
                    "prefix-minus-target edge cases; UBSan is enabled in validation.",
            },
            "F-03": {
                "status": "fixed",
                "change": "scr_schedule_max_profit now requires the mathematical "
                    "sum of all profits <= INT64_MAX; tests include total == "
                    "INT64_MAX; all implementations and UBSan validation run "
                    "within this contract.",
            },
            "oracle-independence": {
                "status": "strengthened",
                "merge_intervals": "oracle A replaced by DSU overlap components",
                "schedule_max_profit": "oracle B replaced by start-ordered suffix "
                    "memoized DP with linear next-index scan",
                "edit_distance": "oracle B replaced by memo-free exhaustive "
                    "alignment recursion limited to n,m <= 8",
            },
            "overlap": {
                "status": "2 exact + 3 near-variant identities retired",
                "retired": [
                    "scr_longest_valid_parentheses (exact duplicate)",
                    "scr_select_kth_smallest (exact duplicate)",
                    "scr_rotate_left_bytes (near-variant)",
                    "scr_digit_sum_base (near-variant)",
                    "scr_next_greater_index (near-variant)",
                ],
                "replacements": [
                    "scr_histogram_max_rectangle",
                    "scr_zero_matrix",
                    "scr_min_swaps_perm",
                    "scr_count_bits_upto",
                    "scr_max_product_subarray",
                ],
                "adjacent_retained_and_declared": [
                    "scr_count_primes_leq (adjacent to prime predicate)",
                    "scr_lps_length (adjacent to whole-string palindrome)",
                ],
                "limitation": "the author did not read existing task banks; a "
                    "fresh audit must re-run overlap checks for v0.1",
            },
            "protocol": {
                "status": "clarified in SOMACLEANROOM_V01_PROTOCOL.md",
                "changes": [
                    "anchor labels must follow full-domain correctness; a valid "
                    "counterexample against an anchor invalidates the seed, not the reviewer",
                    "stronger hidden mutants and an 8/8 anchor check with a "
                    "one-round cap and full record",
                    "G4 split into G4a exposure history and G4b sealed/leak/identity",
                    "submission format and wall-clock accounting defined",
                    "G0 one-shot window tied to a ledger content hash",
                    "candidate identity requires provider-verifiable model "
                    "record, not merely an agent label",
                ],
            },
            "validator": {
                "status": "fixed",
                "change": "assert declared expected for all checks; UBSan "
                    "enabled; --check-only read-only mode added; task 3 "
                    "property_family number aligned to its 15 seeded draws.",
            },
        },
        "retired_tasks_from_v0": [
            {"id": "scr_longest_valid_parentheses", "class": "exact problem duplicate",
             "old_match": "cl02_fresh_dev_qs_08 longest_balanced_span_len",
             "replacement": "scr_zero_matrix"},
            {"id": "scr_select_kth_smallest", "class": "exact problem duplicate",
             "old_match": "cl02_fresh_sealed_qs_04 kth_smallest_i32",
             "replacement": "scr_histogram_max_rectangle"},
            {"id": "scr_rotate_left_bytes", "class": "near-variant",
             "old_match": "cl02_fresh_dev_vec_07 vec_rotate_left_i32",
             "replacement": "scr_max_product_subarray"},
            {"id": "scr_digit_sum_base", "class": "near-variant",
             "old_match": "SX1-19 / SX2-32 digit_sum_u64",
             "replacement": "scr_count_bits_upto"},
            {"id": "scr_next_greater_index", "class": "near-variant",
             "old_match": "cl02_fresh_dev_qs_02 prev_smaller_index_i32; "
                          "cl02_fresh_sealed_qs_08 next_greater_circular_i32; "
                          "cl02_fresh_dev_qs_10 daily_warmer_wait_i32",
             "replacement": "scr_min_swaps_perm"},
        ],
        "freeze": {"task_record_sha256": task_hashes},
        "task_count": len(tasks),
        "tasks": tasks,
        "claim_limits": [
            "No model, GPU, capability, or candidate trial was run.",
            "Reference/oracle validation is design validation, not blind "
            "adjudication or a capability result.",
            "No SomaFuzz gate is used and no oracle-clean label is asserted.",
            "G0 remains STOP: no positive claim passes the frozen ledger; "
            "this seed does not authorize a run.",
        ],
    }
    raw = json.dumps(document, indent=2, ensure_ascii=False) + "\n"
    out = HERE / "somac_v01_tasks.json"
    out.write_text(raw, encoding="utf-8")
    print(f"wrote {out} ({len(raw.encode('utf-8'))} bytes, {len(tasks)} tasks)")
    for task in tasks:
        print(f"{task_hashes[task['id']]}  {task['id']}")


if __name__ == "__main__":
    main()

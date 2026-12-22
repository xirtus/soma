#!/usr/bin/env python3
"""Full directed old-bank overlap check for all 16 SomaCleanroom v0.2 tasks.

This is an author-run CPU retrieval + source review check over the ten old
Soma task-bank JSON files named by the audits (506 records, 391 distinct
prompts), including all 40 cl02 fresh tasks.  It is not a model-independent
audit and cannot prove semantic novelty; it produces the evidence for a fresh
audit to check.
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BANKS = ROOT / "soma-next" / "moonshot"
TASKS = HERE / "somac_v02_tasks.json"
OLD_BANK_FILES = [
    "succession_v0_tasks.json", "succession_v01_tasks.json", "succession_v02_tasks.json",
    "cl02_fresh_tasks.json", "cc_graph_fresh_tasks.json",
    "somaboundary_v0_tasks.json", "somawitness_v0_trial_tasks.json",
    "somawitness_v0_1_trial_tasks.json", "somasynth_v0_1_fresh_tasks.json",
    "somasynth_v0_2_tasks.json",
]

# Source-review dispositions after retrieval.  These are author judgements, not
# a proof of novelty; a fresh independent audit must review them again.
REVIEWS = {
 "scr_floor_mod_i32": (
  "Distinct. Canonical nonnegative floor remainder for int64 value and positive int32 modulus. "
  "Old arithmetic helpers floor_avg and ceil_div are different I/O and identities; no old remainder/modulo task was found.",
  ["SB-15/base :: sbi_18fc_ceil_div", "SB-23/base :: sbi_009e_floor_avg"]),
 "scr_count_bits_upto": (
  "Distinct. Cumulative total popcount of every integer 0..n. Old popcount64 returns popcount of one uint64 argument; that is adjacent, not the same problem.",
  ["SX0-09/base :: scc_cbc2_popcount64"]),
 "scr_count_primes_leq": (
  "Distinct/adjacent only. Returns prime count pi(n); old is_prime_u32 returns a primality Boolean. Different output and counting objective.",
  ["SX1-02/base :: scc_18bc_is_prime_u32", "SX2-16/base :: scv2_45c0_is_prime_u32"]),
 "scr_merge_intervals": (
  "Distinct. Merge overlapping/touching closed intervals from arbitrary order. Old merge_sorted_i32 merges already-sorted arrays; no old interval-union task found.",
  ["cl02_fresh_sealed_qs_05 :: merge_sorted_i32"]),
 "scr_count_subarray_sum": (
  "Distinct. Count all nonempty subarrays with a given arbitrary signed sum. Old sum_subarray_min_i64 sums minima and trapped_water_i64 is rain-water; neither counts target sums.",
  ["cl02_fresh_sealed_qs_02 :: sum_subarray_min_i64", "cl02_fresh_dev_qs_09 :: trapped_water_i64"]),
 "scr_matrix_chain_min_ops": (
  "Distinct. Minimum scalar-multiplication cost by parenthesizing an ordered dimension chain. The 506-record corpus has no matrix-chain/parenthesization task and no matching symbol/template; old matrix tasks are different operations.",
  []),
 "scr_zero_matrix": (
  "Distinct. In-place set each original-zero's whole row and column to zero. Old matrix tasks are sums, scaling/addition, rotation, prefix sums; no original-zero propagation/zero-matrix task was found.",
  ["SX1-21/invariant :: scc_712c_matrix_prefix_sum_i64", "SX1-23/base :: scc_e90d_rotate90_cw_i32"]),
 "scr_min_swaps_perm": (
  "Distinct. Minimum arbitrary swaps to sort a permutation (cycle count). Old sort task sorts values; no old permutation-cycle/swap-count task was found.",
  ["SX0-08/base :: scc_eb63_sort_i32"]),
 "scr_max_product_subarray": (
  "Distinct. Maximum nonempty contiguous product with small bounded factors. Old subarray tasks compute minima sums or rain water; no max-product subarray task was found.",
  ["cl02_fresh_sealed_qs_02 :: sum_subarray_min_i64", "cl02_fresh_dev_qs_09 :: trapped_water_i64"]),
 "scr_min_path_sum": (
  "Distinct. Weighted right/down grid path sum with negative weights. Old grid/adjacency tasks compute unweighted path lengths or reachability, not minimum weighted path sum.",
  ["SXG-03/base :: ccgf_eb96_grid_path_len", "SXG-04/base :: ccgf_d27d_path_distance_vertices"]),
 "scr_schedule_max_profit": (
  "Distinct. Weighted interval scheduling maximizing profit over compatible half-open intervals. No old scheduling/interval-profit task was found.",
  []),
 "scr_edit_distance": (
  "Distinct. Levenshtein insertion/deletion/substitution distance over byte strings. No old edit-distance/Levenshtein task was found.",
  []),
 "scr_pow_mod_u64": (
  "Distinct. Modular exponentiation under a safe modulus. Old bit/pow2 helpers are not modular exponentiation; no old pow_mod task was found.",
  []),
 "scr_count_inversions": (
  "Distinct. Count i<j with a[i]>a[j]. No old inversion-count/order-statistics-pair task was found; old selection/sort tasks return values/orders.",
  []),
 "scr_lps_length": (
  "Distinct/adjacent only. Longest palindromic subsequence length; old palindrome_check returns a Boolean for the whole NUL-terminated string. Different output, domain and algorithm.",
  ["SX0-02/base :: scc_3bda_palindrome_check"]),
 "scr_coin_change_min": (
  "Distinct. Unbounded minimum-coin count for exact amount or -1. No old coin-change/denomination task was found.",
  []),
}


def prompt_field(record: dict) -> str:
    return record.get("prompt") or record.get("task_prompt") or record.get("nl_spec") or ""


def symbol_field(record: dict) -> str:
    return (record.get("symbol") or record.get("entry_function") or record.get("fn")
            or record.get("name") or record.get("task_id") or "")


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9_]+", text.lower())


def fivegrams(text: str) -> set[tuple[str, ...]]:
    w = words(text)
    return {tuple(w[i:i + 5]) for i in range(max(0, len(w) - 4))}


def jaccard_tokens(a: str, b: str) -> float:
    aa, bb = set(words(a)), set(words(b))
    return len(aa & bb) / len(aa | bb) if aa | bb else 0.0


def main() -> None:
    document = json.loads(TASKS.read_text(encoding="utf-8"))
    records = []
    per_bank = {}
    for bank in OLD_BANK_FILES:
        data = json.loads((BANKS / bank).read_text(encoding="utf-8"))
        bank_records = data.get("tasks", [])
        per_bank[bank] = len(bank_records)
        for record in bank_records:
            prompt = prompt_field(record)
            if not prompt:
                raise AssertionError(f"empty prompt in {bank}")
            records.append({
                "bank": bank,
                "task_id": str(record.get("task_id", "")),
                "symbol": symbol_field(record),
                "prompt": prompt,
            })
    assert len(records) == 506, len(records)
    assert len({r["prompt"] for r in records}) == 391
    assert per_bank["cl02_fresh_tasks.json"] == 40
    old_texts = {r["prompt"] for r in records}
    old_symbols = {r["symbol"] for r in records}

    results = []
    exact_prompt_hits = 0
    exact_symbol_hits = 0
    for task in document["tasks"]:
        prompt = task["prompt"]
        ng = fivegrams(prompt)
        ranked = []
        for record in records:
            old_ng = fivegrams(record["prompt"])
            containment = len(ng & old_ng) / len(ng) if ng else 0.0
            jac = jaccard_tokens(prompt, record["prompt"])
            ranked.append((containment, jac, record))
        ranked.sort(key=lambda item: (item[0], item[1]), reverse=True)
        top = []
        seen_keys = set()
        for containment, jac, record in ranked:
            key = (record["bank"], record["task_id"], record["symbol"])
            if key in seen_keys:
                continue
            seen_keys.add(key)
            top.append({
                "bank": record["bank"], "task_id": record["task_id"],
                "symbol": record["symbol"],
                "fivegram_containment": round(containment, 6),
                "token_jaccard": round(jac, 6),
            })
            if len(top) == 3:
                break
        prompt_hit = prompt in old_texts
        symbol_hit = task["reference_entry"] in old_symbols
        exact_prompt_hits += int(prompt_hit)
        exact_symbol_hits += int(symbol_hit)
        rationale, adjacent = REVIEWS[task["id"]]
        results.append({
            "task_id": task["id"],
            "records_compared": len(records),
            "distinct_old_prompts_compared": len(old_texts),
            "cl02_records_compared": 40,
            "exact_prompt_match": prompt_hit,
            "exact_symbol_match": symbol_hit,
            "max_fivegram_containment": top[0]["fivegram_containment"] if top else 0.0,
            "lexical_top3": top,
            "semantic_review_verdict": "DISTINCT" if task["id"] != "scr_histogram_max_rectangle" else "DUPLICATE",
            "semantic_review_rationale": rationale,
            "nearest_topical_old_task_ids": adjacent,
        })
    verdict_counts = {}
    for row in results:
        verdict_counts[row["semantic_review_verdict"]] = verdict_counts.get(row["semantic_review_verdict"], 0) + 1
    blocked_old = [r for r in records if r["symbol"] == "max_hist_rect_area_i64"]
    active_ids = {task["id"] for task in document["tasks"]}
    report = {
        "schema": "somac-cleanroom-v0.2-overlap-check",
        "recorded_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "scope": "full directed old-bank overlap check for all 16 active v0.2 tasks, including cl02_fresh_tasks.json",
        "tasks_sha256": hashlib.sha256(TASKS.read_bytes()).hexdigest(),
        "old_bank_files": OLD_BANK_FILES,
        "old_records_scanned": len(records),
        "old_distinct_prompts_scanned": len(old_texts),
        "old_records_by_bank": per_bank,
        "cl02_records_scanned": per_bank["cl02_fresh_tasks.json"],
        "blocked_v01_histogram_active": "scr_histogram_max_rectangle" in active_ids,
        "blocked_old_histogram_record_count": len(blocked_old),
        "blocked_old_histogram_examples": [
            {"bank": r["bank"], "task_id": r["task_id"], "symbol": r["symbol"],
             "prompt": r["prompt"]} for r in blocked_old[:4]
        ],
        "hits": {
            "exact_prompt_matches": exact_prompt_hits,
            "exact_entry_symbol_matches": exact_symbol_hits,
            "semantic_duplicate_tasks": verdict_counts.get("DUPLICATE", 0),
            "semantic_distinct_tasks": verdict_counts.get("DISTINCT", 0),
            "all_16_compared": len(results) == 16,
        },
        "per_task": results,
        "method": (
            "Loaded all 506 records from the ten audit-named bank files. For each active task: "
            "exact prompt/symbol comparison, 5-word-shingle containment and token Jaccard retrieval "
            "over all 506 records, then source-level problem-identity review of the candidate and "
            "the topically adjacent records. The author review is not an independent audit."
        ),
        "limitations": [
            "Automated lexical similarity cannot prove semantic novelty; manual source review "
            "is author-shared and needs independent confirmation.",
            "This covers only the ten named old-bank JSON files, not any unlisted artifact.",
            "No candidate/model/GPU run; no capability claim; G0 remains STOP.",
        ],
    }
    out_json = HERE / "somac_v02_overlap_check.json"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report["hits"], indent=2))
    print("max max_fivegram_containment", max(r["max_fivegram_containment"] for r in results))
    for row in results:
        print(f"{row['semantic_review_verdict']:8} {row['task_id']:30} "
              f"max5={row['max_fivegram_containment']:.4f}")
    assert report["hits"]["all_16_compared"]
    assert report["hits"]["exact_prompt_matches"] == 0
    assert report["hits"]["exact_entry_symbol_matches"] == 0
    assert report["hits"]["semantic_duplicate_tasks"] == 0
    assert report["blocked_v01_histogram_active"] is False
    assert report["blocked_old_histogram_record_count"] >= 1


if __name__ == "__main__":
    main()

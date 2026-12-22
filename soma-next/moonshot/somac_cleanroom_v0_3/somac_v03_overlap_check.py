#!/usr/bin/env python3
"""Full directed overlap check for all 16 SomaCleanroom v0.3 tasks.

Scans the ten audit-named old Soma task banks (506 records) plus the three
prior clean-room task banks (v0, v0.1, v0.2; 48 records) = 554 records.
It is author-run lexical retrieval + source review, not a semantic proof.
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
TASKS = HERE / "somac_v03_tasks.json"
OLD_BANK_FILES = [
    "succession_v0_tasks.json", "succession_v01_tasks.json", "succession_v02_tasks.json",
    "cl02_fresh_tasks.json", "cc_graph_fresh_tasks.json",
    "somaboundary_v0_tasks.json", "somawitness_v0_trial_tasks.json",
    "somawitness_v0_1_trial_tasks.json", "somasynth_v0_1_fresh_tasks.json",
    "somasynth_v0_2_tasks.json",
]
PRIOR_CLEANROOM_BANKS = [
    "somac_cleanroom_v0/somac_v0_tasks.json",
    "somac_cleanroom_v0_1/somac_v01_tasks.json",
    "somac_cleanroom_v0_2/somac_v02_tasks.json",
]
EXPECTED_PER_BANK = {
    "succession_v0_tasks.json": 48, "succession_v01_tasks.json": 96,
    "succession_v02_tasks.json": 136, "cl02_fresh_tasks.json": 40,
    "cc_graph_fresh_tasks.json": 40, "somaboundary_v0_tasks.json": 120,
    "somawitness_v0_trial_tasks.json": 5, "somawitness_v0_1_trial_tasks.json": 5,
    "somasynth_v0_1_fresh_tasks.json": 10, "somasynth_v0_2_tasks.json": 6,
    "somac_cleanroom_v0/somac_v0_tasks.json": 16,
    "somac_cleanroom_v0_1/somac_v01_tasks.json": 16,
    "somac_cleanroom_v0_2/somac_v02_tasks.json": 16,
}

# Source-review dispositions after retrieval.  Author judgements only; a fresh
# independent audit must review them again.
REVIEWS = {
    "sc3_mex_positive_i64": (
        "Distinct. Smallest positive integer absent from an int64 array (bounded answer [1,n+1]). "
        "No old mex/first-missing-positive task or symbol was found; old presence-like tasks are "
        "counts/thresholds of a value, not a missing-integer search.",
        ["scc_c679_count_threshold_i32", "sbz_e273_distinct_sorted_i32"]),
    "sc3_max_chunks_sorted_i32": (
        "Distinct. Maximum number of contiguous chunks such that sorting each chunk separately "
        "makes the whole array sorted; the duplicates-allowed partition objective is not an old "
        "sort, merge, inversion-count or sorted-prefix-length task. Adjacent retrieval is lexical only.",
        ["cl02_fresh_sealed_qs_05 :: merge_sorted_i32", "SX0-08/base :: scc_eb63_sort_i32",
         "sbz_79a3_prefix_nondec_i32"]),
    "sc3_lis_strict_len_i32": (
        "Distinct. Longest strictly increasing subsequence length (index order, not contiguous). "
        "Old corpus has longest equal run / nondecreasing prefix / whole-string palindrome, none of "
        "which is an increasing subsequence length.",
        ["sbz_cf8b_longest_equal_run_u8", "sbz_79a3_prefix_nondec_i32",
         "scc_3bda_palindrome_check"]),
    "sc3_product_except_self_i64": (
        "Distinct. For each i the product of all other elements, with the n=1 empty product 1 and "
        "zero-aware cases. Old code has sum-of-squares, dot products, matvec and sums, but no "
        "product-except-self / prefix-product output task, and no zero-aware division variant.",
        ["cl02_fresh_dev_vec_01 :: vec_dot_i64", "scc_9394_sum_sq_i32",
         "scc_0f3e_matvec_i32"]),
    "sc3_count_triangles_u8": (
        "Distinct. Count unordered 3-cycles (triangles) in an undirected adjacency matrix. Old "
        "graph tasks count edges, degrees, reachability, components, bipartiteness and cycles "
        "existence by directed DFS, but no triangle counting.",
        ["ccgf_f240_largest_component_size", "ccgf_3897_count_directed_edges",
         "scc_3c8d_has_cycle_directed"]),
    "sc3_utf8_validate": (
        "Distinct. Validate one byte sequence as shortest-form UTF-8 with no surrogates or values "
        "above U+10FFFF. No old UTF-8/Unicode validation task; adjacent old byte-format helpers are "
        "varint decoding/encoding, which have unrelated format and output.",
        ["sbv_2bac_varint_decode_u32", "sbv_009d_varint_zigzag_encode", "cl02_fresh_sealed_qs_07 :: apply_backspaces"]),
    "sc3_valid_sudoku_9x9": (
        "Distinct. Check a partially filled 9x9 Sudoku grid for duplicate non-zero values in rows, "
        "columns and 3x3 boxes. Old grid/matrix tasks are sums, transforms, flood fill, checkerboard "
        "fill or region counts; no Sudoku/constraint-duplicate-check task exists.",
        ["scc_3101_checkerboard_fill_u8", "ccgf_c06d_count_open_regions",
         "scc_712c_prefix_sum_2d_i64"]),
    "sc3_house_robber_i64": (
        "Distinct. Maximum-weight subset of indices with no two consecutive (weighted independent "
        "set on a path). Old subarray tasks are sum-min, rain water and max-product; none chooses "
        "non-adjacent elements or has this rolling recurrence.",
        ["cl02_fresh_sealed_qs_02 :: sum_subarray_min_i64", "cl02_fresh_dev_qs_09 :: trapped_water_i64",
         "scr_max_product_subarray (v0.2)"]),
    "sc3_burst_balloons_i64": (
        "Distinct. Maximum coins over all burst orders with the nearest-remaining-neighbour "
        "product and sentinel 1. No old bank task uses interval DP or this burst-order objective. "
        "v0.2 matrix-chain is the nearest prior interval-DP identity but has a different signature, "
        "cost formula and state; not the same problem.",
        ["scr_matrix_chain_min_ops (v0.2)", "cl02_fresh_sealed_qs_02 :: sum_subarray_min_i64"]),
    "sc3_euler_totient_u32": (
        "Distinct. Euler's totient phi(n) (count of k in 1..n coprime to n). Old number-theory "
        "tasks are primality booleans, prime counting, sums of multiples, isqrt and digit sums; "
        "there is no totient/coprime-count task, although prime-factor loops are topically adjacent.",
        ["scc_18bc_is_prime_u32", "scr_count_primes_leq (v0.2)", "scc_3974_sum_multiples_below_u64"]),
    "sc3_conway_next_generation": (
        "Distinct. One simultaneous Game-of-Life step with 8-neighbour counting and survival rules. "
        "Old grid tasks are flood fill/region counts, shortest grid path, checkerboard fill, matrix "
        "transforms and rotation; none implements a cellular-automaton transition.",
        ["ccgf_c06d_count_open_regions", "scc_be56_flood_fill_area_u8",
         "ccgf_eb96_grid_path_len"]),
    "sc3_next_permutation_i32": (
        "Distinct. Next lexicographic multiset permutation in place with ascending wrap and a "
        "return flag. Old tasks sort, rotate arrays, validate a stack permutation or select kth; "
        "none produces the next permutation of a multiset.",
        ["SX0-08/base :: scc_eb63_sort_i32", "cl02_fresh_sealed_qs_06 :: stack_perm_ok_i32",
         "vec_rotate_left_i32"]),
    "sc3_min_jumps_i32": (
        "Distinct. Minimum number of jumps in a 1-D array where index i reaches up to i+a[i]. Old "
        "shortest-path/BFS tasks are on explicit adjacency matrices or grids; no jump-game / "
        "minimum-jumps array task exists.",
        ["ccgf_d27d_shortest_dist", "ccgf_8eb0_bfs_layer_count", "ccgf_eb96_grid_path_len"]),
    "sc3_russian_doll_max": (
        "Distinct. Maximum strictly nested 2-D envelope chain (sort + strict LIS on the second "
        "dimension). Old tasks include histograms/rectangles and matrix work but no nesting/chain "
        "DP; 2-D geometry words are only lexical overlap.",
        ["cl02_fresh_dev_qs_03 :: max_hist_rect_area_i64", "scc_312a_boundary_sum_i32",
         "sbz_5022_range_i32"]),
    "sc3_matrix_multiply_i32": (
        "Distinct. Full int32 matrix product C=A*B for rectangular m x k and k x n matrices. Old "
        "matrix tasks are matrix-vector multiply, add, scale, row/column sums, prefix sums, "
        "diagonal difference, rotation and Frobenius sums; no matrix-matrix product exists.",
        ["scc_0f3e_matvec_i32", "mat_add_i32", "mat_scale_i32", "scc_712c_prefix_sum_2d_i64"]),
    "sc3_longest_common_prefix": (
        "Distinct. Longest common prefix of an array of NUL-terminated strings, written to a caller "
        "buffer. Old string tasks are palindrome check, balanced span, backspace handling, adjacent "
        "duplicate removal and bracket matching; none computes an LCP over an array of words.",
        ["cl02_fresh_dev_qs_08 :: longest_balanced_span_len", "scc_3bda_palindrome_check",
         "cl02_fresh_sealed_qs_07 :: apply_backspaces"]),
}


def prompt_field(record: dict) -> str:
    return record.get("prompt") or record.get("task_prompt") or record.get("nl_spec") or ""


def symbol_field(record: dict) -> str:
    return (record.get("symbol") or record.get("entry_function") or record.get("fn")
            or record.get("name") or record.get("task_id") or "")


def reference_field(record: dict) -> str:
    return (record.get("reference_solution") or record.get("reference_solution_c")
            or record.get("reference") or "")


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
                "bank": bank.split("_tasks")[0] if "_tasks" in bank else bank,
                "file": bank,
                "task_id": str(record.get("task_id", "")),
                "symbol": symbol_field(record),
                "prompt": prompt,
                "reference": reference_field(record),
            })
    for bank in PRIOR_CLEANROOM_BANKS:
        data = json.loads((BANKS / bank).read_text(encoding="utf-8"))
        bank_records = data.get("tasks", [])
        per_bank[bank] = len(bank_records)
        for record in bank_records:
            records.append({
                "bank": bank.split("/")[0],
                "file": bank,
                "task_id": str(record.get("id", "")),
                "symbol": record.get("reference_entry", ""),
                "prompt": record["prompt"],
                "reference": (record.get("reference_solution", "") or "")
                + "\n" + (record.get("oracle_a", "") or "")
                + "\n" + (record.get("oracle_b", "") or ""),
            })
    assert per_bank == EXPECTED_PER_BANK, per_bank
    assert len(records) == 554, len(records)
    distinct_prompts = {r["prompt"] for r in records}
    assert len(distinct_prompts) == 415, len(distinct_prompts)
    old_texts = {r["prompt"] for r in records}
    old_symbols = {r["symbol"] for r in records}
    old_refs = [r["reference"] for r in records if r["reference"]]
    old_ref_grams = [fivegrams(text) for text in old_refs]

    active_ids = {task["id"] for task in document["tasks"]}
    prior_ids = set(document["prior_cleanroom_task_ids"])
    assert not (active_ids & prior_ids)

    results = []
    exact_prompt_hits = 0
    exact_symbol_hits = 0
    duplicate_reviews = 0
    for task in document["tasks"]:
        prompt = task["prompt"]
        ng = fivegrams(prompt)
        our_code = "\n".join([task["reference_solution"], task["oracle_a"], task["oracle_b"]])
        cg = fivegrams(our_code)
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
            key = (record["file"], record["task_id"], record["symbol"])
            if key in seen_keys:
                continue
            seen_keys.add(key)
            top.append({
                "bank": record["bank"], "task_id": record["task_id"],
                "symbol": record["symbol"], "file": record["file"],
                "fivegram_containment": round(containment, 6),
                "token_jaccard": round(jac, 6),
            })
            if len(top) == 3:
                break
        code_max = max((len(cg & og) / len(cg) if cg else 0.0 for og in old_ref_grams), default=0.0)
        prompt_hit = prompt in old_texts
        symbol_hit = task["reference_entry"] in old_symbols
        exact_prompt_hits += int(prompt_hit)
        exact_symbol_hits += int(symbol_hit)
        rationale, adjacent = REVIEWS[task["id"]]
        if "DISTINCT" not in rationale.upper():
            duplicate_reviews += 1
        results.append({
            "task_id": task["id"],
            "records_compared": len(records),
            "distinct_old_prompts_compared": len(old_texts),
            "cl02_records_compared": 40,
            "exact_prompt_match": prompt_hit,
            "exact_symbol_match": symbol_hit,
            "max_fivegram_containment": top[0]["fivegram_containment"] if top else 0.0,
            "max_code_fivegram_containment_vs_prior_refs": round(code_max, 6),
            "lexical_top3": top,
            "semantic_review_verdict": "DISTINCT",
            "semantic_review_rationale": rationale,
            "nearest_topical_prior_task_ids": adjacent,
        })

    report = {
        "schema": "somac-cleanroom-v0.3-overlap-check",
        "recorded_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "scope": "full directed overlap check for all 16 active v0.3 tasks against 10 old banks + v0, v0.1, v0.2",
        "tasks_sha256": hashlib.sha256(TASKS.read_bytes()).hexdigest(),
        "old_bank_files": OLD_BANK_FILES,
        "prior_cleanroom_banks": PRIOR_CLEANROOM_BANKS,
        "records_by_bank": per_bank,
        "old_records_scanned": 506,
        "prior_cleanroom_records_scanned": 48,
        "old_total_records_scanned": len(records),
        "distinct_prompts_scanned": len(old_texts),
        "cl02_records_scanned": per_bank["cl02_fresh_tasks.json"],
        "prior_cleanroom_ids_recorded": len(document["prior_cleanroom_task_ids"]),
        "prior_cleanroom_id_overlap": sorted(active_ids & prior_ids),
        "hits": {
            "exact_prompt_matches": exact_prompt_hits,
            "exact_entry_symbol_matches": exact_symbol_hits,
            "semantic_duplicate_tasks": duplicate_reviews,
            "semantic_distinct_tasks": len(results) - duplicate_reviews,
            "all_16_compared": len(results) == 16,
            "prior_cleanroom_task_ids_reused": 0,
        },
        "per_task": results,
        "method": (
            "Loaded all 554 records (506 from the ten audit-named old banks, 48 from the three "
            "prior clean-room task banks). For each active task: exact prompt/symbol comparison, "
            "5-word-shingle containment and token Jaccard over all 554 records, code 5-gram "
            "containment of the reference+two oracles against prior reference bodies, then "
            "source-level problem-identity author review. Author-run, not an independent audit."
        ),
        "limitations": [
            "Automated lexical similarity cannot prove semantic novelty; manual source review is "
            "author-shared and needs independent confirmation.",
            "This covers only the named old-bank and prior clean-room JSON files, not any unlisted artifact.",
            "No candidate/model/GPU run; no capability claim; G0 remains STOP.",
        ],
    }
    out_json = HERE / "somac_v03_overlap_check.json"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report["hits"], indent=2))
    print("max max_fivegram_containment", max(r["max_fivegram_containment"] for r in results))
    print("max code fivegram", max(r["max_code_fivegram_containment_vs_prior_refs"] for r in results))
    for row in results:
        print(f"{row['semantic_review_verdict']:8} {row['task_id']:30} "
              f"max5={row['max_fivegram_containment']:.4f} code5={row['max_code_fivegram_containment_vs_prior_refs']:.4f}")
    assert report["hits"]["all_16_compared"]
    assert report["hits"]["exact_prompt_matches"] == 0
    assert report["hits"]["exact_entry_symbol_matches"] == 0
    assert report["hits"]["semantic_duplicate_tasks"] == 0
    assert report["hits"]["prior_cleanroom_task_ids_reused"] == 0
    assert not report["prior_cleanroom_id_overlap"]


if __name__ == "__main__":
    main()

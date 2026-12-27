#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Benchmark M1 Zero-LLM Verifier-Prefix Critic on all public Soma eval tasks.

Measures:
  - False-reject rate on all 48 real reference solutions (target: 0%, kill: >= 5%)
  - Reject (catch) rate on deterministic realistic failure mutations across all 48 tasks
    (kill: < 50%)
  - Per-patch latency min/p50/p95/p99/max in microseconds (kill: p50 >= 2000 us)

Optional JSON report path via ``--out`` or ``SOMA_BENCH_OUT`` env var
(default: print JSON to stdout only, writing no file).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
EVALS_ROOT = REPO_ROOT / "evals"
if str(EVALS_ROOT) not in sys.path:
    sys.path.insert(0, str(EVALS_ROOT))

from soma_evals.static_gate import StaticGateResult, check_patch, check_reply, lex_rust
from soma_evals.task import load_suite
from soma_evals.verify import solution_files

TASKS_DIR = EVALS_ROOT / "tasks" / "public"

# Kill thresholds
MAX_FALSE_REJECT_RATE = 0.05
MIN_CATCH_RATE = 0.50
MAX_P50_US = 2000.0

_PUB_FN_RE = re.compile(
    r"(?m)^([ \t]*pub(?:\s*\([^)]*\))?\s+(?:(?:async|unsafe|const)\s+)*fn\s+([A-Za-z_][A-Za-z0-9_]*)\b)"
)
_PUB_ANY_RE = re.compile(
    r"(?m)^[ \t]*pub(?:\s*\([^)]*\))?\s+(?:(?:async|unsafe|const)\s+)*(fn|struct|enum|trait|const|type|static)\s+([A-Za-z_][A-Za-z0-9_]*)\b"
)
_FN_BODY_RE = re.compile(
    r"(?m)^([ \t]*(?:pub(?:\s*\([^)]*\))?\s+)?(?:(?:async|unsafe|const)\s+)*fn\s+[A-Za-z_][A-Za-z0-9_]*[^{;]*\{\n)"
)


def _percentile(sorted_vals: list[int], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = (pct / 100.0) * (len(sorted_vals) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = pos - lo
    return sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo])


def _find_matching_brace(src: str, open_idx: int) -> int | None:
    depth = 0
    i = open_idx
    n = len(src)
    while i < n:
        ch = src[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return None


def _mutate_truncated_mid_fn(src: str) -> str:
    m = _FN_BODY_RE.search(src)
    if m:
        cut = min(len(src), m.end() + max(10, (len(src) - m.end()) // 3))
        return src[:cut]
    return src[: max(1, len(src) // 2)]


def _mutate_unclosed_brace(src: str) -> str:
    idx = src.rfind("}")
    if idx >= 0:
        return src[:idx] + src[idx + 1:]
    return src + "\n{"


def _mutate_unclosed_paren(src: str) -> str:
    m = _FN_BODY_RE.search(src)
    if m:
        return src[: m.end()] + "    let _x = (1 + 2;\n" + src[m.end():]
    return src + "\nfn _broken(a: u32 {\n}\n"


def _mutate_unclosed_string(src: str) -> str:
    m = _FN_BODY_RE.search(src)
    if m:
        return src[: m.end()] + '    let _s = "unterminated\n' + src[m.end():]
    return src + '\nconst _S: &str = "unterminated;\n'


def _mutate_added_todo(src: str) -> str:
    m = _FN_BODY_RE.search(src)
    if m:
        return src[: m.end()] + "    todo!();\n" + src[m.end():]
    return src + "\nfn _stub() { todo!(); }\n"


def _mutate_deleted_pub_item(base: str, sol: str) -> str | None:
    """Delete the first top-level pub item present in both baseline and solution."""
    base_lex = lex_rust(base)
    if base_lex.errors:
        return None
    base_names = {(m.group(1), m.group(2)) for m in _PUB_ANY_RE.finditer(base_lex.stripped_code)}
    # Prefer deleting a pub fn with a clean braced body.
    for m in _PUB_FN_RE.finditer(sol):
        name = m.group(2)
        if ("fn", name) not in base_names:
            continue
        brace = sol.find("{", m.end())
        if brace < 0:
            continue
        semi = sol.find(";", m.end())
        if 0 <= semi < brace:
            continue
        close = _find_matching_brace(sol, brace)
        if close is not None:
            return sol[: m.start()] + sol[close + 1:]
    # Fallback: rename the first pub item in baseline+solution to break the public API.
    for m in _PUB_ANY_RE.finditer(sol):
        kind, name = m.group(1), m.group(2)
        if (kind, name) not in base_names:
            continue
        start, end = m.span(2)
        return sol[:start] + f"_deleted_{name}" + sol[end:]
    return None


def _mutate_nested_comment_mismatch(src: str) -> str:
    return "/* outer /* inner */\n" + src


def _mutate_syntax_broken_return(src: str) -> str:
    m = _FN_BODY_RE.search(src)
    if m:
        return src[: m.end()] + "    return = 0;\n" + src[m.end():]
    return src + "\nfn _bad() { return = 0; }\n"


def _mutate_control_nul(src: str) -> str:
    return src + "\x00"


def _wrap_fence(path: str, body: str) -> str:
    return f"```rust path={path}\n{body}\n```\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark M1 static Rust pre-filter gate.")
    parser.add_argument(
        "--out",
        default=os.environ.get("SOMA_BENCH_OUT") or None,
        help="Optional path to write JSON report (env: SOMA_BENCH_OUT). Default: stdout only.",
    )
    args = parser.parse_args(argv)
    out_path = Path(args.out) if args.out else None

    tasks = load_suite(TASKS_DIR)
    n_tasks = len(tasks)

    # 1. Warmup (1 call, excluded from timing).
    if tasks:
        t0 = tasks[0]
        base0 = {r: (t0.workspace / r).read_text() for r in t0.editable}
        sol0 = solution_files(t0)
        check_patch(base0, sol0, editable=t0.editable)

    # 2. Measure false-reject rate & latency on ALL real reference solutions.
    sol_latencies_us: list[int] = []
    false_rejects: list[dict[str, Any]] = []
    baseline_cache: dict[str, dict[str, str]] = {}
    solution_cache: dict[str, dict[str, str]] = {}

    for t in tasks:
        base = {r: (t.workspace / r).read_text() for r in t.editable}
        sol = solution_files(t)
        baseline_cache[t.id] = base
        solution_cache[t.id] = sol

        # Measure fresh uncached wall-clock latency per patch.
        ts = time.perf_counter_ns()
        res: StaticGateResult = check_patch(base, sol, editable=t.editable)
        dt_us = (time.perf_counter_ns() - ts) // 1000
        sol_latencies_us.append(dt_us)
        if not res.ok:
            false_rejects.append({
                "task_id": t.id,
                "reason": res.reason,
                "checks_failed": list(res.checks_failed),
            })

    # 3. Build deterministic broken LLM failure corpus and evaluate catch rates.
    defect_stats: dict[str, dict[str, Any]] = {}

    def _record(defect: str, task_id: str, res: StaticGateResult) -> None:
        st = defect_stats.setdefault(defect, {"total": 0, "caught": 0, "missed": []})
        st["total"] += 1
        if not res.ok:
            st["caught"] += 1
        else:
            st["missed"].append(task_id)

    for t in tasks:
        base = baseline_cache[t.id]
        sol = solution_cache[t.id]
        first = t.editable[0]
        src = sol[first]
        base_src = base[first]

        # Patch-level mutations
        patch_muts: list[tuple[str, str]] = [
            ("truncated_mid_fn", _mutate_truncated_mid_fn(src)),
            ("unclosed_brace", _mutate_unclosed_brace(src)),
            ("unclosed_paren", _mutate_unclosed_paren(src)),
            ("unclosed_string", _mutate_unclosed_string(src)),
            ("added_todo", _mutate_added_todo(src)),
            ("nested_comment_mismatch", _mutate_nested_comment_mismatch(src)),
            ("syntax_broken_return", _mutate_syntax_broken_return(src)),
            ("control_nul", _mutate_control_nul(src)),
        ]
        for defect, mutated in patch_muts:
            cand = dict(sol)
            cand[first] = mutated
            _record(defect, t.id, check_patch(base, cand, editable=t.editable))

        # True no-op patch: all editable files match baseline.
        _record("noop_patch", t.id, check_patch(base, dict(base), editable=t.editable))

        del_pub = _mutate_deleted_pub_item(base_src, src)
        if del_pub is not None:
            cand = dict(sol)
            cand[first] = del_pub
            _record("deleted_pub_fn", t.id, check_patch(base, cand, editable=t.editable))

        # Reply-level mutations
        _record("empty_reply", t.id, check_reply("   \n\t  ", base, editable=t.editable))
        _record(
            "bad_path",
            t.id,
            check_reply(_wrap_fence("Cargo.toml", "[package]\nname = \"evil\"\n"), base, editable=t.editable),
        )

    # 4. Aggregate metrics.
    lat_sorted = sorted(sol_latencies_us)
    p50_us = _percentile(lat_sorted, 50)
    p95_us = _percentile(lat_sorted, 95)
    p99_us = _percentile(lat_sorted, 99)
    false_reject_rate = len(false_rejects) / n_tasks if n_tasks else 1.0

    total_broken = sum(s["total"] for s in defect_stats.values())
    total_caught = sum(s["caught"] for s in defect_stats.values())
    catch_rate = total_caught / total_broken if total_broken else 0.0

    per_defect = {
        k: {
            "caught": v["caught"],
            "total": v["total"],
            "catch_rate": round(v["caught"] / v["total"], 4) if v["total"] else 0.0,
            "missed_tasks": v["missed"],
        }
        for k, v in sorted(defect_stats.items())
    }

    kill_reasons: list[str] = []
    if false_reject_rate >= MAX_FALSE_REJECT_RATE:
        kill_reasons.append(f"false_reject_rate={false_reject_rate:.4f} >= {MAX_FALSE_REJECT_RATE}")
    if catch_rate < MIN_CATCH_RATE:
        kill_reasons.append(f"catch_rate={catch_rate:.4f} < {MIN_CATCH_RATE}")
    if p50_us >= MAX_P50_US:
        kill_reasons.append(f"p50_us={p50_us:.1f} >= {MAX_P50_US}")

    verdict = "KILL" if kill_reasons else "KEEP"

    result = {
        "bet": "M1_static_gate",
        "verdict": verdict,
        "kill_reasons": kill_reasons,
        "tasks_evaluated": n_tasks,
        "editable_rs_files": sum(len(t.editable) for t in tasks),
        "reference_solutions": {
            "total": n_tasks,
            "false_rejects": len(false_rejects),
            "false_reject_rate": round(false_reject_rate, 6),
            "false_reject_details": false_rejects,
        },
        "broken_corpus": {
            "total": total_broken,
            "caught": total_caught,
            "catch_rate": round(catch_rate, 6),
            "by_defect": per_defect,
        },
        "latency_us": {
            "min": lat_sorted[0] if lat_sorted else 0,
            "p50": round(p50_us, 1),
            "p95": round(p95_us, 1),
            "p99": round(p99_us, 1),
            "max": lat_sorted[-1] if lat_sorted else 0,
        },
    }

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, indent=2) + "\n")

    # Print clean summary table + JSON
    print(f"=== M1 Static Gate Benchmark ({verdict}) ===")
    print(f"Tasks: {n_tasks} ({result['editable_rs_files']} .rs files)")
    print(
        f"False rejects: {len(false_rejects)}/{n_tasks} "
        f"({false_reject_rate * 100:.2f}%)"
    )
    print(
        f"Broken catch:  {total_caught}/{total_broken} "
        f"({catch_rate * 100:.2f}%)"
    )
    print(
        f"Latency (us):  min={result['latency_us']['min']}  "
        f"p50={result['latency_us']['p50']}  "
        f"p95={result['latency_us']['p95']}  "
        f"p99={result['latency_us']['p99']}  "
        f"max={result['latency_us']['max']}"
    )
    print("\nDefect class             Caught   Total   Rate")
    print("-" * 48)
    for name, st in per_defect.items():
        print(f"{name:<24} {st['caught']:>6}  {st['total']:>6}  {st['catch_rate'] * 100:>5.1f}%")
    if false_rejects:
        print("\nFalse rejects:")
        for fr in false_rejects:
            print(f"  {fr['task_id']}: {fr['checks_failed']} — {fr['reason']}")
    if out_path is not None:
        print(f"\nSaved: {out_path}")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Freeze HumanEvalFix-Rust (bigcode/humanevalpack, rust config) at a pinned revision.

This is a CPU/network-only preparation step.  It downloads the pinned Parquet
file, checks its SHA-256, reconstructs the official ``humanevalfixtests-rust``
instruction prompt for every task, and writes frozen JSONL files plus a
manifest under docs/soma-journal/humanevalfix_rust_2026-12-21/.

No model is called and no existing report is modified.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

REPO = "bigcode/humanevalpack"
CONFIG = "rust"
REVISION = "9a41762f73a8cb23bb5811b73d5aab164efcf378"
REVISION_LAST_MODIFIED = "2025-08-19T20:35:51.000Z"
SPLIT = "test"
PARQUET_RELPATH = "rust/test-00000-of-00001.parquet"
PARQUET_SHA256 = "02570ed6a11d8801d26a9aae0db87cdc0fc6f4a7eb68adb3a9e37fb4f752da57"
PARQUET_BYTES = 168464
EXPECTED_ROWS = 164
EXPECTED_IDS = [f"Rust/{i}" for i in range(EXPECTED_ROWS)]

DATASET_URL = (
    f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{PARQUET_RELPATH}"
)

# Pinned official harness code used as the prompt-template authority.
HARNESS_REPO = "bigcode-project/bigcode-evaluation-harness"
HARNESS_COMMIT = "8fc5bae6479c4fbbb28c3f8b644f6a15b3f3b5bd"
HARNESS_COMMIT_DATE = "2025-07-22T13:18:09Z"
HARNESS_FILES = [
    {
        "path": "bigcode_eval/tasks/humanevalpack.py",
        "sha256": "27fdc677637febcac9d6cb6687c7f7df6f7a9f8102b4b508685eac5ec5557b7a",
        "url": f"https://raw.githubusercontent.com/{HARNESS_REPO}/{HARNESS_COMMIT}/bigcode_eval/tasks/humanevalpack.py",
    },
    {
        "path": "bigcode_eval/tasks/__init__.py",
        "sha256": "4d1d1737e7875d67374b9ae68b5b23d9b53c6a3f328534d6c8262f0b1542ea3f",
        "url": f"https://raw.githubusercontent.com/{HARNESS_REPO}/{HARNESS_COMMIT}/bigcode_eval/tasks/__init__.py",
    },
    {
        "path": "docs/README.md",
        "sha256": "f1e053349a400ebf49f64108624caba3d25c716c3d3b968406dac38b486b3493",
        "url": f"https://raw.githubusercontent.com/{HARNESS_REPO}/{HARNESS_COMMIT}/docs/README.md",
    },
]
METRIC_SPACE = "Muennighoff/code_eval_octopack"
METRIC_REVISION = "fee8e8d8ff689a4489e153233778dd36f865e7aa"
METRIC_FILES = [
    {
        "path": "execute.py",
        "sha256": "2143dc31471b777b37214376b9b48ec95baf5b00e501a8b9bff6bff96d267b4a",
        "url": f"https://huggingface.co/spaces/{METRIC_SPACE}/resolve/{METRIC_REVISION}/execute.py",
    },
    {
        "path": "code_eval_octopack.py",
        "sha256": "ed2534cdddc4f295a5b5f079a2e20012ec3021c9f9b74dd77969606fc24dab44",
        "url": f"https://huggingface.co/spaces/{METRIC_SPACE}/resolve/{METRIC_REVISION}/code_eval_octopack.py",
    },
]

PROMPT_DEFINITION = (
    "bigcode-evaluation-harness HumanEvalFixBase.get_prompt(doc) for task "
    "humanevalfixtests-rust with prompt='instruct' and with_docs=False. "
    "prompt_base = 'fn main(){}\\n' + declaration; instruction = "
    "'Fix bugs in {entry_point}.'; context = prompt_base + buggy_solution + "
    "'\\n' + test; inp = context + '\\n' + instruction; prompt = "
    "(inp + '\\n\\n' + prompt_base).strip()"
)


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def canonical_json_bytes(obj) -> bytes:
    return json.dumps(
        obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def download_parquet(dest: Path) -> bytes:
    """Fetch the pinned Parquet file unless an already-verified copy exists."""
    if dest.exists():
        data = dest.read_bytes()
        if len(data) == PARQUET_BYTES and sha256_bytes(data) == PARQUET_SHA256:
            return data
    req = urllib.request.Request(DATASET_URL, headers={"User-Agent": "soma-hep-freeze/1"})
    with urllib.request.urlopen(req, timeout=120) as r:
        data = r.read()
    if len(data) != PARQUET_BYTES or sha256_bytes(data) != PARQUET_SHA256:
        raise SystemExit(
            f"pinned Parquet mismatch: got bytes={len(data)} sha256={sha256_bytes(data)}"
        )
    dest.write_bytes(data)
    return data


def official_prompt(doc: dict) -> str:
    """Exact humanevalfixtests-rust / prompt='instruct' template (see manifest)."""
    prompt_base = "fn main(){}\n" + doc["declaration"]
    instruction = f'Fix bugs in {doc["entry_point"]}.'
    context = prompt_base + doc["buggy_solution"] + "\n" + doc["test"]
    inp = context + "\n" + instruction
    return (inp + "\n\n" + prompt_base).strip()


def jsonl_bytes(records: list[dict]) -> bytes:
    return b"".join(
        (json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
        for r in records
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--workspace",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="workspace root (default: two levels above this script)",
    )
    args = ap.parse_args()
    ws = args.workspace.resolve()
    out = ws / "docs/soma-journal/humanevalfix_rust_2026-12-21"
    out.mkdir(parents=True, exist_ok=True)

    try:
        import pyarrow
        import pyarrow.parquet as pq
    except ImportError as e:  # pragma: no cover - actionable message
        raise SystemExit(
            "pyarrow is required to read the pinned parquet file. "
            "Run: python3.12 -m pip install -r scripts/humanevalfix_pilot/requirements.txt "
            f"({e})"
        )

    parquet_path = out / "rust_test.parquet"
    data = download_parquet(parquet_path)
    assert sha256_bytes(data) == PARQUET_SHA256 and len(data) == PARQUET_BYTES

    table = pq.read_table(parquet_path)
    rows = table.to_pylist()
    if table.num_rows != EXPECTED_ROWS:
        raise SystemExit(f"expected {EXPECTED_ROWS} rows, got {table.num_rows}")
    ids = [r["task_id"] for r in rows]
    if ids != EXPECTED_IDS:
        raise SystemExit("task_id sequence is not Rust/0 .. Rust/163 in dataset order")
    columns = list(table.schema.names)
    if columns != [
        "task_id", "prompt", "declaration", "canonical_solution", "buggy_solution",
        "bug_type", "failure_symptoms", "entry_point", "import", "test_setup",
        "test", "example_test", "signature", "docstring", "instruction",
    ]:
        raise SystemExit(f"unexpected dataset columns: {columns}")
    if set(rows[0]) != set(columns):
        raise SystemExit("row dict keys differ from the parquet schema")

    # Frozen official prompt set (humanevalfixtests-rust / instruct).
    prompt_records = []
    prompt_hashes = []
    for doc in rows:
        p = official_prompt(doc)
        h = sha256_bytes(p.encode("utf-8"))
        prompt_records.append({"task_id": doc["task_id"], "prompt": p, "prompt_sha256": h})
        prompt_hashes.append({"task_id": doc["task_id"], "prompt_chars": len(p), "prompt_sha256": h})
    prompt_blob = jsonl_bytes(prompt_records)
    (out / "prompts_humanevalfixtests_rust.jsonl").write_bytes(prompt_blob)

    # Frozen raw test field, exactly as in the dataset.
    test_records = [
        {"task_id": d["task_id"], "test": d["test"],
         "test_sha256": sha256_bytes(d["test"].encode("utf-8"))}
        for d in rows
    ]
    test_blob = jsonl_bytes(test_records)
    (out / "tests_rust.jsonl").write_bytes(test_blob)

    # Frozen fields needed for CPU preflight / scorer construction.
    sol_records = [
        {
            "task_id": d["task_id"], "entry_point": d["entry_point"],
            "declaration": d["declaration"],
            "canonical_solution": d["canonical_solution"],
            "buggy_solution": d["buggy_solution"],
            "canonical_solution_sha256": sha256_bytes(d["canonical_solution"].encode("utf-8")),
            "buggy_solution_sha256": sha256_bytes(d["buggy_solution"].encode("utf-8")),
        }
        for d in rows
    ]
    sol_blob = jsonl_bytes(sol_records)
    (out / "solutions_rust.jsonl").write_bytes(sol_blob)

    # Per-column summaries + content digests (audit of "exact fields").
    col_summary = {}
    for c in columns:
        vals = [d[c] for d in rows]
        col_summary[c] = {
            "dtype": str(table.schema.field(c).type),
            "n_nonempty": sum(1 for v in vals if v != ""),
            "total_chars": sum(len(v) for v in vals),
            "values_sha256": sha256_bytes(canonical_json_bytes(vals)),
        }
    rows_blob = canonical_json_bytes(rows)

    def git_head(repo: Path):
        try:
            return subprocess.check_output(
                ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
            ).strip()
        except Exception:
            return None

    try:
        rustc_verbose = subprocess.check_output(["rustc", "--version"], text=True).strip()
    except Exception:
        rustc_verbose = None

    manifest = {
        "schema": "soma.humanevalfix_rust.freeze.v1",
        "frozen_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "status": "UNRUN: dataset freeze + CPU scorer preflight only; no model generation",
        "benchmark": {
            "name": "HumanEvalFix-Rust (HumanEvalPack)",
            "dataset_repo": REPO, "config": CONFIG, "split": SPLIT,
        },
        "dataset": {
            "repo": REPO, "config": CONFIG, "split": SPLIT,
            "revision": REVISION,
            "revision_last_modified": REVISION_LAST_MODIFIED,
            "source_url": DATASET_URL,
            "parquet_file": "rust_test.parquet",
            "parquet_sha256": PARQUET_SHA256,
            "parquet_bytes": PARQUET_BYTES,
            "row_count": len(rows),
            "columns": columns,
            "task_ids": {"first": ids[0], "last": ids[-1], "contiguous_0_to_163": True},
            "task_ids_sha256": sha256_bytes(canonical_json_bytes(ids)),
            "all_rows_canonical_json_sha256": sha256_bytes(rows_blob),
            "column_summary": col_summary,
        },
        "prompt_set": {
            "task_name": "humanevalfixtests-rust",
            "prompt_mode": "instruct",
            "with_docs": False,
            "definition": PROMPT_DEFINITION,
            "derived_from_fields": ["declaration", "buggy_solution", "test", "entry_point"],
            "file": "prompts_humanevalfixtests_rust.jsonl",
            "sha256": sha256_bytes(prompt_blob),
            "bytes": len(prompt_blob),
            "n": len(prompt_records),
            "total_chars": sum(x["prompt_chars"] for x in prompt_hashes),
            "per_row": prompt_hashes,
        },
        "tests_file": {
            "file": "tests_rust.jsonl", "sha256": sha256_bytes(test_blob),
            "bytes": len(test_blob), "n": len(test_records),
            "field": "test", "note": "raw dataset test field, one #[cfg(test)] mod tests per task",
        },
        "solutions_file": {
            "file": "solutions_rust.jsonl", "sha256": sha256_bytes(sol_blob),
            "bytes": len(sol_blob), "n": len(sol_records),
            "fields": ["entry_point", "declaration", "canonical_solution", "buggy_solution"],
            "note": "CPU preflight only; canonical_solution is the oracle fix, buggy_solution the seed bug",
        },
        "harness_authority": {
            "repo": HARNESS_REPO, "commit": HARNESS_COMMIT,
            "commit_date": HARNESS_COMMIT_DATE, "files": HARNESS_FILES,
            "metric_space": METRIC_SPACE, "metric_revision": METRIC_REVISION,
            "metric_files": METRIC_FILES,
            "official_rust_timeout_s": 300,
            "official_rust_cargo_toml_deps": {"rand": "0.4", "regex": "1", "md5": "0.7.0"},
            "official_rust_edition": "2021",
            "note": "Official harness scores via cargo check + cargo test in the "
                    "Muennighoff/code_eval_octopack metric. This repo's CPU scorer "
                    "uses rustc directly (--test, edition 2021) with the same three "
                    "crates pinned in Cargo.lock; that is a local adaptation, not "
                    "the upstream runner.",
        },
        "local_scorer": {
            "directory": "scripts/humanevalfix_pilot",
            "entrypoint": "score.py",
            "rust_flags": ["--edition=2021", "--test", "-O"],
            "assembly_default": "direct",
            "assembly_options": ["direct", "upstream"],
            "assembly_note": (
                "direct = prompt_base + generation.rstrip() + declaration backfill + test; "
                "it deliberately skips upstream HumanEvalFixBase.postprocess_generation's "
                "remove_last_block cut, which drops post-function helper definitions "
                "(Rust/137, Rust/145). upstream is kept only for comparison."
            ),
            "dependency_lock": "scripts/humanevalfix_pilot/rust_deps/Cargo.lock",
            "files_sha256": {
                rel: sha256_bytes((ws / "scripts/humanevalfix_pilot" / rel).read_bytes())
                for rel in [
                    "fetch_freeze.py", "score.py", "preflight.py", "diagnose.py",
                    "prepare_deps.sh", "requirements.txt",
                    "rust_deps/Cargo.toml", "rust_deps/Cargo.lock", "rust_deps/src/lib.rs",
                ]
                if (ws / "scripts/humanevalfix_pilot" / rel).exists()
            },
        },
        "environment": {
            "python": sys.version.split()[0],
            "pyarrow": pyarrow.__version__,
            "rustc": rustc_verbose,
            "machine": platform.machine(),
            "platform": platform.platform(),
        },
        "workspace_git_head": git_head(ws),
    }
    (out / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print("frozen", len(rows), "tasks ->", out)
    for name in [
        "rust_test.parquet", "prompts_humanevalfixtests_rust.jsonl",
        "tests_rust.jsonl", "solutions_rust.jsonl", "manifest.json",
    ]:
        p = out / name
        print(f"{sha256_bytes(p.read_bytes())}  {p.relative_to(ws)}  ({p.stat().st_size} bytes)")


if __name__ == "__main__":
    main()

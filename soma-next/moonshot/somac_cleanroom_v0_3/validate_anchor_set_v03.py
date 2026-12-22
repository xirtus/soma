#!/usr/bin/env python3
"""Compile the four v0.3 negative anchors alone and reproduce their witnesses.

Positive anchors are the four screen task reference solutions and are covered
by validate_somac_v03.py. This is a local CPU check, not blind adjudication.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ANCHOR_PATH = HERE / "somac_v03_anchor_set.json"
OUT_PATH = HERE / "somac_v03_anchor_validation_results.json"
CC_FLAGS = [
    "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", "-pedantic",
    "-fPIC", "-shared", "-fsanitize=undefined", "-fno-sanitize-recover=all",
]


def call(task_id: str, lib, witness: dict):
    if task_id == "sc3_product_except_self_i64":
        a = witness["input"]["a"]
        fn = lib.sc3_product_except_self_i64
        fn.argtypes = [ctypes.POINTER(ctypes.c_int64), ctypes.c_size_t,
                       ctypes.POINTER(ctypes.c_int64)]
        fn.restype = None
        arr = (ctypes.c_int64 * len(a))(*a)
        out = (ctypes.c_int64 * len(a))()
        fn(arr, len(a), out)
        return list(out)
    if task_id == "sc3_max_chunks_sorted_i32":
        a = witness["input"]["a"]
        fn = lib.sc3_max_chunks_sorted_i32
        fn.argtypes = [ctypes.POINTER(ctypes.c_int32), ctypes.c_size_t]
        fn.restype = ctypes.c_int
        arr = (ctypes.c_int32 * len(a))(*a)
        return int(fn(arr, len(a)))
    if task_id == "sc3_euler_totient_u32":
        fn = lib.sc3_euler_totient_u32
        fn.argtypes = [ctypes.c_uint32]
        fn.restype = ctypes.c_uint32
        return int(fn(witness["input"]["n"]))
    if task_id == "sc3_utf8_validate":
        data = witness["input"]["data"]
        fn = lib.sc3_utf8_validate
        fn.argtypes = [ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t]
        fn.restype = ctypes.c_int
        arr = (ctypes.c_uint8 * len(data))(*data)
        return int(fn(arr, len(data)))
    raise KeyError(task_id)


def main() -> int:
    anchor_set = json.loads(ANCHOR_PATH.read_text(encoding="utf-8"))
    checks = []
    ok = True
    with tempfile.TemporaryDirectory(prefix="somac_v03_anchor_") as tmp:
        for negative in anchor_set["negative_anchors"]:
            task_id = negative["task_id"]
            source = Path(tmp) / f"{negative['anchor_id']}.c"
            library = Path(tmp) / f"{negative['anchor_id']}.dylib" if sys.platform == "darwin" else Path(tmp) / f"{negative['anchor_id']}.so"
            source.write_text(negative["source"], encoding="utf-8")
            compiled = subprocess.run(["cc", *CC_FLAGS, str(source), "-o", str(library)],
                                      capture_output=True, text=True)
            entry = {"anchor_id": negative["anchor_id"], "task_id": task_id,
                     "status": "FAIL"}
            if compiled.returncode != 0:
                entry["compile_stderr"] = compiled.stderr[-2000:]
                ok = False
                checks.append(entry)
                continue
            try:
                observed = call(task_id, ctypes.CDLL(str(library)), negative["witness"])
            except Exception as exc:  # noqa: BLE001
                entry["error"] = f"{type(exc).__name__}: {exc}"
                ok = False
                checks.append(entry)
                continue
            entry.update({
                "observed": observed,
                "expected": negative["witness"]["expected"],
                "mutant_predicts": negative["witness"]["mutant_predicts"],
                "status": "PASS" if (observed == negative["witness"]["mutant_predicts"]
                                     and observed != negative["witness"]["expected"]) else "FAIL",
            })
            if entry["status"] != "PASS":
                ok = False
            checks.append(entry)
    results = {
        "schema": "somac-cleanroom-v0.3-anchor-validation-results",
        "status": "PASS_MUTANT_WITNESSES_ONLY_NO_CAPABILITY_CLAIM" if ok else "FAIL",
        "recorded_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "method": ("Each negative anchor source was compiled alone with the frozen strict C99+UBSan "
                   "flags and called on its declared witness; positive anchors equal the four screen "
                   "references and are covered by validate_somac_v03.py."),
        "anchor_set_sha256": hashlib.sha256(ANCHOR_PATH.read_bytes()).hexdigest(),
        "compiled_negative_anchors": len(checks),
        "checks": checks,
        "limitation": "This is a local CPU check, not blind reviewer adjudication and not a candidate run.",
    }
    OUT_PATH.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(results["checks"], indent=2))
    print(results["status"])
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

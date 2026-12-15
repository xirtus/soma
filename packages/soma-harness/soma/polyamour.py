# SPDX-License-Identifier: GPL-3.0-or-later
"""Convert receipt-bound Polyamour failure/repair pairs to soma tune chat rows."""
from __future__ import annotations

import json
import math
from pathlib import Path

import soma_contract as sc

from .tune import TuneError, check_rows
from .util import atomic_write


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate JSON key")
    return obj


def _finite(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("non-finite number")
    return number


def _compact(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _mesh(obj):
    return isinstance(obj, dict) and all(
        isinstance(obj.get(k), list) and obj[k] for k in ("positions", "faces")
    )


def repair_row(raw: bytes) -> dict:
    """Validate the producer's exact bytes, including its original f32 spellings."""
    raw = raw.rstrip(b"\r\n")
    doc = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique,
                     parse_constant=_finite, parse_float=_finite)
    if not isinstance(doc, dict):
        raise ValueError("expected a repair object")
    prefix, _, suffix = raw.rpartition(b',"blake3_receipt":')
    expected = sc.hash_bytes(prefix + b"}")
    if not prefix or suffix != b'"' + expected.encode() + b'"}' or doc.get("blake3_receipt") != expected:
        raise ValueError("missing or mismatched blake3_receipt")
    goal, mesh = doc.get("goal"), doc.get("initial_mesh_ir")
    if not isinstance(goal, str) or not goal.strip() or not _mesh(mesh):
        raise ValueError("expected goal and initial_mesh_ir")
    calls, gates = doc.get("tool_call_sequence"), doc.get("verifier_diagnostics")
    if not isinstance(calls, list) or len(calls) != 2 or not all(
        isinstance(c, dict) and isinstance(c.get("op"), str) and c["op"].strip() for c in calls
    ):
        raise ValueError("expected a damaging call and a repair call")
    if not isinstance(gates, list) or len(gates) != 2 or not all(isinstance(g, dict) for g in gates) or (
        gates[0].get("passed") is not False or gates[1].get("passed") is not True
    ):
        raise ValueError("expected failed then passing verifier_diagnostics")
    final = doc.get("final_passing_state")
    if not isinstance(final, dict) or final.get("passed") is not True or not _mesh(final.get("mesh_ir")):
        raise ValueError("missing final passing mesh")
    if not isinstance(doc.get("repair_diff"), dict) or not doc["repair_diff"]:
        raise ValueError("missing repair_diff")
    # Never train the model to introduce the defect, predict a digest or copy the final mesh.
    prompt = {"goal": goal, "initial_mesh_ir": mesh, "applied_call": calls[0], "failure": gates[0]}
    return {"messages": [
        {"role": "user", "content": "Return one corrective Polyamour call as JSON.\n" + _compact(prompt)},
        {"role": "assistant", "content": _compact(calls[1])},
    ], "blake3_receipt": expected}


def ingest(source: Path, output: Path) -> dict:
    if source.resolve() == output.resolve():
        raise TuneError("output must differ from the trajectory source")
    seen = set()
    lines = []
    count = 0
    with source.open("rb") as stream:
        for count, raw in enumerate(stream, 1):
            try:
                row = repair_row(raw)
            except (ValueError, RecursionError) as exc:
                raise TuneError(f"{source}:{count}: {exc}") from exc
            key = sc.hash_bytes(_compact(row["messages"]).encode())
            if key not in seen:
                lines.append(_compact(row) + "\n")
                seen.add(key)
    data = "".join(lines)
    _, stats = check_rows(data, name=str(source))
    atomic_write(output, data)
    return {**stats, "duplicates": count - len(lines), "dataset_hash": sc.hash_bytes(data.encode())}

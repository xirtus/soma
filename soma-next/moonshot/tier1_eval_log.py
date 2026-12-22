#!/usr/bin/env python3
"""Tier-1 per-task record writer and ΔLP hook (drop-in for eval templates).

Required record fields (README / T1-01 acceptance):
  task_id, stage1_pass, stage2_pass, champion_pass, candidate_pass,
  delta_lp, seed, causal_flip_if_lost

T1-02 same-checkpoint null control writes one record per task in canary35 and
frontier85. `delta_lp` is candidate margin minus champion margin:
(candidate logP_pass - candidate logP_fail) - (champion logP_pass - champion logP_fail).
For stochastic decoding use the SAME per-task seed for champion and candidate.

Example:
    rec = make_task_record(task_id=12, arm="bug", seed=17,
        stage1_pass=False, stage2_pass=False, champion_pass=False,
        candidate_pass=False, delta_lp=0.0, causal_flip_if_lost=False)
    write_task_records("runs/t1_02.jsonl", [rec])
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence

REQUIRED_FIELDS = (
    "task_id", "stage1_pass", "stage2_pass", "champion_pass",
    "candidate_pass", "delta_lp", "seed", "causal_flip_if_lost",
)


def delta_lp_from_logprobs(
    champion_logp_pass: float,
    champion_logp_fail: float,
    candidate_logp_pass: float,
    candidate_logp_fail: float,
) -> float:
    """Candidate margin minus champion margin; same formula as shadow_gate."""
    return (candidate_logp_pass - candidate_logp_fail) - (
        champion_logp_pass - champion_logp_fail
    )


def make_task_record(
    *,
    task_id: int,
    arm: str,
    seed: int,
    stage1_pass: bool,
    stage2_pass: bool,
    champion_pass: bool,
    candidate_pass: bool,
    delta_lp: float,
    causal_flip_if_lost: bool = False,
    **extra: Any,
) -> Dict[str, Any]:
    """Build a canonical per-task record; extra fields are allowed."""
    rec: Dict[str, Any] = {
        "task_id": int(task_id),
        "arm": str(arm),
        "seed": int(seed),
        "stage1_pass": bool(stage1_pass),
        "stage2_pass": bool(stage2_pass),
        "champion_pass": bool(champion_pass),
        "candidate_pass": bool(candidate_pass),
        "delta_lp": float(delta_lp),
        "causal_flip_if_lost": bool(causal_flip_if_lost),
    }
    rec.update(extra)
    missing = [k for k in REQUIRED_FIELDS if k not in rec]
    if missing:
        raise ValueError(f"record missing required fields: {missing}")
    return rec


def validate_record(rec: Mapping[str, Any]) -> None:
    missing = [k for k in REQUIRED_FIELDS if k not in rec]
    if missing:
        raise ValueError(f"record missing fields: {missing}")
    for k in ("stage1_pass", "stage2_pass", "champion_pass", "candidate_pass", "causal_flip_if_lost"):
        if not isinstance(rec[k], bool):
            raise TypeError(f"{k} must be bool")
    float(rec["delta_lp"]); int(rec["task_id"]); int(rec["seed"])


def write_task_records(path: str | Path, records: Iterable[Mapping[str, Any]]) -> str:
    """Write canonical JSONL atomically and return its SHA-256 hex digest."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for r in records:
        validate_record(r)
        lines.append(json.dumps(dict(r), sort_keys=True, separators=(",", ":")))
    body = "\n".join(lines) + ("\n" if lines else "")
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(body)
    tmp.replace(p)
    digest = hashlib.sha256(body.encode()).hexdigest()
    p.with_suffix(p.suffix + ".sha256").write_text(digest + "\n")
    return digest


def read_task_records(path: str | Path) -> list[Dict[str, Any]]:
    out = []
    for line in Path(path).read_text().splitlines():
        if line.strip():
            rec = json.loads(line)
            validate_record(rec)
            out.append(rec)
    return out


def assert_roster_membership(records: Sequence[Mapping[str, Any]], roster: Mapping[str, Any],
                              allowed_sets: Sequence[str] = ("canary35", "frontier85")) -> None:
    allowed = set()
    for name in allowed_sets:
        allowed |= set(roster["sets"][name])
    bad = sorted({int(r["task_id"]) for r in records} - allowed)
    if bad:
        raise ValueError(f"records outside {allowed_sets}: {bad[:20]}")


__all__ = ["REQUIRED_FIELDS", "delta_lp_from_logprobs", "make_task_record",
           "validate_record", "write_task_records", "read_task_records",
           "assert_roster_membership"]

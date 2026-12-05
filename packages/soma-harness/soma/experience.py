# SPDX-License-Identifier: GPL-3.0-or-later
"""Append-only experience log: what was asked, what was mounted, what happened, what the verifier said.

One JSON object per line in experience/YYYY-MM-DD.jsonl. This is the raw material for the nightly
loop: it stays on this machine. Records carry the epoch and craft hashes so outcomes can be
attributed to the exact weights that produced them.
"""
from __future__ import annotations

import uuid
from pathlib import Path
from typing import Iterator

from .util import append_jsonl, now, read_jsonl

KINDS = ("turn", "tool", "verdict", "feedback", "flip", "note")


class ExperienceLog:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def append(self, kind: str, data: dict, *, session: str = "", epoch: int | None = None, crafts: list[str] = (),
               ref: str | None = None) -> str:
        """Returns the new record id. `ref` links a record (e.g. a verdict) to an earlier one (the turn)."""
        if kind not in KINDS:
            raise ValueError(f"unknown experience kind {kind!r}")
        ts = now()
        rec = {"id": uuid.uuid4().hex, "ts": ts, "kind": kind, "session": session, "data": data}
        if epoch is not None:
            rec["epoch"] = epoch
        if crafts:
            rec["crafts"] = list(crafts)
        if ref:
            rec["ref"] = ref
        append_jsonl(self.root / f"{ts[:10]}.jsonl", rec)
        return rec["id"]

    def read(self, *, kind: str | None = None, session: str | None = None, since: str | None = None) -> Iterator[dict]:
        for p in sorted(self.root.glob("*.jsonl")):
            if since and p.stem < since[:10]:
                continue
            for rec in read_jsonl(p):
                if kind and rec.get("kind") != kind:
                    continue
                if session and rec.get("session") != session:
                    continue
                if since and rec.get("ts", "") < since:
                    continue
                yield rec

    def verified_turns(self, *, passed: bool | None = None, since: str | None = None) -> Iterator[tuple[dict, dict]]:
        """(turn, verdict) pairs: turns that a verifier judged. The seed for training data."""
        turns = {r["id"]: r for r in self.read(kind="turn", since=since)}
        for v in self.read(kind="verdict", since=since):
            t = turns.get(v.get("ref"))
            if t and (passed is None or bool(v["data"].get("passed")) == passed):
                yield t, v

# SPDX-License-Identifier: GPL-3.0-or-later
"""Append-only experience log: what was asked, what was mounted, what happened, what the verifier said.

One JSON object per line in experience/YYYY-MM-DD.jsonl. This is the raw material for the nightly
loop: it stays on this machine. Records carry the epoch and craft hashes so outcomes can be
attributed to the exact weights that produced them.
"""
from __future__ import annotations

import json
import threading
import uuid
from pathlib import Path
from typing import Iterator

from .util import append_jsonl, now, read_jsonl

KINDS = ("turn", "tool", "verdict", "feedback", "flip", "note")


class ExperienceLog:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._index: dict[str, dict] = {}
        self._offsets: dict[Path, tuple[int, int]] = {}
        self._index_lock = threading.Lock()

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
        with self._index_lock:
            self._index[str(rec["id"])] = rec
        return rec["id"]

    def _refresh_index(self) -> None:
        """Incrementally index experience records by id from bytes not yet scanned."""
        with self._index_lock:
            for p in sorted(self.root.glob("*.jsonl")):
                try:
                    st = p.stat()
                except OSError:
                    continue
                ino, offset = self._offsets.get(p, (st.st_ino, 0))
                if ino != st.st_ino or st.st_size < offset:
                    ino, offset = st.st_ino, 0
                if st.st_size == offset:
                    self._offsets[p] = (ino, offset)
                    continue
                try:
                    with open(p, "rb") as f:
                        f.seek(offset)
                        data = f.read()
                except OSError:
                    continue
                start = 0
                consumed = 0
                while True:
                    idx = data.find(b"\n", start)
                    if idx < 0:
                        break
                    line = data[start:idx].strip()
                    start = idx + 1
                    consumed = start
                    if not line:
                        continue
                    try:
                        rec = json.loads(line.decode("utf-8"))
                    except (UnicodeDecodeError, json.JSONDecodeError):
                        continue
                    if isinstance(rec, dict) and rec.get("id"):
                        self._index[str(rec["id"])] = rec
                self._offsets[p] = (ino, offset + consumed)

    def get(self, record_id: str) -> dict | None:
        """Fast id lookup using the incremental index; unknown ids only scan new bytes."""
        rid = str(record_id or "")
        if not rid:
            return None
        with self._index_lock:
            cached = self._index.get(rid)
        if cached is not None:
            return cached
        self._refresh_index()
        with self._index_lock:
            return self._index.get(rid)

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

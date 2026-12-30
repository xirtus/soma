# SPDX-License-Identifier: GPL-3.0-or-later
"""Wave 32: Quality-Diversity MAP-Elites Pareto Frontier Archive.

Maintains a multi-objective Pareto frontier across learned crafts (LoRA adapters,
ultra-compact EGM organs, and training epochs) over four objectives:
  1. accuracy          (higher is better)
  2. latency_ms        (lower is better)
  3. ram_bytes         (lower is better)
  4. compression_ratio (higher is better)

Complementary specialists (e.g. a 16 KB ultra-fast EGM organ alongside a 1.8 GB
high-accuracy LoRA) coexist on the active frontier while strictly dominated
candidates are pruned from the active front and retained in full history.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from .util import atomic_write, now

EntryKind = Literal["lora", "organ", "epoch"]
VALID_KINDS: tuple[str, ...] = ("lora", "organ", "epoch")
ARCHIVE_VERSION = 1


@dataclass(frozen=True)
class ArchiveEntry:
    """A single evaluated craft stored in the Quality-Diversity Pareto archive."""

    entry_id: str
    name: str
    kind: EntryKind
    accuracy: float
    latency_ms: float
    ram_bytes: int
    compression_ratio: float
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.entry_id:
            raise ValueError("entry_id must be a non-empty string")
        if self.kind not in VALID_KINDS:
            raise ValueError(f"kind must be one of {VALID_KINDS}, got {self.kind!r}")
        if self.latency_ms < 0:
            raise ValueError(f"latency_ms must be >= 0, got {self.latency_ms}")
        if self.ram_bytes < 0:
            raise ValueError(f"ram_bytes must be >= 0, got {self.ram_bytes}")
        if self.compression_ratio < 0:
            raise ValueError(
                f"compression_ratio must be >= 0, got {self.compression_ratio}"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "entry_id": self.entry_id,
            "name": self.name,
            "kind": self.kind,
            "accuracy": float(self.accuracy),
            "latency_ms": float(self.latency_ms),
            "ram_bytes": int(self.ram_bytes),
            "compression_ratio": float(self.compression_ratio),
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ArchiveEntry:
        return cls(
            entry_id=str(data["entry_id"]),
            name=str(data.get("name", "")),
            kind=data["kind"],
            accuracy=float(data["accuracy"]),
            latency_ms=float(data["latency_ms"]),
            ram_bytes=int(data["ram_bytes"]),
            compression_ratio=float(data["compression_ratio"]),
            metadata=dict(data.get("metadata") or {}),
        )


def dominates(a: ArchiveEntry, b: ArchiveEntry) -> bool:
    """Return True iff ``a`` strictly Pareto-dominates ``b``.

    Objectives (all maximized):
      (accuracy ↑, -latency_ms ↑, -ram_bytes ↑, compression_ratio ↑)

    ``a`` dominates ``b`` iff ``a`` is at least as good as ``b`` on every
    objective and strictly better on at least one objective.
    """
    at_least_as_good = (
        a.accuracy >= b.accuracy
        and a.latency_ms <= b.latency_ms
        and a.ram_bytes <= b.ram_bytes
        and a.compression_ratio >= b.compression_ratio
    )
    if not at_least_as_good:
        return False
    return (
        a.accuracy > b.accuracy
        or a.latency_ms < b.latency_ms
        or a.ram_bytes < b.ram_bytes
        or a.compression_ratio > b.compression_ratio
    )


def _normalize_objectives(entry: ArchiveEntry) -> tuple[float, float, float, float]:
    """Map an entry's 4 objectives into ``[0.0, 1.0]^4`` (all higher-is-better)."""
    acc_n = max(0.0, min(1.0, float(entry.accuracy)))
    lat_n = 1.0 / (1.0 + max(0.0, float(entry.latency_ms)) / 100.0)
    ram_n = 1.0 / (1.0 + math.log1p(max(0, int(entry.ram_bytes))) / 20.0)
    ratio = max(0.0, float(entry.compression_ratio))
    log_comp = math.log(ratio) if ratio > 1.0 else 0.0
    comp_n = log_comp / (1.0 + log_comp) if log_comp > 0.0 else 0.0
    return (acc_n, lat_n, ram_n, comp_n)


def _hv_2d(points: list[tuple[float, float]]) -> float:
    """Exact 2D hypervolume dominated by ``points`` with reference ``(0, 0)``."""
    if not points:
        return 0.0
    # Sort by x descending, then y descending
    ordered = sorted(points, key=lambda p: (-p[0], -p[1]))
    area = 0.0
    max_y = 0.0
    for x, y in ordered:
        if y > max_y:
            area += x * (y - max_y)
            max_y = y
    return area


def _hv_3d(points: list[tuple[float, float, float]]) -> float:
    """Exact 3D hypervolume via slicing along the first axis."""
    if not points:
        return 0.0
    ordered = sorted(points, key=lambda p: -p[0])
    vol = 0.0
    active_2d: list[tuple[float, float]] = []
    n = len(ordered)
    for i, (x, y, z) in enumerate(ordered):
        active_2d.append((y, z))
        next_x = ordered[i + 1][0] if i + 1 < n else 0.0
        dx = x - next_x
        if dx > 0.0:
            vol += dx * _hv_2d(active_2d)
    return vol


def _hv_4d(points: list[tuple[float, float, float, float]]) -> float:
    """Exact 4D hypervolume via Hypervolume by Slicing Objectives (HSO)."""
    if not points:
        return 0.0
    ordered = sorted(points, key=lambda p: -p[0])
    vol = 0.0
    active_3d: list[tuple[float, float, float]] = []
    n = len(ordered)
    for i, (w, x, y, z) in enumerate(ordered):
        # Prune points dominated in 3D before adding to keep cross-sections minimal
        if not any(ax >= x and ay >= y and az >= z for ax, ay, az in active_3d):
            active_3d = [
                p for p in active_3d if not (x >= p[0] and y >= p[1] and z >= p[2])
            ]
            active_3d.append((x, y, z))
        next_w = ordered[i + 1][0] if i + 1 < n else 0.0
        dw = w - next_w
        if dw > 0.0:
            vol += dw * _hv_3d(active_3d)
    return vol


def _front_sort_key(entry: ArchiveEntry) -> tuple[float, float, int, float, str]:
    return (
        -entry.accuracy,
        entry.latency_ms,
        entry.ram_bytes,
        -entry.compression_ratio,
        entry.entry_id,
    )


class ParetoArchive:
    """Persistent Quality-Diversity MAP-Elites Pareto frontier archive.

    Accepts either a bundle root directory (resolving to
    ``<bundle>/rsi/pareto_archive.json``) or an explicit ``.json`` file path.
    """

    def __init__(self, path: str | Path) -> None:
        raw_path = Path(path)
        if raw_path.suffix.lower() == ".json":
            self.path = raw_path
        else:
            self.path = raw_path / "rsi" / "pareto_archive.json"
        self._history: list[ArchiveEntry] = []
        self._front: dict[str, ArchiveEntry] = {}
        if self.path.exists():
            self.load()

    @classmethod
    def for_bundle(cls, bundle_root: str | Path) -> ParetoArchive:
        """Open ``<bundle>/rsi/pareto_archive.json`` for a Soma bundle."""
        return cls(Path(bundle_root) / "rsi" / "pareto_archive.json")

    def insert(self, entry: ArchiveEntry) -> dict[str, Any]:
        """Insert ``entry``, update the active Pareto front, and persist atomically.

        Returns ``{"on_front": bool, "pruned_ids": list[str], "front_size": int}``.
        """
        self._history.append(entry)

        # If updating an existing entry_id, remove the stale version from the front first.
        self._front.pop(entry.entry_id, None)

        dominated_by_existing = any(
            dominates(existing, entry) for existing in self._front.values()
        )
        if dominated_by_existing:
            on_front = False
            pruned_ids: list[str] = []
        else:
            pruned_ids = [
                other.entry_id
                for other in self._front.values()
                if dominates(entry, other)
            ]
            for pid in pruned_ids:
                del self._front[pid]
            self._front[entry.entry_id] = entry
            on_front = True

        self.save()
        return {
            "on_front": on_front,
            "pruned_ids": pruned_ids,
            "front_size": len(self._front),
        }

    def pareto_front(self) -> list[ArchiveEntry]:
        """Return the active non-dominated Pareto front, ordered by highest accuracy."""
        return sorted(self._front.values(), key=_front_sort_key)

    def history(self) -> list[ArchiveEntry]:
        """Return the full insertion history (including entries later pruned from front)."""
        return list(self._history)

    def select_for_budget(
        self,
        *,
        max_ram_bytes: int | None = None,
        max_latency_ms: float | None = None,
        min_accuracy: float = 0.0,
        kind: EntryKind | None = None,
    ) -> ArchiveEntry | None:
        """Pick the highest-accuracy Pareto-optimal craft fitting the hardware budget."""
        candidates = [
            e
            for e in self._front.values()
            if (max_ram_bytes is None or e.ram_bytes <= max_ram_bytes)
            and (max_latency_ms is None or e.latency_ms <= max_latency_ms)
            and e.accuracy >= min_accuracy
            and (kind is None or e.kind == kind)
        ]
        if not candidates:
            return None
        return min(candidates, key=_front_sort_key)

    def hypervolume_proxy(self) -> float:
        """Return the normalized 4D Pareto hypervolume in ``[0.0, 1.0]``."""
        if not self._front:
            return 0.0
        pts = [_normalize_objectives(e) for e in self._front.values()]
        return _hv_4d(pts)

    def stats(self) -> dict[str, Any]:
        """Return summary statistics for the archive and its active Pareto front."""
        front = self.pareto_front()
        kinds_on_front: dict[str, int] = {}
        for entry in front:
            kinds_on_front[entry.kind] = kinds_on_front.get(entry.kind, 0) + 1
        return {
            "total_inserted": len(self._history),
            "front_size": len(front),
            "pruned_count": len(self._history) - len(front),
            "hypervolume_proxy": self.hypervolume_proxy(),
            "kinds_on_front": kinds_on_front,
            "best_accuracy": max((e.accuracy for e in front), default=0.0),
            "min_latency_ms": min((e.latency_ms for e in front), default=None),
            "min_ram_bytes": min((e.ram_bytes for e in front), default=None),
            "max_compression_ratio": max(
                (e.compression_ratio for e in front), default=0.0
            ),
            "path": str(self.path),
        }

    def save(self) -> None:
        """Persist the full archive (front + history) atomically to disk."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": ARCHIVE_VERSION,
            "updated_at": now(),
            "front_ids": [e.entry_id for e in self.pareto_front()],
            "front": [e.to_dict() for e in self.pareto_front()],
            "history": [e.to_dict() for e in self._history],
        }
        atomic_write(
            self.path,
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        )

    def load(self) -> None:
        """Reload archive state from disk."""
        raw = json.loads(self.path.read_text("utf-8"))
        self._history = [ArchiveEntry.from_dict(d) for d in raw.get("history", [])]
        front_raw = raw.get("front")
        if front_raw is not None:
            self._front = {
                e.entry_id: e for e in (ArchiveEntry.from_dict(d) for d in front_raw)
            }
        else:
            # Fallback: reconstruct front from history if front list is absent
            self._front = {}
            for entry in self._history:
                self._front.pop(entry.entry_id, None)
                if not any(dominates(ex, entry) for ex in self._front.values()):
                    for pid in [
                        other.entry_id
                        for other in self._front.values()
                        if dominates(entry, other)
                    ]:
                        del self._front[pid]
                    self._front[entry.entry_id] = entry

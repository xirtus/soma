"""Hard-clamping for EGM organs using Soma `.handbook` ABI rule tables.

Handbooks hold exact reference data (JSON/TOML tables) that should never be
approximated in neural weights.  During EGM settling, handbook rules act as
infinite-energy barriers:

    E_total(y) = E_egm(y) + E_clamp(y),   E_clamp(y) in {0, +inf}

Any candidate state that violates a handbook ABI rule receives infinite energy
and is excluded from the settled equilibrium.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import tomllib
from typing import Any, Mapping, Sequence

import numpy as np

from .structs import ALIGN_CAP, N_ALIGN, N_PAD, REPRS, TYPES

_DEFAULT_TYPES: dict[str, tuple[int, int]] = {name: (size, align) for name, size, align in TYPES}
_DEFAULT_REPRS: dict[str, int] = {name: cap for name, cap in zip(REPRS, ALIGN_CAP)}


class HandbookClamp:
    """Loads a Soma `.handbook` directory (JSON/TOML tables) or a dict of ABI rules."""

    def __init__(
        self,
        source: Path | str | Mapping[str, Any] | "HandbookClamp" | None = None,
        *,
        expect_hash: str | None = None,
    ) -> None:
        self.path: Path | None = None
        self.tables: dict[str, Any] = {}
        self.texts: dict[str, str] = {}

        if source is None:
            return
        if isinstance(source, HandbookClamp):
            self.path = source.path
            self.tables = dict(source.tables)
            self.texts = dict(source.texts)
            return
        if isinstance(source, Mapping):
            self.tables = dict(source)
            return

        root = Path(source)
        if not root.exists():
            raise FileNotFoundError(f"handbook path does not exist: {root}")
        self.path = root

        if expect_hash is not None:
            import soma_contract as sc

            actual = sc.tree_hash(root)
            if actual != expect_hash:
                raise ValueError(f"handbook {root.name} hash {actual} != expected {expect_hash}")

        if root.is_file():
            self._load_file(root, root.stem)
            return

        for p in sorted(root.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(root)
            if any(part.startswith(".") for part in rel.parts):
                continue
            key = rel.with_suffix("").as_posix().replace("/", ".")
            self._load_file(p, key)

    def _load_file(self, path: Path, key: str) -> None:
        if path.suffix == ".json":
            self.tables[key] = json.loads(path.read_text("utf-8"))
        elif path.suffix == ".toml":
            self.tables[key] = tomllib.loads(path.read_text("utf-8"))
        elif path.suffix in (".md", ".txt"):
            self.texts[key] = path.read_text("utf-8")

    @classmethod
    def from_dir(cls, path: Path | str, *, expect_hash: str | None = None) -> "HandbookClamp":
        return cls(Path(path), expect_hash=expect_hash)

    @classmethod
    def from_dict(cls, rules: Mapping[str, Any]) -> "HandbookClamp":
        return cls(rules)

    def get(self, key: str, default: Any = None) -> Any:
        """Exact dotted-key lookup across loaded handbook tables."""
        parts = key.split(".")
        for i in range(len(parts), 0, -1):
            cur: Any = self.tables.get(".".join(parts[:i]))
            if cur is None:
                continue
            for part in parts[i:]:
                if isinstance(cur, Mapping) and part in cur:
                    cur = cur[part]
                elif isinstance(cur, list) and part.isdigit() and int(part) < len(cur):
                    cur = cur[int(part)]
                else:
                    cur = None
                    break
            if cur is not None:
                return cur
        return default

    def _find_section(self, section: str) -> Mapping[str, Any]:
        """Search top-level or nested table dictionaries for a named section."""
        merged: dict[str, Any] = {}
        direct = self.tables.get(section)
        if isinstance(direct, Mapping):
            merged.update(direct)
        for v in self.tables.values():
            if isinstance(v, Mapping) and isinstance(v.get(section), Mapping):
                merged.update(v[section])
        return merged

    def type_info(self, field_type: str | int) -> tuple[int, int]:
        """Return `(size, natural_align)` for a field type name or `egm.structs` type id."""
        if isinstance(field_type, (int, np.integer)):
            idx = int(field_type)
            if 0 <= idx < len(TYPES):
                name, size, align = TYPES[idx]
                custom = self._find_section("types").get(name)
                if custom is not None:
                    return self._parse_type_entry(custom, name)
                return int(size), int(align)
            raise KeyError(f"unknown field type id: {idx}")

        name = str(field_type)
        custom = self._find_section("types").get(name)
        if custom is not None:
            return self._parse_type_entry(custom, name)
        if name in _DEFAULT_TYPES:
            return _DEFAULT_TYPES[name]
        raise KeyError(f"unknown field type: {name!r}")

    @staticmethod
    def _parse_type_entry(entry: Any, name: str) -> tuple[int, int]:
        if isinstance(entry, Mapping):
            size = int(entry["size"])
            align = int(entry.get("align", entry.get("alignment", 1)))
            return size, align
        if isinstance(entry, (list, tuple)) and len(entry) == 2:
            return int(entry[0]), int(entry[1])
        raise ValueError(f"invalid handbook type entry for {name!r}: {entry!r}")

    def repr_constraints(self, repr_name: str | int) -> tuple[int, int]:
        """Return `(align_cap, min_align)` for a struct repr name or id."""
        if isinstance(repr_name, (int, np.integer)):
            idx = int(repr_name)
            if 0 <= idx < len(REPRS):
                repr_name = REPRS[idx]
            else:
                raise KeyError(f"unknown repr id: {idx}")

        name = str(repr_name)
        reprs = self._find_section("reprs")
        entry = reprs.get(name)
        if entry is not None:
            if isinstance(entry, Mapping):
                cap = int(entry.get("align_cap", entry.get("max_align", 8)))
                min_a = int(entry.get("min_align", 1))
                return cap, min_a
            return int(entry), 1

        if name in _DEFAULT_REPRS:
            return _DEFAULT_REPRS[name], 1

        if name.startswith("packed(") and name.endswith(")"):
            return int(name[7:-1]), 1
        if name.startswith("align(") and name.endswith(")"):
            n = int(name[6:-1])
            return max(8, n), n

        raise KeyError(f"unknown struct repr: {name!r}")

    def slot_bounds(self) -> dict[str, tuple[int, int]]:
        """Return optional register/slot hard bounds `{name: (lo, hi)}` from the handbook."""
        bounds: dict[str, tuple[int, int]] = {}
        for section_name in ("slots", "registers", "bounds"):
            sec = self._find_section(section_name)
            for k, v in sec.items():
                if isinstance(v, Mapping) and ("min" in v or "max" in v or "width" in v):
                    lo = int(v.get("min", 0))
                    if "max" in v:
                        hi = int(v["max"])
                    elif "width" in v:
                        hi = (1 << int(v["width"])) - 1
                    else:
                        hi = lo
                    bounds[k] = (lo, hi)
                elif isinstance(v, (list, tuple)) and len(v) == 2:
                    bounds[k] = (int(v[0]), int(v[1]))
        return bounds


@dataclass(frozen=True)
class StructClamps:
    """Hard-clamped ABI constraints for a struct layout problem.

    Energy arrays contain `0.0` at valid classes and `+inf` at invalid classes.
    Mask arrays contain `True` at valid classes and `False` at invalid classes.
    """

    fields: tuple[str, ...]
    repr_name: str
    sizes: tuple[int, ...]
    aligns: tuple[int, ...]
    effective_aligns: tuple[int, ...]
    exact_pads: tuple[int, ...]
    exact_tail: int
    exact_align: int
    exact_align_idx: int
    exact_size: int
    field_pad_energy: np.ndarray  # shape (n_fields, N_PAD), values in {0.0, +inf}
    field_pad_mask: np.ndarray    # shape (n_fields, N_PAD), bool
    tail_energy: np.ndarray       # shape (N_PAD,), values in {0.0, +inf}
    tail_mask: np.ndarray         # shape (N_PAD,), bool
    align_energy: np.ndarray      # shape (N_ALIGN,), values in {0.0, +inf}
    align_mask: np.ndarray        # shape (N_ALIGN,), bool
    slot_bounds: dict[str, tuple[int, int]] = field(default_factory=dict)

    def violation_energy(self, candidate: Mapping[str, Any] | Sequence[Any]) -> float:
        """Return `0.0` if `candidate` satisfies all hard clamps, else `+inf`."""
        if isinstance(candidate, Mapping):
            pads = candidate.get("pads")
            tail = candidate.get("tail")
            align = candidate.get("align")
            align_idx = candidate.get("align_idx")
            slots = candidate.get("slots")
        elif isinstance(candidate, (tuple, list)) and len(candidate) == 3:
            pads, tail, align = candidate
            align_idx = None
            slots = None
        else:
            return float(np.inf)

        if pads is not None:
            if len(pads) != len(self.exact_pads):
                return float(np.inf)
            for i, p in enumerate(pads):
                pi = int(p)
                if pi < 0 or pi >= self.field_pad_energy.shape[1]:
                    return float(np.inf)
                if not math.isfinite(float(self.field_pad_energy[i, pi])):
                    return float(np.inf)

        if tail is not None:
            ti = int(tail)
            if ti < 0 or ti >= self.tail_energy.shape[0]:
                return float(np.inf)
            if not math.isfinite(float(self.tail_energy[ti])):
                return float(np.inf)

        if align_idx is not None:
            ai = int(align_idx)
            if ai < 0 or ai >= self.align_energy.shape[0]:
                return float(np.inf)
            if not math.isfinite(float(self.align_energy[ai])):
                return float(np.inf)
        elif align is not None:
            if int(align) != self.exact_align:
                return float(np.inf)

        if slots is not None and isinstance(slots, Mapping):
            for name, val in slots.items():
                if name in self.slot_bounds:
                    lo, hi = self.slot_bounds[name]
                    if not (lo <= int(val) <= hi):
                        return float(np.inf)

        return 0.0


def clamp_struct_constraints(
    fields: Sequence[str | int],
    repr_name: str | int = "C",
    handbook: HandbookClamp | Mapping[str, Any] | Path | str | None = None,
) -> StructClamps:
    """Compute hard-clamped per-field alignment/size/padding masks and energies.

    Valid candidates receive hard energy `0.0`; invalid candidates receive `+inf`.
    """
    hb = handbook if isinstance(handbook, HandbookClamp) else HandbookClamp(handbook)
    repr_label = REPRS[int(repr_name)] if isinstance(repr_name, (int, np.integer)) else str(repr_name)
    align_cap, min_align = hb.repr_constraints(repr_label)

    field_names: list[str] = []
    sizes: list[int] = []
    nat_aligns: list[int] = []
    eff_aligns: list[int] = []
    exact_pads: list[int] = []

    off = 0
    max_align = max(1, min_align)
    for f in fields:
        name = TYPES[int(f)][0] if isinstance(f, (int, np.integer)) else str(f)
        sz, na = hb.type_info(f)
        ea = max(1, min(na, align_cap))
        pad = (-off) % ea
        field_names.append(name)
        sizes.append(sz)
        nat_aligns.append(na)
        eff_aligns.append(ea)
        exact_pads.append(pad)
        off += pad + sz
        max_align = max(max_align, ea)

    exact_tail = (-off) % max_align
    exact_size = off + exact_tail
    exact_align_idx = int(round(math.log2(max_align))) if max_align > 0 else 0

    n = len(fields)
    field_pad_mask = np.zeros((n, N_PAD), dtype=bool)
    field_pad_energy = np.full((n, N_PAD), np.inf, dtype=np.float64)
    for i, pad in enumerate(exact_pads):
        if 0 <= pad < N_PAD:
            field_pad_mask[i, pad] = True
            field_pad_energy[i, pad] = 0.0

    tail_mask = np.zeros(N_PAD, dtype=bool)
    tail_energy = np.full(N_PAD, np.inf, dtype=np.float64)
    if 0 <= exact_tail < N_PAD:
        tail_mask[exact_tail] = True
        tail_energy[exact_tail] = 0.0

    align_mask = np.zeros(N_ALIGN, dtype=bool)
    align_energy = np.full(N_ALIGN, np.inf, dtype=np.float64)
    if 0 <= exact_align_idx < N_ALIGN and (1 << exact_align_idx) == max_align:
        align_mask[exact_align_idx] = True
        align_energy[exact_align_idx] = 0.0

    return StructClamps(
        fields=tuple(field_names),
        repr_name=repr_label,
        sizes=tuple(sizes),
        aligns=tuple(nat_aligns),
        effective_aligns=tuple(eff_aligns),
        exact_pads=tuple(exact_pads),
        exact_tail=exact_tail,
        exact_align=max_align,
        exact_align_idx=exact_align_idx,
        exact_size=exact_size,
        field_pad_energy=field_pad_energy,
        field_pad_mask=field_pad_mask,
        tail_energy=tail_energy,
        tail_mask=tail_mask,
        align_energy=align_energy,
        align_mask=align_mask,
        slot_bounds=hb.slot_bounds(),
    )


def energy_with_clamps(
    raw_energy: float | np.ndarray,
    candidate: Mapping[str, Any] | Sequence[Any] | int | None,
    clamps: StructClamps | np.ndarray,
) -> float | np.ndarray:
    """Combine soft EGM energy with infinite-energy hard clamp violations.

    - If `clamps` is a `StructClamps`, evaluates `candidate` against all ABI
      hard constraints and returns `float(raw_energy) + violation_energy`
      (`+inf` on any violation, `float(raw_energy)` if all clamps are satisfied).
    - If `clamps` is a numpy mask (`bool`) or energy-barrier array (`0`/`+inf`),
      either indexes it with `candidate` (when `candidate` is an `int`) or adds
      it elementwise to `raw_energy` (when `candidate is None`).
    """
    if isinstance(clamps, StructClamps):
        if candidate is None:
            raise ValueError("candidate is required when clamps is a StructClamps")
        hard = clamps.violation_energy(candidate)
        if np.ndim(raw_energy) == 0:
            return float(raw_energy) + hard
        return np.asarray(raw_energy, dtype=np.float64) + hard

    arr = np.asarray(clamps)
    penalty = np.where(arr, 0.0, np.inf) if arr.dtype == np.bool_ else arr.astype(np.float64)
    if candidate is None:
        return np.asarray(raw_energy, dtype=np.float64) + penalty
    idx = int(candidate)
    if idx < 0 or idx >= penalty.shape[0]:
        return float(np.inf)
    return float(raw_energy) + float(penalty[idx])

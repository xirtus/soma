# SPDX-License-Identifier: GPL-3.0-or-later
"""Megawave XIII-4: Self-Evolving Verifier & Spec-Mining Organ.

Closes the specification gap on fuzzy or ambiguous natural-language tasks by
synthesizing concrete, executable :class:`PropertyInvariant` constraints,
boundary ``fuzz_inputs``, and a 5-second human/parent ratification card, then
crystallizing ratified proposals into atomic ``ratified_handbook.toml`` rules
and an executable ``check_candidate(fn)`` verifier closure.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import hmac
import json
import math
import os
from pathlib import Path
import re
import tempfile
from typing import Any, Callable, Literal

import tomli_w

InvariantKind = Literal[
    "bounds",
    "alignment",
    "non_negative",
    "monotonic",
    "idempotent",
    "no_oob",
    "custom",
]
ProposalStatus = Literal["pending", "ratified", "rejected"]

VALID_INVARIANT_KINDS: frozenset[str] = frozenset(
    {
        "bounds",
        "alignment",
        "non_negative",
        "monotonic",
        "idempotent",
        "no_oob",
        "custom",
    }
)
VALID_PROPOSAL_STATUSES: frozenset[str] = frozenset(
    {"pending", "ratified", "rejected"}
)

_DEFAULT_BOUNDARY_INPUTS: tuple[int, ...] = (
    -8,
    -1,
    0,
    1,
    2,
    7,
    8,
    9,
    15,
    16,
    17,
    63,
    64,
    65,
    255,
    256,
    4095,
    4096,
    4097,
    65535,
    65536,
)

# Regexes for fuzzy intent mining
_ALIGN_BYTE_BEFORE_RE = re.compile(
    r"\b(\d+)\s*-?\s*byte[s]?\s*(?:align(?:ed|ment)?)?", re.IGNORECASE
)
_ALIGN_AFTER_RE = re.compile(
    r"\balign(?:ed|ment)?\s*(?:to|on|at)?\s*(\d+)\s*(?:-?\s*byte[s]?)?\b",
    re.IGNORECASE,
)
_ALIGN_KB_RE = re.compile(
    r"\b(\d+)\s*-?\s*(?:kb|kib)\s*(?:align(?:ed|ment)?)?\b", re.IGNORECASE
)
_ALIGN_PAGE_RE = re.compile(r"\bpage[\s-]*align(?:ed|ment)?\b", re.IGNORECASE)

_RANGE_BRACKET_RE = re.compile(
    r"([\[\(])\s*(-?\d+)\s*(?:,|\.\.)\s*(-?\d+)\s*([\]\)])"
)
_RANGE_BETWEEN_RE = re.compile(
    r"\bbetween\s+(-?\d+)\s+and\s+(-?\d+)\b", re.IGNORECASE
)
_NON_NEGATIVE_RE = re.compile(
    r"\bnon[\s-]*negative\b|\bunsigned\b|\bno[\s-]+negative\b|\bat\s+least\s+0\b|>=\s*0\b",
    re.IGNORECASE,
)
_NON_INCREASING_RE = re.compile(
    r"\bnon[\s-]*increasing\b|\bmonoton(?:ic|ically)?\s+decreasing\b",
    re.IGNORECASE,
)
_MONOTONIC_RE = re.compile(
    r"\bmonoton(?:ic|ically|icity)?\b|\bnon[\s-]*decreasing\b|\bincreasing\b|\bsort(?:ed|ing)?\b|\border[\s-]*preserving\b",
    re.IGNORECASE,
)
_IDEMPOTENT_RE = re.compile(
    r"\bidempoten(?:t|cy)\b|\bfixed[\s-]*point\b|\bcanonical(?:ize|ized)?\b|\bnormaliz(?:e|ed)\b",
    re.IGNORECASE,
)
_NO_OOB_RE = re.compile(
    r"\bno[\s-]*oob\b|\bwithout\s+oob\b|\bno\s+out[\s-]*of[\s-]*bounds\b|\bout[\s-]*of[\s-]*bounds\b|\bbounds[\s-]*check(?:ed)?\b|\bin[\s-]*bounds\b",
    re.IGNORECASE,
)
_TYPE_BOUNDS: tuple[tuple[re.Pattern[str], int, int], ...] = (
    (re.compile(r"\b(?:uint8|u8)\b", re.IGNORECASE), 0, 255),
    (re.compile(r"\b(?:uint16|u16)\b", re.IGNORECASE), 0, 65535),
    (re.compile(r"\b(?:int8|i8)\b", re.IGNORECASE), -128, 127),
)


class RatificationError(ValueError):
    """Raised when a proposal is unratified, rejected, or fails integrity checks."""


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _atomic_write_text(path: Path, content: str) -> None:
    """Write ``content`` to ``path`` using a temporary file and atomic replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _sanitize_toml_params(params: dict[str, Any]) -> dict[str, Any]:
    """Strip ``None`` values and convert non-TOML primitives for ``tomli_w``."""
    clean: dict[str, Any] = {}
    for key, val in params.items():
        if val is None:
            continue
        if isinstance(val, (bool, int, float, str)):
            clean[str(key)] = val
        elif isinstance(val, (list, tuple)):
            clean[str(key)] = [item for item in val if item is not None]
        else:
            clean[str(key)] = str(val)
    return clean


@dataclass
class PropertyInvariant:
    """Single synthesized executable property invariant and `.handbook` rule."""

    invariant_id: str
    description: str
    kind: InvariantKind
    params: dict[str, Any] = field(default_factory=dict)
    handbook_rule: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.invariant_id, str) or not self.invariant_id.strip():
            raise ValueError("PropertyInvariant.invariant_id must be a non-empty string")
        if self.kind not in VALID_INVARIANT_KINDS:
            raise ValueError(
                f"invalid PropertyInvariant.kind {self.kind!r}; "
                f"expected one of {sorted(VALID_INVARIANT_KINDS)}"
            )
        self.params = dict(self.params)

    def to_dict(self) -> dict[str, Any]:
        return {
            "invariant_id": self.invariant_id,
            "description": self.description,
            "kind": self.kind,
            "params": dict(self.params),
            "handbook_rule": self.handbook_rule,
        }


def compute_proposal_digest(proposal: SpecProposal) -> str:
    """Compute a deterministic SHA-256 digest of a proposal's specification payload."""
    payload = {
        "proposal_id": proposal.proposal_id,
        "task_description": proposal.task_description,
        "invariants": [inv.to_dict() for inv in proposal.invariants],
        "fuzz_inputs": [int(x) for x in proposal.fuzz_inputs],
    }
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


@dataclass
class SpecProposal:
    """Synthesized spec proposal awaiting 5-second human/agent ratification."""

    proposal_id: str
    task_description: str
    invariants: list[PropertyInvariant] = field(default_factory=list)
    fuzz_inputs: list[int] = field(default_factory=list)
    status: ProposalStatus = "pending"
    ratified_by: str | None = None
    digest: str = ""
    rejection_reason: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.proposal_id, str) or not self.proposal_id.strip():
            raise ValueError("SpecProposal.proposal_id must be a non-empty string")
        if self.status not in VALID_PROPOSAL_STATUSES:
            raise ValueError(
                f"invalid SpecProposal.status {self.status!r}; "
                f"expected one of {sorted(VALID_PROPOSAL_STATUSES)}"
            )
        self.invariants = list(self.invariants)
        self.fuzz_inputs = [int(x) for x in self.fuzz_inputs]
        if not self.digest:
            self.digest = compute_proposal_digest(self)

    def render_ratification_card(self) -> str:
        """Render a concise, scannable 5-second ratification summary card."""
        lines: list[str] = [
            f"=== SPEC RATIFICATION CARD [{self.proposal_id}] ===",
            f"Status : {self.status.upper()} | Digest: {self.digest[:12]}",
            f"Intent : {self.task_description}",
        ]
        if self.ratified_by:
            lines.append(f"Approver: {self.ratified_by}")
        if self.rejection_reason:
            lines.append(f"Rejected: {self.rejection_reason}")

        lines.append(f"Invariants ({len(self.invariants)}):")
        for idx, inv in enumerate(self.invariants, 1):
            lines.append(
                f"  {idx}. [{inv.kind}] {inv.invariant_id}: {inv.description}"
            )
            if inv.handbook_rule:
                lines.append(f"     rule -> {inv.handbook_rule}")

        if self.fuzz_inputs:
            sample = self.fuzz_inputs[:6]
            if len(self.fuzz_inputs) > 6:
                sample_str = f"{sample} ... ({self.fuzz_inputs[-1]})"
            else:
                sample_str = str(sample)
            lines.append(
                f"Fuzz Inputs ({len(self.fuzz_inputs)}): "
                f"min={min(self.fuzz_inputs)}, max={max(self.fuzz_inputs)}, "
                f"sample={sample_str}"
            )
        else:
            lines.append("Fuzz Inputs (0): none")

        lines.append("Decision: [ratify_proposal] or [reject_proposal]")
        return "\n".join(lines)


def _as_int_sequence(value: Any) -> list[int] | None:
    """Normalize scalar int or int sequence outputs; return ``None`` if invalid."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return [value]
    if isinstance(value, (list, tuple)):
        out: list[int] = []
        for elem in value:
            if isinstance(elem, bool) or not isinstance(elem, int):
                return None
            out.append(elem)
        return out
    return None


def _is_finite_output(value: Any) -> bool:
    if value is None or isinstance(value, bool):
        return False
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, int):
        return True
    if isinstance(value, (list, tuple)):
        return all(_is_finite_output(item) for item in value)
    return False


def _evaluate_invariant(
    inv: PropertyInvariant,
    fn: Callable[..., Any],
    fuzz_inputs: list[int],
    eval_cache: dict[int, tuple[bool, Any, str | None]],
) -> tuple[bool, dict[str, Any] | None]:
    """Check one ``PropertyInvariant`` against ``fn`` across ``fuzz_inputs``."""
    kind = inv.kind

    if kind == "alignment":
        align = int(inv.params["align"])
        for x in fuzz_inputs:
            ok, out, err = eval_cache[x]
            if not ok:
                return False, {
                    "invariant_id": inv.invariant_id,
                    "kind": kind,
                    "input": x,
                    "output": None,
                    "reason": f"raised {err}",
                }
            seq = _as_int_sequence(out)
            if seq is None or not seq:
                return False, {
                    "invariant_id": inv.invariant_id,
                    "kind": kind,
                    "input": x,
                    "output": repr(out),
                    "reason": "expected integer output for alignment check",
                }
            for item in seq:
                if item % align != 0:
                    return False, {
                        "invariant_id": inv.invariant_id,
                        "kind": kind,
                        "input": x,
                        "output": out,
                        "reason": f"{item} is not {align}-byte aligned (remainder {item % align})",
                    }
        return True, None

    if kind == "non_negative":
        min_val = int(inv.params.get("min_value", 0))
        for x in fuzz_inputs:
            ok, out, err = eval_cache[x]
            if not ok:
                return False, {
                    "invariant_id": inv.invariant_id,
                    "kind": kind,
                    "input": x,
                    "output": None,
                    "reason": f"raised {err}",
                }
            seq = _as_int_sequence(out)
            if seq is None or not seq:
                return False, {
                    "invariant_id": inv.invariant_id,
                    "kind": kind,
                    "input": x,
                    "output": repr(out),
                    "reason": "expected integer output for non_negative check",
                }
            for item in seq:
                if item < min_val:
                    return False, {
                        "invariant_id": inv.invariant_id,
                        "kind": kind,
                        "input": x,
                        "output": out,
                        "reason": f"{item} < {min_val}",
                    }
        return True, None

    if kind == "bounds":
        lo = inv.params.get("min_value")
        hi = inv.params.get("max_value")
        inc_lo = bool(inv.params.get("inclusive_min", True))
        inc_hi = bool(inv.params.get("inclusive_max", True))
        for x in fuzz_inputs:
            ok, out, err = eval_cache[x]
            if not ok:
                return False, {
                    "invariant_id": inv.invariant_id,
                    "kind": kind,
                    "input": x,
                    "output": None,
                    "reason": f"raised {err}",
                }
            seq = _as_int_sequence(out)
            if seq is None or not seq:
                return False, {
                    "invariant_id": inv.invariant_id,
                    "kind": kind,
                    "input": x,
                    "output": repr(out),
                    "reason": "expected integer output for bounds check",
                }
            for item in seq:
                if lo is not None:
                    if (inc_lo and item < int(lo)) or (not inc_lo and item <= int(lo)):
                        return False, {
                            "invariant_id": inv.invariant_id,
                            "kind": kind,
                            "input": x,
                            "output": out,
                            "reason": f"{item} violates lower bound {lo}",
                        }
                if hi is not None:
                    if (inc_hi and item > int(hi)) or (not inc_hi and item >= int(hi)):
                        return False, {
                            "invariant_id": inv.invariant_id,
                            "kind": kind,
                            "input": x,
                            "output": out,
                            "reason": f"{item} violates upper bound {hi}",
                        }
        return True, None

    if kind == "no_oob":
        lo = inv.params.get("min_value")
        hi = inv.params.get("max_value")
        for x in fuzz_inputs:
            ok, out, err = eval_cache[x]
            if not ok:
                return False, {
                    "invariant_id": inv.invariant_id,
                    "kind": kind,
                    "input": x,
                    "output": None,
                    "reason": f"out-of-bounds/exception: {err}",
                }
            if not _is_finite_output(out):
                return False, {
                    "invariant_id": inv.invariant_id,
                    "kind": kind,
                    "input": x,
                    "output": repr(out),
                    "reason": "non-finite or null output",
                }
            seq = _as_int_sequence(out)
            if seq is not None:
                for item in seq:
                    if lo is not None and item < int(lo):
                        return False, {
                            "invariant_id": inv.invariant_id,
                            "kind": kind,
                            "input": x,
                            "output": out,
                            "reason": f"OOB underflow: {item} < {lo}",
                        }
                    if hi is not None and item > int(hi):
                        return False, {
                            "invariant_id": inv.invariant_id,
                            "kind": kind,
                            "input": x,
                            "output": out,
                            "reason": f"OOB overflow: {item} > {hi}",
                        }
        return True, None

    if kind == "monotonic":
        direction = str(inv.params.get("direction", "non_decreasing"))
        sorted_xs = sorted(fuzz_inputs)
        prev_scalar: int | None = None
        prev_x: int | None = None
        for x in sorted_xs:
            ok, out, err = eval_cache[x]
            if not ok:
                return False, {
                    "invariant_id": inv.invariant_id,
                    "kind": kind,
                    "input": x,
                    "output": None,
                    "reason": f"raised {err}",
                }
            seq = _as_int_sequence(out)
            if seq is None or not seq:
                return False, {
                    "invariant_id": inv.invariant_id,
                    "kind": kind,
                    "input": x,
                    "output": repr(out),
                    "reason": "expected integer output for monotonic check",
                }
            if len(seq) > 1:
                for a, b in zip(seq, seq[1:]):
                    bad = (a > b) if direction == "non_decreasing" else (a < b)
                    if bad:
                        return False, {
                            "invariant_id": inv.invariant_id,
                            "kind": kind,
                            "input": x,
                            "output": out,
                            "reason": f"sequence not {direction}: {a} vs {b}",
                        }
            cur_scalar = seq[-1] if len(seq) == 1 else seq[0]
            if prev_scalar is not None:
                bad = (
                    (prev_scalar > cur_scalar)
                    if direction == "non_decreasing"
                    else (prev_scalar < cur_scalar)
                )
                if bad:
                    return False, {
                        "invariant_id": inv.invariant_id,
                        "kind": kind,
                        "input": (prev_x, x),
                        "output": (prev_scalar, cur_scalar),
                        "reason": (
                            f"non-monotonic across inputs {prev_x} -> {x}: "
                            f"{prev_scalar} -> {cur_scalar}"
                        ),
                    }
            prev_scalar = cur_scalar
            prev_x = x
        return True, None

    if kind == "idempotent":
        for x in fuzz_inputs:
            ok, out, err = eval_cache[x]
            if not ok:
                return False, {
                    "invariant_id": inv.invariant_id,
                    "kind": kind,
                    "input": x,
                    "output": None,
                    "reason": f"raised {err}",
                }
            try:
                second = fn(out)
            except Exception as exc:
                return False, {
                    "invariant_id": inv.invariant_id,
                    "kind": kind,
                    "input": x,
                    "output": out,
                    "reason": f"second application raised {type(exc).__name__}: {exc}",
                }
            if second != out:
                return False, {
                    "invariant_id": inv.invariant_id,
                    "kind": kind,
                    "input": x,
                    "output": (out, second),
                    "reason": f"fn(fn({x})) == {second!r} != fn({x}) == {out!r}",
                }
        return True, None

    # kind == "custom"
    for x in fuzz_inputs:
        ok, out, err = eval_cache[x]
        if not ok:
            return False, {
                "invariant_id": inv.invariant_id,
                "kind": kind,
                "input": x,
                "output": None,
                "reason": f"raised {err}",
            }
        if not _is_finite_output(out):
            return False, {
                "invariant_id": inv.invariant_id,
                "kind": kind,
                "input": x,
                "output": repr(out),
                "reason": "non-finite or null output",
            }
        if inv.params.get("require_deterministic", True):
            try:
                repeat = fn(x)
            except Exception as exc:
                return False, {
                    "invariant_id": inv.invariant_id,
                    "kind": kind,
                    "input": x,
                    "output": out,
                    "reason": f"repeat invocation raised {type(exc).__name__}: {exc}",
                }
            if repeat != out:
                return False, {
                    "invariant_id": inv.invariant_id,
                    "kind": kind,
                    "input": x,
                    "output": (out, repeat),
                    "reason": f"non-deterministic output: {out!r} vs {repeat!r}",
                }
    return True, None


class SpecMiningOrgan:
    """Mines executable property invariants from fuzzy intent and crystallizes verifiers."""

    @staticmethod
    def _extract_alignments(text: str) -> list[int]:
        alignments: list[int] = []
        seen: set[int] = set()

        for match in _ALIGN_BYTE_BEFORE_RE.finditer(text):
            val = int(match.group(1))
            if val > 0 and val not in seen:
                seen.add(val)
                alignments.append(val)

        for match in _ALIGN_AFTER_RE.finditer(text):
            val = int(match.group(1))
            if val > 0 and val not in seen:
                seen.add(val)
                alignments.append(val)

        for match in _ALIGN_KB_RE.finditer(text):
            val = int(match.group(1)) * 1024
            if val > 0 and val not in seen:
                seen.add(val)
                alignments.append(val)

        if _ALIGN_PAGE_RE.search(text) and 4096 not in seen:
            seen.add(4096)
            alignments.append(4096)

        return alignments

    @staticmethod
    def _extract_bounds(text: str) -> list[tuple[int, int, bool, bool]]:
        bounds: list[tuple[int, int, bool, bool]] = []
        seen: set[tuple[int, int, bool, bool]] = set()

        for match in _RANGE_BRACKET_RE.finditer(text):
            open_br, lo_s, hi_s, close_br = match.groups()
            lo, hi = int(lo_s), int(hi_s)
            if lo > hi:
                lo, hi = hi, lo
            spec = (lo, hi, open_br == "[", close_br == "]")
            if spec not in seen:
                seen.add(spec)
                bounds.append(spec)

        for match in _RANGE_BETWEEN_RE.finditer(text):
            lo, hi = int(match.group(1)), int(match.group(2))
            if lo > hi:
                lo, hi = hi, lo
            spec = (lo, hi, True, True)
            if spec not in seen:
                seen.add(spec)
                bounds.append(spec)

        for pattern, lo, hi in _TYPE_BOUNDS:
            if pattern.search(text):
                spec = (lo, hi, True, True)
                if spec not in seen:
                    seen.add(spec)
                    bounds.append(spec)

        return bounds

    @staticmethod
    def _synthesize_fuzz_inputs(
        alignments: list[int],
        bounds: list[tuple[int, int, bool, bool]],
    ) -> list[int]:
        candidates: set[int] = set(_DEFAULT_BOUNDARY_INPUTS)
        for align in alignments:
            candidates.update(
                {
                    -align,
                    -1,
                    0,
                    1,
                    align - 1,
                    align,
                    align + 1,
                    2 * align - 1,
                    2 * align,
                    2 * align + 1,
                }
            )
        for lo, hi, _, _ in bounds:
            mid = (lo + hi) // 2
            candidates.update({lo - 1, lo, lo + 1, mid, hi - 1, hi, hi + 1})
        return sorted(candidates)

    def mine_spec_from_intent(
        self, task_description: str, *, proposal_id: str | None = None
    ) -> SpecProposal:
        """Synthesize executable property invariants and boundary fuzz inputs from intent."""
        if not isinstance(task_description, str) or not task_description.strip():
            raise ValueError("task_description must be a non-empty string")
        cleaned_desc = task_description.strip()
        pid = (
            proposal_id.strip()
            if isinstance(proposal_id, str) and proposal_id.strip()
            else f"spec-{hashlib.sha256(cleaned_desc.encode('utf-8')).hexdigest()[:12]}"
        )

        invariants: list[PropertyInvariant] = []
        alignments = self._extract_alignments(cleaned_desc)
        bounds = self._extract_bounds(cleaned_desc)

        for align in alignments:
            invariants.append(
                PropertyInvariant(
                    invariant_id=f"alignment_{align}",
                    description=f"Output must satisfy {align}-byte alignment (output % {align} == 0)",
                    kind="alignment",
                    params={"align": align},
                    handbook_rule=f"invariant.alignment.{align}: output % {align} == 0",
                )
            )

        for idx, (lo, hi, inc_lo, inc_hi) in enumerate(bounds):
            left_op = "<=" if inc_lo else "<"
            right_op = "<=" if inc_hi else "<"
            left_br = "[" if inc_lo else "("
            right_br = "]" if inc_hi else ")"
            invariants.append(
                PropertyInvariant(
                    invariant_id=f"bounds_{idx}",
                    description=f"Output must lie within {left_br}{lo}, {hi}{right_br}",
                    kind="bounds",
                    params={
                        "min_value": lo,
                        "max_value": hi,
                        "inclusive_min": inc_lo,
                        "inclusive_max": inc_hi,
                    },
                    handbook_rule=(
                        f"invariant.bounds.{idx}: {lo} {left_op} output {right_op} {hi}"
                    ),
                )
            )

        has_non_negative = bool(_NON_NEGATIVE_RE.search(cleaned_desc))
        if has_non_negative:
            invariants.append(
                PropertyInvariant(
                    invariant_id="non_negative",
                    description="Output must be non-negative (output >= 0)",
                    kind="non_negative",
                    params={"min_value": 0},
                    handbook_rule="invariant.non_negative: output >= 0",
                )
            )

        if _NON_INCREASING_RE.search(cleaned_desc):
            invariants.append(
                PropertyInvariant(
                    invariant_id="monotonic",
                    description="Output must be monotonically non-increasing across sorted inputs",
                    kind="monotonic",
                    params={"direction": "non_increasing"},
                    handbook_rule="invariant.monotonic: for x1 <= x2, fn(x1) >= fn(x2)",
                )
            )
        elif _MONOTONIC_RE.search(cleaned_desc):
            invariants.append(
                PropertyInvariant(
                    invariant_id="monotonic",
                    description="Output must be monotonically non-decreasing across sorted inputs",
                    kind="monotonic",
                    params={"direction": "non_decreasing"},
                    handbook_rule="invariant.monotonic: for x1 <= x2, fn(x1) <= fn(x2)",
                )
            )

        if _IDEMPOTENT_RE.search(cleaned_desc):
            invariants.append(
                PropertyInvariant(
                    invariant_id="idempotent",
                    description="Repeated application must be idempotent (fn(fn(x)) == fn(x))",
                    kind="idempotent",
                    params={"applications": 2},
                    handbook_rule="invariant.idempotent: fn(fn(x)) == fn(x)",
                )
            )

        if _NO_OOB_RE.search(cleaned_desc):
            oob_params: dict[str, Any] = {"forbid_exceptions": True}
            if bounds:
                oob_params["min_value"] = min(lo for lo, _, _, _ in bounds)
                oob_params["max_value"] = max(hi for _, hi, _, _ in bounds)
            elif has_non_negative:
                oob_params["min_value"] = 0
            rule_parts = ["no IndexError/OverflowError"]
            if "min_value" in oob_params:
                rule_parts.append(f"output >= {oob_params['min_value']}")
            if "max_value" in oob_params:
                rule_parts.append(f"output <= {oob_params['max_value']}")
            invariants.append(
                PropertyInvariant(
                    invariant_id="no_oob",
                    description="Execution must remain bounded without out-of-bounds indexing or overflow",
                    kind="no_oob",
                    params=oob_params,
                    handbook_rule="invariant.no_oob: " + " and ".join(rule_parts),
                )
            )

        if not invariants:
            invariants.append(
                PropertyInvariant(
                    invariant_id="custom_deterministic_total",
                    description="Candidate must terminate cleanly with deterministic, finite output",
                    kind="custom",
                    params={"require_deterministic": True, "require_finite": True},
                    handbook_rule="invariant.custom: fn(x) is deterministic and finite",
                )
            )

        fuzz_inputs = self._synthesize_fuzz_inputs(alignments, bounds)
        return SpecProposal(
            proposal_id=pid,
            task_description=cleaned_desc,
            invariants=invariants,
            fuzz_inputs=fuzz_inputs,
            status="pending",
            ratified_by=None,
        )

    def render_ratification_card(self, proposal: SpecProposal) -> str:
        """Render a concise 5-second ratification summary for ``proposal``."""
        return proposal.render_ratification_card()

    def ratify_proposal(
        self, proposal: SpecProposal, approver: str = "human"
    ) -> SpecProposal:
        """Ratify a pending proposal after verifying its immutable content digest."""
        if not isinstance(approver, str) or not approver.strip():
            raise ValueError("approver must be a non-empty string")
        if proposal.status != "pending":
            raise RatificationError(
                f"cannot ratify proposal {proposal.proposal_id!r} in status {proposal.status!r}"
            )
        expected_digest = compute_proposal_digest(proposal)
        if not hmac.compare_digest(proposal.digest, expected_digest):
            raise RatificationError(
                f"proposal {proposal.proposal_id!r} digest mismatch; refusing ratification"
            )
        proposal.status = "ratified"
        proposal.ratified_by = approver.strip()
        proposal.rejection_reason = None
        return proposal

    def reject_proposal(self, proposal: SpecProposal, reason: str) -> SpecProposal:
        """Reject a pending proposal with an explicit audit reason."""
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("rejection reason must be a non-empty string")
        if proposal.status != "pending":
            raise RatificationError(
                f"cannot reject proposal {proposal.proposal_id!r} in status {proposal.status!r}"
            )
        proposal.status = "rejected"
        proposal.ratified_by = None
        proposal.rejection_reason = reason.strip()
        return proposal

    def crystallize_verifier(
        self, proposal: SpecProposal, out_dir: Path | str
    ) -> dict[str, Any]:
        """Fail closed unless ratified; write ``ratified_handbook.toml`` and return verifier."""
        if proposal.status != "ratified":
            raise RatificationError(
                f"fail-closed: cannot crystallize proposal {proposal.proposal_id!r} "
                f"with status={proposal.status!r}; explicit ratification required"
            )
        if not proposal.invariants:
            raise RatificationError(
                f"fail-closed: proposal {proposal.proposal_id!r} has no invariants"
            )
        expected_digest = compute_proposal_digest(proposal)
        if not proposal.digest or not hmac.compare_digest(
            proposal.digest, expected_digest
        ):
            raise RatificationError(
                f"fail-closed: proposal {proposal.proposal_id!r} digest integrity check failed"
            )

        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        handbook_path = out_path / "ratified_handbook.toml"

        invariants_table: dict[str, Any] = {}
        for inv in proposal.invariants:
            invariants_table[inv.invariant_id] = {
                "invariant_id": inv.invariant_id,
                "description": inv.description,
                "kind": inv.kind,
                "handbook_rule": inv.handbook_rule,
                "params": _sanitize_toml_params(inv.params),
            }

        handbook_doc: dict[str, Any] = {
            "schema_version": "soma.spec_handbook/0.1",
            "proposal_id": proposal.proposal_id,
            "task_description": proposal.task_description,
            "status": proposal.status,
            "ratified_by": proposal.ratified_by or "human",
            "digest": proposal.digest,
            "fuzz_inputs": [int(x) for x in proposal.fuzz_inputs],
            "invariants": invariants_table,
        }
        toml_text = tomli_w.dumps(handbook_doc)
        _atomic_write_text(handbook_path, toml_text)

        # Snapshot invariants and fuzz inputs into the closure so later mutations cannot weaken it.
        frozen_invariants = tuple(
            PropertyInvariant(
                invariant_id=inv.invariant_id,
                description=inv.description,
                kind=inv.kind,
                params=dict(inv.params),
                handbook_rule=inv.handbook_rule,
            )
            for inv in proposal.invariants
        )
        frozen_inputs = list(proposal.fuzz_inputs)
        frozen_id = proposal.proposal_id
        frozen_digest = proposal.digest

        def check_candidate(fn: Callable[..., Any]) -> dict[str, Any]:
            if not callable(fn):
                raise TypeError("candidate must be callable")
            eval_cache: dict[int, tuple[bool, Any, str | None]] = {}
            for x in frozen_inputs:
                try:
                    eval_cache[x] = (True, fn(x), None)
                except Exception as exc:
                    eval_cache[x] = (False, None, f"{type(exc).__name__}: {exc}")

            passed_count = 0
            failed_invariants: list[str] = []
            failures: list[dict[str, Any]] = []

            for inv in frozen_invariants:
                ok, detail = _evaluate_invariant(inv, fn, frozen_inputs, eval_cache)
                if ok:
                    passed_count += 1
                else:
                    failed_invariants.append(inv.invariant_id)
                    if detail is not None:
                        failures.append(detail)

            return {
                "passed": len(failed_invariants) == 0,
                "passed_count": passed_count,
                "total_count": len(frozen_invariants),
                "failed_invariants": failed_invariants,
                "failures": failures,
                "tested_inputs": len(frozen_inputs),
                "proposal_id": frozen_id,
                "digest": frozen_digest,
            }

        return {
            "proposal_id": proposal.proposal_id,
            "digest": proposal.digest,
            "ratified_by": proposal.ratified_by or "human",
            "handbook_path": handbook_path,
            "invariant_count": len(frozen_invariants),
            "check_candidate": check_candidate,
        }


__all__ = [
    "InvariantKind",
    "PropertyInvariant",
    "ProposalStatus",
    "RatificationError",
    "SpecMiningOrgan",
    "SpecProposal",
    "VALID_INVARIANT_KINDS",
    "VALID_PROPOSAL_STATUSES",
    "compute_proposal_digest",
]

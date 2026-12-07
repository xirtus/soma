# SPDX-License-Identifier: GPL-3.0-or-later
"""Adversarial Self-Play Code Curriculum ("Self-Play for Code").

Pure Python stdlib curriculum engine that takes real Rust/Python functions and
structs, injects subtle invariant faults across 4 difficulty levels, adapts
difficulty automatically from rolling pass rates, and emits solved hard cases
(difficulty >= 2) into ``.soma/refinery/`` JSONL traces for ``soma sleep``.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

Language = Literal["rust", "python"]

_ALIGNMENT_SHIFTS: dict[str, str] = {
    "4096": "2048",
    "2048": "1024",
    "1024": "512",
    "512": "256",
    "256": "128",
    "128": "64",
    "64": "32",
    "32": "16",
    "16": "8",
    "8": "4",
    "4": "2",
}

_WIDTH_SWAPS: dict[str, str] = {
    "u64": "u32",
    "u32": "u64",
    "i64": "i32",
    "i32": "i64",
    "usize": "u32",
    "isize": "i32",
    "u16": "u8",
    "u8": "u16",
    "c_uint64": "c_uint32",
    "c_uint32": "c_uint64",
    "c_int64": "c_int32",
    "c_int32": "c_int64",
    "c_size_t": "c_uint32",
}

_RE_LE = re.compile(r"(?<![<\-=!])<=(?![>=])")
_RE_GE = re.compile(r"(?<![<\-=!])>=(?![>=])")
_RE_LT = re.compile(r"(?<=\s)<(?=\s)")
_RE_GT = re.compile(r"(?<=\s)>(?=\s)")
_RE_ALIGN_CONST = re.compile(
    r"(?<![.\w])(" + "|".join(_ALIGNMENT_SHIFTS.keys()) + r")(?![.\w])"
)
_RE_PLUS_MINUS_ONE = re.compile(r"(?<=\s)([+-])\s+1(?![.\w])")
_RE_INT_LIT = re.compile(r"(?<![.\w])([1-9][0-9]*)(?![.\w])")

_RE_REPR_C_ALIGN = re.compile(r"#\[repr\(C,\s*align\((\d+)\)\)\]")
_RE_REPR_C = re.compile(r"#\[repr\(C\)\]")
_RE_REPR_ALIGN = re.compile(r"#\[repr\(align\((\d+)\)\)\]")
_RE_CTYPES_PACK = re.compile(r"(_pack_\s*=\s*)(\d+)")
_RE_STRUCT_ENDIAN = re.compile(r"""(struct\.(?:pack|unpack|Struct)\(\s*["'])([<>!@=])""")
_RE_HEX_LIT = re.compile(r"(?<![.\w])(0[xX])([0-9a-fA-F]+)(?![.\w])")
_RE_ABI_OFFSET = re.compile(
    r"(\b\w*(?:offset|stride|align|reg|mask|slot)\w*\s*(?:=|\+)\s*)(\d+)(?![.\w])",
    re.IGNORECASE,
)
_RE_WIDTH_TYPE = re.compile(
    r"\b(" + "|".join(re.escape(k) for k in _WIDTH_SWAPS.keys()) + r")\b"
)

_RE_RUST_LOCK_LINE = re.compile(
    r"^(\s*)(?:let\s+(?:mut\s+)?([A-Za-z_]\w*)\s*=\s*)?"
    r"([A-Za-z_][\w.:]*)\.(lock|write|read)\(\)(?:\.[A-Za-z_]\w*\(\))*\s*;\s*$"
)
_RE_PY_ACQUIRE_LINE = re.compile(r"^(\s*)([A-Za-z_][\w.]*)\.acquire\(\)\s*$")
_RE_PY_WITH_LOCK = re.compile(r"^(\s*)with\s+([A-Za-z_][\w.]*lock\w*)\s*:\s*$", re.IGNORECASE)
_RE_RUST_IF = re.compile(r"^(\s*(?:else\s+)?if\s+)(.+?)(\s*\{\s*(?://.*)?)$")
_RE_PY_IF = re.compile(r"^(\s*(?:el)?if\s+)(.+?)(:\s*(?:#.*)?)$")
_RE_RUST_ASSERT = re.compile(r"\b((?:debug_)?assert!)\(([^)]+)\)")
_RE_PY_ASSERT = re.compile(r"^(\s*assert\s+)(.+?)(\s*(?:#.*)?)$")
_RE_BOOL_OP = re.compile(r"(?<=\s)(&&|\|\||and|or)(?=\s)")

_RUST_FIELD_LINE = re.compile(r"^(\s*(?:pub(?:\([^)]*\))?\s+)?[A-Za-z_]\w*\s*:\s*[^,]+,\s*)$")
_PY_CTYPES_FIELD_LINE = re.compile(r"""^(\s*\(\s*["'][^"']+["']\s*,\s*[^)]+\)\s*,\s*)$""")


@dataclass
class SelfPlayTask:
    """Single adversarial code-repair task emitted by :class:`SelfPlayCurriculum`."""

    task_id: str
    source_file: str
    language: Language
    difficulty: int
    mutation_kinds: list[str]
    broken_code: str
    reference_code: str
    invariant_hint: str
    digest: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "source_file": self.source_file,
            "language": self.language,
            "difficulty": int(self.difficulty),
            "mutation_kinds": list(self.mutation_kinds),
            "broken_code": self.broken_code,
            "reference_code": self.reference_code,
            "invariant_hint": self.invariant_hint,
            "digest": self.digest,
        }


def _detect_language(source_file: str, code: str) -> Language:
    lower = source_file.lower()
    if lower.endswith(".rs"):
        return "rust"
    if lower.endswith(".py"):
        return "python"
    rust_markers = ("fn ", "pub struct ", "#[repr", "let mut ", ".lock()", "-> ")
    if any(m in code for m in rust_markers):
        return "rust"
    return "python"


def _compute_digest(*parts: str) -> str:
    payload = "\x1f".join(parts).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _line_of_offset(text: str, offset: int) -> int:
    return text.count("\n", 0, offset)


def _apply_span_edit(text: str, start: int, end: int, replacement: str) -> str:
    return text[:start] + replacement + text[end:]


def _collect_level1_candidates(
    code: str,
    *,
    excluded_lines: set[int] | None = None,
) -> tuple[list[tuple[str, int, int, str]], list[tuple[str, int, int, str]]]:
    """Return (primary, secondary) Level 1 boundary/alignment edit candidates."""
    excluded = excluded_lines or set()
    primary: list[tuple[str, int, int, str]] = []
    secondary: list[tuple[str, int, int, str]] = []

    for pattern, repl in (
        (_RE_LE, "<"),
        (_RE_GE, ">"),
        (_RE_LT, "<="),
        (_RE_GT, ">="),
    ):
        for m in pattern.finditer(code):
            if _line_of_offset(code, m.start()) in excluded:
                continue
            primary.append(("boundary_comparison_flip", m.start(), m.end(), repl))

    for m in _RE_ALIGN_CONST.finditer(code):
        if _line_of_offset(code, m.start()) in excluded:
            continue
        orig = m.group(1)
        shifted = _ALIGNMENT_SHIFTS[orig]
        primary.append(("alignment_constant_shift", m.start(1), m.end(1), shifted))

    for m in _RE_PLUS_MINUS_ONE.finditer(code):
        if _line_of_offset(code, m.start()) in excluded:
            continue
        flipped = "-" if m.group(1) == "+" else "+"
        secondary.append(("off_by_one_arithmetic", m.start(1), m.end(1), flipped))

    if not primary and not secondary:
        for m in _RE_INT_LIT.finditer(code):
            if _line_of_offset(code, m.start()) in excluded:
                continue
            val = int(m.group(1))
            new_val = val - 1 if val > 1 else val + 1
            secondary.append(("off_by_one_literal", m.start(1), m.end(1), str(new_val)))

    return primary, secondary


def _collect_level2_candidates(
    code: str,
    *,
    excluded_lines: set[int] | None = None,
) -> tuple[list[tuple[str, int, int, str]], list[tuple[str, int, int, str]]]:
    """Return (primary, secondary) Level 2 ABI/struct/register edit candidates."""
    excluded = excluded_lines or set()
    primary: list[tuple[str, int, int, str]] = []
    secondary: list[tuple[str, int, int, str]] = []

    for m in _RE_REPR_C_ALIGN.finditer(code):
        if _line_of_offset(code, m.start()) in excluded:
            continue
        align_val = int(m.group(1))
        broken_align = 1 if align_val != 1 else 2
        primary.append(
            ("abi_repr_break", m.start(), m.end(), f"#[repr(C, align({broken_align}))]")
        )

    for m in _RE_REPR_C.finditer(code):
        if _line_of_offset(code, m.start()) in excluded:
            continue
        primary.append(("abi_repr_break", m.start(), m.end(), "#[repr(packed)]"))

    for m in _RE_REPR_ALIGN.finditer(code):
        if _line_of_offset(code, m.start()) in excluded:
            continue
        align_val = int(m.group(1))
        broken_align = 1 if align_val != 1 else 2
        primary.append(
            ("abi_repr_break", m.start(), m.end(), f"#[repr(align({broken_align}))]")
        )

    for m in _RE_CTYPES_PACK.finditer(code):
        if _line_of_offset(code, m.start()) in excluded:
            continue
        pack_val = int(m.group(2))
        broken_pack = 1 if pack_val != 1 else 2
        primary.append(("abi_repr_break", m.start(2), m.end(2), str(broken_pack)))

    for m in _RE_STRUCT_ENDIAN.finditer(code):
        if _line_of_offset(code, m.start()) in excluded:
            continue
        flipped = ">" if m.group(2) != ">" else "<"
        primary.append(("abi_endian_flip", m.start(2), m.end(2), flipped))

    for m in _RE_HEX_LIT.finditer(code):
        if _line_of_offset(code, m.start()) in excluded:
            continue
        prefix, hex_digits = m.group(1), m.group(2)
        val = int(hex_digits, 16)
        mutated_val = val ^ 0x4
        width = len(hex_digits)
        has_upper = any(c.isupper() for c in hex_digits)
        fmt = f"{{:0{width}{'X' if has_upper else 'x'}}}"
        primary.append(("register_mask_invert", m.start(), m.end(), prefix + fmt.format(mutated_val)))

    for m in _RE_ABI_OFFSET.finditer(code):
        if _line_of_offset(code, m.start()) in excluded:
            continue
        val = int(m.group(2))
        primary.append(("abi_offset_shift", m.start(2), m.end(2), str(val + 4)))

    # Struct field reordering (adjacent field declarations)
    lines = code.splitlines(keepends=True)
    offsets: list[int] = []
    pos = 0
    for ln in lines:
        offsets.append(pos)
        pos += len(ln)

    for idx in range(len(lines) - 1):
        if idx in excluded or (idx + 1) in excluded:
            continue
        l1, l2 = lines[idx], lines[idx + 1]
        is_rust_pair = _RUST_FIELD_LINE.match(l1) and _RUST_FIELD_LINE.match(l2)
        is_py_pair = _PY_CTYPES_FIELD_LINE.match(l1) and _PY_CTYPES_FIELD_LINE.match(l2)
        if is_rust_pair or is_py_pair:
            if l1.strip() != l2.strip():
                span_start = offsets[idx]
                span_end = offsets[idx + 1] + len(l2)
                primary.append(("abi_field_reorder", span_start, span_end, l2 + l1))

    for m in _RE_WIDTH_TYPE.finditer(code):
        if _line_of_offset(code, m.start()) in excluded:
            continue
        secondary.append(("abi_width_mismatch", m.start(1), m.end(1), _WIDTH_SWAPS[m.group(1)]))

    return primary, secondary


def _is_negative_guard(cond: str) -> bool:
    c = cond.strip()
    c_low = c.lower()
    if c.startswith("!") and "is_null" in c_low:
        return False
    return any(
        tok in c_low
        for tok in (
            ".is_null()",
            ".is_none()",
            ".is_empty()",
            "is none",
            "== 0",
            "== none",
            "not ",
            "len(",
        )
    ) and ("is none" in c_low or ".is_null()" in c_low or ".is_none()" in c_low or ".is_empty()" in c_low or "== 0" in c_low or c_low.startswith("not "))


def _collect_level3_candidates(
    code: str,
    *,
    excluded_lines: set[int] | None = None,
) -> tuple[list[tuple[str, int, int, str]], list[tuple[str, int, int, str]]]:
    """Return (primary, secondary) Level 3 lock-ordering and guard fault candidates."""
    excluded = excluded_lines or set()
    primary: list[tuple[str, int, int, str]] = []
    secondary: list[tuple[str, int, int, str]] = []

    lines = code.splitlines(keepends=True)
    offsets: list[int] = []
    pos = 0
    for ln in lines:
        offsets.append(pos)
        pos += len(ln)

    # 1. Consecutive lock acquisitions (Rust .lock/.write/.read or Python .acquire / with lock:)
    for idx in range(len(lines) - 1):
        if idx in excluded or (idx + 1) in excluded:
            continue
        l1, l2 = lines[idx], lines[idx + 1]
        m1_rust = _RE_RUST_LOCK_LINE.match(l1.rstrip("\r\n"))
        m2_rust = _RE_RUST_LOCK_LINE.match(l2.rstrip("\r\n"))
        if m1_rust and m2_rust:
            bind1 = m1_rust.group(2)
            recv1, recv2 = m1_rust.group(3), m2_rust.group(3)
            if recv1 != recv2 and (bind1 is None or bind1 not in l2):
                span_start = offsets[idx]
                span_end = offsets[idx + 1] + len(l2)
                primary.append(("lock_order_swap", span_start, span_end, l2 + l1))
            continue

        m1_py = _RE_PY_ACQUIRE_LINE.match(l1.rstrip("\r\n"))
        m2_py = _RE_PY_ACQUIRE_LINE.match(l2.rstrip("\r\n"))
        if m1_py and m2_py and m1_py.group(2) != m2_py.group(2):
            span_start = offsets[idx]
            span_end = offsets[idx + 1] + len(l2)
            primary.append(("lock_order_swap", span_start, span_end, l2 + l1))
            continue

        m1_with = _RE_PY_WITH_LOCK.match(l1.rstrip("\r\n"))
        m2_with = _RE_PY_WITH_LOCK.match(l2.rstrip("\r\n"))
        if m1_with and m2_with and m1_with.group(2) != m2_with.group(2):
            # Swap the lock expressions while preserving indentation levels.
            new_l1 = l1.replace(m1_with.group(2), m2_with.group(2), 1)
            new_l2 = l2.replace(m2_with.group(2), m1_with.group(2), 1)
            span_start = offsets[idx]
            span_end = offsets[idx + 1] + len(l2)
            primary.append(("lock_order_swap", span_start, span_end, new_l1 + new_l2))

    # 2. Bounds / null guard removal (if idx < len -> if true / if True)
    for idx, ln in enumerate(lines):
        if idx in excluded:
            continue
        raw = ln.rstrip("\r\n")
        m_rust_if = _RE_RUST_IF.match(raw)
        if m_rust_if:
            cond = m_rust_if.group(2).strip()
            if cond not in ("true", "false"):
                repl_cond = "false" if _is_negative_guard(cond) else "true"
                start = offsets[idx] + m_rust_if.start(2)
                end = offsets[idx] + m_rust_if.end(2)
                primary.append(("guard_bypass", start, end, repl_cond))
            continue

        m_py_if = _RE_PY_IF.match(raw)
        if m_py_if:
            cond = m_py_if.group(2).strip()
            if cond not in ("True", "False"):
                repl_cond = "False" if _is_negative_guard(cond) else "True"
                start = offsets[idx] + m_py_if.start(2)
                end = offsets[idx] + m_py_if.end(2)
                primary.append(("guard_bypass", start, end, repl_cond))
            continue

        m_py_assert = _RE_PY_ASSERT.match(raw)
        if m_py_assert and m_py_assert.group(2).strip() != "True":
            start = offsets[idx] + m_py_assert.start(2)
            end = offsets[idx] + m_py_assert.end(2)
            secondary.append(("guard_assert_bypass", start, end, "True"))

    for m in _RE_RUST_ASSERT.finditer(code):
        if _line_of_offset(code, m.start()) in excluded:
            continue
        if m.group(2).strip() != "true":
            secondary.append(("guard_assert_bypass", m.start(2), m.end(2), "true"))

    for m in _RE_BOOL_OP.finditer(code):
        if _line_of_offset(code, m.start()) in excluded:
            continue
        op = m.group(1)
        flipped = {"&&": "||", "||": "&&", "and": "or", "or": "and"}[op]
        secondary.append(("guard_logic_invert", m.start(1), m.end(1), flipped))

    return primary, secondary


def _apply_single_level(
    code: str,
    level: int,
    rng: random.Random,
    *,
    excluded_lines: set[int] | None = None,
) -> tuple[str, str, set[int]] | None:
    """Apply one mutation from ``level`` (1, 2, or 3). Returns (new_code, kind, touched_lines)."""
    collectors = {
        1: _collect_level1_candidates,
        2: _collect_level2_candidates,
        3: _collect_level3_candidates,
    }
    primary, secondary = collectors[level](code, excluded_lines=excluded_lines)
    pool = primary if primary else secondary
    if not pool:
        return None
    kind, start, end, repl = rng.choice(pool)
    start_line = _line_of_offset(code, start)
    end_line = _line_of_offset(code, max(start, end - 1))
    touched = set(range(start_line, end_line + 1))
    mutated = _apply_span_edit(code, start, end, repl)
    if mutated == code:
        return None
    return mutated, kind, touched


def inject_code_mutation(
    code: str,
    difficulty: int,
    seed: int = 0,
) -> tuple[str, list[str]]:
    """Inject invariant faults into ``code`` according to ``difficulty`` (1..=4).

    - Level 1: Boundary / off-by-one (comparison flips, alignment constants).
    - Level 2: ABI / struct / register fault (``repr(C)``, field order, hex masks).
    - Level 3: Lock ordering / guard fault (``.lock()`` swaps, bounds/null guard removal).
    - Level 4: Compound multi-invariant (2+ orthogonal mutations simultaneously).
    """
    if difficulty not in (1, 2, 3, 4):
        raise ValueError(f"difficulty must be in 1..=4, got {difficulty!r}")
    if not code or not code.strip():
        raise ValueError("code must be a non-empty source snippet")

    rng = random.Random(seed)

    if difficulty in (1, 2, 3):
        result = _apply_single_level(code, difficulty, rng)
        if result is not None:
            mutated, kind, _ = result
            return mutated, [kind]
        # Deterministic fallback to another applicable level if snippet lacks level-specific tokens.
        for fallback_lvl in (1, 2, 3):
            if fallback_lvl == difficulty:
                continue
            res = _apply_single_level(code, fallback_lvl, rng)
            if res is not None:
                mutated, kind, _ = res
                return mutated, [kind]
        raise ValueError(f"No invariant mutation sites found for difficulty={difficulty}")

    # Level 4: Compound multi-invariant (apply 2+ orthogonal mutations simultaneously).
    # Order Level 3 -> Level 2 -> Level 1 so guard removal does not erase a Level 1 edit
    # on a different line, while shuffling pairs deterministically via seed.
    level_order = [3, 2, 1]
    rng.shuffle(level_order)
    # Place 3 before 1 if both appear so guard bypass doesn't swallow a comparison flip.
    if level_order.index(1) < level_order.index(3):
        i1, i3 = level_order.index(1), level_order.index(3)
        level_order[i1], level_order[i3] = level_order[i3], level_order[i1]

    current = code
    kinds: list[str] = []
    excluded_lines: set[int] = set()

    for lvl in level_order:
        res = _apply_single_level(current, lvl, rng, excluded_lines=excluded_lines)
        if res is not None:
            new_code, kind, touched = res
            current = new_code
            kinds.append(kind)
            excluded_lines.update(touched)
            # Re-index excluded_lines conservatively only if line count changed;
            # since lock_order_swap / abi_field_reorder preserve line counts,
            # line indices stay stable across edits.

    # Ensure at least 2 orthogonal mutations if only 1 distinct level matched.
    if len(kinds) < 2:
        for lvl in level_order:
            res = _apply_single_level(current, lvl, rng, excluded_lines=excluded_lines)
            if res is not None:
                new_code, kind, touched = res
                current = new_code
                kinds.append(kind)
                excluded_lines.update(touched)
                if len(kinds) >= 2:
                    break

    if len(kinds) < 2 or current == code:
        # Last resort: relax excluded_lines on a distinct operator so compound fault succeeds.
        for lvl in level_order:
            res = _apply_single_level(current, lvl, rng, excluded_lines=None)
            if res is not None:
                new_code, kind, _ = res
                if new_code != current:
                    current = new_code
                    kinds.append(kind)
                    if len(kinds) >= 2:
                        break

    if not kinds or current == code:
        raise ValueError("No invariant mutation sites found for compound Level 4 mutation")

    return current, kinds


def _build_invariant_hint(difficulty: int, mutation_kinds: list[str], language: Language) -> str:
    kinds_str = ", ".join(mutation_kinds)
    if difficulty == 1:
        scope = "boundary or alignment invariant"
    elif difficulty == 2:
        scope = "ABI layout, struct offset, or register bitmask invariant"
    elif difficulty == 3:
        scope = "lock acquisition ordering or bounds/null guard invariant"
    else:
        scope = "compound multi-invariant fault across orthogonal subsystems"
    return f"Level {difficulty} ({language}) {scope}: repair [{kinds_str}]"


@dataclass
class SelfPlayCurriculum:
    """Adaptive self-play curriculum with rolling escalation and hard-win refinery emission."""

    current_difficulty: int = 1
    rolling_window: list[bool] = field(default_factory=list)
    escalate_threshold: float = 0.85
    deescalate_threshold: float = 0.30
    hard_wins: list[dict[str, Any]] = field(default_factory=list)
    window_size: int = 10

    def __post_init__(self) -> None:
        self.current_difficulty = max(1, min(4, int(self.current_difficulty)))
        if self.window_size < 1:
            raise ValueError("window_size must be >= 1")

    def rolling_pass_rate(self) -> float:
        if not self.rolling_window:
            return 0.0
        return sum(1 for passed in self.rolling_window if passed) / len(self.rolling_window)

    def generate_batch(
        self,
        source_snippets: list[tuple[str, str]],
        batch_size: int = 4,
        seed: int = 0,
    ) -> list[SelfPlayTask]:
        """Generate ``batch_size`` mutated tasks at ``self.current_difficulty``."""
        if not source_snippets or batch_size <= 0:
            return []

        tasks: list[SelfPlayTask] = []
        for idx in range(batch_size):
            source_file, ref_code = source_snippets[idx % len(source_snippets)]
            item_seed = seed + idx * 101
            broken_code, mutation_kinds = inject_code_mutation(
                ref_code,
                difficulty=self.current_difficulty,
                seed=item_seed,
            )
            language = _detect_language(source_file, ref_code)
            digest = _compute_digest(
                source_file,
                str(self.current_difficulty),
                ",".join(mutation_kinds),
                broken_code,
                ref_code,
            )
            task_id = f"sp-L{self.current_difficulty}-{digest[:12]}"
            hint = _build_invariant_hint(self.current_difficulty, mutation_kinds, language)
            tasks.append(
                SelfPlayTask(
                    task_id=task_id,
                    source_file=source_file,
                    language=language,
                    difficulty=self.current_difficulty,
                    mutation_kinds=mutation_kinds,
                    broken_code=broken_code,
                    reference_code=ref_code,
                    invariant_hint=hint,
                    digest=digest,
                )
            )
        return tasks

    def record_outcome(
        self,
        task: SelfPlayTask,
        solved: bool,
        verified_fix: str | None = None,
        refinery_jsonl: Path | None = None,
    ) -> dict[str, Any]:
        """Record solve outcome, adapt difficulty over rolling window, and emit hard wins."""
        prev_difficulty = self.current_difficulty
        self.rolling_window.append(bool(solved))
        if len(self.rolling_window) > self.window_size:
            self.rolling_window = self.rolling_window[-self.window_size :]

        pass_rate = self.rolling_pass_rate()
        window_count = len(self.rolling_window)
        transition = "steady"

        if window_count >= self.window_size:
            if pass_rate > self.escalate_threshold and self.current_difficulty < 4:
                self.current_difficulty += 1
                transition = "escalated"
                self.rolling_window.clear()
            elif pass_rate < self.deescalate_threshold and self.current_difficulty > 1:
                self.current_difficulty -= 1
                transition = "deescalated"
                self.rolling_window.clear()

        hard_win_recorded = False
        refinery_written = False
        if solved and task.difficulty >= 2:
            fix_text = verified_fix if verified_fix is not None else task.reference_code
            entry: dict[str, Any] = {
                "task_id": task.task_id,
                "source_file": task.source_file,
                "language": task.language,
                "difficulty": int(task.difficulty),
                "mutation_kinds": list(task.mutation_kinds),
                "broken_code": task.broken_code,
                "verified_fix": fix_text,
                "invariant_hint": task.invariant_hint,
                "digest": task.digest,
            }
            self.hard_wins.append(entry)
            hard_win_recorded = True

            if refinery_jsonl is not None:
                out_path = Path(refinery_jsonl)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                with out_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(entry, sort_keys=True) + "\n")
                refinery_written = True

        return {
            "task_id": task.task_id,
            "solved": bool(solved),
            "task_difficulty": int(task.difficulty),
            "previous_difficulty": prev_difficulty,
            "current_difficulty": self.current_difficulty,
            "transition": transition,
            "rolling_pass_rate": pass_rate,
            "window_count": window_count,
            "hard_win_recorded": hard_win_recorded,
            "hard_wins_total": len(self.hard_wins),
            "refinery_written": refinery_written,
        }

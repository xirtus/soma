# SPDX-License-Identifier: Apache-2.0
"""Zero-LLM, zero-dependency static Rust pre-filter (Verifier-Prefix Critic).

Runs in sub-millisecond latency (Python stdlib only, UTF-8 byte-level scanning)
before invoking `cargo test` to reject structurally broken LLM patches while
keeping false rejects at 0%.
"""
from __future__ import annotations

import re
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from .patch import PatchError, parse_reply

# ---------------------------------------------------------------------------
# Public result type
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StaticGateResult:
    """Structured outcome of static pre-filter validation."""

    ok: bool
    reason: str
    checks_failed: tuple[str, ...]
    elapsed_us: int
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "reason": self.reason,
            "checks_failed": list(self.checks_failed),
            "elapsed_us": self.elapsed_us,
            "details": self.details,
        }


# ---------------------------------------------------------------------------
# Compiled byte-level Rust lexer patterns (pure ASCII fast paths in C)
# ---------------------------------------------------------------------------

# Next lexically significant construct in UTF-8 Rust bytes.
_B_CODE_TOKEN_RE = re.compile(rb"//|/\*|\*/|[\"'{}()\[\]]")

# Inside /* ... */ block comments, only /* and */ matter (Rust nests them).
_B_BLOCK_CMT_RE = re.compile(rb"/\*|\*/")

# Inside "..." / b"..." / c"..." strings, skip straight to escape or closing quote.
_B_STR_BODY_RE = re.compile(rb'\\.|"', re.S)

# Valid closed character literal starting at `'`.
# Matches ASCII escapes (\x00-\x7f, \u{...}, single escapes) or any single UTF-8 codepoint.
_B_CHAR_LIT_RE = re.compile(
    rb"'(?:\\(?:x[0-7][0-9a-fA-F]|u\{[0-9a-fA-F_]{1,6}\}|['\"\\nrt0])"
    rb"|[^\\'\n\r\x80-\xff]"
    rb"|[\xc2-\xdf][\x80-\xbf]"
    rb"|[\xe0-\xef][\x80-\xbf]{2}"
    rb"|[\xf0-\xf4][\x80-\xbf]{3})'"
)

# Valid closed byte literal starting at `'` (right after `b`).
_B_BYTE_LIT_RE = re.compile(
    rb"'(?:\\(?:x[0-9a-fA-F]{2}|['\"\\nrt0])|[\x20-\x26\x28-\x5b\x5d-\x7e])'"
)

# Lifetime or loop label: `'ident`, `'r#ident`, or Unicode lifetime `'α`.
_B_LIFETIME_RE = re.compile(rb"'(?:r#)?(?:[A-Za-z_]|[\x80-\xff])[\w\x80-\xff]*", re.A)

# Illegal raw control bytes (everything < 0x20 except \t, \n, \r, plus DEL 0x7f).
_B_ILLEGAL_CTRL_RE = re.compile(rb"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

# Placeholder macros in stripped code (comments & strings already removed).
_B_PLACEHOLDER_RE = re.compile(rb"\b(?:todo|unimplemented)\s*!", re.A)

# `#[cfg(test)]` attribute directly preceding a `mod` block.
_B_CFG_TEST_MOD_RE = re.compile(
    rb"#\[\s*cfg\s*\(\s*test\s*\)\s*\]"
    rb"(?:\s*#\[[^\]]*\])*"
    rb"\s*(?:pub(?:\s*\([^)]*\))?\s+)?mod\s+\w+\s*\{",
    re.A,
)

# `#[cfg(...)]` / `#[cfg_attr(...)]` attribute check (for conditional duplicate fns).
_B_CFG_ATTR_RE = re.compile(rb"#\[\s*cfg(?:_attr)?\s*\(", re.A)

# Literal-anchored `pub` declaration finder (~16 us/file).
_B_PUB_ITEM_RE = re.compile(
    rb"\bpub(?:\s*\([^)]*\))?\s+"
    rb"(?:(?:async|unsafe|const)\s+|extern\s+)*"
    rb"(fn|struct|enum|trait|const|type|static)\s+"
    rb"(?:r#)?([A-Za-z_][A-Za-z0-9_]*)",
    re.A,
)

# Literal-anchored `impl` and `mod` block header finders (O(n) linear — bounded header length, no backtracking).
_B_IMPL_HDR_RE = re.compile(
    rb"\bimpl\b(?:<[^>{;\n]{0,120}>)?[ \t]+(?:[A-Za-z_][A-Za-z0-9_:]{0,64}[ \t]+for[ \t]+)?([A-Za-z_][A-Za-z0-9_]{0,64})[^{;\n]{0,120}\{",
    re.A,
)
_B_MOD_HDR_RE = re.compile(rb"\bmod\s+(?:r#)?([A-Za-z_][A-Za-z0-9_]*)\s*\{", re.A)

# Literal-anchored `fn` definition finder (fast path: only brace-scopes if name repeats).
_B_FN_DEF_RE = re.compile(rb"\bfn\s+(?:r#)?([A-Za-z_][A-Za-z0-9_]*)\s*[<(]", re.A)

# Trailing keywords that cannot legally terminate a non-empty Rust source file.
_B_TRAILING_INCOMPLETE_TOKENS = frozenset({
    b"fn", b"let", b"pub", b"struct", b"enum", b"trait", b"impl", b"match",
    b"if", b"else", b"while", b"for", b"loop", b"where", b"use", b"mod",
    b"const", b"static", b"type", b"return", b"as", b"in",
})
_B_TRAILING_IDENT_RE = re.compile(rb"([A-Za-z_][A-Za-z0-9_]*)$", re.A)

_OPEN_BYTES = frozenset((ord("("), ord("["), ord("{")))
_CLOSE_BYTES = frozenset((ord(")"), ord("]"), ord("}")))
_WS_BYTES = frozenset(b" \t\r\n")
_COMPOUND_ASSIGN_PREV = frozenset(b"=!<>+-*/%&|^:")
_TRAILING_OP_BYTES = frozenset(b"({[,=")

_MATCH_OPEN_INT = {ord(")"): ord("("), ord("]"): ord("["), ord("}"): ord("{")}


def _is_ident_byte(b: int) -> bool:
    return (
        b == 95  # _
        or (48 <= b <= 57)  # 0-9
        or (65 <= b <= 90)  # A-Z
        or (97 <= b <= 122)  # a-z
        or b >= 128  # UTF-8 continuation/lead
    )


# ---------------------------------------------------------------------------
# Rust-aware lexer (byte-level, C-accelerated)
# ---------------------------------------------------------------------------


@dataclass
class _LexAnalysis:
    """Result of a single Rust-aware lexical scan."""

    errors: list[tuple[str, str]]  # (check_code, message)
    stripped_code: str  # decoded view (comments/strings/chars replaced with spaces/quotes)
    stripped_bytes: bytes = b""  # raw stripped UTF-8 bytes used by fast analyzers


def _detect_raw_hashes_b(data: bytes, quote_idx: int) -> int | None:
    """If `data[quote_idx]` opens a raw string (`r"`, `r#"`, `br#"`, `cr#"`),
    return the number of `#` characters; otherwise return None.
    """
    j = quote_idx - 1
    while j >= 0 and data[j] == 35:  # '#'
        j -= 1
    if j < 0 or data[j] != 114:  # 'r'
        return None
    if j == 0 or not _is_ident_byte(data[j - 1]):
        return quote_idx - j - 1
    if data[j - 1] in (98, 99) and (j == 1 or not _is_ident_byte(data[j - 2])):  # 'b', 'c'
        return quote_idx - j - 1
    return None


def _lex_rust_bytes(data: bytes) -> tuple[list[tuple[str, str]], bytes]:
    """Fast UTF-8 byte-level Rust lexer. Returns `(errors, stripped_bytes)`."""
    n = len(data)
    i = 0
    keep_from = 0
    out_parts: list[bytes] = []
    errors: list[tuple[str, str]] = []
    delim_stack: list[tuple[int, int]] = []  # (byte_val, offset)

    search = _B_CODE_TOKEN_RE.search
    find = data.find
    block_search = _B_BLOCK_CMT_RE.search
    str_search = _B_STR_BODY_RE.search
    char_match = _B_CHAR_LIT_RE.match
    byte_match = _B_BYTE_LIT_RE.match
    life_match = _B_LIFETIME_RE.match
    append = out_parts.append

    def _line(offset: int) -> int:
        return data.count(b"\n", 0, offset) + 1

    while i < n:
        m = search(data, i)
        if m is None:
            break
        start = m.start()
        end = m.end()
        b0 = data[start]

        # Fast path: single-byte delimiters (most common tokens in Rust).
        if end - start == 1:
            if b0 in _OPEN_BYTES:
                delim_stack.append((b0, start))
                i = end
                continue
            if b0 in _CLOSE_BYTES:
                if not delim_stack:
                    errors.append(
                        ("mismatched_delimiter", f"unexpected '{chr(b0)}' at line {_line(start)}")
                    )
                else:
                    top_b, top_off = delim_stack.pop()
                    if top_b != _MATCH_OPEN_INT[b0]:
                        errors.append(
                            (
                                "mismatched_delimiter",
                                f"mismatched delimiter: '{chr(top_b)}' (line {_line(top_off)}) closed by '{chr(b0)}' (line {_line(start)})",
                            )
                        )
                i = end
                continue

            # Double-quoted string literal (normal, b"", c"", r"", r#""#, br#""#, cr#""#)
            if b0 == 34:  # '"'
                raw_hashes = _detect_raw_hashes_b(data, start)
                append(data[keep_from:start])
                if raw_hashes is not None:
                    closing = b'"' + (b"#" * raw_hashes)
                    close_idx = find(closing, end)
                    if close_idx < 0:
                        errors.append(
                            ("unclosed_raw_string", f"unclosed raw string at line {_line(start)}")
                        )
                        append(b'""')
                        keep_from = i = n
                    else:
                        new_i = close_idx + len(closing)
                        nl_cnt = data.count(b"\n", start, new_i)
                        append(b'""' + b"\n" * nl_cnt if nl_cnt else b'""')
                        keep_from = i = new_i
                    continue

                j = end
                closed = False
                while j < n:
                    sm = str_search(data, j)
                    if sm is None:
                        break
                    if sm.group(0) == b'"':
                        j = sm.end()
                        closed = True
                        break
                    j = sm.end()
                if not closed:
                    errors.append(
                        ("unclosed_string", f"unclosed string literal at line {_line(start)}")
                    )
                    append(b'""')
                    keep_from = i = n
                else:
                    nl_cnt = data.count(b"\n", start, j)
                    append(b'""' + b"\n" * nl_cnt if nl_cnt else b'""')
                    keep_from = i = j
                continue

            # Single quote: byte literal b'...', char literal '...', or lifetime 'a
            is_byte = (
                start > 0
                and data[start - 1] == 98  # 'b'
                and (start == 1 or not _is_ident_byte(data[start - 2]))
            )
            if is_byte:
                append(data[keep_from:start])
                bm = byte_match(data, start)
                if bm is None:
                    errors.append(
                        ("unclosed_byte_literal", f"invalid/unclosed byte literal at line {_line(start)}")
                    )
                    append(b"''")
                    nl = find(b"\n", end)
                    keep_from = i = n if nl < 0 else nl
                else:
                    append(b"''")
                    keep_from = i = bm.end()
                continue

            cm = char_match(data, start)
            if cm is not None:
                append(data[keep_from:start])
                append(b"''")
                keep_from = i = cm.end()
                continue

            if end < n and data[end] == 92:  # '\\'
                append(data[keep_from:start])
                errors.append(
                    ("unclosed_char", f"unclosed escaped char literal at line {_line(start)}")
                )
                append(b"''")
                nl = find(b"\n", end)
                keep_from = i = n if nl < 0 else nl
                continue

            lm = life_match(data, start)
            if lm is not None:
                i = lm.end()
                continue

            append(data[keep_from:start])
            errors.append(("unclosed_char", f"unclosed char literal at line {_line(start)}"))
            append(b"''")
            nl = find(b"\n", end)
            keep_from = i = n if nl < 0 else nl
            continue

        # Two-byte comment tokens: //, /*, */
        b1 = data[start + 1]
        if b0 == 47 and b1 == 47:  # '//'
            append(data[keep_from:start])
            nl = find(b"\n", end)
            if nl < 0:
                append(b" ")
                keep_from = i = n
            else:
                append(b" \n")
                keep_from = i = nl + 1
            continue

        if b0 == 47 and b1 == 42:  # '/*'
            append(data[keep_from:start])
            depth = 1
            j = end
            while depth > 0:
                bm = block_search(data, j)
                if bm is None:
                    errors.append(
                        ("unclosed_comment", f"unclosed block comment at line {_line(start)}")
                    )
                    append(b" ")
                    keep_from = i = n
                    break
                if bm.group(0) == b"/*":
                    depth += 1
                else:
                    depth -= 1
                j = bm.end()
            else:
                nl_cnt = data.count(b"\n", start, j)
                append(b" " + b"\n" * nl_cnt if nl_cnt else b" ")
                keep_from = i = j
            continue

        # Stray '*/'
        append(data[keep_from:start])
        errors.append(("unmatched_comment", f"unmatched '*/' at line {_line(start)}"))
        append(b"  ")
        keep_from = i = end

    if keep_from == 0:
        stripped = data
    else:
        if keep_from < n:
            append(data[keep_from:])
        stripped = b"".join(out_parts)

    if delim_stack:
        top_b, top_off = delim_stack[-1]
        errors.append(
            (
                "unclosed_delimiter",
                f"{len(delim_stack)} unclosed delimiter(s), innermost '{chr(top_b)}' at line {_line(top_off)}",
            )
        )

    return errors, stripped


def lex_rust(src: str) -> _LexAnalysis:
    """Scan Rust source respecting comments (nested /* */), strings, raw strings,
    byte/C strings, char/byte literals, lifetimes, and delimiter balance.
    """
    data = src.encode("utf-8", errors="surrogatepass")
    errors, stripped_bytes = _lex_rust_bytes(data)
    return _LexAnalysis(
        errors=errors,
        stripped_code=stripped_bytes.decode("utf-8", errors="surrogatepass"),
        stripped_bytes=stripped_bytes,
    )


# ---------------------------------------------------------------------------
# Fast byte-level structural analyzers
# ---------------------------------------------------------------------------


def _find_matching_brace_b(data: bytes, open_idx: int) -> int | None:
    """Find matching `}` for `{` at `open_idx` using fast `find` hops."""
    depth = 1
    pos = open_idx + 1
    n = len(data)
    find = data.find
    while pos < n:
        nxt_open = find(b"{", pos)
        nxt_close = find(b"}", pos)
        if nxt_close < 0:
            return None
        if 0 <= nxt_open < nxt_close:
            depth += 1
            pos = nxt_open + 1
        else:
            depth -= 1
            if depth == 0:
                return nxt_close
            pos = nxt_close + 1
    return None


def _strip_cfg_test_mods_b(data: bytes) -> bytes:
    """Remove `#[cfg(test)] mod name { ... }` blocks from stripped UTF-8 bytes."""
    if b"cfg" not in data:
        return data
    parts: list[bytes] = []
    pos = 0
    n = len(data)
    while pos < n:
        m = _B_CFG_TEST_MOD_RE.search(data, pos)
        if m is None:
            if pos == 0:
                return data
            parts.append(data[pos:])
            break
        parts.append(data[pos:m.start()])
        close = _find_matching_brace_b(data, m.end() - 1)
        if close is None:
            parts.append(b" ")
            break
        parts.append(b" ")
        pos = close + 1
    return b"".join(parts)


def _extract_pub_symbols_b(data: bytes) -> Counter[tuple[str, str, str]]:
    """Extract multiset of non-test `pub` `(scope, kind, name)` items from stripped bytes.

    Only collects `impl`/`mod` block spans when `pub` items exist, keeping common
    files around ~20-40 us while still distinguishing `Adaptive::new` vs `Hybrid::new`.
    """
    non_test = _strip_cfg_test_mods_b(data)
    hits = list(_B_PUB_ITEM_RE.finditer(non_test))
    if not hits:
        return Counter()

    # Collect (start_brace, end_brace, label) for impl and mod blocks (sorted by start).
    blocks: list[tuple[int, int, str]] = []
    if b"impl" in non_test:
        for m in _B_IMPL_HDR_RE.finditer(non_test):
            brace = m.end() - 1
            close = _find_matching_brace_b(non_test, brace)
            if close is not None:
                blocks.append((brace, close, f"impl:{m.group(1).decode('ascii')}"))
    if b"mod" in non_test:
        for m in _B_MOD_HDR_RE.finditer(non_test):
            brace = m.end() - 1
            close = _find_matching_brace_b(non_test, brace)
            if close is not None:
                blocks.append((brace, close, f"mod:{m.group(1).decode('ascii')}"))
    if blocks:
        blocks.sort()

    counts: Counter[tuple[str, str, str]] = Counter()
    for hm in hits:
        pos = hm.start()
        scope = ""
        for bs, be, label in blocks:
            if bs > pos:
                break
            if pos < be:
                scope = label
        counts[(scope, hm.group(1).decode("ascii"), hm.group(2).decode("ascii"))] += 1
    return counts


def _find_duplicate_fns_b(data: bytes) -> list[str]:
    """Detect duplicate unconditional `fn` definitions in the exact same brace block.

    Fast path: scans `fn` names via Boyer-Moore (~15 us) and only computes brace
    block ownership if at least one `fn` name appears more than once.
    """
    if b"fn" not in data:
        return []
    hits = list(_B_FN_DEF_RE.finditer(data))
    if len(hits) < 2:
        return []

    by_name: dict[bytes, list[int]] = {}
    for m in hits:
        by_name.setdefault(m.group(1), []).append(m.start())
    repeated = {name: positions for name, positions in by_name.items() if len(positions) > 1}
    if not repeated:
        return []

    def _is_cfg_gated(fn_start: int) -> bool:
        win_start = max(0, fn_start - 800)
        prefix = data[win_start:fn_start]
        for sep in (b";", b"{", b"}"):
            idx = prefix.rfind(sep)
            if idx >= 0:
                prefix = prefix[idx + 1:]
        return _B_CFG_ATTR_RE.search(prefix) is not None

    # Compute brace-block id stack only for repeated `fn` positions.
    target_positions = sorted({p for ps in repeated.values() for p in ps})
    pos_block: dict[int, int] = {}
    next_id = 1
    stack: list[int] = [0]
    cursor = 0
    find = data.find

    for tpos in target_positions:
        while cursor < tpos:
            o = find(b"{", cursor, tpos)
            c = find(b"}", cursor, tpos)
            if o < 0 and c < 0:
                break
            if o >= 0 and (c < 0 or o < c):
                bid = next_id
                next_id += 1
                stack.append(bid)
                cursor = o + 1
            else:
                if len(stack) > 1:
                    stack.pop()
                cursor = c + 1
        cursor = tpos
        pos_block[tpos] = stack[-1]

    dups: list[str] = []
    for name, positions in repeated.items():
        seen_blocks: dict[int, int] = {}
        for p in positions:
            bid = pos_block[p]
            if bid in seen_blocks:
                if _is_cfg_gated(seen_blocks[bid]) or _is_cfg_gated(p):
                    continue
                dups.append(name.decode("ascii"))
            else:
                seen_blocks[bid] = p
    return dups


def _skip_ws_b(data: bytes, idx: int) -> int:
    n = len(data)
    while idx < n and data[idx] in _WS_BYTES:
        idx += 1
    return idx


def _check_syntax_completeness_b(data: bytes) -> list[tuple[str, str]]:
    """Conservative, find-based syntax checks on stripped Rust bytes."""
    errs: list[tuple[str, str]] = []
    n = len(data)
    find = data.find

    # 1. `return = <expr>`
    if b"return" in data:
        idx = find(b"return")
        while idx >= 0:
            is_raw_ident = (
                idx >= 2
                and data[idx - 2 : idx] == b"r#"
                and (idx == 2 or not _is_ident_byte(data[idx - 3]))
            )
            if (
                not is_raw_ident
                and (idx == 0 or not _is_ident_byte(data[idx - 1]))
                and (idx + 6 >= n or not _is_ident_byte(data[idx + 6]))
            ):
                j = _skip_ws_b(data, idx + 6)
                if j < n and data[j] == 61 and (j + 1 >= n or data[j + 1] not in (61, 62)):
                    errs.append(("syntax_error", "invalid 'return =' syntax"))
                    break
            idx = find(b"return", idx + 6)

    # 2. Dangling `->` before `}`, `;`, `,`, or EOF
    if b"->" in data:
        idx = find(b"->")
        while idx >= 0:
            j = _skip_ws_b(data, idx + 2)
            if j >= n or data[j] in (125, 59, 44):  # }, ;, ,
                errs.append(("syntax_error", "dangling '->' without return type"))
                break
            idx = find(b"->", idx + 2)

    # 3. Dangling `=` before `;`, `,`, `}`, or EOF
    if b"=" in data:
        idx = find(b"=")
        while idx >= 0:
            prev = data[idx - 1] if idx > 0 else 0
            nxt = data[idx + 1] if idx + 1 < n else 0
            if prev not in _COMPOUND_ASSIGN_PREV and nxt not in (61, 62):  # ==, =>
                j = _skip_ws_b(data, idx + 1)
                if j >= n or data[j] in (59, 44, 125):  # ;, ,, }
                    errs.append(("syntax_error", "dangling '=' without right-hand expression"))
                    break
            idx = find(b"=", idx + 1)

    # 4. Incomplete trailing code token
    tail = data.rstrip()
    if tail:
        last = tail[-1]
        if last in _TRAILING_OP_BYTES or tail.endswith((b"->", b"=>", b"::")):
            errs.append(("truncated_syntax", f"file ends with incomplete token '{chr(last)}'"))
        elif _is_ident_byte(last) and last < 128:
            im = _B_TRAILING_IDENT_RE.search(tail[-24:])
            if im and im.group(1) in _B_TRAILING_INCOMPLETE_TOKENS:
                kw = im.group(1).decode("ascii")
                errs.append(("truncated_syntax", f"file ends with incomplete keyword '{kw}'"))
    return errs


# ---------------------------------------------------------------------------
# Path and text hygiene helpers
# ---------------------------------------------------------------------------


def _is_safe_rel_path(path: str) -> bool:
    if not path or "\x00" in path or "\\" in path:
        return False
    p = Path(path)
    if p.is_absolute() or ".." in p.parts:
        return False
    return True


def _check_text_hygiene_bytes(
    text: str | bytes, label: str
) -> tuple[bytes | None, list[tuple[str, str]]]:
    """Validate UTF-8 encoding and reject raw NUL / illegal ASCII control bytes."""
    errs: list[tuple[str, str]] = []
    if isinstance(text, bytes):
        try:
            text.decode("utf-8")
        except UnicodeDecodeError as exc:
            errs.append(("invalid_utf8", f"{label}: invalid UTF-8 ({exc.reason})"))
            return None, errs
        data = text
    else:
        try:
            # Raises UnicodeEncodeError on lone UTF-16 surrogates (e.g. surrogateescape).
            data = text.encode("utf-8")
        except UnicodeEncodeError:
            errs.append(("invalid_utf8", f"{label}: contains invalid UTF-8 surrogate"))
            return None, errs

    cm = _B_ILLEGAL_CTRL_RE.search(data)
    if cm is not None:
        code = cm.group(0)[0]
        errs.append(("control_char", f"{label}: illegal control byte 0x{code:02x}"))
    return data, errs


# ---------------------------------------------------------------------------
# Core validators
# ---------------------------------------------------------------------------


def check_rust_source(
    candidate: str | bytes,
    baseline: str | bytes | None = None,
    path: str = "<rust>",
) -> StaticGateResult:
    """Validate a single Rust source file (optionally against its baseline)."""
    t0 = time.perf_counter_ns()
    failed: list[str] = []
    messages: list[str] = []
    details: dict[str, Any] = {"path": path}

    def _add(code: str, msg: str) -> None:
        if code not in failed:
            failed.append(code)
        messages.append(msg)

    cand_bytes, text_errs = _check_text_hygiene_bytes(candidate, path)
    for code, msg in text_errs:
        _add(code, msg)

    if cand_bytes is None:
        elapsed = (time.perf_counter_ns() - t0) // 1000
        return StaticGateResult(False, "; ".join(messages), tuple(failed), elapsed, details)

    if not cand_bytes.strip():
        _add("empty_file", f"{path}: empty file")
        elapsed = (time.perf_counter_ns() - t0) // 1000
        return StaticGateResult(False, "; ".join(messages), tuple(failed), elapsed, details)

    cand_errs, cand_stripped = _lex_rust_bytes(cand_bytes)
    for code, msg in cand_errs:
        _add(code, f"{path}: {msg}")

    cand_placeholders = (
        len(_B_PLACEHOLDER_RE.findall(cand_stripped))
        if (b"todo" in cand_stripped or b"unimplemented" in cand_stripped)
        else 0
    )
    base_placeholders = 0

    if baseline is not None:
        base_bytes, _ = _check_text_hygiene_bytes(baseline, f"{path}[baseline]")
        if base_bytes is not None:
            base_errs, base_stripped = _lex_rust_bytes(base_bytes)
            if b"todo" in base_stripped or b"unimplemented" in base_stripped:
                base_placeholders = len(_B_PLACEHOLDER_RE.findall(base_stripped))

            if not base_errs:
                base_pub = _extract_pub_symbols_b(base_stripped)
                cand_pub = _extract_pub_symbols_b(cand_stripped)
                missing = sorted((base_pub - cand_pub).elements())
                if missing:
                    sample = ", ".join(
                        f"{(sc + '::') if sc else ''}pub {k} {name}"
                        for sc, k, name in missing[:5]
                    )
                    _add("missing_pub_symbol", f"{path}: deleted baseline symbol(s): {sample}")
                    details["missing_pub_symbols"] = [f"{k} {n}" for _, k, n in missing]

    if cand_placeholders > base_placeholders:
        added = cand_placeholders - base_placeholders
        _add(
            "added_placeholder",
            f"{path}: added {added} todo!()/unimplemented!() placeholder(s)",
        )
        details["added_placeholders"] = added

    if not cand_errs:
        dup_fns = _find_duplicate_fns_b(cand_stripped)
        if dup_fns:
            _add("duplicate_fn", f"{path}: duplicate fn definition(s): {', '.join(dup_fns[:5])}")
            details["duplicate_fns"] = dup_fns

        for code, msg in _check_syntax_completeness_b(cand_stripped):
            _add(code, f"{path}: {msg}")

    elapsed = (time.perf_counter_ns() - t0) // 1000
    if failed:
        return StaticGateResult(False, "; ".join(messages[:4]), tuple(failed), elapsed, details)
    return StaticGateResult(True, "ok", (), elapsed, details)


def check_patch(
    baseline_files: Mapping[str, str],
    patched_files: Mapping[str, str],
    editable: Sequence[str] | None = None,
) -> StaticGateResult:
    """Validate a resolved `{path: new_content}` patch against baseline editable files."""
    t0 = time.perf_counter_ns()
    failed: list[str] = []
    messages: list[str] = []
    file_results: dict[str, Any] = {}

    def _add(code: str, msg: str) -> None:
        if code not in failed:
            failed.append(code)
        messages.append(msg)

    allowed = set(editable) if editable is not None else set(baseline_files)
    if not allowed:
        _add("missing_editable", "no editable files specified")
        elapsed = (time.perf_counter_ns() - t0) // 1000
        return StaticGateResult(False, "; ".join(messages), tuple(failed), elapsed)

    if not patched_files:
        _add("empty_patch", "patch modified no files")
        elapsed = (time.perf_counter_ns() - t0) // 1000
        return StaticGateResult(False, "; ".join(messages), tuple(failed), elapsed)

    changed_any = False
    for path, content in patched_files.items():
        if not _is_safe_rel_path(path) or path not in allowed:
            _add("bad_path", f"{path!r} is not an editable path")
            continue
        base = baseline_files.get(path)
        if base is None:
            _add("bad_path", f"{path!r} is missing from baseline workspace")
            continue
        if content == base:
            continue
        changed_any = True

        if path.endswith(".rs"):
            res = check_rust_source(content, baseline=base, path=path)
            file_results[path] = res.to_dict()
            if not res.ok:
                for code in res.checks_failed:
                    if code not in failed:
                        failed.append(code)
                messages.append(res.reason)
        else:
            b, text_errs = _check_text_hygiene_bytes(content, path)
            for code, msg in text_errs:
                _add(code, msg)
            if b is not None and not b.strip():
                _add("empty_file", f"{path}: empty file")

    if not changed_any and not failed:
        _add("noop_patch", "patch is identical to baseline")

    elapsed = (time.perf_counter_ns() - t0) // 1000
    details = {"files": file_results}
    if failed:
        return StaticGateResult(False, "; ".join(messages[:4]), tuple(failed), elapsed, details)
    return StaticGateResult(True, "ok", (), elapsed, details)


def check_reply(
    reply: str | bytes,
    baseline_files: Mapping[str, str],
    editable: Sequence[str] | None = None,
) -> StaticGateResult:
    """Parse a raw LLM reply and validate the resulting patch statically."""
    t0 = time.perf_counter_ns()
    reply_bytes, text_errs = _check_text_hygiene_bytes(reply, "<reply>")
    if reply_bytes is None or text_errs:
        codes = tuple(dict.fromkeys(c for c, _ in text_errs))
        reason = "; ".join(m for _, m in text_errs)
        elapsed = (time.perf_counter_ns() - t0) // 1000
        return StaticGateResult(False, reason, codes, elapsed)

    if not reply_bytes.strip():
        elapsed = (time.perf_counter_ns() - t0) // 1000
        return StaticGateResult(False, "empty reply", ("empty_reply",), elapsed)

    reply_str = reply_bytes.decode("utf-8")
    allowed_files = (
        {p: baseline_files[p] for p in editable if p in baseline_files}
        if editable is not None
        else dict(baseline_files)
    )
    try:
        patched = parse_reply(reply_str, allowed_files)
    except PatchError as exc:
        code = exc.kind if exc.kind in ("no_patch", "bad_path", "apply_failed") else "parse_error"
        elapsed = (time.perf_counter_ns() - t0) // 1000
        return StaticGateResult(False, str(exc), (code,), elapsed)

    res = check_patch(baseline_files, patched, editable=list(allowed_files))
    elapsed = (time.perf_counter_ns() - t0) // 1000
    return StaticGateResult(res.ok, res.reason, res.checks_failed, elapsed, res.details)

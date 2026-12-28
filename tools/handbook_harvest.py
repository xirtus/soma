#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Deterministic, zero-hallucination Rust -> .handbook compiler.

Extracts strictly provenance-backed facts from real Rust source and unit tests:
  - repr_struct:     #[repr(...)] structs and their fields
  - repr_enum:       #[repr(...)] enums and explicit discriminants
  - const:           const / pub const numeric, hex, binary, octal, or pure-expr constants
  - bitflag_shift:   bitflag / shift / mask constants and shift expressions (1 << N, >> N & M)
  - protocol_offset: byte-slice offsets (buf[0..8]), magic-byte checks (buf[0] != 0x54),
                     and offset read/write helper calls (wr64(out, 0, ...), r64(&m, 8))
  - magic_match:     literal hex/int match arms (0x8086 => "Intel", 0x9dc5 => INTEL_CNL_HZ)
  - test_assert_eq:  assert_eq!(lhs, rhs[, msg]) pairs inside #[test] functions

Every entry carries exact `source`, 1-based `line`, and verbatim `raw_expr` taken
directly from the source line, plus `origin` ("source" vs "test") so source-only
harvesting and read-only test-assertion auditing never mix.

Zero third-party dependencies required (Python 3.11+ stdlib only; uses `blake3`
package when installed and explicitly labels `sha256:` fallback otherwise).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import statistics
import sys
import time
from collections import Counter
from decimal import Decimal
from pathlib import Path
from typing import Any

try:
    import blake3 as _blake3  # type: ignore[import-not-found]
except ImportError:
    _blake3 = None

if _blake3 is not None:
    HASH_ALG = "blake3"
else:
    import hashlib

    HASH_ALG = "sha256"

HANDBOOK_SCHEMA = "soma.handbook/0.1-draft"
MANIFEST_SCHEMA = "soma.handbook_manifest/0.1-draft"

_INT_SUFFIX_RE = re.compile(r"(?:u|i)(?:8|16|32|64|128|size)$")
_INT_TYPE_MAP: dict[str, tuple[bool, int]] = {
    "u8": (False, 8),
    "u16": (False, 16),
    "u32": (False, 32),
    "u64": (False, 64),
    "u128": (False, 128),
    "i8": (True, 8),
    "i16": (True, 16),
    "i32": (True, 32),
    "i64": (True, 64),
    "i128": (True, 128),
}
_UNKNOWN_WIDTH = (-1,)
_TYPE_ERROR = (-2,)
_IDENT_CHAR_RE = re.compile(r"[A-Za-z0-9_]")

_REPR_ATTR_RE = re.compile(r"#\[repr\(((?:[^()]+|\([^()]*\))+)\)\]")
_STRUCT_DECL_RE = re.compile(
    r"\b(?:pub(?:\s*\([^)]*\))?\s+)?struct\s+([A-Za-z_][A-Za-z0-9_]*)(?:<[^>{;]*>)?\s*\{"
)
_ENUM_DECL_RE = re.compile(
    r"\b(?:pub(?:\s*\([^)]*\))?\s+)?enum\s+([A-Za-z_][A-Za-z0-9_]*)(?:<[^>{;]*>)?\s*\{"
)
_CONST_DECL_RE = re.compile(
    r"(?m)^[ \t]*(?:pub(?:\s*\([^)]*\))?\s+)?const\s+([A-Z0-9_][A-Za-z0-9_]*)\s*:\s*([^=;]+?)\s*=([^;]+);"
)
_BUF_SLICE_RE = re.compile(
    r"\b([a-z_][a-z0-9_]*)\[\s*(0x[0-9a-fA-F_]+|\d+)\s*\.\.(=?)\s*(0x[0-9a-fA-F_]+|\d+)\s*\]"
)
_BUF_MAGIC_RE = re.compile(
    r"\b([a-z_][a-z0-9_]*)\[\s*(\d+|0x[0-9a-fA-F_]+)\s*\]\s*(==|!=)\s*(0x[0-9a-fA-F_]+|0b[01_]+|b'[^']')"
)
_RW_OFFSET_RE = re.compile(
    r"\b(wr(?:8|16|32|64)|rd(?:8|16|32|64)|w(?:8|16|32|64)|r(?:8|16|32|64)|"
    r"write_(?:u?8|u?16|u?32|u?64|le|be)(?:_le|_be)?|"
    r"read_(?:u?8|u?16|u?32|u?64|le|be)(?:_le|_be)?)\s*\(\s*"
    r"(?:&(?:mut\s+)?)?([A-Za-z_][A-Za-z0-9_.]*)\s*,\s*"
    r"(0x[0-9a-fA-F_]+|\d+)\s*(?:,|\))"
)
_MAGIC_MATCH_ARM_RE = re.compile(
    r"(?m)^[ \t]*(0x[0-9a-fA-F_]+(?:\s*(?:\.\.=?|\|)\s*0x[0-9a-fA-F_]+)*)\s*=>([^\n,}]*)"
)
_INLINE_SHIFT_RE = re.compile(
    r"\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*(>>|<<)\s*(\d+|0x[0-9a-fA-F_]+)\s*\)\s*&\s*(0x[0-9a-fA-F_]+|\d+|0b[01_]+)"
)
_TEST_ATTR_RE = re.compile(r"#\[(?:[A-Za-z_][A-Za-z0-9_]*::)*test(?:\([^)]*\))?\]")
_FN_NAME_RE = re.compile(r"\b(?:async\s+)?fn\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(")
_ASSERT_EQ_RE = re.compile(r"\bassert_eq!\s*\(")
_FIELD_RE = re.compile(
    r"^[ \t]*(?:pub(?:\s*\([^)]*\))?\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*:\s*([^,]+?)\s*$"
)
_ENUM_VAR_RE = re.compile(
    r"^[ \t]*([A-Za-z_][A-Za-z0-9_]*)(?:\s*=\s*([^,]+?))?\s*$"
)


# ---------------------------------------------------------------- hashing / canonical JSON


def hash_bytes(data: bytes) -> str:
    if _blake3 is not None:
        return "blake3:" + _blake3.blake3(data).hexdigest()
    return "sha256:" + hashlib.sha256(data).hexdigest()


def _num_jcs(x: float) -> str:
    """RFC 8785 (JCS) number serialization matching soma_contract.core."""
    if not math.isfinite(x):
        raise ValueError("NaN and Infinity are not allowed in canonical JSON")
    if x == 0:
        return "0"
    sign = "-" if x < 0 else ""
    d = Decimal(repr(abs(x)))
    digits = "".join(map(str, d.as_tuple().digits)).rstrip("0") or "0"
    n = len(d.as_tuple().digits) + d.as_tuple().exponent
    k = len(digits)
    if k <= n <= 21:
        return sign + digits + "0" * (n - k)
    if 0 < n <= 21:
        return sign + digits[:n] + "." + digits[n:]
    if -6 < n <= 0:
        return sign + "0." + "0" * (-n) + digits
    e = n - 1
    mant = digits[0] + ("." + digits[1:] if k > 1 else "")
    return f"{sign}{mant}e{'+' if e >= 0 else '-'}{abs(e)}"


def _canon(v: Any) -> str:
    if v is None:
        return "null"
    if v is True:
        return "true"
    if v is False:
        return "false"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        return _num_jcs(v)
    if isinstance(v, str):
        return json.dumps(v, ensure_ascii=False)
    if isinstance(v, (list, tuple)):
        return "[" + ",".join(_canon(i) for i in v) + "]"
    if isinstance(v, dict):
        keys = sorted(v, key=lambda s: s.encode("utf-16-be"))
        return "{" + ",".join(json.dumps(k, ensure_ascii=False) + ":" + _canon(v[k]) for k in keys) + "}"
    raise TypeError(f"unsupported type in canonical JSON: {type(v).__name__}")


def canonical_json(doc: Any) -> bytes:
    """RFC 8785 (JCS) canonical JSON, UTF-8 encoded."""
    return _canon(doc).encode("utf-8")


def tree_hash(files: dict[str, bytes]) -> tuple[str, list[dict[str, Any]]]:
    """CONTRACT.md-compatible tree hash over regular files sorted by path bytes."""
    entries = [
        {"path": path, "size": len(data), "hash": hash_bytes(data)}
        for path, data in sorted(files.items(), key=lambda kv: kv[0].encode("utf-8"))
    ]
    return hash_bytes(canonical_json(entries)), entries


# ---------------------------------------------------------------- Rust comment/string masker


def mask_rust_comments_and_strings(src: str) -> str:
    """Return a same-length copy of `src` with comments & string/char bodies blanked.

    Preserves all newlines and exact character indices so every match offset in
    the masked string maps 1:1 back to the original Rust source.
    Handles:
      - `//` line comments (including `///` and `//!`)
      - nested `/* /* */ */` block comments
      - normal `"..."` and byte `b"..."` strings with backslash escapes
      - raw `r"..."`, `r#"..."#`, `br#"..."#` strings
      - char `'x'` / `'\\n'` and byte char `b'x'` literals without swallowing lifetimes `'a`
    """
    n = len(src)
    out = list(src)
    i = 0

    def blank(start: int, end: int) -> None:
        for k in range(start, end):
            if out[k] != "\n":
                out[k] = " "

    while i < n:
        c = src[i]

        # Line comment
        if c == "/" and i + 1 < n and src[i + 1] == "/":
            j = src.find("\n", i + 2)
            if j == -1:
                j = n
            blank(i, j)
            i = j
            continue

        # Nested block comment
        if c == "/" and i + 1 < n and src[i + 1] == "*":
            depth = 1
            j = i + 2
            while j < n and depth > 0:
                if src[j] == "/" and j + 1 < n and src[j + 1] == "*":
                    depth += 1
                    j += 2
                elif src[j] == "*" and j + 1 < n and src[j + 1] == "/":
                    depth -= 1
                    j += 2
                else:
                    j += 1
            blank(i, j)
            i = j
            continue

        # Raw strings: r"...", r#"..."#, br"...", br#"..."#
        prev_is_ident = i > 0 and _IDENT_CHAR_RE.match(src[i - 1]) is not None
        if not prev_is_ident and (c == "r" or (c == "b" and i + 1 < n and src[i + 1] == "r")):
            j = i + (2 if c == "b" else 1)
            hashes = 0
            while j < n and src[j] == "#":
                hashes += 1
                j += 1
            if j < n and src[j] == '"':
                closer = '"' + ("#" * hashes)
                end_pos = src.find(closer, j + 1)
                end = n if end_pos == -1 else end_pos + len(closer)
                blank(i, end)
                i = end
                continue

        # Normal or byte string literal: "...", b"..."
        if c == '"' or (c == "b" and not prev_is_ident and i + 1 < n and src[i + 1] == '"'):
            j = i + (2 if c == "b" else 1)
            while j < n:
                ch = src[j]
                if ch == "\\" and j + 1 < n:
                    j += 2
                    continue
                if ch == '"':
                    j += 1
                    break
                j += 1
            blank(i, j)
            i = j
            continue

        # Char or byte-char literal (careful not to eat lifetimes like 'a / 'static)
        if c == "'" or (c == "b" and not prev_is_ident and i + 1 < n and src[i + 1] == "'"):
            q = i + (1 if c == "b" else 0)
            if q + 1 < n:
                if src[q + 1] == "\\":
                    # Escaped char literal: '\n', '\'', '\x41', '\u{1234}'
                    close = -1
                    if q + 3 < n and src[q + 3] == "'":
                        close = q + 4
                    elif q + 2 < n and src[q + 2] == "x" and q + 5 < n and src[q + 5] == "'":
                        close = q + 6
                    elif q + 2 < n and src[q + 2] == "u" and q + 3 < n and src[q + 3] == "{":
                        rb = src.find("}", q + 4, min(n, q + 12))
                        if rb != -1 and rb + 1 < n and src[rb + 1] == "'":
                            close = rb + 2
                    if close != -1:
                        blank(i, close)
                        i = close
                        continue
                elif q + 2 < n and src[q + 2] == "'" and src[q + 1] != "\n":
                    blank(i, q + 3)
                    i = q + 3
                    continue

        i += 1

    return "".join(out)


# ---------------------------------------------------------------- safe const evaluator


def _parse_int_literal_with_type(
    tok: str,
) -> tuple[int, tuple[bool, int] | tuple[int] | None] | None:
    t = tok.strip()
    if len(t) == 4 and t.startswith("b'") and t.endswith("'"):
        return ord(t[2]), (False, 8)
    t = t.replace("_", "")
    sm = _INT_SUFFIX_RE.search(t)
    ty: tuple[bool, int] | tuple[int] | None = None
    if sm:
        suf = sm.group(0)
        ty = _INT_TYPE_MAP.get(suf, _UNKNOWN_WIDTH)
        t = t[: sm.start()]
    if not t:
        return None
    try:
        if t.startswith(("0x", "0X")):
            return int(t, 16), ty
        if t.startswith(("0b", "0B")):
            return int(t, 2), ty
        if t.startswith(("0o", "0O")):
            return int(t, 8), ty
        if t.isdigit():
            return int(t, 10), ty
    except ValueError:
        return None
    return None


def _parse_int_literal(tok: str) -> int | None:
    parsed = _parse_int_literal_with_type(tok)
    return parsed[0] if parsed is not None else None


def _strip_trailing_line_comment(s: str) -> str:
    """Strip a trailing `// ...` comment only when outside string/char literals."""
    in_str = False
    i = 0
    n = len(s)
    while i < n:
        ch = s[i]
        if in_str:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "/" and i + 1 < n and s[i + 1] == "/":
                return s[:i].rstrip()
        i += 1
    return s.rstrip()


_I32_TYPE: tuple[bool, int] = (True, 32)


def _int_bounds(ty: tuple[bool, int]) -> tuple[int, int]:
    signed, bits = ty
    if signed:
        return -(1 << (bits - 1)), (1 << (bits - 1)) - 1
    return 0, (1 << bits) - 1


def _check_int_range(val: int, ty: tuple[bool, int] | tuple[int] | None) -> int:
    if ty is not None and ty is not _UNKNOWN_WIDTH and ty is not _TYPE_ERROR:
        lo, hi = _int_bounds(ty)
        if val < lo or val > hi:
            raise ValueError("integer out of range for type")
    return val


def _wrap_to_int_type(val: int, ty: tuple[bool, int]) -> int:
    signed, bits = ty
    mask = (1 << bits) - 1
    u = val & mask
    if signed and (u & (1 << (bits - 1))):
        return u - (1 << bits)
    return u


class _ConstExprParser:
    """Tiny safe recursive-descent evaluator for pure Rust integer constant expressions.

    Parses into a lightweight AST first so integer type propagation matches Rust:
      - Non-shift binary ops (`|`, `^`, `&`, `+`, `-`, `*`, `/`, `%`) unify operand types
        bidirectionally (e.g. `(!0) + 0u16` infers `u16` for `!0`) and reject overflow.
      - Shift RHS (`<<`, `>>`) is typed independently from the LHS and enclosing constant
        type, defaulting unconstrained `{integer}` expressions to `i32` (matching `rustc`,
        so `const X: u8 = 1 << ((!0 >> 8) & 1);` evaluates to `2`, not `1`).
      - Shift results wrap/sign-extend to the LHS integer width when known (matching `rustc`).
      - Unary `+` is rejected; unary `-` is rejected on unsigned types; literals are
        range-checked against their inferred `(signed, bits)` width.
      - Standalone unsuffixed expressions with no enclosing type keep unknown width
        (so `eval_pure_int_expr("!0")` still returns `None`).
    """

    _TOK_RE = re.compile(
        r"\s*(0[xX][0-9a-fA-F_]+(?:[ui](?:8|16|32|64|128|size))?|"
        r"0[bB][01_]+(?:[ui](?:8|16|32|64|128|size))?|"
        r"0[oO][0-7_]+(?:[ui](?:8|16|32|64|128|size))?|"
        r"\d[\d_]*(?:[ui](?:8|16|32|64|128|size))?|"
        r"<<|>>|[()+\-*/%|&^!])"
    )

    def __init__(self, expr: str, default_type: str | None = None) -> None:
        self.tokens: list[str] = []
        self.default_type: tuple[bool, int] | None = (
            _INT_TYPE_MAP.get(default_type.strip()) if default_type else None
        )
        pos = 0
        n = len(expr)
        while pos < n:
            if expr[pos].isspace():
                pos += 1
                continue
            m = self._TOK_RE.match(expr, pos)
            if not m:
                self.tokens = []
                return
            self.tokens.append(m.group(1))
            pos = m.end()
        self.i = 0

    @staticmethod
    def _merge_types(
        lt: tuple[bool, int] | tuple[int] | None,
        rt: tuple[bool, int] | tuple[int] | None,
    ) -> tuple[bool, int] | tuple[int] | None:
        if lt is _TYPE_ERROR or rt is _TYPE_ERROR:
            return _TYPE_ERROR
        if lt is None:
            return rt
        if rt is None:
            return lt
        return lt if lt == rt else _TYPE_ERROR

    @classmethod
    def _infer_ty(cls, node: tuple[Any, ...]) -> tuple[bool, int] | tuple[int] | None:
        tag = node[0]
        if tag == "lit":
            return node[2]
        if tag == "unary":
            return cls._infer_ty(node[2])
        op, lhs, rhs = node[1], node[2], node[3]
        if op in ("<<", ">>"):
            # Shift result type depends solely on LHS; RHS has its own independent type.
            return cls._infer_ty(lhs)
        return cls._merge_types(cls._infer_ty(lhs), cls._infer_ty(rhs))

    def _eval(
        self,
        node: tuple[Any, ...],
        expected_ty: tuple[bool, int] | tuple[int] | None,
    ) -> tuple[int, tuple[bool, int] | tuple[int] | None]:
        tag = node[0]
        if tag == "lit":
            val, ty = node[1], node[2]
            eff = ty if ty is not None else expected_ty
            return _check_int_range(val, eff), eff
        if tag == "unary":
            op, sub = node[1], node[2]
            if op == "+":
                raise ValueError("unary '+' is not supported in Rust")
            if op == "-":
                if sub[0] == "lit":
                    val, ty = sub[1], sub[2]
                    eff = ty if ty is not None else expected_ty
                    if eff is not None and eff is not _UNKNOWN_WIDTH:
                        signed, _ = eff
                        if not signed:
                            raise ValueError("cannot apply unary '-' to unsigned type")
                    res = -val
                    return _check_int_range(res, eff), eff
                v, ty = self._eval(sub, expected_ty)
                eff = ty if ty is not None else expected_ty
                if eff is not None and eff is not _UNKNOWN_WIDTH:
                    signed, _ = eff
                    if not signed:
                        raise ValueError("cannot apply unary '-' to unsigned type")
                return _check_int_range(-v, eff), eff
            v, ty = self._eval(sub, expected_ty)
            eff = ty if ty is not None else expected_ty
            if eff is None or eff is _UNKNOWN_WIDTH:
                raise ValueError("bitwise complement requires known integer width")
            _check_int_range(v, eff)
            signed, bits = eff
            if signed:
                return ~v, eff
            mask = (1 << bits) - 1
            return mask ^ v, eff

        op, lhs, rhs = node[1], node[2], node[3]
        if op in ("<<", ">>"):
            lv, lt = self._eval(lhs, expected_ty)
            # RHS must NOT inherit enclosing default_type or LHS type.
            rhs_inner = self._infer_ty(rhs)
            if rhs_inner is _TYPE_ERROR:
                raise ValueError("mismatched integer types in shift count")
            rhs_ty: tuple[bool, int] | tuple[int] = (
                _I32_TYPE if rhs_inner is None else rhs_inner
            )
            rv, rt = self._eval(rhs, rhs_ty)
            if rt is _TYPE_ERROR:
                raise ValueError("mismatched integer types in shift count")
            if lt is not None and lt is not _UNKNOWN_WIDTH:
                _, bits = lt
                if rv < 0 or rv >= bits:
                    raise ValueError("shift out of bounds for integer width")
                raw = (lv << rv) if op == "<<" else (lv >> rv)
                return _wrap_to_int_type(raw, lt), lt
            if rv < 0 or rv > 128:
                raise ValueError("shift out of bounds")
            return ((lv << rv) if op == "<<" else (lv >> rv)), lt

        local_ty = self._merge_types(self._infer_ty(lhs), self._infer_ty(rhs))
        if expected_ty is None:
            sub_ty = local_ty
        elif local_ty is None:
            sub_ty = expected_ty
        else:
            sub_ty = self._merge_types(expected_ty, local_ty)
        if sub_ty is _TYPE_ERROR:
            raise ValueError("mismatched integer types")
        lv, lt = self._eval(lhs, sub_ty)
        rv, rt = self._eval(rhs, sub_ty)
        res_ty = self._merge_types(lt, rt)
        if op == "|":
            return lv | rv, res_ty
        if op == "^":
            return lv ^ rv, res_ty
        if op == "&":
            return lv & rv, res_ty
        if op == "+":
            return _check_int_range(lv + rv, res_ty), res_ty
        if op == "-":
            return _check_int_range(lv - rv, res_ty), res_ty
        if op == "*":
            return _check_int_range(lv * rv, res_ty), res_ty
        if op == "/":
            # Truncating integer division matching Rust semantics (exact for arbitrary-precision ints).
            sign = -1 if (lv < 0) ^ (rv < 0) else 1
            res = sign * (abs(lv) // abs(rv))
            return _check_int_range(res, res_ty), res_ty
        # Truncating remainder matching Rust semantics (sign follows dividend).
        if res_ty is not None and res_ty is not _UNKNOWN_WIDTH:
            signed, bits = res_ty
            if signed and lv == -(1 << (bits - 1)) and rv == -1:
                raise ValueError("remainder overflow on MIN % -1")
        rem = abs(lv) % abs(rv)
        return (-rem if lv < 0 else rem), res_ty

    def parse(self) -> int | None:
        if not self.tokens:
            return None
        try:
            ast = self._bitor()
            if self.i != len(self.tokens):
                return None
            inner_ty = self._infer_ty(ast)
            if self.default_type is None:
                top_ty = inner_ty
            elif inner_ty is None:
                top_ty = self.default_type
            else:
                top_ty = self._merge_types(self.default_type, inner_ty)
            if top_ty is _TYPE_ERROR:
                return None
            val, _ = self._eval(ast, top_ty)
            if abs(val) > (1 << 128):
                return None
            return val
        except (ValueError, ZeroDivisionError, OverflowError):
            return None

    def _peek(self) -> str | None:
        return self.tokens[self.i] if self.i < len(self.tokens) else None

    def _take(self) -> str:
        t = self.tokens[self.i]
        self.i += 1
        return t

    def _bitor(self) -> tuple[Any, ...]:
        node = self._bitxor()
        while self._peek() == "|":
            self._take()
            node = ("bin", "|", node, self._bitxor())
        return node

    def _bitxor(self) -> tuple[Any, ...]:
        node = self._bitand()
        while self._peek() == "^":
            self._take()
            node = ("bin", "^", node, self._bitand())
        return node

    def _bitand(self) -> tuple[Any, ...]:
        node = self._shift()
        while self._peek() == "&":
            self._take()
            node = ("bin", "&", node, self._shift())
        return node

    def _shift(self) -> tuple[Any, ...]:
        node = self._add()
        while self._peek() in ("<<", ">>"):
            op = self._take()
            node = ("bin", op, node, self._add())
        return node

    def _add(self) -> tuple[Any, ...]:
        node = self._mul()
        while self._peek() in ("+", "-"):
            op = self._take()
            node = ("bin", op, node, self._mul())
        return node

    def _mul(self) -> tuple[Any, ...]:
        node = self._unary()
        while self._peek() in ("*", "/", "%"):
            op = self._take()
            node = ("bin", op, node, self._unary())
        return node

    def _unary(self) -> tuple[Any, ...]:
        t = self._peek()
        if t == "+":
            raise ValueError("unary '+' is not supported in Rust")
        if t in ("-", "!"):
            self._take()
            return ("unary", t, self._unary())
        return self._atom()

    def _atom(self) -> tuple[Any, ...]:
        t = self._peek()
        if t is None:
            raise ValueError("unexpected eof")
        if t == "(":
            self._take()
            node = self._bitor()
            if self._peek() != ")":
                raise ValueError("missing )")
            self._take()
            return node
        self._take()
        parsed = _parse_int_literal_with_type(t)
        if parsed is None:
            raise ValueError("non-integer token")
        return ("lit", parsed[0], parsed[1])


def eval_pure_int_expr(expr: str, int_type: str | None = None) -> int | None:
    """Evaluate a pure Rust integer expression, or return None if symbolic/complex."""
    return _ConstExprParser(expr, default_type=int_type).parse()


# ---------------------------------------------------------------- helpers


def _build_line_starts(src: str) -> list[int]:
    starts = [0]
    for idx, ch in enumerate(src):
        if ch == "\n":
            starts.append(idx + 1)
    return starts


def _offset_to_line(line_starts: list[int], offset: int) -> int:
    # Binary search for 1-based line number.
    lo, hi = 0, len(line_starts) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        if line_starts[mid] <= offset:
            lo = mid + 1
        else:
            hi = mid - 1
    return hi + 1


def _find_matching_delim(masked: str, open_idx: int, open_ch: str, close_ch: str) -> int:
    depth = 0
    n = len(masked)
    i = open_idx
    while i < n:
        ch = masked[i]
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def _split_top_level(masked: str, orig: str, start: int, end: int, sep: str = ",") -> list[str]:
    parts: list[str] = []
    dp = db = dc = 0
    da = 0
    cur = start
    for i in range(start, end):
        ch = masked[i]
        if ch == "(":
            dp += 1
        elif ch == ")":
            dp = max(0, dp - 1)
        elif ch == "[":
            db += 1
        elif ch == "]":
            db = max(0, db - 1)
        elif ch == "{":
            dc += 1
        elif ch == "}":
            dc = max(0, dc - 1)
        elif ch == "<":
            nxt = masked[i + 1] if i + 1 < end else ""
            prev = masked[i - 1] if i > start else ""
            if nxt not in ("<", "=") and prev != "<":
                da += 1
        elif ch == ">":
            # Avoid treating `->` or `=>` or `>>` as closing angle bracket in simple expressions
            prev = masked[i - 1] if i > start else ""
            if prev not in ("-", "=", ">") and da > 0:
                da -= 1
        elif ch == sep and dp == 0 and db == 0 and dc == 0 and da == 0:
            part = orig[cur:i].strip()
            if part:
                parts.append(part)
            cur = i + 1
    tail = orig[cur:end].strip()
    if tail:
        parts.append(tail)
    return parts


def _split_assert_args(masked: str, orig: str, start: int, end: int) -> list[str]:
    """Split macro call arguments at depth-0 commas (ignoring `<`/`>` comparisons)."""
    parts: list[str] = []
    dp = db = dc = 0
    cur = start
    for i in range(start, end):
        ch = masked[i]
        if ch == "(":
            dp += 1
        elif ch == ")":
            dp = max(0, dp - 1)
        elif ch == "[":
            db += 1
        elif ch == "]":
            db = max(0, db - 1)
        elif ch == "{":
            dc += 1
        elif ch == "}":
            dc = max(0, dc - 1)
        elif ch == "," and dp == 0 and db == 0 and dc == 0:
            parts.append(orig[cur:i].strip())
            cur = i + 1
    tail = orig[cur:end].strip()
    if tail:
        parts.append(tail)
    return parts


def _preceding_repr_attr(masked: str, decl_line_idx: int, lines_masked: list[str]) -> str | None:
    """Walk backwards from a struct/enum line through blank lines and attributes for #[repr(...)]."""
    k = decl_line_idx - 1
    while k >= 0:
        s = lines_masked[k].strip()
        if not s:
            k -= 1
            continue
        if s.startswith("#["):
            m = _REPR_ATTR_RE.search(s)
            if m:
                return m.group(1).strip()
            k -= 1
            continue
        # Handle closing line of multi-line attribute
        if s.endswith("]"):
            depth = 0
            while k >= 0:
                t = lines_masked[k]
                depth += t.count("]") - t.count("[")
                m = _REPR_ATTR_RE.search(t)
                if m:
                    return m.group(1).strip()
                k -= 1
                if depth <= 0:
                    break
            continue
        break
    return None


def _make_entry(
    kind: str,
    key: str,
    value: Any,
    rel_source: str,
    line: int,
    orig_lines: list[str],
    origin: str,
    raw_expr: str | None = None,
) -> dict[str, Any]:
    line_text = orig_lines[line - 1]
    expr = raw_expr.strip() if raw_expr is not None else line_text.strip()
    # Hard invariant: raw_expr MUST be an exact verbatim substring of line_text
    if not expr or expr not in line_text:
        expr = line_text.strip()
    return {
        "kind": kind,
        "key": key,
        "value": value,
        "source": rel_source,
        "line": line,
        "raw_expr": expr,
        "origin": origin,
    }


def _find_test_ranges(masked: str, line_starts: list[int], is_test_file: bool) -> list[tuple[str, int, int]]:
    """Return list of (fn_name, body_open_brace_idx, body_close_brace_idx) for #[test] fns."""
    ranges: list[tuple[str, int, int]] = []
    seen_opens: set[int] = set()
    for m in _TEST_ATTR_RE.finditer(masked):
        # Scan forward up to 800 chars past intervening attributes for `fn name(...) {`
        window_end = min(len(masked), m.end() + 800)
        fm = _FN_NAME_RE.search(masked, m.end(), window_end)
        if not fm:
            continue
        paren_open = fm.end() - 1
        paren_close = _find_matching_delim(masked, paren_open, "(", ")")
        if paren_close == -1:
            continue
        brace_open = masked.find("{", paren_close + 1, min(len(masked), paren_close + 200))
        if brace_open == -1 or brace_open in seen_opens:
            continue
        brace_close = _find_matching_delim(masked, brace_open, "{", "}")
        if brace_close == -1:
            continue
        seen_opens.add(brace_open)
        ranges.append((fm.group(1), brace_open, brace_close))
    return ranges


def _find_cfg_test_ranges(masked: str) -> list[tuple[int, int]]:
    """Return (open_brace, close_brace) ranges for `#[cfg(test)]` and `#[cfg(all(test, ...))]` blocks."""
    out: list[tuple[int, int]] = []
    for m in re.finditer(r"#\[\s*cfg\s*\(", masked):
        paren_open = m.end() - 1
        paren_close = _find_matching_delim(masked, paren_open, "(", ")")
        if paren_close == -1:
            continue
        pred = masked[paren_open + 1 : paren_close]
        if not re.search(r"\btest\b", pred):
            continue
        brace_open = masked.find("{", paren_close + 1, min(len(masked), paren_close + 300))
        if brace_open == -1:
            continue
        brace_close = _find_matching_delim(masked, brace_open, "{", "}")
        if brace_close != -1:
            out.append((brace_open, brace_close))
    return out


# ---------------------------------------------------------------- core file harvester


def harvest_file(
    path: Path,
    rel_source: str,
    *,
    include_source: bool = True,
    include_tests: bool = False,
    force_test_origin: bool = False,
) -> list[dict[str, Any]]:
    """Harvest all deterministic, provenance-backed entries from one Rust file."""
    src = path.read_text(encoding="utf-8", errors="replace")
    if not src:
        return []
    masked = mask_rust_comments_and_strings(src)
    orig_lines = src.splitlines()
    masked_lines = masked.splitlines()
    line_starts = _build_line_starts(src)
    entries: list[dict[str, Any]] = []

    cfg_test_spans = _find_cfg_test_ranges(masked)
    test_ranges = _find_test_ranges(masked, line_starts, force_test_origin)
    test_fn_spans = [(b_open, b_close) for _, b_open, b_close in test_ranges]

    def in_test_region(offset: int) -> bool:
        if force_test_origin:
            return True
        return any(s <= offset <= e for s, e in cfg_test_spans) or any(
            s <= offset <= e for s, e in test_fn_spans
        )

    if include_source and not force_test_origin:
        # 1. #[repr(...)] structs + fields
        for m in _STRUCT_DECL_RE.finditer(masked):
            if in_test_region(m.start()):
                continue
            line_no = _offset_to_line(line_starts, m.start())
            repr_spec = _preceding_repr_attr(masked, line_no - 1, masked_lines)
            if repr_spec is None:
                continue
            brace_open = m.end() - 1
            brace_close = _find_matching_delim(masked, brace_open, "{", "}")
            if brace_close == -1:
                continue
            raw_fields = _split_top_level(masked, src, brace_open + 1, brace_close, ",")
            fields: list[dict[str, str]] = []
            for rf in raw_fields:
                # Drop leading attributes on the field while keeping field name: type
                rf_clean = re.sub(r"(?s)#\[[^\]]*\]\s*", "", rf).strip()
                rf_clean = re.sub(r"(?m)^\s*//[^\n]*\n?", "", rf_clean).strip()
                fm = _FIELD_RE.match(rf_clean)
                if fm:
                    fields.append({"name": fm.group(1), "type": re.sub(r"\s+", " ", fm.group(2).strip())})
            entries.append(
                _make_entry(
                    kind="repr_struct",
                    key=m.group(1),
                    value={"repr": repr_spec, "fields": fields},
                    rel_source=rel_source,
                    line=line_no,
                    orig_lines=orig_lines,
                    origin="source",
                )
            )

        # 2. #[repr(...)] enums + discriminants
        for m in _ENUM_DECL_RE.finditer(masked):
            if in_test_region(m.start()):
                continue
            line_no = _offset_to_line(line_starts, m.start())
            repr_spec = _preceding_repr_attr(masked, line_no - 1, masked_lines)
            if repr_spec is None:
                continue
            brace_open = m.end() - 1
            brace_close = _find_matching_delim(masked, brace_open, "{", "}")
            if brace_close == -1:
                continue
            raw_vars = _split_assert_args(masked, src, brace_open + 1, brace_close)
            raw_vars = [rv for rv in raw_vars if rv]
            variants: list[dict[str, Any]] = []
            enum_int_m = re.search(r"\b([ui](?:8|16|32|64|128))\b", repr_spec)
            enum_int_type = enum_int_m.group(1) if enum_int_m else None
            for rv in raw_vars:
                rv_clean = re.sub(r"(?s)#\[[^\]]*\]\s*", "", rv).strip()
                rv_clean = re.sub(r"(?m)^\s*//[^\n]*\n?", "", rv_clean).strip()
                vm = _ENUM_VAR_RE.match(rv_clean)
                if vm:
                    v_expr = vm.group(2).strip() if vm.group(2) else None
                    v_entry: dict[str, Any] = {"name": vm.group(1)}
                    if v_expr is not None:
                        v_entry["expr"] = v_expr
                        v_val = eval_pure_int_expr(v_expr, int_type=enum_int_type)
                        if v_val is not None:
                            v_entry["value"] = v_val
                    variants.append(v_entry)
            entries.append(
                _make_entry(
                    kind="repr_enum",
                    key=m.group(1),
                    value={"repr": repr_spec, "variants": variants},
                    rel_source=rel_source,
                    line=line_no,
                    orig_lines=orig_lines,
                    origin="source",
                )
            )

        # 3. const / pub const declarations (numeric, hex, expr, and bitflag shifts)
        for m in _CONST_DECL_RE.finditer(masked):
            if in_test_region(m.start()):
                continue
            name = m.group(1)
            ty = re.sub(r"\s+", " ", src[m.start(2) : m.end(2)].strip())
            rhs = src[m.start(3) : m.end(3)].strip()
            line_no = _offset_to_line(line_starts, m.start())
            if "\n" in rhs:
                # Multi-line table/array const: record only the opening line with concise summary.
                rhs_summary = re.sub(r"\s+", " ", rhs)
                if len(rhs_summary) > 120:
                    rhs_summary = rhs_summary[:117] + "..."
                entries.append(
                    _make_entry(
                        kind="const",
                        key=name,
                        value={"type": ty, "expr": rhs_summary, "eval": None},
                        rel_source=rel_source,
                        line=line_no,
                        orig_lines=orig_lines,
                        origin="source",
                    )
                )
                continue
            eval_val = eval_pure_int_expr(rhs, int_type=ty)
            rhs_masked = masked[m.start(3) : m.end(3)]
            is_bitflag = bool(re.search(r"<<|>>|\b0b[01_]+", rhs_masked))
            kind = "bitflag_shift" if is_bitflag else "const"
            orig_decl = src[m.start() : m.end()].strip()
            entries.append(
                _make_entry(
                    kind=kind,
                    key=name,
                    value={"type": ty, "expr": rhs, "eval": eval_val},
                    rel_source=rel_source,
                    line=line_no,
                    orig_lines=orig_lines,
                    origin="source",
                    raw_expr=orig_decl if ("\n" not in orig_decl and orig_decl in orig_lines[line_no - 1]) else orig_lines[line_no - 1].strip(),
                )
            )

        # 4. Inline bitflag / shift-mask expressions: `(reg >> 8) & 3`
        for m in _INLINE_SHIFT_RE.finditer(masked):
            if in_test_region(m.start()):
                continue
            line_no = _offset_to_line(line_starts, m.start())
            expr_verbatim = src[m.start() : m.end()].strip()
            shift_val = _parse_int_literal(m.group(3))
            mask_val = _parse_int_literal(m.group(4))
            entries.append(
                _make_entry(
                    kind="bitflag_shift",
                    key=f"{m.group(1)}{m.group(2)}{m.group(3)}&{m.group(4)}",
                    value={"var": m.group(1), "op": m.group(2), "shift": shift_val, "mask": mask_val},
                    rel_source=rel_source,
                    line=line_no,
                    orig_lines=orig_lines,
                    origin="source",
                    raw_expr=expr_verbatim,
                )
            )

        # 5. Protocol header offsets: byte-slice ranges, magic-byte compares, wr/rd offsets
        for m in _BUF_SLICE_RE.finditer(masked):
            if in_test_region(m.start()):
                continue
            start_val = _parse_int_literal(m.group(2))
            end_val = _parse_int_literal(m.group(4))
            if start_val is None or end_val is None:
                continue
            inclusive = m.group(3) == "="
            width = (end_val - start_val + 1) if inclusive else (end_val - start_val)
            if width <= 0 or width > 4096:
                continue
            line_no = _offset_to_line(line_starts, m.start())
            entries.append(
                _make_entry(
                    kind="protocol_offset",
                    key=f"{m.group(1)}[{m.group(2)}..{m.group(3)}{m.group(4)}]",
                    value={"form": "slice", "buffer": m.group(1), "start": start_val, "end": end_val, "inclusive": inclusive, "width": width},
                    rel_source=rel_source,
                    line=line_no,
                    orig_lines=orig_lines,
                    origin="source",
                    raw_expr=src[m.start() : m.end()],
                )
            )

        for m in _BUF_MAGIC_RE.finditer(masked):
            if in_test_region(m.start()):
                continue
            idx_val = _parse_int_literal(m.group(2))
            raw_magic = src[m.start(4) : m.end(4)]
            magic_val = _parse_int_literal(raw_magic)
            line_no = _offset_to_line(line_starts, m.start())
            entries.append(
                _make_entry(
                    kind="protocol_offset",
                    key=f"{m.group(1)}[{m.group(2)}]{m.group(3)}{raw_magic}",
                    value={"form": "magic_byte", "buffer": m.group(1), "index": idx_val, "op": m.group(3), "magic": raw_magic, "magic_int": magic_val},
                    rel_source=rel_source,
                    line=line_no,
                    orig_lines=orig_lines,
                    origin="source",
                    raw_expr=src[m.start() : m.end()],
                )
            )

        for m in _RW_OFFSET_RE.finditer(masked):
            if in_test_region(m.start()):
                continue
            off_val = _parse_int_literal(m.group(3))
            if off_val is None:
                continue
            line_no = _offset_to_line(line_starts, m.start())
            entries.append(
                _make_entry(
                    kind="protocol_offset",
                    key=f"{m.group(1)}:{m.group(2)}@{m.group(3)}",
                    value={"form": "rw_call", "fn": m.group(1), "buffer": m.group(2), "offset": off_val},
                    rel_source=rel_source,
                    line=line_no,
                    orig_lines=orig_lines,
                    origin="source",
                    raw_expr=src[m.start() : m.end()],
                )
            )

        # 6. Literal hex match arms (hardware ID / opcode tables)
        for m in _MAGIC_MATCH_ARM_RE.finditer(masked):
            if in_test_region(m.start()):
                continue
            pat = src[m.start(1) : m.end(1)].strip()
            rhs = _strip_trailing_line_comment(src[m.start(2) : m.end(2)].strip()).strip()
            if not rhs or len(rhs) > 80:
                continue
            # Require at least one hex literal >= 0x100 or string RHS to skip trivial nibble matches
            if not (re.search(r"0x[0-9a-fA-F_]{3,}", pat) or rhs.startswith('"')):
                continue
            line_no = _offset_to_line(line_starts, m.start())
            entries.append(
                _make_entry(
                    kind="magic_match",
                    key=re.sub(r"\s+", " ", pat),
                    value={"pattern": re.sub(r"\s+", " ", pat), "rhs": rhs},
                    rel_source=rel_source,
                    line=line_no,
                    orig_lines=orig_lines,
                    origin="source",
                    raw_expr=orig_lines[line_no - 1].strip(),
                )
            )

    # 7. assert_eq! pairs inside #[test] functions
    if include_tests:
        for fn_name, b_open, b_close in test_ranges:
            for m in _ASSERT_EQ_RE.finditer(masked, b_open, b_close):
                paren_open = m.end() - 1
                paren_close = _find_matching_delim(masked, paren_open, "(", ")")
                if paren_close == -1 or paren_close > b_close:
                    continue
                args = _split_assert_args(masked, src, paren_open + 1, paren_close)
                if len(args) < 2:
                    continue
                lhs = re.sub(r"\s+", " ", args[0])
                rhs = re.sub(r"\s+", " ", args[1])
                line_no = _offset_to_line(line_starts, m.start())
                line_text = orig_lines[line_no - 1]
                # Use full single-line assert_eq! when it fits on one line, else verbatim opening line
                full_call = src[m.start() : paren_close + 1]
                raw_expr = full_call if ("\n" not in full_call and full_call in line_text) else line_text.strip()
                entries.append(
                    _make_entry(
                        kind="test_assert_eq",
                        key=f"{fn_name}:{lhs}",
                        value={"test": fn_name, "lhs": lhs, "rhs": rhs},
                        rel_source=rel_source,
                        line=line_no,
                        orig_lines=orig_lines,
                        origin="test",
                        raw_expr=raw_expr,
                    )
                )

    return entries


# ---------------------------------------------------------------- crate & bundle compiler


def _sort_and_dedup(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[tuple[str, str, int, str, str, str]] = set()
    out: list[dict[str, Any]] = []
    for e in sorted(entries, key=lambda x: (x["origin"], x["source"], x["line"], x["kind"], x["key"], x["raw_expr"])):
        sig = (e["origin"], e["source"], e["line"], e["kind"], e["key"], e["raw_expr"])
        if sig in seen:
            continue
        seen.add(sig)
        out.append(e)
    return out


def harvest_crate(
    crate_dir: Path,
    *,
    root_for_rel: Path | None = None,
    include_source: bool = True,
    include_tests: bool = False,
    suffixes: tuple[str, ...] = (".rs",),
    force_test_origin: bool = False,
) -> dict[str, Any]:
    """Harvest one crate/directory and emit canonical handbook + manifest dicts."""
    base = root_for_rel if root_for_rel is not None else crate_dir
    entries: list[dict[str, Any]] = []
    files_scanned = 0
    if crate_dir.exists():
        resolved_root = crate_dir.resolve()
        rs_files = sorted(
            p
            for p in crate_dir.rglob("*")
            if not p.is_symlink()
            and p.is_file()
            and p.suffix in suffixes
            and p.resolve().is_relative_to(resolved_root)
        )
        for p in rs_files:
            files_scanned += 1
            rel = p.relative_to(base).as_posix()
            is_integration_test = "tests" in p.relative_to(crate_dir).parts[:-1]
            entries.extend(
                harvest_file(
                    p,
                    rel,
                    include_source=include_source,
                    include_tests=include_tests,
                    force_test_origin=force_test_origin or is_integration_test,
                )
            )
    entries = _sort_and_dedup(entries)
    counts = dict(sorted(Counter(e["kind"] for e in entries).items()))
    handbook = {
        "schema": HANDBOOK_SCHEMA,
        "crate": crate_dir.name,
        "origin_policy": "source+test" if (include_source and include_tests) else ("test-only" if include_tests else "source-only"),
        "files_scanned": files_scanned,
        "entry_count": len(entries),
        "counts_by_kind": counts,
        "entries": entries,
    }
    hb_bytes = canonical_json(handbook)
    t_hash, file_list = tree_hash({"handbook.json": hb_bytes})
    manifest = {
        "schema": MANIFEST_SCHEMA,
        "crate": crate_dir.name,
        "hash_alg": HASH_ALG,
        "tree_hash": t_hash,
        "entry_count": len(entries),
        "counts_by_kind": counts,
        "files": file_list,
    }
    return {"handbook": handbook, "manifest": manifest, "handbook_bytes": hb_bytes}


def verify_provenance(entries: list[dict[str, Any]], root_dir: Path) -> tuple[int, int, list[dict[str, Any]]]:
    """Verify every entry's `raw_expr` verbatim-matches exact line `line` in `root_dir/source`."""
    cache: dict[str, list[str]] = {}
    ok = 0
    failures: list[dict[str, Any]] = []
    resolved_root = root_dir.resolve()
    for e in entries:
        src_rel = e["source"]
        if src_rel not in cache:
            p = root_dir / src_rel
            if p.is_symlink() or not p.resolve().is_relative_to(resolved_root):
                cache[src_rel] = []
            else:
                cache[src_rel] = (
                    p.read_text(encoding="utf-8", errors="replace").splitlines()
                    if p.is_file()
                    else []
                )
        lines = cache[src_rel]
        ln = e["line"]
        raw = e["raw_expr"]
        if isinstance(ln, int) and 1 <= ln <= len(lines) and raw and raw in lines[ln - 1]:
            ok += 1
        else:
            failures.append({"source": src_rel, "line": ln, "kind": e["kind"], "key": e["key"], "raw_expr": raw})
    return ok, len(entries), failures


def write_bundle(bundle: dict[str, Any], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "handbook.json").write_bytes(bundle["handbook_bytes"])
    (out_dir / "HANDBOOK_MANIFEST.json").write_bytes(canonical_json(bundle["manifest"]))


# ---------------------------------------------------------------- benchmark across all 48 tasks


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = (len(s) - 1) * (p / 100.0)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return s[lo]
    return s[lo] * (hi - idx) + s[hi] * (idx - lo)


def run_benchmark(tasks_root: Path, out_path: Path | None) -> dict[str, Any]:
    tasks = sorted(p for p in tasks_root.iterdir() if p.is_dir())
    sol_times_ms: list[float] = []
    ws_times_ms: list[float] = []
    hid_times_ms: list[float] = []

    sol_counts: Counter[str] = Counter()
    ws_counts: Counter[str] = Counter()
    hid_counts: Counter[str] = Counter()

    sol_covered = 0
    ws_covered = 0
    hid_covered = 0

    prov_ok = 0
    prov_total = 0
    all_failures: list[dict[str, Any]] = []
    determinism_ok = 0
    per_task: list[dict[str, Any]] = []

    for task in tasks:
        # 1. Source-only harvest of solution/
        t0 = time.perf_counter()
        sol_b = harvest_crate(task / "solution", root_for_rel=task, include_source=True, include_tests=False)
        sol_ms = (time.perf_counter() - t0) * 1000.0
        sol_times_ms.append(sol_ms)

        # Determinism check (second run must yield identical tree_hash)
        sol_b2 = harvest_crate(task / "solution", root_for_rel=task, include_source=True, include_tests=False)
        det = sol_b["manifest"]["tree_hash"] == sol_b2["manifest"]["tree_hash"] and sol_b["handbook_bytes"] == sol_b2["handbook_bytes"]
        if det:
            determinism_ok += 1

        # 2. Source-only harvest of workspace/ (also include in-crate #[test] separated by origin)
        t0 = time.perf_counter()
        ws_b = harvest_crate(task / "workspace", root_for_rel=task, include_source=True, include_tests=False)
        ws_ms = (time.perf_counter() - t0) * 1000.0
        ws_times_ms.append(ws_ms)

        # 3. Read-only measurement of hidden/ test assertions (STRICTLY origin="test")
        t0 = time.perf_counter()
        hid_b = harvest_crate(
            task / "hidden",
            root_for_rel=task,
            include_source=False,
            include_tests=True,
            suffixes=(".rs", ".tests"),
            force_test_origin=True,
        )
        hid_ms = (time.perf_counter() - t0) * 1000.0
        hid_times_ms.append(hid_ms)

        # Verify verbatim provenance across ALL harvested entries
        for bundle in (sol_b, ws_b, hid_b):
            ok, tot, fails = verify_provenance(bundle["handbook"]["entries"], task)
            prov_ok += ok
            prov_total += tot
            if fails:
                all_failures.extend({"task": task.name, **f} for f in fails[:5])

        sc = sol_b["handbook"]["counts_by_kind"]
        wc = ws_b["handbook"]["counts_by_kind"]
        hc = hid_b["handbook"]["counts_by_kind"]
        sol_counts.update(sc)
        ws_counts.update(wc)
        hid_counts.update(hc)

        if sol_b["handbook"]["entry_count"] > 0:
            sol_covered += 1
        if ws_b["handbook"]["entry_count"] > 0:
            ws_covered += 1
        if hid_b["handbook"]["entry_count"] > 0:
            hid_covered += 1

        per_task.append(
            {
                "task": task.name,
                "solution_entries": sol_b["handbook"]["entry_count"],
                "solution_counts": sc,
                "solution_ms": round(sol_ms, 3),
                "solution_tree_hash": sol_b["manifest"]["tree_hash"],
                "workspace_entries": ws_b["handbook"]["entry_count"],
                "workspace_counts": wc,
                "workspace_ms": round(ws_ms, 3),
                "hidden_test_entries": hid_b["handbook"]["entry_count"],
                "hidden_test_ms": round(hid_ms, 3),
                "deterministic": det,
            }
        )

    n = len(tasks)
    sol_cov_pct = round(100.0 * sol_covered / n, 2) if n else 0.0
    ws_cov_pct = round(100.0 * ws_covered / n, 2) if n else 0.0
    hid_cov_pct = round(100.0 * hid_covered / n, 2) if n else 0.0
    prov_pct = round(100.0 * prov_ok / prov_total, 4) if prov_total else 0.0

    sol_med = round(statistics.median(sol_times_ms), 3) if sol_times_ms else 0.0
    sol_p99 = round(_percentile(sol_times_ms, 99), 3) if sol_times_ms else 0.0
    ws_med = round(statistics.median(ws_times_ms), 3) if ws_times_ms else 0.0
    ws_p99 = round(_percentile(ws_times_ms, 99), 3) if ws_times_ms else 0.0

    # Kill criteria (strictly evaluated on source-only solution/ harvest):
    #   < 30% crates yield valid invariants OR > 100 ms/crate median OR any unverifiable entry
    killed_reasons: list[str] = []
    if sol_cov_pct < 30.0:
        killed_reasons.append(f"solution coverage {sol_cov_pct}% < 30%")
    if sol_med > 100.0:
        killed_reasons.append(f"solution median latency {sol_med} ms > 100 ms")
    if prov_ok != prov_total:
        killed_reasons.append(f"unverifiable provenance entries: {prov_total - prov_ok}")
    if determinism_ok != n:
        killed_reasons.append(f"non-deterministic crates: {n - determinism_ok}")
    verdict = "KILL" if killed_reasons else "KEEP"

    report = {
        "schema": "soma.m3_handbook_bench/0.1",
        "hash_alg": HASH_ALG,
        "tasks_root": str(tasks_root),
        "crates_scanned": n,
        "verdict": verdict,
        "killed_reasons": killed_reasons,
        "leakage_separation": "solution/ and workspace/ entries are strictly origin='source'; hidden/ assertions are strictly origin='test' for read-only coverage measurement only.",
        "source_only_solution": {
            "crates_with_entries": sol_covered,
            "coverage_pct": sol_cov_pct,
            "total_entries": sum(sol_counts.values()),
            "counts_by_kind": dict(sorted(sol_counts.items())),
            "median_ms": sol_med,
            "p99_ms": sol_p99,
            "mean_ms": round(statistics.mean(sol_times_ms), 3) if sol_times_ms else 0.0,
            "max_ms": round(max(sol_times_ms), 3) if sol_times_ms else 0.0,
        },
        "source_only_workspace": {
            "crates_with_entries": ws_covered,
            "coverage_pct": ws_cov_pct,
            "total_entries": sum(ws_counts.values()),
            "counts_by_kind": dict(sorted(ws_counts.items())),
            "median_ms": ws_med,
            "p99_ms": ws_p99,
            "mean_ms": round(statistics.mean(ws_times_ms), 3) if ws_times_ms else 0.0,
            "max_ms": round(max(ws_times_ms), 3) if ws_times_ms else 0.0,
        },
        "test_assertions_hidden_readonly": {
            "crates_with_entries": hid_covered,
            "coverage_pct": hid_cov_pct,
            "total_entries": sum(hid_counts.values()),
            "counts_by_kind": dict(sorted(hid_counts.items())),
            "median_ms": round(statistics.median(hid_times_ms), 3) if hid_times_ms else 0.0,
            "p99_ms": round(_percentile(hid_times_ms, 99), 3) if hid_times_ms else 0.0,
        },
        "provenance": {
            "verified": prov_ok,
            "total": prov_total,
            "match_pct": prov_pct,
            "sample_failures": all_failures[:20],
        },
        "determinism": {
            "byte_identical_crates": determinism_ok,
            "total_crates": n,
        },
        "per_task": per_task,
    }

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Deterministic Rust -> .handbook compiler")
    parser.add_argument("--crate", type=Path, help="Single Rust crate directory to harvest")
    parser.add_argument("--out-dir", type=Path, help="Output directory for handbook.json + HANDBOOK_MANIFEST.json")
    parser.add_argument("--include-tests", action="store_true", help="Also harvest assert_eq! inside #[test] functions (origin='test')")
    parser.add_argument("--bench", action="store_true", help="Benchmark across all tasks in evals/tasks/public/")
    parser.add_argument(
        "--tasks-root",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "evals" / "tasks" / "public",
        help="Root directory of eval tasks for --bench",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output JSON path for --bench (falls back to SOMA_BENCH_OUT if set)",
    )
    args = parser.parse_args(argv)

    if args.bench:
        env_out = os.environ.get("SOMA_BENCH_OUT")
        out_path = args.out if args.out is not None else (Path(env_out) if env_out else None)
        report = run_benchmark(args.tasks_root, out_path)
        s = report["source_only_solution"]
        w = report["source_only_workspace"]
        h = report["test_assertions_hidden_readonly"]
        p = report["provenance"]
        print(
            f"VERDICT={report['verdict']} alg={report['hash_alg']} crates={report['crates_scanned']} "
            f"sol_cov={s['coverage_pct']}%({s['crates_with_entries']}/{report['crates_scanned']}) "
            f"sol_entries={s['total_entries']} sol_med={s['median_ms']}ms sol_p99={s['p99_ms']}ms "
            f"ws_cov={w['coverage_pct']}% ws_entries={w['total_entries']} ws_med={w['median_ms']}ms "
            f"hid_cov={h['coverage_pct']}% hid_entries={h['total_entries']} "
            f"prov={p['verified']}/{p['total']}({p['match_pct']}%) "
            f"det={report['determinism']['byte_identical_crates']}/{report['determinism']['total_crates']}"
        )
        print("sol_by_kind:", json.dumps(s["counts_by_kind"], sort_keys=True))
        print("ws_by_kind:", json.dumps(w["counts_by_kind"], sort_keys=True))
        if report["killed_reasons"]:
            print("killed_reasons:", report["killed_reasons"])
        return 0 if report["verdict"] == "KEEP" else 1

    if args.crate is None:
        parser.error("specify --crate DIR or --bench")

    bundle = harvest_crate(args.crate, include_source=True, include_tests=args.include_tests)
    ok, tot, fails = verify_provenance(bundle["handbook"]["entries"], args.crate)
    if args.out_dir is not None:
        write_bundle(bundle, args.out_dir)
    summary = {
        "crate": bundle["handbook"]["crate"],
        "hash_alg": bundle["manifest"]["hash_alg"],
        "tree_hash": bundle["manifest"]["tree_hash"],
        "entry_count": bundle["handbook"]["entry_count"],
        "counts_by_kind": bundle["handbook"]["counts_by_kind"],
        "provenance_verified": f"{ok}/{tot}",
        "provenance_failures": len(fails),
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if ok == tot else 1


if __name__ == "__main__":
    raise SystemExit(main())

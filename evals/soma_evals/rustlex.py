# SPDX-License-Identifier: Apache-2.0
"""Just enough Rust lexing to find and cut `#[cfg(test)] mod NAME { ... }`."""
import re

_MOD_RE = re.compile(r"#\[cfg\(test\)\]\s*(?:#\[[^\]]*\]\s*)*(?:pub(?:\([^)]*\))?\s+)?mod\s+(\w+)\s*\{")


def _skip(src, i):
    """If a comment/string/char literal starts at i, return the index after it, else i."""
    n = len(src)
    c = src[i]
    if src.startswith("//", i):
        j = src.find("\n", i)
        return n if j < 0 else j
    if src.startswith("/*", i):
        depth, j = 1, i + 2
        while j < n and depth:
            if src.startswith("/*", j):
                depth, j = depth + 1, j + 2
            elif src.startswith("*/", j):
                depth, j = depth - 1, j + 2
            else:
                j += 1
        return j
    m = re.compile(r'b?r(#*)"').match(src, i)
    if m and (i == 0 or not (src[i - 1].isalnum() or src[i - 1] == "_")):
        end = src.find('"' + m.group(1), m.end())
        return n if end < 0 else end + 1 + len(m.group(1))
    if c == '"':
        j = i + 1
        while j < n and src[j] != '"':
            j += 2 if src[j] == "\\" else 1
        return j + 1
    if c == "'":
        m = re.compile(r"'(?:\\(?:x[0-9a-fA-F]{2}|u\{[0-9a-fA-F_]+\}|.)|[^\\'])'").match(src, i)
        if m:
            return m.end()
    return i


def _match_brace(src, open_idx):
    depth, i, n = 0, open_idx, len(src)
    while i < n:
        j = _skip(src, i)
        if j != i:
            i = j
            continue
        if src[i] == "{":
            depth += 1
        elif src[i] == "}":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    raise ValueError("unbalanced braces")


def find_test_mods(src):
    """Return [(start, end, name)] of top-level-ish `#[cfg(test)] mod x { }` blocks (code only)."""
    out, i, n = [], 0, len(src)
    while i < n:
        j = _skip(src, i)
        if j != i:
            i = j
            continue
        if src[i] == "#":
            m = _MOD_RE.match(src, i)
            if m:
                end = _match_brace(src, m.end() - 1) + 1
                out.append((i, end, m.group(1)))
                i = end
                continue
        i += 1
    return out


def split_tests(src):
    """Return (code_without_test_mods, [test_mod_text, ...])."""
    mods = find_test_mods(src)
    if not mods:
        return src, []
    code, last, tests = [], 0, []
    for s, e, _ in mods:
        code.append(src[last:s])
        tests.append(src[s:e])
        last = e
    code.append(src[last:])
    return "".join(code).rstrip() + "\n", tests


def rename_mod(mod_text, new_name):
    m = _MOD_RE.match(mod_text)
    return mod_text[: m.start(1)] + new_name + mod_text[m.end(1):]


_IDENT_RE = re.compile(r"(?:r#)?[A-Za-z_][A-Za-z0-9_]*")


def code_idents(src):
    """Identifiers in code, skipping comments, strings and char literals (`r#x` counts as `x`)."""
    out, i, n = set(), 0, len(src)
    while i < n:
        j = _skip(src, i)
        if j != i:
            i = j
            continue
        m = _IDENT_RE.match(src, i)
        if m and (i == 0 or not (src[i - 1].isalnum() or src[i - 1] == "_")):
            out.add(m.group(0).removeprefix("r#"))
            i = m.end()
            continue
        i += 1
    return out

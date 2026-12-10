# SPDX-License-Identifier: GPL-3.0-or-later
"""Megawave XXI-2: Passive MCP/Git Trace Harvester & AST Skeletonizer.

Pure Python stdlib harvester that converts raw MCP tool sessions and historical
``fix:`` git commits into compact, verifier-gated :class:`CounterfactualRepairPair`
capsules for downstream ``soma sleep`` absorption.

Components:
- :class:`CounterfactualRepairPair`: canonical counterfactual repair record.
- :func:`skeletonize_trace`: strips conversational chatter, no-ops, failed
  attempts, and redundant exploratory reads, deduplicates overwritten edits to
  the same symbol or object, and canonicalizes Python/``bpy``/Rust/MCP traces.
- :class:`McpFlightRecorder`: passive MCP session recorder with fail-closed
  emission to ``<out_raw_dir>/harvested_traces.jsonl`` only when
  ``verifier_passed=True``.
- :class:`GitDiffInvariantMiner`: read-only git commit miner and offline diff
  parser extracting counterfactual ``(parent_code, subject, child_diff_fix)``
  repair pairs.
"""
from __future__ import annotations

import ast
import copy
import fcntl
import hashlib
import json
import os
import re
import subprocess
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

HARVESTED_TRACES_FILENAME = "harvested_traces.jsonl"
DEFAULT_PREFIX_FILTER: tuple[str, ...] = ("fix:", "fix(", "bugfix")
_MAX_PARENT_CODE_BYTES = 65536
_GIT_TIMEOUT_SECONDS = 15

# Conversational filler prefixes stripped from natural-language prose lines.
_CHATTER_LINE_RE = re.compile(
    r"^\s*(?:"
    r"sure!?|certainly!?|of course!?|absolutely!?|great!?|okay!?|ok!?|alright!?|"
    r"let me\b|let's\b|lets\b|i think\b|i believe\b|i will\b|i'll\b|"
    r"i need to\b|i should\b|i'm going to\b|im going to\b|actually,?\b|"
    r"now i\b|now let's\b|first,?\b|next,?\b|then,?\b|finally,?\b|"
    r"hmm+\b|aha\b|wait,?\b|here is\b|here's\b|looking at\b|checking\b|"
    r"note that\b|that worked\b|done!?|apologies\b|sorry\b|please note\b|"
    r"everything looks\b|all set\b|looks good\b"
    r")",
    re.IGNORECASE,
)

# Inline tool-call text patterns such as:
#   CALL set_location({"name": "Cube"})
#   [TOOL] inspect_object({"name": "Cube"})
#   mcp.set_location({"name": "Cube"})
_TEXT_TOOL_CALL_RE = re.compile(
    r"^\s*(?:\[(?:TOOL|CALL|MCP)\]\s*|CALL\s+|TOOL:\s*|mcp[:.])"
    r"([A-Za-z_][A-Za-z0-9_.:-]*)\s*\((.*)\)\s*;?\s*$",
    re.IGNORECASE,
)

_FENCE_RE = re.compile(r"^\s*```[A-Za-z0-9_+-]*\s*$")
_RUST_LET_ASSIGN_RE = re.compile(
    r"^\s*let\s+(?:mut\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*(?::[^=]+)?=\s*(.+?);?\s*$"
)
_GENERIC_ATTR_ASSIGN_RE = re.compile(
    r"^\s*([A-Za-z_][A-Za-z0-9_.\[\]\"']+)\s*=\s*(.+?);?\s*$"
)
_RUST_FN_SIG_RE = re.compile(
    r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?fn\s+([A-Za-z_][A-Za-z0-9_]*)\b"
)

_CHATTER_ARG_KEYS: frozenset[str] = frozenset(
    {
        "thought",
        "thoughts",
        "commentary",
        "rationale",
        "narrative",
        "chatter",
        "reasoning",
        "scratchpad",
    }
)

_NOOP_TOOL_NAMES: frozenset[str] = frozenset(
    {
        "say",
        "think",
        "log_thought",
        "chat",
        "noop",
        "no_op",
        "ping",
        "echo",
        "sleep",
        "wait",
        "redraw",
        "redraw_timer",
        "wm.redraw_timer",
        "bpy.ops.wm.redraw_timer",
    }
)

_READ_TOOL_PREFIXES: tuple[str, ...] = (
    "get_",
    "list_",
    "read_",
    "inspect_",
    "describe_",
    "query_",
    "view_",
    "search_",
    "find_",
    "check_",
    "stat_",
    "show_",
    "fetch_",
    "peek_",
    "scan_",
)

_READ_TOOL_EXACT: frozenset[str] = frozenset(
    {
        "status",
        "scene_info",
        "object_info",
        "git_status",
        "git_log",
        "git_diff",
        "ls",
        "cat",
        "pwd",
        "head",
        "tail",
        "stat",
        "env",
    }
)

_PARTIAL_EDIT_PREFIXES: tuple[str, ...] = (
    "edit_",
    "patch_",
    "modify_",
    "insert_",
    "append_",
    "delete_",
    "remove_",
)

_TARGET_ARG_KEYS: tuple[str, ...] = (
    "object",
    "object_name",
    "target",
    "symbol",
    "name",
    "path",
    "file",
    "file_path",
    "filepath",
    "mesh",
    "material",
    "node",
    "id",
    "key",
    "fn",
    "struct",
)

_SUB_KEY_ARG_KEYS: tuple[str, ...] = (
    "symbol",
    "property",
    "prop",
    "attr",
    "attribute",
    "field",
    "line",
    "start_line",
    "hunk",
    "slot",
    "index",
)

_CODE_TOOL_NAMES: frozenset[str] = frozenset(
    {
        "execute_python",
        "run_python",
        "run_bpy",
        "exec_bpy",
        "exec_code",
        "blender_exec",
        "eval_python",
    }
)


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _compute_digest(payload: Mapping[str, Any]) -> str:
    return hashlib.sha256(_canonical_json(dict(payload)).encode("utf-8")).hexdigest()


def _atomic_append_jsonl(path: Path, record: Mapping[str, Any]) -> None:
    """Append one JSONL record with an exclusive advisory lock and fsync."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(dict(record), ensure_ascii=False, separators=(",", ":")) + "\n"
    raw = line.encode("utf-8")
    with open(path, "ab") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            fh.write(raw)
            fh.flush()
            os.fsync(fh.fileno())
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


@dataclass
class CounterfactualRepairPair:
    """Verified counterfactual ``(broken_state, error_trace, verified_fix)`` capsule."""

    pair_id: str
    source_kind: Literal["mcp_session", "git_commit"]
    domain: str
    broken_state: str
    error_trace: str
    verified_fix: str
    skeleton_fix: str
    compression_ratio: float
    digest: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize this pair to a plain JSON-ready dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "CounterfactualRepairPair":
        """Reconstruct a :class:`CounterfactualRepairPair` from a mapping."""
        return cls(
            pair_id=str(data["pair_id"]),
            source_kind=data["source_kind"],
            domain=str(data["domain"]),
            broken_state=str(data["broken_state"]),
            error_trace=str(data["error_trace"]),
            verified_fix=str(data["verified_fix"]),
            skeleton_fix=str(data["skeleton_fix"]),
            compression_ratio=float(data["compression_ratio"]),
            digest=str(data["digest"]),
        )


def _normalize_tool_name(tool_name: str) -> str:
    return str(tool_name).strip().lower()


def _short_tool_name(tool_name: str) -> str:
    norm = _normalize_tool_name(tool_name)
    for sep in (".", ":", "/"):
        if sep in norm:
            norm = norm.rsplit(sep, 1)[-1]
    return norm


def _is_noop_tool(tool_name: str) -> bool:
    norm = _normalize_tool_name(tool_name)
    short = _short_tool_name(tool_name)
    return norm in _NOOP_TOOL_NAMES or short in _NOOP_TOOL_NAMES


def _is_read_tool(tool_name: str) -> bool:
    short = _short_tool_name(tool_name)
    if short in _READ_TOOL_EXACT:
        return True
    return short.startswith(_READ_TOOL_PREFIXES)


def _clean_tool_args(args: Mapping[str, Any] | None) -> dict[str, Any]:
    if not isinstance(args, Mapping):
        return {}
    cleaned: dict[str, Any] = {}
    for k, v in args.items():
        if str(k).strip().lower() in _CHATTER_ARG_KEYS:
            continue
        cleaned[str(k)] = copy.deepcopy(v)
    return cleaned


def _extract_target_key(args: Mapping[str, Any]) -> str | None:
    for key in _TARGET_ARG_KEYS:
        if key in args and args[key] is not None and args[key] != "":
            val = args[key]
            return val if isinstance(val, str) else _canonical_json(val)
    return None


def _extract_overwrite_key(tool_name: str, args: Mapping[str, Any]) -> str:
    short = _short_tool_name(tool_name)
    target = _extract_target_key(args)
    if target is None:
        return f"exact::{short}::{_canonical_json(args)}"

    if short.startswith(_PARTIAL_EDIT_PREFIXES):
        sub_parts: list[str] = []
        for sk in _SUB_KEY_ARG_KEYS:
            if sk in args and args[sk] is not None:
                sub_parts.append(f"{sk}={args[sk]}")
        if sub_parts:
            return f"partial::{short}::{target}::{'&'.join(sub_parts)}"
        return f"exact::{short}::{_canonical_json(args)}"

    return f"overwrite::{short}::{target}"


def _format_tool_call(tool_name: str, args: Mapping[str, Any]) -> str:
    if not args:
        return f"{tool_name}()"
    return f"{tool_name}({_canonical_json(args)})"


def _normalize_call_record(entry: Mapping[str, Any]) -> tuple[str, dict[str, Any], bool] | None:
    tool_name = entry.get("tool_name") or entry.get("tool") or entry.get("name")
    if not isinstance(tool_name, str) or not tool_name.strip():
        return None
    raw_args = (
        entry.get("args")
        if "args" in entry
        else entry.get("arguments", entry.get("params", entry.get("input", {})))
    )
    if isinstance(raw_args, str):
        try:
            parsed = json.loads(raw_args)
            raw_args = parsed if isinstance(parsed, Mapping) else {"value": raw_args}
        except json.JSONDecodeError:
            raw_args = {"value": raw_args}
    args = _clean_tool_args(raw_args if isinstance(raw_args, Mapping) else {})

    if "ok" in entry:
        ok = bool(entry["ok"])
    elif "success" in entry:
        ok = bool(entry["success"])
    elif str(entry.get("status", "")).strip().lower() in {"error", "failed", "fail"}:
        ok = False
    else:
        ok = True
    return tool_name.strip(), args, ok


def _skeletonize_tool_calls(records: Sequence[Mapping[str, Any]]) -> str:
    """Filter failed/no-op/exploratory reads and keep only the latest edit per target."""
    parsed_calls: list[tuple[str, dict[str, Any]]] = []
    for entry in records:
        norm = _normalize_call_record(entry)
        if norm is None:
            continue
        tool_name, args, ok = norm
        if not ok or _is_noop_tool(tool_name):
            continue
        parsed_calls.append((tool_name, args))

    if not parsed_calls:
        return ""

    has_mutating = any(not _is_read_tool(name) for name, _ in parsed_calls)
    filtered: list[tuple[str, dict[str, Any]]] = []
    for tool_name, args in parsed_calls:
        if has_mutating and _is_read_tool(tool_name):
            continue
        if _short_tool_name(tool_name) in _CODE_TOOL_NAMES:
            for code_key in ("code", "script", "source", "command"):
                if isinstance(args.get(code_key), str):
                    skel_code, _ = skeletonize_trace(args[code_key])
                    args = dict(args)
                    args[code_key] = skel_code
                    break
        filtered.append((tool_name, args))

    # Deduplicate overwritten edits while preserving final execution order.
    last_index_for_key: dict[str, int] = {}
    keys: list[str] = []
    for idx, (tool_name, args) in enumerate(filtered):
        key = _extract_overwrite_key(tool_name, args)
        keys.append(key)
        last_index_for_key[key] = idx

    kept_lines: list[str] = []
    for idx, (tool_name, args) in enumerate(filtered):
        if last_index_for_key[keys[idx]] == idx:
            kept_lines.append(_format_tool_call(tool_name, args))
    return "\n".join(kept_lines)


def _is_chatter_comment(line: str) -> bool:
    stripped = line.lstrip()
    if stripped.startswith("#"):
        body = stripped[1:].strip()
        if body.startswith("SPDX-License-Identifier:"):
            return False
        return True
    if stripped.startswith("//"):
        return True
    return False


def _looks_like_code_or_call(line: str) -> bool:
    s = line.strip()
    if not s:
        return False
    if _TEXT_TOOL_CALL_RE.match(s):
        return True
    if s.startswith(("{", "[", "def ", "async def ", "class ", "import ", "from ", "@")):
        return True
    if s.startswith(("fn ", "pub ", "struct ", "enum ", "impl ", "let ", "use ", "mod ")):
        return True
    if s.startswith(("return ", "if ", "elif ", "else:", "for ", "while ", "try:", "except ", "with ", "assert ")):
        return True
    if any(tok in s for tok in ("bpy.", " = ", "(", ")", "::", "->", "{", "}", ";")):
        # Exclude English chatter that merely happens to contain parentheses.
        if _CHATTER_LINE_RE.match(s) and not re.search(r"[A-Za-z0-9_]+\([^)]*\)", s):
            return False
        if _CHATTER_LINE_RE.match(s) and " = " not in s and "::" not in s and "bpy." not in s and "(" not in s:
            return False
        return True
    return False


def _parse_text_tool_call(line: str) -> dict[str, Any] | None:
    m = _TEXT_TOOL_CALL_RE.match(line)
    if not m:
        return None
    tool_name = m.group(1).strip()
    raw_arg_str = m.group(2).strip()
    args: dict[str, Any] = {}
    if raw_arg_str:
        try:
            loaded = json.loads(raw_arg_str)
            if isinstance(loaded, Mapping):
                args = dict(loaded)
            else:
                args = {"value": loaded}
        except json.JSONDecodeError:
            try:
                lit = ast.literal_eval(raw_arg_str)
                args = dict(lit) if isinstance(lit, Mapping) else {"value": lit}
            except (ValueError, SyntaxError):
                args = _parse_kwarg_string(raw_arg_str)
    return {"tool_name": tool_name, "args": args, "ok": True}


def _parse_kwarg_string(raw: str) -> dict[str, Any]:
    """Parse ``k1=v1, k2=v2`` call argument strings via Python AST when possible."""
    try:
        call_node = ast.parse(f"_fn({raw})", mode="eval").body
        if isinstance(call_node, ast.Call):
            out: dict[str, Any] = {}
            for idx, arg in enumerate(call_node.args):
                out[f"arg{idx}"] = ast.literal_eval(arg) if isinstance(arg, ast.Constant) else ast.unparse(arg)
            for kw in call_node.keywords:
                if kw.arg is not None:
                    try:
                        out[kw.arg] = ast.literal_eval(kw.value)
                    except (ValueError, SyntaxError):
                        out[kw.arg] = ast.unparse(kw.value)
            if out:
                return out
    except SyntaxError:
        pass
    return {"raw": raw}


def _node_references_name(node: ast.AST, target_src: str) -> bool:
    """Return True if ``node`` references ``target_src`` (e.g. ``x = x + 1``)."""
    root_name = target_src.split(".", 1)[0].split("[", 1)[0]
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name) and sub.id == root_name:
            # For dotted/subscripted targets, check exact subtree unparse match.
            if root_name == target_src:
                return True
        if ast.unparse(sub) == target_src:
            return True
    return False


def _is_python_noop_stmt(stmt: ast.stmt) -> bool:
    if isinstance(stmt, ast.Pass):
        return True
    if isinstance(stmt, ast.Expr):
        val = stmt.value
        if isinstance(val, ast.Constant) and isinstance(val.value, str):
            return True
        if isinstance(val, ast.Call):
            fn_src = ast.unparse(val.func)
            if _is_noop_tool(fn_src):
                return True
    return False


def _dedupe_python_stmts(stmts: list[ast.stmt]) -> list[ast.stmt]:
    """Recursively deduplicate overwritten assignments, definitions, and no-ops."""
    # Recurse into nested bodies first.
    for stmt in stmts:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.With, ast.AsyncWith, ast.For, ast.AsyncFor)):
            stmt.body = _dedupe_python_stmts(stmt.body)
        elif isinstance(stmt, ast.If):
            stmt.body = _dedupe_python_stmts(stmt.body)
            stmt.orelse = _dedupe_python_stmts(stmt.orelse)
        elif isinstance(stmt, ast.While):
            stmt.body = _dedupe_python_stmts(stmt.body)
            stmt.orelse = _dedupe_python_stmts(stmt.orelse)
        elif isinstance(stmt, ast.Try):
            stmt.body = _dedupe_python_stmts(stmt.body)
            for handler in stmt.handlers:
                handler.body = _dedupe_python_stmts(handler.body)
            stmt.orelse = _dedupe_python_stmts(stmt.orelse)
            stmt.finalbody = _dedupe_python_stmts(stmt.finalbody)

    non_noop = [s for s in stmts if not _is_python_noop_stmt(s)]
    working = non_noop if non_noop else stmts

    # Identify overwritable statement keys in sequence.
    keys: list[str | None] = []
    last_idx: dict[str, int] = {}
    for idx, stmt in enumerate(working):
        key: str | None = None
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            target_src = ast.unparse(stmt.targets[0])
            if not _node_references_name(stmt.value, target_src):
                key = f"assign::{target_src}"
        elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
            target_src = ast.unparse(stmt.target)
            if not _node_references_name(stmt.value, target_src):
                key = f"assign::{target_src}"
        elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            key = f"def::{stmt.name}"
        elif isinstance(stmt, ast.ClassDef):
            key = f"class::{stmt.name}"
        elif isinstance(stmt, (ast.Import, ast.ImportFrom)):
            key = f"import::{ast.unparse(stmt)}"
        elif isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
            call_src = ast.unparse(stmt.value)
            key = f"call::{call_src}"

        keys.append(key)
        if key is not None:
            last_idx[key] = idx

    out: list[ast.stmt] = []
    for idx, stmt in enumerate(working):
        key = keys[idx]
        if key is None or last_idx[key] == idx:
            out.append(stmt)
    return out


def _skeletonize_python_ast(code: str) -> str | None:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    tree.body = _dedupe_python_stmts(tree.body)
    ast.fix_missing_locations(tree)
    return ast.unparse(tree).strip()


def _skeletonize_generic_lines(lines: Sequence[str]) -> str:
    """Fallback skeletonizer for Rust, shell, or mixed line-oriented traces."""
    cleaned: list[str] = []
    for line in lines:
        s = line.strip()
        if not s:
            continue
        if _is_chatter_comment(s):
            continue
        if _CHATTER_LINE_RE.match(s) and not _looks_like_code_or_call(s):
            continue
        cleaned.append(line.rstrip())

    if not cleaned:
        return ""

    # Deduplicate overwritten assignments or consecutive duplicates within same block depth.
    depth = 0
    keys: list[str | None] = []
    last_idx: dict[str, int] = {}
    for idx, line in enumerate(cleaned):
        s = line.strip()
        key: str | None = None
        m_let = _RUST_LET_ASSIGN_RE.match(s)
        if m_let:
            var_name, rhs = m_let.group(1), m_let.group(2)
            if not re.search(rf"\b{re.escape(var_name)}\b", rhs):
                key = f"d{depth}::let::{var_name}"
        else:
            m_attr = _GENERIC_ATTR_ASSIGN_RE.match(s)
            if m_attr and not s.startswith(("if ", "while ", "for ", "return ")):
                lhs, rhs = m_attr.group(1), m_attr.group(2)
                if lhs not in rhs:
                    key = f"d{depth}::assign::{lhs}"
        keys.append(key)
        if key is not None:
            last_idx[key] = idx
        depth += s.count("{") - s.count("}")

    deduped: list[str] = []
    prev_line: str | None = None
    for idx, line in enumerate(cleaned):
        key = keys[idx]
        if key is not None and last_idx[key] != idx:
            continue
        stripped = line.strip()
        if stripped == prev_line and stripped not in {"{", "}"}:
            continue
        deduped.append(stripped)
        prev_line = stripped
    return "\n".join(deduped)


def skeletonize_trace(raw_trace: str | Sequence[Mapping[str, Any]]) -> tuple[str, float]:
    """Compress a raw MCP/code trace into a minimal canonical skeleton.

    Strips conversational filler/chatter, failed attempts, no-op calls, and
    redundant exploratory read calls, and deduplicates overwritten edits to the
    same object or symbol.

    Returns ``(skeleton_text, compression_ratio)`` where
    ``compression_ratio = len(raw) / max(1, len(skeleton))`` (``0.0`` when
    ``raw`` is empty).
    """
    if not isinstance(raw_trace, str):
        records = list(raw_trace)
        if not records:
            return "", 0.0
        raw_str = _canonical_json(records)
        skeleton = _skeletonize_tool_calls(records)
        ratio = len(raw_str) / max(1, len(skeleton))
        return skeleton, ratio

    raw_str = raw_trace
    if not raw_str.strip():
        return "", 0.0

    stripped = raw_str.strip()

    # 1. JSON array of tool calls.
    if stripped.startswith("["):
        try:
            loaded = json.loads(stripped)
            if isinstance(loaded, list) and all(isinstance(x, Mapping) for x in loaded):
                skeleton = _skeletonize_tool_calls(loaded)
                return skeleton, len(raw_str) / max(1, len(skeleton))
        except json.JSONDecodeError:
            pass

    # 2. JSONL lines of tool calls.
    raw_lines = raw_str.splitlines()
    non_empty_lines = [ln for ln in raw_lines if ln.strip()]
    if non_empty_lines and all(ln.lstrip().startswith("{") for ln in non_empty_lines):
        jsonl_records: list[Mapping[str, Any]] = []
        all_json = True
        for ln in non_empty_lines:
            try:
                obj = json.loads(ln)
                if isinstance(obj, Mapping):
                    jsonl_records.append(obj)
                else:
                    all_json = False
                    break
            except json.JSONDecodeError:
                all_json = False
                break
        if all_json and jsonl_records:
            skeleton = _skeletonize_tool_calls(jsonl_records)
            return skeleton, len(raw_str) / max(1, len(skeleton))

    # 3. Strip markdown fences and conversational chatter lines.
    kept_lines: list[str] = []
    for ln in raw_lines:
        if _FENCE_RE.match(ln):
            continue
        s = ln.strip()
        if not s:
            continue
        if _is_chatter_comment(s):
            continue
        if _CHATTER_LINE_RE.match(s) and not _looks_like_code_or_call(s):
            continue
        kept_lines.append(ln)

    if not kept_lines:
        return "", len(raw_str) / 1.0

    # 4. Textual MCP tool-call trace (when most/all kept lines are tool calls).
    parsed_text_calls = [_parse_text_tool_call(ln) for ln in kept_lines]
    if parsed_text_calls and all(c is not None for c in parsed_text_calls):
        skeleton = _skeletonize_tool_calls([c for c in parsed_text_calls if c is not None])
        return skeleton, len(raw_str) / max(1, len(skeleton))

    # 5. Python / bpy AST skeletonization if valid Python.
    joined = "\n".join(kept_lines)
    py_skel = _skeletonize_python_ast(joined)
    if py_skel is not None:
        return py_skel, len(raw_str) / max(1, len(py_skel))

    # 6. Mixed text containing inline tool calls + other lines: skeletonize tool calls.
    if any(c is not None for c in parsed_text_calls):
        call_records = [c for c in parsed_text_calls if c is not None]
        other_lines = [ln for ln, c in zip(kept_lines, parsed_text_calls) if c is None and _looks_like_code_or_call(ln)]
        call_skel = _skeletonize_tool_calls(call_records)
        other_skel = _skeletonize_generic_lines(other_lines) if other_lines else ""
        parts = [p for p in (call_skel, other_skel) if p]
        skeleton = "\n".join(parts)
        return skeleton, len(raw_str) / max(1, len(skeleton))

    # 7. Generic/Rust line-level skeletonizer.
    skeleton = _skeletonize_generic_lines(kept_lines)
    return skeleton, len(raw_str) / max(1, len(skeleton))


class McpFlightRecorder:
    """Passive MCP session recorder that emits verified counterfactual repair pairs.

    Recorded tool calls are buffered in memory and emitted to
    ``<out_raw_dir>/harvested_traces.jsonl`` only when ``finalize_session``
    is called with ``verifier_passed=True``.
    """

    def __init__(self, session_id: str | None = None) -> None:
        self.session_id: str = session_id or f"mcp-{uuid.uuid4().hex[:12]}"
        self._calls: list[dict[str, Any]] = []

    @property
    def calls(self) -> list[dict[str, Any]]:
        """Return a deep copy of recorded tool calls in order."""
        return copy.deepcopy(self._calls)

    def record_call(
        self,
        tool_name: str,
        args: dict[str, Any],
        result: dict[str, Any],
        ok: bool,
    ) -> None:
        """Record a single MCP tool invocation and outcome."""
        self._calls.append(
            {
                "tool_name": str(tool_name),
                "args": copy.deepcopy(dict(args)) if isinstance(args, Mapping) else {},
                "result": copy.deepcopy(dict(result)) if isinstance(result, Mapping) else {},
                "ok": bool(ok),
            }
        )

    def finalize_session(
        self,
        initial_state: str,
        verifier_passed: bool,
        error_trace: str,
        out_raw_dir: Path,
        domain: str = "blender_3d",
    ) -> CounterfactualRepairPair | None:
        """Finalize the session and emit a capsule only if ``verifier_passed`` is True."""
        if not verifier_passed:
            return None

        raw_verified_fix = _canonical_json(self._calls)
        skeleton_fix, compression_ratio = skeletonize_trace(self._calls)

        digest = _compute_digest(
            {
                "source_kind": "mcp_session",
                "domain": str(domain),
                "broken_state": str(initial_state),
                "error_trace": str(error_trace),
                "verified_fix": raw_verified_fix,
                "skeleton_fix": skeleton_fix,
            }
        )
        pair = CounterfactualRepairPair(
            pair_id=f"mcp-{digest[:16]}",
            source_kind="mcp_session",
            domain=str(domain),
            broken_state=str(initial_state),
            error_trace=str(error_trace),
            verified_fix=raw_verified_fix,
            skeleton_fix=skeleton_fix,
            compression_ratio=compression_ratio,
            digest=digest,
        )

        out_path = Path(out_raw_dir) / HARVESTED_TRACES_FILENAME
        _atomic_append_jsonl(out_path, pair.to_dict())
        return pair


def _infer_diff_domain(file_paths: Sequence[str], diff_text: str) -> str:
    if "bpy." in diff_text or "import bpy" in diff_text:
        return "blender_3d"
    exts = {Path(p).suffix.lower() for p in file_paths if p}
    if ".py" in exts:
        return "python"
    if ".rs" in exts:
        return "rust"
    if exts & {".ts", ".tsx"}:
        return "typescript"
    if exts & {".js", ".jsx"}:
        return "javascript"
    if exts & {".c", ".cc", ".cpp", ".h", ".hpp"}:
        return "cpp"
    if exts & {".toml", ".json", ".yaml", ".yml"}:
        return "config"
    return "code"


def _extract_diff_components(diff_text: str) -> tuple[list[str], str, str]:
    """Parse unified diff text into ``(changed_files, parent_code, skeleton_input)``."""
    changed_files: list[str] = []
    parent_lines: list[str] = []
    added_lines: list[str] = []
    deleted_lines: list[str] = []
    in_hunk = False

    for line in diff_text.splitlines():
        if line.startswith("diff --git "):
            in_hunk = False
            parts = line.split()
            if len(parts) >= 4 and parts[3].startswith("b/"):
                fpath = parts[3][2:]
                if fpath not in changed_files:
                    changed_files.append(fpath)
            continue
        if line.startswith("--- "):
            in_hunk = False
            continue
        if line.startswith("+++ "):
            in_hunk = False
            target = line[4:].strip()
            if target.startswith("b/"):
                target = target[2:]
            if target and target != "/dev/null" and target not in changed_files:
                changed_files.append(target)
            continue
        if line.startswith("index ") or line.startswith("\\ No newline"):
            continue
        if line.startswith("@@ "):
            in_hunk = True
            continue
        if not in_hunk:
            continue

        if line.startswith("-"):
            body = line[1:]
            parent_lines.append(body)
            deleted_lines.append(body)
        elif line.startswith("+"):
            added_lines.append(line[1:])
        elif line.startswith(" "):
            parent_lines.append(line[1:])

    parent_code = "\n".join(parent_lines).strip()
    if added_lines:
        skel_source = "\n".join(added_lines)
    elif deleted_lines:
        skel_source = "\n".join(f"- {ln.strip()}" for ln in deleted_lines if ln.strip())
    else:
        skel_source = ""
    return changed_files, parent_code, skel_source


def _run_git(repo_path: Path, args: Sequence[str]) -> subprocess.CompletedProcess[str] | None:
    try:
        return subprocess.run(
            ["git", "-C", str(repo_path), *args],
            capture_output=True,
            text=True,
            timeout=_GIT_TIMEOUT_SECONDS,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None


class GitDiffInvariantMiner:
    """Read-only git history miner extracting counterfactual ``fix:`` repair pairs."""

    @staticmethod
    def parse_diff_text_to_pair(
        commit_sha: str,
        subject: str,
        diff_text: str,
    ) -> CounterfactualRepairPair:
        """Deterministically convert a commit SHA, subject, and unified diff into a pair."""
        changed_files, parent_code, skel_source = _extract_diff_components(diff_text)
        domain = _infer_diff_domain(changed_files, diff_text)

        if skel_source:
            skeleton_fix, _ = skeletonize_trace(skel_source)
            if not skeleton_fix:
                skeleton_fix = "\n".join(
                    ln.strip() for ln in skel_source.splitlines() if ln.strip()
                )
        else:
            skeleton_fix = ""

        compression_ratio = (
            len(diff_text) / max(1, len(skeleton_fix)) if diff_text else 0.0
        )

        digest = _compute_digest(
            {
                "source_kind": "git_commit",
                "commit_sha": str(commit_sha),
                "domain": domain,
                "broken_state": parent_code,
                "error_trace": str(subject),
                "verified_fix": diff_text,
                "skeleton_fix": skeleton_fix,
            }
        )
        short_id = commit_sha[:12] if commit_sha else digest[:12]
        return CounterfactualRepairPair(
            pair_id=f"git-{short_id}",
            source_kind="git_commit",
            domain=domain,
            broken_state=parent_code,
            error_trace=str(subject),
            verified_fix=diff_text,
            skeleton_fix=skeleton_fix,
            compression_ratio=compression_ratio,
            digest=digest,
        )

    @staticmethod
    def mine_fix_commits(
        repo_path: Path,
        *,
        max_commits: int = 20,
        prefix_filter: tuple[str, ...] = DEFAULT_PREFIX_FILTER,
    ) -> list[CounterfactualRepairPair]:
        """Mine up to ``max_commits`` matching ``fix:`` commits from ``repo_path``."""
        repo = Path(repo_path)
        if max_commits <= 0 or not prefix_filter or not repo.exists() or not repo.is_dir():
            return []

        check = _run_git(repo, ("rev-parse", "--is-inside-work-tree"))
        if check is None or check.returncode != 0 or check.stdout.strip() != "true":
            return []

        log_res = _run_git(repo, ("log", "--no-merges", "--format=%H%x1f%s"))
        if log_res is None or log_res.returncode != 0:
            return []

        norm_prefixes = tuple(p.lower() for p in prefix_filter if p)
        if not norm_prefixes:
            return []

        pairs: list[CounterfactualRepairPair] = []
        for raw_line in log_res.stdout.splitlines():
            if "\x1f" not in raw_line:
                continue
            sha, subject = raw_line.split("\x1f", 1)
            sha = sha.strip()
            subject_clean = subject.strip()
            if not sha or not subject_clean.lower().startswith(norm_prefixes):
                continue

            show_res = _run_git(
                repo, ("show", "--format=", "--patch", "--unified=3", sha)
            )
            if show_res is None or show_res.returncode != 0:
                continue
            diff_text = show_res.stdout
            if not diff_text.strip():
                continue

            pair = GitDiffInvariantMiner.parse_diff_text_to_pair(
                sha, subject_clean, diff_text
            )

            # Enrich broken_state with bounded parent blobs when parent commit exists.
            parent_check = _run_git(repo, ("rev-parse", "--verify", "--quiet", f"{sha}^"))
            if parent_check is not None and parent_check.returncode == 0:
                changed_files, _, _ = _extract_diff_components(diff_text)
                parent_blobs: list[str] = []
                total_bytes = 0
                for rel in changed_files:
                    blob_res = _run_git(repo, ("show", f"{sha}^:{rel}"))
                    if blob_res is None or blob_res.returncode != 0:
                        continue
                    blob = blob_res.stdout
                    if "\x00" in blob:
                        continue
                    blob_bytes = len(blob.encode("utf-8"))
                    if total_bytes + blob_bytes > _MAX_PARENT_CODE_BYTES:
                        continue
                    total_bytes += blob_bytes
                    if len(changed_files) > 1:
                        parent_blobs.append(f"# {rel}\n{blob.rstrip()}")
                    else:
                        parent_blobs.append(blob.rstrip())
                if parent_blobs:
                    enriched_broken = "\n\n".join(parent_blobs)
                    digest = _compute_digest(
                        {
                            "source_kind": "git_commit",
                            "commit_sha": sha,
                            "domain": pair.domain,
                            "broken_state": enriched_broken,
                            "error_trace": pair.error_trace,
                            "verified_fix": pair.verified_fix,
                            "skeleton_fix": pair.skeleton_fix,
                        }
                    )
                    pair = CounterfactualRepairPair(
                        pair_id=pair.pair_id,
                        source_kind=pair.source_kind,
                        domain=pair.domain,
                        broken_state=enriched_broken,
                        error_trace=pair.error_trace,
                        verified_fix=pair.verified_fix,
                        skeleton_fix=pair.skeleton_fix,
                        compression_ratio=pair.compression_ratio,
                        digest=digest,
                    )

            pairs.append(pair)
            if len(pairs) >= max_commits:
                break

        return pairs


__all__ = [
    "CounterfactualRepairPair",
    "DEFAULT_PREFIX_FILTER",
    "GitDiffInvariantMiner",
    "HARVESTED_TRACES_FILENAME",
    "McpFlightRecorder",
    "skeletonize_trace",
]

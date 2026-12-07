# SPDX-License-Identifier: GPL-3.0-or-later
"""Real Codebase Relational World-Graph & Symbol Handbook Indexer for Soma.

Scans real Rust (``.rs``) and Python (``.py``) repositories into:
1. A :class:`soma.plasticity.RelationalGraph` with typed ``file``, ``struct``,
   ``entity``, and ``register`` nodes plus ``depends_on`` / ``relates_to`` edges.
2. A BLAKE3-verified Soma ``.handbook`` (``symbols.json``) loadable by
   :class:`soma.handbook.Handbook` for exact zero-hallucination symbol lookups.
3. Tension-propagated impact subgraphs (:meth:`CodebaseWorldIndexer.query_impact_subgraph`)
   so an agent attends only to the symbols affected by a change rather than the
   entire repository.
"""
from __future__ import annotations

import ast
import json
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import soma_contract as sc

from .plasticity import RelationalGraph
from .util import atomic_write

DEFAULT_SKIP_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        "target",
        "__pycache__",
        ".venv",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        "node_modules",
        ".tox",
        "dist",
        "build",
    }
)

_PY_BUILTIN_CALLS: frozenset[str] = frozenset(
    {
        "abs",
        "all",
        "any",
        "bool",
        "bytes",
        "callable",
        "chr",
        "dict",
        "dir",
        "enumerate",
        "filter",
        "float",
        "format",
        "frozenset",
        "getattr",
        "hasattr",
        "hash",
        "id",
        "int",
        "isinstance",
        "issubclass",
        "iter",
        "len",
        "list",
        "map",
        "max",
        "min",
        "next",
        "object",
        "open",
        "ord",
        "pow",
        "print",
        "property",
        "range",
        "repr",
        "reversed",
        "round",
        "set",
        "setattr",
        "slice",
        "sorted",
        "staticmethod",
        "classmethod",
        "str",
        "sum",
        "super",
        "tuple",
        "type",
        "vars",
        "zip",
        "Exception",
        "ValueError",
        "TypeError",
        "RuntimeError",
        "KeyError",
        "IndexError",
        "AttributeError",
        "FileNotFoundError",
        "OSError",
        "NotImplementedError",
        "Path",
    }
)

_RUST_SKIP_CALLS: frozenset[str] = frozenset(
    {
        "if",
        "else",
        "while",
        "for",
        "loop",
        "match",
        "return",
        "let",
        "mut",
        "fn",
        "pub",
        "struct",
        "enum",
        "trait",
        "impl",
        "where",
        "use",
        "mod",
        "crate",
        "self",
        "Self",
        "super",
        "Some",
        "None",
        "Ok",
        "Err",
        "Vec",
        "String",
        "Box",
        "Option",
        "Result",
        "vec",
        "format",
        "assert",
        "assert_eq",
        "assert_ne",
        "debug_assert",
        "panic",
        "todo",
        "unimplemented",
        "unreachable",
        "write",
        "writeln",
        "print",
        "println",
        "eprint",
        "eprintln",
        "matches",
        "cfg",
        "derive",
        "allow",
    }
)

# Rust declaration patterns (applied to comment/string-stripped code).
_RS_STRUCT_RE = re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?struct\s+([A-Za-z_][A-Za-z0-9_]*)\b")
_RS_TRAIT_RE = re.compile(
    r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:unsafe\s+)?trait\s+([A-Za-z_][A-Za-z0-9_]*)\b"
)
_RS_ENUM_RE = re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?enum\s+([A-Za-z_][A-Za-z0-9_]*)\b")
_RS_CONST_RE = re.compile(
    r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:const|static)\s+(?:mut\s+)?([A-Z][A-Z0-9_]+)\s*:"
)
_RS_IMPL_RE = re.compile(
    r"^\s*(?:unsafe\s+)?impl(?:\s*<[^>]*>)?\s+(?:[A-Za-z0-9_:<>]+\s+for\s+)?([A-Za-z_][A-Za-z0-9_]*)\b"
)
_RS_FN_RE = re.compile(
    r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:default\s+)?(?:const\s+)?(?:async\s+)?(?:unsafe\s+)?"
    r"(?:extern\s+(?:\"[^\"]*\"\s+)?)?fn\s+([A-Za-z_][A-Za-z0-9_]*)\b"
)
_RS_MOD_RE = re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?mod\s+([A-Za-z_][A-Za-z0-9_]*)\s*;")
_RS_USE_RE = re.compile(r"(?:pub(?:\([^)]*\))?\s+)?use\s+([^;]+);")
_RS_CALL_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*(?:::<[^>]*>)?\s*\(")
_RS_PATH_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)::([A-Za-z_][A-Za-z0-9_]*)\b")
_RS_TYPE_REF_RE = re.compile(r"\b([A-Z][A-Za-z0-9_]+)\b")


@dataclass
class SymbolInfo:
    """One extracted symbol from a Rust or Python source file."""

    name: str
    kind: str  # struct | class | trait | enum | function | method | constant
    node_kind: str  # struct | entity | register
    file: str
    line: int
    language: str  # rust | python
    owner: str = ""
    calls: list[str] = field(default_factory=list)

    @property
    def qualified_label(self) -> str:
        return f"{self.owner}.{self.name}" if self.owner else self.name

    @property
    def node_id(self) -> str:
        if self.node_kind == "struct":
            return f"struct:{self.file}::{self.name}"
        if self.node_kind == "register":
            return f"const:{self.file}::{self.name}"
        return f"fn:{self.file}::{self.qualified_label}"


@dataclass
class FileIndex:
    """Extracted symbols, imports, and references for one source file."""

    path: str
    language: str
    module_path: str
    symbols: list[SymbolInfo] = field(default_factory=list)
    imported_modules: list[str] = field(default_factory=list)
    imported_symbols: list[str] = field(default_factory=list)


def _should_skip_dir(name: str, skip_dirs: frozenset[str]) -> bool:
    return name in skip_dirs or name.startswith(".venv")


def _file_key(rel_path: str) -> str:
    """Normalize a relative file path into a dot-free key for ``Handbook.get``."""
    return re.sub(r"[^A-Za-z0-9_]+", "_", rel_path).strip("_")


def _module_path_from_rel(rel_path: str) -> str:
    p = Path(rel_path)
    parts = list(p.with_suffix("").parts)
    if parts and parts[-1] in ("__init__", "mod", "lib"):
        parts = parts[:-1]
    return ".".join(parts) if parts else p.stem


def _strip_rust_comments_and_strings(source: str) -> str:
    """Strip Rust comments and string/char literals while preserving newlines."""
    out: list[str] = []
    n = len(source)
    i = 0
    while i < n:
        ch = source[i]
        nxt = source[i + 1] if i + 1 < n else ""
        # Line comment
        if ch == "/" and nxt == "/":
            i += 2
            while i < n and source[i] != "\n":
                i += 1
            continue
        # Block comment (supports nesting in Rust)
        if ch == "/" and nxt == "*":
            depth = 1
            i += 2
            while i < n and depth > 0:
                if source[i] == "/" and i + 1 < n and source[i + 1] == "*":
                    depth += 1
                    i += 2
                elif source[i] == "*" and i + 1 < n and source[i + 1] == "/":
                    depth -= 1
                    i += 2
                else:
                    if source[i] == "\n":
                        out.append("\n")
                    i += 1
            continue
        # Raw string r#"..."#
        if ch == "r" and (nxt == '"' or nxt == "#"):
            j = i + 1
            hashes = 0
            while j < n and source[j] == "#":
                hashes += 1
                j += 1
            if j < n and source[j] == '"':
                out.append(" ")
                i = j + 1
                end_seq = '"' + ("#" * hashes)
                while i < n:
                    if source.startswith(end_seq, i):
                        i += len(end_seq)
                        break
                    if source[i] == "\n":
                        out.append("\n")
                    i += 1
                continue
        # Normal string literal
        if ch == '"':
            out.append(" ")
            i += 1
            while i < n:
                if source[i] == "\\":
                    i += 2
                    continue
                if source[i] == '"':
                    i += 1
                    break
                if source[i] == "\n":
                    out.append("\n")
                i += 1
            continue
        # Char literal (avoid lifetimes like 'a or 'static)
        if ch == "'" and i + 2 < n:
            if source[i + 1] == "\\" and i + 3 < n:
                end_q = source.find("'", i + 2)
                if end_q != -1 and end_q - i <= 8:
                    out.append(" ")
                    i = end_q + 1
                    continue
            elif source[i + 2] == "'":
                out.append(" ")
                i += 3
                continue
        out.append(ch)
        i += 1
    return "".join(out)


def _expand_rust_use_expr(expr: str) -> tuple[list[str], list[str]]:
    """Extract (module_names, symbol_names) from a Rust ``use`` path expression."""
    modules: list[str] = []
    symbols: list[str] = []
    cleaned = " ".join(expr.split())

    if "{" in cleaned and "}" in cleaned:
        prefix, rest = cleaned.split("{", 1)
        body = rest.rsplit("}", 1)[0]
        prefix_parts = [p for p in prefix.strip().strip(":").split("::") if p and p not in ("crate", "self", "super")]
        if prefix_parts:
            modules.append(prefix_parts[-1])
            modules.append(".".join(prefix_parts))
        for item in body.split(","):
            item = item.strip()
            if not item or item == "self" or item == "*":
                continue
            item = item.split(" as ", 1)[0].strip()
            seg = item.split("::")[-1].strip()
            if seg and seg != "self":
                symbols.append(seg)
    else:
        item = cleaned.split(" as ", 1)[0].strip()
        parts = [p for p in item.split("::") if p and p not in ("crate", "self", "super", "*")]
        if len(parts) >= 2:
            modules.append(parts[-2])
            modules.append(".".join(parts[:-1]))
            symbols.append(parts[-1])
        elif len(parts) == 1:
            modules.append(parts[0])
            symbols.append(parts[0])
    return modules, symbols


def _extract_rust_calls(body: str) -> list[str]:
    refs: set[str] = set()
    for m in _RS_CALL_RE.finditer(body):
        name = m.group(1)
        if name not in _RUST_SKIP_CALLS and len(name) >= 2:
            refs.add(name)
    for m in _RS_PATH_RE.finditer(body):
        left, right = m.group(1), m.group(2)
        if left not in _RUST_SKIP_CALLS and len(left) >= 2:
            refs.add(left)
        if right not in _RUST_SKIP_CALLS and len(right) >= 2:
            refs.add(right)
    for m in _RS_TYPE_REF_RE.finditer(body):
        tname = m.group(1)
        if tname not in _RUST_SKIP_CALLS:
            refs.add(tname)
    return sorted(refs)


def _parse_rust_file(path: Path, rel_path: str) -> FileIndex:
    raw = path.read_text("utf-8", errors="replace")
    stripped = _strip_rust_comments_and_strings(raw)
    fi = FileIndex(
        path=rel_path,
        language="rust",
        module_path=_module_path_from_rel(rel_path),
    )

    # Extract `use` imports across multi-line statements.
    for m in _RS_USE_RE.finditer(stripped):
        mods, syms = _expand_rust_use_expr(m.group(1))
        fi.imported_modules.extend(mods)
        fi.imported_symbols.extend(syms)

    lines = stripped.splitlines()
    brace_depth = 0
    # Stack of (owner_name, entry_brace_depth) for active impl/trait blocks.
    scope_stack: list[tuple[str, int]] = []
    pending_scope: str | None = None
    # Active function body capture: (SymbolInfo, start_brace_depth, body_lines)
    active_fn: tuple[SymbolInfo, int, list[str]] | None = None
    pending_fn: SymbolInfo | None = None

    for lineno, line in enumerate(lines, 1):
        # Record `mod foo;` declarations as module dependencies.
        mod_m = _RS_MOD_RE.match(line)
        if mod_m:
            fi.imported_modules.append(mod_m.group(1))

        # Top-level or nested declarations.
        if active_fn is None:
            m_struct = _RS_STRUCT_RE.match(line)
            m_trait = _RS_TRAIT_RE.match(line)
            m_enum = _RS_ENUM_RE.match(line)
            m_const = _RS_CONST_RE.match(line)
            m_impl = _RS_IMPL_RE.match(line)
            m_fn = _RS_FN_RE.match(line)

            if m_struct:
                fi.symbols.append(
                    SymbolInfo(
                        name=m_struct.group(1),
                        kind="struct",
                        node_kind="struct",
                        file=rel_path,
                        line=lineno,
                        language="rust",
                    )
                )
            elif m_trait:
                tname = m_trait.group(1)
                fi.symbols.append(
                    SymbolInfo(
                        name=tname,
                        kind="trait",
                        node_kind="struct",
                        file=rel_path,
                        line=lineno,
                        language="rust",
                    )
                )
                pending_scope = tname
            elif m_enum:
                fi.symbols.append(
                    SymbolInfo(
                        name=m_enum.group(1),
                        kind="enum",
                        node_kind="struct",
                        file=rel_path,
                        line=lineno,
                        language="rust",
                    )
                )
            elif m_const:
                fi.symbols.append(
                    SymbolInfo(
                        name=m_const.group(1),
                        kind="constant",
                        node_kind="register",
                        file=rel_path,
                        line=lineno,
                        language="rust",
                    )
                )
            elif m_impl:
                pending_scope = m_impl.group(1)
            elif m_fn:
                owner = scope_stack[-1][0] if scope_stack else ""
                sym = SymbolInfo(
                    name=m_fn.group(1),
                    kind="method" if owner else "function",
                    node_kind="entity",
                    file=rel_path,
                    line=lineno,
                    language="rust",
                    owner=owner,
                )
                fi.symbols.append(sym)
                if ";" not in line or "{" in line:
                    pending_fn = sym

        opens = line.count("{")
        closes = line.count("}")

        if pending_scope is not None and opens > 0:
            scope_stack.append((pending_scope, brace_depth))
            pending_scope = None

        if pending_fn is not None:
            if opens > 0:
                active_fn = (pending_fn, brace_depth, [line])
                pending_fn = None
            elif ";" in line:
                pending_fn = None
        elif active_fn is not None:
            active_fn[2].append(line)

        brace_depth = max(0, brace_depth + opens - closes)

        if active_fn is not None and brace_depth <= active_fn[1]:
            sym, _, body_lines = active_fn
            sym.calls = _extract_rust_calls("\n".join(body_lines))
            active_fn = None

        while scope_stack and brace_depth <= scope_stack[-1][1]:
            scope_stack.pop()

    fi.imported_modules = sorted(set(fi.imported_modules))
    fi.imported_symbols = sorted(set(fi.imported_symbols))
    return fi


def _collect_py_calls(node: ast.AST) -> list[str]:
    refs: set[str] = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call):
            fn = sub.func
            if isinstance(fn, ast.Name) and fn.id not in _PY_BUILTIN_CALLS:
                refs.add(fn.id)
            elif isinstance(fn, ast.Attribute) and fn.attr not in _PY_BUILTIN_CALLS:
                refs.add(fn.attr)
                if isinstance(fn.value, ast.Name) and fn.value.id not in ("self", "cls") and fn.value.id not in _PY_BUILTIN_CALLS:
                    refs.add(fn.value.id)
        elif isinstance(sub, ast.Name):
            if sub.id and sub.id[0].isupper() and sub.id not in _PY_BUILTIN_CALLS:
                refs.add(sub.id)
    return sorted(refs)


def _is_py_constant_name(name: str) -> bool:
    return (
        len(name) >= 2
        and not name.startswith("_")
        and name == name.upper()
        and any(c.isalpha() for c in name)
    )


def _parse_python_file(path: Path, rel_path: str) -> FileIndex:
    raw = path.read_text("utf-8", errors="replace")
    fi = FileIndex(
        path=rel_path,
        language="python",
        module_path=_module_path_from_rel(rel_path),
    )
    try:
        tree = ast.parse(raw, filename=rel_path)
    except SyntaxError:
        return fi

    pkg_parts = fi.module_path.split(".")[:-1] if "." in fi.module_path else []

    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                fi.imported_modules.append(alias.name)
                fi.imported_modules.append(alias.name.split(".")[-1])
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if node.level and node.level > 0:
                up = node.level - 1
                base = pkg_parts[: len(pkg_parts) - up] if up <= len(pkg_parts) else []
                resolved = ".".join([*base, *(mod.split(".") if mod else [])])
                if resolved:
                    fi.imported_modules.append(resolved)
                    fi.imported_modules.append(resolved.split(".")[-1])
            elif mod:
                fi.imported_modules.append(mod)
                fi.imported_modules.append(mod.split(".")[-1])
            for alias in node.names:
                if alias.name != "*":
                    fi.imported_symbols.append(alias.name)
        elif isinstance(node, ast.ClassDef):
            base_refs: list[str] = []
            for base in node.bases:
                if isinstance(base, ast.Name) and base.id not in _PY_BUILTIN_CALLS:
                    base_refs.append(base.id)
                elif isinstance(base, ast.Attribute) and base.attr not in _PY_BUILTIN_CALLS:
                    base_refs.append(base.attr)
            fi.symbols.append(
                SymbolInfo(
                    name=node.name,
                    kind="class",
                    node_kind="struct",
                    file=rel_path,
                    line=node.lineno,
                    language="python",
                    calls=sorted(set(base_refs)),
                )
            )
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    fi.symbols.append(
                        SymbolInfo(
                            name=item.name,
                            kind="method",
                            node_kind="entity",
                            file=rel_path,
                            line=item.lineno,
                            language="python",
                            owner=node.name,
                            calls=_collect_py_calls(item),
                        )
                    )
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            fi.symbols.append(
                SymbolInfo(
                    name=node.name,
                    kind="function",
                    node_kind="entity",
                    file=rel_path,
                    line=node.lineno,
                    language="python",
                    calls=_collect_py_calls(node),
                )
            )
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and _is_py_constant_name(target.id):
                    fi.symbols.append(
                        SymbolInfo(
                            name=target.id,
                            kind="constant",
                            node_kind="register",
                            file=rel_path,
                            line=node.lineno,
                            language="python",
                        )
                    )
        elif isinstance(node, ast.AnnAssign):
            if isinstance(node.target, ast.Name) and _is_py_constant_name(node.target.id):
                fi.symbols.append(
                    SymbolInfo(
                        name=node.target.id,
                        kind="constant",
                        node_kind="register",
                        file=rel_path,
                        line=node.lineno,
                        language="python",
                    )
                )

    fi.imported_modules = sorted(set(fi.imported_modules))
    fi.imported_symbols = sorted(set(fi.imported_symbols))
    return fi


class CodebaseWorldIndexer:
    """Indexes real Rust and Python repositories into a RelationalGraph & Soma Handbook."""

    def __init__(self, *, skip_dirs: frozenset[str] = DEFAULT_SKIP_DIRS) -> None:
        self.skip_dirs = skip_dirs

    def scan_repository(self, repo_root: str | Path, *, max_files: int = 200) -> list[FileIndex]:
        """Walk ``repo_root`` and parse up to ``max_files`` Rust/Python source files."""
        root = Path(repo_root).resolve()
        if not root.exists():
            raise FileNotFoundError(f"repository root does not exist: {root}")

        candidates: list[tuple[str, Path]] = []
        if root.is_file():
            if root.suffix in (".py", ".rs"):
                candidates.append((root.name, root))
        else:
            stack = [root]
            while stack:
                cur = stack.pop()
                try:
                    entries = sorted(cur.iterdir(), key=lambda p: p.name)
                except OSError:
                    continue
                for entry in entries:
                    if entry.is_dir():
                        if not _should_skip_dir(entry.name, self.skip_dirs):
                            stack.append(entry)
                    elif entry.is_file() and entry.suffix in (".py", ".rs"):
                        rel = entry.relative_to(root).as_posix()
                        candidates.append((rel, entry))

        candidates.sort(key=lambda item: item[0])
        if max_files > 0:
            candidates = candidates[: int(max_files)]

        indexed: list[FileIndex] = []
        for rel_path, full_path in candidates:
            if full_path.suffix == ".py":
                indexed.append(_parse_python_file(full_path, rel_path))
            elif full_path.suffix == ".rs":
                indexed.append(_parse_rust_file(full_path, rel_path))
        return indexed

    def build_relational_graph(
        self,
        repo_root: str | Path,
        *,
        max_files: int = 200,
    ) -> RelationalGraph:
        """Populate a :class:`RelationalGraph` with typed nodes and dependency edges."""
        files = self.scan_repository(repo_root, max_files=max_files)
        graph = RelationalGraph()

        # Lookup tables for cross-file resolution.
        module_to_file_node: dict[str, list[str]] = defaultdict(list)
        symbols_by_name: dict[str, list[SymbolInfo]] = defaultdict(list)
        symbols_by_file_and_name: dict[tuple[str, str], SymbolInfo] = {}
        struct_nodes_by_file_and_name: dict[tuple[str, str], str] = {}

        # Pass 1: Upsert all file and symbol nodes + containment edges.
        for fi in files:
            file_node_id = f"file:{fi.path}"
            graph.upsert_node(
                file_node_id,
                "file",
                label=fi.path,
                attrs={
                    "path": fi.path,
                    "language": fi.language,
                    "module": fi.module_path,
                    "symbol_count": len(fi.symbols),
                },
            )
            stem = Path(fi.path).stem
            module_to_file_node[fi.module_path].append(file_node_id)
            module_to_file_node[stem].append(file_node_id)
            if "." in fi.module_path:
                module_to_file_node[fi.module_path.split(".")[-1]].append(file_node_id)

            for sym in fi.symbols:
                graph.upsert_node(
                    sym.node_id,
                    sym.node_kind,
                    label=sym.qualified_label,
                    attrs={
                        "name": sym.name,
                        "symbol_kind": sym.kind,
                        "owner": sym.owner,
                        "file": fi.path,
                        "line": sym.line,
                        "language": fi.language,
                    },
                )
                graph.add_edge(sym.node_id, file_node_id, "relates_to", weight=0.8)
                symbols_by_name[sym.name].append(sym)
                symbols_by_file_and_name[(fi.path, sym.name)] = sym
                if sym.node_kind == "struct":
                    struct_nodes_by_file_and_name[(fi.path, sym.name)] = sym.node_id

        # Pass 2: Method -> owner struct edges, cross-file imports, and call edges.
        for fi in files:
            file_node_id = f"file:{fi.path}"
            imported_sym_set = set(fi.imported_symbols)

            # File -> imported file edges.
            for mod in fi.imported_modules:
                for target_file_node in module_to_file_node.get(mod, ()):
                    if target_file_node != file_node_id:
                        graph.add_edge(file_node_id, target_file_node, "depends_on", weight=0.85)

            # File -> imported symbol edges.
            for imp_sym in fi.imported_symbols:
                for target_sym in symbols_by_name.get(imp_sym, ()):
                    if target_sym.file != fi.path:
                        graph.add_edge(file_node_id, target_sym.node_id, "depends_on", weight=0.9)

            # Symbol-level relations.
            for sym in fi.symbols:
                if sym.owner:
                    owner_nid = struct_nodes_by_file_and_name.get((fi.path, sym.owner))
                    if owner_nid:
                        graph.add_edge(sym.node_id, owner_nid, "relates_to", weight=0.9)

                for callee in sym.calls:
                    if callee == sym.name:
                        continue
                    # 1. Explicit cross-file imported symbol.
                    if callee in imported_sym_set:
                        for target in symbols_by_name.get(callee, ()):
                            if target.file != fi.path and target.node_id != sym.node_id:
                                graph.add_edge(sym.node_id, target.node_id, "depends_on", weight=0.95)
                        continue
                    # 2. Same-file symbol.
                    same_file_target = symbols_by_file_and_name.get((fi.path, callee))
                    if same_file_target is not None and same_file_target.node_id != sym.node_id:
                        graph.add_edge(sym.node_id, same_file_target.node_id, "depends_on", weight=0.85)
                        continue
                    # 3. Unambiguous repo-wide symbol (<= 2 definitions to avoid generic noise).
                    candidates = symbols_by_name.get(callee, ())
                    if 0 < len(candidates) <= 2:
                        for target in candidates:
                            if target.node_id != sym.node_id:
                                graph.add_edge(sym.node_id, target.node_id, "depends_on", weight=0.75)

        return graph

    def export_symbol_handbook(
        self,
        repo_root: str | Path,
        out_dir: str | Path,
        *,
        name: str = "codebase-symbols",
        max_files: int = 200,
    ) -> dict[str, Any]:
        """Write a BLAKE3-verified Soma ``.handbook`` (``symbols.json``) loadable by ``Handbook``."""
        root = Path(repo_root).resolve()
        files = self.scan_repository(root, max_files=max_files)

        out_path = Path(out_dir)
        handbook_dir = out_path if out_path.name.endswith(".handbook") else out_path / f"{name}.handbook"
        handbook_dir.mkdir(parents=True, exist_ok=True)

        structs_table: dict[str, dict[str, Any]] = {}
        functions_table: dict[str, dict[str, Any]] = {}
        constants_table: dict[str, dict[str, Any]] = {}
        files_table: dict[str, dict[str, Any]] = {}

        for fi in files:
            fkey = _file_key(fi.path)
            file_structs: list[str] = []
            file_funcs: list[str] = []
            file_consts: list[str] = []

            for sym in fi.symbols:
                if sym.node_kind == "struct":
                    file_structs.append(sym.name)
                    entry = structs_table.setdefault(
                        sym.name,
                        {
                            "kind": sym.kind,
                            "file": fi.path,
                            "line": sym.line,
                            "language": fi.language,
                            "methods": {},
                        },
                    )
                    if entry["file"] != fi.path:
                        others = entry.setdefault("also_in", [])
                        if fi.path not in others:
                            others.append(fi.path)
                elif sym.node_kind == "entity":
                    file_funcs.append(sym.qualified_label)
                    if sym.owner:
                        owner_entry = structs_table.setdefault(
                            sym.owner,
                            {
                                "kind": "struct",
                                "file": fi.path,
                                "line": sym.line,
                                "language": fi.language,
                                "methods": {},
                            },
                        )
                        owner_entry["methods"][sym.name] = {
                            "file": fi.path,
                            "line": sym.line,
                            "language": fi.language,
                        }
                        # Also expose non-colliding top-level or owner-qualified key.
                        mkey = f"{sym.owner}__{sym.name}"
                        functions_table.setdefault(
                            mkey,
                            {
                                "kind": sym.kind,
                                "file": fi.path,
                                "line": sym.line,
                                "language": fi.language,
                                "owner": sym.owner,
                            },
                        )
                    else:
                        functions_table.setdefault(
                            sym.name,
                            {
                                "kind": sym.kind,
                                "file": fi.path,
                                "line": sym.line,
                                "language": fi.language,
                                "owner": "",
                            },
                        )
                elif sym.node_kind == "register":
                    file_consts.append(sym.name)
                    constants_table.setdefault(
                        sym.name,
                        {
                            "kind": sym.kind,
                            "file": fi.path,
                            "line": sym.line,
                            "language": fi.language,
                        },
                    )

            files_table[fkey] = {
                "path": fi.path,
                "language": fi.language,
                "module": fi.module_path,
                "structs": sorted(set(file_structs)),
                "functions": sorted(set(file_funcs)),
                "constants": sorted(set(file_consts)),
                "imports": fi.imported_modules,
            }

        payload = {
            "meta": {
                "name": name,
                "repo_root": str(root),
                "file_count": len(files),
                "struct_count": len(structs_table),
                "function_count": len(functions_table),
                "constant_count": len(constants_table),
            },
            "structs": dict(sorted(structs_table.items())),
            "functions": dict(sorted(functions_table.items())),
            "constants": dict(sorted(constants_table.items())),
            "files": dict(sorted(files_table.items())),
        }

        symbols_path = handbook_dir / "symbols.json"
        atomic_write(symbols_path, json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
        tree_hash = sc.tree_hash(handbook_dir)

        return {
            "name": name,
            "path": str(handbook_dir),
            "symbols_path": str(symbols_path),
            "hash": tree_hash,
            "file_count": len(files),
            "struct_count": len(structs_table),
            "function_count": len(functions_table),
            "constant_count": len(constants_table),
        }

    @staticmethod
    def query_impact_subgraph(
        graph: RelationalGraph,
        changed_symbol: str,
        *,
        hops: int = 2,
        damping: float = 0.5,
        max_nodes: int = 32,
    ) -> dict[str, Any]:
        """Inject tension on ``changed_symbol``, propagate across ``hops``, and return impacted neighbors."""
        working = RelationalGraph()
        for nid, node in graph.nodes.items():
            working.upsert_node(
                nid,
                node["kind"],
                label=node.get("label", ""),
                energy=0.0,
                attrs=dict(node.get("attrs", {})),
            )
        for edge in graph.edges:
            working.add_edge(edge["src"], edge["dst"], edge["rel"], weight=float(edge.get("weight", 1.0)))

        # Resolve seed node(s) by exact ID, label, symbol name, file path, or suffix.
        seeds: list[str] = []
        if changed_symbol in working.nodes:
            seeds.append(changed_symbol)
        else:
            for nid, node in working.nodes.items():
                attrs = node.get("attrs", {})
                if (
                    node.get("label") == changed_symbol
                    or attrs.get("name") == changed_symbol
                    or attrs.get("path") == changed_symbol
                ):
                    seeds.append(nid)
            if not seeds:
                suffix_colon = f"::{changed_symbol}"
                suffix_dot = f".{changed_symbol}"
                for nid, node in working.nodes.items():
                    label = str(node.get("label", ""))
                    if nid.endswith(suffix_colon) or label.endswith(suffix_dot):
                        seeds.append(nid)
        seeds = sorted(set(seeds))

        for sid in seeds:
            working.nodes[sid]["energy"] = 1.0

        if seeds and hops > 0:
            working.propagate_tension(steps=int(hops), damping=damping)

        sub = working.high_tension_subgraph(max_nodes=max_nodes)
        context = working.format_context(max_nodes=max_nodes)
        total_nodes = len(graph.nodes)
        impacted_count = len(sub["nodes"])
        reduction_ratio = round(1.0 - (impacted_count / total_nodes), 4) if total_nodes > 0 else 0.0

        return {
            "changed_symbol": changed_symbol,
            "seed_nodes": seeds,
            "hops": int(hops),
            "nodes": sub["nodes"],
            "edges": sub["edges"],
            "context": context,
            "total_graph_nodes": total_nodes,
            "impacted_count": impacted_count,
            "reduction_ratio": reduction_ratio,
        }


query_impact_subgraph = CodebaseWorldIndexer.query_impact_subgraph

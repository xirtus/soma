# SPDX-License-Identifier: GPL-3.0-or-later
"""Domain-pluggable RealityVerifier registry and built-in deterministic adapters.

Provides pure-stdlib ground-truth verification across systems, 3D geometry,
and game-design domains without requiring external runtime dependencies when
running in CI:

- ``RustCargoVerifier`` (``"cargo"``, ``"rust_systems"``): isolated
  ``rustc --crate-type lib --emit=metadata`` checks plus ``.handbook`` ABI
  invariants (``#[repr(C)]``, balanced delimiters, forbidden patterns).
- ``BlenderBmeshVerifier`` (``"blender-bmesh"``, ``"blender_3d"``): Python AST
  screening (blocking ``subprocess``/``os.system``/``socket``), manifold and
  watertight topology audits, UV ``[0.0, 1.0]`` bounds, and ``max_polys``
  budget verification.
- ``GameLoopVerifier`` (``"game-tick"``, ``"game_design"``): deterministic
  headless ECS / game-loop invariant audit (``frame_time_ms < 16.6``, navmesh
  BFS reachability from ``spawn`` to ``goal`` with zero soft-locks, bounded
  economy ``sink_rate / faucet_rate`` ratio, and zero state-machine deadlocks).
"""
from __future__ import annotations

import ast
import json
import math
import re
import shutil
import subprocess
import tempfile
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

_REPR_C_RE = re.compile(r"#\[\s*repr\s*\(\s*C(?:\s*,[^\)]*)?\)\s*\]")
_RUST_TYPE_DECL_RE = re.compile(r"\b(?:struct|enum|union)\s+[A-Za-z_][A-Za-z0-9_]*")

_BLOCKED_BLENDER_MODULES = frozenset(
    {
        "subprocess",
        "socket",
        "ctypes",
        "pty",
        "http",
        "urllib",
        "multiprocessing",
        "importlib",
        "shutil",
        "ftplib",
        "telnetlib",
    }
)
_BLOCKED_OS_ATTRS = frozenset(
    {
        "system",
        "popen",
        "spawnl",
        "spawnle",
        "spawnlp",
        "spawnlpe",
        "spawnv",
        "spawnve",
        "spawnvp",
        "spawnvpe",
        "execl",
        "execle",
        "execlp",
        "execlpe",
        "execv",
        "execve",
        "execvp",
        "execvpe",
        "fork",
        "forkpty",
        "remove",
        "unlink",
        "rmdir",
    }
)
_BLOCKED_BUILTINS = frozenset({"eval", "exec", "compile", "__import__"})

_CLOSED_PRIMITIVE_POLYS: dict[str, int] = {
    "primitive_cube_add": 6,
    "create_cube": 6,
}
_OPEN_PRIMITIVE_NAMES = frozenset(
    {
        "primitive_plane_add",
        "primitive_grid_add",
        "create_grid",
    }
)


@dataclass(slots=True)
class VerifyResult:
    """Outcome emitted by a ``RealityVerifier`` execution."""

    passed: bool
    score: float
    error_trace: str = ""
    metrics: dict[str, Any] = field(default_factory=dict)
    verifier_name: str = ""
    duration_ms: float = 0.0

    def __post_init__(self) -> None:
        raw_score = float(self.score)
        if not math.isfinite(raw_score):
            raw_score = 0.0
        self.score = max(0.0, min(1.0, raw_score))
        raw_dur = float(self.duration_ms)
        self.duration_ms = max(0.0, raw_dur) if math.isfinite(raw_dur) else 0.0
        self.passed = bool(self.passed)


@runtime_checkable
class RealityVerifier(Protocol):
    """Protocol implemented by domain-pluggable reality verifiers."""

    name: str
    domain: str

    def verify(self, artifact: str, spec: dict[str, Any] | None = None) -> VerifyResult:
        """Verify ``artifact`` against optional domain ``spec``."""
        ...


def _elapsed_ms(start_ns: int) -> float:
    return round((time.perf_counter_ns() - start_ns) / 1_000_000.0, 4)


# ---------------------------------------------------------------------------
# Rust / Cargo Adapter
# ---------------------------------------------------------------------------


def _scan_rust_tokens(source: str) -> tuple[str, list[str]]:
    """Strip Rust comments/literals for structural checks and verify delimiters.

    Returns ``(code_without_comments_or_strings, delimiter_errors)``.
    """
    n = len(source)
    i = 0
    line = 1
    stack: list[tuple[str, int]] = []
    errors: list[str] = []
    code_chars: list[str] = []
    matching = {"(": ")", "{": "}", "[": "]"}
    closing = {")": "(", "}": "{", "]": "["}

    while i < n:
        ch = source[i]

        # Line comment
        if ch == "/" and i + 1 < n and source[i + 1] == "/":
            while i < n and source[i] != "\n":
                i += 1
            continue

        # Nested block comment
        if ch == "/" and i + 1 < n and source[i + 1] == "*":
            depth = 1
            start_line = line
            i += 2
            while i < n and depth > 0:
                if source[i] == "\n":
                    line += 1
                    code_chars.append("\n")
                elif source[i] == "/" and i + 1 < n and source[i + 1] == "*":
                    depth += 1
                    i += 1
                elif source[i] == "*" and i + 1 < n and source[i + 1] == "/":
                    depth -= 1
                    i += 1
                i += 1
            if depth > 0:
                errors.append(f"Unclosed block comment starting at line {start_line}")
            continue

        # Raw string literal: r"..." or r#"..."#
        if ch == "r" and i + 1 < n and source[i + 1] in ('"', "#"):
            j = i + 1
            hashes = 0
            while j < n and source[j] == "#":
                hashes += 1
                j += 1
            if j < n and source[j] == '"':
                start_line = line
                j += 1
                end_marker = '"' + ("#" * hashes)
                end_idx = source.find(end_marker, j)
                if end_idx == -1:
                    errors.append(f"Unterminated raw string literal at line {start_line}")
                    line += source[j:].count("\n")
                    break
                line += source[j:end_idx].count("\n")
                code_chars.append(" ")
                i = end_idx + len(end_marker)
                continue

        # Standard string literal
        if ch == '"':
            start_line = line
            i += 1
            closed = False
            while i < n:
                c = source[i]
                if c == "\\":
                    i += 2
                    continue
                if c == "\n":
                    line += 1
                if c == '"':
                    closed = True
                    i += 1
                    break
                i += 1
            if not closed:
                errors.append(f"Unterminated string literal at line {start_line}")
            code_chars.append(" ")
            continue

        # Char literal vs lifetime ('a / 'static)
        if ch == "'":
            if i + 1 < n and source[i + 1] == "\\":
                # Escaped char literal like '\n', '\'', '\x7f', '\u{1234}'
                j = i + 2
                while j < n and source[j] not in ("'", "\n"):
                    j += 1
                if j < n and source[j] == "'":
                    i = j + 1
                    code_chars.append(" ")
                    continue
            elif i + 2 < n and source[i + 1] != "'" and source[i + 2] == "'":
                i += 3
                code_chars.append(" ")
                continue

        if ch == "\n":
            line += 1
        elif ch in matching:
            stack.append((ch, line))
        elif ch in closing:
            if not stack:
                errors.append(f"Unexpected closing '{ch}' at line {line}")
            else:
                opener, open_line = stack.pop()
                if opener != closing[ch]:
                    errors.append(
                        f"Mismatched delimiter '{ch}' at line {line} "
                        f"(expected '{matching[opener]}' for '{opener}' from line {open_line})"
                    )

        code_chars.append(ch)
        i += 1

    while stack:
        opener, open_line = stack.pop()
        errors.append(f"Unclosed delimiter '{opener}' opened at line {open_line}")

    return "".join(code_chars), errors


class RustCargoVerifier:
    """Verifies Rust code via isolated ``rustc`` metadata compilation and ABI checks."""

    name: str = "cargo"
    domain: str = "rust_systems"

    def __init__(
        self,
        *,
        use_compiler: bool = True,
        rustc_path: str | None = None,
        timeout_sec: float = 15.0,
    ) -> None:
        self.use_compiler = bool(use_compiler)
        self.rustc_path = rustc_path
        self.timeout_sec = float(timeout_sec)

    def verify(self, artifact: str, spec: dict[str, Any] | None = None) -> VerifyResult:
        start_ns = time.perf_counter_ns()
        spec = dict(spec or {})
        handbook = spec.get("handbook") if isinstance(spec.get("handbook"), dict) else {}

        if not isinstance(artifact, str) or not artifact.strip():
            return VerifyResult(
                passed=False,
                score=0.0,
                error_trace="Rust artifact is empty or not a string.",
                metrics={"line_count": 0, "compiler_invoked": False},
                verifier_name=self.name,
                duration_ms=_elapsed_ms(start_ns),
            )

        errors: list[str] = []
        checks_passed = 0
        total_checks = 0

        # 1. Balanced delimiters and literal sanity
        stripped_code, delim_errors = _scan_rust_tokens(artifact)
        total_checks += 1
        braces_balanced = len(delim_errors) == 0
        if braces_balanced:
            checks_passed += 1
        else:
            errors.extend(delim_errors)

        # 2. .handbook ABI invariants: #[repr(C)]
        has_type_decl = bool(_RUST_TYPE_DECL_RE.search(stripped_code))
        explicit_repr_c = spec.get("require_repr_c", handbook.get("require_repr_c"))
        if explicit_repr_c is None:
            abi_mode = str(spec.get("abi", handbook.get("abi", ""))).strip().lower()
            if abi_mode in ("c", "repr(c)", "sysv", "ffi"):
                repr_c_required = True
            else:
                repr_c_required = has_type_decl
        else:
            repr_c_required = bool(explicit_repr_c)

        has_repr_c = bool(_REPR_C_RE.search(stripped_code))
        if repr_c_required:
            total_checks += 1
            if has_repr_c:
                checks_passed += 1
            else:
                errors.append(
                    "ABI invariant violation: missing #[repr(C)] attribute on Rust type declaration."
                )

        # 3. Forbidden / required pattern checks from spec / .handbook
        forbidden_patterns = list(spec.get("forbidden_patterns", [])) + list(
            handbook.get("forbidden_patterns", [])
        )
        forbidden_hits: list[str] = []
        if forbidden_patterns:
            total_checks += 1
            for pat in forbidden_patterns:
                pat_str = str(pat)
                if pat_str and pat_str in stripped_code:
                    forbidden_hits.append(pat_str)
            if not forbidden_hits:
                checks_passed += 1
            else:
                errors.append(
                    f"Forbidden pattern(s) detected in Rust artifact: {', '.join(forbidden_hits)}"
                )

        required_patterns = list(spec.get("required_patterns", [])) + list(
            handbook.get("required_patterns", [])
        )
        missing_required: list[str] = []
        if required_patterns:
            total_checks += 1
            for pat in required_patterns:
                pat_str = str(pat)
                if pat_str and pat_str not in stripped_code:
                    missing_required.append(pat_str)
            if not missing_required:
                checks_passed += 1
            else:
                errors.append(
                    f"Required pattern(s) missing from Rust artifact: {', '.join(missing_required)}"
                )

        # 4. Isolated rustc metadata compilation
        use_compiler = bool(spec.get("use_compiler", self.use_compiler))
        require_compiler = bool(spec.get("require_compiler", False))
        edition = str(spec.get("edition", "2021"))
        timeout_sec = float(spec.get("timeout_sec", self.timeout_sec))
        rustc_bin = self.rustc_path or shutil.which("rustc")

        compiler_invoked = False
        compiler_passed: bool | None = None
        compiler_returncode: int | None = None

        if use_compiler and rustc_bin:
            total_checks += 1
            compiler_invoked = True
            with tempfile.TemporaryDirectory(prefix="soma_cargo_verify_") as tmpdir:
                tmp_path = Path(tmpdir)
                src_path = tmp_path / "lib.rs"
                meta_path = tmp_path / "libverify.rmeta"
                src_path.write_text(artifact, encoding="utf-8")
                cmd = [
                    rustc_bin,
                    "--crate-type",
                    "lib",
                    "--emit=metadata",
                    "--edition",
                    edition,
                    str(src_path),
                    "-o",
                    str(meta_path),
                ]
                try:
                    proc = subprocess.run(
                        cmd,
                        cwd=tmpdir,
                        capture_output=True,
                        text=True,
                        timeout=timeout_sec,
                    )
                    compiler_returncode = proc.returncode
                    if proc.returncode == 0:
                        compiler_passed = True
                        checks_passed += 1
                    else:
                        compiler_passed = False
                        stderr = (proc.stderr or proc.stdout or "").strip()
                        errors.append(f"rustc exited with code {proc.returncode}:\n{stderr}")
                except subprocess.TimeoutExpired:
                    compiler_passed = False
                    errors.append(f"rustc timed out after {timeout_sec:.1f}s")
                except OSError as exc:
                    compiler_passed = False
                    errors.append(f"Failed to invoke rustc: {exc}")
        elif use_compiler and require_compiler and not rustc_bin:
            total_checks += 1
            compiler_passed = False
            errors.append("rustc compiler required by spec but not found on PATH.")

        passed = len(errors) == 0
        score = (checks_passed / total_checks) if total_checks > 0 else (1.0 if passed else 0.0)
        if not passed and score >= 1.0:
            score = 0.0

        return VerifyResult(
            passed=passed,
            score=score,
            error_trace="\n".join(errors),
            metrics={
                "crate_type": "lib",
                "edition": edition,
                "line_count": len(artifact.splitlines()),
                "braces_balanced": braces_balanced,
                "has_type_decl": has_type_decl,
                "repr_c_required": repr_c_required,
                "has_repr_c": has_repr_c,
                "forbidden_hits": forbidden_hits,
                "missing_required": missing_required,
                "rustc_available": bool(rustc_bin),
                "compiler_invoked": compiler_invoked,
                "compiler_passed": compiler_passed,
                "compiler_returncode": compiler_returncode,
            },
            verifier_name=self.name,
            duration_ms=_elapsed_ms(start_ns),
        )


# ---------------------------------------------------------------------------
# Blender / BMesh Adapter
# ---------------------------------------------------------------------------


def _eval_numeric_node(node: ast.AST) -> float | None:
    """Evaluate simple numeric AST expressions (int/float/unary +/-)."""
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        val = float(node.value)
        return val if math.isfinite(val) else None
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        inner = _eval_numeric_node(node.operand)
        if inner is None:
            return None
        return -inner if isinstance(node.op, ast.USub) else inner
    return None


def _eval_literal_data(node: ast.AST) -> Any:
    """Extract constant Python lists/tuples/numbers from AST nodes."""
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        return _eval_numeric_node(node)
    if isinstance(node, (ast.List, ast.Tuple)):
        items = []
        for elt in node.elts:
            val = _eval_literal_data(elt)
            if val is _UNRESOLVED:
                return _UNRESOLVED
            items.append(val)
        return tuple(items) if isinstance(node, ast.Tuple) else items
    return _UNRESOLVED


_UNRESOLVED = object()


def _extract_uv_pairs(node: ast.AST) -> list[tuple[float, float]]:
    """Extract literal (u, v) coordinate pairs from an AST expression."""
    pairs: list[tuple[float, float]] = []
    # Vector((u, v)) or mathutils.Vector((u, v))
    if isinstance(node, ast.Call):
        fn_name = _dotted_name(node.func)
        if fn_name.endswith("Vector") and len(node.args) == 1:
            return _extract_uv_pairs(node.args[0])
        return pairs

    if isinstance(node, (ast.Tuple, ast.List)):
        if len(node.elts) == 2:
            u = _eval_numeric_node(node.elts[0])
            v = _eval_numeric_node(node.elts[1])
            if u is not None and v is not None:
                return [(u, v)]
        for elt in node.elts:
            pairs.extend(_extract_uv_pairs(elt))
    return pairs


def _dotted_name(node: ast.AST) -> str:
    parts: list[str] = []
    cur = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
        return ".".join(reversed(parts))
    return ""


def _audit_face_topology(faces: list[Any], num_verts: int | None = None) -> dict[str, int]:
    """Audit face list for manifold edges, boundary edges, and degenerate faces."""
    edge_counts: dict[tuple[int, int], int] = {}
    degenerate_faces = 0
    invalid_indices = 0

    for face in faces:
        if not isinstance(face, (list, tuple)) or len(face) < 3:
            degenerate_faces += 1
            continue
        try:
            indices = [int(idx) for idx in face]
        except (TypeError, ValueError):
            degenerate_faces += 1
            continue

        if len(set(indices)) < 3:
            degenerate_faces += 1
            continue
        if num_verts is not None and any(idx < 0 or idx >= num_verts for idx in indices):
            invalid_indices += 1
            continue

        k = len(indices)
        for idx in range(k):
            a = indices[idx]
            b = indices[(idx + 1) % k]
            edge = (a, b) if a < b else (b, a)
            edge_counts[edge] = edge_counts.get(edge, 0) + 1

    non_manifold_edges = sum(1 for count in edge_counts.values() if count > 2)
    boundary_edges = sum(1 for count in edge_counts.values() if count == 1)
    return {
        "face_count": len(faces),
        "edge_count": len(edge_counts),
        "non_manifold_edges": non_manifold_edges,
        "boundary_edges": boundary_edges,
        "degenerate_faces": degenerate_faces,
        "invalid_indices": invalid_indices,
    }


def _kwarg_int(call: ast.Call, key: str, default: int) -> int:
    for kw in call.keywords:
        if kw.arg == key:
            val = _eval_numeric_node(kw.value)
            if val is not None:
                return max(0, int(val))
    return default


def _estimate_call_polys(call_name: str, call: ast.Call) -> tuple[int, bool]:
    """Return ``(estimated_polys, is_open_surface)`` for known bpy/bmesh primitives."""
    leaf = call_name.rsplit(".", 1)[-1]
    if leaf in _CLOSED_PRIMITIVE_POLYS:
        return _CLOSED_PRIMITIVE_POLYS[leaf], False
    if leaf in _OPEN_PRIMITIVE_NAMES:
        if leaf == "create_grid":
            x_seg = _kwarg_int(call, "x_segments", 1)
            y_seg = _kwarg_int(call, "y_segments", 1)
            return max(1, x_seg * y_seg), True
        return 1, True
    if leaf in ("primitive_uv_sphere_add", "create_uvsphere"):
        segs = _kwarg_int(call, "segments" if "primitive" in leaf else "u_segments", 32)
        rings = _kwarg_int(call, "ring_count" if "primitive" in leaf else "v_segments", 16)
        return max(1, segs * rings), False
    if leaf in ("primitive_ico_sphere_add", "create_icosphere"):
        subdiv = _kwarg_int(call, "subdivisions", 2)
        subdiv = min(subdiv, 8)
        return 20 * (4 ** max(0, subdiv - 1)), False
    if leaf in ("primitive_cylinder_add", "primitive_cone_add", "create_cone"):
        verts = _kwarg_int(call, "vertices" if "primitive" in leaf else "segments", 32)
        return max(3, verts + (2 if "cylinder" in leaf or leaf == "create_cone" else 1)), False
    if leaf == "primitive_torus_add":
        maj = _kwarg_int(call, "major_segments", 48)
        min_s = _kwarg_int(call, "minor_segments", 12)
        return max(1, maj * min_s), False
    if leaf == "primitive_circle_add":
        for kw in call.keywords:
            if kw.arg == "fill_type" and isinstance(kw.value, ast.Constant) and kw.value.value == "NOTHING":
                return 0, True
        return 1, True
    return 0, False


class BlenderBmeshVerifier:
    """AST-screens ``bpy``/``bmesh`` scripts and audits mesh/UV/budget invariants."""

    name: str = "blender-bmesh"
    domain: str = "blender_3d"

    def __init__(
        self,
        *,
        default_max_polys: int = 50_000,
        require_watertight: bool = True,
    ) -> None:
        self.default_max_polys = int(default_max_polys)
        self.require_watertight = bool(require_watertight)

    def verify(self, artifact: str, spec: dict[str, Any] | None = None) -> VerifyResult:
        start_ns = time.perf_counter_ns()
        spec = dict(spec or {})

        if not isinstance(artifact, str) or not artifact.strip():
            return VerifyResult(
                passed=False,
                score=0.0,
                error_trace="Blender script artifact is empty or not a string.",
                metrics={"ast_valid": False},
                verifier_name=self.name,
                duration_ms=_elapsed_ms(start_ns),
            )

        try:
            tree = ast.parse(artifact)
        except SyntaxError as exc:
            return VerifyResult(
                passed=False,
                score=0.0,
                error_trace=f"Python SyntaxError at line {exc.lineno}, col {exc.offset}: {exc.msg}",
                metrics={"ast_valid": False},
                verifier_name=self.name,
                duration_ms=_elapsed_ms(start_ns),
            )

        errors: list[str] = []
        checks_passed = 0
        total_checks = 0

        # 1. Execution boundary AST screen
        blocked_modules = set(_BLOCKED_BLENDER_MODULES)
        blocked_modules.update(str(m) for m in spec.get("blocked_modules", []))
        screen_violations: list[str] = []
        uses_bpy = False
        uses_bmesh = False

        # Collect simple top-level literal bindings (for from_pydata static tracing)
        env_literals: dict[str, Any] = {}
        for stmt in tree.body:
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                val = _eval_literal_data(stmt.value)
                if val is not _UNRESOLVED:
                    env_literals[stmt.targets[0].id] = val

        ast_polys = 0
        subsurf_factor = 1
        ast_non_manifold = 0
        ast_boundary_edges = 0
        ast_degenerate_faces = 0
        ast_invalid_indices = 0
        has_open_primitive = False
        has_closing_op = False
        has_uv_unwrap = False
        ast_uv_pairs: list[tuple[float, float]] = []
        ast_out_of_bounds_uvs: list[tuple[int, float, float]] = []

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root_mod = alias.name.split(".")[0]
                    if root_mod == "bpy":
                        uses_bpy = True
                    elif root_mod == "bmesh":
                        uses_bmesh = True
                    if root_mod in blocked_modules:
                        screen_violations.append(
                            f"Blocked import '{alias.name}' at line {node.lineno}"
                        )
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                root_mod = mod.split(".")[0]
                if root_mod == "bpy":
                    uses_bpy = True
                elif root_mod == "bmesh":
                    uses_bmesh = True
                if root_mod in blocked_modules:
                    screen_violations.append(
                        f"Blocked import from '{mod}' at line {node.lineno}"
                    )
                if root_mod == "os":
                    for alias in node.names:
                        if alias.name in _BLOCKED_OS_ATTRS or alias.name == "*":
                            screen_violations.append(
                                f"Blocked import 'os.{alias.name}' at line {node.lineno}"
                            )
            elif isinstance(node, ast.Attribute):
                dotted = _dotted_name(node)
                if dotted.startswith("os.") and node.attr in _BLOCKED_OS_ATTRS:
                    screen_violations.append(
                        f"Blocked OS call '{dotted}' at line {node.lineno}"
                    )
            elif isinstance(node, ast.Assign):
                for tgt in node.targets:
                    tname = _dotted_name(tgt)
                    is_uv_target = (
                        (isinstance(tgt, ast.Attribute) and tgt.attr == "uv")
                        or (isinstance(tgt, ast.Name) and tgt.id in ("uvs", "uv_coords", "uv_points"))
                        or tname.endswith(".uv")
                    )
                    if is_uv_target:
                        pairs = _extract_uv_pairs(node.value)
                        ast_uv_pairs.extend(pairs)
                        for u, v in pairs:
                            if u < 0.0 or u > 1.0 or v < 0.0 or v > 1.0:
                                ast_out_of_bounds_uvs.append((node.lineno, u, v))
            elif isinstance(node, ast.Call):
                cname = _dotted_name(node.func)
                if isinstance(node.func, ast.Name) and node.func.id in _BLOCKED_BUILTINS:
                    screen_violations.append(
                        f"Blocked builtin '{node.func.id}()' at line {node.lineno}"
                    )
                elif cname.startswith("os.") and cname.split(".")[1] in _BLOCKED_OS_ATTRS:
                    screen_violations.append(
                        f"Blocked call '{cname}()' at line {node.lineno}"
                    )
                elif cname.split(".")[0] in blocked_modules:
                    screen_violations.append(
                        f"Blocked call '{cname}()' at line {node.lineno}"
                    )

                leaf = cname.rsplit(".", 1)[-1]
                if leaf in ("solidify", "extrude", "extrude_region_move", "holes_fill", "bridge_edge_loops"):
                    has_closing_op = True
                if leaf in ("unwrap", "smart_project", "cube_project", "cylinder_project", "sphere_project"):
                    has_uv_unwrap = True

                # Subsurf modifier estimation
                if leaf == "new" and "modifiers" in cname and len(node.args) >= 2:
                    if isinstance(node.args[1], ast.Constant) and node.args[1].value == "SUBSURF":
                        subsurf_factor *= 4

                # Primitive poly count estimation
                poly_est, is_open = _estimate_call_polys(cname, node)
                if poly_est > 0:
                    ast_polys += poly_est
                    if is_open:
                        has_open_primitive = True

                # Static topology audit for from_pydata(verts, edges, faces)
                if leaf == "from_pydata" and len(node.args) >= 3:
                    verts_arg = node.args[0]
                    faces_arg = node.args[2]
                    verts_val = (
                        env_literals.get(verts_arg.id, _UNRESOLVED)
                        if isinstance(verts_arg, ast.Name)
                        else _eval_literal_data(verts_arg)
                    )
                    faces_val = (
                        env_literals.get(faces_arg.id, _UNRESOLVED)
                        if isinstance(faces_arg, ast.Name)
                        else _eval_literal_data(faces_arg)
                    )
                    if isinstance(faces_val, (list, tuple)):
                        num_verts = len(verts_val) if isinstance(verts_val, (list, tuple)) else None
                        topo = _audit_face_topology(list(faces_val), num_verts=num_verts)
                        ast_polys += topo["face_count"]
                        ast_non_manifold += topo["non_manifold_edges"]
                        ast_boundary_edges += topo["boundary_edges"]
                        ast_degenerate_faces += topo["degenerate_faces"]
                        ast_invalid_indices += topo["invalid_indices"]

        if has_open_primitive and not has_closing_op:
            ast_boundary_edges = max(ast_boundary_edges, 4)

        ast_polys *= subsurf_factor

        total_checks += 1
        if not screen_violations:
            checks_passed += 1
        else:
            errors.extend(screen_violations)

        # Optional check requiring bpy/bmesh usage
        require_blender_imports = bool(spec.get("require_blender_imports", False))
        if require_blender_imports:
            total_checks += 1
            if uses_bpy or uses_bmesh:
                checks_passed += 1
            else:
                errors.append("Script does not import 'bpy' or 'bmesh'.")

        # Merge optional scene_metrics from spec with deterministic AST metrics
        scene_metrics = spec.get("scene_metrics") if isinstance(spec.get("scene_metrics"), dict) else {}
        max_polys = int(spec.get("max_polys", self.default_max_polys))
        require_watertight = bool(spec.get("require_watertight", self.require_watertight))

        poly_count = int(
            scene_metrics.get(
                "poly_count",
                scene_metrics.get("polys", scene_metrics.get("face_count", ast_polys)),
            )
        )
        non_manifold_edges = int(scene_metrics.get("non_manifold_edges", ast_non_manifold))
        non_manifold_verts = int(
            scene_metrics.get("non_manifold_verts", scene_metrics.get("non_manifold_vertices", 0))
        )
        boundary_edges = int(
            scene_metrics.get("boundary_edges", scene_metrics.get("open_edges", ast_boundary_edges))
        )
        degenerate_faces = int(scene_metrics.get("degenerate_faces", ast_degenerate_faces))

        # 2. Poly budget audit
        total_checks += 1
        if poly_count <= max_polys:
            checks_passed += 1
        else:
            errors.append(f"Poly count {poly_count} exceeds max_polys budget {max_polys}.")

        # 3. Manifold / watertight geometry audit
        total_checks += 1
        manifold_ok = True
        if scene_metrics.get("is_manifold") is False:
            manifold_ok = False
            errors.append("Geometry reported is_manifold=False.")
        if non_manifold_edges > 0 or non_manifold_verts > 0:
            manifold_ok = False
            errors.append(
                f"Non-manifold geometry detected: non_manifold_edges={non_manifold_edges}, "
                f"non_manifold_verts={non_manifold_verts}."
            )
        if require_watertight:
            if scene_metrics.get("is_watertight") is False:
                manifold_ok = False
                errors.append("Geometry reported is_watertight=False.")
            if boundary_edges > 0:
                manifold_ok = False
                errors.append(f"Non-watertight mesh: boundary_edges={boundary_edges}.")
        if degenerate_faces > 0 or ast_invalid_indices > 0:
            manifold_ok = False
            errors.append(
                f"Invalid mesh topology: degenerate_faces={degenerate_faces}, "
                f"invalid_indices={ast_invalid_indices}."
            )
        if manifold_ok:
            checks_passed += 1

        # 4. UV [0.0, 1.0] bounds audit
        total_checks += 1
        uv_ok = True
        if ast_out_of_bounds_uvs:
            uv_ok = False
            for ln, u, v in ast_out_of_bounds_uvs:
                errors.append(
                    f"UV coordinate ({u}, {v}) at line {ln} out of [0.0, 1.0] bounds."
                )

        if int(scene_metrics.get("out_of_bounds_uv_count", 0)) > 0:
            uv_ok = False
            errors.append(
                f"scene_metrics reported out_of_bounds_uv_count={scene_metrics['out_of_bounds_uv_count']}."
            )

        uv_min = scene_metrics.get("uv_min")
        uv_max = scene_metrics.get("uv_max")
        if uv_min is not None:
            vals = uv_min if isinstance(uv_min, (list, tuple)) else [uv_min]
            if any(float(x) < 0.0 for x in vals):
                uv_ok = False
                errors.append(f"scene_metrics uv_min={uv_min} violates >= 0.0 bound.")
        if uv_max is not None:
            vals = uv_max if isinstance(uv_max, (list, tuple)) else [uv_max]
            if any(float(x) > 1.0 for x in vals):
                uv_ok = False
                errors.append(f"scene_metrics uv_max={uv_max} violates <= 1.0 bound.")

        uv_bounds = scene_metrics.get("uv_bounds")
        if isinstance(uv_bounds, (list, tuple)) and len(uv_bounds) == 4:
            u_min, v_min, u_max, v_max = (float(x) for x in uv_bounds)
            if u_min < 0.0 or v_min < 0.0 or u_max > 1.0 or v_max > 1.0:
                uv_ok = False
                errors.append(f"scene_metrics uv_bounds={uv_bounds} violates [0.0, 1.0].")
        elif isinstance(uv_bounds, dict):
            for k in ("u_min", "v_min"):
                if k in uv_bounds and float(uv_bounds[k]) < 0.0:
                    uv_ok = False
                    errors.append(f"scene_metrics uv_bounds.{k}={uv_bounds[k]} < 0.0.")
            for k in ("u_max", "v_max"):
                if k in uv_bounds and float(uv_bounds[k]) > 1.0:
                    uv_ok = False
                    errors.append(f"scene_metrics uv_bounds.{k}={uv_bounds[k]} > 1.0.")

        if isinstance(scene_metrics.get("uv_coords"), list):
            for idx, pair in enumerate(scene_metrics["uv_coords"]):
                if isinstance(pair, (list, tuple)) and len(pair) >= 2:
                    u, v = float(pair[0]), float(pair[1])
                    if u < 0.0 or u > 1.0 or v < 0.0 or v > 1.0:
                        uv_ok = False
                        errors.append(
                            f"scene_metrics uv_coords[{idx}]=({u}, {v}) out of [0.0, 1.0]."
                        )

        if bool(spec.get("require_uvs", False)):
            has_any_uv = bool(ast_uv_pairs) or has_uv_unwrap or any(
                k in scene_metrics for k in ("uv_min", "uv_max", "uv_bounds", "uv_coords")
            )
            if not has_any_uv:
                uv_ok = False
                errors.append("UV coordinates or unwrap required by spec but none found.")

        if uv_ok:
            checks_passed += 1

        passed = len(errors) == 0
        score = (checks_passed / total_checks) if total_checks > 0 else 0.0
        if not passed and score >= 1.0:
            score = 0.0

        return VerifyResult(
            passed=passed,
            score=score,
            error_trace="\n".join(errors),
            metrics={
                "ast_valid": True,
                "uses_bpy": uses_bpy,
                "uses_bmesh": uses_bmesh,
                "screen_violations": len(screen_violations),
                "poly_count": poly_count,
                "max_polys": max_polys,
                "non_manifold_edges": non_manifold_edges,
                "non_manifold_verts": non_manifold_verts,
                "boundary_edges": boundary_edges,
                "degenerate_faces": degenerate_faces,
                "ast_uv_pair_count": len(ast_uv_pairs),
                "has_uv_unwrap": has_uv_unwrap,
                "uv_bounds_ok": uv_ok,
            },
            verifier_name=self.name,
            duration_ms=_elapsed_ms(start_ns),
        )


# ---------------------------------------------------------------------------
# Game Loop / ECS Adapter
# ---------------------------------------------------------------------------


def _bfs_reachable(adj: dict[str, list[str]], start: str) -> tuple[set[str], dict[str, int]]:
    """Deterministic BFS returning ``(visited, distances)`` from ``start``."""
    visited: set[str] = {start}
    dist: dict[str, int] = {start: 0}
    queue: deque[str] = deque([start])
    while queue:
        cur = queue.popleft()
        for nxt in adj.get(cur, ()):
            if nxt not in visited:
                visited.add(nxt)
                dist[nxt] = dist[cur] + 1
                queue.append(nxt)
    return visited, dist


def _build_graph(
    nodes_raw: Any,
    edges_raw: Any,
    *,
    default_directed_for_list: bool = False,
    explicit_directed: bool | None = None,
) -> tuple[set[str], dict[str, list[str]], dict[str, list[str]]]:
    """Normalize dict-adjacency or edge-list graphs into forward & reverse maps."""
    nodes: set[str] = {str(n) for n in nodes_raw} if isinstance(nodes_raw, (list, tuple, set)) else set()
    fwd: dict[str, list[str]] = {n: [] for n in nodes}
    rev: dict[str, list[str]] = {n: [] for n in nodes}

    def add_edge(u: str, v: str) -> None:
        nodes.add(u)
        nodes.add(v)
        fwd.setdefault(u, []).append(v)
        fwd.setdefault(v, [])
        rev.setdefault(v, []).append(u)
        rev.setdefault(u, [])

    if isinstance(edges_raw, dict):
        directed = True if explicit_directed is None else bool(explicit_directed)
        for src, targets in edges_raw.items():
            u = str(src)
            nodes.add(u)
            fwd.setdefault(u, [])
            rev.setdefault(u, [])
            if isinstance(targets, (list, tuple, set)):
                for dst in targets:
                    v = str(dst)
                    add_edge(u, v)
                    if not directed and u != v:
                        add_edge(v, u)
    elif isinstance(edges_raw, (list, tuple)):
        directed = default_directed_for_list if explicit_directed is None else bool(explicit_directed)
        for edge in edges_raw:
            if isinstance(edge, (list, tuple)) and len(edge) >= 2:
                u, v = str(edge[0]), str(edge[1])
                add_edge(u, v)
                if not directed and u != v:
                    add_edge(v, u)

    return nodes, fwd, rev


class GameLoopVerifier:
    """Runs deterministic headless ECS/game-loop, navmesh, economy, and FSM audits."""

    name: str = "game-tick"
    domain: str = "game_design"

    def __init__(
        self,
        *,
        max_frame_time_ms: float = 16.6,
        min_economy_ratio: float = 0.5,
        max_economy_ratio: float = 1.5,
    ) -> None:
        self.max_frame_time_ms = float(max_frame_time_ms)
        self.min_economy_ratio = float(min_economy_ratio)
        self.max_economy_ratio = float(max_economy_ratio)

    def verify(
        self,
        artifact: str | dict[str, Any],
        spec: dict[str, Any] | None = None,
    ) -> VerifyResult:
        start_ns = time.perf_counter_ns()
        spec = dict(spec or {})

        if isinstance(artifact, str):
            if not artifact.strip():
                return VerifyResult(
                    passed=False,
                    score=0.0,
                    error_trace="Game spec artifact is empty.",
                    metrics={},
                    verifier_name=self.name,
                    duration_ms=_elapsed_ms(start_ns),
                )
            try:
                game = json.loads(artifact)
            except json.JSONDecodeError as exc:
                return VerifyResult(
                    passed=False,
                    score=0.0,
                    error_trace=f"Invalid game spec JSON: {exc}",
                    metrics={},
                    verifier_name=self.name,
                    duration_ms=_elapsed_ms(start_ns),
                )
        elif isinstance(artifact, dict):
            game = dict(artifact)
        else:
            return VerifyResult(
                passed=False,
                score=0.0,
                error_trace=f"Expected JSON string or dict game spec, got {type(artifact).__name__}.",
                metrics={},
                verifier_name=self.name,
                duration_ms=_elapsed_ms(start_ns),
            )

        if not isinstance(game, dict) or not game:
            return VerifyResult(
                passed=False,
                score=0.0,
                error_trace="Game spec must be a non-empty JSON object or dict.",
                metrics={},
                verifier_name=self.name,
                duration_ms=_elapsed_ms(start_ns),
            )

        errors: list[str] = []
        checks_passed = 0
        total_checks = 0

        max_frame_ms = float(spec.get("max_frame_time_ms", self.max_frame_time_ms))
        min_eco_ratio = float(spec.get("min_economy_ratio", self.min_economy_ratio))
        max_eco_ratio = float(spec.get("max_economy_ratio", self.max_economy_ratio))

        # 1. Deterministic ECS / Frame-Time Audit (< 16.6 ms)
        has_frame_section = any(
            k in game for k in ("frame_time_ms", "frame_times_ms", "systems", "ecs")
        )
        observed_peak_ms: float | None = None
        simulated_ticks = 0
        if has_frame_section or bool(spec.get("require_frame_time", False)):
            total_checks += 1
            ecs_cfg = game.get("ecs") if isinstance(game.get("ecs"), dict) else {}
            systems = game.get("systems", ecs_cfg.get("systems"))
            frame_candidates: list[float] = []

            if "frame_time_ms" in game and game["frame_time_ms"] is not None:
                frame_candidates.append(float(game["frame_time_ms"]))
            if isinstance(game.get("frame_times_ms"), list) and game["frame_times_ms"]:
                frame_candidates.extend(float(v) for v in game["frame_times_ms"])

            if isinstance(systems, list) and systems:
                ticks = int(game.get("ticks", ecs_cfg.get("ticks", 60)))
                entity_count = int(
                    game.get(
                        "entity_count",
                        ecs_cfg.get(
                            "entity_count",
                            len(game.get("entities", ecs_cfg.get("entities", []))),
                        ),
                    )
                )
                spawn_per_tick = int(ecs_cfg.get("spawn_per_tick", 0))
                despawn_per_tick = int(ecs_cfg.get("despawn_per_tick", 0))
                active_entities = max(0, entity_count)
                for _tick in range(max(1, ticks)):
                    simulated_ticks += 1
                    tick_ms = 0.0
                    for sys_item in systems:
                        if isinstance(sys_item, dict):
                            base_ms = float(sys_item.get("base_ms", sys_item.get("cost_ms", 0.0)))
                            per_ent = float(sys_item.get("cost_ms_per_entity", 0.0))
                            tick_ms += base_ms + per_ent * active_entities
                    frame_candidates.append(tick_ms)
                    active_entities = max(0, active_entities + spawn_per_tick - despawn_per_tick)

            if not frame_candidates:
                errors.append("Frame-time section present/required but no frame_time_ms or systems provided.")
            elif any(not math.isfinite(v) or v < 0.0 for v in frame_candidates):
                errors.append("Frame-time values must be finite and non-negative.")
            else:
                observed_peak_ms = max(frame_candidates)
                if observed_peak_ms < max_frame_ms:
                    checks_passed += 1
                else:
                    errors.append(
                        f"Frame-time spike: peak {observed_peak_ms:.3f} ms >= {max_frame_ms:.3f} ms budget."
                    )

        # 2. Navmesh BFS Reachability & Zero Soft-Locks
        navmesh = game.get("navmesh") if isinstance(game.get("navmesh"), dict) else None
        if navmesh is None and any(k in game for k in ("spawn", "goal", "edges")):
            navmesh = {
                "nodes": game.get("nodes", []),
                "edges": game.get("edges", {}),
                "spawn": game.get("spawn"),
                "goal": game.get("goal"),
                "directed": game.get("directed"),
            }

        nav_reachable = None
        shortest_path_len: int | None = None
        soft_lock_nodes: list[str] = []
        if navmesh is not None or bool(spec.get("require_navmesh", False)):
            total_checks += 1
            if not isinstance(navmesh, dict):
                errors.append("Navmesh required by spec but missing.")
            else:
                spawn = navmesh.get("spawn")
                goal = navmesh.get("goal")
                if spawn is None or goal is None:
                    errors.append("Navmesh missing required 'spawn' or 'goal' node.")
                else:
                    spawn_s = str(spawn)
                    goal_s = str(goal)
                    explicit_dir = navmesh.get("directed")
                    nodes, fwd, rev = _build_graph(
                        navmesh.get("nodes", []),
                        navmesh.get("edges", {}),
                        default_directed_for_list=False,
                        explicit_directed=explicit_dir if isinstance(explicit_dir, bool) else None,
                    )
                    if spawn_s not in nodes or goal_s not in nodes:
                        errors.append(
                            f"Navmesh spawn={spawn_s!r} or goal={goal_s!r} not present in graph nodes."
                        )
                    else:
                        from_spawn, dist = _bfs_reachable(fwd, spawn_s)
                        nav_reachable = goal_s in from_spawn
                        if not nav_reachable:
                            errors.append(
                                f"Navmesh soft-lock: goal {goal_s!r} is unreachable from spawn {spawn_s!r}."
                            )
                        else:
                            shortest_path_len = dist[goal_s]
                            can_reach_goal, _ = _bfs_reachable(rev, goal_s)
                            soft_lock_nodes = sorted(from_spawn - can_reach_goal)
                            if soft_lock_nodes:
                                errors.append(
                                    "Navmesh soft-lock detected: reachable node(s) cannot reach "
                                    f"goal {goal_s!r}: {soft_lock_nodes}"
                                )
                            else:
                                checks_passed += 1

        # 3. Economy sink_rate / faucet_rate Bounded Ratio
        economy = game.get("economy") if isinstance(game.get("economy"), dict) else None
        if economy is None and ("sink_rate" in game or "faucet_rate" in game):
            economy = {
                "sink_rate": game.get("sink_rate"),
                "faucet_rate": game.get("faucet_rate"),
            }

        eco_ratio: float | None = None
        if economy is not None or bool(spec.get("require_economy", False)):
            total_checks += 1
            if not isinstance(economy, dict) or "sink_rate" not in economy or "faucet_rate" not in economy:
                errors.append("Economy section missing 'sink_rate' or 'faucet_rate'.")
            else:
                sink_rate = float(economy["sink_rate"])
                faucet_rate = float(economy["faucet_rate"])
                local_min = float(economy.get("min_ratio", min_eco_ratio))
                local_max = float(economy.get("max_ratio", max_eco_ratio))
                if not math.isfinite(sink_rate) or not math.isfinite(faucet_rate):
                    errors.append("Economy rates must be finite numbers.")
                elif sink_rate < 0.0 or faucet_rate <= 0.0:
                    errors.append(
                        f"Invalid economy rates: sink_rate={sink_rate}, faucet_rate={faucet_rate} "
                        "(faucet_rate must be > 0 and sink_rate >= 0)."
                    )
                else:
                    eco_ratio = sink_rate / faucet_rate
                    if local_min <= eco_ratio <= local_max:
                        checks_passed += 1
                    else:
                        errors.append(
                            f"Unbounded economy ratio sink_rate/faucet_rate={eco_ratio:.4f} "
                            f"outside [{local_min:.3f}, {local_max:.3f}]."
                        )

        # 4. State-Machine Deadlock Audit
        fsm = game.get("state_machine") if isinstance(game.get("state_machine"), dict) else None
        deadlock_states: list[str] = []
        if fsm is not None or bool(spec.get("require_state_machine", False)):
            total_checks += 1
            if not isinstance(fsm, dict):
                errors.append("State-machine required by spec but missing.")
            else:
                states_raw = fsm.get("states", [])
                initial = fsm.get("initial")
                if initial is None and isinstance(states_raw, list) and states_raw:
                    initial = states_raw[0]
                if initial is None:
                    errors.append("State-machine missing 'initial' state.")
                else:
                    initial_s = str(initial)
                    terminal = {str(s) for s in fsm.get("terminal_states", [])}
                    nodes, fwd, _ = _build_graph(
                        states_raw,
                        fsm.get("transitions", {}),
                        default_directed_for_list=True,
                        explicit_directed=True,
                    )
                    if initial_s not in nodes:
                        errors.append(f"State-machine initial state {initial_s!r} not in states.")
                    else:
                        reachable, _ = _bfs_reachable(fwd, initial_s)
                        for st in sorted(reachable):
                            if st in terminal:
                                continue
                            outs = fwd.get(st, [])
                            if not outs or all(nxt == st for nxt in outs):
                                deadlock_states.append(st)
                        if deadlock_states:
                            errors.append(
                                f"State-machine deadlock detected in non-terminal state(s): {deadlock_states}"
                            )
                        else:
                            checks_passed += 1

        if total_checks == 0:
            errors.append(
                "Game spec contains no auditable sections (frame_time_ms/systems, navmesh, economy, state_machine)."
            )

        passed = len(errors) == 0
        score = (checks_passed / total_checks) if total_checks > 0 else 0.0
        if not passed and score >= 1.0:
            score = 0.0

        return VerifyResult(
            passed=passed,
            score=score,
            error_trace="\n".join(errors),
            metrics={
                "checks_passed": checks_passed,
                "total_checks": total_checks,
                "peak_frame_time_ms": observed_peak_ms,
                "max_frame_time_ms": max_frame_ms,
                "simulated_ticks": simulated_ticks,
                "navmesh_reachable": nav_reachable,
                "shortest_path_length": shortest_path_len,
                "soft_lock_nodes": soft_lock_nodes,
                "economy_ratio": eco_ratio,
                "deadlock_states": deadlock_states,
            },
            verifier_name=self.name,
            duration_ms=_elapsed_ms(start_ns),
        )


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------


class RealityVerifierRegistry:
    """Registry of domain-pluggable ``RealityVerifier`` adapters."""

    def __init__(self, *, register_builtins: bool = True) -> None:
        self._verifiers: dict[str, RealityVerifier] = {}
        if register_builtins:
            self.register(RustCargoVerifier())
            self.register(BlenderBmeshVerifier())
            self.register(GameLoopVerifier())

    def register(self, verifier: RealityVerifier, *, overwrite: bool = True) -> None:
        """Register a ``RealityVerifier`` implementation."""
        name = getattr(verifier, "name", "")
        domain = getattr(verifier, "domain", "")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("RealityVerifier must define a non-empty string 'name'")
        if not isinstance(domain, str) or not domain.strip():
            raise ValueError(f"RealityVerifier {name!r} must define a non-empty string 'domain'")
        if not callable(getattr(verifier, "verify", None)):
            raise TypeError(f"RealityVerifier {name!r} must implement callable verify(artifact, spec=None)")
        if name in self._verifiers and not overwrite:
            raise ValueError(f"RealityVerifier {name!r} is already registered")
        self._verifiers[name] = verifier

    def get(self, name: str) -> RealityVerifier:
        """Return the verifier registered under ``name`` or raise ``KeyError``."""
        if name not in self._verifiers:
            raise KeyError(f"Unknown reality verifier: {name!r}")
        return self._verifiers[name]

    def list_verifiers(self) -> list[str]:
        """Return registered verifier names in registration order."""
        return list(self._verifiers.keys())

    def verify(
        self,
        name: str,
        artifact: Any,
        spec: dict[str, Any] | None = None,
    ) -> VerifyResult:
        """Execute the named verifier on ``artifact`` with optional ``spec``."""
        verifier = self.get(name)
        start_ns = time.perf_counter_ns()
        result = verifier.verify(artifact, spec)
        if not result.verifier_name:
            result.verifier_name = verifier.name
        if result.duration_ms <= 0.0:
            result.duration_ms = _elapsed_ms(start_ns)
        return result


__all__ = [
    "VerifyResult",
    "RealityVerifier",
    "RustCargoVerifier",
    "BlenderBmeshVerifier",
    "GameLoopVerifier",
    "RealityVerifierRegistry",
]

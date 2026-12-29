"""Headless Blender RL sandbox and synthetic 3D trajectory generator."""

from __future__ import annotations

import ast
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Sequence


try:
    import blake3 as _blake3  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - optional dependency fallback
    _blake3 = None


MACOS_BLENDER_BIN = Path("/Applications/Blender.app/Contents/MacOS/Blender")

ALLOWED_IMPORTS: frozenset[str] = frozenset(
    {
        "bpy",
        "bmesh",
        "mathutils",
        "math",
        "json",
        "random",
        "typing",
        "dataclasses",
        "collections",
        "itertools",
        "functools",
    }
)

DISALLOWED_MODULES: frozenset[str] = frozenset(
    {
        "subprocess",
        "os",
        "sys",
        "socket",
        "urllib",
        "http",
        "ftplib",
        "poplib",
        "imaplib",
        "smtplib",
        "telnetlib",
        "ssl",
        "shutil",
        "pathlib",
        "ctypes",
        "importlib",
        "pty",
        "fcntl",
        "signal",
        "multiprocessing",
        "threading",
        "concurrent",
        "asyncio",
        "webbrowser",
        "builtins",
        "pickle",
        "marshal",
        "tempfile",
        "glob",
    }
)

DISALLOWED_BUILTINS: frozenset[str] = frozenset(
    {
        "eval",
        "exec",
        "compile",
        "__import__",
        "open",
        "input",
        "breakpoint",
        "globals",
        "locals",
        "vars",
        "getattr",
        "setattr",
        "delattr",
        "dir",
        "type",
        "object",
        "super",
        "memoryview",
        "help",
        "exit",
        "quit",
    }
)

DISALLOWED_DUNDER_ATTRS: frozenset[str] = frozenset(
    {
        "__builtins__",
        "__subclasses__",
        "__globals__",
        "__code__",
        "__closure__",
        "__import__",
        "__loader__",
        "__spec__",
        "__class__",
        "__bases__",
        "__base__",
        "__mro__",
        "__dict__",
        "__getattribute__",
        "__reduce__",
        "__reduce_ex__",
        "__init_subclass__",
        "__setattr__",
        "__delattr__",
    }
)

DISALLOWED_CALL_PATHS: frozenset[str] = frozenset(
    {
        "os.system",
        "os.popen",
        "os.remove",
        "os.unlink",
        "os.rmdir",
        "os.execl",
        "os.execv",
        "os.spawnl",
        "os.spawnv",
        "os.fork",
        "shutil.rmtree",
        "subprocess.run",
        "subprocess.Popen",
        "subprocess.call",
        "subprocess.check_call",
        "subprocess.check_output",
        "importlib.import_module",
        "builtins.eval",
        "builtins.exec",
        "builtins.globals",
        "builtins.locals",
        "builtins.vars",
        "builtins.getattr",
        "builtins.setattr",
        "builtins.delattr",
        "builtins.__import__",
    }
)

_MAX_SIMULATOR_LOOP_ITERS = 512


def discover_blender_binary() -> Path | None:
    """Locate a Blender executable on PATH or the standard macOS app bundle."""
    on_path = shutil.which("blender")
    if on_path:
        return Path(on_path)
    if MACOS_BLENDER_BIN.is_file() and os.access(MACOS_BLENDER_BIN, os.X_OK):
        return MACOS_BLENDER_BIN
    return None


def _dotted_name(node: ast.AST) -> str | None:
    """Return dotted attribute path for simple Name/Attribute chains."""
    parts: list[str] = []
    cur: ast.AST = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
        return ".".join(reversed(parts))
    return None


class _ScriptScreener(ast.NodeVisitor):
    """AST visitor enforcing bounded imports and blocking OS/network escapes."""

    def __init__(self) -> None:
        self.violations: list[str] = []

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            root = alias.name.split(".", 1)[0]
            if root not in ALLOWED_IMPORTS:
                self.violations.append(
                    f"Disallowed import '{alias.name}' at line {node.lineno}"
                )
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.level != 0 or not node.module:
            self.violations.append(
                f"Disallowed relative import at line {node.lineno}"
            )
            return
        root = node.module.split(".", 1)[0]
        if root not in ALLOWED_IMPORTS:
            self.violations.append(
                f"Disallowed import from '{node.module}' at line {node.lineno}"
            )
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        if isinstance(node.func, ast.Name) and node.func.id in DISALLOWED_BUILTINS:
            self.violations.append(
                f"Disallowed builtin call '{node.func.id}' at line {node.lineno}"
            )
        # `str.format` can reach arbitrary attributes via "{0.__class__}".
        if isinstance(node.func, ast.Attribute) and node.func.attr == "format":
            self.violations.append(
                f"Disallowed format() call at line {node.lineno}"
            )
        dotted = _dotted_name(node.func)
        if dotted:
            root = dotted.split(".", 1)[0]
            if dotted in DISALLOWED_CALL_PATHS or root in DISALLOWED_MODULES:
                self.violations.append(
                    f"Disallowed call '{dotted}' at line {node.lineno}"
                )
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr in DISALLOWED_DUNDER_ATTRS or (
            node.attr.startswith("__") and node.attr.endswith("__")
        ):
            self.violations.append(
                f"Disallowed attribute '{node.attr}' at line {node.lineno}"
            )
        dotted = _dotted_name(node)
        if dotted:
            root = dotted.split(".", 1)[0]
            if dotted in DISALLOWED_CALL_PATHS or root in DISALLOWED_MODULES:
                self.violations.append(
                    f"Disallowed reference '{dotted}' at line {node.lineno}"
                )
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        if node.id in DISALLOWED_DUNDER_ATTRS or node.id in DISALLOWED_BUILTINS:
            self.violations.append(
                f"Disallowed identifier '{node.id}' at line {node.lineno}"
            )
        self.generic_visit(node)

    def visit_Constant(self, node: ast.Constant) -> None:
        # Catch obfuscated reflection payloads such as "__cl" + "ass__".
        if isinstance(node.value, str) and any(
            marker in node.value for marker in ("__class__", "__globals__", "__subclasses__", "__builtins__")
        ):
            self.violations.append(
                f"Disallowed reflection string literal at line {node.lineno}"
            )
        self.generic_visit(node)


def screen_bpy_script(script: str) -> tuple[bool, list[str]]:
    """Statically verify syntax and reject disallowed OS/network/eval escapes."""
    if not isinstance(script, str):
        return False, ["Script must be a string"]
    try:
        tree = ast.parse(script)
    except SyntaxError as exc:
        return False, [f"SyntaxError: {exc.msg} (line {exc.lineno})"]

    screener = _ScriptScreener()
    screener.visit(tree)
    # Deduplicate while preserving deterministic discovery order.
    deduped = list(dict.fromkeys(screener.violations))
    return len(deduped) == 0, deduped


@dataclass
class SceneObject:
    """Single object entry captured from a Blender or simulated 3D scene."""

    name: str
    obj_type: str
    location: tuple[float, float, float]
    bbox_min: tuple[float, float, float]
    bbox_max: tuple[float, float, float]
    material: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "obj_type": self.obj_type,
            "location": list(self.location),
            "bbox_min": list(self.bbox_min),
            "bbox_max": list(self.bbox_max),
            "material": self.material,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> SceneObject:
        return cls(
            name=str(raw["name"]),
            obj_type=str(raw["obj_type"]),
            location=_to_vec3(raw["location"]),
            bbox_min=_to_vec3(raw["bbox_min"]),
            bbox_max=_to_vec3(raw["bbox_max"]),
            material=raw.get("material"),
        )


@dataclass
class SceneGraphSnapshot:
    """Structured scene graph snapshot and optional render artifact metadata."""

    objects: list[SceneObject]
    render_path: Path | None = None
    render_sha256: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "objects": [obj.to_dict() for obj in self.objects],
            "render_path": str(self.render_path) if self.render_path is not None else None,
            "render_sha256": self.render_sha256,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> SceneGraphSnapshot:
        render_raw = raw.get("render_path")
        return cls(
            objects=[SceneObject.from_dict(item) for item in raw.get("objects", [])],
            render_path=Path(render_raw) if render_raw else None,
            render_sha256=raw.get("render_sha256"),
        )


@dataclass
class BlenderEvalResult:
    """Structured outcome and reward breakdown from evaluating a bpy script."""

    execution_ok: bool
    returncode: int
    stdout: str
    stderr: str
    scene_graph: SceneGraphSnapshot | None
    scene_graph_reward: float
    bbox_reward: float
    visual_diff_reward: float
    total_reward: float
    duration_ms: float
    mode: str


def _to_vec3(value: Any, default: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> tuple[float, float, float]:
    """Coerce a sequence or scalar into a 3-float tuple."""
    if isinstance(value, (int, float)):
        f = float(value)
        return (f, f, f)
    if isinstance(value, (list, tuple)) and len(value) >= 3:
        return (float(value[0]), float(value[1]), float(value[2]))
    return default


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _blake3_hex(data: bytes) -> str:
    if _blake3 is not None:
        return _blake3.blake3(data).hexdigest()
    return hashlib.blake2b(data, digest_size=32).hexdigest()


# ---------------------------------------------------------------------------
# Deterministic AST-based bpy scene simulator (dry-run mode)
# ---------------------------------------------------------------------------

@dataclass
class _SimObject:
    name: str
    obj_type: str
    location: list[float]
    half_extents: tuple[float, float, float]
    scale: list[float]
    material: str | None = None

    def to_scene_object(self) -> SceneObject:
        loc = (
            round(float(self.location[0]), 6),
            round(float(self.location[1]), 6),
            round(float(self.location[2]), 6),
        )
        bmin = (
            round(loc[0] - abs(self.half_extents[0] * self.scale[0]), 6),
            round(loc[1] - abs(self.half_extents[1] * self.scale[1]), 6),
            round(loc[2] - abs(self.half_extents[2] * self.scale[2]), 6),
        )
        bmax = (
            round(loc[0] + abs(self.half_extents[0] * self.scale[0]), 6),
            round(loc[1] + abs(self.half_extents[1] * self.scale[1]), 6),
            round(loc[2] + abs(self.half_extents[2] * self.scale[2]), 6),
        )
        return SceneObject(
            name=self.name,
            obj_type=self.obj_type,
            location=loc,
            bbox_min=bmin,
            bbox_max=bmax,
            material=self.material,
        )


@dataclass
class _SimMaterial:
    name: str


@dataclass
class _SimMeshRef:
    name: str
    materials: list[_SimMaterial]


@dataclass
class _SimDataAttrProxy:
    sim_obj: _SimObject
    kind: str  # "location" | "scale" | "materials"


class _DryRunBpySimulator:
    """Bounded deterministic AST interpreter for bpy scene construction scripts."""

    def __init__(self) -> None:
        self.objects: list[_SimObject] = []
        self.active_object: _SimObject | None = None
        self.materials: dict[str, _SimMaterial] = {}
        self.meshes: dict[str, _SimMeshRef] = {}
        self.env: dict[str, Any] = {
            "math": math,
            "pi": math.pi,
            "tau": math.tau,
            "True": True,
            "False": False,
            "None": None,
        }
        self.stdout_lines: list[str] = []

    def run(self, script: str) -> SceneGraphSnapshot:
        tree = ast.parse(script)
        for stmt in tree.body:
            self._exec_stmt(stmt)
        return SceneGraphSnapshot(
            objects=[obj.to_scene_object() for obj in self.objects],
            render_path=None,
            render_sha256=None,
        )

    def _unique_name(self, base: str) -> str:
        existing = {obj.name for obj in self.objects}
        if base not in existing:
            return base
        idx = 1
        while f"{base}.{idx:03d}" in existing:
            idx += 1
        return f"{base}.{idx:03d}"

    def _find_object(self, name: str) -> _SimObject | None:
        for obj in self.objects:
            if obj.name == name:
                return obj
        return None

    def _exec_stmt(self, stmt: ast.AST) -> None:
        if isinstance(stmt, ast.Expr):
            self._eval_expr(stmt.value)
        elif isinstance(stmt, ast.Assign):
            val = self._eval_expr(stmt.value)
            for target in stmt.targets:
                self._assign_target(target, val)
        elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
            val = self._eval_expr(stmt.value)
            self._assign_target(stmt.target, val)
        elif isinstance(stmt, ast.AugAssign):
            cur = self._eval_expr(stmt.target)
            rhs = self._eval_expr(stmt.value)
            val = self._apply_binop(stmt.op, cur, rhs)
            self._assign_target(stmt.target, val)
        elif isinstance(stmt, ast.For):
            iterable = self._eval_expr(stmt.iter)
            if isinstance(iterable, (list, tuple, range)):
                for idx, item in enumerate(iterable):
                    if idx >= _MAX_SIMULATOR_LOOP_ITERS:
                        break
                    self._assign_target(stmt.target, item)
                    for body_stmt in stmt.body:
                        self._exec_stmt(body_stmt)
        elif isinstance(stmt, ast.If):
            branch = stmt.body if self._eval_expr(stmt.test) else stmt.orelse
            for body_stmt in branch:
                self._exec_stmt(body_stmt)
        elif isinstance(stmt, (ast.Import, ast.ImportFrom, ast.Pass)):
            return

    def _assign_target(self, target: ast.AST, value: Any) -> None:
        if isinstance(target, ast.Name):
            self.env[target.id] = value
            return
        if isinstance(target, (ast.Tuple, ast.List)) and isinstance(value, (list, tuple)):
            for sub_t, sub_v in zip(target.elts, value):
                self._assign_target(sub_t, sub_v)
            return
        if isinstance(target, ast.Attribute):
            owner = self._eval_expr(target.value)
            if isinstance(owner, _SimObject):
                if target.attr == "name" and isinstance(value, str):
                    owner.name = value
                elif target.attr == "location":
                    owner.location = list(_to_vec3(value))
                elif target.attr == "scale":
                    owner.scale = list(_to_vec3(value, default=(1.0, 1.0, 1.0)))
                elif target.attr == "active_material" and isinstance(value, _SimMaterial):
                    owner.material = value.name
            elif isinstance(owner, _SimDataAttrProxy) and owner.kind in ("location", "scale"):
                vec = owner.sim_obj.location if owner.kind == "location" else owner.sim_obj.scale
                axis = {"x": 0, "y": 1, "z": 2}.get(target.attr)
                if axis is not None and isinstance(value, (int, float)):
                    vec[axis] = float(value)
        elif isinstance(target, ast.Subscript):
            container = self._eval_expr(target.value)
            idx = self._eval_expr(target.slice)
            if isinstance(container, _SimDataAttrProxy) and container.kind in ("location", "scale"):
                vec = container.sim_obj.location if container.kind == "location" else container.sim_obj.scale
                if isinstance(idx, int) and 0 <= idx < 3 and isinstance(value, (int, float)):
                    vec[idx] = float(value)

    def _eval_expr(self, node: ast.AST) -> Any:
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            if node.id == "bpy":
                return "bpy"
            return self.env.get(node.id)
        if isinstance(node, ast.Tuple):
            return tuple(self._eval_expr(e) for e in node.elts)
        if isinstance(node, ast.List):
            return [self._eval_expr(e) for e in node.elts]
        if isinstance(node, ast.Dict):
            return {
                self._eval_expr(k): self._eval_expr(v)
                for k, v in zip(node.keys, node.values)
                if k is not None
            }
        if isinstance(node, ast.UnaryOp):
            operand = self._eval_expr(node.operand)
            if isinstance(node.op, ast.USub) and isinstance(operand, (int, float)):
                return -operand
            if isinstance(node.op, ast.UAdd) and isinstance(operand, (int, float)):
                return +operand
            if isinstance(node.op, ast.Not):
                return not operand
            return None
        if isinstance(node, ast.BinOp):
            return self._apply_binop(
                node.op,
                self._eval_expr(node.left),
                self._eval_expr(node.right),
            )
        if isinstance(node, ast.Compare):
            left = self._eval_expr(node.left)
            for op, comp in zip(node.ops, node.comparators):
                right = self._eval_expr(comp)
                if not self._apply_cmp(op, left, right):
                    return False
                left = right
            return True
        if isinstance(node, ast.Attribute):
            dotted = _dotted_name(node)
            if dotted in ("bpy.context.active_object", "bpy.context.object"):
                return self.active_object
            if dotted == "bpy.context.scene.objects":
                return self.objects
            if dotted == "bpy.data.objects":
                return {obj.name: obj for obj in self.objects}
            if dotted == "bpy.data.materials":
                return self.materials
            owner = self._eval_expr(node.value)
            if owner is math:
                return getattr(math, node.attr, None)
            if isinstance(owner, _SimObject):
                if node.attr == "name":
                    return owner.name
                if node.attr == "location":
                    return _SimDataAttrProxy(owner, "location")
                if node.attr == "scale":
                    return _SimDataAttrProxy(owner, "scale")
                if node.attr == "data":
                    return _SimDataAttrProxy(owner, "materials")
            if isinstance(owner, _SimDataAttrProxy):
                if owner.kind == "materials" and node.attr == "materials":
                    return owner
                axis = {"x": 0, "y": 1, "z": 2}.get(node.attr)
                if axis is not None and owner.kind in ("location", "scale"):
                    vec = owner.sim_obj.location if owner.kind == "location" else owner.sim_obj.scale
                    return vec[axis]
            return None
        if isinstance(node, ast.Subscript):
            container = self._eval_expr(node.value)
            key = self._eval_expr(node.slice)
            if isinstance(container, dict):
                return container.get(key)
            if isinstance(container, (list, tuple)) and isinstance(key, int):
                if -len(container) <= key < len(container):
                    return container[key]
            if isinstance(container, _SimDataAttrProxy) and container.kind in ("location", "scale"):
                vec = container.sim_obj.location if container.kind == "location" else container.sim_obj.scale
                if isinstance(key, int) and 0 <= key < 3:
                    return vec[key]
            return None
        if isinstance(node, ast.Call):
            return self._eval_call(node)
        return None

    def _apply_binop(self, op: ast.operator, left: Any, right: Any) -> Any:
        if isinstance(left, (int, float)) and isinstance(right, (int, float)):
            if isinstance(op, ast.Add):
                return left + right
            if isinstance(op, ast.Sub):
                return left - right
            if isinstance(op, ast.Mult):
                return left * right
            if isinstance(op, ast.Div) and right != 0:
                return left / right
            if isinstance(op, ast.FloorDiv) and right != 0:
                return left // right
            if isinstance(op, ast.Pow):
                return left ** right
            if isinstance(op, ast.Mod) and right != 0:
                return left % right
        if isinstance(op, ast.Add) and isinstance(left, str) and isinstance(right, str):
            return left + right
        return None

    def _apply_cmp(self, op: ast.cmpop, left: Any, right: Any) -> bool:
        try:
            if isinstance(op, ast.Eq):
                return bool(left == right)
            if isinstance(op, ast.NotEq):
                return bool(left != right)
            if isinstance(op, ast.Lt):
                return bool(left < right)
            if isinstance(op, ast.LtE):
                return bool(left <= right)
            if isinstance(op, ast.Gt):
                return bool(left > right)
            if isinstance(op, ast.GtE):
                return bool(left >= right)
            if isinstance(op, ast.In):
                return bool(left in right)
            if isinstance(op, ast.NotIn):
                return bool(left not in right)
        except TypeError:
            return False
        return False

    def _eval_call(self, node: ast.Call) -> Any:
        args = [self._eval_expr(a) for a in node.args]
        kwargs = {
            kw.arg: self._eval_expr(kw.value)
            for kw in node.keywords
            if kw.arg is not None
        }

        if isinstance(node.func, ast.Name):
            fn = node.func.id
            if fn == "range":
                int_args = [int(a) for a in args if isinstance(a, (int, float))]
                if len(int_args) == 1:
                    return range(min(int_args[0], _MAX_SIMULATOR_LOOP_ITERS))
                if len(int_args) in (2, 3):
                    return range(*int_args)
                return range(0)
            if fn == "print":
                self.stdout_lines.append(" ".join(str(a) for a in args))
                return None
            if fn in ("float", "int", "str", "len", "abs", "min", "max"):
                builtins_map: dict[str, Any] = {
                    "float": float,
                    "int": int,
                    "str": str,
                    "len": len,
                    "abs": abs,
                    "min": min,
                    "max": max,
                }
                try:
                    return builtins_map[fn](*args)
                except Exception:
                    return None
            if fn == "Vector" and args:
                return _to_vec3(args[0])

        dotted = _dotted_name(node.func)
        if dotted:
            if dotted.startswith("math."):
                attr = dotted.split(".", 1)[1]
                fn = getattr(math, attr, None)
                if callable(fn):
                    try:
                        return fn(*args)
                    except Exception:
                        return None
            if dotted == "mathutils.Vector" and args:
                return _to_vec3(args[0])
            if dotted.startswith("bpy.ops."):
                return self._handle_bpy_op(dotted, kwargs)
            if dotted == "bpy.data.materials.new":
                name = str(kwargs.get("name", args[0] if args else "Material"))
                mat = _SimMaterial(name=name)
                self.materials[name] = mat
                return mat
            if dotted == "bpy.data.meshes.new":
                name = str(kwargs.get("name", args[0] if args else "Mesh"))
                mesh = _SimMeshRef(name=name, materials=[])
                self.meshes[name] = mesh
                return mesh
            if dotted == "bpy.data.objects.new":
                name = str(kwargs.get("name", args[0] if args else "Object"))
                obj_data = kwargs.get("object_data", args[1] if len(args) > 1 else None)
                obj_type = "MESH" if isinstance(obj_data, _SimMeshRef) else "EMPTY"
                half = (0.5, 0.5, 0.5) if obj_type == "MESH" else (0.0, 0.0, 0.0)
                mat_name = obj_data.materials[0].name if isinstance(obj_data, _SimMeshRef) and obj_data.materials else None
                obj = _SimObject(
                    name=self._unique_name(name),
                    obj_type=obj_type,
                    location=[0.0, 0.0, 0.0],
                    half_extents=half,
                    scale=[1.0, 1.0, 1.0],
                    material=mat_name,
                )
                return obj
            if dotted == "bpy.data.objects.remove":
                target_obj = args[0] if args else kwargs.get("object")
                if isinstance(target_obj, _SimObject) and target_obj in self.objects:
                    self.objects.remove(target_obj)
                    if self.active_object is target_obj:
                        self.active_object = self.objects[-1] if self.objects else None
                return None

        if isinstance(node.func, ast.Attribute):
            owner = self._eval_expr(node.func.value)
            method = node.func.attr
            if isinstance(owner, _SimDataAttrProxy) and owner.kind == "materials" and method == "append":
                if args and isinstance(args[0], _SimMaterial):
                    owner.sim_obj.material = args[0].name
                return None
            if method == "link" and args and isinstance(args[0], _SimObject):
                if args[0] not in self.objects:
                    self.objects.append(args[0])
                self.active_object = args[0]
                return None
        return None

    def _handle_bpy_op(self, op_name: str, kwargs: dict[str, Any]) -> Any:
        if op_name == "bpy.ops.wm.read_factory_settings":
            if kwargs.get("use_empty", False):
                self.objects.clear()
                self.active_object = None
            return {"FINISHED"}

        if op_name == "bpy.ops.object.delete":
            if self.active_object in self.objects:
                self.objects.remove(self.active_object)
                self.active_object = self.objects[-1] if self.objects else None
            elif kwargs.get("use_global") is not None or not kwargs:
                # Commonly preceded by select_all(action='SELECT') to clear scene.
                self.objects.clear()
                self.active_object = None
            return {"FINISHED"}

        if op_name == "bpy.ops.object.select_all":
            return {"FINISHED"}

        if op_name == "bpy.ops.transform.translate" and self.active_object is not None:
            delta = _to_vec3(kwargs.get("value", (0.0, 0.0, 0.0)))
            for i in range(3):
                self.active_object.location[i] += delta[i]
            return {"FINISHED"}

        if op_name == "bpy.ops.transform.resize" and self.active_object is not None:
            factor = _to_vec3(kwargs.get("value", (1.0, 1.0, 1.0)), default=(1.0, 1.0, 1.0))
            for i in range(3):
                self.active_object.scale[i] *= factor[i]
            return {"FINISHED"}

        loc = list(_to_vec3(kwargs.get("location", (0.0, 0.0, 0.0))))
        scale = list(_to_vec3(kwargs.get("scale", (1.0, 1.0, 1.0)), default=(1.0, 1.0, 1.0)))

        primitive_specs: dict[str, tuple[str, str, tuple[float, float, float]]] = {
            "bpy.ops.mesh.primitive_cube_add": ("Cube", "MESH", _cube_half_extents(kwargs)),
            "bpy.ops.mesh.primitive_uv_sphere_add": ("Sphere", "MESH", _sphere_half_extents(kwargs)),
            "bpy.ops.mesh.primitive_ico_sphere_add": ("Icosphere", "MESH", _sphere_half_extents(kwargs)),
            "bpy.ops.mesh.primitive_cylinder_add": ("Cylinder", "MESH", _cylinder_half_extents(kwargs)),
            "bpy.ops.mesh.primitive_cone_add": ("Cone", "MESH", _cone_half_extents(kwargs)),
            "bpy.ops.mesh.primitive_plane_add": ("Plane", "MESH", _plane_half_extents(kwargs)),
            "bpy.ops.mesh.primitive_torus_add": ("Torus", "MESH", _torus_half_extents(kwargs)),
            "bpy.ops.mesh.primitive_monkey_add": ("Suzanne", "MESH", _cube_half_extents(kwargs)),
            "bpy.ops.object.camera_add": ("Camera", "CAMERA", (0.0, 0.0, 0.0)),
            "bpy.ops.object.empty_add": ("Empty", "EMPTY", (0.0, 0.0, 0.0)),
            "bpy.ops.object.text_add": ("Text", "FONT", (0.5, 0.5, 0.0)),
            "bpy.ops.curve.primitive_bezier_circle_add": ("BezierCircle", "CURVE", (1.0, 1.0, 0.0)),
            "bpy.ops.curve.primitive_bezier_curve_add": ("BezierCurve", "CURVE", (1.0, 0.5, 0.0)),
        }

        if op_name in primitive_specs:
            base_name, obj_type, half = primitive_specs[op_name]
            obj = _SimObject(
                name=self._unique_name(base_name),
                obj_type=obj_type,
                location=loc,
                half_extents=half,
                scale=scale,
            )
            self.objects.append(obj)
            self.active_object = obj
            return {"FINISHED"}

        if op_name == "bpy.ops.object.light_add":
            light_kind = str(kwargs.get("type", "POINT")).capitalize()
            obj = _SimObject(
                name=self._unique_name(light_kind),
                obj_type="LIGHT",
                location=loc,
                half_extents=(0.0, 0.0, 0.0),
                scale=scale,
            )
            self.objects.append(obj)
            self.active_object = obj
            return {"FINISHED"}

        return {"FINISHED"}


def _cube_half_extents(kwargs: dict[str, Any]) -> tuple[float, float, float]:
    size = float(kwargs.get("size", 2.0))
    h = abs(size) / 2.0
    return (h, h, h)


def _sphere_half_extents(kwargs: dict[str, Any]) -> tuple[float, float, float]:
    r = abs(float(kwargs.get("radius", 1.0)))
    return (r, r, r)


def _cylinder_half_extents(kwargs: dict[str, Any]) -> tuple[float, float, float]:
    r = abs(float(kwargs.get("radius", 1.0)))
    d = abs(float(kwargs.get("depth", 2.0))) / 2.0
    return (r, r, d)


def _cone_half_extents(kwargs: dict[str, Any]) -> tuple[float, float, float]:
    r = max(abs(float(kwargs.get("radius1", 1.0))), abs(float(kwargs.get("radius2", 0.0))))
    d = abs(float(kwargs.get("depth", 2.0))) / 2.0
    return (r, r, d)


def _plane_half_extents(kwargs: dict[str, Any]) -> tuple[float, float, float]:
    h = abs(float(kwargs.get("size", 2.0))) / 2.0
    return (h, h, 0.0)


def _torus_half_extents(kwargs: dict[str, Any]) -> tuple[float, float, float]:
    major = abs(float(kwargs.get("major_radius", 1.0)))
    minor = abs(float(kwargs.get("minor_radius", 0.25)))
    return (major + minor, major + minor, minor)


# ---------------------------------------------------------------------------
# Reward computation
# ---------------------------------------------------------------------------

def _object_matches_target(target: str, obj: SceneObject) -> bool:
    t_low = target.strip().lower()
    name_low = obj.name.lower()
    type_low = obj.obj_type.lower()
    return (
        t_low == name_low
        or name_low.startswith(f"{t_low}.")
        or t_low == type_low
    )


def compute_scene_graph_reward(
    scene_graph: SceneGraphSnapshot | None,
    target_objects: Sequence[str] = (),
) -> float:
    """Compute [0.0, 1.0] object-recall reward against target object names/types.

    With no target objects there is nothing to score: return 0.0 rather than a
    vacuous perfect reward.
    """
    if scene_graph is None or not target_objects:
        return 0.0

    used_indices: set[int] = set()
    matched = 0
    for target in target_objects:
        for idx, obj in enumerate(scene_graph.objects):
            if idx not in used_indices and _object_matches_target(target, obj):
                used_indices.add(idx)
                matched += 1
                break
    return float(matched) / float(len(target_objects))


def _normalize_box(
    bounds: Any,
) -> tuple[tuple[float, float, float], tuple[float, float, float]] | None:
    if bounds is None:
        return None
    if isinstance(bounds, (list, tuple)):
        if len(bounds) == 2:
            bmin = _to_vec3(bounds[0])
            bmax = _to_vec3(bounds[1])
            return (
                (min(bmin[0], bmax[0]), min(bmin[1], bmax[1]), min(bmin[2], bmax[2])),
                (max(bmin[0], bmax[0]), max(bmin[1], bmax[1]), max(bmin[2], bmax[2])),
            )
        if len(bounds) == 6 and all(isinstance(v, (int, float)) for v in bounds):
            return (
                (min(float(bounds[0]), float(bounds[3])), min(float(bounds[1]), float(bounds[4])), min(float(bounds[2]), float(bounds[5]))),
                (max(float(bounds[0]), float(bounds[3])), max(float(bounds[1]), float(bounds[4])), max(float(bounds[2]), float(bounds[5]))),
            )
    return None


def _box_similarity(
    actual_min: tuple[float, float, float],
    actual_max: tuple[float, float, float],
    target_min: tuple[float, float, float],
    target_max: tuple[float, float, float],
) -> float:
    corner_l1 = sum(
        abs(actual_min[i] - target_min[i]) + abs(actual_max[i] - target_max[i])
        for i in range(3)
    ) / 6.0
    dist_score = math.exp(-0.5 * corner_l1)

    target_vol = 1.0
    actual_vol = 1.0
    inter_vol = 1.0
    for i in range(3):
        t_len = max(0.0, target_max[i] - target_min[i])
        a_len = max(0.0, actual_max[i] - actual_min[i])
        i_len = max(0.0, min(actual_max[i], target_max[i]) - max(actual_min[i], target_min[i]))
        target_vol *= t_len
        actual_vol *= a_len
        inter_vol *= i_len

    union_vol = actual_vol + target_vol - inter_vol
    if union_vol > 1e-9:
        iou = inter_vol / union_vol
        return max(0.0, min(1.0, 0.5 * iou + 0.5 * dist_score))
    return max(0.0, min(1.0, dist_score))


def _scene_union_bbox(
    objects: Sequence[SceneObject],
) -> tuple[tuple[float, float, float], tuple[float, float, float]] | None:
    if not objects:
        return None
    bmin = (
        min(o.bbox_min[0] for o in objects),
        min(o.bbox_min[1] for o in objects),
        min(o.bbox_min[2] for o in objects),
    )
    bmax = (
        max(o.bbox_max[0] for o in objects),
        max(o.bbox_max[1] for o in objects),
        max(o.bbox_max[2] for o in objects),
    )
    return bmin, bmax


def compute_bbox_reward(
    scene_graph: SceneGraphSnapshot | None,
    target_bbox_bounds: Any = None,
) -> float:
    """Compute [0.0, 1.0] bounding-box reward for overall or per-object bounds."""
    if scene_graph is None or not scene_graph.objects:
        return 0.0

    if target_bbox_bounds is None:
        return 0.0

    if isinstance(target_bbox_bounds, dict):
        if not target_bbox_bounds:
            return 0.0
        scores: list[float] = []
        for target_key, raw_box in target_bbox_bounds.items():
            norm_target = _normalize_box(raw_box)
            if norm_target is None:
                continue
            matched_obj = next(
                (o for o in scene_graph.objects if _object_matches_target(target_key, o)),
                None,
            )
            if matched_obj is None:
                scores.append(0.0)
            else:
                scores.append(
                    _box_similarity(
                        matched_obj.bbox_min,
                        matched_obj.bbox_max,
                        norm_target[0],
                        norm_target[1],
                    )
                )
        return sum(scores) / len(scores) if scores else 0.0

    norm_box = _normalize_box(target_bbox_bounds)
    if norm_box is None:
        return 0.0
    union = _scene_union_bbox(scene_graph.objects)
    if union is None:
        return 0.0
    return _box_similarity(union[0], union[1], norm_box[0], norm_box[1])


def _decode_rgba_pixels(path: Path):
    """Decode an image to a flat RGBA byte sequence, or None if unavailable/invalid."""
    try:
        from PIL import Image  # type: ignore[import-not-found]
    except ImportError:
        return None
    try:
        with Image.open(path) as img:
            return img.convert("RGBA")
    except (OSError, ValueError):
        return None


def compute_visual_diff_reward(
    scene_graph: SceneGraphSnapshot | None,
    reference_render_path: Path | None = None,
) -> tuple[float, bool]:
    """Compute [0.0, 1.0] visual reward when render evidence is available.

    Returns (score, is_active). Missing reference renders and undecodable
    images are inactive (0.0, False) instead of vacuously scoring 1.0, and
    comparisons operate on decoded RGBA pixels rather than compressed bytes.
    """
    if scene_graph is None or scene_graph.render_path is None:
        return 0.0, False
    if not scene_graph.render_path.is_file():
        return 0.0, False
    if reference_render_path is None or not reference_render_path.is_file():
        return 0.0, False

    if _sha256_file(scene_graph.render_path) == _sha256_file(reference_render_path):
        return 1.0, True

    cur_img = _decode_rgba_pixels(scene_graph.render_path)
    ref_img = _decode_rgba_pixels(reference_render_path)
    if cur_img is None or ref_img is None:
        return 0.0, False
    try:
        if cur_img.size != ref_img.size:
            cur_img = cur_img.resize(ref_img.size)
        cur_pixels = cur_img.tobytes()
        ref_pixels = ref_img.tobytes()
    except (OSError, ValueError):
        return 0.0, False
    if not cur_pixels or len(cur_pixels) != len(ref_pixels):
        return 0.0, False
    total_abs = sum(abs(a - b) for a, b in zip(cur_pixels, ref_pixels))
    max_diff = 255.0 * len(ref_pixels)
    return max(0.0, min(1.0, 1.0 - total_abs / max_diff)), True


def _combine_rewards(
    *,
    execution_ok: bool,
    scene_graph_reward: float,
    bbox_reward: float,
    visual_diff_reward: float,
    visual_active: bool,
) -> float:
    if not execution_ok:
        return 0.0
    if visual_active:
        total = 0.4 * scene_graph_reward + 0.3 * bbox_reward + 0.3 * visual_diff_reward
    else:
        total = 0.6 * scene_graph_reward + 0.4 * bbox_reward
    return round(max(0.0, min(1.0, total)), 6)


# ---------------------------------------------------------------------------
# Headless Blender Sandbox
# ---------------------------------------------------------------------------

_TELEMETRY_EPILOGUE_TEMPLATE = """
# --- soma headless blender telemetry epilogue ---
import json as _soma_json
from pathlib import Path as _soma_Path
import bpy as _soma_bpy
from mathutils import Vector as _soma_Vector

_soma_bpy.context.view_layer.update()
_soma_objects = []
for _soma_obj in _soma_bpy.context.scene.objects:
    if getattr(_soma_obj, "bound_box", None):
        _soma_corners = [_soma_obj.matrix_world @ _soma_Vector(_c) for _c in _soma_obj.bound_box]
        _soma_bmin = [min(_c[i] for _c in _soma_corners) for i in range(3)]
        _soma_bmax = [max(_c[i] for _c in _soma_corners) for i in range(3)]
    else:
        _soma_t = _soma_obj.matrix_world.translation
        _soma_bmin = [float(_soma_t.x), float(_soma_t.y), float(_soma_t.z)]
        _soma_bmax = list(_soma_bmin)

    _soma_mat = None
    if getattr(_soma_obj, "active_material", None) is not None:
        _soma_mat = _soma_obj.active_material.name
    elif getattr(_soma_obj, "data", None) is not None and getattr(_soma_obj.data, "materials", None):
        for _m in _soma_obj.data.materials:
            if _m is not None:
                _soma_mat = _m.name
                break

    _soma_objects.append(
        {{
            "name": _soma_obj.name,
            "obj_type": _soma_obj.type,
            "location": [float(_soma_obj.location.x), float(_soma_obj.location.y), float(_soma_obj.location.z)],
            "bbox_min": [float(v) for v in _soma_bmin],
            "bbox_max": [float(v) for v in _soma_bmax],
            "material": _soma_mat,
        }}
    )

_soma_render_path_str = {render_path_repr}
_soma_rendered_path = None
if _soma_render_path_str:
    _soma_scene = _soma_bpy.context.scene
    if _soma_scene.camera is None:
        for _soma_cand in _soma_scene.objects:
            if _soma_cand.type == "CAMERA":
                _soma_scene.camera = _soma_cand
                break
    if _soma_scene.camera is not None:
        _soma_scene.render.filepath = _soma_render_path_str
        _soma_scene.render.image_settings.file_format = "PNG"
        _soma_scene.render.resolution_x = {res_x}
        _soma_scene.render.resolution_y = {res_y}
        if hasattr(_soma_scene, "cycles") and _soma_scene.render.engine == "CYCLES":
            _soma_scene.cycles.samples = {samples}
        _soma_bpy.ops.render.render(write_still=True)
        _soma_rendered_path = _soma_render_path_str

_soma_Path({scene_graph_path_repr}).write_text(
    _soma_json.dumps(
        {{
            "objects": _soma_objects,
            "render_path": _soma_rendered_path,
        }},
        indent=2,
    ),
    encoding="utf-8",
)
"""


class HeadlessBlenderSandbox:
    """Isolated headless Blender evaluator and synthetic trajectory generator."""

    def __init__(
        self,
        blender_bin: Path | None = None,
        *,
        render_samples: int = 16,
        render_resolution: tuple[int, int] = (256, 256),
    ) -> None:
        self.blender_bin = blender_bin if blender_bin is not None else discover_blender_binary()
        self.render_samples = render_samples
        self.render_resolution = render_resolution

    def wrap_script(
        self,
        script: str,
        *,
        scene_graph_path: Path,
        render_path: Path | None = None,
    ) -> str:
        """Append isolated scene-graph and optional render telemetry to a bpy script."""
        epilogue = _TELEMETRY_EPILOGUE_TEMPLATE.format(
            scene_graph_path_repr=repr(str(scene_graph_path)),
            render_path_repr=repr(str(render_path)) if render_path is not None else "None",
            res_x=int(self.render_resolution[0]),
            res_y=int(self.render_resolution[1]),
            samples=int(self.render_samples),
        )
        return f"{script.rstrip()}\n\n{epilogue.lstrip()}"

    def evaluate_script(
        self,
        script: str,
        *,
        target_objects: Sequence[str] = (),
        target_bbox_bounds: Any = None,
        timeout_s: float = 30.0,
        allow_dry_run: bool = True,
        force_dry_run: bool = False,
        render_path: Path | None = None,
        reference_render_path: Path | None = None,
    ) -> BlenderEvalResult:
        """Screen and execute a bpy script in headless Blender or the dry-run simulator."""
        t0 = time.perf_counter()
        ok, violations = screen_bpy_script(script)
        if not ok:
            return BlenderEvalResult(
                execution_ok=False,
                returncode=2,
                stdout="",
                stderr="\n".join(violations),
                scene_graph=None,
                scene_graph_reward=0.0,
                bbox_reward=0.0,
                visual_diff_reward=0.0,
                total_reward=0.0,
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                mode="dry_run_simulator" if (force_dry_run or self.blender_bin is None) else "headless_blender",
            )

        if self.blender_bin is not None and not force_dry_run:
            return self._run_headless_blender(
                script=script,
                target_objects=target_objects,
                target_bbox_bounds=target_bbox_bounds,
                timeout_s=timeout_s,
                render_path=render_path,
                reference_render_path=reference_render_path,
                started_at=t0,
            )

        if not allow_dry_run:
            return BlenderEvalResult(
                execution_ok=False,
                returncode=127,
                stdout="",
                stderr="Blender binary not found and allow_dry_run=False",
                scene_graph=None,
                scene_graph_reward=0.0,
                bbox_reward=0.0,
                visual_diff_reward=0.0,
                total_reward=0.0,
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                mode="dry_run_simulator",
            )

        return self._run_dry_run_simulator(
            script=script,
            target_objects=target_objects,
            target_bbox_bounds=target_bbox_bounds,
            reference_render_path=reference_render_path,
            started_at=t0,
        )

    def _run_headless_blender(
        self,
        *,
        script: str,
        target_objects: Sequence[str],
        target_bbox_bounds: Any,
        timeout_s: float,
        render_path: Path | None,
        reference_render_path: Path | None,
        started_at: float,
    ) -> BlenderEvalResult:
        assert self.blender_bin is not None
        with tempfile.TemporaryDirectory(prefix="soma_blender_") as tmp:
            workdir = Path(tmp)
            scene_json_path = workdir / "scene_graph.json"
            wrapped_path = workdir / "wrapped_scene.py"
            if render_path is not None:
                render_path.parent.mkdir(parents=True, exist_ok=True)
            wrapped_src = self.wrap_script(
                script,
                scene_graph_path=scene_json_path,
                render_path=render_path,
            )
            wrapped_path.write_text(wrapped_src, encoding="utf-8")

            cmd = [
                str(self.blender_bin),
                "--background",
                "--factory-startup",
                "--disable-autoexec",
                "--python-exit-code",
                "1",
                "--python",
                str(wrapped_path),
            ]
            if sys.platform == "darwin" and Path("/usr/bin/sandbox-exec").is_file():
                def _profile_path(p: Path) -> str:
                    return str(p).replace("\\", "\\\\").replace('"', '\\"')

                write_roots = [workdir]
                if render_path is not None:
                    write_roots.append(render_path.parent)
                allow_writes = " ".join(
                    f'(subpath "{_profile_path(root)}")' for root in write_roots
                )
                profile = (
                    "(version 1)\n"
                    "(allow default)\n"
                    "(deny network*)\n"
                    "(deny file-write*)\n"
                    f"(allow file-write* {allow_writes})\n"
                )
                cmd = ["/usr/bin/sandbox-exec", "-p", profile, *cmd]
            clean_env = {
                "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                "HOME": str(workdir),
                "TMPDIR": str(workdir),
                "PYTHONNOUSERSITE": "1",
                "PYTHONDONTWRITEBYTECODE": "1",
            }
            try:
                proc = subprocess.run(
                    cmd,
                    cwd=workdir,
                    env=clean_env,
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                    check=False,
                )
            except subprocess.TimeoutExpired as exc:
                return BlenderEvalResult(
                    execution_ok=False,
                    returncode=-1,
                    stdout=exc.stdout.decode() if isinstance(exc.stdout, bytes) else (exc.stdout or ""),
                    stderr=f"Blender execution timed out after {timeout_s}s",
                    scene_graph=None,
                    scene_graph_reward=0.0,
                    bbox_reward=0.0,
                    visual_diff_reward=0.0,
                    total_reward=0.0,
                    duration_ms=round((time.perf_counter() - started_at) * 1000.0, 3),
                    mode="headless_blender",
                )

            scene_graph: SceneGraphSnapshot | None = None
            execution_ok = proc.returncode == 0 and scene_json_path.is_file()
            if scene_json_path.is_file():
                raw = json.loads(scene_json_path.read_text(encoding="utf-8"))
                rendered = Path(raw["render_path"]) if raw.get("render_path") else None
                sha = _sha256_file(rendered) if rendered is not None and rendered.is_file() else None
                scene_graph = SceneGraphSnapshot(
                    objects=[SceneObject.from_dict(o) for o in raw.get("objects", [])],
                    render_path=rendered if rendered is not None and rendered.is_file() else None,
                    render_sha256=sha,
                )

            sg_reward = compute_scene_graph_reward(scene_graph, target_objects) if execution_ok else 0.0
            bb_reward = compute_bbox_reward(scene_graph, target_bbox_bounds) if execution_ok else 0.0
            vis_reward, vis_active = (
                compute_visual_diff_reward(scene_graph, reference_render_path)
                if execution_ok
                else (0.0, False)
            )
            total = _combine_rewards(
                execution_ok=execution_ok,
                scene_graph_reward=sg_reward,
                bbox_reward=bb_reward,
                visual_diff_reward=vis_reward,
                visual_active=vis_active,
            )
            return BlenderEvalResult(
                execution_ok=execution_ok,
                returncode=proc.returncode,
                stdout=proc.stdout,
                stderr=proc.stderr,
                scene_graph=scene_graph,
                scene_graph_reward=sg_reward,
                bbox_reward=bb_reward,
                visual_diff_reward=vis_reward,
                total_reward=total,
                duration_ms=round((time.perf_counter() - started_at) * 1000.0, 3),
                mode="headless_blender",
            )

    def _run_dry_run_simulator(
        self,
        *,
        script: str,
        target_objects: Sequence[str],
        target_bbox_bounds: Any,
        reference_render_path: Path | None,
        started_at: float,
    ) -> BlenderEvalResult:
        sim = _DryRunBpySimulator()
        scene_graph = sim.run(script)
        sg_reward = compute_scene_graph_reward(scene_graph, target_objects)
        bb_reward = compute_bbox_reward(scene_graph, target_bbox_bounds)
        vis_reward, vis_active = compute_visual_diff_reward(scene_graph, reference_render_path)
        total = _combine_rewards(
            execution_ok=True,
            scene_graph_reward=sg_reward,
            bbox_reward=bb_reward,
            visual_diff_reward=vis_reward,
            visual_active=vis_active,
        )
        return BlenderEvalResult(
            execution_ok=True,
            returncode=0,
            stdout="\n".join(sim.stdout_lines),
            stderr="",
            scene_graph=scene_graph,
            scene_graph_reward=sg_reward,
            bbox_reward=bb_reward,
            visual_diff_reward=vis_reward,
            total_reward=total,
            duration_ms=round((time.perf_counter() - started_at) * 1000.0, 3),
            mode="dry_run_simulator",
        )

    def generate_synthetic_pair(
        self,
        prompt: str,
        start_script: str,
        goal_script: str,
        out_dir: Path,
        *,
        target_objects: Sequence[str] = (),
        target_bbox_bounds: Any = None,
        timeout_s: float = 30.0,
        allow_dry_run: bool = True,
        force_dry_run: bool = False,
        jsonl_filename: str = "trajectories.jsonl",
    ) -> dict[str, Any]:
        """Execute start/goal scripts and append a JSONL training pair to out_dir."""
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        before_render_target = out_dir / "before.png"
        after_render_target = out_dir / "after.png"

        before_res = self.evaluate_script(
            start_script,
            timeout_s=timeout_s,
            allow_dry_run=allow_dry_run,
            force_dry_run=force_dry_run,
            render_path=before_render_target,
        )
        after_res = self.evaluate_script(
            goal_script,
            target_objects=target_objects,
            target_bbox_bounds=target_bbox_bounds,
            timeout_s=timeout_s,
            allow_dry_run=allow_dry_run,
            force_dry_run=force_dry_run,
            render_path=after_render_target,
        )

        before_scene = before_res.scene_graph.to_dict() if before_res.scene_graph else None
        after_scene = after_res.scene_graph.to_dict() if after_res.scene_graph else None
        before_render = (
            str(before_res.scene_graph.render_path)
            if before_res.scene_graph and before_res.scene_graph.render_path is not None
            else None
        )
        after_render = (
            str(after_res.scene_graph.render_path)
            if after_res.scene_graph and after_res.scene_graph.render_path is not None
            else None
        )

        record: dict[str, Any] = {
            "prompt": prompt,
            "start_script": start_script,
            "goal_script": goal_script,
            "before_scene": before_scene,
            "after_scene": after_scene,
            "before_render": before_render,
            "after_render": after_render,
            "reward": after_res.total_reward,
            "mode": after_res.mode,
            "execution_ok": before_res.execution_ok and after_res.execution_ok,
        }

        jsonl_path = out_dir / jsonl_filename
        with jsonl_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, sort_keys=True) + "\n")
        return record

    def to_soma_eval_report(
        self,
        results: list[BlenderEvalResult],
        suite_name: str = "blender_forge_rl",
        *,
        model: str = "default",
        pass_threshold: float = 0.5,
    ) -> dict[str, Any]:
        """Format evaluation results as a soma.eval_report/0.1 JSON document."""
        n = len(results)
        if n > 0:
            pass_rate = sum(
                1.0 for r in results if r.execution_ok and r.total_reward >= pass_threshold
            ) / float(n)
            mean_reward = sum(r.total_reward for r in results) / float(n)
            mean_sg = sum(r.scene_graph_reward for r in results) / float(n)
            mean_bbox = sum(r.bbox_reward for r in results) / float(n)
            mean_vis = sum(r.visual_diff_reward for r in results) / float(n)
            exec_ok_rate = sum(1.0 for r in results if r.execution_ok) / float(n)
            sandbox_kind = results[0].mode
        else:
            pass_rate = 0.0
            mean_reward = 0.0
            mean_sg = 0.0
            mean_bbox = 0.0
            mean_vis = 0.0
            exec_ok_rate = 0.0
            sandbox_kind = "headless_blender" if self.blender_bin is not None else "dry_run_simulator"

        now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        digest_payload = json.dumps(
            {
                "suite": suite_name,
                "tasks": [
                    {
                        "execution_ok": r.execution_ok,
                        "total_reward": r.total_reward,
                        "mode": r.mode,
                    }
                    for r in results
                ],
            },
            sort_keys=True,
        ).encode("utf-8")
        suite_hash = f"blake3:{_blake3_hex(digest_payload)}"

        tasks_payload = [
            {
                "id": f"task-{idx:03d}",
                "score": round(max(0.0, min(1.0, float(r.total_reward))), 6),
                "kind": r.mode,
                "failure": (
                    None
                    if r.execution_ok
                    else (
                        r.stderr.strip().splitlines()[-1]
                        if r.stderr.strip()
                        else f"returncode:{r.returncode}"
                    )
                ),
                "duration_s": round(max(0.0, float(r.duration_ms) / 1000.0), 6),
            }
            for idx, r in enumerate(results)
        ]

        sys_os = platform.system().lower()
        if sys_os == "darwin":
            sys_os = "macos"

        return {
            "schema": "soma.eval_report/0.1",
            "suite": {
                "id": suite_name,
                "version": "0.1.0",
                "hash": suite_hash,
                "visibility": "public",
                "tasks": n,
            },
            "target": {
                "model": model,
            },
            "environment": {
                "runner": "mlx-recover/blender_sandbox 0.1.0",
                "os": sys_os,
                "arch": platform.machine(),
                "sandbox": {
                    "kind": sandbox_kind,
                    "network": False,
                },
            },
            "metrics": {
                "pass_rate": round(pass_rate, 6),
                "mean_reward": round(mean_reward, 6),
                "scene_graph_reward": round(mean_sg, 6),
                "bbox_reward": round(mean_bbox, 6),
                "visual_diff_reward": round(mean_vis, 6),
                "execution_ok_rate": round(exec_ok_rate, 6),
            },
            "tasks": tasks_payload,
            "started_at": now_iso,
            "finished_at": now_iso,
        }

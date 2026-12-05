# SPDX-License-Identifier: Apache-2.0
"""Task loading, validation and digests."""
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from . import TASK_SCHEMA
from .hashing import hash_bytes, hash_json

KINDS = {"bugfix", "implement", "compile_fix", "re"}
VERIFIERS = {"cargo_test", "cargo_check", "qemu"}


class TaskError(Exception):
    pass


@dataclass
class Task:
    dir: Path
    id: str
    kind: str
    title: str
    editable: list
    context: list
    verify: dict
    source: dict
    domains: list = field(default_factory=list)

    @property
    def workspace(self):
        return self.dir / "workspace"

    @property
    def hidden(self):
        return self.dir / "hidden"

    @property
    def solution(self):
        return self.dir / "solution"

    def prompt_text(self):
        return (self.dir / "prompt.md").read_text()

    def digest(self):
        return dir_digest(self.dir)


def dir_digest(root: Path) -> str:
    entries = []
    for p in sorted(x for x in root.rglob("*") if x.is_file()):
        rel = p.relative_to(root).as_posix()
        if rel.startswith("workspace/target/") or "__pycache__" in rel:
            continue
        entries.append({"path": rel, "hash": hash_bytes(p.read_bytes())})
    return hash_json(entries)


def _safe_rel(p: str) -> bool:
    pp = Path(p)
    return not pp.is_absolute() and ".." not in pp.parts and p != ""


def load_task(d: Path) -> Task:
    f = d / "task.toml"
    if not f.is_file():
        raise TaskError(f"{d}: no task.toml")
    t = tomllib.loads(f.read_text())
    if t.get("schema") != TASK_SCHEMA:
        raise TaskError(f"{d}: schema must be {TASK_SCHEMA}")
    for k in ("id", "kind", "title", "editable", "verify"):
        if k not in t:
            raise TaskError(f"{d}: missing '{k}'")
    if t["id"] != d.name:
        raise TaskError(f"{d}: id '{t['id']}' must equal directory name")
    if t["kind"] not in KINDS:
        raise TaskError(f"{d}: kind must be one of {sorted(KINDS)}")
    v = t["verify"]
    if v.get("type") not in VERIFIERS:
        raise TaskError(f"{d}: verify.type must be one of {sorted(VERIFIERS)}")
    if not t["editable"]:
        raise TaskError(f"{d}: editable is empty")
    for p in list(t["editable"]) + list(t.get("context", [])):
        if not _safe_rel(p):
            raise TaskError(f"{d}: unsafe path {p!r}")
        if not (d / "workspace" / p).is_file():
            raise TaskError(f"{d}: workspace/{p} does not exist")
    for p in (v.get("append") or {}):
        if p not in t["editable"]:
            raise TaskError(f"{d}: verify.append target {p} must be editable")
    if not (d / "prompt.md").is_file():
        raise TaskError(f"{d}: no prompt.md")
    return Task(d, t["id"], t["kind"], t["title"], list(t["editable"]), list(t.get("context", [])),
                v, t.get("source", {}), list(t.get("domains", [])))


def load_suite(root: Path, only=None):
    """Load every task under root (one directory per task), sorted by id."""
    tasks = []
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        if (d / "task.toml").is_file():
            t = load_task(d)
            if only and not any(o in t.id for o in only):
                continue
            tasks.append(t)
    ids = [t.id for t in tasks]
    if len(ids) != len(set(ids)):
        raise TaskError("duplicate task ids")
    return tasks


def suite_digest(tasks) -> str:
    return hash_json([{"id": t.id, "hash": t.digest()} for t in sorted(tasks, key=lambda t: t.id)])

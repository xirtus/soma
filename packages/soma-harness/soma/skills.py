# SPDX-License-Identifier: GPL-3.0-or-later
"""Skills store: procedural memory as plain files the model and the human can both edit.

skills/<name>/SKILL.md with a small front-matter block (name, description, tags). Usage counts and
outcomes are kept in skills/usage.jsonl so skills that keep failing can be found and retired.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from .util import append_jsonl, atomic_write, now, read_jsonl

_NAME = re.compile(r"^[a-z0-9][a-z0-9-]{0,63}$")
_WORD = re.compile(r"[a-z0-9_]+")


@dataclass
class Skill:
    name: str
    description: str
    body: str
    tags: list[str] = field(default_factory=list)

    def render(self) -> str:
        tags = ", ".join(self.tags)
        return f"---\nname: {self.name}\ndescription: {self.description}\ntags: [{tags}]\n---\n\n{self.body.strip()}\n"


def _parse(text: str, fallback_name: str) -> Skill:
    meta, body = {}, text
    if text.startswith("---\n") and "\n---" in text[4:]:
        head, body = text[4:].split("\n---", 1)
        for line in head.splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                meta[k.strip()] = v.strip()
    tags = [t.strip() for t in meta.get("tags", "").strip("[]").split(",") if t.strip()]
    return Skill(meta.get("name", fallback_name), meta.get("description", ""), body.strip(), tags)


class SkillStore:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def add(self, skill: Skill, *, overwrite: bool = False) -> Path:
        if not _NAME.match(skill.name):
            raise ValueError(f"bad skill name {skill.name!r}")
        if "\n" in skill.description:
            raise ValueError("description must be one line")
        d = self.root / skill.name
        if d.exists() and not overwrite:
            raise FileExistsError(f"skill {skill.name} exists")
        d.mkdir(exist_ok=True)
        atomic_write(d / "SKILL.md", skill.render())
        return d / "SKILL.md"

    def get(self, name: str) -> Skill:
        return _parse((self.root / name / "SKILL.md").read_text("utf-8"), name)

    def list(self) -> list[Skill]:
        return [self.get(p.parent.name) for p in sorted(self.root.glob("*/SKILL.md"))]

    def search(self, query: str, limit: int = 3) -> list[Skill]:
        """Keyword overlap against name, tags and description. Good enough until there is an embedder."""
        q = set(_WORD.findall(query.lower()))
        scored = []
        for s in self.list():
            hay = set(_WORD.findall(f"{s.name.replace('-', ' ')} {' '.join(s.tags)} {s.description}".lower()))
            tagset = {t.lower() for t in s.tags}
            score = len(q & hay) + len(q & tagset)
            if score:
                scored.append((score, s))
        scored.sort(key=lambda t: (-t[0], t[1].name))
        return [s for _, s in scored[:limit]]

    def record_use(self, name: str, *, passed: bool | None = None, session: str = "") -> None:
        append_jsonl(self.root / "usage.jsonl", {"ts": now(), "skill": name, "passed": passed, "session": session})

    def stats(self) -> dict[str, dict]:
        out: dict[str, dict] = {}
        for r in read_jsonl(self.root / "usage.jsonl"):
            s = out.setdefault(r["skill"], {"uses": 0, "passed": 0, "failed": 0})
            s["uses"] += 1
            if r.get("passed") is True:
                s["passed"] += 1
            elif r.get("passed") is False:
                s["failed"] += 1
        return out

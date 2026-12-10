# SPDX-License-Identifier: GPL-3.0-or-later
"""Resolve the crafts of an epoch to verified directories, and pick which to mount for a prompt."""
from __future__ import annotations

import json
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import soma_contract as sc

from .bundle import Bundle


@dataclass(frozen=True)
class MountedCraft:
    name: str
    version: str
    hash: str
    path: Path
    mount: str  # "always" | "on_demand"
    doc: dict

    @property
    def kind(self) -> str:
        return self.doc["kind"]

    @property
    def weights(self) -> list[Path]:
        return [self.path / f["path"] for f in self.doc["files"] if f.get("role") == "weights" or f["path"].endswith(".safetensors")]

    @property
    def adapter_dir(self) -> Path:
        """Directory holding the adapter weights (what mlx-lm calls the adapter path)."""
        w = self.weights
        return w[0].parent if w else self.path


def load_crafts(bundle: Bundle, epoch: dict | None = None, *, verify: bool = True) -> list[MountedCraft]:
    """Every craft of the epoch, checked against its hash and the epoch's base. Fails closed."""
    epoch = epoch or bundle.active()
    out = []
    for ref in epoch.get("crafts", []):
        d = bundle.craft_dir(ref)
        if verify:
            doc = sc.verify_craft_dir(d, expect_hash=ref["hash"], base_hash=epoch["spine"]["hash"])
        else:
            doc = sc.load(d / "craft.toml", "craft")
        out.append(MountedCraft(ref["name"], ref["version"], ref["hash"], d, ref.get("mount", "on_demand"), doc))
    return out


_WORD = re.compile(r"[A-Za-z0-9_#+.:-]+")


def load_trigger_vec(craft: MountedCraft) -> list[float] | None:
    """Load `router.trigger_vec` (JSON float list) relative to `craft.path`, if present."""
    rel = craft.doc.get("router", {}).get("trigger_vec")
    if not rel:
        return None
    p = craft.path / rel
    if not p.is_file():
        return None
    try:
        data = json.loads(p.read_text("utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, list) or not data:
        return None
    try:
        return [float(x) for x in data]
    except (TypeError, ValueError):
        return None


def _cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(float(x) * float(y) for x, y in zip(a, b))
    na = math.sqrt(sum(float(x) * float(x) for x in a))
    nb = math.sqrt(sum(float(y) * float(y) for y in b))
    if na <= 0.0 or nb <= 0.0:
        return 0.0
    return dot / (na * nb)


class CraftRouter:
    """Hard routing by keywords, domains, and optional embedding trigger vectors.

    `always` crafts are always selected. An `on_demand` craft is selected when the prompt hits one of
    its keywords, domains, or positive cosine similarity against `router.trigger_vec` when `prompt_vec`
    is supplied. Within an exclusive group only the best-scoring craft is kept.
    """

    def __init__(self, crafts: list[MountedCraft], *, max_on_demand: int = 4):
        self.crafts = crafts
        self.max_on_demand = max_on_demand

    @staticmethod
    def score(
        craft: MountedCraft,
        prompt: str,
        domains: set[str],
        *,
        prompt_vec: list[float] | None = None,
    ) -> float:
        r = craft.doc.get("router", {})
        text = prompt.lower()
        words = {w.lower() for w in _WORD.findall(prompt)}
        s = 0.0
        for kw in r.get("keywords", []):
            k = kw.lower()
            if k in words or (len(k) > 3 and k in text):
                s += 1.0
        for d in r.get("domains", []):
            if d.lower() in domains or d.lower() in words:
                s += 2.0
        if prompt_vec is not None:
            tvec = load_trigger_vec(craft)
            if tvec is not None and len(tvec) == len(prompt_vec):
                cos = _cosine_similarity(prompt_vec, tvec)
                if cos > 0.0:
                    s += cos * 2.0
        return s

    def select(
        self,
        prompt: str,
        domains: set[str] | list[str] = (),
        *,
        prompt_vec: list[float] | None = None,
    ) -> list[MountedCraft]:
        doms = {d.lower() for d in domains}
        scored = []
        for c in self.crafts:
            if c.mount == "always":
                scored.append((float("inf"), c))
            else:
                s = self.score(c, prompt, doms, prompt_vec=prompt_vec)
                if s > 0:
                    scored.append((s, c))
        scored.sort(key=lambda t: (-t[0], t[1].name))
        picked, groups, on_demand = [], set(), 0
        for s, c in scored:
            g = c.doc.get("router", {}).get("exclusive_group")
            if g and g in groups:
                continue
            if c.mount != "always":
                if on_demand >= self.max_on_demand:
                    continue
                on_demand += 1
            if g:
                groups.add(g)
            picked.append(c)
        return picked

# SPDX-License-Identifier: GPL-3.0-or-later
"""Handbooks: exact reference data read from disk at use time, never trained into weights.

v0.1 has no handbook schema. A handbook is a directory of .json, .toml and .md/.txt files whose
tree hash is pinned by the epoch. Structured files are addressed by dotted key; text is searched.
"""
from __future__ import annotations

import json
import tomllib
from pathlib import Path

import soma_contract as sc

from .bundle import Bundle, BundleError


class Handbook:
    def __init__(self, name: str, path: Path, expect_hash: str | None = None):
        self.name, self.path = name, Path(path)
        if expect_hash and sc.tree_hash(self.path) != expect_hash:
            raise BundleError(f"handbook {name} does not match its hash")
        self.tables: dict[str, object] = {}
        self.texts: dict[str, str] = {}
        for p in sorted(self.path.rglob("*")):
            if not p.is_file() or any(part.startswith(".") for part in p.relative_to(self.path).parts):
                continue
            key = p.relative_to(self.path).with_suffix("").as_posix().replace("/", ".")
            if p.suffix == ".json":
                self.tables[key] = json.loads(p.read_text("utf-8"))
            elif p.suffix == ".toml":
                self.tables[key] = tomllib.loads(p.read_text("utf-8"))
            elif p.suffix in (".md", ".txt"):
                self.texts[key] = p.read_text("utf-8")

    def get(self, key: str, default=None):
        """Exact lookup: '<file>.<key>.<key>', e.g. 'sysv.registers.rdi.width'."""
        parts = key.split(".")
        for i in range(len(parts), 0, -1):
            cur = self.tables.get(".".join(parts[:i]))
            if cur is None:
                continue
            for part in parts[i:]:
                if isinstance(cur, dict) and part in cur:
                    cur = cur[part]
                elif isinstance(cur, list) and part.isdigit() and int(part) < len(cur):
                    cur = cur[int(part)]
                else:
                    cur = None
                    break
            if cur is not None:
                return cur
        return default

    def search(self, term: str, limit: int = 5) -> list[tuple[str, str]]:
        """Case-insensitive search over leaf keys, leaf values and text lines. Returns (key, value) pairs."""
        t = term.lower()
        hits: list[tuple[str, str]] = []

        def walk(prefix: str, v):
            if len(hits) >= limit:
                return
            if isinstance(v, dict):
                for k, x in v.items():
                    walk(f"{prefix}.{k}", x)
            elif isinstance(v, list):
                for i, x in enumerate(v):
                    walk(f"{prefix}.{i}", x)
            elif t in prefix.lower() or t in str(v).lower():
                hits.append((prefix, str(v)))

        for k, v in self.tables.items():
            walk(k, v)
        for k, text in self.texts.items():
            for n, line in enumerate(text.splitlines(), 1):
                if len(hits) >= limit:
                    break
                if t in line.lower():
                    hits.append((f"{k}:{n}", line.strip()))
        return hits[:limit]


def load_handbooks(bundle: Bundle, epoch: dict | None = None) -> list[Handbook]:
    epoch = epoch or bundle.active()
    return [Handbook(r["name"], bundle.handbook_dir(r), r["hash"]) for r in epoch.get("handbooks", [])]


def handbook_ref(name: str, version: str, path: Path, bundle_root: Path) -> dict:
    """Epoch reference for a handbook directory that already sits inside the bundle."""
    return {"name": name, "version": version, "hash": sc.tree_hash(path), "path": Path(path).relative_to(bundle_root).as_posix()}

# SPDX-License-Identifier: GPL-3.0-or-later
"""Phylogenetic Lineage Graph & Provenance Auditor for ``.soma`` bundles.

Inspects all epochs (``epochs/epoch_*.toml``), all crafts (``crafts/*/craft.toml``,
including ``provenance.parents``, ``provenance.rebased_from``, and ``[ext.epigenetics]``),
and all receipts (``receipts/*.json``) to construct a directed acyclic provenance graph,
verify parent-hash chains and acyclicity, trace multi-generation craft ancestry, diff
epochs, and emit a deterministic BLAKE3 Merkle provenance document.
"""
from __future__ import annotations

import json
import tomllib
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import soma_contract as sc

from .bundle import Bundle
from .util import atomic_write

LINEAGE_SCHEMA = "soma.lineage/0.1"


@dataclass
class EpochNode:
    """Parsed epoch record in the lineage graph."""

    epoch: int
    content_hash: str
    parent: int | None
    parent_hash: str | None
    created_at: str
    reason: str
    spine: dict[str, Any]
    crafts: list[dict[str, Any]] = field(default_factory=list)
    handbooks: list[dict[str, Any]] = field(default_factory=list)
    receipts: list[dict[str, Any]] = field(default_factory=list)
    scores: dict[str, float] = field(default_factory=dict)
    ext: dict[str, Any] = field(default_factory=dict)
    path: str = ""
    doc: dict[str, Any] = field(default_factory=dict)


@dataclass
class CraftNode:
    """Parsed craft record in the lineage graph."""

    hash: str
    name: str
    version: str
    kind: str
    base_hash: str
    created_at: str
    path: str
    provenance: dict[str, Any] = field(default_factory=dict)
    epigenetics: dict[str, Any] | None = None
    receipt_hashes: list[str] = field(default_factory=list)
    doc: dict[str, Any] = field(default_factory=dict)


@dataclass
class ReceiptNode:
    """Parsed verification receipt record in the lineage graph."""

    hash: str
    subject_hash: str
    subject_name: str
    subject_version: str
    base_hash: str
    suite: str
    level: str
    passed: bool
    primary_metric: str
    baseline: dict[str, float] = field(default_factory=dict)
    candidate: dict[str, float] = field(default_factory=dict)
    issued_at: str = ""
    path: str = ""
    doc: dict[str, Any] = field(default_factory=dict)


def _load_toml_raw(path: Path) -> dict[str, Any]:
    return tomllib.loads(path.read_text("utf-8"))


def _load_json_raw(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text("utf-8"))


class LineageGraph:
    """Directed acyclic provenance graph over a ``.soma`` bundle's evolutionary history."""

    def __init__(
        self,
        *,
        bundle_root: Path,
        bundle_name: str = "",
        active_epoch: int | None = None,
        active_epoch_hash: str | None = None,
        epochs: dict[int, EpochNode] | None = None,
        crafts: dict[str, CraftNode] | None = None,
        receipts: dict[str, ReceiptNode] | None = None,
        edges: list[dict[str, Any]] | None = None,
    ) -> None:
        self.bundle_root = Path(bundle_root)
        self.bundle_name = bundle_name
        self.active_epoch = active_epoch
        self.active_epoch_hash = active_epoch_hash
        self.epochs: dict[int, EpochNode] = dict(epochs or {})
        self.crafts: dict[str, CraftNode] = dict(crafts or {})
        self.receipts: dict[str, ReceiptNode] = dict(receipts or {})
        self.edges: list[dict[str, Any]] = list(edges or [])

    # ------------------------------------------------------------------ construction

    @classmethod
    def build_from_bundle(cls, bundle: Bundle | str | Path) -> "LineageGraph":
        """Inspect a ``.soma`` bundle and build its complete provenance graph."""
        if not isinstance(bundle, Bundle):
            bundle = Bundle(bundle)
        root = bundle.root

        bundle_name = ""
        active_epoch: int | None = None
        active_epoch_hash: str | None = None
        manifest_path = root / "manifest.toml"
        if manifest_path.is_file():
            m_doc = _load_toml_raw(manifest_path)
            bundle_name = str(m_doc.get("bundle", ""))
            if "active_epoch" in m_doc:
                active_epoch = int(m_doc["active_epoch"])
            active_epoch_hash = m_doc.get("active_epoch_hash")

        # 1. Inspect all epochs/epoch_*.toml
        epochs: dict[int, EpochNode] = {}
        epochs_dir = root / "epochs"
        if epochs_dir.is_dir():
            epoch_files = sorted(
                epochs_dir.glob("epoch_*.toml"),
                key=lambda p: (int(p.stem.split("_")[1]) if p.stem.split("_")[1].isdigit() else -1, p.name),
            )
            for ep_path in epoch_files:
                doc = _load_toml_raw(ep_path)
                ep_num = int(doc["epoch"])
                raw_scores = doc.get("scores", {})
                scores = {str(k): float(v) for k, v in raw_scores.items()} if isinstance(raw_scores, dict) else {}
                node = EpochNode(
                    epoch=ep_num,
                    content_hash=sc.content_hash(doc),
                    parent=int(doc["parent"]) if "parent" in doc and doc["parent"] is not None else None,
                    parent_hash=doc.get("parent_hash"),
                    created_at=str(doc.get("created_at", "")),
                    reason=str(doc.get("reason", "")),
                    spine=dict(doc.get("spine", {})),
                    crafts=[dict(r) for r in doc.get("crafts", [])],
                    handbooks=[dict(r) for r in doc.get("handbooks", [])],
                    receipts=[dict(r) for r in doc.get("receipts", [])],
                    scores=scores,
                    ext=dict(doc.get("ext", {})) if isinstance(doc.get("ext"), dict) else {},
                    path=ep_path.relative_to(root).as_posix(),
                    doc=doc,
                )
                epochs[ep_num] = node

        # 2. Discover craft directories (crafts/*/craft.toml plus any custom epoch craft paths)
        craft_dirs: list[Path] = []
        seen_dirs: set[Path] = set()
        crafts_root = root / "crafts"
        if crafts_root.is_dir():
            for craft_toml in sorted(crafts_root.glob("*/craft.toml")):
                cdir = craft_toml.parent.resolve()
                if cdir not in seen_dirs:
                    seen_dirs.add(cdir)
                    craft_dirs.append(craft_toml.parent)

        for ep in epochs.values():
            for ref in ep.crafts:
                cdir = bundle.craft_dir(ref)
                if (cdir / "craft.toml").is_file() and cdir.resolve() not in seen_dirs:
                    seen_dirs.add(cdir.resolve())
                    craft_dirs.append(cdir)

        # 3. Parse crafts and their receipts
        crafts: dict[str, CraftNode] = {}
        receipts: dict[str, ReceiptNode] = {}

        def _ingest_receipt(rpath: Path) -> str:
            rdoc = _load_json_raw(rpath)
            rhash = sc.content_hash(rdoc)
            if rhash not in receipts:
                suite_obj = rdoc.get("suite", {})
                suite_str = (
                    f"{suite_obj.get('id', '')}@{suite_obj.get('version', '')}"
                    if isinstance(suite_obj, dict)
                    else str(suite_obj)
                )
                res = rdoc.get("results", {})
                gate = rdoc.get("gate", {})
                subj = rdoc.get("subject", {})
                receipts[rhash] = ReceiptNode(
                    hash=rhash,
                    subject_hash=str(subj.get("hash", "")),
                    subject_name=str(subj.get("name", "")),
                    subject_version=str(subj.get("version", "")),
                    base_hash=str(rdoc.get("base", {}).get("hash", "")),
                    suite=suite_str,
                    level=str(rdoc.get("attestation", {}).get("level", "")),
                    passed=bool(gate.get("passed", False)),
                    primary_metric=str(res.get("primary_metric", "")),
                    baseline={str(k): float(v) for k, v in res.get("baseline", {}).items()},
                    candidate={str(k): float(v) for k, v in res.get("candidate", {}).items()},
                    issued_at=str(rdoc.get("issued_at", "")),
                    path=rpath.relative_to(root).as_posix(),
                    doc=rdoc,
                )
            return rhash

        for cdir in sorted(craft_dirs, key=lambda p: p.as_posix()):
            doc = _load_toml_raw(cdir / "craft.toml")
            chash = sc.content_hash(doc)
            prov = dict(doc.get("provenance", {})) if isinstance(doc.get("provenance"), dict) else {}
            ext = doc.get("ext", {})
            epi = dict(ext["epigenetics"]) if isinstance(ext, dict) and isinstance(ext.get("epigenetics"), dict) else None

            c_receipt_hashes: list[str] = []
            rdir = cdir / "receipts"
            if rdir.is_dir():
                for rpath in sorted(rdir.glob("*.json")):
                    rhash = _ingest_receipt(rpath)
                    if rhash not in c_receipt_hashes:
                        c_receipt_hashes.append(rhash)

            crafts[chash] = CraftNode(
                hash=chash,
                name=str(doc.get("name", "")),
                version=str(doc.get("version", "")),
                kind=str(doc.get("kind", "")),
                base_hash=str(doc.get("base", {}).get("hash", "")),
                created_at=str(doc.get("created_at", "")),
                path=cdir.relative_to(root).as_posix(),
                provenance=prov,
                epigenetics=epi,
                receipt_hashes=sorted(c_receipt_hashes),
                doc=doc,
            )

        # Also inspect any top-level receipts/*.json if present
        top_receipts_dir = root / "receipts"
        if top_receipts_dir.is_dir():
            for rpath in sorted(top_receipts_dir.glob("*.json")):
                rhash = _ingest_receipt(rpath)
                rnode = receipts[rhash]
                if rnode.subject_hash in crafts and rhash not in crafts[rnode.subject_hash].receipt_hashes:
                    crafts[rnode.subject_hash].receipt_hashes.append(rhash)
                    crafts[rnode.subject_hash].receipt_hashes.sort()

        # 4. Build directed provenance edges
        edges: list[dict[str, Any]] = []
        for ep_num in sorted(epochs):
            ep = epochs[ep_num]
            ep_id = f"epoch:{ep.epoch}"
            if ep.parent is not None:
                edges.append({
                    "from": ep_id,
                    "to": f"epoch:{ep.parent}",
                    "relation": "epoch_parent",
                    "parent_hash": ep.parent_hash,
                })
            for ref in sorted(ep.crafts, key=lambda r: (r.get("name", ""), r.get("version", ""), r.get("hash", ""))):
                edges.append({
                    "from": ep_id,
                    "to": f"craft:{ref['hash']}",
                    "relation": "epoch_craft",
                })

        for chash in sorted(crafts):
            c = crafts[chash]
            cid = f"craft:{chash}"
            for p in c.provenance.get("parents", []):
                if isinstance(p, dict) and "hash" in p:
                    edges.append({
                        "from": cid,
                        "to": f"craft:{p['hash']}",
                        "relation": "craft_parent",
                    })
            rebased = c.provenance.get("rebased_from")
            if isinstance(rebased, dict) and "craft" in rebased:
                edges.append({
                    "from": cid,
                    "to": f"craft:{rebased['craft']}",
                    "relation": "craft_rebased_from",
                })
            for rhash in c.receipt_hashes:
                edges.append({
                    "from": cid,
                    "to": f"receipt:{rhash}",
                    "relation": "craft_receipt",
                })

        edges.sort(key=lambda e: (e["relation"], e["from"], e["to"]))

        return cls(
            bundle_root=root,
            bundle_name=bundle_name,
            active_epoch=active_epoch,
            active_epoch_hash=active_epoch_hash,
            epochs=epochs,
            crafts=crafts,
            receipts=receipts,
            edges=edges,
        )

    # ------------------------------------------------------------------ verification

    def verify_acyclic_and_linked(self) -> tuple[bool, list[str]]:
        """Verify every epoch's ``parent_hash`` matches its parent's content hash and detect cycles."""
        errors: list[str] = []

        # 1. Verify epoch parent links and hashes
        for ep_num in sorted(self.epochs):
            ep = self.epochs[ep_num]
            if ep.parent is None:
                if ep.parent_hash is not None:
                    errors.append(f"epoch {ep_num}: parent_hash is set without parent")
                continue

            if not ep.parent_hash:
                errors.append(f"epoch {ep_num}: missing parent_hash for parent epoch {ep.parent}")
            if ep.parent not in self.epochs:
                errors.append(f"epoch {ep_num}: missing parent epoch {ep.parent}")
                continue

            expected_hash = self.epochs[ep.parent].content_hash
            if ep.parent_hash != expected_hash:
                errors.append(
                    f"epoch {ep_num}: parent_hash mismatch for parent epoch {ep.parent} "
                    f"(expected {expected_hash}, got {ep.parent_hash})"
                )

        # 2. Detect cycles in the epoch parent graph (3-color DFS: 0=unvisited, 1=visiting, 2=done)
        epoch_state: dict[int, int] = {}
        reported_epoch_cycles: set[int] = set()

        for start in sorted(self.epochs):
            if epoch_state.get(start, 0) != 0:
                continue
            path_stack: list[int] = []
            cur: int | None = start
            while cur is not None and cur in self.epochs:
                st = epoch_state.get(cur, 0)
                if st == 1:
                    cycle_start = path_stack.index(cur)
                    cycle_nodes = path_stack[cycle_start:]
                    key = min(cycle_nodes)
                    if key not in reported_epoch_cycles:
                        reported_epoch_cycles.add(key)
                        chain = " -> ".join(str(n) for n in cycle_nodes + [cur])
                        errors.append(f"epoch cycle detected: {chain}")
                    break
                if st == 2:
                    break
                epoch_state[cur] = 1
                path_stack.append(cur)
                cur = self.epochs[cur].parent
            for node in path_stack:
                epoch_state[node] = 2

        # 3. Detect cycles in the craft provenance graph
        craft_state: dict[str, int] = {}
        reported_craft_cycles: set[str] = set()

        def _craft_parents(chash: str) -> list[str]:
            node = self.crafts.get(chash)
            if node is None:
                return []
            out: list[str] = []
            for p in node.provenance.get("parents", []):
                if isinstance(p, dict) and p.get("hash"):
                    out.append(str(p["hash"]))
            rebased = node.provenance.get("rebased_from")
            if isinstance(rebased, dict) and rebased.get("craft"):
                out.append(str(rebased["craft"]))
            return out

        def _dfs_craft(chash: str, stack: list[str]) -> None:
            craft_state[chash] = 1
            stack.append(chash)
            for parent_hash in _craft_parents(chash):
                st = craft_state.get(parent_hash, 0)
                if st == 1:
                    idx = stack.index(parent_hash)
                    cycle_nodes = stack[idx:]
                    key = min(cycle_nodes)
                    if key not in reported_craft_cycles:
                        reported_craft_cycles.add(key)
                        errors.append(f"craft provenance cycle detected involving {parent_hash}")
                elif st == 0 and parent_hash in self.crafts:
                    _dfs_craft(parent_hash, stack)
            stack.pop()
            craft_state[chash] = 2

        for chash in sorted(self.crafts):
            if craft_state.get(chash, 0) == 0:
                _dfs_craft(chash, [])

        return len(errors) == 0, errors

    # ------------------------------------------------------------------ ancestry

    def trace_craft_ancestry(self, craft_hash: str) -> list[dict[str, Any]]:
        """Walk ``provenance.parents`` and ``provenance.rebased_from`` recursively.

        Returns a breadth-first list of ancestor records ordered by increasing depth.
        """
        if craft_hash not in self.crafts:
            return []

        ancestry: list[dict[str, Any]] = []
        visited: set[str] = {craft_hash}
        queue: deque[tuple[str, int]] = deque([(craft_hash, 0)])

        while queue:
            current_hash, depth = queue.popleft()
            node = self.crafts.get(current_hash)
            if node is None:
                continue

            next_refs: list[tuple[str, str, dict[str, Any]]] = []
            for p in node.provenance.get("parents", []):
                if isinstance(p, dict) and p.get("hash"):
                    next_refs.append(("parent", str(p["hash"]), p))

            rebased = node.provenance.get("rebased_from")
            if isinstance(rebased, dict) and rebased.get("craft"):
                next_refs.append(("rebased_from", str(rebased["craft"]), rebased))

            for relation, parent_hash, ref in next_refs:
                if parent_hash in visited:
                    continue
                visited.add(parent_hash)

                parent_node = self.crafts.get(parent_hash)
                if parent_node is not None:
                    entry: dict[str, Any] = {
                        "hash": parent_hash,
                        "name": parent_node.name,
                        "version": parent_node.version,
                        "kind": parent_node.kind,
                        "base_hash": parent_node.base_hash,
                        "relation": relation,
                        "child_hash": current_hash,
                        "depth": depth + 1,
                        "method": parent_node.provenance.get("method"),
                        "epigenetics": parent_node.epigenetics,
                        "in_bundle": True,
                    }
                    queue.append((parent_hash, depth + 1))
                else:
                    entry = {
                        "hash": parent_hash,
                        "name": ref.get("name"),
                        "version": ref.get("version"),
                        "kind": None,
                        "base_hash": ref.get("base"),
                        "relation": relation,
                        "child_hash": current_hash,
                        "depth": depth + 1,
                        "method": None,
                        "epigenetics": None,
                        "in_bundle": False,
                    }
                ancestry.append(entry)

        return ancestry

    # ------------------------------------------------------------------ epoch diff

    def diff_epochs(self, epoch_a: int, epoch_b: int) -> dict[str, Any]:
        """Compute exact craft, handbook, and score differences from ``epoch_a`` to ``epoch_b``."""
        if epoch_a not in self.epochs:
            raise KeyError(f"epoch {epoch_a} not found in lineage graph")
        if epoch_b not in self.epochs:
            raise KeyError(f"epoch {epoch_b} not found in lineage graph")

        ep_a = self.epochs[epoch_a]
        ep_b = self.epochs[epoch_b]

        crafts_a = {r["hash"]: r for r in ep_a.crafts}
        crafts_b = {r["hash"]: r for r in ep_b.crafts}
        added_crafts = sorted(
            (dict(crafts_b[h]) for h in crafts_b if h not in crafts_a),
            key=lambda r: (r.get("name", ""), r.get("version", ""), r.get("hash", "")),
        )
        removed_crafts = sorted(
            (dict(crafts_a[h]) for h in crafts_a if h not in crafts_b),
            key=lambda r: (r.get("name", ""), r.get("version", ""), r.get("hash", "")),
        )

        hb_a = {r["hash"]: r for r in ep_a.handbooks}
        hb_b = {r["hash"]: r for r in ep_b.handbooks}
        added_handbooks = sorted(
            (dict(hb_b[h]) for h in hb_b if h not in hb_a),
            key=lambda r: (r.get("name", ""), r.get("version", ""), r.get("hash", "")),
        )
        removed_handbooks = sorted(
            (dict(hb_a[h]) for h in hb_a if h not in hb_b),
            key=lambda r: (r.get("name", ""), r.get("version", ""), r.get("hash", "")),
        )

        score_deltas: dict[str, float] = {}
        for metric in sorted(set(ep_a.scores) | set(ep_b.scores)):
            val_a = float(ep_a.scores.get(metric, 0.0))
            val_b = float(ep_b.scores.get(metric, 0.0))
            score_deltas[metric] = round(val_b - val_a, 10)

        return {
            "added_crafts": added_crafts,
            "removed_crafts": removed_crafts,
            "added_handbooks": added_handbooks,
            "removed_handbooks": removed_handbooks,
            "score_deltas": score_deltas,
        }

    # ------------------------------------------------------------------ Merkle provenance export

    def export_merkle_provenance(self, out_path: Path | None = None) -> dict[str, Any]:
        """Emit a deterministic canonical JSON provenance document with a top-level BLAKE3 digest."""
        valid, errors = self.verify_acyclic_and_linked()

        epochs_payload = [
            {
                "epoch": ep.epoch,
                "content_hash": ep.content_hash,
                "parent": ep.parent,
                "parent_hash": ep.parent_hash,
                "created_at": ep.created_at,
                "reason": ep.reason,
                "spine_hash": ep.spine.get("hash", ""),
                "craft_hashes": sorted(r["hash"] for r in ep.crafts),
                "handbook_hashes": sorted(r["hash"] for r in ep.handbooks),
                "receipt_hashes": sorted(r["hash"] for r in ep.receipts),
                "scores": dict(sorted(ep.scores.items())),
            }
            for ep in (self.epochs[n] for n in sorted(self.epochs))
        ]

        crafts_payload = [
            {
                "hash": c.hash,
                "name": c.name,
                "version": c.version,
                "kind": c.kind,
                "base_hash": c.base_hash,
                "created_at": c.created_at,
                "provenance": c.provenance,
                "epigenetics": c.epigenetics,
                "receipt_hashes": list(c.receipt_hashes),
            }
            for c in (self.crafts[h] for h in sorted(self.crafts))
        ]

        receipts_payload = [
            {
                "hash": r.hash,
                "subject_hash": r.subject_hash,
                "subject_name": r.subject_name,
                "subject_version": r.subject_version,
                "base_hash": r.base_hash,
                "suite": r.suite,
                "level": r.level,
                "passed": r.passed,
                "primary_metric": r.primary_metric,
                "baseline": dict(sorted(r.baseline.items())),
                "candidate": dict(sorted(r.candidate.items())),
                "issued_at": r.issued_at,
            }
            for r in (self.receipts[h] for h in sorted(self.receipts))
        ]

        edges_payload = list(self.edges)

        merkle_roots = {
            "epochs": sc.hash_bytes(sc.canonical_json(epochs_payload)),
            "crafts": sc.hash_bytes(sc.canonical_json(crafts_payload)),
            "receipts": sc.hash_bytes(sc.canonical_json(receipts_payload)),
            "edges": sc.hash_bytes(sc.canonical_json(edges_payload)),
        }

        payload: dict[str, Any] = {
            "schema": LINEAGE_SCHEMA,
            "bundle": self.bundle_name,
            "active_epoch": self.active_epoch,
            "merkle_roots": merkle_roots,
            "verification": {"valid": valid, "errors": errors},
            "epochs": epochs_payload,
            "crafts": crafts_payload,
            "receipts": receipts_payload,
            "edges": edges_payload,
        }

        merkle_root = sc.content_hash(payload)
        doc: dict[str, Any] = {
            "merkle_root": merkle_root,
            **payload,
        }

        if out_path is not None:
            p = Path(out_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            atomic_write(p, json.dumps(doc, indent=2, sort_keys=True, ensure_ascii=False) + "\n")

        return doc

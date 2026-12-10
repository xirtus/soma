# SPDX-License-Identifier: GPL-3.0-or-later
"""Wave 27: Compositional Holographic Codebase Memory for Soma.

Compiles a real Rust/Python repository's relational symbol & dependency graph
(:class:`soma.code_world.CodebaseWorldIndexer`) into a compact 2-level
hierarchical HRR superposition tensor (:class:`egm.holographic_scale.HierarchicalHolographicEGM`),
enabling fast batched associative relation recall (`defined_in`, `depends_on`,
`relates_to`) and verified ``soma.craft/0.2`` (``kind = "organ"``) GGUF export.
"""
from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from egm.holographic_scale import HierarchicalHolographicEGM
from egm.organ import export_organ_craft

from .code_world import CodebaseWorldIndexer
from .plasticity import RelationalGraph

SUPPORTED_RELATIONS: tuple[str, ...] = ("defined_in", "depends_on", "relates_to")


class HolographicCodebaseMemory:
    """Compositional holographic memory compiled from a real codebase graph."""

    def __init__(
        self,
        *,
        dim: int = 1024,
        storage_dtype: str = "float16",
        settle_steps: int = 6,
        settle_beta: float = 16.0,
        backend: str = "auto",
    ) -> None:
        self.dim = int(dim)
        self.storage_dtype = str(storage_dtype)
        self.settle_steps = int(settle_steps)
        self.settle_beta = float(settle_beta)
        self.backend = str(backend)

        self.memory: HierarchicalHolographicEGM | None = None
        self.graph: RelationalGraph | None = None
        self.repo_root: Path | None = None
        self.triples: list[tuple[str, str, str]] = []
        self.summary: dict[str, Any] = {}

        self._known_sources: set[str] = set()
        self._alias_to_node: dict[str, str] = {}

    @staticmethod
    def _extract_triples(graph: RelationalGraph) -> list[tuple[str, str, str]]:
        """Extract canonical ``(src, rel, dst)`` triples from a ``RelationalGraph``.

        Reclassifies symbol-to-file containment edges as ``defined_in``, keeps
        symbol-to-owner edges as ``relates_to``, and selects the highest-weight
        deterministic target per ``(src, rel)`` key so every relation query has
        a unique ground-truth target in the holographic superposition.
        """
        grouped: dict[tuple[str, str], list[tuple[float, str]]] = defaultdict(list)

        for edge in graph.edges:
            src = str(edge["src"])
            dst = str(edge["dst"])
            rel = str(edge["rel"])
            weight = float(edge.get("weight", 1.0))

            if rel == "relates_to" and graph.nodes.get(dst, {}).get("kind") == "file":
                rel = "defined_in"

            if rel not in SUPPORTED_RELATIONS:
                continue
            grouped[(src, rel)].append((weight, dst))

        triples: list[tuple[str, str, str]] = []
        for (src, rel), candidates in sorted(grouped.items()):
            candidates.sort(key=lambda item: (-item[0], item[1]))
            triples.append((src, rel, candidates[0][1]))
        return triples

    def _build_aliases(self, graph: RelationalGraph) -> None:
        """Build unambiguous short-name aliases for convenient symbol queries."""
        alias_buckets: dict[str, set[str]] = defaultdict(set)
        for nid, node in graph.nodes.items():
            attrs = node.get("attrs", {})
            for alias in (
                node.get("label"),
                attrs.get("name"),
                attrs.get("path"),
            ):
                if isinstance(alias, str) and alias:
                    alias_buckets[alias].add(nid)

        self._alias_to_node = {
            alias: next(iter(nids))
            for alias, nids in alias_buckets.items()
            if len(nids) == 1
        }

    def _resolve_symbol(self, symbol: str) -> str:
        if symbol in self._known_sources:
            return symbol
        return self._alias_to_node.get(symbol, symbol)

    def _require_compiled(self) -> HierarchicalHolographicEGM:
        if self.memory is None:
            raise RuntimeError(
                "HolographicCodebaseMemory is not compiled; call compile_repo() first"
            )
        return self.memory

    def compile_repo(
        self,
        repo_root: Path | str,
        *,
        max_files: int = 150,
        n_buckets: int = 16,
        sub_dim: int = 512,
    ) -> dict[str, Any]:
        """Index a Rust/Python repository and compile its graph into holographic memory.

        Returns ``{n_files, n_nodes, n_triples, memory_bytes, compression_ratio, recall_sample}``.
        """
        root = Path(repo_root).resolve()
        indexer = CodebaseWorldIndexer()
        graph = indexer.build_relational_graph(root, max_files=max_files)
        triples = self._extract_triples(graph)

        mem = HierarchicalHolographicEGM(
            dim=self.dim,
            n_buckets=int(n_buckets),
            sub_dim=int(sub_dim),
            storage_dtype=self.storage_dtype,
        )
        if triples:
            mem.store_batch(triples, refine=True)

        self.repo_root = root
        self.graph = graph
        self.memory = mem
        self.triples = triples
        self._known_sources = {src for src, _, _ in triples}
        self._build_aliases(graph)

        n_files = sum(1 for n in graph.nodes.values() if n.get("kind") == "file")
        n_nodes = len(graph.nodes)
        n_triples = len(triples)
        report = mem.density_report()

        if n_triples > 0:
            sample_size = min(n_triples, 256)
            step = max(1, n_triples // sample_size)
            sampled = triples[::step][:sample_size]
            preds = self.query_batch([(src, rel) for src, rel, _ in sampled])
            hits = sum(
                1 for (pred, _, _), (_, _, expected) in zip(preds, sampled) if pred == expected
            )
            recall_sample = float(hits / len(sampled))
        else:
            recall_sample = 0.0

        self.summary = {
            "n_files": int(n_files),
            "n_nodes": int(n_nodes),
            "n_triples": int(n_triples),
            "memory_bytes": int(report["memory_bytes"]),
            "compression_ratio": float(report["compression_ratio"]),
            "recall_sample": recall_sample,
        }
        return dict(self.summary)

    def query_relation(
        self,
        symbol: str,
        relation: str,
        *,
        steps: int | None = None,
        beta: float | None = None,
        backend: str | None = None,
        clamps: set[str] | None = None,
    ) -> tuple[str, float, float]:
        """Query a single ``(symbol, relation)`` pair from holographic memory."""
        results = self.query_batch(
            [(symbol, relation)],
            steps=steps,
            beta=beta,
            backend=backend,
            clamps=clamps,
        )
        return results[0]

    def query_batch(
        self,
        queries: list[tuple[str, str]] | Sequence[tuple[str, str]],
        *,
        steps: int | None = None,
        beta: float | None = None,
        backend: str | None = None,
        clamps: set[str] | None = None,
    ) -> list[tuple[str, float, float]]:
        """Query a batch of ``(symbol, relation)`` pairs with batched EGM clean-up."""
        mem = self._require_compiled()
        if not queries:
            return []
        resolved = [(self._resolve_symbol(str(sym)), str(rel)) for sym, rel in queries]
        return mem.query_batch_settled(
            resolved,
            steps=self.settle_steps if steps is None else int(steps),
            beta=self.settle_beta if beta is None else float(beta),
            backend=self.backend if backend is None else str(backend),
            clamps=clamps,
        )

    def export_organ(
        self,
        out_dir: Path | str,
        *,
        name: str,
        version: str,
        base_model_id: str,
        base_hash: str,
        domains: Sequence[str] = ("codebase", "rust", "python"),
        keywords: Sequence[str] = ("holographic", "codebase", "symbol", "dependency", "relation"),
        description: str = "",
    ) -> Path:
        """Export the compiled holographic codebase tensor as a verified ``soma.craft/0.2`` organ."""
        mem = self._require_compiled()
        organ_name = name.replace("-", "_")
        gguf_metadata: dict[str, Any] = {
            "egm.holographic.dim": int(mem.dim),
            "egm.holographic.n_buckets": int(mem.n_buckets),
            "egm.holographic.sub_dim": int(mem.sub_dim),
            "egm.holographic.storage_dtype": str(mem.H.dtype),
            "egm.holographic.n_files": int(self.summary.get("n_files", 0)),
            "egm.holographic.n_nodes": int(self.summary.get("n_nodes", 0)),
            "egm.holographic.n_triples": int(self.summary.get("n_triples", 0)),
            "egm.holographic.memory_bytes": int(self.summary.get("memory_bytes", mem.H.nbytes)),
            "egm.holographic.compression_ratio": float(self.summary.get("compression_ratio", 0.0)),
            "egm.holographic.recall_sample": float(self.summary.get("recall_sample", 0.0)),
            "egm.holographic.targets": json.dumps(list(mem._target_list)),
        }
        return export_organ_craft(
            {"holographic_H": mem.H.astype(np.float32)},
            Path(out_dir),
            name=name,
            version=version,
            base_model_id=base_model_id,
            base_hash=base_hash,
            organ_name=organ_name,
            verifier="holographic_codebase",
            domains=domains,
            keywords=keywords,
            description=description or f"Holographic codebase memory organ ({name})",
            gguf_metadata=gguf_metadata,
        )

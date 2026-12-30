# SPDX-License-Identifier: GPL-3.0-or-later
"""Wave 27: Compositional Holographic Codebase Memory for Soma.

Compiles a real Rust/Python repository's relational symbol & dependency graph
(:class:`soma.code_world.CodebaseWorldIndexer`) into a compact 2-level
hierarchical HRR superposition tensor (:class:`egm.holographic_scale.HierarchicalHolographicEGM`),
enabling fast batched associative relation recall (`defined_in`, `depends_on`,
`relates_to`) and verified ``soma.craft/0.2`` (``kind = "organ"``) GGUF export.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path
import tempfile
from typing import Any, Sequence

import numpy as np

from egm.holographic_scale import HierarchicalHolographicEGM
from egm.organ import export_organ_craft, write_organ_gguf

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
    def _canonical_edge(
        graph: RelationalGraph, edge: dict[str, Any]
    ) -> tuple[str, str, str, float]:
        src = str(edge["src"])
        dst = str(edge["dst"])
        rel = str(edge["rel"])
        weight = float(edge.get("weight", 1.0))
        if rel == "relates_to" and graph.nodes.get(dst, {}).get("kind") == "file":
            rel = "defined_in"
        return src, rel, dst, weight

    @staticmethod
    def _extract_triples_with_stats(
        graph: RelationalGraph,
    ) -> tuple[
        list[tuple[str, str, str]],
        list[tuple[str, str, str]],
        dict[str, Any],
    ]:
        """Extract retained triples plus raw-edge retention statistics.

        The holographic superposition stores one target per ``(src, rel)`` key
        (highest weight, deterministic tie break). All other graph edges are
        therefore dropped from the stored projection; they are reported here
        explicitly instead of being hidden behind a 100% retained-subset recall.
        """
        grouped: dict[tuple[str, str], list[tuple[float, str]]] = defaultdict(list)
        raw_edges: list[tuple[str, str, str]] = []
        raw_counts: Counter[str] = Counter()

        for edge in graph.edges:
            src, rel, dst, weight = HolographicCodebaseMemory._canonical_edge(
                graph, edge
            )
            raw_edges.append((src, rel, dst))
            raw_counts[rel] += 1
            if rel not in SUPPORTED_RELATIONS:
                continue
            grouped[(src, rel)].append((weight, dst))

        triples: list[tuple[str, str, str]] = []
        for (src, rel), candidates in sorted(grouped.items()):
            candidates.sort(key=lambda item: (-item[0], item[1]))
            triples.append((src, rel, candidates[0][1]))

        retained_counts: Counter[str] = Counter(rel for _, rel, _ in triples)
        all_rels = sorted(set(raw_counts) | set(retained_counts))
        dropped_by_relation = {
            rel: int(raw_counts.get(rel, 0) - retained_counts.get(rel, 0))
            for rel in all_rels
        }
        retention_rate_by_relation = {
            rel: float(
                retained_counts.get(rel, 0) / raw_counts[rel]
            )
            if raw_counts.get(rel, 0) > 0
            else 0.0
            for rel in all_rels
        }
        stats = {
            "raw_edges_total": int(len(raw_edges)),
            "retained_triples": int(len(triples)),
            "dropped_edges": int(len(raw_edges) - len(triples)),
            "raw_edges_by_relation": {
                rel: int(raw_counts.get(rel, 0)) for rel in all_rels
            },
            "retained_by_relation": {
                rel: int(retained_counts.get(rel, 0)) for rel in all_rels
            },
            "dropped_edges_by_relation": dropped_by_relation,
            "retention_rate_by_relation": retention_rate_by_relation,
            "retention_rate": float(
                len(triples) / len(raw_edges)
            )
            if raw_edges
            else 0.0,
        }
        return triples, raw_edges, stats

    @staticmethod
    def _extract_triples(graph: RelationalGraph) -> list[tuple[str, str, str]]:
        """Extract canonical ``(src, rel, dst)`` triples from a ``RelationalGraph``.

        Reclassifies symbol-to-file containment edges as ``defined_in``, keeps
        symbol-to-owner edges as ``relates_to``, and selects the highest-weight
        deterministic target per ``(src, rel)`` key so every relation query has
        a unique ground-truth target in the holographic superposition.
        """
        triples, _, _ = HolographicCodebaseMemory._extract_triples_with_stats(graph)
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
        triples, raw_edges, edge_stats = self._extract_triples_with_stats(graph)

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

        # Honest recall over the full unpruned graph edge set: discarded
        # multi-target edges cannot be recovered from the one-target projection.
        n_raw = len(raw_edges)
        if n_raw > 0:
            raw_sample_size = min(n_raw, 256)
            raw_step = max(1, n_raw // raw_sample_size)
            sampled_raw = raw_edges[::raw_step][:raw_sample_size]
            raw_preds = self.query_batch([(src, rel) for src, rel, _ in sampled_raw])
            raw_hits = sum(
                1
                for (pred, _, _), (_, _, expected) in zip(raw_preds, sampled_raw)
                if pred == expected
            )
            raw_edge_recall_sample = float(raw_hits / len(sampled_raw))
        else:
            raw_edge_recall_sample = 0.0

        self.summary = {
            "n_files": int(n_files),
            "n_nodes": int(n_nodes),
            "n_triples": int(n_triples),
            "memory_bytes": int(report["memory_bytes"]),
            "compression_ratio": float(report["compression_ratio"]),
            "recall_sample": recall_sample,
            "recall_sample_scope": "retained_triples_one_per_src_rel",
            "retained_recall_sample": recall_sample,
            "raw_edge_recall_sample": raw_edge_recall_sample,
            **edge_stats,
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
        weights = {"holographic_H": mem.H.astype(np.float32)}
        tensor = weights["holographic_H"]
        targets_json = json.dumps(list(mem._target_list))
        targets_bytes = len(targets_json.encode("utf-8"))
        gguf_metadata: dict[str, Any] = {
            "egm.holographic.dim": int(mem.dim),
            "egm.holographic.n_buckets": int(mem.n_buckets),
            "egm.holographic.sub_dim": int(mem.sub_dim),
            # Actual serialized tensor dtype/precision (float32 in the GGUF payload).
            "egm.holographic.storage_dtype": str(tensor.dtype),
            "egm.holographic.source_storage_dtype": str(mem.H.dtype),
            "egm.holographic.n_files": int(self.summary.get("n_files", 0)),
            "egm.holographic.n_nodes": int(self.summary.get("n_nodes", 0)),
            "egm.holographic.n_triples": int(self.summary.get("n_triples", 0)),
            "egm.holographic.raw_edges_total": int(
                self.summary.get("raw_edges_total", 0)
            ),
            "egm.holographic.retained_triples": int(
                self.summary.get("retained_triples", len(self.triples))
            ),
            "egm.holographic.dropped_edges": int(
                self.summary.get("dropped_edges", 0)
            ),
            # Actual serialized tensor payload bytes, not the in-memory float16 H bytes.
            "egm.holographic.memory_bytes": int(tensor.nbytes),
            "egm.holographic.compression_ratio": float(
                self.summary.get("compression_ratio", 0.0)
            ),
            "egm.holographic.recall_sample": float(
                self.summary.get("recall_sample", 0.0)
            ),
            "egm.holographic.recall_sample_scope": "retained_triples_one_per_src_rel",
            "egm.holographic.raw_edge_recall_sample": float(
                self.summary.get("raw_edge_recall_sample", 0.0)
            ),
            "egm.holographic.targets": targets_json,
            "egm.holographic.targets_bytes": int(targets_bytes),
            "egm.holographic.gguf_bytes": 0,
        }

        # Resolve the self-referential gguf_bytes metadata field to a fixed point.
        prefix_meta = {"egm.organ_name": organ_name, "egm.verifier": "holographic_codebase"}
        with tempfile.TemporaryDirectory(prefix="soma_holographic_gguf_") as td:
            tmp_path = Path(td) / f"{organ_name}.gguf"
            for _ in range(12):
                write_organ_gguf(
                    tmp_path,
                    weights,
                    metadata={**prefix_meta, **gguf_metadata},
                )
                actual_size = int(tmp_path.stat().st_size)
                if gguf_metadata["egm.holographic.gguf_bytes"] == actual_size:
                    break
                gguf_metadata["egm.holographic.gguf_bytes"] = actual_size

        craft_dir = export_organ_craft(
            weights,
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
        exported_path = craft_dir / "organ" / f"{organ_name}.gguf"
        exported_bytes = int(exported_path.stat().st_size)
        if gguf_metadata["egm.holographic.gguf_bytes"] != exported_bytes:
            raise RuntimeError(
                "GGUF metadata size mismatch: recorded "
                f"{gguf_metadata['egm.holographic.gguf_bytes']} bytes but wrote {exported_bytes}"
            )
        self.summary.update(
            {
                "exported_storage_dtype": str(tensor.dtype),
                "exported_tensor_bytes": int(tensor.nbytes),
                "targets_bytes": int(targets_bytes),
                "gguf_bytes": exported_bytes,
            }
        )
        return craft_dir

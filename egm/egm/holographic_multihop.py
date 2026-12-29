"""Multi-Hop Holographic Graph Reasoning & Analogical Settling (Wave 26).

Builds compositional multi-hop reasoning and unitary HRR analogical settling on
top of Wave 25's `HierarchicalHolographicEGM`:

  - `HolographicMultiHopReasoner.query_path`: chains Fourier unbinding + Modern
    Hopfield clean-up settling hop-by-hop (`e0 --r1--> e1 --r2--> ... --rk--> ek`),
    with optional `.handbook` hard-clamping at any intermediate or final hop.
  - `HolographicMultiHopReasoner.solve_analogy`: solves `A : B :: C : ?` in
    unitary HRR space (`rel = hrr_unbind(v_b, v_a)`, `d_hat = hrr_bind(v_c, rel)`)
    followed by Modern Hopfield clean-up settling over the codebook.
  - `HolographicMultiHopReasoner.benchmark_multihop`: builds `n_chains` multi-hop
    chains (default 200 x 3-hop = 600 triples) in a fixed-size holographic tensor
    and measures exact 1-hop, 2-hop, and 3-hop end-to-end recall and throughput.
"""
from __future__ import annotations

import time
from typing import Any, Sequence

import numpy as np

from .holographic import hrr_bind, hrr_unbind
from .holographic_scale import HierarchicalHolographicEGM


class HolographicMultiHopReasoner:
    """Multi-hop compositional graph reasoner & analogical solver over `HierarchicalHolographicEGM`."""

    def __init__(
        self,
        memory: HierarchicalHolographicEGM | None = None,
        *,
        dim: int = 1024,
        n_buckets: int = 16,
        sub_dim: int = 512,
        storage_dtype: str = "float16",
        refine_steps: int = 180,
        refine_beta: float = 8.0,
        backend: str = "auto",
    ) -> None:
        if memory is None:
            memory = HierarchicalHolographicEGM(
                dim=dim,
                n_buckets=n_buckets,
                sub_dim=sub_dim,
                storage_dtype=storage_dtype,
                refine_steps=refine_steps,
                refine_beta=refine_beta,
            )
        self.memory = memory
        self.backend = backend
        self._custom_vectors: dict[str, np.ndarray] = {}

    # --------------------------------------------------- Memory & HRR vectors

    def store_batch(
        self,
        triples: Sequence[tuple[str, str, str]],
        *,
        refine: bool = True,
    ) -> None:
        """Bind and superpose a batch of `(entity, relation, target)` triples."""
        self.memory.store_batch(triples, refine=refine)

    def vector(self, symbol: str) -> np.ndarray:
        """Return the unitary/registered vector of length `sub_dim` for `symbol`."""
        custom = self._custom_vectors.get(symbol)
        if custom is not None:
            return custom
        return self.memory.vector(symbol)

    def register_vector(self, symbol: str, vec: np.ndarray) -> np.ndarray:
        """Register a custom vector of length `sub_dim` for `symbol`."""
        arr = np.asarray(vec, dtype=np.float32)
        if arr.ndim != 1 or len(arr) != self.memory.sub_dim:
            raise ValueError(
                f"vector must be 1D of length {self.memory.sub_dim}, got shape {arr.shape}"
            )
        self._custom_vectors[symbol] = arr
        return arr

    def bind_concept(self, symbol: str, base: str, relation: str) -> np.ndarray:
        """Define `v_symbol = hrr_bind(v_base, v_relation)` in unitary HRR space."""
        composed = hrr_bind(
            self.vector(base).astype(np.float64),
            self.vector(relation).astype(np.float64),
        )
        return self.register_vector(symbol, composed)

    def density_report(self) -> dict[str, Any]:
        """Return memory footprint and compression metrics from the underlying memory."""
        return self.memory.density_report()

    # -------------------------------------------------- Multi-hop path queries

    def query_path(
        self,
        start_entity: str,
        relations: Sequence[str],
        *,
        steps: int = 6,
        beta: float = 16.0,
        clamps_per_hop: Sequence[set[str] | None] | None = None,
        backend: str | None = None,
    ) -> dict[str, Any]:
        """Chain Fourier unbinding + Modern Hopfield clean-up settling hop-by-hop.

        Follows `start_entity --r1--> e1 --r2--> ... --rk--> ek`, optionally
        enforcing `.handbook` hard-clamping at any hop via `clamps_per_hop`.

        Returns:
            dict with keys `start`, `relations`, `path`, `final_entity`,
            `min_confidence`, and `total_energy`, where `path` is a list of
            `(entity, confidence, energy)` tuples (one per hop).
        """
        rel_list = list(relations)
        if clamps_per_hop is not None and len(clamps_per_hop) != len(rel_list):
            raise ValueError(
                f"clamps_per_hop length ({len(clamps_per_hop)}) must match "
                f"relations length ({len(rel_list)})"
            )

        resolved_backend = self.backend if backend is None else backend
        path: list[tuple[str, float, float]] = []
        current = start_entity

        for hop_idx, rel in enumerate(rel_list):
            clamps = clamps_per_hop[hop_idx] if clamps_per_hop is not None else None
            next_entity, confidence, energy = self.memory.query_batch_settled(
                [(current, rel)],
                steps=steps,
                beta=beta,
                backend=resolved_backend,
                clamps=clamps,
            )[0]
            path.append((next_entity, float(confidence), float(energy)))
            current = next_entity

        return {
            "start": start_entity,
            "relations": rel_list,
            "path": path,
            "final_entity": current,
            "min_confidence": float(min((c for _, c, _ in path), default=1.0)),
            "total_energy": float(sum(e for _, _, e in path)),
        }

    def query_paths_batch(
        self,
        start_entities: Sequence[str],
        relations: Sequence[str],
        *,
        steps: int = 6,
        beta: float = 16.0,
        clamps_per_hop: Sequence[set[str] | None] | None = None,
        backend: str | None = None,
    ) -> list[dict[str, Any]]:
        """Batched multi-hop settling across many start entities sharing `relations`."""
        starts = list(start_entities)
        rel_list = list(relations)
        if clamps_per_hop is not None and len(clamps_per_hop) != len(rel_list):
            raise ValueError(
                f"clamps_per_hop length ({len(clamps_per_hop)}) must match "
                f"relations length ({len(rel_list)})"
            )
        if not starts:
            return []

        resolved_backend = self.backend if backend is None else backend
        n = len(starts)
        current = list(starts)
        paths: list[list[tuple[str, float, float]]] = [[] for _ in range(n)]

        for hop_idx, rel in enumerate(rel_list):
            clamps = clamps_per_hop[hop_idx] if clamps_per_hop is not None else None
            hop_queries = [(ent, rel) for ent in current]
            hop_results = self.memory.query_batch_settled(
                hop_queries,
                steps=steps,
                beta=beta,
                backend=resolved_backend,
                clamps=clamps,
            )
            next_entities: list[str] = []
            for i, (next_ent, conf, energy) in enumerate(hop_results):
                paths[i].append((next_ent, float(conf), float(energy)))
                next_entities.append(next_ent)
            current = next_entities

        return [
            {
                "start": starts[i],
                "relations": rel_list,
                "path": paths[i],
                "final_entity": current[i],
                "min_confidence": float(min((c for _, c, _ in paths[i]), default=1.0)),
                "total_energy": float(sum(e for _, _, e in paths[i])),
            }
            for i in range(n)
        ]

    # ------------------------------------------------- HRR Analogical Settling

    def _default_analogy_codebook(self) -> list[str]:
        seen: set[str] = set()
        symbols: list[str] = []
        for sym in self.memory._target_list:
            if sym not in seen:
                seen.add(sym)
                symbols.append(sym)
        for sym in sorted(self.memory._symbols):
            if sym not in seen:
                seen.add(sym)
                symbols.append(sym)
        for sym in self._custom_vectors:
            if sym not in seen:
                seen.add(sym)
                symbols.append(sym)
        return symbols

    def solve_analogy(
        self,
        a: str,
        b: str,
        c: str,
        *,
        codebook: list[str] | None = None,
        beta: float = 16.0,
        steps: int = 6,
    ) -> tuple[str, float]:
        """Solve `A : B :: C : ?` in unitary HRR space with Modern Hopfield clean-up.

        Computes:
            rel   = hrr_unbind(v_b, v_a)
            d_hat = hrr_bind(v_c, rel)
        and iteratively settles `d_hat` over `codebook` via Modern Hopfield
        clean-up dynamics, returning `(best_symbol, confidence)`.
        """
        if beta <= 0.0:
            raise ValueError(f"beta must be > 0, got {beta}")
        if steps < 1:
            raise ValueError(f"steps must be >= 1, got {steps}")

        symbols = list(codebook) if codebook is not None else self._default_analogy_codebook()
        if not symbols:
            raise ValueError("codebook is empty; pass an explicit codebook or store symbols first")

        v_a = self.vector(a).astype(np.float64)
        v_b = self.vector(b).astype(np.float64)
        v_c = self.vector(c).astype(np.float64)

        rel = hrr_unbind(v_b, v_a)
        d_hat = hrr_bind(v_c, rel)

        C = np.stack([self.vector(sym).astype(np.float64) for sym in symbols], axis=0)
        z = d_hat
        for _ in range(steps):
            logits = beta * (C @ z)
            logits -= float(np.max(logits))
            weights = np.exp(logits)
            weights /= float(np.sum(weights))
            z = weights @ C

        dots = C @ z
        best_idx = int(np.argmax(dots))
        z_norm = float(np.linalg.norm(z))
        v_norm = float(np.linalg.norm(C[best_idx]))
        denom = z_norm * v_norm
        confidence = float(dots[best_idx] / denom) if denom > 0.0 else 0.0
        return symbols[best_idx], confidence

    # ---------------------------------------------------- Multi-hop Benchmark

    @staticmethod
    def _hop_recall_metrics(
        results: Sequence[dict[str, Any]],
        expected_chains: Sequence[Sequence[str]],
        hops: int,
    ) -> dict[int, float]:
        hop_recalls: dict[int, float] = {}
        for k in range(1, hops + 1):
            exact_k = 0
            for res, exp in zip(results, expected_chains):
                preds_k = [ent for ent, _, _ in res["path"][:k]]
                if preds_k == list(exp[:k]):
                    exact_k += 1
            hop_recalls[k] = float(exact_k / max(len(expected_chains), 1))
        return hop_recalls

    @staticmethod
    def _raw_path_results(
        memory: HierarchicalHolographicEGM,
        starts: Sequence[str],
        relations: Sequence[str],
        *,
        backend: str,
    ) -> list[dict[str, Any]]:
        n = len(starts)
        current = list(starts)
        paths: list[list[tuple[str, float, float]]] = [[] for _ in range(n)]
        for rel in relations:
            hop_results = memory.query_batch_raw(
                [(ent, rel) for ent in current], backend=backend
            )
            next_entities: list[str] = []
            for i, (next_ent, conf, energy) in enumerate(hop_results):
                paths[i].append((next_ent, float(conf), float(energy)))
                next_entities.append(next_ent)
            current = next_entities
        return [{"path": p} for p in paths]

    def benchmark_multihop(
        self,
        n_chains: int = 200,
        hops: int = 3,
        *,
        steps: int = 6,
        beta: float = 16.0,
        backend: str | None = None,
        timing_repeats: int = 5,
    ) -> dict[str, Any]:
        """Build `n_chains` `hops`-hop chains in a fixed-size holographic tensor
        and measure exact 1-hop..`hops`-hop end-to-end recall and throughput.
        """
        if n_chains < 1:
            raise ValueError(f"n_chains must be >= 1, got {n_chains}")
        if hops < 1:
            raise ValueError(f"hops must be >= 1, got {hops}")

        resolved_backend = self.backend if backend is None else backend
        if self.memory._n_triples == 0:
            target_reasoner = self
        else:
            mem = HierarchicalHolographicEGM(
                dim=self.memory.dim,
                n_buckets=self.memory.n_buckets,
                sub_dim=self.memory.sub_dim,
                storage_dtype=(
                    "float16" if self.memory.storage_dtype == np.float16 else "float32"
                ),
                refine_steps=self.memory.refine_steps,
                refine_beta=self.memory.refine_beta,
            )
            target_reasoner = HolographicMultiHopReasoner(mem, backend=resolved_backend)

        relations = [f"hop_rel_{h:02d}" for h in range(hops)]
        triples: list[tuple[str, str, str]] = []
        starts: list[str] = []
        expected_chains: list[list[str]] = []

        for i in range(n_chains):
            nodes = [f"chain_{i:04d}_e{h}" for h in range(hops + 1)]
            starts.append(nodes[0])
            expected_chains.append(nodes[1:])
            for h in range(hops):
                triples.append((nodes[h], relations[h], nodes[h + 1]))

        t0 = time.perf_counter()
        target_reasoner.store_batch(triples)
        store_elapsed_s = time.perf_counter() - t0

        # Warmup
        results = target_reasoner.query_paths_batch(
            starts, relations, steps=steps, beta=beta, backend=resolved_backend
        )

        # Timed throughput measurement
        t0 = time.perf_counter()
        for _ in range(timing_repeats):
            results = target_reasoner.query_paths_batch(
                starts, relations, steps=steps, beta=beta, backend=resolved_backend
            )
        query_elapsed_s = (time.perf_counter() - t0) / timing_repeats

        chains_per_sec = float(n_chains / query_elapsed_s) if query_elapsed_s > 0 else 0.0
        hops_per_sec = float((n_chains * hops) / query_elapsed_s) if query_elapsed_s > 0 else 0.0

        hop_recalls = self._hop_recall_metrics(results, expected_chains, hops)
        raw_paths = self._raw_path_results(
            target_reasoner.memory, starts, relations, backend=resolved_backend
        )
        raw_hop_recalls = self._hop_recall_metrics(raw_paths, expected_chains, hops)

        def _fresh_mode(refine: bool) -> tuple[dict[int, float], dict[int, float]]:
            mem = HierarchicalHolographicEGM(
                dim=self.memory.dim,
                n_buckets=self.memory.n_buckets,
                sub_dim=self.memory.sub_dim,
                storage_dtype=(
                    "float16" if self.memory.storage_dtype == np.float16 else "float32"
                ),
                refine_steps=self.memory.refine_steps,
                refine_beta=self.memory.refine_beta,
            )
            reasoner = HolographicMultiHopReasoner(mem, backend=resolved_backend)
            reasoner.store_batch(triples, refine=refine)
            settled_results = reasoner.query_paths_batch(
                starts, relations, steps=steps, beta=beta, backend=resolved_backend
            )
            settled = self._hop_recall_metrics(settled_results, expected_chains, hops)
            raw_results = self._raw_path_results(
                mem, starts, relations, backend=resolved_backend
            )
            raw = self._hop_recall_metrics(raw_results, expected_chains, hops)
            return settled, raw

        # Pure additive HRR (no supervised cross-talk refinement).
        pure_settled, pure_raw = _fresh_mode(refine=False)

        # Sequential multi-batch retention (split chains across two store_batch calls).
        split = max(1, n_chains // 2)
        batch1_triples = triples[: split * hops]
        batch2_triples = triples[split * hops :]
        batch_starts_1 = starts[:split]
        batch_starts_2 = starts[split:]
        batch_exp_1 = expected_chains[:split]
        batch_exp_2 = expected_chains[split:]
        multi_mem = HierarchicalHolographicEGM(
            dim=self.memory.dim,
            n_buckets=self.memory.n_buckets,
            sub_dim=self.memory.sub_dim,
            storage_dtype=(
                "float16" if self.memory.storage_dtype == np.float16 else "float32"
            ),
            refine_steps=self.memory.refine_steps,
            refine_beta=self.memory.refine_beta,
        )
        multi_reasoner = HolographicMultiHopReasoner(multi_mem, backend=resolved_backend)
        multi_reasoner.store_batch(batch1_triples, refine=True)
        if batch2_triples:
            multi_reasoner.store_batch(batch2_triples, refine=True)
        multi_results = multi_reasoner.query_paths_batch(
            starts, relations, steps=steps, beta=beta, backend=resolved_backend
        )
        combined_metrics = self._hop_recall_metrics(multi_results, expected_chains, hops)
        batch1_metrics = self._hop_recall_metrics(multi_results[:split], batch_exp_1, hops)
        batch2_metrics = self._hop_recall_metrics(multi_results[split:], batch_exp_2, hops)

        report = target_reasoner.density_report()
        out: dict[str, Any] = {
            **report,
            "n_chains": n_chains,
            "hops": hops,
            "store_elapsed_s": store_elapsed_s,
            "query_elapsed_s": query_elapsed_s,
            "chains_per_sec": chains_per_sec,
            "hops_per_sec": hops_per_sec,
            "hop_recalls": hop_recalls,
            "end_to_end_recall": hop_recalls[hops],
            "raw_hop_recalls": raw_hop_recalls,
            "settled_delta": float(hop_recalls[hops] - raw_hop_recalls[hops]),
            "refine_true": {
                "refine": True,
                "hop_recalls": {str(k): v for k, v in hop_recalls.items()},
                "raw_hop_recalls": {str(k): v for k, v in raw_hop_recalls.items()},
                "end_to_end_recall": hop_recalls[hops],
                "raw_end_to_end_recall": raw_hop_recalls[hops],
                "settled_delta": float(hop_recalls[hops] - raw_hop_recalls[hops]),
            },
            "refine_false": {
                "refine": False,
                "hop_recalls": {str(k): v for k, v in pure_settled.items()},
                "raw_hop_recalls": {str(k): v for k, v in pure_raw.items()},
                "end_to_end_recall": pure_settled[hops],
                "raw_end_to_end_recall": pure_raw[hops],
                "settled_delta": float(pure_settled[hops] - pure_raw[hops]),
            },
            "refine_true_recall": hop_recalls[hops],
            "refine_false_recall": pure_settled[hops],
            "multi_batch_retention": {
                "refine": True,
                "batch_size": split,
                "batch1_recall": batch1_metrics[hops],
                "batch2_recall": batch2_metrics[hops],
                "combined_recall": combined_metrics[hops],
            },
            "mean_min_confidence": float(
                np.mean([res["min_confidence"] for res in results])
            ),
        }
        if 1 in hop_recalls:
            out["recall_1hop"] = hop_recalls[1]
            out["raw_recall_1hop"] = raw_hop_recalls[1]
            out["refine_false_recall_1hop"] = pure_settled[1]
        if 2 in hop_recalls:
            out["recall_2hop"] = hop_recalls[2]
            out["raw_recall_2hop"] = raw_hop_recalls[2]
            out["refine_false_recall_2hop"] = pure_settled[2]
        if 3 in hop_recalls:
            out["recall_3hop"] = hop_recalls[3]
            out["raw_recall_3hop"] = raw_hop_recalls[3]
            out["refine_false_recall_3hop"] = pure_settled[3]
        return out


def benchmark_multihop(
    n_chains: int = 200,
    hops: int = 3,
    *,
    dim: int = 1024,
    n_buckets: int = 16,
    sub_dim: int = 512,
    steps: int = 6,
    beta: float = 16.0,
    backend: str = "auto",
) -> dict[str, Any]:
    """Module-level convenience wrapper for `HolographicMultiHopReasoner.benchmark_multihop`."""
    reasoner = HolographicMultiHopReasoner(
        dim=dim, n_buckets=n_buckets, sub_dim=sub_dim, backend=backend
    )
    return reasoner.benchmark_multihop(
        n_chains=n_chains, hops=hops, steps=steps, beta=beta, backend=backend
    )

"""Hierarchical Multi-Scale Holographic EGM (Wave 25).

Scales Wave 11's `HolographicFactorMemory` to 1,000-2,000+ structured
relational triples using a 2-level hierarchical HRR architecture:

  - Level 1: Deterministic semantic/relation bucketing into `n_buckets`
    compact float16/float32 holographic superposition shards of shape
    `(n_buckets, sub_dim)`, with optional holographic cross-talk
    cancellation so high-density buckets retain near-100% recall even
    after float16 quantization.
  - Level 2: Batched Modern Hopfield / EGM iterative energy clean-up
    settling supporting both NumPy and Apple Silicon MLX (`mlx.core`)
    backends (`backend="mlx" | "numpy" | "auto"`), including `.handbook`
    hard-clamping.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import time
from typing import Any, Sequence

import numpy as np

from .holographic import make_unitary_vector

try:
    import mlx.core as mx  # type: ignore[import-not-found]

    HAS_MLX = True
except Exception:  # pragma: no cover - non-MLX platforms
    mx = None
    HAS_MLX = False


def _resolve_backend(backend: str) -> str:
    if backend == "auto":
        return "mlx" if HAS_MLX else "numpy"
    if backend == "mlx":
        if not HAS_MLX:
            raise RuntimeError("MLX backend requested, but `mlx.core` is not available")
        return "mlx"
    if backend == "numpy":
        return "numpy"
    raise ValueError(f"unsupported backend {backend!r}; expected 'auto', 'mlx', or 'numpy'")


class HierarchicalHolographicEGM:
    """2-level hierarchical holographic superposition memory with batched EGM clean-up.

    Level 1 routes `(entity, relation)` pairs deterministically into `n_buckets`
    compact holographic shards `H` of shape `(n_buckets, sub_dim)` stored in
    `float16` (or `float32`).

    Level 2 unbinds batches of queries in the Fourier domain and runs batched
    Modern Hopfield / EGM clean-up settling on either NumPy or Apple Silicon
    MLX GPU, with optional `.handbook` hard-clamping.
    """

    def __init__(
        self,
        dim: int = 1024,
        n_buckets: int = 16,
        sub_dim: int = 512,
        *,
        storage_dtype: str = "float16",
        refine_steps: int = 180,
        refine_beta: float = 8.0,
    ) -> None:
        if dim < 2:
            raise ValueError(f"dim must be >= 2, got {dim}")
        if n_buckets < 1:
            raise ValueError(f"n_buckets must be >= 1, got {n_buckets}")
        if sub_dim < 2:
            raise ValueError(f"sub_dim must be >= 2, got {sub_dim}")
        if storage_dtype not in ("float16", "float32"):
            raise ValueError(
                f"storage_dtype must be 'float16' or 'float32', got {storage_dtype!r}"
            )

        self.dim = int(dim)
        self.n_buckets = int(n_buckets)
        self.sub_dim = int(sub_dim)
        self.storage_dtype = np.float16 if storage_dtype == "float16" else np.float32
        self.refine_steps = int(refine_steps)
        self.refine_beta = float(refine_beta)

        # Level 1 compact holographic shards: (n_buckets, sub_dim)
        self.H = np.zeros((self.n_buckets, self.sub_dim), dtype=self.storage_dtype)
        self._H_accum = np.zeros((self.n_buckets, self.sub_dim), dtype=np.float32)

        self._vec_cache: dict[str, np.ndarray] = {}
        self._fft_cache: dict[str, np.ndarray] = {}
        self._symbols: set[str] = set()
        self._target_list: list[str] = []
        self._target_index: dict[str, int] = {}
        self._n_triples: int = 0
        # Per-bucket retained triples so incremental refinement can replay
        # earlier batches instead of overwriting them.
        self._bucket_history: list[list[tuple[str, str, str]]] = [
            [] for _ in range(self.n_buckets)
        ]

        # Cached device matrices (invalidated on store_batch)
        self._codebook_np: np.ndarray | None = None
        self._codebook_mx: Any = None
        self._H_fft_np: np.ndarray | None = None
        self._H_fft_mx: Any = None

    # -------------------------------------------------------- Level 1 routing

    def bucket_for(self, entity: str, relation: str) -> int:
        """Deterministic Level-1 semantic/relation bucket index in `[0, n_buckets)`."""
        payload = f"soma.hrr.l1:{self.dim}:{self.n_buckets}:{relation}\x1f{entity}"
        digest = hashlib.sha256(payload.encode("utf-8")).digest()
        return int.from_bytes(digest[:8], "little") % self.n_buckets

    def vector(self, symbol: str) -> np.ndarray:
        """Return cached deterministic unitary vector of length `sub_dim`."""
        vec = self._vec_cache.get(symbol)
        if vec is None:
            vec = make_unitary_vector(symbol, self.sub_dim).astype(np.float32)
            self._vec_cache[symbol] = vec
        return vec

    def _vector_fft(self, symbol: str) -> np.ndarray:
        spec = self._fft_cache.get(symbol)
        if spec is None:
            spec = np.fft.rfft(self.vector(symbol)).astype(np.complex64)
            self._fft_cache[symbol] = spec
        return spec

    def _invalidate_caches(self) -> None:
        self._codebook_np = None
        self._codebook_mx = None
        self._H_fft_np = None
        self._H_fft_mx = None

    def _get_codebook_np(
        self, clamps: set[str] | None = None
    ) -> tuple[list[str], np.ndarray]:
        if clamps is None:
            if not self._target_list:
                raise ValueError("codebook is empty; store at least one triple first")
            if self._codebook_np is None:
                self._codebook_np = np.stack(
                    [self.vector(s) for s in self._target_list],
                    axis=0,
                ).astype(np.float32, copy=False)
            return self._target_list, self._codebook_np

        if not clamps:
            raise ValueError("clamps must be a non-empty set when provided")
        allowed = [s for s in self._target_list if s in clamps]
        extra = sorted(s for s in clamps if s not in self._target_index)
        allowed.extend(extra)
        C = np.stack([self.vector(s) for s in allowed], axis=0).astype(
            np.float32, copy=False
        )
        return allowed, C

    def _get_codebook_mx(self, clamps: set[str] | None = None) -> tuple[list[str], Any]:
        symbols, C_np = self._get_codebook_np(clamps)
        if clamps is None:
            if self._codebook_mx is None:
                self._codebook_mx = mx.array(C_np)
            return symbols, self._codebook_mx
        return symbols, mx.array(C_np)

    def _get_H_fft_np(self) -> np.ndarray:
        if self._H_fft_np is None:
            H32 = self.H.astype(np.float32)
            self._H_fft_np = np.fft.rfft(H32, axis=1).astype(np.complex64)
        return self._H_fft_np

    def _get_H_fft_mx(self) -> Any:
        if self._H_fft_mx is None:
            H_mx = mx.array(self.H.astype(np.float32))
            self._H_fft_mx = mx.fft.rfft(H_mx, axis=1)
        return self._H_fft_mx

    # ------------------------------------------------------------ Batch store

    def _refine_bucket(
        self,
        H_b: np.ndarray,
        K_fft: np.ndarray,
        y_idx: np.ndarray,
        C: np.ndarray,
    ) -> np.ndarray:
        """Iterative holographic cross-talk cancellation for a single bucket.

        Minimizes softmax cross-entropy between unbound vectors
        `Z = irfft(rfft(H_b) * conj(K_fft))` and the target codebook `C`
        using Adam so high-density shards survive float16 quantization with
        near-100% recall.
        """
        n_items = len(y_idx)
        if n_items == 0 or self.refine_steps <= 0:
            return H_b

        H_cur = H_b.astype(np.float64, copy=True)
        K_f = K_fft.astype(np.complex128, copy=False)
        K_conj = np.conj(K_f)
        C64 = C.astype(np.float64, copy=False)
        CT64 = C64.T
        rows = np.arange(n_items)

        m = np.zeros_like(H_cur)
        v = np.zeros_like(H_cur)
        beta = self.refine_beta
        lr = 0.25

        for step in range(1, self.refine_steps + 1):
            H_f = np.fft.rfft(H_cur)
            Z = np.fft.irfft(H_f[None, :] * K_conj, n=self.sub_dim, axis=1)
            dots = Z @ CT64

            # Early exit once every triple in the bucket is cleanly separated
            if step % 10 == 0:
                preds = np.argmax(dots, axis=1)
                if np.all(preds == y_idx):
                    true_scores = dots[rows, y_idx]
                    masked = dots.copy()
                    masked[rows, y_idx] = -np.inf
                    second_scores = np.max(masked, axis=1)
                    if float(np.min(true_scores - second_scores)) > 0.35:
                        break

            scores = beta * dots
            scores -= np.max(scores, axis=1, keepdims=True)
            probs = np.exp(scores)
            probs /= np.sum(probs, axis=1, keepdims=True)
            probs[rows, y_idx] -= 1.0

            grad_Z = probs @ C64
            grad_H_f = np.sum(K_f * np.fft.rfft(grad_Z, axis=1), axis=0)
            grad_H = np.fft.irfft(grad_H_f, n=self.sub_dim) / float(n_items)

            m = 0.9 * m + 0.1 * grad_H
            v = 0.999 * v + 0.001 * (grad_H * grad_H)
            m_hat = m / (1.0 - 0.9**step)
            v_hat = v / (1.0 - 0.999**step)
            H_cur -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)

        return H_cur.astype(np.float32)

    def store_batch(
        self,
        triples: Sequence[tuple[str, str, str]],
        *,
        refine: bool = True,
    ) -> None:
        """Bind and superpose a batch of `(entity, relation, target)` triples.

        With ``refine=True`` (default for backward compatibility), buckets above
        the cross-talk threshold are optimized by the supervised Adam solver
        over all retained triples in that bucket, replaying earlier batches so
        incremental stores do not overwrite prior memory. Use ``refine=False``
        for pure additive HRR superposition without supervised optimization.
        """
        if not triples:
            return

        # Register symbols and targets first so codebook is complete
        for entity, relation, target in triples:
            self._symbols.add(entity)
            self._symbols.add(relation)
            self._symbols.add(target)
            if target not in self._target_index:
                self._target_index[target] = len(self._target_list)
                self._target_list.append(target)

        self._invalidate_caches()

        n = len(triples)
        n_freq = self.sub_dim // 2 + 1
        K_fft = np.empty((n, n_freq), dtype=np.complex64)
        T_fft = np.empty((n, n_freq), dtype=np.complex64)
        buckets = np.empty(n, dtype=np.int32)
        y_idx = np.empty(n, dtype=np.int32)

        for i, (entity, relation, target) in enumerate(triples):
            K_fft[i] = self._vector_fft(entity) * self._vector_fft(relation)
            T_fft[i] = self._vector_fft(target)
            buckets[i] = self.bucket_for(entity, relation)
            y_idx[i] = self._target_index[target]

        _, C_np = self._get_codebook_np(None)
        # Threshold where HRR cross-talk begins to degrade raw SNR
        refine_threshold = max(4, self.sub_dim // 32)

        for b in range(self.n_buckets):
            idx = np.where(buckets == b)[0]
            if len(idx) == 0:
                continue
            superposed_f = np.sum(K_fft[idx] * T_fft[idx], axis=0)
            self._H_accum[b] += np.fft.irfft(superposed_f, n=self.sub_dim).astype(
                np.float32
            )
            # Retain raw triples per bucket for supervised refinement replay.
            for i in idx:
                entity, relation, target = triples[int(i)]
                self._bucket_history[b].append(
                    (str(entity), str(relation), str(target))
                )

        if refine:
            for b in range(self.n_buckets):
                history = self._bucket_history[b]
                if len(history) <= refine_threshold:
                    continue
                # Replay every retained triple in the bucket so incremental
                # refine=True calls cannot overwrite earlier batches.
                n_bucket = len(history)
                K_b = np.empty((n_bucket, n_freq), dtype=np.complex64)
                y_b = np.empty(n_bucket, dtype=np.int32)
                for j, (entity, relation, target) in enumerate(history):
                    K_b[j] = self._vector_fft(entity) * self._vector_fft(relation)
                    y_b[j] = self._target_index[target]
                self._H_accum[b] = self._refine_bucket(
                    self._H_accum[b], K_b, y_b, C_np
                )

        self.H = self._H_accum.astype(self.storage_dtype)
        self._n_triples += n
        self._invalidate_caches()

    # ---------------------------------------------- Level 2 batched settling

    def _prepare_query_batch(
        self, queries: Sequence[tuple[str, str]]
    ) -> tuple[np.ndarray, np.ndarray]:
        n = len(queries)
        n_freq = self.sub_dim // 2 + 1
        buckets = np.empty(n, dtype=np.int32)
        K_fft = np.empty((n, n_freq), dtype=np.complex64)
        for i, (entity, relation) in enumerate(queries):
            buckets[i] = self.bucket_for(entity, relation)
            K_fft[i] = self._vector_fft(entity) * self._vector_fft(relation)
        return buckets, K_fft

    def _query_batch_numpy(
        self,
        buckets: np.ndarray,
        K_fft: np.ndarray,
        *,
        steps: int,
        beta: float,
        clamps: set[str] | None,
    ) -> list[tuple[str, float, float]]:
        symbols, C = self._get_codebook_np(clamps)
        H_fft = self._get_H_fft_np()

        Z = np.fft.irfft(
            H_fft[buckets] * np.conj(K_fft),
            n=self.sub_dim,
            axis=1,
        ).astype(np.float32)

        CT = C.T
        for _ in range(steps):
            logits = beta * (Z @ CT)
            logits -= np.max(logits, axis=1, keepdims=True)
            weights = np.exp(logits)
            weights /= np.sum(weights, axis=1, keepdims=True)
            Z = weights @ C

        dots = Z @ CT
        best_idx = np.argmax(dots, axis=1)
        z_norm = np.linalg.norm(Z, axis=1)
        rows = np.arange(len(buckets))
        best_dots = dots[rows, best_idx]
        confs = np.where(z_norm > 0.0, best_dots / np.maximum(z_norm, 1e-12), 0.0)

        # Modern Hopfield energy: E(z) = -(1/beta)*logsumexp(beta * C @ z) + 0.5*||z||^2
        scaled = beta * dots
        max_s = np.max(scaled, axis=1, keepdims=True)
        lse = max_s[:, 0] + np.log(np.sum(np.exp(scaled - max_s), axis=1))
        energies = -lse / beta + 0.5 * np.sum(Z * Z, axis=1)

        return [
            (symbols[int(best_idx[i])], float(confs[i]), float(energies[i]))
            for i in range(len(buckets))
        ]

    def _query_batch_mlx(
        self,
        buckets: np.ndarray,
        K_fft: np.ndarray,
        *,
        steps: int,
        beta: float,
        clamps: set[str] | None,
    ) -> list[tuple[str, float, float]]:
        symbols, C_mx = self._get_codebook_mx(clamps)
        H_fft_mx = self._get_H_fft_mx()

        b_mx = mx.array(buckets, dtype=mx.int32)
        K_fft_mx = mx.array(K_fft)
        Z = mx.fft.irfft(H_fft_mx[b_mx] * mx.conj(K_fft_mx), n=self.sub_dim, axis=1)

        CT_mx = mx.transpose(C_mx)
        for _ in range(steps):
            logits = beta * (Z @ CT_mx)
            weights = mx.softmax(logits, axis=1)
            Z = weights @ C_mx

        dots = Z @ CT_mx
        best_idx = mx.argmax(dots, axis=1)
        z_norm = mx.sqrt(mx.sum(Z * Z, axis=1))
        best_dots = mx.max(dots, axis=1)
        confs = mx.where(z_norm > 0.0, best_dots / mx.maximum(z_norm, 1e-12), 0.0)

        scaled = beta * dots
        lse = mx.logsumexp(scaled, axis=1)
        energies = -lse / beta + 0.5 * mx.sum(Z * Z, axis=1)

        mx.eval(best_idx, confs, energies)
        best_np = np.asarray(best_idx)
        confs_np = np.asarray(confs)
        energies_np = np.asarray(energies)

        return [
            (symbols[int(best_np[i])], float(confs_np[i]), float(energies_np[i]))
            for i in range(len(buckets))
        ]

    def query_batch_raw(
        self,
        queries: Sequence[tuple[str, str]],
        *,
        backend: str = "auto",
        clamps: set[str] | None = None,
    ) -> list[tuple[str, float, float]]:
        """Unsettled Fourier unbinding argmax with cosine confidence.

        This is raw HRR retrieval with zero Hopfield/EGM clean-up steps, useful
        for separating raw superposition accuracy from settling gains.
        """
        resolved = _resolve_backend(backend)
        if not queries:
            return []
        if backend == "auto" and resolved == "mlx" and len(queries) < 64:
            resolved = "numpy"
        buckets, K_fft = self._prepare_query_batch(queries)
        if resolved == "mlx":
            return self._query_batch_mlx(
                buckets, K_fft, steps=0, beta=1.0, clamps=clamps
            )
        return self._query_batch_numpy(
            buckets, K_fft, steps=0, beta=1.0, clamps=clamps
        )

    def query_batch_settled(
        self,
        queries: Sequence[tuple[str, str]],
        *,
        steps: int = 6,
        beta: float = 16.0,
        backend: str = "auto",
        clamps: set[str] | None = None,
    ) -> list[tuple[str, float, float]]:
        """Run batched Level-2 Modern Hopfield / EGM clean-up settling.

        Returns a list of `(best_symbol, confidence, final_energy)` tuples.
        Supports `backend="auto" | "mlx" | "numpy"` and `.handbook` hard-clamping
        via `clamps`.
        """
        if steps < 1:
            raise ValueError(f"steps must be >= 1, got {steps}")
        if beta <= 0.0:
            raise ValueError(f"beta must be > 0, got {beta}")
        resolved = _resolve_backend(backend)
        if not queries:
            return []
        # For small online batches, Metal/MLX dispatch + eval sync (~6-7 ms on macOS)
        # dominates the tiny matmul; route backend="auto" to NumPy CPU (<0.1 ms) while
        # preserving explicit backend="mlx" and batched GPU execution.
        if backend == "auto" and resolved == "mlx" and len(queries) < 64:
            resolved = "numpy"

        buckets, K_fft = self._prepare_query_batch(queries)
        if resolved == "mlx":
            return self._query_batch_mlx(
                buckets, K_fft, steps=int(steps), beta=float(beta), clamps=clamps
            )
        return self._query_batch_numpy(
            buckets, K_fft, steps=int(steps), beta=float(beta), clamps=clamps
        )

    # ---------------------------------------------------- Reporting & Benchmark

    def density_report(
        self,
        triples: Sequence[tuple[str, str, str]] | None = None,
    ) -> dict[str, Any]:
        """Report tensor, codebook, and sparse-baseline storage metrics.

        Preserves ``compression_ratio`` (``naive_dense_bytes / memory_bytes``)
        for backward compatibility, while also reporting the target codebook
        needed to decode ``H`` (``target_codebook_bytes``,
        ``runtime_codebook_bytes``, ``total_artifact_bytes``) and, when
        ``triples`` is supplied, exact raw and ``gzip`` sparse-triple
        baselines (``raw_triples_bytes``, ``gzip_triples_bytes``,
        ``vs_raw_triples_ratio``, ``vs_gzip_triples_ratio``).
        """
        n_triples = int(self._n_triples)
        memory_bytes = int(self.H.nbytes)
        bytes_per_triple = float(memory_bytes / n_triples) if n_triples > 0 else 0.0
        n_symbols = len(self._symbols)
        n_targets = len(self._target_list)
        naive_dense_bytes = int(n_symbols * n_symbols * 4)
        compression_ratio = (
            float(naive_dense_bytes / memory_bytes) if memory_bytes > 0 else 0.0
        )

        # Decoding H requires the target symbol list (persisted as JSON in organ
        # metadata) and builds an (n_targets, sub_dim) float32 codebook in RAM.
        target_codebook_bytes = len(
            json.dumps(self._target_list, separators=(",", ":")).encode("utf-8")
        )
        runtime_codebook_bytes = int(n_targets * self.sub_dim * 4)
        total_artifact_bytes = memory_bytes + target_codebook_bytes

        raw_triples_bytes: int | None = None
        gzip_triples_bytes: int | None = None
        vs_raw_triples_ratio: float | None = None
        vs_gzip_triples_ratio: float | None = None
        if triples is not None:
            raw_payload = "\n".join(
                f"{entity}\t{relation}\t{target}"
                for entity, relation, target in triples
            ).encode("utf-8")
            raw_triples_bytes = len(raw_payload)
            gzip_triples_bytes = len(
                gzip.compress(raw_payload, compresslevel=9, mtime=0)
            )
            vs_raw_triples_ratio = (
                float(raw_triples_bytes / total_artifact_bytes)
                if total_artifact_bytes > 0
                else 0.0
            )
            vs_gzip_triples_ratio = (
                float(gzip_triples_bytes / total_artifact_bytes)
                if total_artifact_bytes > 0
                else 0.0
            )

        return {
            "n_triples": n_triples,
            "n_symbols": n_symbols,
            "n_targets": n_targets,
            "dim": self.dim,
            "n_buckets": self.n_buckets,
            "sub_dim": self.sub_dim,
            "storage_dtype": str(self.H.dtype),
            "memory_bytes": memory_bytes,
            "target_codebook_bytes": target_codebook_bytes,
            "runtime_codebook_bytes": runtime_codebook_bytes,
            "total_artifact_bytes": total_artifact_bytes,
            "bytes_per_triple": bytes_per_triple,
            "naive_dense_bytes": naive_dense_bytes,
            "compression_ratio": compression_ratio,
            "raw_triples_bytes": raw_triples_bytes,
            "gzip_triples_bytes": gzip_triples_bytes,
            "vs_raw_triples_ratio": vs_raw_triples_ratio,
            "vs_gzip_triples_ratio": vs_gzip_triples_ratio,
        }

    @staticmethod
    def _recall_for(
        preds: Sequence[str], expected: Sequence[str]
    ) -> float:
        return float(
            sum(p == e for p, e in zip(preds, expected)) / max(len(expected), 1)
        )

    def _evaluate_refine_mode(
        self,
        triples: list[tuple[str, str, str]],
        *,
        refine: bool,
        steps: int,
        beta: float,
    ) -> dict[str, Any]:
        mem = HierarchicalHolographicEGM(
            dim=self.dim,
            n_buckets=self.n_buckets,
            sub_dim=self.sub_dim,
            storage_dtype="float16" if self.storage_dtype == np.float16 else "float32",
            refine_steps=self.refine_steps,
            refine_beta=self.refine_beta,
        )
        queries = [(e, r) for e, r, _ in triples]
        expected = [t for _, _, t in triples]
        t0 = time.perf_counter()
        mem.store_batch(triples, refine=refine)
        store_elapsed_s = time.perf_counter() - t0
        raw_preds = [
            sym
            for sym, _, _ in mem.query_batch_raw(queries, backend="numpy")
        ]
        settled_preds = [
            sym
            for sym, _, _ in mem.query_batch_settled(
                queries, steps=steps, beta=beta, backend="numpy"
            )
        ]
        raw_recall = self._recall_for(raw_preds, expected)
        settled_recall = self._recall_for(settled_preds, expected)
        return {
            "refine": bool(refine),
            "store_elapsed_s": store_elapsed_s,
            "raw_recall": raw_recall,
            "settled_recall": settled_recall,
            "settled_delta": float(settled_recall - raw_recall),
        }

    def scale_benchmark(
        self,
        n_triples: int = 1500,
        *,
        n_relations: int = 16,
        n_targets: int = 64,
        steps: int = 6,
        beta: float = 16.0,
        timing_repeats: int = 5,
    ) -> dict[str, Any]:
        """Store `n_triples` synthetic structured relations and benchmark recall,
        compression ratio, and NumPy vs MLX GPU query throughput.

        Reports both pure additive HRR (`refine=False`) and supervised
        cross-talk-refined (`refine=True`) recall, raw vs Hopfield-settled
        deltas, and a sequential multi-batch `store_batch` retention metric.
        """
        target_mem = (
            self
            if self._n_triples == 0
            else HierarchicalHolographicEGM(
                dim=self.dim,
                n_buckets=self.n_buckets,
                sub_dim=self.sub_dim,
                storage_dtype="float16" if self.storage_dtype == np.float16 else "float32",
                refine_steps=self.refine_steps,
                refine_beta=self.refine_beta,
            )
        )

        relations = [f"rel_{r:02d}" for r in range(n_relations)]
        targets = [f"target_{t:03d}" for t in range(n_targets)]
        triples: list[tuple[str, str, str]] = [
            (
                f"entity_{i:04d}",
                relations[i % n_relations],
                targets[(i * 7 + (i // n_relations) * 3) % n_targets],
            )
            for i in range(n_triples)
        ]
        queries = [(e, r) for e, r, _ in triples]
        expected = [t for _, _, t in triples]

        t0 = time.perf_counter()
        target_mem.store_batch(triples)
        store_elapsed_s = time.perf_counter() - t0

        report = target_mem.density_report(triples=triples)

        # Warmup & benchmark NumPy
        np_results = target_mem.query_batch_settled(
            queries, steps=steps, beta=beta, backend="numpy"
        )
        t0 = time.perf_counter()
        for _ in range(timing_repeats):
            np_results = target_mem.query_batch_settled(
                queries, steps=steps, beta=beta, backend="numpy"
            )
        numpy_elapsed_s = (time.perf_counter() - t0) / timing_repeats
        numpy_qps = float(n_triples / numpy_elapsed_s) if numpy_elapsed_s > 0 else 0.0
        numpy_preds = [sym for sym, _, _ in np_results]
        numpy_recall = float(
            sum(p == e for p, e in zip(numpy_preds, expected)) / max(n_triples, 1)
        )
        raw_results = target_mem.query_batch_raw(queries, backend="numpy")
        raw_preds = [sym for sym, _, _ in raw_results]
        raw_recall = float(
            sum(p == e for p, e in zip(raw_preds, expected)) / max(n_triples, 1)
        )
        raw_delta = float(numpy_recall - raw_recall)

        mlx_elapsed_s: float | None = None
        mlx_qps: float | None = None
        mlx_recall: float | None = None
        mlx_speedup: float | None = None
        backends_match = True

        if HAS_MLX:
            # Warmup & benchmark MLX GPU
            mlx_results = target_mem.query_batch_settled(
                queries, steps=steps, beta=beta, backend="mlx"
            )
            t0 = time.perf_counter()
            for _ in range(timing_repeats):
                mlx_results = target_mem.query_batch_settled(
                    queries, steps=steps, beta=beta, backend="mlx"
                )
            mlx_elapsed_s = (time.perf_counter() - t0) / timing_repeats
            mlx_qps = float(n_triples / mlx_elapsed_s) if mlx_elapsed_s > 0 else 0.0
            mlx_preds = [sym for sym, _, _ in mlx_results]
            mlx_recall = float(
                sum(p == e for p, e in zip(mlx_preds, expected)) / max(n_triples, 1)
            )
            backends_match = numpy_preds == mlx_preds
            if mlx_elapsed_s > 0:
                mlx_speedup = float(numpy_elapsed_s / mlx_elapsed_s)

        # Pure additive HRR (zero supervised refinement).
        refine_false = self._evaluate_refine_mode(
            triples, refine=False, steps=steps, beta=beta
        )
        refine_true = {
            "refine": True,
            "store_elapsed_s": float(store_elapsed_s),
            "raw_recall": raw_recall,
            "settled_recall": numpy_recall,
            "settled_delta": raw_delta,
            "numpy_recall": numpy_recall,
            "mlx_recall": mlx_recall,
        }

        # Sequential multi-batch retention (two store_batch calls).
        split = max(1, n_triples // 2)
        batch1 = triples[:split]
        batch2 = triples[split:]
        multi_mem = HierarchicalHolographicEGM(
            dim=self.dim,
            n_buckets=self.n_buckets,
            sub_dim=self.sub_dim,
            storage_dtype="float16" if self.storage_dtype == np.float16 else "float32",
            refine_steps=self.refine_steps,
            refine_beta=self.refine_beta,
        )
        multi_mem.store_batch(batch1, refine=True)
        if batch2:
            multi_mem.store_batch(batch2, refine=True)
        all_queries = [(e, r) for e, r, _ in batch1 + batch2]
        all_expected = [t for _, _, t in batch1 + batch2]
        settled_all = [
            sym
            for sym, _, _ in multi_mem.query_batch_settled(
                all_queries, steps=steps, beta=beta, backend="numpy"
            )
        ]
        batch1_recall = self._recall_for(settled_all[: len(batch1)], expected[: len(batch1)])
        batch2_recall = self._recall_for(
            settled_all[len(batch1) :], expected[len(batch1) :]
        )
        combined_recall = self._recall_for(settled_all, all_expected)
        multi_batch = {
            "refine": True,
            "batch_size": len(batch1),
            "batch1_recall": batch1_recall,
            "batch2_recall": batch2_recall,
            "combined_recall": combined_recall,
        }

        return {
            **report,
            "store_elapsed_s": store_elapsed_s,
            "exact_recall": mlx_recall if mlx_recall is not None else numpy_recall,
            "numpy_recall": numpy_recall,
            "mlx_recall": mlx_recall,
            "raw_recall": raw_recall,
            "settled_recall": numpy_recall,
            "settled_delta": raw_delta,
            "refine_true": refine_true,
            "refine_false": refine_false,
            "refine_true_recall": numpy_recall,
            "refine_false_recall": refine_false["settled_recall"],
            "multi_batch_retention": multi_batch,
            "backends_match": backends_match,
            "numpy_elapsed_s": numpy_elapsed_s,
            "numpy_queries_per_sec": numpy_qps,
            "mlx_available": HAS_MLX,
            "mlx_elapsed_s": mlx_elapsed_s,
            "mlx_queries_per_sec": mlx_qps,
            "mlx_speedup": mlx_speedup,
        }


def scale_benchmark(
    n_triples: int = 1500,
    *,
    dim: int = 1024,
    n_buckets: int = 16,
    sub_dim: int = 512,
    n_relations: int = 16,
    n_targets: int = 64,
    steps: int = 6,
    beta: float = 16.0,
) -> dict[str, Any]:
    """Module-level convenience wrapper for `HierarchicalHolographicEGM.scale_benchmark`."""
    mem = HierarchicalHolographicEGM(dim=dim, n_buckets=n_buckets, sub_dim=sub_dim)
    return mem.scale_benchmark(
        n_triples=n_triples,
        n_relations=n_relations,
        n_targets=n_targets,
        steps=steps,
        beta=beta,
    )

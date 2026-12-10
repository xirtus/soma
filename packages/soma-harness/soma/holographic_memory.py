# SPDX-License-Identifier: GPL-3.0-or-later
"""Holographic Episodic Memory & Active Forgetting.

Fixed-size long-horizon episodic memory backed by unitary HRR superposition
(``H`` of shape ``(n_shards, dim)``) with exponential active forgetting and
Modern Hopfield / EGM clean-up settling:

  - Every ``remember(topic, context_key, outcome, salience=...)`` applies active
    exponential forgetting (``H *= decay``) so old unreinforced traces fade
    away and total superposition norm stays bounded forever in O(1) memory.
  - Repeatedly reinforced invariants stay sharply recallable via
    ``recall(topic, context_key)`` and accumulate verified salience until they
    cross ``promote_threshold`` in ``ready_for_handbook_promotion()``, ready
    to crystallize into exact ``.handbook`` truth.
  - Atomic persistence via ``save(path)`` / ``load(path)`` (``.npz`` + ``.json``).
"""
from __future__ import annotations

import hashlib
import io
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from egm.holographic import _hopfield_energy, hrr_bind, hrr_unbind, make_unitary_vector
from soma.util import atomic_write

SCHEMA_VERSION = "soma.holographic_memory/1"


def _resolve_paths(path: str | Path) -> tuple[Path, Path]:
    """Resolve ``(.npz, .json)`` paths for either a directory or file stem."""
    target = Path(path)
    if target.suffix in {".npz", ".json"}:
        stem = target.with_suffix("")
        return stem.with_suffix(".npz"), stem.with_suffix(".json")
    return target / "holographic_memory.npz", target / "holographic_memory.json"


class HolographicEpisodicMemory:
    """Fixed-size sharded holographic episodic memory with active forgetting.

    Stores episodic associations ``(topic, context_key) -> outcome`` inside a
    fixed-size float32 superposition tensor ``H`` of shape ``(n_shards, dim)``.
    Active exponential decay (``H *= decay``) ensures one-off noisy episodes
    fade without growing memory bytes, while reinforced invariants remain
    sharply recallable and graduate into ``ready_for_handbook_promotion()``.
    """

    def __init__(
        self,
        dim: int = 1024,
        n_shards: int = 4,
        decay: float = 0.92,
        promote_threshold: float = 3.0,
    ) -> None:
        if dim < 2:
            raise ValueError(f"dim must be >= 2, got {dim}")
        if n_shards < 1:
            raise ValueError(f"n_shards must be >= 1, got {n_shards}")
        if not math.isfinite(decay) or not (0.0 < decay <= 1.0):
            raise ValueError(f"decay must be in (0, 1], got {decay}")
        if not math.isfinite(promote_threshold) or promote_threshold <= 0.0:
            raise ValueError(
                f"promote_threshold must be > 0, got {promote_threshold}"
            )

        self.dim = int(dim)
        self.n_shards = int(n_shards)
        self.decay = float(decay)
        self.promote_threshold = float(promote_threshold)
        self.H = np.zeros((self.n_shards, self.dim), dtype=np.float32)

        self._vec_cache: dict[str, np.ndarray] = {}
        self._outcome_list: list[str] = []
        self._outcome_set: set[str] = set()
        self._codebook_matrix: np.ndarray | None = None
        self._invariants: dict[tuple[str, str, str], dict[str, Any]] = {}
        self._total_writes: int = 0

    @property
    def memory_bytes(self) -> int:
        """Exact byte size of the fixed-size holographic tensor ``H``."""
        return int(self.H.nbytes)

    def shard_for(self, topic: str, context_key: str) -> int:
        """Deterministic shard index for ``(topic, context_key)``."""
        digest = hashlib.sha256(f"{topic}\x00{context_key}".encode("utf-8")).digest()
        return int.from_bytes(digest[:8], "little") % self.n_shards

    def vector(self, symbol: str) -> np.ndarray:
        """Return cached deterministic unitary vector for ``symbol``."""
        vec = self._vec_cache.get(symbol)
        if vec is None:
            vec = make_unitary_vector(symbol, self.dim)
            self._vec_cache[symbol] = vec
        return vec

    def remember(
        self,
        topic: str,
        context_key: str,
        outcome: str,
        *,
        salience: float = 1.0,
    ) -> None:
        """Apply active exponential forgetting and reinforce ``(topic, context_key) -> outcome``."""
        sal = float(salience)
        if not math.isfinite(sal) or sal <= 0.0:
            raise ValueError(f"salience must be finite and > 0, got {salience}")

        # Active exponential forgetting across all old unreinforced traces.
        self.H *= np.float32(self.decay)

        if outcome not in self._outcome_set:
            self._outcome_set.add(outcome)
            self._outcome_list.append(outcome)
            self._codebook_matrix = None

        key = hrr_bind(self.vector(topic), self.vector(context_key))
        bound = hrr_bind(key, self.vector(outcome))
        shard = self.shard_for(topic, context_key)
        self.H[shard] += np.asarray(sal * bound, dtype=np.float32)

        inv_key = (topic, context_key, outcome)
        rec = self._invariants.get(inv_key)
        if rec is None:
            self._invariants[inv_key] = {
                "cumulative_salience": sal,
                "reinforcements": 1,
            }
        else:
            rec["cumulative_salience"] = float(rec["cumulative_salience"]) + sal
            rec["reinforcements"] = int(rec["reinforcements"]) + 1

        self._total_writes += 1

    def _unbind_raw(self, topic: str, context_key: str) -> np.ndarray:
        key = hrr_bind(self.vector(topic), self.vector(context_key))
        shard = self.shard_for(topic, context_key)
        return hrr_unbind(self.H[shard].astype(np.float64), key)

    def _get_codebook(
        self, clamps: set[str] | None = None
    ) -> tuple[list[str], np.ndarray]:
        if clamps is None:
            if not self._outcome_list:
                raise ValueError(
                    "episodic memory is empty; call remember() before recall()"
                )
            if self._codebook_matrix is None:
                self._codebook_matrix = np.stack(
                    [self.vector(s) for s in self._outcome_list],
                    axis=0,
                ).astype(np.float64, copy=False)
            return self._outcome_list, self._codebook_matrix

        if not clamps:
            raise ValueError("clamps must be a non-empty set when provided")
        allowed = [s for s in self._outcome_list if s in clamps]
        extra = sorted(s for s in clamps if s not in self._outcome_set)
        allowed.extend(extra)
        C = np.stack([self.vector(s) for s in allowed], axis=0).astype(
            np.float64, copy=False
        )
        return allowed, C

    def trace_strength(self, topic: str, context_key: str, outcome: str) -> float:
        """Raw unbound projection of ``(topic, context_key)`` onto ``outcome``."""
        z = self._unbind_raw(topic, context_key)
        return float(np.dot(z, self.vector(outcome)))

    def recall(
        self,
        topic: str,
        context_key: str,
        *,
        steps: int = 6,
        beta: float = 12.0,
        clamps: set[str] | None = None,
    ) -> tuple[str, float, float]:
        """Retrieve the highest-salience settled outcome via Modern Hopfield / EGM clean-up.

        Returns ``(best_outcome, confidence, final_energy)``.
        """
        if steps < 1:
            raise ValueError(f"steps must be >= 1, got {steps}")
        if not math.isfinite(beta) or beta <= 0.0:
            raise ValueError(f"beta must be finite and > 0, got {beta}")

        z = self._unbind_raw(topic, context_key)
        outcomes, C = self._get_codebook(clamps)
        beta_f = float(beta)

        for _ in range(int(steps)):
            logits = beta_f * (C @ z)
            logits -= float(np.max(logits))
            weights = np.exp(logits)
            weights /= float(np.sum(weights))
            z = weights @ C

        final_energy = _hopfield_energy(C, z, beta_f)
        z_norm = float(np.linalg.norm(z))
        dots = C @ z
        best_idx = int(np.argmax(dots))
        confidence = float(dots[best_idx] / z_norm) if z_norm > 0.0 else 0.0
        return outcomes[best_idx], confidence, final_energy

    def ready_for_handbook_promotion(self) -> list[dict[str, Any]]:
        """Return invariants whose cumulative verified salience crossed ``promote_threshold``."""
        promoted: list[dict[str, Any]] = []
        for (topic, context_key, outcome), rec in self._invariants.items():
            cum = float(rec["cumulative_salience"])
            if cum >= self.promote_threshold:
                promoted.append(
                    {
                        "topic": topic,
                        "context_key": context_key,
                        "outcome": outcome,
                        "cumulative_salience": cum,
                        "reinforcements": int(rec["reinforcements"]),
                    }
                )
        promoted.sort(
            key=lambda item: (
                -item["cumulative_salience"],
                item["topic"],
                item["context_key"],
                item["outcome"],
            )
        )
        return promoted

    def save(self, path: str | Path) -> None:
        """Atomically persist ``H`` (``.npz``) and metadata/invariants (``.json``)."""
        npz_path, json_path = _resolve_paths(path)
        npz_path.parent.mkdir(parents=True, exist_ok=True)

        buf = io.BytesIO()
        np.savez(buf, H=np.ascontiguousarray(self.H, dtype=np.float32))
        atomic_write(npz_path, buf.getvalue())

        invariants_payload = [
            {
                "topic": topic,
                "context_key": context_key,
                "outcome": outcome,
                "cumulative_salience": float(rec["cumulative_salience"]),
                "reinforcements": int(rec["reinforcements"]),
            }
            for (topic, context_key, outcome), rec in sorted(self._invariants.items())
        ]
        meta_payload = {
            "schema": SCHEMA_VERSION,
            "dim": self.dim,
            "n_shards": self.n_shards,
            "decay": self.decay,
            "promote_threshold": self.promote_threshold,
            "total_writes": self._total_writes,
            "outcomes": list(self._outcome_list),
            "invariants": invariants_payload,
        }
        atomic_write(
            json_path,
            json.dumps(meta_payload, ensure_ascii=False, indent=2) + "\n",
        )

    @classmethod
    def load(cls, path: str | Path) -> HolographicEpisodicMemory:
        """Load a persisted ``HolographicEpisodicMemory`` from ``path``."""
        npz_path, json_path = _resolve_paths(path)
        if not npz_path.is_file():
            raise FileNotFoundError(f"missing holographic memory weights: {npz_path}")
        if not json_path.is_file():
            raise FileNotFoundError(f"missing holographic memory metadata: {json_path}")

        meta = json.loads(json_path.read_text("utf-8"))
        with np.load(npz_path, allow_pickle=False) as data:
            H = np.asarray(data["H"], dtype=np.float32)

        if H.ndim != 2:
            raise ValueError(f"expected 2D tensor H, got shape {H.shape}")
        n_shards, dim = int(H.shape[0]), int(H.shape[1])

        mem = cls(
            dim=dim,
            n_shards=n_shards,
            decay=float(meta.get("decay", 0.92)),
            promote_threshold=float(meta.get("promote_threshold", 3.0)),
        )
        mem.H = H.copy()
        mem._total_writes = int(meta.get("total_writes", 0))

        outcomes = list(meta.get("outcomes", []))
        mem._outcome_list = outcomes
        mem._outcome_set = set(outcomes)
        mem._codebook_matrix = None

        for entry in meta.get("invariants", []):
            inv_key = (
                str(entry["topic"]),
                str(entry["context_key"]),
                str(entry["outcome"]),
            )
            mem._invariants[inv_key] = {
                "cumulative_salience": float(entry["cumulative_salience"]),
                "reinforcements": int(entry["reinforcements"]),
            }
            if inv_key[2] not in mem._outcome_set:
                mem._outcome_set.add(inv_key[2])
                mem._outcome_list.append(inv_key[2])

        return mem

"""Holographic Superposition EGM: HRR / VSA + Modern Hopfield Clean-Up Settling.

Pure NumPy FFT-based Holographic Reduced Representations (HRR) coupled with
EGM / Modern Hopfield iterative energy clean-up settling:

  - Unitary circular convolution binding (`hrr_bind`) and exact involution
    unbinding (`hrr_involution`, `hrr_unbind`) with unit-magnitude FFT phases
    so repeated binding never decays vector norms.
  - `HolographicFactorMemory`: fixed-size sharded holographic superposition
    tensor `H` of shape `(n_shards, dim)` storing arbitrary relational triples
    `(entity, relation, target)` in O(1) memory, with iterative Hopfield / EGM
    clean-up settling (`query_settled`) and optional `.handbook` hard-clamping.
  - First-class `soma.craft/0.2` (`kind = "organ"`) GGUF export via
    `export_organ_craft`.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import soma_contract as sc

from .organ import export_organ_craft, load_organ_gguf


# ------------------------------------------------------------------ HRR / VSA

def hrr_bind(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Bind two 1D vectors via circular convolution in the Fourier domain."""
    a_arr = np.asarray(a, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)
    if a_arr.ndim != 1 or b_arr.ndim != 1 or a_arr.shape != b_arr.shape:
        raise ValueError(
            f"hrr_bind requires 1D arrays of equal length, got {a_arr.shape} and {b_arr.shape}"
        )
    return np.fft.irfft(np.fft.rfft(a_arr) * np.fft.rfft(b_arr), n=len(a_arr))


def hrr_involution(a: np.ndarray) -> np.ndarray:
    """Return the involution (approximate inverse; exact for unitary vectors)."""
    a_arr = np.asarray(a, dtype=np.float64)
    if a_arr.ndim != 1:
        raise ValueError(f"hrr_involution requires a 1D array, got shape {a_arr.shape}")
    a_inv = np.empty_like(a_arr)
    a_inv[0] = a_arr[0]
    a_inv[1:] = a_arr[1:][::-1]
    return a_inv


def hrr_unbind(superposition: np.ndarray, key: np.ndarray) -> np.ndarray:
    """Unbind `key` from `superposition` via circular correlation."""
    return hrr_bind(superposition, hrr_involution(key))


def make_unitary_vector(symbol: str, dim: int = 1024) -> np.ndarray:
    """Create a deterministic real unitary phase vector for `symbol`.

    All FFT frequency bins have unit magnitude `|F_k| = 1`, which guarantees:
      - `||v||_2 = 1.0` (by Parseval's theorem)
      - Repeated `hrr_bind` never decays or explodes vector norm
      - `hrr_involution(v)` is the exact circular-convolution inverse of `v`
    """
    if dim < 2:
        raise ValueError(f"dim must be >= 2, got {dim}")
    digest = hashlib.sha256(f"soma.hrr.v1:{dim}:{symbol}".encode("utf-8")).digest()
    seed = int.from_bytes(digest[:8], "little")
    rng = np.random.default_rng(seed)

    n_freq = dim // 2 + 1
    spec = np.empty(n_freq, dtype=np.complex128)
    spec[0] = 1.0 if int(rng.integers(0, 2)) else -1.0
    if dim % 2 == 0:
        angles = rng.uniform(-np.pi, np.pi, size=n_freq - 2)
        spec[1:-1] = np.exp(1j * angles)
        spec[-1] = 1.0 if int(rng.integers(0, 2)) else -1.0
    else:
        angles = rng.uniform(-np.pi, np.pi, size=n_freq - 1)
        spec[1:] = np.exp(1j * angles)

    return np.fft.irfft(spec, n=dim)


def _hopfield_energy(C: np.ndarray, z: np.ndarray, beta: float) -> float:
    """Modern Hopfield / EGM clean-up energy:
        E(z) = -(1/beta) * logsumexp(beta * C @ z) + 0.5 * ||z||^2
    """
    logits = beta * (C @ z)
    max_logit = float(np.max(logits))
    lse = max_logit + float(np.log(np.sum(np.exp(logits - max_logit))))
    return float(-lse / beta + 0.5 * float(np.dot(z, z)))


# ----------------------------------------------------- HolographicFactorMemory

class HolographicFactorMemory:
    """Fixed-size sharded holographic superposition memory with EGM clean-up.

    Stores arbitrary relational triples `(entity, relation, target)` in a
    fixed-size float32 tensor `H` of shape `(n_shards, dim)` sharded by
    deterministic relation hash, independent of the number of stored facts.
    """

    def __init__(self, dim: int = 1024, n_shards: int = 4) -> None:
        if dim < 2:
            raise ValueError(f"dim must be >= 2, got {dim}")
        if n_shards < 1:
            raise ValueError(f"n_shards must be >= 1, got {n_shards}")
        self.dim = int(dim)
        self.n_shards = int(n_shards)
        self.H = np.zeros((self.n_shards, self.dim), dtype=np.float32)

        self._vec_cache: dict[str, np.ndarray] = {}
        self._symbols: set[str] = set()
        self._target_list: list[str] = []
        self._target_set: set[str] = set()
        self._codebook_matrix: np.ndarray | None = None
        self._n_triples: int = 0

    def shard_for_relation(self, relation: str) -> int:
        """Deterministic shard index for `relation`."""
        digest = hashlib.sha256(relation.encode("utf-8")).digest()
        return int.from_bytes(digest[:8], "little") % self.n_shards

    def vector(self, symbol: str) -> np.ndarray:
        """Return cached deterministic unitary vector for `symbol`."""
        vec = self._vec_cache.get(symbol)
        if vec is None:
            vec = make_unitary_vector(symbol, self.dim)
            self._vec_cache[symbol] = vec
        return vec

    def store(
        self,
        entity: str,
        relation: str,
        target: str,
        *,
        weight: float = 1.0,
    ) -> None:
        """Bind `(entity, relation, target)` and superpose into `H[shard]`."""
        self._symbols.add(entity)
        self._symbols.add(relation)
        self._symbols.add(target)
        if target not in self._target_set:
            self._target_set.add(target)
            self._target_list.append(target)
            self._codebook_matrix = None

        v_entity = self.vector(entity)
        v_relation = self.vector(relation)
        v_target = self.vector(target)

        key = hrr_bind(v_entity, v_relation)
        bound = hrr_bind(key, v_target)
        shard = self.shard_for_relation(relation)
        self.H[shard] += np.asarray(float(weight) * bound, dtype=np.float32)
        self._n_triples += 1

    def _unbind_raw(self, entity: str, relation: str) -> np.ndarray:
        key = hrr_bind(self.vector(entity), self.vector(relation))
        shard = self.shard_for_relation(relation)
        return hrr_unbind(self.H[shard].astype(np.float64), key)

    def _get_codebook(self, clamps: set[str] | None = None) -> tuple[list[str], np.ndarray]:
        if clamps is None:
            if not self._target_list:
                raise ValueError("codebook is empty; store at least one triple first")
            if self._codebook_matrix is None:
                self._codebook_matrix = np.stack(
                    [self.vector(s) for s in self._target_list],
                    axis=0,
                ).astype(np.float64, copy=False)
            return self._target_list, self._codebook_matrix

        if not clamps:
            raise ValueError("clamps must be a non-empty set when provided")
        allowed = [s for s in self._target_list if s in clamps]
        extra = sorted(s for s in clamps if s not in self._target_set)
        allowed.extend(extra)
        C = np.stack([self.vector(s) for s in allowed], axis=0).astype(np.float64, copy=False)
        return allowed, C

    def query_raw(self, entity: str, relation: str) -> tuple[str, float]:
        """Unbind `(entity, relation)` from `H[shard]` and return `(best_symbol, cosine)`."""
        z = self._unbind_raw(entity, relation)
        symbols, C = self._get_codebook(None)
        z_norm = float(np.linalg.norm(z))
        dots = C @ z
        best_idx = int(np.argmax(dots))
        confidence = float(dots[best_idx] / z_norm) if z_norm > 0.0 else 0.0
        return symbols[best_idx], confidence

    def raw_energy(
        self,
        entity: str,
        relation: str,
        *,
        beta: float = 12.0,
        clamps: set[str] | None = None,
    ) -> float:
        """Compute the initial Modern Hopfield energy before clean-up settling."""
        z0 = self._unbind_raw(entity, relation)
        _, C = self._get_codebook(clamps)
        return _hopfield_energy(C, z0, float(beta))

    def query_settled(
        self,
        entity: str,
        relation: str,
        *,
        steps: int = 8,
        beta: float = 12.0,
        clamps: set[str] | None = None,
    ) -> tuple[str, float, float]:
        """Run Modern Hopfield / EGM clean-up settling on the unbound vector.

        Iterates `z_{t+1} = softmax(beta * C @ z_t) @ C` (restricting `C` to
        `clamps` when provided for `.handbook` hard-clamping) to strip
        superposition cross-talk noise and snap cleanly to the target symbol.

        Returns `(best_symbol, confidence, final_energy)`.
        """
        if steps < 1:
            raise ValueError(f"steps must be >= 1, got {steps}")
        if beta <= 0.0:
            raise ValueError(f"beta must be > 0, got {beta}")

        z = self._unbind_raw(entity, relation)
        symbols, C = self._get_codebook(clamps)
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
        return symbols[best_idx], confidence, final_energy

    def density_report(self) -> dict[str, Any]:
        """Compare fixed-size holographic tensor memory against a naive dense N x N float32 matrix."""
        n_triples = int(self._n_triples)
        memory_bytes = int(self.H.nbytes)
        bytes_per_triple = float(memory_bytes / n_triples) if n_triples > 0 else 0.0
        n_symbols = len(self._symbols)
        naive_dense_bytes = int(n_symbols * n_symbols * 4)
        compression_ratio = (
            float(naive_dense_bytes / memory_bytes) if memory_bytes > 0 else 0.0
        )
        return {
            "n_triples": n_triples,
            "memory_bytes": memory_bytes,
            "bytes_per_triple": bytes_per_triple,
            "naive_dense_bytes": naive_dense_bytes,
            "compression_ratio": compression_ratio,
        }

    def export_as_organ(
        self,
        out_dir: Path | str,
        *,
        name: str,
        version: str,
        base_model_id: str,
        base_hash: str,
        domains: Sequence[str] = ("holographic",),
    ) -> Path:
        """Export `H` and codebook metadata as a verified `soma.craft/0.2` organ craft."""
        gguf_metadata: dict[str, Any] = {
            "egm.holographic.dim": int(self.dim),
            "egm.holographic.n_shards": int(self.n_shards),
            "egm.holographic.n_triples": int(self._n_triples),
            "egm.holographic.targets_json": json.dumps(self._target_list),
            "egm.holographic.symbols_json": json.dumps(sorted(self._symbols)),
        }
        return export_organ_craft(
            model_weights={"H": np.ascontiguousarray(self.H, dtype=np.float32)},
            out_dir=Path(out_dir),
            name=name,
            version=version,
            base_model_id=base_model_id,
            base_hash=base_hash,
            organ_name="holographic_memory",
            verifier="holographic_hrr",
            domains=domains,
            keywords=("holographic", "hrr", "vsa", "superposition", "memory"),
            description=(
                f"Holographic superposition EGM organ "
                f"({self.n_shards}x{self.dim}, {self._n_triples} triples)"
            ),
            gguf_metadata=gguf_metadata,
        )

    @classmethod
    def from_organ_craft(
        cls,
        craft_dir: Path | str,
        *,
        base_hash: str | None = None,
    ) -> HolographicFactorMemory:
        """Load a verified holographic organ craft back into a `HolographicFactorMemory`."""
        craft_path = Path(craft_dir)
        manifest = sc.verify_craft_dir(craft_path, base_hash=base_hash)
        if manifest["kind"] != "organ":
            raise ValueError(f"expected craft kind='organ', got {manifest['kind']!r}")
        weights_path = craft_path / manifest["organ"]["weights"]
        metadata, tensors = load_organ_gguf(weights_path)
        H = np.asarray(tensors["H"], dtype=np.float32)
        n_shards, dim = H.shape
        mem = cls(dim=dim, n_shards=n_shards)
        mem.H = H.copy()
        mem._n_triples = int(metadata.get("egm.holographic.n_triples", 0))
        targets = json.loads(metadata.get("egm.holographic.targets_json", "[]"))
        symbols = json.loads(metadata.get("egm.holographic.symbols_json", "[]"))
        mem._target_list = list(targets)
        mem._target_set = set(targets)
        mem._symbols = set(symbols) | mem._target_set
        mem._codebook_matrix = None
        return mem

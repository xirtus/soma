# SPDX-License-Identifier: GPL-3.0-or-later
"""Next-Wave Agent Dispatch & RSI Infrastructure for Zebra/Fnords and Vegavis.

Implements four composable primitives:
- :class:`KvFetchCacheManager` (`KVFetch`, arXiv:2610.08811): Fixed-capacity
  hot KV slot cache backed by an O(1) 4-bit symmetric-quantized cold tier with
  monotone-pointer sequential successor prefetching.
- :class:`AdaptiveVerifierCalibrator` & :class:`OracleDiscScheduler`
  (`ORACLE/DISC`, arXiv:2607.22465): Task-typed accuracy/latency EMA calibrator
  with delayed verifier feedback and DISC KV-budget admission & cloud diversion
  gated by :class:`soma.anthropic_bridge.MonthlyBudgetGuard`.
- :class:`ReversibleActionSandbox` (`TimeTravelContainer`, arXiv:2611.32255):
  Copy-on-Write workspace fork/commit/rollback using APFS ``cp -cRP`` with
  portable ``shutil.copytree`` fallback and bit-exact SHA-256 tree verification.
- :class:`EprMemoryGate` (Entry-Propagation-Recovery): Screens episodic memories
  against ground-truth verifier/environment invariants and quarantines stale or
  contradicted entries with structured reasons prior to context injection.
"""
from __future__ import annotations

import hashlib
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

from .anthropic_bridge import (
    DEFAULT_MODEL,
    BudgetExceededError,
    MonthlyBudgetGuard,
    estimate_cost_usd,
)

TASK_TYPES: tuple[str, ...] = ("code", "math", "os_action", "general")

_TASK_KEYWORDS: dict[str, tuple[str, ...]] = {
    "os_action": (
        "click",
        "browser",
        "window",
        "vegavis",
        "screenshot",
        "mouse",
        "keyboard",
        "shell",
        "terminal",
        "launch",
        "process",
        "desktop",
        "directory",
        "filesystem",
        "os_action",
        "gui",
    ),
    "code": (
        "python",
        "rust",
        "typescript",
        "javascript",
        "function",
        "class",
        "pytest",
        "compile",
        "refactor",
        "debug",
        "syntax",
        "shader",
        "wgsl",
        "patch",
        "git",
        "def ",
        "import ",
        "code",
    ),
    "math": (
        "prove",
        "theorem",
        "equation",
        "integral",
        "derivative",
        "matrix",
        "eigen",
        "probability",
        "algebra",
        "geometry",
        "polynomial",
        "prime",
        "solve ",
        "calculate",
        "math",
    ),
}


def classify_task(prompt: str, task_type: str | None = None) -> str:
    """Classify a prompt into ``code``, ``math``, ``os_action``, or ``general``."""
    if task_type is not None:
        normalized = task_type.strip().lower()
        if normalized in TASK_TYPES:
            return normalized
        raise ValueError(f"unsupported task_type {task_type!r}; expected one of {TASK_TYPES}")

    lowered = prompt.lower()
    scores: dict[str, int] = {
        kind: sum(1 for kw in keywords if kw in lowered)
        for kind, keywords in _TASK_KEYWORDS.items()
    }
    best_kind = max(scores, key=lambda k: scores[k])
    return best_kind if scores[best_kind] > 0 else "general"


# ---------------------------------------------------------------------------
# 1. KVFetch: Hot/4-bit-Cold KV Cache with Monotone-Pointer Prefetch
# ---------------------------------------------------------------------------


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    va = np.asarray(a, dtype=np.float64).reshape(-1)
    vb = np.asarray(b, dtype=np.float64).reshape(-1)
    if va.size != vb.size:
        raise ValueError(f"vector size mismatch: {va.size} != {vb.size}")
    if va.size == 0:
        return 1.0
    norm_a = float(np.linalg.norm(va))
    norm_b = float(np.linalg.norm(vb))
    if norm_a == 0.0 and norm_b == 0.0:
        return 1.0
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return float(np.dot(va, vb) / (norm_a * norm_b))


class KvFetchCacheManager:
    """Two-tier KV cache with 4-bit symmetric cold storage and monotone prefetch.

    ``hot_slots`` retains up to ``hot_capacity`` full-precision vectors in LRU
    order. Evicted positions are symmetrically quantized to signed 4-bit values
    in ``[-7, 7]`` packed two nibbles per ``uint8`` byte alongside a per-vector
    ``float`` scale in ``cold_tier`` for O(1) positional lookup.

    Tracks a monotone read pointer ``ptr_t``; when consecutive reads advance
    sequentially (``pos == ptr_t + 1``), :meth:`prefetch_successors` promotes
    the next ``lookahead`` cold spans back into ``hot_slots`` before decode
    stalls occur.
    """

    def __init__(self, hot_capacity: int = 64, lookahead: int = 4) -> None:
        if hot_capacity <= 0:
            raise ValueError(f"hot_capacity must be positive, got {hot_capacity}")
        if lookahead < 0:
            raise ValueError(f"lookahead must be non-negative, got {lookahead}")

        self.hot_capacity = int(hot_capacity)
        self.lookahead = int(lookahead)
        self.hot_slots: dict[int, np.ndarray] = {}
        self.cold_tier: dict[int, tuple[np.ndarray, float]] = {}
        self._cold_shapes: dict[int, tuple[int, ...]] = {}
        self._prefetched_positions: set[int] = set()

        self.ptr_t: int | None = None
        self.hot_hits: int = 0
        self.cold_hits: int = 0
        self.misses: int = 0
        self.evictions: int = 0
        self.prefetch_triggers: int = 0
        self.prefetched_spans: int = 0
        self.prefetch_hits: int = 0

        self._fidelity_sum: float = 0.0
        self._fidelity_count: int = 0
        self.last_reconstruction_fidelity: float | None = None

    @staticmethod
    def quantize_4bit(vector: np.ndarray) -> tuple[np.ndarray, float]:
        """Quantize a tensor to signed 4-bit ``[-7, 7]`` packed into ``uint8``."""
        arr = np.asarray(vector, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return np.zeros(0, dtype=np.uint8), 1.0
        max_abs = float(np.max(np.abs(arr)))
        scale = max_abs / 7.0 if max_abs > 0.0 else 1.0
        q = np.clip(np.round(arr / scale), -7, 7).astype(np.int8)
        unsigned = (q + 7).astype(np.uint8)
        if unsigned.size % 2 == 1:
            unsigned = np.append(unsigned, np.uint8(7))
        packed = ((unsigned[0::2] << 4) | unsigned[1::2]).astype(np.uint8)
        return packed, float(scale)

    @staticmethod
    def dequantize_4bit(
        packed: np.ndarray,
        scale: float,
        shape: tuple[int, ...] | int | None = None,
    ) -> np.ndarray:
        """Dequantize a 4-bit ``uint8``-packed cold-tier payload back to ``float32``."""
        packed_arr = np.asarray(packed, dtype=np.uint8).reshape(-1)
        if packed_arr.size == 0:
            return np.zeros(0 if shape is None else shape, dtype=np.float32)
        hi = ((packed_arr >> 4) & 0x0F).astype(np.int16) - 7
        lo = (packed_arr & 0x0F).astype(np.int16) - 7
        interleaved = np.empty(packed_arr.size * 2, dtype=np.float32)
        interleaved[0::2] = hi.astype(np.float32) * float(scale)
        interleaved[1::2] = lo.astype(np.float32) * float(scale)
        if shape is not None:
            target_shape = (shape,) if isinstance(shape, int) else tuple(shape)
            total = int(np.prod(target_shape))
            return interleaved[:total].reshape(target_shape)
        return interleaved

    @staticmethod
    def cosine_fidelity(original: np.ndarray, reconstructed: np.ndarray) -> float:
        """Compute cosine similarity between original and reconstructed vectors."""
        return _cosine_similarity(original, reconstructed)

    def measure_quantization_fidelity(self, vector: np.ndarray) -> float:
        """Run a 4-bit quantize/dequantize round-trip and return cosine fidelity."""
        arr = np.asarray(vector, dtype=np.float32)
        packed, scale = self.quantize_4bit(arr)
        restored = self.dequantize_4bit(packed, scale, arr.shape)
        return self.cosine_fidelity(arr, restored)

    @property
    def mean_reconstruction_fidelity(self) -> float | None:
        """Mean cosine fidelity observed across all cold-tier evictions."""
        if self._fidelity_count == 0:
            return None
        return self._fidelity_sum / self._fidelity_count

    def _record_fidelity(self, original: np.ndarray, reconstructed: np.ndarray) -> float:
        fid = self.cosine_fidelity(original, reconstructed)
        self._fidelity_sum += fid
        self._fidelity_count += 1
        self.last_reconstruction_fidelity = fid
        return fid

    def _evict_lru_if_needed(self, protected_pos: int | None = None) -> None:
        while len(self.hot_slots) > self.hot_capacity:
            victim = None
            for candidate in self.hot_slots:
                if candidate != protected_pos:
                    victim = candidate
                    break
            if victim is None:
                victim = next(iter(self.hot_slots))
            self.evict_to_cold(victim)

    def evict_to_cold(self, pos: int) -> bool:
        """Quantize and move ``pos`` from ``hot_slots`` into ``cold_tier``."""
        vec = self.hot_slots.pop(pos, None)
        if vec is None:
            return False
        self._prefetched_positions.discard(pos)
        packed, scale = self.quantize_4bit(vec)
        self.cold_tier[pos] = (packed, scale)
        self._cold_shapes[pos] = vec.shape
        reconstructed = self.dequantize_4bit(packed, scale, vec.shape)
        self._record_fidelity(vec, reconstructed)
        self.evictions += 1
        return True

    def _promote_cold_to_hot(
        self,
        pos: int,
        *,
        is_prefetch: bool,
        protected_pos: int | None = None,
    ) -> np.ndarray | None:
        entry = self.cold_tier.pop(pos, None)
        if entry is None:
            return None
        packed, scale = entry
        shape = self._cold_shapes.pop(pos, None)
        restored = self.dequantize_4bit(packed, scale, shape)
        self.hot_slots[pos] = restored
        if is_prefetch:
            self._prefetched_positions.add(pos)
        else:
            self._prefetched_positions.discard(pos)
        self._evict_lru_if_needed(protected_pos=protected_pos)
        return restored

    def put(self, pos: int, value: np.ndarray) -> None:
        """Insert or update KV vector at ``pos`` in ``hot_slots``."""
        arr = np.asarray(value, dtype=np.float32).copy()
        self.cold_tier.pop(pos, None)
        self._cold_shapes.pop(pos, None)
        self._prefetched_positions.discard(pos)
        self.hot_slots.pop(pos, None)
        self.hot_slots[pos] = arr
        self._evict_lru_if_needed(protected_pos=pos)

    def prefetch_successors(self, ptr_t: int, lookahead: int | None = None) -> list[int]:
        """Promote up to ``lookahead`` sequential cold positions after ``ptr_t``."""
        eff_lookahead = self.lookahead if lookahead is None else int(lookahead)
        if eff_lookahead <= 0:
            return []
        max_promote = max(1, self.hot_capacity - 1) if self.hot_capacity > 1 else 1
        budget = min(eff_lookahead, max_promote)
        promoted: list[int] = []
        for target_pos in range(ptr_t + 1, ptr_t + 1 + budget):
            if target_pos in self.hot_slots:
                continue
            if target_pos in self.cold_tier:
                vec = self._promote_cold_to_hot(
                    target_pos, is_prefetch=True, protected_pos=ptr_t
                )
                if vec is not None:
                    promoted.append(target_pos)
        if promoted:
            self.prefetched_spans += len(promoted)
        return promoted

    def read(self, pos: int, *, lookahead: int | None = None) -> np.ndarray | None:
        """Read KV vector at ``pos`` in O(1), advancing monotone ``ptr_t``."""
        is_sequential = self.ptr_t is not None and pos == self.ptr_t + 1

        vec = self.hot_slots.pop(pos, None)
        if vec is not None:
            self.hot_slots[pos] = vec
            self.hot_hits += 1
            if pos in self._prefetched_positions:
                self.prefetch_hits += 1
                self._prefetched_positions.discard(pos)
        elif pos in self.cold_tier:
            self.cold_hits += 1
            vec = self._promote_cold_to_hot(pos, is_prefetch=False, protected_pos=pos)
        else:
            self.misses += 1
            if self.ptr_t is None or pos > self.ptr_t:
                self.ptr_t = pos
            return None

        if self.ptr_t is None or pos > self.ptr_t:
            self.ptr_t = pos

        if is_sequential:
            self.prefetch_triggers += 1
            self.prefetch_successors(self.ptr_t, lookahead)

        return vec

    def stats(self) -> dict[str, Any]:
        """Return cache hit, eviction, prefetch, and cosine fidelity metrics."""
        total_reads = self.hot_hits + self.cold_hits + self.misses
        return {
            "hot_count": len(self.hot_slots),
            "cold_count": len(self.cold_tier),
            "hot_capacity": self.hot_capacity,
            "ptr_t": self.ptr_t,
            "hot_hits": self.hot_hits,
            "cold_hits": self.cold_hits,
            "misses": self.misses,
            "hit_rate": ((self.hot_hits + self.cold_hits) / total_reads) if total_reads else 0.0,
            "evictions": self.evictions,
            "prefetch_triggers": self.prefetch_triggers,
            "prefetched_spans": self.prefetched_spans,
            "prefetch_hits": self.prefetch_hits,
            "last_reconstruction_fidelity": self.last_reconstruction_fidelity,
            "mean_reconstruction_fidelity": self.mean_reconstruction_fidelity,
        }


# ---------------------------------------------------------------------------
# 2. ORACLE/DISC: Verifier Calibrator & KV-Budget-Aware Dispatch Scheduler
# ---------------------------------------------------------------------------


@dataclass
class EndpointCalibration:
    """EMA accuracy and latency estimates for one ``(endpoint, task_type)`` pair."""

    endpoint: str
    task_type: str
    accuracy_ema: float
    latency_ms_ema: float
    samples: int = 0
    verified_passes: int = 0


@dataclass(frozen=True)
class DispatchDecision:
    """Scheduling outcome produced by :class:`OracleDiscScheduler`."""

    request_id: str
    task_type: str
    route: str  # "local", "cloud", or "local_queue"
    endpoint: str
    queued: bool
    kv_bytes_reserved: int
    estimated_cloud_cost_usd: float
    local_accuracy: float
    cloud_accuracy: float
    accuracy_delta: float
    queue_wait_penalty: float
    reason: str


class AdaptiveVerifierCalibrator:
    """Maintains per-``(endpoint, task_type)`` accuracy and latency EMAs."""

    def __init__(
        self,
        *,
        ema_alpha: float = 0.25,
        default_accuracy: Mapping[str, float] | None = None,
        default_latency_ms: Mapping[str, float] | None = None,
    ) -> None:
        if not (0.0 < ema_alpha <= 1.0):
            raise ValueError(f"ema_alpha must be in (0, 1], got {ema_alpha}")
        self.ema_alpha = float(ema_alpha)
        self._default_accuracy = dict(default_accuracy or {})
        self._default_latency_ms = dict(default_latency_ms or {})
        self._calibrations: dict[tuple[str, str], EndpointCalibration] = {}
        self._pending_dispatches: dict[str, tuple[str, str]] = {}

    def _prior_for(self, endpoint: str) -> tuple[float, float]:
        is_cloud = "claude" in endpoint.lower() or "cloud" in endpoint.lower()
        acc = self._default_accuracy.get(endpoint, 0.90 if is_cloud else 0.80)
        lat = self._default_latency_ms.get(endpoint, 850.0 if is_cloud else 120.0)
        return float(acc), float(lat)

    def get_calibration(self, endpoint: str, task_type: str) -> EndpointCalibration:
        """Return existing or prior-initialized calibration for ``(endpoint, task_type)``."""
        ttype = classify_task("", task_type=task_type)
        key = (endpoint, ttype)
        cal = self._calibrations.get(key)
        if cal is None:
            acc, lat = self._prior_for(endpoint)
            cal = EndpointCalibration(
                endpoint=endpoint,
                task_type=ttype,
                accuracy_ema=acc,
                latency_ms_ema=lat,
            )
            self._calibrations[key] = cal
        return cal

    def register_dispatch(self, request_id: str, endpoint: str, task_type: str) -> None:
        """Record dispatch metadata so delayed verifier feedback can correlate by ID."""
        ttype = classify_task("", task_type=task_type)
        self._pending_dispatches[request_id] = (endpoint, ttype)

    def record_feedback(
        self,
        endpoint: str | None,
        task_type: str | None,
        passed: bool,
        latency_ms: float | None = None,
        *,
        request_id: str | None = None,
    ) -> EndpointCalibration:
        """Update accuracy and latency EMAs from delayed verifier feedback."""
        resolved_endpoint = endpoint
        resolved_task = task_type
        if request_id is not None and request_id in self._pending_dispatches:
            pend_ep, pend_task = self._pending_dispatches.pop(request_id)
            if resolved_endpoint is None:
                resolved_endpoint = pend_ep
            if resolved_task is None:
                resolved_task = pend_task

        if resolved_endpoint is None or resolved_task is None:
            raise ValueError("endpoint and task_type are required when request_id is unknown")

        cal = self.get_calibration(resolved_endpoint, resolved_task)
        obs_acc = 1.0 if passed else 0.0
        alpha = self.ema_alpha
        cal.accuracy_ema = (1.0 - alpha) * cal.accuracy_ema + alpha * obs_acc
        if latency_ms is not None:
            if latency_ms < 0:
                raise ValueError(f"latency_ms must be non-negative, got {latency_ms}")
            cal.latency_ms_ema = (1.0 - alpha) * cal.latency_ms_ema + alpha * float(latency_ms)
        cal.samples += 1
        if passed:
            cal.verified_passes += 1
        return cal

    def predict(self, endpoint: str, task_type: str) -> tuple[float, float]:
        """Return ``(accuracy_ema, latency_ms_ema)`` for ``(endpoint, task_type)``."""
        cal = self.get_calibration(endpoint, task_type)
        return cal.accuracy_ema, cal.latency_ms_ema


class OracleDiscScheduler:
    """DISC KV-admission & cloud-diversion scheduler with MonthlyBudgetGuard."""

    def __init__(
        self,
        local_kv_budget_bytes: int,
        *,
        budget_guard: MonthlyBudgetGuard | None = None,
        calibrator: AdaptiveVerifierCalibrator | None = None,
        local_endpoint: str = "local_zebra",
        cloud_endpoint: str = DEFAULT_MODEL,
        accuracy_delta_threshold: float = 0.08,
        wait_penalty_per_sec: float = 0.25,
    ) -> None:
        if local_kv_budget_bytes <= 0:
            raise ValueError(f"local_kv_budget_bytes must be positive, got {local_kv_budget_bytes}")
        if accuracy_delta_threshold < 0:
            raise ValueError("accuracy_delta_threshold must be non-negative")
        if wait_penalty_per_sec < 0:
            raise ValueError("wait_penalty_per_sec must be non-negative")

        self.local_kv_budget_bytes = int(local_kv_budget_bytes)
        self.budget_guard = budget_guard
        self.calibrator = calibrator or AdaptiveVerifierCalibrator()
        self.local_endpoint = local_endpoint
        self.cloud_endpoint = cloud_endpoint
        self.accuracy_delta_threshold = float(accuracy_delta_threshold)
        self.wait_penalty_per_sec = float(wait_penalty_per_sec)

        self._active_kv: dict[str, int] = {}
        self._local_queue: list[tuple[str, int, str]] = []

    @property
    def reserved_kv_bytes(self) -> int:
        """Total local KV bytes currently reserved by active requests."""
        return sum(self._active_kv.values())

    @property
    def available_kv_bytes(self) -> int:
        """Remaining local KV byte headroom before budget saturation."""
        return max(0, self.local_kv_budget_bytes - self.reserved_kv_bytes)

    @property
    def queued_request_ids(self) -> list[str]:
        """Ordered request IDs waiting in the local fallback queue."""
        return [req_id for req_id, _, _ in self._local_queue]

    def _estimate_cloud_usd(
        self,
        prompt: str,
        estimated_input_tokens: int | None,
        estimated_output_tokens: int,
        is_batch: bool,
    ) -> float:
        in_tokens = (
            estimated_input_tokens
            if estimated_input_tokens is not None
            else max(1, len(prompt) // 4)
        )
        return estimate_cost_usd(
            self.cloud_endpoint,
            in_tokens,
            estimated_output_tokens,
            is_batch=is_batch,
        )

    def _budget_allows(self, est_usd: float) -> bool:
        if self.budget_guard is None:
            return True
        try:
            self.budget_guard.check_can_spend(est_usd)
            return True
        except BudgetExceededError:
            return False

    def schedule(
        self,
        request_id: str,
        prompt: str,
        kv_bytes_needed: int,
        *,
        task_type: str | None = None,
        estimated_input_tokens: int | None = None,
        estimated_output_tokens: int = 1024,
        estimated_cloud_cost_usd: float | None = None,
        is_batch: bool = False,
        queue_wait_ms_override: float | None = None,
    ) -> DispatchDecision:
        """Admit a request locally or divert to cloud under KV & budget guards."""
        if kv_bytes_needed < 0:
            raise ValueError(f"kv_bytes_needed must be non-negative, got {kv_bytes_needed}")
        if request_id in self._active_kv or any(r == request_id for r, _, _ in self._local_queue):
            raise ValueError(f"duplicate active/queued request_id: {request_id!r}")

        ttype = classify_task(prompt, task_type=task_type)
        local_acc, local_lat = self.calibrator.predict(self.local_endpoint, ttype)
        cloud_acc, _cloud_lat = self.calibrator.predict(self.cloud_endpoint, ttype)
        accuracy_delta = cloud_acc - local_acc

        active_depth = len(self._active_kv) + len(self._local_queue)
        est_wait_ms = (
            float(queue_wait_ms_override)
            if queue_wait_ms_override is not None
            else active_depth * local_lat
        )
        queue_wait_penalty = self.wait_penalty_per_sec * (est_wait_ms / 1000.0)
        kv_saturated = (self.reserved_kv_bytes + kv_bytes_needed) > self.local_kv_budget_bytes
        wait_exceeds_threshold = queue_wait_penalty > self.accuracy_delta_threshold

        est_usd = (
            float(estimated_cloud_cost_usd)
            if estimated_cloud_cost_usd is not None
            else self._estimate_cloud_usd(
                prompt, estimated_input_tokens, estimated_output_tokens, is_batch
            )
        )

        if kv_saturated or wait_exceeds_threshold:
            if self._budget_allows(est_usd):
                reason = (
                    "local_kv_budget_saturated"
                    if kv_saturated
                    else "queue_wait_penalty_exceeded_threshold"
                )
                self.calibrator.register_dispatch(request_id, self.cloud_endpoint, ttype)
                return DispatchDecision(
                    request_id=request_id,
                    task_type=ttype,
                    route="cloud",
                    endpoint=self.cloud_endpoint,
                    queued=False,
                    kv_bytes_reserved=0,
                    estimated_cloud_cost_usd=est_usd,
                    local_accuracy=local_acc,
                    cloud_accuracy=cloud_acc,
                    accuracy_delta=accuracy_delta,
                    queue_wait_penalty=queue_wait_penalty,
                    reason=reason,
                )

            if kv_saturated:
                self._local_queue.append((request_id, int(kv_bytes_needed), ttype))
                return DispatchDecision(
                    request_id=request_id,
                    task_type=ttype,
                    route="local_queue",
                    endpoint=self.local_endpoint,
                    queued=True,
                    kv_bytes_reserved=0,
                    estimated_cloud_cost_usd=est_usd,
                    local_accuracy=local_acc,
                    cloud_accuracy=cloud_acc,
                    accuracy_delta=accuracy_delta,
                    queue_wait_penalty=queue_wait_penalty,
                    reason="monthly_budget_exhausted_local_queue_fallback",
                )

            # Budget exhausted when local KV still has headroom -> execute locally.
            self._active_kv[request_id] = int(kv_bytes_needed)
            self.calibrator.register_dispatch(request_id, self.local_endpoint, ttype)
            return DispatchDecision(
                request_id=request_id,
                task_type=ttype,
                route="local",
                endpoint=self.local_endpoint,
                queued=False,
                kv_bytes_reserved=int(kv_bytes_needed),
                estimated_cloud_cost_usd=est_usd,
                local_accuracy=local_acc,
                cloud_accuracy=cloud_acc,
                accuracy_delta=accuracy_delta,
                queue_wait_penalty=queue_wait_penalty,
                reason="monthly_budget_exhausted_local_fallback",
            )

        self._active_kv[request_id] = int(kv_bytes_needed)
        self.calibrator.register_dispatch(request_id, self.local_endpoint, ttype)
        return DispatchDecision(
            request_id=request_id,
            task_type=ttype,
            route="local",
            endpoint=self.local_endpoint,
            queued=False,
            kv_bytes_reserved=int(kv_bytes_needed),
            estimated_cloud_cost_usd=est_usd,
            local_accuracy=local_acc,
            cloud_accuracy=cloud_acc,
            accuracy_delta=accuracy_delta,
            queue_wait_penalty=queue_wait_penalty,
            reason="local_kv_headroom_admitted",
        )

    def release(self, request_id: str) -> list[str]:
        """Release reserved KV bytes for ``request_id`` and admit queued local work."""
        self._active_kv.pop(request_id, None)
        self._local_queue = [
            item for item in self._local_queue if item[0] != request_id
        ]

        admitted: list[str] = []
        remaining: list[tuple[str, int, str]] = []
        for q_id, q_kv, q_ttype in self._local_queue:
            if (self.reserved_kv_bytes + q_kv) <= self.local_kv_budget_bytes:
                self._active_kv[q_id] = q_kv
                self.calibrator.register_dispatch(q_id, self.local_endpoint, q_ttype)
                admitted.append(q_id)
            else:
                remaining.append((q_id, q_kv, q_ttype))
        self._local_queue = remaining
        return admitted

    def record_feedback(
        self,
        request_id: str,
        passed: bool,
        latency_ms: float | None = None,
        *,
        endpoint: str | None = None,
        task_type: str | None = None,
    ) -> EndpointCalibration:
        """Forward delayed verifier feedback to the adaptive calibrator."""
        return self.calibrator.record_feedback(
            endpoint, task_type, passed, latency_ms, request_id=request_id
        )


# ---------------------------------------------------------------------------
# 3. TimeTravelContainer: CoW Workspace Fork / Commit / Rollback
# ---------------------------------------------------------------------------


def compute_tree_hash(root: Path | str) -> str:
    """Compute a deterministic SHA-256 digest of a directory tree's state."""
    root_path = Path(root)
    if not root_path.is_dir():
        raise FileNotFoundError(f"workspace directory does not exist: {root_path}")

    entries: list[tuple[str, Path]] = []
    for dirpath, dirnames, filenames in os.walk(root_path, followlinks=False):
        dirnames.sort()
        filenames.sort()
        cur = Path(dirpath)
        for name in dirnames:
            p = cur / name
            entries.append((p.relative_to(root_path).as_posix(), p))
        for name in filenames:
            p = cur / name
            entries.append((p.relative_to(root_path).as_posix(), p))

    entries.sort(key=lambda item: item[0])
    digest = hashlib.sha256()

    for rel, path in entries:
        st = os.lstat(path)
        if stat.S_ISLNK(st.st_mode):
            target = os.readlink(path)
            header = f"L:{rel}:{target}\0".encode("utf-8", errors="surrogateescape")
            digest.update(header)
        elif stat.S_ISDIR(st.st_mode):
            mode = stat.S_IMODE(st.st_mode)
            digest.update(f"D:{rel}:{mode:04o}\0".encode("utf-8"))
        elif stat.S_ISREG(st.st_mode):
            mode = stat.S_IMODE(st.st_mode)
            file_hash = hashlib.sha256()
            with open(path, "rb") as fh:
                while chunk := fh.read(65536):
                    file_hash.update(chunk)
            digest.update(
                f"F:{rel}:{mode:04o}:{st.st_size}:{file_hash.hexdigest()}\0".encode("utf-8")
            )

    return digest.hexdigest()


@dataclass
class BranchSnapshot:
    """Metadata for an isolated Copy-on-Write workspace branch."""

    branch_id: str
    snapshot_dir: Path
    state_hash: str
    backend: str
    created_at: float


class ReversibleActionSandbox:
    """Copy-on-Write workspace snapshot, branch, commit, and rollback sandbox.

    Uses macOS APFS ``cp -cRP`` cloning when supported by the underlying volume,
    automatically falling back to portable ``shutil.copytree`` on Linux or
    non-APFS filesystems.
    """

    def __init__(
        self,
        workspace_dir: Path | str,
        *,
        snapshot_root: Path | str | None = None,
    ) -> None:
        self.workspace_dir = Path(workspace_dir).resolve()
        if not self.workspace_dir.is_dir():
            raise FileNotFoundError(f"workspace_dir does not exist: {self.workspace_dir}")

        if snapshot_root is not None:
            self.snapshot_root = Path(snapshot_root).resolve()
            self.snapshot_root.mkdir(parents=True, exist_ok=True)
            self._owns_snapshot_root = False
        else:
            self.snapshot_root = Path(
                tempfile.mkdtemp(prefix=f".{self.workspace_dir.name}_ttc_", dir=self.workspace_dir.parent)
            ).resolve()
            self._owns_snapshot_root = True

        if self.snapshot_root == self.workspace_dir or self.workspace_dir in self.snapshot_root.parents:
            raise ValueError("snapshot_root must reside outside workspace_dir")

        self._branches: dict[str, BranchSnapshot] = {}

    @staticmethod
    def _validate_branch_id(branch_id: str) -> str:
        if not branch_id or "/" in branch_id or "\\" in branch_id or branch_id in {".", ".."}:
            raise ValueError(f"invalid branch_id: {branch_id!r}")
        return branch_id

    @staticmethod
    def _cow_copy_tree(src: Path, dst: Path) -> str:
        if dst.exists():
            shutil.rmtree(dst)
        if sys.platform == "darwin":
            proc = subprocess.run(
                ["cp", "-cRP", str(src), str(dst)],
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode == 0:
                return "apfs_clone"
            if dst.exists():
                shutil.rmtree(dst, ignore_errors=True)
        shutil.copytree(src, dst, symlinks=True)
        return "copytree"

    def fork(self, branch_id: str) -> str:
        """Capture an isolated workspace snapshot under ``branch_id`` and return its SHA-256."""
        bid = self._validate_branch_id(branch_id)
        if bid in self._branches:
            raise ValueError(f"branch already exists: {bid!r}")
        state_hash = compute_tree_hash(self.workspace_dir)
        snap_dir = self.snapshot_root / bid
        backend = self._cow_copy_tree(self.workspace_dir, snap_dir)
        self._branches[bid] = BranchSnapshot(
            branch_id=bid,
            snapshot_dir=snap_dir,
            state_hash=state_hash,
            backend=backend,
            created_at=time.time(),
        )
        return state_hash

    def rollback(self, branch_id: str) -> str:
        """Restore bit-exact workspace state from ``branch_id`` in sub-second time."""
        bid = self._validate_branch_id(branch_id)
        branch = self._branches.get(bid)
        if branch is None:
            raise KeyError(f"unknown branch: {bid!r}")

        staging = Path(
            tempfile.mkdtemp(prefix=f".restore_{bid}_", dir=self.workspace_dir.parent)
        )
        # Remove empty mkdtemp dir so _cow_copy_tree creates staging atomically as a clone.
        staging.rmdir()
        old_backup = self.workspace_dir.parent / f".stale_{self.workspace_dir.name}_{os.getpid()}"
        if old_backup.exists():
            shutil.rmtree(old_backup)

        try:
            self._cow_copy_tree(branch.snapshot_dir, staging)
            os.rename(self.workspace_dir, old_backup)
            try:
                os.rename(staging, self.workspace_dir)
            except BaseException:
                if not self.workspace_dir.exists() and old_backup.exists():
                    os.rename(old_backup, self.workspace_dir)
                raise
        finally:
            if staging.exists():
                shutil.rmtree(staging, ignore_errors=True)
            if old_backup.exists():
                shutil.rmtree(old_backup, ignore_errors=True)

        restored_hash = compute_tree_hash(self.workspace_dir)
        if restored_hash != branch.state_hash:
            raise RuntimeError(
                f"rollback hash mismatch for {bid!r}: expected {branch.state_hash}, got {restored_hash}"
            )
        return restored_hash

    def commit(self, branch_id: str) -> str:
        """Accept current workspace mutations and discard the snapshot for ``branch_id``."""
        bid = self._validate_branch_id(branch_id)
        branch = self._branches.pop(bid, None)
        if branch is None:
            raise KeyError(f"unknown branch: {bid!r}")
        if branch.snapshot_dir.exists():
            shutil.rmtree(branch.snapshot_dir)
        return compute_tree_hash(self.workspace_dir)

    def list_branches(self) -> list[BranchSnapshot]:
        """Return active branch snapshots."""
        return list(self._branches.values())

    def cleanup(self) -> None:
        """Remove active snapshot artifacts created by this sandbox."""
        for bid in list(self._branches):
            branch = self._branches.pop(bid)
            if branch.snapshot_dir.exists():
                shutil.rmtree(branch.snapshot_dir, ignore_errors=True)
        if self._owns_snapshot_root and self.snapshot_root.exists():
            shutil.rmtree(self.snapshot_root, ignore_errors=True)


# ---------------------------------------------------------------------------
# 4. E-P-R (Entry-Propagation-Recovery) Memory Gate
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EpisodicMemory:
    """Candidate episodic memory item prior to E-P-R invariant filtering."""

    memory_id: str
    content: str
    claims: dict[str, Any] = field(default_factory=dict)
    timestamp: float = 0.0
    source: str = "episodic"
    confidence: float = 1.0
    ttl_seconds: float | None = None
    verifier_epoch: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class QuarantineRecord:
    """Structured quarantine audit entry for a rejected episodic memory."""

    memory: EpisodicMemory
    stage: str  # "entry" or "propagation"
    reason_code: str
    detail: str
    invariant_key: str | None = None
    expected: Any = None
    observed: Any = None
    quarantined_at: float = 0.0


@dataclass(frozen=True)
class EprGateResult:
    """Outcome of running memories through :class:`EprMemoryGate`."""

    admitted: tuple[EpisodicMemory, ...]
    quarantined: tuple[QuarantineRecord, ...]

    @property
    def admitted_ids(self) -> list[str]:
        return [m.memory_id for m in self.admitted]

    @property
    def quarantined_ids(self) -> list[str]:
        return [q.memory.memory_id for q in self.quarantined]


InvariantPredicate = Callable[[EpisodicMemory, Mapping[str, Any]], tuple[bool, str] | bool]


class EprMemoryGate:
    """Entry-Propagation-Recovery gate protecting agent context from stale/false memories."""

    def __init__(
        self,
        *,
        default_ttl_seconds: float | None = None,
        min_confidence: float = 0.2,
        current_verifier_epoch: int | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        if not (0.0 <= min_confidence <= 1.0):
            raise ValueError(f"min_confidence must be in [0, 1], got {min_confidence}")
        self.default_ttl_seconds = default_ttl_seconds
        self.min_confidence = float(min_confidence)
        self.current_verifier_epoch = current_verifier_epoch
        self._clock = clock or time.time
        self.quarantine: dict[str, QuarantineRecord] = {}

    @staticmethod
    def _coerce_memory(item: EpisodicMemory | Mapping[str, Any]) -> EpisodicMemory:
        if isinstance(item, EpisodicMemory):
            return item
        return EpisodicMemory(
            memory_id=str(item["memory_id"]),
            content=str(item.get("content", "")),
            claims=dict(item.get("claims", {})),
            timestamp=float(item.get("timestamp", 0.0)),
            source=str(item.get("source", "episodic")),
            confidence=float(item.get("confidence", 1.0)),
            ttl_seconds=item.get("ttl_seconds"),
            verifier_epoch=item.get("verifier_epoch"),
            metadata=dict(item.get("metadata", {})),
        )

    def screen_entry(
        self,
        memory: EpisodicMemory,
        *,
        now_ts: float | None = None,
    ) -> QuarantineRecord | None:
        """Entry phase: validate confidence, verifier epoch, and TTL freshness."""
        ts = self._clock() if now_ts is None else float(now_ts)
        if not memory.memory_id.strip():
            return QuarantineRecord(
                memory=memory,
                stage="entry",
                reason_code="invalid_memory_id",
                detail="memory_id must be non-empty",
                quarantined_at=ts,
            )
        if memory.confidence < self.min_confidence:
            return QuarantineRecord(
                memory=memory,
                stage="entry",
                reason_code="low_confidence",
                detail=f"confidence {memory.confidence:.3f} < floor {self.min_confidence:.3f}",
                expected=self.min_confidence,
                observed=memory.confidence,
                quarantined_at=ts,
            )
        if (
            self.current_verifier_epoch is not None
            and memory.verifier_epoch is not None
            and memory.verifier_epoch < self.current_verifier_epoch
        ):
            return QuarantineRecord(
                memory=memory,
                stage="entry",
                reason_code="stale_verifier_epoch",
                detail=(
                    f"verifier_epoch {memory.verifier_epoch} < "
                    f"current {self.current_verifier_epoch}"
                ),
                invariant_key="verifier_epoch",
                expected=self.current_verifier_epoch,
                observed=memory.verifier_epoch,
                quarantined_at=ts,
            )
        ttl = memory.ttl_seconds if memory.ttl_seconds is not None else self.default_ttl_seconds
        if ttl is not None and memory.timestamp > 0.0 and (ts - memory.timestamp) > ttl:
            age = ts - memory.timestamp
            return QuarantineRecord(
                memory=memory,
                stage="entry",
                reason_code="stale_memory",
                detail=f"memory age {age:.2f}s exceeds ttl {ttl:.2f}s",
                invariant_key="ttl_seconds",
                expected=ttl,
                observed=age,
                quarantined_at=ts,
            )
        return None

    def check_propagation(
        self,
        memory: EpisodicMemory,
        ground_truth: Mapping[str, Any],
        invariants: Sequence[InvariantPredicate] = (),
        *,
        now_ts: float | None = None,
    ) -> QuarantineRecord | None:
        """Propagation phase: verify memory claims against ground-truth invariants."""
        ts = self._clock() if now_ts is None else float(now_ts)
        for key, claimed_val in memory.claims.items():
            if key not in ground_truth:
                continue
            truth_val = ground_truth[key]
            if callable(truth_val):
                ok = bool(truth_val(claimed_val))
                if not ok:
                    return QuarantineRecord(
                        memory=memory,
                        stage="propagation",
                        reason_code="contradicted_invariant",
                        detail=f"claim {key!r}={claimed_val!r} failed ground-truth check",
                        invariant_key=key,
                        expected="predicate_true",
                        observed=claimed_val,
                        quarantined_at=ts,
                    )
            elif claimed_val != truth_val:
                return QuarantineRecord(
                    memory=memory,
                    stage="propagation",
                    reason_code="contradicted_invariant",
                    detail=(
                        f"claim {key!r}={claimed_val!r} contradicts "
                        f"ground_truth={truth_val!r}"
                    ),
                    invariant_key=key,
                    expected=truth_val,
                    observed=claimed_val,
                    quarantined_at=ts,
                )

        for pred in invariants:
            res = pred(memory, ground_truth)
            if isinstance(res, tuple):
                ok, reason = bool(res[0]), str(res[1])
            else:
                ok, reason = bool(res), "custom invariant predicate returned False"
            if not ok:
                return QuarantineRecord(
                    memory=memory,
                    stage="propagation",
                    reason_code="invariant_violation",
                    detail=reason,
                    quarantined_at=ts,
                )

        return None

    def gate(
        self,
        memories: Iterable[EpisodicMemory | Mapping[str, Any]],
        ground_truth: Mapping[str, Any] | None = None,
        *,
        invariants: Sequence[InvariantPredicate] = (),
        now_ts: float | None = None,
    ) -> EprGateResult:
        """Run Entry + Propagation filtering and quarantine contradicted/stale memories."""
        truth = ground_truth or {}
        ts = self._clock() if now_ts is None else float(now_ts)
        admitted: list[EpisodicMemory] = []
        quarantined: list[QuarantineRecord] = []

        for raw in memories:
            mem = self._coerce_memory(raw)
            entry_issue = self.screen_entry(mem, now_ts=ts)
            if entry_issue is not None:
                self.quarantine[mem.memory_id] = entry_issue
                quarantined.append(entry_issue)
                continue

            prop_issue = self.check_propagation(mem, truth, invariants, now_ts=ts)
            if prop_issue is not None:
                self.quarantine[mem.memory_id] = prop_issue
                quarantined.append(prop_issue)
                continue

            admitted.append(mem)

        return EprGateResult(admitted=tuple(admitted), quarantined=tuple(quarantined))

    def recover(
        self,
        ground_truth: Mapping[str, Any],
        *,
        invariants: Sequence[InvariantPredicate] = (),
        now_ts: float | None = None,
    ) -> list[EpisodicMemory]:
        """Recovery phase: revalidate quarantined memories against updated ground truth."""
        ts = self._clock() if now_ts is None else float(now_ts)
        recovered: list[EpisodicMemory] = []
        for mem_id in list(self.quarantine):
            rec = self.quarantine[mem_id]
            mem = rec.memory
            if self.screen_entry(mem, now_ts=ts) is not None:
                continue
            if self.check_propagation(mem, ground_truth, invariants, now_ts=ts) is not None:
                continue
            del self.quarantine[mem_id]
            recovered.append(mem)
        return recovered

    def repair_memory(
        self,
        memory_id: str,
        updated_claims: Mapping[str, Any],
        ground_truth: Mapping[str, Any],
        *,
        now_ts: float | None = None,
    ) -> EpisodicMemory | None:
        """Replace contradicted claims on a quarantined memory and re-admit if valid."""
        rec = self.quarantine.get(memory_id)
        if rec is None:
            raise KeyError(f"memory_id not in quarantine: {memory_id!r}")
        ts = self._clock() if now_ts is None else float(now_ts)
        merged_claims = dict(rec.memory.claims)
        merged_claims.update(updated_claims)
        repaired = EpisodicMemory(
            memory_id=rec.memory.memory_id,
            content=rec.memory.content,
            claims=merged_claims,
            timestamp=ts,
            source=rec.memory.source,
            confidence=rec.memory.confidence,
            ttl_seconds=rec.memory.ttl_seconds,
            verifier_epoch=self.current_verifier_epoch,
            metadata=dict(rec.memory.metadata),
        )
        res = self.gate([repaired], ground_truth=ground_truth, now_ts=ts)
        if res.admitted:
            self.quarantine.pop(memory_id, None)
            return res.admitted[0]
        return None

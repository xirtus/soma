# SPDX-License-Identifier: Apache-2.0
"""Strata-style MoE expert and Tier-2 `.organ`/`.craft` demand-paging planner.

Usable both for Zebra MoE benchmarking/tiering and for Soma Tier-2 `.organ` /
`.craft` prefetching across NVMe / unified RAM / discrete VRAM.

Components:
    - CoActivationLayoutPlanner: greedy chain-merging over a co-activation graph
      to place frequently co-firing experts or organs physically adjacent on
      4 KiB boundaries.
    - TinyLfuCache: fixed-capacity W-TinyLFU (4-bit Count-Min Sketch with periodic
      halving + Window LRU + Segmented LRU main pool).
    - ReadCoalescer: sorts and merges byte-range requests into 4 KiB-aligned
      sequential DMA bursts.
    - ExpertCentricPrefillScheduler: groups token-to-expert routing assignments
      by `(layer, expert_id)` so each expert is fetched once per layer per batch.
    - StrataPrefetchPlanner: coordinates layout, cache, prefill grouping, and
      coalesced read planning for MoE experts and Tier-2 `.organ`/`.craft` modules.
"""

from __future__ import annotations

from collections import OrderedDict, defaultdict
from dataclasses import dataclass
import hashlib
from typing import Any, Generic, Hashable, Iterable, Mapping, Sequence, TypeVar

PAGE_BYTES: int = 4096
DEFAULT_MAX_GAP_BYTES: int = 4096

K = TypeVar("K", bound=Hashable)


def align_down_4k(offset: int) -> int:
    """Align `offset` down to the nearest 4 KiB boundary."""
    if offset < 0:
        raise ValueError(f"offset must be non-negative, got {offset}")
    return offset & ~(PAGE_BYTES - 1)


def align_up_4k(offset: int) -> int:
    """Align `offset` up to the nearest 4 KiB boundary."""
    if offset < 0:
        raise ValueError(f"offset must be non-negative, got {offset}")
    rem = offset & (PAGE_BYTES - 1)
    return offset if rem == 0 else offset + (PAGE_BYTES - rem)


@dataclass(frozen=True)
class BlockRequest:
    """A requested byte extent for one expert or Tier-2 `.organ`/`.craft` asset."""

    offset_bytes: int
    len_bytes: int
    item_id: Any


@dataclass(frozen=True)
class CoalescedRead:
    """A single 4 KiB-aligned sequential DMA read burst covering one or more items."""

    offset_bytes: int
    len_bytes: int
    item_ids: tuple[Any, ...]


class ReadCoalescer:
    """Coalesce scattered expert/organ byte ranges into 4 KiB-aligned DMA bursts."""

    def __init__(self, page_bytes: int = PAGE_BYTES, max_gap_bytes: int = DEFAULT_MAX_GAP_BYTES) -> None:
        if page_bytes <= 0 or (page_bytes & (page_bytes - 1)) != 0:
            raise ValueError(f"page_bytes must be a positive power of two, got {page_bytes}")
        if max_gap_bytes < 0:
            raise ValueError(f"max_gap_bytes must be non-negative, got {max_gap_bytes}")
        self.page_bytes = page_bytes
        self.max_gap_bytes = max_gap_bytes

    def _align_down(self, offset: int) -> int:
        return offset & ~(self.page_bytes - 1)

    def _align_up(self, offset: int) -> int:
        rem = offset & (self.page_bytes - 1)
        return offset if rem == 0 else offset + (self.page_bytes - rem)

    def plan(
        self,
        requests: Sequence[BlockRequest | tuple[int, int, Any]],
        max_gap_bytes: int | None = None,
    ) -> list[CoalescedRead]:
        """Sort and merge byte ranges into aligned sequential DMA reads."""
        gap = self.max_gap_bytes if max_gap_bytes is None else max_gap_bytes
        if gap < 0:
            raise ValueError(f"max_gap_bytes must be non-negative, got {gap}")

        normalized: list[tuple[int, int, Any]] = []
        for req in requests:
            if isinstance(req, BlockRequest):
                off, length, item_id = req.offset_bytes, req.len_bytes, req.item_id
            else:
                off, length, item_id = req
            if length <= 0:
                continue
            start = self._align_down(off)
            end = self._align_up(off + length)
            if end > start:
                normalized.append((start, end, item_id))

        if not normalized:
            return []

        normalized.sort(key=lambda r: (r[0], r[1], repr(r[2])))
        aligned_gap = self._align_down(gap)

        out: list[CoalescedRead] = []
        cur_start, cur_end, first_id = normalized[0]
        cur_ids: list[Any] = [first_id]
        seen_ids: set[Any] = {first_id}

        for start, end, item_id in normalized[1:]:
            if start <= cur_end + aligned_gap:
                if end > cur_end:
                    cur_end = end
                if item_id not in seen_ids:
                    seen_ids.add(item_id)
                    cur_ids.append(item_id)
            else:
                out.append(
                    CoalescedRead(
                        offset_bytes=cur_start,
                        len_bytes=cur_end - cur_start,
                        item_ids=tuple(cur_ids),
                    )
                )
                cur_start, cur_end = start, end
                cur_ids = [item_id]
                seen_ids = {item_id}

        out.append(
            CoalescedRead(
                offset_bytes=cur_start,
                len_bytes=cur_end - cur_start,
                item_ids=tuple(cur_ids),
            )
        )
        return out


@dataclass(frozen=True)
class LayoutSlot:
    """Physical placement of an expert or Tier-2 organ/craft on a 4 KiB boundary."""

    item_id: Any
    offset_bytes: int
    size_bytes: int
    aligned_bytes: int
    chain_id: int


@dataclass(frozen=True)
class LayoutPlan:
    """Contiguous 4 KiB-aligned placement produced by greedy chain merging."""

    placements: dict[Any, LayoutSlot]
    ordered_items: tuple[Any, ...]
    total_bytes: int

    def requests_for(self, items: Iterable[Any]) -> list[BlockRequest]:
        """Build `BlockRequest` entries for the specified items present in this layout."""
        reqs: list[BlockRequest] = []
        for item in items:
            slot = self.placements.get(item)
            if slot is not None:
                reqs.append(
                    BlockRequest(
                        offset_bytes=slot.offset_bytes,
                        len_bytes=slot.size_bytes,
                        item_id=item,
                    )
                )
        return reqs

    def estimate_seeks(
        self,
        traces: Sequence[Iterable[Any]],
        max_gap_bytes: int = 0,
    ) -> int:
        """Count coalesced DMA seeks required across a sequence of co-firing batches."""
        coalescer = ReadCoalescer(page_bytes=PAGE_BYTES, max_gap_bytes=max_gap_bytes)
        total_seeks = 0
        for trace in traces:
            reqs = self.requests_for(trace)
            total_seeks += len(coalescer.plan(reqs, max_gap_bytes=max_gap_bytes))
        return total_seeks


class CoActivationLayoutPlanner:
    """Greedy chain-merging planner (`strata-layout`) on 4 KiB boundaries.

    Builds an undirected co-activation graph from routing traces (or explicit
    weighted edges), greedily merges node chains along the heaviest edges between
    chain endpoints, and lays out the resulting chains sequentially aligned to
    4096-byte pages.
    """

    def __init__(self, page_bytes: int = PAGE_BYTES) -> None:
        if page_bytes <= 0 or (page_bytes & (page_bytes - 1)) != 0:
            raise ValueError(f"page_bytes must be a positive power of two, got {page_bytes}")
        self.page_bytes = page_bytes
        self._edges: dict[tuple[Any, Any], float] = defaultdict(float)
        self._node_weight: dict[Any, float] = defaultdict(float)

    @staticmethod
    def _canon_pair(a: Any, b: Any) -> tuple[Any, Any]:
        return (a, b) if repr(a) <= repr(b) else (b, a)

    def add_edge(self, a: Any, b: Any, weight: float = 1.0) -> None:
        """Record weighted co-activation between two experts or Tier-2 modules."""
        if a == b or weight <= 0.0:
            return
        pair = self._canon_pair(a, b)
        self._edges[pair] += weight
        self._node_weight[a] += weight
        self._node_weight[b] += weight

    def record_coactivation(self, items: Sequence[Any], weight: float = 1.0) -> None:
        """Increment pairwise co-activation weights for all distinct items in a batch."""
        unique = list(dict.fromkeys(items))
        for item in unique:
            self._node_weight.setdefault(item, 0.0)
        for i in range(len(unique)):
            for j in range(i + 1, len(unique)):
                self.add_edge(unique[i], unique[j], weight=weight)

    def record_traces(self, traces: Sequence[Sequence[Any]], weight: float = 1.0) -> None:
        """Ingest multiple co-activation traces."""
        for trace in traces:
            self.record_coactivation(trace, weight=weight)

    def _align_up(self, size: int) -> int:
        if size <= 0:
            return self.page_bytes
        rem = size & (self.page_bytes - 1)
        return size if rem == 0 else size + (self.page_bytes - rem)

    def build_plan(self, sizes: Mapping[Any, int]) -> LayoutPlan:
        """Merge co-activation chains greedily and assign 4 KiB-aligned byte offsets."""
        items = list(sizes.keys())
        if not items:
            return LayoutPlan(placements={}, ordered_items=(), total_bytes=0)

        # Each item starts as its own singleton chain; chain_of maps node -> chain_id.
        chains: dict[int, list[Any]] = {idx: [item] for idx, item in enumerate(items)}
        chain_of: dict[Any, int] = {item: idx for idx, item in enumerate(items)}

        # Sort edges by descending co-activation weight with deterministic tie-breaking.
        ranked_edges = sorted(
            (
                (w, u, v)
                for (u, v), w in self._edges.items()
                if u in chain_of and v in chain_of and w > 0.0
            ),
            key=lambda e: (-e[0], repr(e[1]), repr(e[2])),
        )

        for _, u, v in ranked_edges:
            cu = chain_of[u]
            cv = chain_of[v]
            if cu == cv:
                continue
            chain_u = chains[cu]
            chain_v = chains[cv]
            u_is_end = u == chain_u[0] or u == chain_u[-1]
            v_is_end = v == chain_v[0] or v == chain_v[-1]
            if not (u_is_end and v_is_end):
                continue

            # Orient chain_u so `u` is at tail, and chain_v so `v` is at head.
            if chain_u[-1] != u:
                chain_u.reverse()
            if chain_v[0] != v:
                chain_v.reverse()

            chain_u.extend(chain_v)
            for node in chain_v:
                chain_of[node] = cu
            del chains[cv]

        # Order surviving chains deterministically by highest aggregate co-activation.
        ordered_chains = sorted(
            chains.items(),
            key=lambda kv: (
                -sum(self._node_weight.get(n, 0.0) for n in kv[1]),
                -len(kv[1]),
                repr(kv[1][0]),
            ),
        )

        placements: dict[Any, LayoutSlot] = {}
        ordered_items: list[Any] = []
        cursor = 0
        for final_chain_id, (_, chain_nodes) in enumerate(ordered_chains):
            for node in chain_nodes:
                size_bytes = int(sizes[node])
                if size_bytes < 0:
                    raise ValueError(f"negative size for {node!r}: {size_bytes}")
                aligned_bytes = self._align_up(size_bytes)
                placements[node] = LayoutSlot(
                    item_id=node,
                    offset_bytes=cursor,
                    size_bytes=size_bytes,
                    aligned_bytes=aligned_bytes,
                    chain_id=final_chain_id,
                )
                ordered_items.append(node)
                cursor += aligned_bytes

        return LayoutPlan(
            placements=placements,
            ordered_items=tuple(ordered_items),
            total_bytes=cursor,
        )


@dataclass(frozen=True)
class AdmitOutcome(Generic[K]):
    """Outcome of admitting a key into `TinyLfuCache`."""

    admitted: bool
    evicted: K | None


class _CountMinSketch:
    """Bounded 4-bit Count-Min Sketch with periodic halving."""

    _SEEDS = (0x9E3779B97F4A7C15, 0xBF58476D1CE4E5B9, 0x94D049BB133111EB, 0xD6E8FEB86659FD93)

    def __init__(self, capacity: int) -> None:
        raw = max(64, capacity * 8)
        width = 1 << (raw - 1).bit_length()
        self._mask = width - 1
        self._rows: list[bytearray] = [bytearray(width) for _ in range(4)]
        self._total = 0
        self._reset_threshold = width * 4

    @staticmethod
    def _hash_key(key: Any, seed: int) -> int:
        # Deterministic across runs regardless of PYTHONHASHSEED.
        digest = hashlib.blake2b(repr(key).encode("utf-8"), digest_size=8).digest()
        val = int.from_bytes(digest, "little") ^ seed
        val = ((val ^ (val >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        val = ((val ^ (val >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        return (val ^ (val >> 31)) & 0xFFFFFFFFFFFFFFFF

    def increment(self, key: Any) -> None:
        for row, seed in zip(self._rows, self._SEEDS):
            col = self._hash_key(key, seed) & self._mask
            if row[col] < 15:
                row[col] += 1
        self._total += 1
        if self._total >= self._reset_threshold:
            self.halve()

    def estimate(self, key: Any) -> int:
        return min(
            row[self._hash_key(key, seed) & self._mask]
            for row, seed in zip(self._rows, self._SEEDS)
        )

    def halve(self) -> None:
        for row in self._rows:
            for idx in range(len(row)):
                row[idx] >>= 1
        self._total //= 2


class TinyLfuCache(Generic[K]):
    """Fixed-capacity W-TinyLFU cache for MoE experts or Tier-2 `.organ`/`.craft` modules."""

    def __init__(self, capacity: int, window_capacity: int | None = None) -> None:
        if capacity < 0:
            raise ValueError(f"capacity must be non-negative, got {capacity}")
        self.capacity = capacity
        if window_capacity is None:
            self.window_cap = max(1, capacity // 8) if capacity >= 8 else 0
        else:
            self.window_cap = max(0, min(capacity, window_capacity))

        main_cap = capacity - self.window_cap
        self.protected_cap = (main_cap * 4) // 5
        self.probation_cap = main_cap - self.protected_cap

        self._window: OrderedDict[K, None] = OrderedDict()
        self._probation: OrderedDict[K, None] = OrderedDict()
        self._protected: OrderedDict[K, None] = OrderedDict()
        self._sketch = _CountMinSketch(capacity)
        self.requests: int = 0
        self.hits: int = 0

    def __len__(self) -> int:
        return len(self._window) + len(self._probation) + len(self._protected)

    def contains(self, key: K) -> bool:
        """Check residency without changing recency or counters."""
        return key in self._window or key in self._probation or key in self._protected

    def hit_rate(self) -> float:
        """Return cumulative hit ratio in `[0.0, 1.0]`."""
        return 0.0 if self.requests == 0 else self.hits / self.requests

    def estimated_frequency(self, key: K) -> int:
        """Return the Count-Min Sketch frequency estimate for `key`."""
        return self._sketch.estimate(key)

    def _promote_to_protected(self, key: K) -> None:
        if self.protected_cap == 0:
            self._probation[key] = None
            self._probation.move_to_end(key)
            return
        if len(self._protected) >= self.protected_cap:
            demoted, _ = self._protected.popitem(last=False)
            self._probation[demoted] = None
            self._probation.move_to_end(demoted)
        self._protected[key] = None
        self._protected.move_to_end(key)

    def access(self, key: K) -> bool:
        """Record an access to `key`, returning True on hit and False on miss."""
        self.requests += 1
        self._sketch.increment(key)

        if key in self._window:
            self._window.move_to_end(key)
            self.hits += 1
            return True
        if key in self._protected:
            self._protected.move_to_end(key)
            self.hits += 1
            return True
        if key in self._probation:
            del self._probation[key]
            self._promote_to_protected(key)
            self.hits += 1
            return True
        return False

    def _main_len(self) -> int:
        return len(self._probation) + len(self._protected)

    def _main_cap(self) -> int:
        return self.probation_cap + self.protected_cap

    def _main_victim(self) -> K | None:
        if self._probation:
            return next(iter(self._probation))
        if self._protected:
            return next(iter(self._protected))
        return None

    def _pop_main_victim(self) -> K | None:
        if self._probation:
            k, _ = self._probation.popitem(last=False)
            return k
        if self._protected:
            k, _ = self._protected.popitem(last=False)
            return k
        return None

    def select_victim(self) -> K | None:
        """Return the next eviction victim when full, or None if space remains."""
        if self.capacity == 0 or len(self) < self.capacity:
            return None
        if self.window_cap > 0 and len(self._window) >= self.window_cap:
            w_victim = next(iter(self._window))
            if self._main_cap() > 0 and self._main_len() >= self._main_cap():
                m_victim = self._main_victim()
                if m_victim is not None:
                    if self._sketch.estimate(w_victim) >= self._sketch.estimate(m_victim):
                        return m_victim
                    return w_victim
            return w_victim
        return self._main_victim() or (next(iter(self._window)) if self._window else None)

    def admit(self, key: K) -> AdmitOutcome[K]:
        """Admit `key` into the cache using TinyLFU frequency filtering against victims."""
        if self.capacity == 0:
            return AdmitOutcome(admitted=False, evicted=None)

        if key in self._window:
            self._window.move_to_end(key)
            return AdmitOutcome(admitted=True, evicted=None)
        if key in self._protected:
            self._protected.move_to_end(key)
            return AdmitOutcome(admitted=True, evicted=None)
        if key in self._probation:
            del self._probation[key]
            self._promote_to_protected(key)
            return AdmitOutcome(admitted=True, evicted=None)

        if self.window_cap > 0:
            if len(self._window) < self.window_cap:
                self._window[key] = None
                return AdmitOutcome(admitted=True, evicted=None)

            candidate, _ = self._window.popitem(last=False)
            self._window[key] = None

            if self._main_cap() == 0:
                return AdmitOutcome(admitted=True, evicted=candidate)
            if self._main_len() < self._main_cap():
                self._probation[candidate] = None
                return AdmitOutcome(admitted=True, evicted=None)

            m_victim = self._main_victim()
            if m_victim is None:
                self._probation[candidate] = None
                return AdmitOutcome(admitted=True, evicted=None)

            if self._sketch.estimate(candidate) >= self._sketch.estimate(m_victim):
                evicted = self._pop_main_victim()
                self._probation[candidate] = None
                return AdmitOutcome(admitted=True, evicted=evicted)
            return AdmitOutcome(admitted=True, evicted=candidate)

        # Pure TinyLFU mode (window_cap == 0)
        if self._main_len() < self._main_cap():
            self._probation[key] = None
            return AdmitOutcome(admitted=True, evicted=None)
        m_victim = self._main_victim()
        if m_victim is None:
            return AdmitOutcome(admitted=False, evicted=None)
        if self._sketch.estimate(key) >= self._sketch.estimate(m_victim):
            evicted = self._pop_main_victim()
            self._probation[key] = None
            return AdmitOutcome(admitted=True, evicted=evicted)
        return AdmitOutcome(admitted=False, evicted=None)


class LruCache(Generic[K]):
    """Simple fixed-capacity LRU cache baseline for comparative benchmarking."""

    def __init__(self, capacity: int) -> None:
        if capacity < 0:
            raise ValueError(f"capacity must be non-negative, got {capacity}")
        self.capacity = capacity
        self._items: OrderedDict[K, None] = OrderedDict()
        self.requests: int = 0
        self.hits: int = 0

    def __len__(self) -> int:
        return len(self._items)

    def hit_rate(self) -> float:
        return 0.0 if self.requests == 0 else self.hits / self.requests

    def access(self, key: K) -> bool:
        self.requests += 1
        if key in self._items:
            self._items.move_to_end(key)
            self.hits += 1
            return True
        return False

    def admit(self, key: K) -> K | None:
        if self.capacity == 0:
            return None
        if key in self._items:
            self._items.move_to_end(key)
            return None
        evicted = None
        if len(self._items) >= self.capacity:
            evicted, _ = self._items.popitem(last=False)
        self._items[key] = None
        return evicted


@dataclass(frozen=True)
class TokenRoute:
    """One token's expert routing assignment at a specific layer."""

    token_idx: int
    layer: int
    expert_id: Any
    weight: float = 1.0


@dataclass(frozen=True)
class ExpertBatch:
    """Deduplicated batch of tokens sharing `(layer, expert_id)` during prefill."""

    layer: int
    expert_id: Any
    assignments: tuple[tuple[int, float], ...]


class ExpertCentricPrefillScheduler:
    """Group prefill token routes by `(layer, expert_id)` to load each expert once per layer."""

    def schedule(self, routes: Sequence[TokenRoute]) -> list[ExpertBatch]:
        """Deduplicate token routes into per-(layer, expert_id) execution batches."""
        if not routes:
            return []

        grouped: dict[tuple[int, Any], list[tuple[int, float]]] = defaultdict(list)
        for r in routes:
            grouped[(r.layer, r.expert_id)].append((r.token_idx, r.weight))

        ordered_keys = sorted(grouped.keys(), key=lambda k: (k[0], repr(k[1])))
        batches: list[ExpertBatch] = []
        for layer, expert_id in ordered_keys:
            assignments = tuple(sorted(grouped[(layer, expert_id)], key=lambda tw: tw[0]))
            batches.append(
                ExpertBatch(
                    layer=layer,
                    expert_id=expert_id,
                    assignments=assignments,
                )
            )
        return batches


@dataclass(frozen=True)
class PrefetchPlan:
    """Combined prefill execution schedule and coalesced DMA reads for cache misses."""

    expert_batches: list[ExpertBatch]
    cache_hits: int
    cache_misses: int
    dma_reads: list[CoalescedRead]


class StrataPrefetchPlanner:
    """End-to-end Strata pager uniting layout, TinyLFU cache, prefill scheduling, and coalescing.

    Applicable both to Zebra MoE expert paging (`item_id = (layer, expert_id)`) and
    to Soma Tier-2 `.organ`/`.craft` demand paging (`item_id = organ_or_craft_id`).
    """

    def __init__(
        self,
        layout: LayoutPlan,
        cache: TinyLfuCache[Any],
        coalescer: ReadCoalescer | None = None,
        scheduler: ExpertCentricPrefillScheduler | None = None,
    ) -> None:
        self.layout = layout
        self.cache = cache
        self.coalescer = coalescer or ReadCoalescer()
        self.scheduler = scheduler or ExpertCentricPrefillScheduler()

    def plan_prefill_step(self, routes: Sequence[TokenRoute]) -> PrefetchPlan:
        """Group token routes by `(layer, expert_id)`, probe cache, and coalesce miss DMA."""
        batches = self.scheduler.schedule(routes)
        hits = 0
        misses = 0
        miss_requests: list[BlockRequest] = []

        for batch in batches:
            key = (batch.layer, batch.expert_id)
            item_key = key if key in self.layout.placements else batch.expert_id
            if self.cache.access(item_key):
                hits += 1
            else:
                misses += 1
                slot = self.layout.placements.get(item_key)
                if slot is not None:
                    miss_requests.append(
                        BlockRequest(
                            offset_bytes=slot.offset_bytes,
                            len_bytes=slot.size_bytes,
                            item_id=item_key,
                        )
                    )
                self.cache.admit(item_key)

        dma_reads = self.coalescer.plan(miss_requests)
        return PrefetchPlan(
            expert_batches=batches,
            cache_hits=hits,
            cache_misses=misses,
            dma_reads=dma_reads,
        )

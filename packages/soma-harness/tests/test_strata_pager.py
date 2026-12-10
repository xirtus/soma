# SPDX-License-Identifier: Apache-2.0
"""Tests for Strata-style MoE expert and Tier-2 `.organ`/`.craft` paging."""

import bisect
import random

from soma.strata_pager import (
    PAGE_BYTES,
    CoActivationLayoutPlanner,
    ExpertCentricPrefillScheduler,
    LruCache,
    ReadCoalescer,
    StrataPrefetchPlanner,
    TinyLfuCache,
    TokenRoute,
    align_down_4k,
    align_up_4k,
)


def _zipf_cdf(n: int, alpha: float = 1.15) -> list[float]:
    weights = [1.0 / ((i + 1) ** alpha) for i in range(n)]
    total = sum(weights)
    cdf: list[float] = []
    acc = 0.0
    for w in weights:
        acc += w / total
        cdf.append(acc)
    cdf[-1] = 1.0
    return cdf


def test_coactivation_layout_cuts_seek_count_over_50_percent():
    # 32 experts or Tier-2 .organ/.craft modules organized in 8 tight 4-item co-firing cliques.
    num_items = 32
    expert_size = 64 * 1024  # 64 KiB each (exact multiple of 4096)
    sizes = {i: expert_size for i in range(num_items)}

    # Naive interleaved baseline layout: items 0, 8, 16, 24 are separated by 7*64 KiB.
    naive_planner = CoActivationLayoutPlanner()
    naive_layout = naive_planner.build_plan(sizes)

    # Co-activation traces: items (c, c+8, c+16, c+24) co-fire together.
    rng = random.Random(42)
    traces: list[list[int]] = []
    for _ in range(200):
        c = rng.randrange(8)
        traces.append([c, c + 8, c + 16, c + 24])

    strata_planner = CoActivationLayoutPlanner()
    strata_planner.record_traces(traces)
    strata_layout = strata_planner.build_plan(sizes)

    # Every placement must be 4 KiB-aligned.
    for slot in strata_layout.placements.values():
        assert slot.offset_bytes % PAGE_BYTES == 0
        assert slot.aligned_bytes % PAGE_BYTES == 0

    naive_seeks = naive_layout.estimate_seeks(traces, max_gap_bytes=0)
    strata_seeks = strata_layout.estimate_seeks(traces, max_gap_bytes=0)

    # Naive layout forces 4 seeks per trace (800 seeks); co-activation layout merges cliques (<= 200).
    assert strata_seeks < naive_seeks * 0.5, (
        f"expected >50% seek reduction, got naive={naive_seeks}, strata={strata_seeks}"
    )


def test_tinylfu_outperforms_lru_on_zipfian_traffic():
    num_experts = 128
    capacity = 24
    cdf = _zipf_cdf(num_experts, alpha=1.12)
    rng = random.Random(1337)

    tinylfu: TinyLfuCache[tuple[int, int]] = TinyLfuCache(capacity=capacity)
    lru: LruCache[tuple[int, int]] = LruCache(capacity=capacity)

    # Pure Zipfian stream (no synthetic scan noise).
    for _ in range(12_000):
        key = (0, bisect.bisect_left(cdf, rng.random()))
        if not tinylfu.access(key):
            tinylfu.admit(key)
        if not lru.access(key):
            lru.admit(key)

    assert tinylfu.hit_rate() > lru.hit_rate(), (
        f"expected TinyLFU ({tinylfu.hit_rate():.4f}) > LRU ({lru.hit_rate():.4f})"
    )
    assert tinylfu.select_victim() is not None


def test_tinylfu_resists_cold_scan_pollution():
    num_experts = 128
    capacity = 24
    cdf = _zipf_cdf(num_experts, alpha=1.12)
    rng = random.Random(2026)

    tinylfu: TinyLfuCache[tuple[int, int]] = TinyLfuCache(capacity=capacity)
    lru: LruCache[tuple[int, int]] = LruCache(capacity=capacity)

    for step in range(12_000):
        if step % 30 == 0:
            expert_id = 10_000 + step
        else:
            expert_id = bisect.bisect_left(cdf, rng.random())
        key = (0, expert_id)
        if not tinylfu.access(key):
            tinylfu.admit(key)
        if not lru.access(key):
            lru.admit(key)

    assert tinylfu.hit_rate() > lru.hit_rate() + 0.05


def test_read_coalescer_aligns_to_4096_bytes():
    assert align_down_4k(4097) == 4096
    assert align_up_4k(4097) == 8192

    coalescer = ReadCoalescer(page_bytes=4096, max_gap_bytes=4096)
    requests = [
        (8300, 1200, "organ:math"),
        (128, 3000, "craft:rust-nostd"),
        (4200, 3800, "organ:struct_layout"),
        (65536, 5000, "expert:L3_E7"),
        (0, 0, "empty"),
    ]
    reads = coalescer.plan(requests)
    assert len(reads) == 2

    assert reads[0].offset_bytes == 0
    assert reads[0].len_bytes == 12288
    assert reads[0].item_ids == ("craft:rust-nostd", "organ:struct_layout", "organ:math")

    assert reads[1].offset_bytes == 65536
    assert reads[1].len_bytes == 8192
    assert reads[1].item_ids == ("expert:L3_E7",)

    for burst in reads:
        assert burst.offset_bytes % 4096 == 0
        assert burst.len_bytes % 4096 == 0
        assert burst.len_bytes > 0


def test_expert_centric_prefill_reduces_loads_over_4x_on_16_token_batch():
    # 16 tokens, 4 layers, top-2 experts per token over 6 experts -> 128 token-level loads.
    routes: list[TokenRoute] = []
    for token in range(16):
        for layer in range(4):
            e0 = (token + layer) % 6
            e1 = (token + layer + 1) % 6
            routes.append(TokenRoute(token_idx=token, layer=layer, expert_id=e0, weight=0.65))
            routes.append(TokenRoute(token_idx=token, layer=layer, expert_id=e1, weight=0.35))

    scheduler = ExpertCentricPrefillScheduler()
    batches = scheduler.schedule(routes)

    token_centric_loads = len(routes)  # 128 loads
    expert_centric_loads = len(batches)  # <= 24 loads (4 layers * 6 experts)
    reduction = token_centric_loads / expert_centric_loads
    assert reduction > 4.0, f"expected >4x load reduction, got {reduction:.2f}x"
    assert sum(len(b.assignments) for b in batches) == token_centric_loads


def test_strata_prefetch_planner_supports_tier2_organs_and_moe_experts():
    sizes = {
        (0, 0): 16384,
        (0, 1): 16384,
        "organ:struct_layout": 8192,
        "craft:rust-nostd": 12288,
    }
    planner = CoActivationLayoutPlanner()
    planner.record_coactivation([(0, 0), (0, 1)])
    layout = planner.build_plan(sizes)
    cache: TinyLfuCache[object] = TinyLfuCache(capacity=8)
    prefetcher = StrataPrefetchPlanner(layout=layout, cache=cache)

    routes = [
        TokenRoute(token_idx=0, layer=0, expert_id=0, weight=0.6),
        TokenRoute(token_idx=1, layer=0, expert_id=0, weight=0.7),
        TokenRoute(token_idx=0, layer=0, expert_id=1, weight=0.4),
        TokenRoute(token_idx=1, layer=0, expert_id=1, weight=0.3),
    ]
    first = prefetcher.plan_prefill_step(routes)
    assert first.cache_hits == 0
    assert first.cache_misses == 2
    assert len(first.dma_reads) == 1  # (0,0) and (0,1) co-located and coalesced into 1 DMA burst

    second = prefetcher.plan_prefill_step(routes)
    assert second.cache_hits == 2
    assert second.cache_misses == 0
    assert second.dma_reads == []

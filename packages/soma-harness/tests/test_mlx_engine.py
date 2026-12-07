# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for Live MLX Virtual-Memory Craft Pager & Spine Engine (`soma.mlx_engine`)."""
from __future__ import annotations

import math
from typing import Any

import mlx.core as mx
import pytest

from soma.critic import FAILURE_MODES, CriticPrediction
from soma.mlx_engine import CraftPager, LivingMlxEngine
from soma.mlx_neural import MlxFastWeightCortex, MlxWorldModelCritic


# ---------------------------------------------------------------------------
# CraftPager tests
# ---------------------------------------------------------------------------


def test_craft_pager_strict_ram_budget_and_multi_eviction() -> None:
    """hot_bytes must never exceed max_hot_bytes, even when multiple evictions are required."""
    pager = CraftPager(max_hot_bytes=100)
    loads: dict[str, int] = {}

    def make_loader(cid: str):
        def _load() -> dict[str, Any]:
            loads[cid] = loads.get(cid, 0) + 1
            return {"craft_id": cid, "weights": mx.ones((4,), dtype=mx.float32)}

        return _load

    # Mount three 30-byte crafts -> 90 / 100 bytes hot
    for cid in ("c1", "c2", "c3"):
        pager.mount(cid, 30, make_loader(cid))
        st = pager.stats()
        assert st["hot_bytes"] <= pager.max_hot_bytes

    assert pager.hot_crafts() == ["c1", "c2", "c3"]
    assert pager.stats()["hot_bytes"] == 90
    assert pager.stats()["evictions"] == 0

    # Mount a 70-byte craft -> must evict both c1 and c2 (leaving c3=30 + c4=70 = 100)
    pager.mount("c4", 70, make_loader("c4"))
    st = pager.stats()
    assert st["hot_bytes"] == 100
    assert st["hot_bytes"] <= pager.max_hot_bytes
    assert st["evictions"] == 2
    assert st["page_ins"] == 4
    assert not pager.is_hot("c1")
    assert not pager.is_hot("c2")
    assert pager.is_hot("c3")
    assert pager.is_hot("c4")
    # Evicted crafts remain tracked as SSD-mounted
    assert pager.is_mounted("c1")
    assert pager.is_mounted("c2")


def test_craft_pager_lru_eviction_order_and_cache_hits() -> None:
    """Accessing a hot craft promotes it to MRU and counts as a cache hit without reloading."""
    pager = CraftPager(max_hot_bytes=100)
    load_counts: dict[str, int] = {"a": 0, "b": 0, "c": 0}

    def loader(cid: str):
        def _load() -> dict[str, Any]:
            load_counts[cid] += 1
            return {"id": cid, "load_n": load_counts[cid]}

        return _load

    p_a1 = pager.mount("a", 50, loader("a"))
    p_b1 = pager.mount("b", 50, loader("b"))
    assert pager.hot_crafts() == ["a", "b"]
    assert load_counts == {"a": 1, "b": 1, "c": 0}

    # Touch "a" -> cache hit, promotes "a" to MRU so "b" is now LRU
    p_a2 = pager.mount("a", 50, loader("a"))
    assert p_a2 is p_a1
    assert load_counts["a"] == 1
    assert pager.hot_crafts() == ["b", "a"]

    st = pager.stats()
    assert st["page_ins"] == 2
    assert st["evictions"] == 0
    assert st["hit_rate"] == pytest.approx(1.0 / 3.0)

    # Mount "c" (50 bytes) -> must evict LRU ("b"), keeping "a" hot
    pager.mount("c", 50, loader("c"))
    assert not pager.is_hot("b")
    assert pager.is_hot("a")
    assert pager.is_hot("c")
    assert pager.hot_crafts() == ["a", "c"]
    assert pager.stats()["evictions"] == 1
    assert pager.stats()["page_ins"] == 3
    assert pager.stats()["hit_rate"] == pytest.approx(1.0 / 4.0)

    # Re-page "b" from SSD using page_in -> evicts "a" and reloads "b"
    p_b2 = pager.page_in("b")
    assert p_b2 is not p_b1
    assert p_b2["load_n"] == 2
    assert load_counts["b"] == 2
    assert not pager.is_hot("a")
    assert pager.is_hot("c")
    assert pager.is_hot("b")
    assert pager.stats()["evictions"] == 2
    assert pager.stats()["page_ins"] == 4


def test_craft_pager_max_hot_crafts_cap() -> None:
    """max_hot_crafts cap triggers LRU eviction even when byte budget has room."""
    pager = CraftPager(max_hot_bytes=10_000, max_hot_crafts=2)
    pager.mount("c1", 10, lambda: "p1")
    pager.mount("c2", 10, lambda: "p2")
    assert pager.stats()["hot_count"] == 2

    pager.mount("c3", 10, lambda: "p3")
    st = pager.stats()
    assert st["hot_count"] == 2
    assert st["hot_bytes"] == 20
    assert st["evictions"] == 1
    assert not pager.is_hot("c1")
    assert pager.hot_crafts() == ["c2", "c3"]


def test_craft_pager_zero_byte_and_oversized_edge_cases() -> None:
    """Test zero-byte crafts, oversized crafts, empty evictions, and validation errors."""
    # Zero-byte craft fits even when max_hot_bytes == 0
    zero_pager = CraftPager(max_hot_bytes=0)
    payload = zero_pager.mount("meta-only", 0, lambda: {"kind": "rules"})
    assert payload == {"kind": "rules"}
    assert zero_pager.is_hot("meta-only")
    assert zero_pager.stats()["hot_bytes"] == 0
    assert zero_pager.stats()["hot_count"] == 1

    # Oversized craft raises MemoryError WITHOUT evicting existing hot crafts
    pager = CraftPager(max_hot_bytes=100)
    pager.mount("small", 40, lambda: "ok")
    with pytest.raises(MemoryError, match="exceeding max_hot_bytes"):
        pager.mount("giant", 101, lambda: "boom")

    assert pager.is_hot("small")
    assert not pager.is_hot("giant")
    assert pager.is_mounted("giant")
    assert pager.stats()["hot_bytes"] == 40
    assert pager.stats()["evictions"] == 0

    # Manual evict_lru drains to empty and then returns None
    assert pager.evict_lru() == "small"
    assert pager.evict_lru() is None
    assert pager.stats()["hot_count"] == 0
    assert pager.stats()["hot_bytes"] == 0

    # Zero max_hot_crafts rejects any page-in
    no_slot_pager = CraftPager(max_hot_bytes=1024, max_hot_crafts=0)
    with pytest.raises(MemoryError, match="max_hot_crafts=0"):
        no_slot_pager.mount("c1", 0, lambda: {})

    # Validation errors
    with pytest.raises(ValueError):
        CraftPager(max_hot_bytes=-1)
    with pytest.raises(ValueError):
        CraftPager(max_hot_bytes=100, max_hot_crafts=-1)
    with pytest.raises(ValueError):
        pager.mount("neg", -5, lambda: {})
    with pytest.raises(KeyError):
        pager.page_in("unregistered")


# ---------------------------------------------------------------------------
# LivingMlxEngine end-to-end tests on Apple Silicon MLX
# ---------------------------------------------------------------------------


class _InjectableMlxBackend:
    """Deterministic test backend that records modulated MLX hidden states."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def generate(
        self,
        prompt: str,
        *,
        max_tokens: int = 64,
        temperature: float = 0.0,
        hidden_state: mx.array | None = None,
        craft_id: str | None = None,
        craft_payload: Any = None,
    ) -> str:
        self.calls.append(
            {
                "prompt": prompt,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "hidden_state": hidden_state,
                "craft_id": craft_id,
                "craft_payload": craft_payload,
            }
        )
        tag = f"[{craft_id}] " if craft_id else ""
        return f"{tag}size=16, align=8, pads=[7], tail=0"


def test_living_mlx_engine_extract_hidden_state() -> None:
    """extract_hidden_state returns a real MLX float32 array with distinct encodings."""
    engine = LivingMlxEngine(hidden_dim=64)
    h1 = engine.extract_hidden_state("Compute #[repr(C)] layout for u8, u64.", dim=64)
    h2 = engine.extract_hidden_state("Implement checked_add for u32 in Rust.", dim=64)

    assert isinstance(h1, mx.array)
    assert isinstance(h2, mx.array)
    assert h1.dtype == mx.float32
    assert h2.dtype == mx.float32
    assert h1.shape == (64,)
    assert h2.shape == (64,)

    n1 = float(mx.sqrt(mx.sum(h1 * h1)).item())
    n2 = float(mx.sqrt(mx.sum(h2 * h2)).item())
    assert math.isfinite(n1) and n1 > 0.0
    assert math.isfinite(n2) and n2 > 0.0

    # Distinct prompts produce distinct hidden states
    diff = float(mx.sqrt(mx.sum((h1 - h2) * (h1 - h2))).item())
    assert diff > 0.1


def test_living_mlx_engine_end_to_end_plasticity_critic_and_pager() -> None:
    """End-to-end test of CraftPager hot-swapping, MlxFastWeightCortex modulation, and MlxWorldModelCritic."""
    backend = _InjectableMlxBackend()
    pager = CraftPager(max_hot_bytes=128)
    cortex = MlxFastWeightCortex(dim=64)
    critic = MlxWorldModelCritic(feat_dim=64, latent_dim=16, hidden_dim=32, seed=42)

    engine = LivingMlxEngine(
        backend=backend,
        pager=pager,
        critic=critic,
        cortex=cortex,
        hidden_dim=64,
        residual_scale=0.25,
    )

    # Register two 96-byte crafts on SSD (only one can fit in the 128-byte RAM budget at a time)
    load_log: list[str] = []
    engine.register_craft(
        "rust-abi",
        96,
        loader_fn=lambda: (load_log.append("rust-abi") or {"adapter": "rust-abi", "rank": 8}),
    )
    engine.register_craft(
        "sql-opt",
        96,
        loader_fn=lambda: (load_log.append("sql-opt") or {"adapter": "sql-opt", "rank": 8}),
    )

    prompt = "Compute #[repr(C)] layout for struct Header { tag: u8, addr: u64 }."

    # 1. Cold page-in of rust-abi
    res1 = engine.generate_with_plasticity(prompt, craft_id="rust-abi", max_tokens=32, temperature=0.0)
    assert res1["text"] == "[rust-abi] size=16, align=8, pads=[7], tail=0"
    assert res1["craft_paged_in"] is True
    assert res1["pager_stats"]["hot_count"] == 1
    assert res1["pager_stats"]["hot_bytes"] == 96
    assert res1["pager_stats"]["page_ins"] == 1
    assert res1["pager_stats"]["evictions"] == 0
    assert pager.is_hot("rust-abi")
    assert not pager.is_hot("sql-opt")

    # Critic prediction check
    pred1 = res1["critic_pred"]
    assert isinstance(pred1, CriticPrediction)
    assert 0.0 <= pred1.pass_prob <= 1.0
    assert pred1.failure_mode in FAILURE_MODES
    assert math.isfinite(pred1.score)
    assert math.isfinite(res1["hidden_norm"]) and res1["hidden_norm"] > 0.0

    h_before = backend.calls[-1]["hidden_state"]
    assert isinstance(h_before, mx.array)
    assert h_before.dtype == mx.float32
    assert h_before.shape == (64,)

    # 2. Second call with rust-abi -> cache hit (no page-in)
    res2 = engine.generate_with_plasticity(prompt, craft_id="rust-abi", max_tokens=32)
    assert res2["craft_paged_in"] is False
    assert res2["pager_stats"]["page_ins"] == 1
    assert res2["pager_stats"]["hit_rate"] == pytest.approx(0.5)
    assert load_log == ["rust-abi"]

    # 3. Online plasticity update via MlxFastWeightCortex -> changes residual-stream hidden state
    engine.learn_online(
        prompt,
        "size=16, align=8, pads=[7], tail=0",
        surprise=0.95,
        lr=0.4,
    )
    assert cortex.updates == 1

    res3 = engine.generate_with_plasticity(prompt, craft_id="rust-abi", max_tokens=32)
    h_after = backend.calls[-1]["hidden_state"]
    delta = float(mx.sqrt(mx.sum((h_after - h_before) * (h_after - h_before))).item())
    assert delta > 1e-3, "Fast-weight cortex must measurably modulate the residual stream"

    # 4. Hot-swap to sql-opt -> strictly enforces 128-byte budget by evicting rust-abi
    res4 = engine.generate_with_plasticity(
        "Optimize SQL join order for orders and customers.",
        craft_id="sql-opt",
        max_tokens=32,
    )
    assert res4["craft_paged_in"] is True
    assert res4["text"].startswith("[sql-opt]")
    assert res4["pager_stats"]["hot_bytes"] == 96
    assert res4["pager_stats"]["hot_bytes"] <= pager.max_hot_bytes
    assert res4["pager_stats"]["evictions"] == 1
    assert res4["pager_stats"]["page_ins"] == 2
    assert pager.is_hot("sql-opt")
    assert not pager.is_hot("rust-abi")
    assert load_log == ["rust-abi", "sql-opt"]


def test_living_mlx_engine_fallback_without_backend() -> None:
    """Engine works cleanly without an external model or backend (standalone MLX mode)."""
    engine = LivingMlxEngine(hidden_dim=32, max_hot_bytes=256)
    res = engine.generate_with_plasticity("Verify ABI padding.", max_tokens=16)
    assert isinstance(res["text"], str) and len(res["text"]) > 0
    assert res["craft_paged_in"] is False
    assert isinstance(res["critic_pred"], CriticPrediction)
    assert res["hidden_norm"] > 0.0
    assert res["pager_stats"]["hot_count"] == 0

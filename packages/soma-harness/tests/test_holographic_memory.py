# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for Wave 30: Holographic Episodic Memory & Active Forgetting."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from soma.holographic_memory import HolographicEpisodicMemory


def test_reinforced_memories_stay_recallable_and_graduate_for_promotion() -> None:
    mem = HolographicEpisodicMemory(
        dim=1024, n_shards=4, decay=0.92, promote_threshold=3.0
    )
    initial_bytes = mem.H.nbytes
    assert initial_bytes == 4 * 1024 * 4

    reinforced = [
        ("sqlite", "wal_mode", "enable_wal_for_concurrent_readers"),
        ("compiler", "o3_aliasing", "use_memcpy_instead_of_type_punning"),
        ("networking", "retry_policy", "exponential_backoff_with_jitter"),
    ]

    # Interleave repeated reinforcements of key invariants with many one-off noisy episodes.
    noise_idx = 0
    for round_idx in range(4):
        for _ in range(12):
            mem.remember(
                f"noise_topic_{noise_idx % 7}",
                f"ephemeral_ctx_{noise_idx}",
                f"one_off_outcome_{noise_idx}",
                salience=0.8,
            )
            noise_idx += 1

        for topic, ctx, outcome in reinforced:
            mem.remember(topic, ctx, outcome, salience=1.0)

        # Memory tensor byte size never grows.
        assert mem.H.nbytes == initial_bytes
        assert mem.memory_bytes == initial_bytes

        # Promotion threshold (3.0) is crossed starting on round_idx == 2 (3rd reinforcement).
        ready = mem.ready_for_handbook_promotion()
        if round_idx < 2:
            assert ready == []
        else:
            ready_keys = {(r["topic"], r["context_key"], r["outcome"]) for r in ready}
            assert ready_keys == set(reinforced)

    # All reinforced invariants must still be sharply recallable.
    for topic, ctx, expected in reinforced:
        recalled, confidence, energy = mem.recall(topic, ctx)
        assert recalled == expected
        assert confidence > 0.95
        assert np.isfinite(energy)

    # Final promotion list contains only the reinforced invariants (no one-off noise).
    promoted = mem.ready_for_handbook_promotion()
    assert len(promoted) == len(reinforced)
    for entry in promoted:
        assert entry["cumulative_salience"] == pytest.approx(4.0)
        assert entry["reinforcements"] == 4


def test_one_off_noise_decays_under_active_forgetting_with_constant_memory() -> None:
    mem = HolographicEpisodicMemory(
        dim=1024, n_shards=4, decay=0.92, promote_threshold=3.0
    )
    initial_bytes = mem.H.nbytes

    # Store a one-off noisy episode early on.
    mem.remember("scratch", "early_noise_ctx", "stale_noise_outcome", salience=1.0)
    early_strength = mem.trace_strength(
        "scratch", "early_noise_ctx", "stale_noise_outcome"
    )
    assert early_strength == pytest.approx(1.0, abs=1e-4)

    # Flood with 80 unrelated episodes while periodically reinforcing one true invariant.
    for step in range(80):
        mem.remember(
            "stream",
            f"transient_{step}",
            f"transient_outcome_{step}",
            salience=1.0,
        )
        if step % 15 == 14:
            mem.remember("core", "invariant_key", "stable_truth", salience=1.0)

    # Fixed-size tensor bytes never grew.
    assert mem.H.nbytes == initial_bytes
    assert mem.H.shape == (4, 1024)

    # Total Frobenius norm stays bounded by active exponential forgetting.
    # For unit-norm writes with decay=0.92, steady-state ||H||^2 <= 1 / (1 - 0.92^2) ~ 6.5.
    assert float(np.linalg.norm(mem.H)) < 5.0

    # The early one-off noise has decayed far below the reinforced invariant.
    decayed_strength = mem.trace_strength(
        "scratch", "early_noise_ctx", "stale_noise_outcome"
    )
    reinforced_strength = mem.trace_strength("core", "invariant_key", "stable_truth")
    assert abs(decayed_strength) < 0.15
    assert reinforced_strength > 0.7
    assert reinforced_strength > abs(decayed_strength) * 5.0

    # Reinforced invariant recalls cleanly and is ready for handbook promotion.
    outcome, conf, _ = mem.recall("core", "invariant_key")
    assert outcome == "stable_truth"
    assert conf > 0.95

    promoted = mem.ready_for_handbook_promotion()
    assert len(promoted) == 1
    assert promoted[0]["topic"] == "core"
    assert promoted[0]["context_key"] == "invariant_key"
    assert promoted[0]["outcome"] == "stable_truth"
    assert promoted[0]["cumulative_salience"] >= 3.0


def test_higher_salience_supersedes_older_outcome() -> None:
    mem = HolographicEpisodicMemory(dim=1024, n_shards=4, decay=0.92)
    mem.remember("deploy", "port_config", "old_port_8000", salience=1.0)
    for i in range(10):
        mem.remember("filler", f"k_{i}", f"v_{i}", salience=0.5)
    mem.remember("deploy", "port_config", "new_port_8443", salience=2.0)

    outcome, conf, _ = mem.recall("deploy", "port_config")
    assert outcome == "new_port_8443"
    assert conf > 0.95


@pytest.mark.parametrize("use_file_suffix", [False, True])
def test_save_and_load_roundtrip_preserves_exact_recall(
    tmp_path: Path, use_file_suffix: bool
) -> None:
    mem = HolographicEpisodicMemory(
        dim=512, n_shards=4, decay=0.90, promote_threshold=2.5
    )
    episodes = [
        ("math", "gcd_base", "return_a_when_b_is_zero", 1.5),
        ("math", "gcd_base", "return_a_when_b_is_zero", 1.5),
        ("git", "atomic_push", "use_force_with_lease", 1.0),
        ("git", "atomic_push", "use_force_with_lease", 1.0),
        ("git", "atomic_push", "use_force_with_lease", 1.0),
        ("temp", "one_off", "ephemeral_value", 0.5),
    ]
    for topic, ctx, outcome, sal in episodes:
        mem.remember(topic, ctx, outcome, salience=sal)

    save_target = tmp_path / ("episodic.npz" if use_file_suffix else "episodic_dir")
    mem.save(save_target)

    if use_file_suffix:
        assert (tmp_path / "episodic.npz").is_file()
        assert (tmp_path / "episodic.json").is_file()
    else:
        assert (save_target / "holographic_memory.npz").is_file()
        assert (save_target / "holographic_memory.json").is_file()

    loaded = HolographicEpisodicMemory.load(save_target)
    assert loaded.dim == mem.dim
    assert loaded.n_shards == mem.n_shards
    assert loaded.decay == pytest.approx(mem.decay)
    assert loaded.promote_threshold == pytest.approx(mem.promote_threshold)
    assert np.array_equal(loaded.H, mem.H)
    assert loaded.ready_for_handbook_promotion() == mem.ready_for_handbook_promotion()

    for topic, ctx in [("math", "gcd_base"), ("git", "atomic_push")]:
        assert loaded.recall(topic, ctx) == mem.recall(topic, ctx)


def test_validation_and_error_paths(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        HolographicEpisodicMemory(dim=1)
    with pytest.raises(ValueError):
        HolographicEpisodicMemory(n_shards=0)
    with pytest.raises(ValueError):
        HolographicEpisodicMemory(decay=0.0)
    with pytest.raises(ValueError):
        HolographicEpisodicMemory(decay=1.1)
    with pytest.raises(ValueError):
        HolographicEpisodicMemory(promote_threshold=0.0)

    mem = HolographicEpisodicMemory(dim=128, n_shards=2)
    with pytest.raises(ValueError):
        mem.recall("any", "key")
    with pytest.raises(ValueError):
        mem.remember("a", "b", "c", salience=0.0)
    with pytest.raises(FileNotFoundError):
        HolographicEpisodicMemory.load(tmp_path / "does_not_exist")

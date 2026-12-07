"""Tests for Wave 11: Holographic Superposition EGM (`egm/egm/holographic.py`)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soma_contract as sc

from egm.holographic import (
    HolographicFactorMemory,
    hrr_bind,
    hrr_involution,
    hrr_unbind,
    make_unitary_vector,
)


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def _pick_balanced_relations(mem: HolographicFactorMemory) -> list[str]:
    """Select one deterministic relation name per shard so 200 triples balance across shards."""
    by_shard: dict[int, str] = {}
    candidates = [
        "has_type",
        "has_align",
        "in_module",
        "has_owner",
        "has_tier",
        "has_region",
        "uses_abi",
        "has_policy",
        "has_codec",
        "has_runtime",
        "has_domain",
        "has_scope",
    ]
    for rel in candidates:
        s = mem.shard_for_relation(rel)
        if s not in by_shard:
            by_shard[s] = rel
        if len(by_shard) == mem.n_shards:
            break
    assert len(by_shard) == mem.n_shards
    return [by_shard[i] for i in range(mem.n_shards)]


def _build_200_triple_memory() -> tuple[HolographicFactorMemory, list[tuple[str, str, str]], list[str]]:
    mem = HolographicFactorMemory(dim=1024, n_shards=4)
    relations = _pick_balanced_relations(mem)
    targets = [f"target_{i:02d}" for i in range(32)]
    triples: list[tuple[str, str, str]] = []
    for i in range(200):
        entity = f"entity_{i:03d}"
        relation = relations[i % len(relations)]
        target = targets[(i * 7 + (i // len(relations)) * 3) % len(targets)]
        mem.store(entity, relation, target)
        triples.append((entity, relation, target))
    return mem, triples, targets


def test_unitary_hrr_bind_unbind_exactness() -> None:
    dim = 1024
    a = make_unitary_vector("struct:Point", dim=dim)
    b = make_unitary_vector("rel:alignment", dim=dim)
    c = make_unitary_vector("val:align_8", dim=dim)

    # Deterministic & unit-magnitude FFT spectrum
    assert np.allclose(a, make_unitary_vector("struct:Point", dim=dim))
    assert np.allclose(np.abs(np.fft.rfft(a)), 1.0, atol=1e-12)
    assert np.isclose(np.linalg.norm(a), 1.0, atol=1e-12)

    # Repeated binding preserves norm (unitary property)
    ab = hrr_bind(a, b)
    abc = hrr_bind(ab, c)
    assert np.isclose(np.linalg.norm(ab), 1.0, atol=1e-12)
    assert np.isclose(np.linalg.norm(abc), 1.0, atol=1e-12)

    # Involution is the exact inverse for unitary vectors
    recovered_b = hrr_unbind(ab, a)
    recovered_c = hrr_unbind(abc, ab)
    assert _cosine(recovered_b, b) > 0.999999
    assert _cosine(recovered_c, c) > 0.999999

    # Self-unbinding recovers the circular-convolution identity [1, 0, ..., 0]
    ident = hrr_bind(a, hrr_involution(a))
    expected_ident = np.zeros(dim, dtype=np.float64)
    expected_ident[0] = 1.0
    assert _cosine(ident, expected_ident) > 0.999999


def test_200_triples_recall_confidence_and_energy() -> None:
    mem, triples, _ = _build_200_triple_memory()

    # Fixed-size ~16 KB holographic tensor
    assert mem.H.shape == (4, 1024)
    assert mem.H.nbytes == 16_384

    raw_hits = 0
    settled_hits = 0
    raw_confs: list[float] = []
    settled_confs: list[float] = []
    raw_energies: list[float] = []
    settled_energies: list[float] = []

    for entity, relation, expected_target in triples:
        raw_sym, raw_conf = mem.query_raw(entity, relation)
        raw_e = mem.raw_energy(entity, relation, beta=12.0)
        settled_sym, settled_conf, settled_e = mem.query_settled(
            entity, relation, steps=8, beta=12.0
        )

        raw_hits += int(raw_sym == expected_target)
        settled_hits += int(settled_sym == expected_target)
        raw_confs.append(raw_conf)
        settled_confs.append(settled_conf)
        raw_energies.append(raw_e)
        settled_energies.append(settled_e)

        assert settled_e < raw_e

    raw_recall = raw_hits / len(triples)
    settled_recall = settled_hits / len(triples)

    assert settled_recall >= 0.98, f"expected >= 98% recall, got {settled_recall:.2%}"
    assert settled_recall >= raw_recall
    assert float(np.mean(settled_confs)) > float(np.mean(raw_confs))
    assert float(np.mean(settled_confs)) > 0.99
    assert float(np.mean(settled_energies)) < float(np.mean(raw_energies))


def test_handbook_hard_clamping_compliance() -> None:
    mem, triples, targets = _build_200_triple_memory()

    # Allowed subset covering half the codebook: 100% of queries must settle inside `clamps`
    allowed = set(targets[:8])
    for entity, relation, _ in triples:
        sym, conf, energy = mem.query_settled(
            entity, relation, steps=8, beta=12.0, clamps=allowed
        )
        assert sym in allowed
        assert conf > 0.5
        assert np.isfinite(energy)

    # Even when the true target is explicitly forbidden, settling obeys the hard clamp
    e0, r0, true_t0 = triples[0]
    forbidden_clamps = set(targets[:4]) - {true_t0}
    clamped_sym, _, _ = mem.query_settled(
        e0, r0, steps=8, beta=12.0, clamps=forbidden_clamps
    )
    assert clamped_sym in forbidden_clamps
    assert clamped_sym != true_t0

    # When true target is included in a smaller clamp set, recall stays exact
    inclusive_clamps = (set(targets[:5]) | {true_t0})
    exact_sym, exact_conf, _ = mem.query_settled(
        e0, r0, steps=8, beta=12.0, clamps=inclusive_clamps
    )
    assert exact_sym == true_t0
    assert exact_conf > 0.99

    with pytest.raises(ValueError, match="non-empty"):
        mem.query_settled(e0, r0, clamps=set())


def test_density_report_compression_over_10x() -> None:
    mem, triples, _ = _build_200_triple_memory()
    report = mem.density_report()

    assert set(report.keys()) == {
        "n_triples",
        "memory_bytes",
        "bytes_per_triple",
        "naive_dense_bytes",
        "compression_ratio",
    }
    assert report["n_triples"] == 200
    assert report["memory_bytes"] == 16_384
    assert report["bytes_per_triple"] == pytest.approx(16_384 / 200)
    assert report["naive_dense_bytes"] > report["memory_bytes"] * 10
    assert report["compression_ratio"] > 10.0


def test_export_as_organ_verified_craft_roundtrip(tmp_path: Path) -> None:
    mem, triples, _ = _build_200_triple_memory()
    base_hash = "blake3:" + "a" * 64
    craft_dir = tmp_path / "holographic.craft"

    exported = mem.export_as_organ(
        craft_dir,
        name="soma-holographic-memory",
        version="0.1.0",
        base_model_id="soma-base-1b",
        base_hash=base_hash,
        domains=("holographic", "relational"),
    )
    assert exported == craft_dir

    manifest = sc.verify_craft_dir(craft_dir, base_hash=base_hash)
    assert manifest["schema"] == "soma.craft/0.2"
    assert manifest["kind"] == "organ"
    assert manifest["organ"]["format"] == "gguf"
    assert manifest["organ"]["architecture"] == "egm"
    assert "holographic" in manifest["organ"]["domains"]

    reloaded = HolographicFactorMemory.from_organ_craft(craft_dir, base_hash=base_hash)
    assert reloaded.dim == mem.dim
    assert reloaded.n_shards == mem.n_shards
    assert np.array_equal(reloaded.H, mem.H)
    assert reloaded.density_report() == mem.density_report()

    # Spot-check reloaded settled recall matches original
    for entity, relation, expected_target in triples[:25]:
        sym_orig, _, _ = mem.query_settled(entity, relation)
        sym_reloaded, _, _ = reloaded.query_settled(entity, relation)
        assert sym_reloaded == sym_orig == expected_target

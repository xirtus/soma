"""Tests for Wave 25: Hierarchical Multi-Scale Holographic EGM (`egm/egm/holographic_scale.py`)."""
from __future__ import annotations

import numpy as np
import pytest

from egm.holographic_scale import (
    HAS_MLX,
    HierarchicalHolographicEGM,
    scale_benchmark,
)


def _make_1500_triples(
    n_triples: int = 1500,
    n_relations: int = 16,
    n_targets: int = 64,
) -> tuple[list[tuple[str, str, str]], list[str]]:
    relations = [f"rel_{r:02d}" for r in range(n_relations)]
    targets = [f"target_{t:03d}" for t in range(n_targets)]
    triples = [
        (
            f"entity_{i:04d}",
            relations[i % n_relations],
            targets[(i * 7 + (i // n_relations) * 3) % n_targets],
        )
        for i in range(n_triples)
    ]
    return triples, targets


def test_1500_triples_recall_compression_and_backend_parity() -> None:
    mem = HierarchicalHolographicEGM(dim=1024, n_buckets=16, sub_dim=512)
    triples, _ = _make_1500_triples(1500)
    queries = [(e, r) for e, r, _ in triples]
    expected = [t for _, _, t in triples]

    mem.store_batch(triples)

    # Level-1 compact float16 shards: (16, 512) -> 16,384 bytes
    assert mem.H.shape == (16, 512)
    assert mem.H.dtype == np.float16
    assert mem.H.nbytes == 16_384

    # Compression ratio >= 50x over naive dense float32 relational matrix
    report = mem.density_report()
    assert report["n_triples"] == 1500
    assert report["memory_bytes"] == 16_384
    assert report["compression_ratio"] >= 50.0, (
        f"expected >= 50x compression, got {report['compression_ratio']:.1f}x"
    )

    # Batched Level-2 settling on NumPy
    np_results = mem.query_batch_settled(queries, steps=6, beta=16.0, backend="numpy")
    assert len(np_results) == 1500
    np_preds = [sym for sym, _, _ in np_results]
    np_confs = [conf for _, conf, _ in np_results]
    np_energies = [energy for _, _, energy in np_results]

    np_recall = sum(p == e for p, e in zip(np_preds, expected)) / len(expected)
    assert np_recall >= 0.97, f"expected >= 97% numpy recall, got {np_recall:.2%}"
    assert float(np.mean(np_confs)) > 0.99
    assert np.all(np.isfinite(np_energies))

    # Batched Level-2 settling on Apple Silicon MLX GPU must match NumPy top-1 identically
    if HAS_MLX:
        mlx_results = mem.query_batch_settled(
            queries, steps=6, beta=16.0, backend="mlx"
        )
        assert len(mlx_results) == 1500
        mlx_preds = [sym for sym, _, _ in mlx_results]
        mlx_confs = [conf for _, conf, _ in mlx_results]
        mlx_energies = [energy for _, _, energy in mlx_results]

        mlx_recall = sum(p == e for p, e in zip(mlx_preds, expected)) / len(expected)
        assert mlx_recall >= 0.97, f"expected >= 97% mlx recall, got {mlx_recall:.2%}"
        assert mlx_preds == np_preds, (
            "NumPy and MLX backends must produce identical top-1 predictions"
        )
        assert float(np.mean(mlx_confs)) > 0.99
        assert np.all(np.isfinite(mlx_energies))


def test_handbook_hard_clamping_both_backends() -> None:
    mem = HierarchicalHolographicEGM(dim=1024, n_buckets=16, sub_dim=512)
    triples, targets = _make_1500_triples(300)
    mem.store_batch(triples)

    sample_queries = [(e, r) for e, r, _ in triples[:64]]
    allowed = set(targets[:8])

    backends = ["numpy", "mlx"] if HAS_MLX else ["numpy"]
    preds_by_backend: dict[str, list[str]] = {}

    for backend in backends:
        res = mem.query_batch_settled(
            sample_queries, steps=6, beta=16.0, backend=backend, clamps=allowed
        )
        preds = [sym for sym, _, _ in res]
        preds_by_backend[backend] = preds
        assert all(sym in allowed for sym in preds)
        assert all(np.isfinite(energy) for _, _, energy in res)

        # Explicitly forbid true target of triple 0
        e0, r0, true_t0 = triples[0]
        forbidden = set(targets[:6]) - {true_t0}
        clamped = mem.query_batch_settled(
            [(e0, r0)], steps=6, beta=16.0, backend=backend, clamps=forbidden
        )
        assert clamped[0][0] in forbidden
        assert clamped[0][0] != true_t0

        with pytest.raises(ValueError, match="non-empty"):
            mem.query_batch_settled([(e0, r0)], backend=backend, clamps=set())

    if HAS_MLX:
        assert preds_by_backend["mlx"] == preds_by_backend["numpy"]


def test_scale_benchmark_1500_triples() -> None:
    bench = scale_benchmark(n_triples=1500)

    assert bench["n_triples"] == 1500
    assert bench["memory_bytes"] == 16_384
    assert bench["exact_recall"] >= 0.97
    assert bench["numpy_recall"] >= 0.97
    assert bench["compression_ratio"] >= 50.0
    assert bench["numpy_queries_per_sec"] > 0.0
    assert bench["backends_match"] is True

    # Both pure additive HRR and supervised refinement are reported separately.
    assert bench["refine_true"]["refine"] is True
    assert bench["refine_false"]["refine"] is False
    assert bench["refine_true"]["settled_recall"] >= 0.97
    assert bench["refine_false"]["settled_recall"] < bench["refine_true"]["settled_recall"]
    assert bench["refine_false"]["raw_recall"] == pytest.approx(
        bench["refine_false"]["settled_recall"], abs=0.01
    )
    assert "raw_recall" in bench and "settled_delta" in bench
    assert bench["settled_delta"] == pytest.approx(
        bench["settled_recall"] - bench["raw_recall"]
    )

    # Sequential store_batch calls retain earlier batches instead of overwriting.
    retention = bench["multi_batch_retention"]
    assert retention["refine"] is True
    assert retention["batch_size"] == 750
    assert retention["batch1_recall"] >= 0.9
    assert retention["batch2_recall"] >= 0.9
    assert retention["combined_recall"] >= 0.97

    if HAS_MLX:
        assert bench["mlx_available"] is True
        assert bench["mlx_recall"] >= 0.97
        assert bench["mlx_queries_per_sec"] is not None
        assert bench["mlx_queries_per_sec"] > 0.0


def test_multi_batch_store_batch_preserves_prior_batches() -> None:
    mem = HierarchicalHolographicEGM(dim=1024, n_buckets=16, sub_dim=512)
    triples, _ = _make_1500_triples(600)
    first, second = triples[:300], triples[300:]
    mem.store_batch(first, refine=True)
    mem.store_batch(second, refine=True)

    queries = [(e, r) for e, r, _ in triples]
    expected = [t for _, _, t in triples]
    preds = [
        sym for sym, _, _ in mem.query_batch_settled(queries, backend="numpy")
    ]
    first_recall = sum(p == e for p, e in zip(preds[:300], expected[:300])) / 300
    combined_recall = sum(p == e for p, e in zip(preds, expected)) / 600
    assert first_recall >= 0.9
    assert combined_recall >= 0.9


def test_auto_backend_uses_numpy_for_small_batches(monkeypatch: pytest.MonkeyPatch) -> None:
    mem = HierarchicalHolographicEGM(dim=256, n_buckets=4, storage_dtype="float16")
    mem.store_batch([("sym_a", "defined_in", "file:a.rs")])

    calls: list[str] = []
    orig_np = mem._query_batch_numpy
    orig_mx = mem._query_batch_mlx

    def spy_np(*args, **kwargs):
        calls.append("numpy")
        return orig_np(*args, **kwargs)

    def spy_mx(*args, **kwargs):
        calls.append("mlx")
        return orig_mx(*args, **kwargs)

    monkeypatch.setattr(mem, "_query_batch_numpy", spy_np)
    monkeypatch.setattr(mem, "_query_batch_mlx", spy_mx)

    res = mem.query_batch_settled([("sym_a", "defined_in")], backend="auto")
    assert res[0][0] == "file:a.rs"
    assert calls == ["numpy"]


def test_density_report_codebook_and_sparse_baselines() -> None:
    mem = HierarchicalHolographicEGM(dim=1024, n_buckets=16, sub_dim=512)
    triples, targets = _make_1500_triples(1500)
    mem.store_batch(triples, refine=False)

    # Without triples, codebook accounting is still reported and sparse fields are None.
    no_triples = mem.density_report()
    assert no_triples["n_targets"] == len(targets)
    assert no_triples["target_codebook_bytes"] > 0
    assert no_triples["runtime_codebook_bytes"] == len(targets) * 512 * 4
    assert (
        no_triples["total_artifact_bytes"]
        == no_triples["memory_bytes"] + no_triples["target_codebook_bytes"]
    )
    assert no_triples["raw_triples_bytes"] is None
    assert no_triples["gzip_triples_bytes"] is None
    assert no_triples["vs_raw_triples_ratio"] is None
    assert no_triples["vs_gzip_triples_ratio"] is None

    # With triples, exact raw and deterministic gzip baselines are computed.
    with_triples = mem.density_report(triples=triples)
    assert with_triples["raw_triples_bytes"] is not None
    assert with_triples["gzip_triples_bytes"] is not None
    assert 0 < with_triples["gzip_triples_bytes"] < with_triples["raw_triples_bytes"]
    assert with_triples["vs_raw_triples_ratio"] == pytest.approx(
        with_triples["raw_triples_bytes"] / with_triples["total_artifact_bytes"]
    )
    assert with_triples["vs_gzip_triples_ratio"] == pytest.approx(
        with_triples["gzip_triples_bytes"] / with_triples["total_artifact_bytes"]
    )

    # scale_benchmark populates the sparse-baseline fields automatically.
    bench = scale_benchmark(n_triples=300, n_buckets=4, sub_dim=256)
    assert bench["total_artifact_bytes"] > bench["memory_bytes"]
    assert bench["raw_triples_bytes"] is not None
    assert bench["gzip_triples_bytes"] is not None
    assert bench["vs_raw_triples_ratio"] is not None
    assert bench["vs_gzip_triples_ratio"] is not None

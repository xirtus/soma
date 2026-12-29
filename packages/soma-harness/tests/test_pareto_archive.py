# SPDX-License-Identifier: GPL-3.0-or-later
from __future__ import annotations

import json
from pathlib import Path

import pytest

from soma.pareto_archive import (
    ArchiveEntry,
    ParetoArchive,
    _normalize_objectives,
    dominates,
)


def _make_entry(
    entry_id: str,
    *,
    name: str = "",
    kind: str = "lora",
    accuracy: float = 0.90,
    latency_ms: float = 10.0,
    ram_bytes: int = 100_000_000,
    compression_ratio: float = 10.0,
    metadata: dict | None = None,
) -> ArchiveEntry:
    return ArchiveEntry(
        entry_id=entry_id,
        name=name or entry_id,
        kind=kind,  # type: ignore[arg-type]
        accuracy=accuracy,
        latency_ms=latency_ms,
        ram_bytes=ram_bytes,
        compression_ratio=compression_ratio,
        metadata=metadata or {},
    )


class TestDominance:
    def test_strict_dominance_all_objectives(self) -> None:
        strong = _make_entry(
            "strong",
            accuracy=0.95,
            latency_ms=5.0,
            ram_bytes=1_000_000,
            compression_ratio=100.0,
        )
        weak = _make_entry(
            "weak",
            accuracy=0.80,
            latency_ms=20.0,
            ram_bytes=10_000_000,
            compression_ratio=10.0,
        )
        assert dominates(strong, weak) is True
        assert dominates(weak, strong) is False

    @pytest.mark.parametrize(
        "overrides",
        [
            {"accuracy": 0.91},
            {"latency_ms": 9.9},
            {"ram_bytes": 99_999_999},
            {"compression_ratio": 10.1},
        ],
    )
    def test_strict_dominance_single_objective_improvement(
        self, overrides: dict
    ) -> None:
        base = _make_entry("base")
        better = _make_entry("better", **overrides)
        assert dominates(better, base) is True
        assert dominates(base, better) is False

    def test_identical_entries_do_not_dominate(self) -> None:
        a = _make_entry("a")
        b = _make_entry("b")
        assert dominates(a, b) is False
        assert dominates(b, a) is False

    def test_incomparable_tradeoffs_do_not_dominate(self) -> None:
        fast_organ = _make_entry(
            "egm_organ",
            kind="organ",
            accuracy=0.82,
            latency_ms=0.4,
            ram_bytes=16_384,
            compression_ratio=100_000.0,
        )
        accurate_lora = _make_entry(
            "big_lora",
            kind="lora",
            accuracy=0.97,
            latency_ms=42.0,
            ram_bytes=1_800_000_000,
            compression_ratio=12.0,
        )
        assert dominates(fast_organ, accurate_lora) is False
        assert dominates(accurate_lora, fast_organ) is False

    def test_entry_validation(self) -> None:
        with pytest.raises(ValueError, match="kind"):
            _make_entry("bad_kind", kind="invalid")
        with pytest.raises(ValueError, match="latency_ms"):
            _make_entry("bad_lat", latency_ms=-1.0)
        with pytest.raises(ValueError, match="ram_bytes"):
            _make_entry("bad_ram", ram_bytes=-1)
        with pytest.raises(ValueError, match="compression_ratio"):
            _make_entry("bad_comp", compression_ratio=-0.5)


def test_compression_normalization_zero_at_or_below_one_and_monotone_above() -> None:
    def comp(ratio: float) -> float:
        return _normalize_objectives(_make_entry("x", compression_ratio=ratio))[3]

    assert comp(0.0) == 0.0
    assert comp(0.5) == 0.0
    assert comp(1.0) == 0.0
    assert 0.0 < comp(1.01) < comp(2.0) < comp(10.0) < comp(100.0) < 1.0


class TestParetoArchive:
    def test_prunes_dominated_entries_and_keeps_full_history(
        self, tmp_path: Path
    ) -> None:
        archive = ParetoArchive(tmp_path)

        weak_1 = _make_entry(
            "weak_1",
            accuracy=0.75,
            latency_ms=30.0,
            ram_bytes=500_000_000,
            compression_ratio=5.0,
        )
        weak_2 = _make_entry(
            "weak_2",
            accuracy=0.80,
            latency_ms=25.0,
            ram_bytes=400_000_000,
            compression_ratio=8.0,
        )
        r1 = archive.insert(weak_1)
        assert r1 == {"on_front": True, "pruned_ids": [], "front_size": 1}

        # weak_2 dominates weak_1
        r2 = archive.insert(weak_2)
        assert r2 == {"on_front": True, "pruned_ids": ["weak_1"], "front_size": 1}

        # Inserting a candidate dominated by weak_2 is rejected from front
        worse = _make_entry(
            "worse",
            accuracy=0.78,
            latency_ms=26.0,
            ram_bytes=450_000_000,
            compression_ratio=6.0,
        )
        r3 = archive.insert(worse)
        assert r3 == {"on_front": False, "pruned_ids": [], "front_size": 1}

        # Full history retains all 3 insertions; front has only weak_2
        assert [e.entry_id for e in archive.pareto_front()] == ["weak_2"]
        assert [e.entry_id for e in archive.history()] == [
            "weak_1",
            "weak_2",
            "worse",
        ]

    def test_retains_complementary_specialists_and_increases_hypervolume(
        self, tmp_path: Path
    ) -> None:
        archive = ParetoArchive(tmp_path)
        assert archive.hypervolume_proxy() == 0.0

        egm_organ = _make_entry(
            "organ_16kb",
            name="Ultra-fast 16KB EGM Organ",
            kind="organ",
            accuracy=0.82,
            latency_ms=0.35,
            ram_bytes=16_384,
            compression_ratio=112_000.0,
            metadata={"domain": "routing", "rank": 0},
        )
        mid_epoch = _make_entry(
            "epoch_balanced",
            name="Balanced Epoch Checkpoint",
            kind="epoch",
            accuracy=0.91,
            latency_ms=8.5,
            ram_bytes=128 * 1024 * 1024,
            compression_ratio=500.0,
            metadata={"epoch": 4},
        )
        heavy_lora = _make_entry(
            "lora_1_8gb",
            name="High-Accuracy 1.8GB LoRA",
            kind="lora",
            accuracy=0.97,
            latency_ms=48.0,
            ram_bytes=1_800_000_000,
            compression_ratio=12.0,
            metadata={"lora_rank": 64},
        )

        r1 = archive.insert(egm_organ)
        hv1 = archive.hypervolume_proxy()
        assert r1["on_front"] is True and r1["front_size"] == 1
        assert hv1 > 0.0

        r2 = archive.insert(mid_epoch)
        hv2 = archive.hypervolume_proxy()
        assert r2["on_front"] is True and r2["front_size"] == 2
        assert hv2 > hv1

        r3 = archive.insert(heavy_lora)
        hv3 = archive.hypervolume_proxy()
        assert r3["on_front"] is True and r3["front_size"] == 3
        assert hv3 > hv2

        front_ids = [e.entry_id for e in archive.pareto_front()]
        # Ordered highest accuracy first
        assert front_ids == ["lora_1_8gb", "epoch_balanced", "organ_16kb"]

    def test_select_for_budget_across_hardware_tiers(self, tmp_path: Path) -> None:
        archive = ParetoArchive(tmp_path)
        organ = _make_entry(
            "organ_16kb",
            kind="organ",
            accuracy=0.82,
            latency_ms=0.5,
            ram_bytes=16_384,
            compression_ratio=100_000.0,
        )
        laptop_lora = _make_entry(
            "lora_laptop",
            kind="lora",
            accuracy=0.92,
            latency_ms=12.0,
            ram_bytes=256 * 1024 * 1024,  # 256 MB
            compression_ratio=64.0,
        )
        ultra_lora = _make_entry(
            "lora_ultra",
            kind="lora",
            accuracy=0.98,
            latency_ms=55.0,
            ram_bytes=1_800_000_000,  # 1.8 GB
            compression_ratio=10.0,
        )
        for entry in (organ, laptop_lora, ultra_lora):
            archive.insert(entry)

        # Edge / sub-millisecond budget -> 16 KB EGM organ
        edge_pick = archive.select_for_budget(
            max_ram_bytes=64 * 1024, max_latency_ms=2.0
        )
        assert edge_pick is not None and edge_pick.entry_id == "organ_16kb"

        # 16 GB laptop with strict 512 MB craft RAM cap & 20 ms latency -> laptop_lora
        laptop_pick = archive.select_for_budget(
            max_ram_bytes=512 * 1024 * 1024, max_latency_ms=20.0
        )
        assert laptop_pick is not None and laptop_pick.entry_id == "lora_laptop"

        # 256 GB M5 Ultra -> highest-accuracy LoRA
        ultra_pick = archive.select_for_budget(
            max_ram_bytes=256 * 1024 * 1024 * 1024
        )
        assert ultra_pick is not None and ultra_pick.entry_id == "lora_ultra"

        # Unsatisfiable accuracy floor -> None
        assert archive.select_for_budget(min_accuracy=0.995) is None

        # Unsatisfiable RAM cap -> None
        assert archive.select_for_budget(max_ram_bytes=1024) is None

    def test_atomic_save_and_load_persistence(self, tmp_path: Path) -> None:
        bundle_dir = tmp_path / "soma_bundle"
        archive = ParetoArchive(bundle_dir)

        expected_file = bundle_dir / "rsi" / "pareto_archive.json"
        assert archive.path == expected_file

        organ = _make_entry(
            "organ_16kb",
            kind="organ",
            accuracy=0.83,
            latency_ms=0.4,
            ram_bytes=16_384,
            compression_ratio=90_000.0,
            metadata={"source": "egm_crystallize"},
        )
        dominated = _make_entry(
            "organ_slow",
            kind="organ",
            accuracy=0.80,
            latency_ms=2.0,
            ram_bytes=32_768,
            compression_ratio=45_000.0,
        )
        lora = _make_entry(
            "lora_heavy",
            kind="lora",
            accuracy=0.96,
            latency_ms=40.0,
            ram_bytes=1_800_000_000,
            compression_ratio=12.0,
            metadata={"adapter": "qwen-coder-r32"},
        )

        archive.insert(organ)
        archive.insert(dominated)
        archive.insert(lora)

        assert expected_file.exists()
        raw = json.loads(expected_file.read_text("utf-8"))
        assert raw["version"] == 1
        assert len(raw["front"]) == 2
        assert len(raw["history"]) == 3

        # Reload via bundle directory and via explicit JSON file path
        reloaded_bundle = ParetoArchive(bundle_dir)
        reloaded_file = ParetoArchive(expected_file)

        for reloaded in (reloaded_bundle, reloaded_file):
            assert [e.entry_id for e in reloaded.pareto_front()] == [
                "lora_heavy",
                "organ_16kb",
            ]
            assert [e.entry_id for e in reloaded.history()] == [
                "organ_16kb",
                "organ_slow",
                "lora_heavy",
            ]
            assert reloaded.pareto_front()[0].metadata == {
                "adapter": "qwen-coder-r32"
            }
            assert reloaded.hypervolume_proxy() == pytest.approx(
                archive.hypervolume_proxy()
            )

        stats = reloaded_bundle.stats()
        assert stats["total_inserted"] == 3
        assert stats["front_size"] == 2
        assert stats["pruned_count"] == 1
        assert stats["kinds_on_front"] == {"lora": 1, "organ": 1}
        assert stats["best_accuracy"] == pytest.approx(0.96)
        assert stats["min_latency_ms"] == pytest.approx(0.4)
        assert stats["min_ram_bytes"] == 16_384
        assert stats["max_compression_ratio"] == pytest.approx(90_000.0)
        assert stats["hypervolume_proxy"] > 0.0

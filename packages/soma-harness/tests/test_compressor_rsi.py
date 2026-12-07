"""Tests for Wave 34: Self-Optimizing Lossless Corpus Compressor (soma.compressor_rsi)."""

from __future__ import annotations

import hashlib
import json
import zlib
from pathlib import Path

import pytest

from soma.compressor_rsi import (
    AdaptiveCorpusCompressor,
    CompressorConfig,
    CompressorRsiOptimizer,
    decompress_blob,
)

SOMA_SRC_DIR = Path(__file__).resolve().parents[1] / "soma"


def _load_real_source_corpora() -> tuple[bytes, bytes]:
    """Load real Python source files from macq-src split into disjoint dev & locked corpora."""
    py_files = sorted(p for p in SOMA_SRC_DIR.glob("*.py") if p.is_file())
    assert len(py_files) >= 10, f"Expected >= 10 source files in {SOMA_SRC_DIR}"
    split = int(len(py_files) * 0.6)
    dev_files = py_files[:split]
    locked_files = py_files[split:]

    dev_corpus = b"\n".join(
        f"# FILE: {p.name}\n".encode("utf-8") + p.read_bytes() for p in dev_files
    )
    locked_corpus = b"\n".join(
        f"# FILE: {p.name}\n".encode("utf-8") + p.read_bytes() for p in locked_files
    )
    return dev_corpus, locked_corpus


def _load_real_jsonl_corpora() -> tuple[bytes, bytes]:
    """Build real structured JSONL corpora from disjoint macq-src Python files."""
    py_files = sorted(p for p in SOMA_SRC_DIR.glob("*.py") if p.is_file())[:16]
    split = len(py_files) // 2

    def _to_jsonl(files: list[Path]) -> bytes:
        rows: list[str] = []
        for path in files:
            text = path.read_text(encoding="utf-8", errors="replace")
            for lineno, line in enumerate(text.splitlines()[:80], start=1):
                rows.append(
                    json.dumps(
                        {
                            "module": f"soma.{path.stem}",
                            "path": str(path.name),
                            "line_no": lineno,
                            "indent": len(line) - len(line.lstrip(" ")),
                            "content": line,
                        },
                        separators=(",", ":"),
                    )
                )
        return ("\n".join(rows) + "\n").encode("utf-8")

    return _to_jsonl(py_files[:split]), _to_jsonl(py_files[split:])


def test_rsi_optimizer_beats_zlib_on_real_source_corpus() -> None:
    """CompressorRsiOptimizer beats raw zlib(level=6) on both dev and locked real code."""
    dev_corpus, locked_corpus = _load_real_source_corpora()
    raw_zlib_dev = len(zlib.compress(dev_corpus, level=6))
    raw_zlib_locked = len(zlib.compress(locked_corpus, level=6))

    optimizer = CompressorRsiOptimizer()
    result = optimizer.optimize(dev_corpus, locked_corpus)

    for key in (
        "baseline_bytes",
        "best_bytes",
        "compression_ratio",
        "improvement_pct",
        "bit_exact_verified",
        "best_config",
        "locked_bytes",
    ):
        assert key in result, f"Missing required result key: {key}"

    assert result["bit_exact_verified"] is True
    assert result["promoted"] is True
    assert result["baseline_bytes"] == raw_zlib_dev
    assert result["best_bytes"] < raw_zlib_dev
    assert result["locked_bytes"] < raw_zlib_locked
    assert result["improvement_pct"] > 0.0
    assert result["locked_improvement_pct"] > 0.0
    assert result["compression_ratio"] > 1.0
    assert result["best_config"] is not None

    # Explicit independent bit-exact round-trip check on best promoted compressor.
    comp = optimizer.best_compressor
    assert comp is not None
    dev_blob = comp.compress(dev_corpus)
    locked_blob = comp.compress(locked_corpus)
    assert comp.decompress(dev_blob) == dev_corpus
    assert decompress_blob(dev_blob) == dev_corpus
    assert comp.decompress(locked_blob) == locked_corpus
    assert decompress_blob(locked_blob) == locked_corpus


def test_rsi_optimizer_beats_zlib_on_real_jsonl_corpus() -> None:
    """CompressorRsiOptimizer beats raw zlib(level=6) on structured JSONL corpora."""
    dev_jsonl, locked_jsonl = _load_real_jsonl_corpora()
    raw_zlib_dev = len(zlib.compress(dev_jsonl, level=6))
    raw_zlib_locked = len(zlib.compress(locked_jsonl, level=6))

    optimizer = CompressorRsiOptimizer()
    result = optimizer.optimize(dev_jsonl, locked_jsonl)

    assert result["bit_exact_verified"] is True
    assert result["promoted"] is True
    assert result["best_bytes"] < raw_zlib_dev
    assert result["locked_bytes"] < raw_zlib_locked
    assert result["improvement_pct"] > 0.0
    assert result["locked_improvement_pct"] > 0.0

    comp = optimizer.best_compressor
    assert comp is not None
    assert decompress_blob(comp.compress(dev_jsonl)) == dev_jsonl
    assert decompress_blob(comp.compress(locked_jsonl)) == locked_jsonl


def test_no_locked_corpus_leakage_into_dictionary() -> None:
    """Dictionary training must depend strictly on dev_corpus, never locked_corpus."""
    dev_corpus, locked_a = _load_real_jsonl_corpora()
    locked_b = locked_a + (b'{"unique_locked_secret_token_xyz": 999999}\n' * 300)

    cfg = CompressorConfig(dict_size=64, min_token_len=4, use_delta=True, backend="lzma")
    comp = AdaptiveCorpusCompressor(cfg).fit(dev_corpus)
    assert all(b"unique_locked_secret_token_xyz" not in tok for tok in comp.dictionary)

    opt_a = CompressorRsiOptimizer(
        search_space={
            "dict_size": [64],
            "min_token_len": [4],
            "use_delta": [True],
            "backend": ["lzma"],
        }
    )
    opt_b = CompressorRsiOptimizer(
        search_space={
            "dict_size": [64],
            "min_token_len": [4],
            "use_delta": [True],
            "backend": ["lzma"],
        }
    )
    opt_a.optimize(dev_corpus, locked_a)
    opt_b.optimize(dev_corpus, locked_b)
    assert opt_a.best_compressor is not None
    assert opt_b.best_compressor is not None
    assert opt_a.best_compressor.dictionary == opt_b.best_compressor.dictionary


@pytest.mark.parametrize("backend", ["zlib", "bz2", "lzma"])
@pytest.mark.parametrize("use_delta", [False, True])
@pytest.mark.parametrize("dict_size", [0, 32])
def test_bit_exact_edge_cases(backend: str, use_delta: bool, dict_size: int) -> None:
    """Bit-exact round-trip across empty, binary, escape-heavy, and multiline inputs."""
    samples = [
        b"",
        b"\n",
        b"\n\n\n",
        bytes(range(256)) * 4,
        b"\xfe\xff\xfe\x00\x01\xfe\xff\n" * 64,
        b'{"key": "value", "nested": [1, 2, 3]}\n' * 50,
    ]
    train_corpus = b'{"key": "value", "nested": [1, 2, 3]}\n' * 50
    cfg = CompressorConfig(
        dict_size=dict_size,
        min_token_len=4,
        use_delta=use_delta,
        backend=backend,
    )
    comp = AdaptiveCorpusCompressor(cfg).fit(train_corpus)

    for sample in samples:
        blob = comp.compress_and_verify(sample)
        assert decompress_blob(blob) == sample


def test_promotion_gate_rejects_non_improving_incompressible_data() -> None:
    """Incompressible pseudo-random bytes should not falsely promote a larger stream."""
    incompressible_dev = b"".join(
        hashlib.sha256(f"dev-{i}".encode()).digest() for i in range(64)
    )
    incompressible_locked = b"".join(
        hashlib.sha256(f"locked-{i}".encode()).digest() for i in range(64)
    )
    optimizer = CompressorRsiOptimizer(
        search_space={
            "dict_size": [0, 16],
            "min_token_len": [4],
            "use_delta": [False, True],
            "backend": ["zlib", "lzma"],
        }
    )
    result = optimizer.optimize(incompressible_dev, incompressible_locked)
    assert result["bit_exact_verified"] is True
    assert result["promoted"] is False
    assert result["best_config"] is None
    assert result["improvement_pct"] == 0.0

"""Wave 34: Self-Optimizing Lossless Corpus Compressor (Vals RSI Compression Pillar).

Pure Python stdlib (``zlib``, ``lzma``, ``bz2``, ``struct``) Adaptive Structural
Lossless Compressor tailored to structured code, JSONL, and log corpora.

Key properties:
- Learns a compact domain token / struct-key dictionary strictly from the dev
  corpus (never leaking held-out / locked corpus bytes into dictionary training).
- Optional line-prefix delta pre-conditioner that separates common indentation /
  timestamp / JSON-key prefixes from line suffixes into a columnar stream.
- Paired with stdlib ``zlib``, ``bz2``, or ``lzma`` entropy backends.
- Self-contained framed binary format (``SCR1``) so any compressed blob can be
  decompressed bit-for-bit without external state.
- Strict bit-exact lossless verification gate (``assert decompress(compress(x)) == x``)
  enforced on every candidate configuration during RSI optimization.
"""

from __future__ import annotations

import bz2
import lzma
import re
import struct
import zlib
from collections import Counter
from dataclasses import asdict, dataclass
from typing import Any

MAGIC = b"SCR1"
_HEADER_STRUCT = struct.Struct("<4sBBB")  # magic, backend_id, flags, escape_byte

_FLAG_TOKEN_DICT = 1 << 0
_FLAG_LINE_DELTA = 1 << 1

_BACKEND_TO_ID: dict[str, int] = {
    "zlib": 0,
    "lzma": 1,
    "bz2": 2,
}
_ID_TO_BACKEND: dict[int, str] = {v: k for k, v in _BACKEND_TO_ID.items()}

# Token extractor for structured code, JSONL keys, identifiers, and indentation runs.
_TOKEN_REGEX = re.compile(
    rb'"[A-Za-z0-9_./:-]{2,40}":?|[A-Za-z_][A-Za-z0-9_]{2,32}| {4,16}'
)


class LosslessVerificationError(AssertionError):
    """Raised when a compressor candidate fails bit-exact round-trip verification."""


@dataclass(frozen=True)
class CompressorConfig:
    """Configuration for ``AdaptiveCorpusCompressor``."""

    dict_size: int = 64
    min_token_len: int = 4
    use_delta: bool = True
    backend: str = "lzma"

    def __post_init__(self) -> None:
        if self.backend not in _BACKEND_TO_ID:
            raise ValueError(
                f"Unsupported backend {self.backend!r}; expected one of {sorted(_BACKEND_TO_ID)}"
            )
        if not (0 <= self.dict_size <= 254):
            raise ValueError("dict_size must be in [0, 254]")
        if self.min_token_len < 3:
            raise ValueError("min_token_len must be >= 3")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CandidateEvaluation:
    """Measured metrics for a single candidate configuration."""

    config: CompressorConfig
    dev_bytes: int
    locked_bytes: int
    dev_baseline_bytes: int
    locked_baseline_bytes: int
    bit_exact_verified: bool
    promoted: bool


def _line_delta_encode(data: bytes) -> bytes:
    """Encode consecutive line common-prefix lengths into a columnar stream.

    Splits strictly on ``0x0A`` (``b'\\n'``), so suffixes never contain ``b'\\n'``
    and the transform is 100% bit-exact for arbitrary ``bytes`` inputs.
    """
    lines = data.split(b"\n")
    n_lines = len(lines)
    lcp_arr = bytearray(n_lines)
    suffixes: list[bytes] = [lines[0]]
    prev = lines[0]

    for idx in range(1, n_lines):
        curr = lines[idx]
        max_len = min(len(prev), len(curr), 255)
        lcp = 0
        if max_len > 0 and prev[0] == curr[0]:
            while lcp < max_len and prev[lcp] == curr[lcp]:
                lcp += 1
        lcp_arr[idx] = lcp
        suffixes.append(curr[lcp:])
        prev = curr

    suffix_payload = b"\n".join(suffixes)
    return struct.pack("<I", n_lines) + bytes(lcp_arr) + suffix_payload


def _line_delta_decode(payload: bytes) -> bytes:
    """Exact inverse of ``_line_delta_encode``."""
    if len(payload) < 4:
        raise ValueError("Corrupted delta payload: missing line count header")
    (n_lines,) = struct.unpack_from("<I", payload, 0)
    header_end = 4 + n_lines
    if len(payload) < header_end:
        raise ValueError("Corrupted delta payload: truncated LCP table")

    lcp_arr = payload[4:header_end]
    suffixes = payload[header_end:].split(b"\n")
    if len(suffixes) != n_lines:
        raise ValueError(
            f"Corrupted delta payload: expected {n_lines} suffixes, got {len(suffixes)}"
        )

    out: list[bytes] = [suffixes[0]]
    prev = suffixes[0]
    for idx in range(1, n_lines):
        line = prev[: lcp_arr[idx]] + suffixes[idx]
        out.append(line)
        prev = line
    return b"\n".join(out)


def _choose_escape_byte(data: bytes, forbidden: set[int]) -> int:
    """Choose the least frequent byte in ``data`` not in ``forbidden``."""
    counts = Counter(data)
    # Prefer high non-ASCII bytes when unused in text/code corpora.
    preferred_order = [0xFE, 0xFD, 0xFC, 0x01, 0x02, 0x00] + [
        b for b in range(255, -1, -1) if b not in (0xFE, 0xFD, 0xFC, 0x01, 0x02, 0x00)
    ]
    best_byte = 0xFE
    best_count = len(data) + 1
    for candidate in preferred_order:
        if candidate in forbidden:
            continue
        c = counts.get(candidate, 0)
        if c == 0:
            return candidate
        if c < best_count:
            best_count = c
            best_byte = candidate
    return best_byte


def _pack_dictionary(tokens: list[bytes]) -> bytes:
    """Serialize a dictionary of <= 254 tokens (each <= 65535 bytes)."""
    parts = [struct.pack("<H", len(tokens))]
    for tok in tokens:
        parts.append(struct.pack("<H", len(tok)))
        parts.append(tok)
    return b"".join(parts)


def _unpack_dictionary(payload: bytes) -> tuple[list[bytes], int]:
    """Deserialize dictionary from ``payload``; returns ``(tokens, bytes_consumed)``."""
    if len(payload) < 2:
        raise ValueError("Corrupted dictionary header")
    (count,) = struct.unpack_from("<H", payload, 0)
    offset = 2
    tokens: list[bytes] = []
    for _ in range(count):
        if offset + 2 > len(payload):
            raise ValueError("Corrupted dictionary entry length")
        (tok_len,) = struct.unpack_from("<H", payload, offset)
        offset += 2
        if offset + tok_len > len(payload):
            raise ValueError("Corrupted dictionary entry body")
        tokens.append(payload[offset : offset + tok_len])
        offset += tok_len
    return tokens, offset


def _dict_encode(data: bytes, dictionary: list[bytes]) -> tuple[bytes, int, list[bytes]]:
    """Replace learned dictionary tokens with 2-byte ``(escape, token_id)`` codes."""
    if not dictionary or not data:
        return data, 0xFE, []

    # Avoid choosing a byte that appears inside dictionary tokens or is reserved (0xFF).
    token_bytes_used: set[int] = {0xFF}
    for tok in dictionary:
        token_bytes_used.update(tok)
    escape_byte = _choose_escape_byte(data, token_bytes_used)
    esc_bytes = bytes([escape_byte])

    # Exclude any token containing escape_byte (defensive, in case all 255 bytes used).
    active_tokens = [t for t in dictionary if escape_byte not in t][:254]
    if not active_tokens:
        return data, escape_byte, []

    token_to_id = {tok: idx for idx, tok in enumerate(active_tokens)}
    # Sort longest-first so longer tokens take precedence over prefixes.
    sorted_tokens = sorted(active_tokens, key=len, reverse=True)
    pattern = re.compile(
        re.escape(esc_bytes) + b"|" + b"|".join(re.escape(t) for t in sorted_tokens)
    )

    literal_esc = esc_bytes + b"\xff"
    code_table = {tok: esc_bytes + bytes([idx]) for tok, idx in token_to_id.items()}

    def _repl(match: re.Match[bytes]) -> bytes:
        matched = match.group(0)
        if matched == esc_bytes:
            return literal_esc
        return code_table[matched]

    encoded = pattern.sub(_repl, data)
    return encoded, escape_byte, active_tokens


def _dict_decode(encoded: bytes, escape_byte: int, tokens: list[bytes]) -> bytes:
    """Exact inverse of ``_dict_encode`` using left-to-right non-overlapping scan."""
    if not tokens or not encoded:
        return encoded

    esc_bytes = bytes([escape_byte])
    pattern = re.compile(re.escape(esc_bytes) + rb"(.)", re.DOTALL)

    def _repl(match: re.Match[bytes]) -> bytes:
        code = match.group(1)[0]
        if code == 0xFF:
            return esc_bytes
        if code >= len(tokens):
            raise ValueError(f"Invalid dictionary token code {code} (dict size {len(tokens)})")
        return tokens[code]

    return pattern.sub(_repl, encoded)


def _backend_compress(payload: bytes, backend: str) -> bytes:
    if backend == "zlib":
        return zlib.compress(payload, level=9)
    if backend == "lzma":
        return lzma.compress(payload, format=lzma.FORMAT_XZ, preset=6)
    if backend == "bz2":
        return bz2.compress(payload, compresslevel=9)
    raise ValueError(f"Unknown backend: {backend!r}")


def _backend_decompress(blob: bytes, backend: str) -> bytes:
    if backend == "zlib":
        return zlib.decompress(blob)
    if backend == "lzma":
        return lzma.decompress(blob, format=lzma.FORMAT_XZ)
    if backend == "bz2":
        return bz2.decompress(blob)
    raise ValueError(f"Unknown backend: {backend!r}")


def decompress_blob(blob: bytes) -> bytes:
    """Standalone bit-exact decompressor for any ``SCR1`` compressed blob."""
    if len(blob) < _HEADER_STRUCT.size:
        raise ValueError("Corrupted stream: shorter than SCR1 header")
    magic, backend_id, flags, escape_byte = _HEADER_STRUCT.unpack_from(blob, 0)
    if magic != MAGIC:
        raise ValueError(f"Invalid magic header: {magic!r}")
    if backend_id not in _ID_TO_BACKEND:
        raise ValueError(f"Unknown backend id: {backend_id}")

    backend = _ID_TO_BACKEND[backend_id]
    inner = _backend_decompress(blob[_HEADER_STRUCT.size :], backend)

    if flags & _FLAG_TOKEN_DICT:
        tokens, consumed = _unpack_dictionary(inner)
        body = _dict_decode(inner[consumed:], escape_byte, tokens)
    else:
        body = inner

    if flags & _FLAG_LINE_DELTA:
        body = _line_delta_decode(body)

    return body


class AdaptiveCorpusCompressor:
    """Adaptive structural lossless compressor with learned domain dictionary."""

    def __init__(self, config: CompressorConfig | None = None) -> None:
        self.config = config or CompressorConfig()
        self.dictionary: list[bytes] = []

    def fit(self, dev_corpus: bytes) -> AdaptiveCorpusCompressor:
        """Learn domain token/struct-key dictionary strictly from ``dev_corpus``."""
        if self.config.dict_size == 0 or not dev_corpus:
            self.dictionary = []
            return self

        min_len = self.config.min_token_len
        counts: Counter[bytes] = Counter()
        for match in _TOKEN_REGEX.finditer(dev_corpus):
            tok = match.group(0)
            if len(tok) >= min_len:
                counts[tok] += 1

        # Rank tokens by estimated net byte savings: count * (len - 2) - (len + 2).
        scored: list[tuple[int, bytes]] = []
        for tok, freq in counts.items():
            if freq < 2:
                continue
            net_savings = freq * (len(tok) - 2) - (len(tok) + 2)
            if net_savings > 0:
                scored.append((net_savings, tok))

        scored.sort(key=lambda item: (-item[0], -len(item[1]), item[1]))
        self.dictionary = [tok for _, tok in scored[: self.config.dict_size]]
        return self

    def compress(self, data: bytes) -> bytes:
        """Compress ``data`` into a self-contained bit-exact ``SCR1`` stream."""
        flags = 0
        payload = data

        if self.config.use_delta:
            flags |= _FLAG_LINE_DELTA
            payload = _line_delta_encode(payload)

        escape_byte = 0xFE
        if self.config.dict_size > 0 and self.dictionary:
            encoded, escape_byte, active_tokens = _dict_encode(payload, self.dictionary)
            if active_tokens:
                flags |= _FLAG_TOKEN_DICT
                payload = _pack_dictionary(active_tokens) + encoded

        compressed_body = _backend_compress(payload, self.config.backend)
        header = _HEADER_STRUCT.pack(
            MAGIC,
            _BACKEND_TO_ID[self.config.backend],
            flags,
            escape_byte,
        )
        return header + compressed_body

    def decompress(self, blob: bytes) -> bytes:
        """Decompress an ``SCR1`` stream back to exact original bytes."""
        return decompress_blob(blob)

    def compress_and_verify(self, data: bytes) -> bytes:
        """Compress ``data`` and enforce the strict bit-exact lossless gate."""
        blob = self.compress(data)
        restored = self.decompress(blob)
        if restored != data:
            raise LosslessVerificationError(
                f"Bit-exact round-trip failed for config {self.config}: "
                f"input={len(data)}B restored={len(restored)}B"
            )
        return blob


class CompressorRsiOptimizer:
    """Self-optimizing lossless corpus compressor search with locked held-out gate.

    Searches over ``(dict_size, min_token_len, use_delta, backend)`` configurations:
    - Trains each candidate dictionary strictly on ``dev_corpus`` (zero leakage
      from ``locked_corpus``).
    - Enforces ``assert decompress(compress(x)) == x`` on both dev and locked
      corpora for every candidate.
    - Promotes only configurations that strictly shrink BOTH dev and locked
      compressed sizes relative to the raw ``zlib(level=6)`` baseline.
    """

    DEFAULT_SEARCH_SPACE: dict[str, list[Any]] = {
        "dict_size": [0, 32, 64, 128],
        "min_token_len": [4, 6],
        "use_delta": [False, True],
        "backend": ["zlib", "bz2", "lzma"],
    }

    def __init__(
        self,
        search_space: dict[str, list[Any]] | None = None,
        baseline_zlib_level: int = 6,
    ) -> None:
        self.search_space = search_space or dict(self.DEFAULT_SEARCH_SPACE)
        self.baseline_zlib_level = baseline_zlib_level
        self.evaluations: list[CandidateEvaluation] = []
        self.best_compressor: AdaptiveCorpusCompressor | None = None

    def _enumerate_configs(self) -> list[CompressorConfig]:
        dict_sizes = self.search_space.get("dict_size", [0, 32, 64, 128])
        min_token_lens = self.search_space.get("min_token_len", [4, 6])
        use_deltas = self.search_space.get("use_delta", [False, True])
        backends = self.search_space.get("backend", ["zlib", "bz2", "lzma"])

        configs: list[CompressorConfig] = []
        seen: set[tuple[int, int, bool, str]] = set()
        for backend in backends:
            for use_delta in use_deltas:
                for dict_size in dict_sizes:
                    lens = [min_token_lens[0]] if dict_size == 0 else min_token_lens
                    for min_len in lens:
                        key = (dict_size, min_len, use_delta, backend)
                        if key in seen:
                            continue
                        seen.add(key)
                        configs.append(
                            CompressorConfig(
                                dict_size=dict_size,
                                min_token_len=min_len,
                                use_delta=use_delta,
                                backend=backend,
                            )
                        )
        return configs

    def optimize(self, dev_corpus: bytes, locked_corpus: bytes) -> dict[str, Any]:
        """Search candidate compressor configurations and return verified metrics."""
        if not dev_corpus:
            raise ValueError("dev_corpus must be non-empty")
        if not locked_corpus:
            raise ValueError("locked_corpus must be non-empty")

        dev_baseline = zlib.compress(dev_corpus, level=self.baseline_zlib_level)
        locked_baseline = zlib.compress(locked_corpus, level=self.baseline_zlib_level)
        assert zlib.decompress(dev_baseline) == dev_corpus
        assert zlib.decompress(locked_baseline) == locked_corpus

        dev_baseline_bytes = len(dev_baseline)
        locked_baseline_bytes = len(locked_baseline)

        self.evaluations = []
        self.best_compressor = None

        best_eval: CandidateEvaluation | None = None
        best_comp: AdaptiveCorpusCompressor | None = None
        all_bit_exact = True

        for cfg in self._enumerate_configs():
            comp = AdaptiveCorpusCompressor(cfg)
            # Strictly fit ONLY on dev_corpus — never leak locked_corpus bytes!
            comp.fit(dev_corpus)

            # Strict bit-exact lossless verification gate on BOTH dev and locked.
            dev_blob = comp.compress_and_verify(dev_corpus)
            locked_blob = comp.compress_and_verify(locked_corpus)

            assert comp.decompress(dev_blob) == dev_corpus
            assert comp.decompress(locked_blob) == locked_corpus

            dev_bytes = len(dev_blob)
            locked_bytes = len(locked_blob)

            # Promote ONLY if strictly smaller than raw zlib(level=6) on BOTH corpora.
            promoted = (
                dev_bytes < dev_baseline_bytes and locked_bytes < locked_baseline_bytes
            )
            ev = CandidateEvaluation(
                config=cfg,
                dev_bytes=dev_bytes,
                locked_bytes=locked_bytes,
                dev_baseline_bytes=dev_baseline_bytes,
                locked_baseline_bytes=locked_baseline_bytes,
                bit_exact_verified=True,
                promoted=promoted,
            )
            self.evaluations.append(ev)

            if promoted:
                if best_eval is None or (
                    ev.dev_bytes,
                    ev.locked_bytes,
                ) < (best_eval.dev_bytes, best_eval.locked_bytes):
                    best_eval = ev
                    best_comp = comp

        if best_eval is None:
            # No candidate beat baseline on both dev and locked; report baseline.
            return {
                "baseline_bytes": dev_baseline_bytes,
                "best_bytes": dev_baseline_bytes,
                "compression_ratio": round(len(dev_corpus) / dev_baseline_bytes, 4),
                "improvement_pct": 0.0,
                "bit_exact_verified": all_bit_exact,
                "best_config": None,
                "locked_bytes": locked_baseline_bytes,
                "locked_baseline_bytes": locked_baseline_bytes,
                "locked_improvement_pct": 0.0,
                "raw_dev_bytes": len(dev_corpus),
                "raw_locked_bytes": len(locked_corpus),
                "promoted": False,
                "candidates_evaluated": len(self.evaluations),
                "candidates_promoted": 0,
            }

        self.best_compressor = best_comp
        improvement_pct = (
            (dev_baseline_bytes - best_eval.dev_bytes) / dev_baseline_bytes
        ) * 100.0
        locked_improvement_pct = (
            (locked_baseline_bytes - best_eval.locked_bytes) / locked_baseline_bytes
        ) * 100.0

        return {
            "baseline_bytes": dev_baseline_bytes,
            "best_bytes": best_eval.dev_bytes,
            "compression_ratio": round(len(dev_corpus) / best_eval.dev_bytes, 4),
            "improvement_pct": round(improvement_pct, 2),
            "bit_exact_verified": all_bit_exact and best_eval.bit_exact_verified,
            "best_config": best_eval.config.to_dict(),
            "locked_bytes": best_eval.locked_bytes,
            "locked_baseline_bytes": locked_baseline_bytes,
            "locked_improvement_pct": round(locked_improvement_pct, 2),
            "raw_dev_bytes": len(dev_corpus),
            "raw_locked_bytes": len(locked_corpus),
            "promoted": True,
            "candidates_evaluated": len(self.evaluations),
            "candidates_promoted": sum(1 for e in self.evaluations if e.promoted),
        }

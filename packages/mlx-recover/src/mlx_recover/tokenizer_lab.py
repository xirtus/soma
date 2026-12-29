"""Tokenizer Lab: Soma pre-tokenization, Byte-Level BPE, compression benchmarks, and uint32 shard packing."""

from __future__ import annotations

import hashlib
import heapq
import importlib.util
import json
import os
import re
import struct
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Sequence

SOMA_CONTROL_TOKENS: list[str] = [
    "<|bos|>",
    "<|eos|>",
    "<|pad|>",
    "<|think|>",
    "<|/think|>",
    "<|organ_call|>",
    "<|organ_ret|>",
    "<|handbook_lock|>",
    "<|verify|>",
    "<|rollback|>",
]

# Lossless pre-tokenizer regex:
# 1. Leading spaces/tabs on any line (preserves full indentation runs)
# 2. Multi-space or tab runs anywhere inside a line
# 3. Line breaks
# 4. Individual ASCII digits [0-9] for exact arithmetic representation
# 5. Optional single space + Unicode letter word
# 6. Common multi-char code operators kept intact
# 7. Individual punctuation/symbols, underscore runs, or single spaces
SOMA_PRETOKENIZE_PATTERN: str = (
    r"(?m)^[ \t]+|[ \t]{2,}|\t+|\r?\n|[\r\n]|[0-9]| ?[^\W\d_]+|"
    r"(?:->|::|==|!=|<=|>=|&&|\|\||<<|>>|//|\.\.)|[^\s\w]|_+| +"
)
_PRETOKENIZE_RE = re.compile(SOMA_PRETOKENIZE_PATTERN)


def pretokenize_soma(text: str) -> list[str]:
    """Split text into pre-tokens for math, code, and natural language.

    - Splits ASCII digits ``[0-9]`` individually for arithmetic.
    - Preserves leading and multi-space/tab indentation runs for Rust/Python code.
    - Keeps words and punctuation separated cleanly and losslessly.
    """
    if not text:
        return []
    return _PRETOKENIZE_RE.findall(text)


def _bytes_to_unicode() -> dict[int, str]:
    """Return the reversible GPT-2 byte-to-unicode mapping over all 256 byte values."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


_BYTE_ENCODER: dict[int, str] = _bytes_to_unicode()
_BYTE_DECODER: dict[str, int] = {v: k for k, v in _BYTE_ENCODER.items()}


def _has_hf_tokenizers() -> bool:
    return importlib.util.find_spec("tokenizers") is not None


def _build_control_regex(control_tokens: Sequence[str]) -> re.Pattern[str] | None:
    if not control_tokens:
        return None
    ordered = sorted(set(control_tokens), key=len, reverse=True)
    return re.compile("(" + "|".join(re.escape(tok) for tok in ordered) + ")")


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".part", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def _atomic_write_text(path: Path, text: str) -> None:
    _atomic_write_bytes(path, text.encode("utf-8"))


def _validate_control_tokens(control_tokens: Any) -> list[str]:
    if not isinstance(control_tokens, (list, tuple)):
        raise ValueError("tokenizer control_tokens must be a list of non-empty strings")
    out: list[str] = []
    for token in control_tokens:
        if not isinstance(token, str) or not token.strip():
            raise ValueError("tokenizer control_tokens must be non-empty strings")
        if token not in out:
            out.append(token)
    return out


def _validate_vocab(vocab: Any, *, label: str = "tokenizer") -> dict[str, int]:
    if not isinstance(vocab, dict) or not vocab:
        raise ValueError(f"{label} vocab must be a non-empty mapping of token -> id")
    clean: dict[str, int] = {}
    seen_ids: set[int] = set()
    for token, idx in vocab.items():
        if not isinstance(token, str) or not token:
            raise ValueError(f"{label} vocab contains an invalid token key")
        if isinstance(idx, bool) or not isinstance(idx, int) or idx < 0:
            raise ValueError(f"{label} vocab id for {token!r} must be a non-negative integer")
        if idx in seen_ids:
            raise ValueError(f"{label} vocab has duplicate id {idx}")
        seen_ids.add(idx)
        clean[token] = idx
    return clean


def _validate_merges(merges: Any, *, label: str = "tokenizer") -> list[tuple[str, str]]:
    if not isinstance(merges, (list, tuple)):
        raise ValueError(f"{label} merges must be a list of token pairs")
    out: list[tuple[str, str]] = []
    for item in merges:
        if (
            not isinstance(item, (list, tuple))
            or len(item) != 2
            or not all(isinstance(part, str) and part for part in item)
        ):
            raise ValueError(f"{label} merges entries must be pairs of non-empty strings")
        out.append((item[0], item[1]))
    return out


class _PurePythonByteBpe:
    """Zero-dependency pure-Python Byte-Level BPE trainer and codec."""

    def __init__(
        self,
        vocab: dict[str, int],
        merges: list[tuple[str, str]],
        control_tokens: Sequence[str],
    ) -> None:
        self.vocab: dict[str, int] = _validate_vocab(vocab, label="python_bpe")
        self.id_to_token_map: dict[int, str] = {idx: tok for tok, idx in self.vocab.items()}
        self.merges: list[tuple[str, str]] = _validate_merges(merges, label="python_bpe")
        self.bpe_ranks: dict[tuple[str, str], int] = {pair: i for i, pair in enumerate(self.merges)}
        self.control_tokens: list[str] = _validate_control_tokens(control_tokens)
        self._control_set: set[str] = set(self.control_tokens)
        self._control_re = _build_control_regex(self.control_tokens)
        self._bpe_cache: dict[str, tuple[str, ...]] = {}

    @classmethod
    def train(
        cls,
        texts: Iterable[str],
        vocab_size: int = 512,
        control_tokens: Sequence[str] = SOMA_CONTROL_TOKENS,
    ) -> _PurePythonByteBpe:
        ctrl_list = _validate_control_tokens(control_tokens)
        ctrl_re = _build_control_regex(ctrl_list)

        vocab: dict[str, int] = {}
        for tok in ctrl_list:
            vocab[tok] = len(vocab)
        for byte_val in range(256):
            ch = _BYTE_ENCODER[byte_val]
            if ch not in vocab:
                vocab[ch] = len(vocab)

        word_freqs: Counter[tuple[str, ...]] = Counter()
        for text in texts:
            if not text:
                continue
            segments = ctrl_re.split(text) if ctrl_re is not None else [text]
            ctrl_set = set(ctrl_list)
            for seg in segments:
                if not seg or seg in ctrl_set:
                    continue
                for pretoken in pretokenize_soma(seg):
                    mapped = tuple(_BYTE_ENCODER[b] for b in pretoken.encode("utf-8"))
                    if mapped:
                        word_freqs[mapped] += 1

        # Represent words in indexed arrays for fast incremental BPE merge updates.
        words: list[list[str]] = [list(w) for w in word_freqs.keys()]
        freqs: list[int] = list(word_freqs.values())
        pair_counts: Counter[tuple[str, str]] = Counter()
        pair_to_words: dict[tuple[str, str], set[int]] = {}

        for wi, word in enumerate(words):
            freq = freqs[wi]
            for a, b in zip(word, word[1:]):
                pair = (a, b)
                pair_counts[pair] += freq
                pair_to_words.setdefault(pair, set()).add(wi)

        # Max-heap via (-count, pair) for deterministic tie-breaking.
        heap: list[tuple[int, tuple[str, str]]] = [(-cnt, pair) for pair, cnt in pair_counts.items() if cnt > 0]
        heapq.heapify(heap)

        merges: list[tuple[str, str]] = []
        target_merges = max(0, vocab_size - len(vocab))

        while len(merges) < target_merges and heap:
            neg_cnt, best_pair = heapq.heappop(heap)
            current_cnt = pair_counts.get(best_pair, 0)
            if current_cnt <= 0 or -neg_cnt != current_cnt:
                continue

            a, b = best_pair
            merged = a + b
            if merged not in vocab:
                vocab[merged] = len(vocab)
            merges.append(best_pair)

            affected = list(pair_to_words.get(best_pair, ()))
            touched_pairs: set[tuple[str, str]] = set()
            for wi in affected:
                word = words[wi]
                freq = freqs[wi]
                # Remove old pair contributions for this word.
                for p in zip(word, word[1:]):
                    pair_counts[p] -= freq
                    touched_pairs.add(p)
                    if p in pair_to_words:
                        pair_to_words[p].discard(wi)

                # Apply merge left-to-right.
                new_word: list[str] = []
                i = 0
                n = len(word)
                while i < n:
                    if i + 1 < n and word[i] == a and word[i + 1] == b:
                        new_word.append(merged)
                        i += 2
                    else:
                        new_word.append(word[i])
                        i += 1
                words[wi] = new_word

                # Add new pair contributions for this word.
                for p in zip(new_word, new_word[1:]):
                    pair_counts[p] += freq
                    touched_pairs.add(p)
                    pair_to_words.setdefault(p, set()).add(wi)

            for p in touched_pairs:
                cnt = pair_counts.get(p, 0)
                if cnt > 0:
                    heapq.heappush(heap, (-cnt, p))

        return cls(vocab=vocab, merges=merges, control_tokens=ctrl_list)

    def _bpe(self, token_chars: str) -> tuple[str, ...]:
        cached = self._bpe_cache.get(token_chars)
        if cached is not None:
            return cached
        word = list(token_chars)
        if len(word) <= 1:
            res = tuple(word)
            self._bpe_cache[token_chars] = res
            return res

        while True:
            best_rank = None
            best_pair = None
            for a, b in zip(word, word[1:]):
                rank = self.bpe_ranks.get((a, b))
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank = rank
                    best_pair = (a, b)
            if best_pair is None:
                break
            a, b = best_pair
            merged = a + b
            new_word: list[str] = []
            i = 0
            n = len(word)
            while i < n:
                if i + 1 < n and word[i] == a and word[i + 1] == b:
                    new_word.append(merged)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = new_word
            if len(word) == 1:
                break

        res = tuple(word)
        if len(self._bpe_cache) < 50_000:
            self._bpe_cache[token_chars] = res
        return res

    def encode(self, text: str) -> list[int]:
        if not text:
            return []
        ids: list[int] = []
        segments = self._control_re.split(text) if self._control_re is not None else [text]
        for seg in segments:
            if not seg:
                continue
            if seg in self._control_set:
                ids.append(self.vocab[seg])
                continue
            for pretoken in pretokenize_soma(seg):
                mapped = "".join(_BYTE_ENCODER[b] for b in pretoken.encode("utf-8"))
                for piece in self._bpe(mapped):
                    ids.append(self.vocab[piece])
        return ids

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = False) -> str:
        parts: list[str] = []
        byte_buf: list[int] = []

        def flush_bytes() -> None:
            if byte_buf:
                parts.append(bytes(byte_buf).decode("utf-8", errors="replace"))
                byte_buf.clear()

        for tid in ids:
            tok = self.id_to_token_map.get(int(tid))
            if tok is None:
                continue
            if tok in self._control_set:
                flush_bytes()
                if not skip_special_tokens:
                    parts.append(tok)
                continue
            for ch in tok:
                byte_val = _BYTE_DECODER.get(ch)
                if byte_val is not None:
                    byte_buf.append(byte_val)
        flush_bytes()
        return "".join(parts)

    def to_payload(self) -> dict[str, Any]:
        return {
            "vocab": self.vocab,
            "merges": [[a, b] for a, b in self.merges],
        }


class SomaBpeTokenizer:
    """Byte-Level BPE tokenizer with HuggingFace `tokenizers` acceleration and pure-Python fallback."""

    def __init__(
        self,
        *,
        backend: str,
        control_tokens: Sequence[str],
        hf_tokenizer: Any = None,
        py_tokenizer: _PurePythonByteBpe | None = None,
    ) -> None:
        self.backend = backend
        self.control_tokens = list(control_tokens)
        self._hf = hf_tokenizer
        self._py = py_tokenizer

    @property
    def vocab_size(self) -> int:
        if self._hf is not None:
            return int(self._hf.get_vocab_size())
        assert self._py is not None
        return len(self._py.vocab)

    def token_to_id(self, token: str) -> int | None:
        if self._hf is not None:
            return self._hf.token_to_id(token)
        assert self._py is not None
        return self._py.vocab.get(token)

    def id_to_token(self, token_id: int) -> str | None:
        if self._hf is not None:
            return self._hf.id_to_token(int(token_id))
        assert self._py is not None
        return self._py.id_to_token_map.get(int(token_id))

    @classmethod
    def train_from_texts(
        cls,
        texts: Iterable[str],
        vocab_size: int = 512,
        control_tokens: Sequence[str] = SOMA_CONTROL_TOKENS,
        *,
        backend: str | None = None,
    ) -> SomaBpeTokenizer:
        """Train a Byte-Level BPE tokenizer from an iterable of texts."""
        if isinstance(vocab_size, bool) or not isinstance(vocab_size, int) or vocab_size < 1:
            raise ValueError(f"vocab_size must be a positive integer, got {vocab_size!r}")
        ctrl_list = _validate_control_tokens(control_tokens)
        min_vocab = 256 + len(ctrl_list)
        effective_vocab_size = max(int(vocab_size), min_vocab)

        chosen = backend or ("hf_tokenizers" if _has_hf_tokenizers() else "python_bpe")
        if chosen == "hf_tokenizers":
            if not _has_hf_tokenizers():
                raise RuntimeError("hf_tokenizers backend requested, but 'tokenizers' is not installed")
            from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

            tok = Tokenizer(models.BPE())
            tok.pre_tokenizer = pre_tokenizers.Sequence(
                [
                    pre_tokenizers.Split(Regex(SOMA_PRETOKENIZE_PATTERN), behavior="isolated"),
                    pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
                ]
            )
            tok.decoder = decoders.ByteLevel()
            trainer = trainers.BpeTrainer(
                vocab_size=effective_vocab_size,
                min_frequency=1,
                initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                special_tokens=ctrl_list,
            )
            tok.train_from_iterator(iter(texts), trainer=trainer)
            return cls(backend="hf_tokenizers", control_tokens=ctrl_list, hf_tokenizer=tok)

        if chosen == "python_bpe":
            py_tok = _PurePythonByteBpe.train(
                texts,
                vocab_size=effective_vocab_size,
                control_tokens=ctrl_list,
            )
            return cls(backend="python_bpe", control_tokens=ctrl_list, py_tokenizer=py_tok)

        raise ValueError(f"Unsupported backend {chosen!r}; expected 'hf_tokenizers' or 'python_bpe'")

    def encode(self, text: str) -> list[int]:
        """Encode text into token IDs, preserving control tokens."""
        if not text:
            return []
        if self._hf is not None:
            return list(self._hf.encode(text).ids)
        assert self._py is not None
        return self._py.encode(text)

    def decode(self, ids: Sequence[int], *, skip_special_tokens: bool = False) -> str:
        """Decode token IDs back to text."""
        if not ids:
            return ""
        if self._hf is not None:
            return self._hf.decode(list(ids), skip_special_tokens=skip_special_tokens)
        assert self._py is not None
        return self._py.decode(ids, skip_special_tokens=skip_special_tokens)

    def benchmark_compression(self, samples: dict[str, str]) -> dict[str, float]:
        """Measure characters-per-token compression ratio for each domain sample."""
        ratios: dict[str, float] = {}
        for domain, text in samples.items():
            if not text:
                ratios[domain] = 0.0
                continue
            token_count = len(self.encode(text))
            ratios[domain] = len(text) / max(1, token_count)
        return ratios

    def pack_binary_shards(
        self,
        texts: Iterable[str],
        out_dir: str | Path,
        shard_tokens: int = 1_000_000,
        *,
        append_eos: bool = False,
    ) -> dict[str, Any]:
        """Encode texts and pack them into contiguous little-endian uint32 ``.bin`` shards."""
        if shard_tokens <= 0:
            raise ValueError(f"shard_tokens must be positive, got {shard_tokens}")

        target_dir = Path(out_dir)
        target_dir.mkdir(parents=True, exist_ok=True)
        eos_id = self.token_to_id("<|eos|>") if append_eos else None
        if append_eos and eos_id is None:
            raise ValueError("append_eos requires a tokenizer with the '<|eos|>' control token")

        buffer: list[int] = []
        shards: list[dict[str, Any]] = []
        total_tokens = 0
        num_documents = 0

        def flush_shard(chunk: list[int]) -> None:
            shard_idx = len(shards)
            filename = f"shard_{shard_idx:05d}.bin"
            shard_path = target_dir / filename
            raw = struct.pack(f"<{len(chunk)}I", *chunk)
            _atomic_write_bytes(shard_path, raw)
            digest = hashlib.sha256(raw).hexdigest()
            shards.append(
                {
                    "index": shard_idx,
                    "filename": filename,
                    "path": str(shard_path),
                    "num_tokens": len(chunk),
                    "num_bytes": len(raw),
                    "sha256": digest,
                }
            )

        for text in texts:
            num_documents += 1
            ids = self.encode(text)
            if eos_id is not None:
                ids.append(eos_id)
            if not ids:
                continue
            buffer.extend(ids)
            total_tokens += len(ids)
            while len(buffer) >= shard_tokens:
                flush_shard(buffer[:shard_tokens])
                del buffer[:shard_tokens]

        if buffer:
            flush_shard(buffer)

        manifest: dict[str, Any] = {
            "format": "soma_uint32_shards_v1",
            "dtype": "uint32",
            "endianness": "little",
            "vocab_size": self.vocab_size,
            "shard_tokens": shard_tokens,
            "total_tokens": total_tokens,
            "num_documents": num_documents,
            "num_shards": len(shards),
            "shards": shards,
        }
        _atomic_write_text(target_dir / "shards_manifest.json", json.dumps(manifest, indent=2) + "\n")
        return manifest

    def save(self, path: str | Path) -> Path:
        """Persist tokenizer state atomically as a JSON file."""
        target = Path(path)
        payload: dict[str, Any] = {
            "format": "soma_bpe_v1",
            "backend": self.backend,
            "vocab_size": self.vocab_size,
            "control_tokens": self.control_tokens,
        }
        if self._hf is not None:
            payload["hf_tokenizer"] = json.loads(self._hf.to_str())
        else:
            assert self._py is not None
            payload["python_bpe"] = self._py.to_payload()

        _atomic_write_text(target, json.dumps(payload, indent=2) + "\n")
        return target

    @classmethod
    def load(cls, path: str | Path) -> SomaBpeTokenizer:
        """Load a tokenizer saved by ``SomaBpeTokenizer.save``."""
        source = Path(path)
        payload = json.loads(source.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("Tokenizer payload must be a JSON object")
        if payload.get("format") != "soma_bpe_v1":
            raise ValueError(f"Unsupported tokenizer format: {payload.get('format')!r}")

        ctrl_tokens = _validate_control_tokens(
            payload.get("control_tokens", SOMA_CONTROL_TOKENS)
        )
        backend = payload.get("backend")
        if not isinstance(backend, str):
            raise ValueError("Tokenizer payload is missing a string backend")
        declared_vocab = payload.get("vocab_size")
        if declared_vocab is not None and (
            isinstance(declared_vocab, bool)
            or not isinstance(declared_vocab, int)
            or declared_vocab < 1
        ):
            raise ValueError("Tokenizer payload has an invalid vocab_size")

        if backend == "hf_tokenizers":
            hf_payload = payload.get("hf_tokenizer")
            if not isinstance(hf_payload, dict):
                raise ValueError("Tokenizer payload is missing hf_tokenizer data")
            if _has_hf_tokenizers():
                from tokenizers import Tokenizer

                hf_tok = Tokenizer.from_str(json.dumps(hf_payload))
                loaded = cls(backend="hf_tokenizers", control_tokens=ctrl_tokens, hf_tokenizer=hf_tok)
                if declared_vocab is not None and loaded.vocab_size != declared_vocab:
                    raise ValueError(
                        f"Tokenizer vocab_size {declared_vocab} does not match hf tokenizer {loaded.vocab_size}"
                    )
                if any(loaded.token_to_id(tok) is None for tok in ctrl_tokens):
                    raise ValueError("Tokenizer is missing declared control tokens")
                return loaded
            # Portable fallback when loading an HF artifact in a zero-dep environment.
            model = hf_payload.get("model")
            if not isinstance(model, dict):
                raise ValueError("hf_tokenizer payload is missing model data")
            raw_merges = model.get("merges", [])
            if not isinstance(raw_merges, list):
                raise ValueError("hf_tokenizer model.merges must be a list")
            merges = []
            for m in raw_merges:
                if isinstance(m, str):
                    parts = m.split(" ", 1)
                    if len(parts) != 2 or not all(parts):
                        raise ValueError(f"Invalid hf_tokenizer merge entry: {m!r}")
                    merges.append(tuple(parts))
                elif isinstance(m, (list, tuple)) and len(m) == 2:
                    merges.append(tuple(m))
                else:
                    raise ValueError(f"Invalid hf_tokenizer merge entry: {m!r}")
            vocab = _validate_vocab(model.get("vocab"), label="hf_tokenizer")
            if any(tok not in vocab for tok in ctrl_tokens):
                raise ValueError("Tokenizer is missing declared control tokens")
            py_tok = _PurePythonByteBpe(vocab=vocab, merges=merges, control_tokens=ctrl_tokens)
            loaded = cls(backend="python_bpe", control_tokens=ctrl_tokens, py_tokenizer=py_tok)
            if declared_vocab is not None and loaded.vocab_size != declared_vocab:
                raise ValueError(
                    f"Tokenizer vocab_size {declared_vocab} does not match payload vocab {loaded.vocab_size}"
                )
            return loaded

        if backend == "python_bpe":
            py_data = payload.get("python_bpe")
            if not isinstance(py_data, dict):
                raise ValueError("Tokenizer payload is missing python_bpe data")
            vocab = _validate_vocab(py_data.get("vocab"), label="python_bpe")
            if any(tok not in vocab for tok in ctrl_tokens):
                raise ValueError("Tokenizer is missing declared control tokens")
            py_tok = _PurePythonByteBpe(
                vocab=vocab,
                merges=py_data.get("merges", []),
                control_tokens=ctrl_tokens,
            )
            loaded = cls(backend="python_bpe", control_tokens=ctrl_tokens, py_tokenizer=py_tok)
            if declared_vocab is not None and loaded.vocab_size != declared_vocab:
                raise ValueError(
                    f"Tokenizer vocab_size {declared_vocab} does not match payload vocab {loaded.vocab_size}"
                )
            return loaded

        raise ValueError(f"Cannot load tokenizer payload for backend {backend!r}")

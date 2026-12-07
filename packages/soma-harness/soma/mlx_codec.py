# SPDX-License-Identifier: GPL-3.0-or-later
"""Live MLX Logit-Processor & EGM Co-Decoder.

Enforces ``.handbook`` invariants and Energy-Guided Memory (EGM) constraints
**live inside** ``mlx_lm.generate(..., logits_processors=[processor])``:

- :class:`HandbookEgmLogitProcessor`: Real ``mlx_lm`` logit processor
  (``__call__(tokens: mx.array, logits: mx.array) -> mx.array``) supporting:
    1. Hard invariant barrier (``forbidden_token_ids``): clamps forbidden token
       logits to ``-inf`` ($E_{\\text{hard}} = \\infty$) so forbidden tokens
       have literally ``0.0`` probability under ``softmax``.
    2. Soft ``.craft`` / ``.handbook`` energy bias (``boosted_token_ids``):
       adds positive logit bonuses to verified fact tokens (exact offsets,
       register names, sizes, constants).
    3. Dynamic holographic settling (``holographic_bias_fn``): optional
       callable querying :class:`egm.holographic_scale.HierarchicalHolographicEGM`
       mid-generation to boost settled target tokens on the fly.
    4. Live telemetry: ``steps_processed``, ``hard_clamps_applied``, and
       ``soft_boosts_applied``.
- :func:`make_holographic_bias_fn`: Convenience adapter wiring a
  :class:`HierarchicalHolographicEGM` into ``holographic_bias_fn``.
- :func:`generate_co_decoded`: High-level entry point that resolves
  ``forbidden_terms`` and ``handbook_facts`` into token IDs via
  ``tokenizer.encode(...)``, builds :class:`HandbookEgmLogitProcessor`, runs
  real ``mlx_lm.generate(...)``, and returns ``{text, telemetry,
  forbidden_violations}``.
"""
from __future__ import annotations

import math
from typing import Any, Callable, Mapping, Sequence

import mlx.core as mx


def _encode_no_special(tokenizer: Any, text: str) -> list[int]:
    """Encode ``text`` to token IDs without special BOS/EOS tokens when supported."""
    if not text:
        return []
    try:
        ids = tokenizer.encode(text, add_special_tokens=False)
    except TypeError:
        ids = tokenizer.encode(text)
    return [int(tid) for tid in ids]


def _get_tokenizer_vocab(tokenizer: Any) -> dict[str, int] | None:
    """Return ``{piece: token_id}`` vocab mapping if exposed by ``tokenizer``."""
    for obj in (tokenizer, getattr(tokenizer, "_tokenizer", None)):
        if obj is None:
            continue
        get_vocab = getattr(obj, "get_vocab", None)
        if callable(get_vocab):
            try:
                vocab = get_vocab()
                if isinstance(vocab, dict):
                    return vocab
            except Exception:
                pass
    return None


def _normalize_bpe_piece(piece: str) -> str:
    """Normalize common GPT-2/Qwen BPE & SentencePiece whitespace markers."""
    return piece.replace("Ġ", " ").replace("▁", " ").replace("Ċ", "\n")


def resolve_forbidden_token_ids(
    tokenizer: Any,
    forbidden_terms: Sequence[str],
) -> set[int]:
    """Resolve string ``forbidden_terms`` into token IDs to hard-clamp.

    For each term (and its leading-space BPE variant ``" " + term``):
    - Single-token encodings forbid that exact token ID.
    - Multi-token encodings forbid the leading non-whitespace token ID so the
      disallowed sequence cannot begin.
    - When the tokenizer exposes ``get_vocab()``, any single token whose
      decoded piece contains a forbidden term is also included.
    """
    terms = [t for t in forbidden_terms if t]
    forbidden_ids: set[int] = set()
    for raw_term in terms:
        variants = [raw_term]
        if not raw_term[0].isspace():
            variants.append(" " + raw_term)
        for variant in variants:
            ids = _encode_no_special(tokenizer, variant)
            if not ids:
                continue
            if len(ids) == 1:
                forbidden_ids.add(ids[0])
            else:
                chosen = ids[0]
                decode_fn = getattr(tokenizer, "decode", None)
                if callable(decode_fn):
                    for tid in ids:
                        try:
                            piece = decode_fn([tid])
                        except Exception:
                            piece = ""
                        if isinstance(piece, str) and piece.strip():
                            chosen = tid
                            break
                forbidden_ids.add(chosen)

    if terms:
        vocab = _get_tokenizer_vocab(tokenizer)
        if vocab:
            for piece, tid in vocab.items():
                norm = _normalize_bpe_piece(piece)
                if any(term in norm for term in terms):
                    forbidden_ids.add(int(tid))

    return forbidden_ids


def resolve_handbook_fact_boosts(
    tokenizer: Any,
    handbook_facts: Mapping[str, str] | None,
    *,
    boost: float = 3.0,
    exclude_ids: set[int] | None = None,
) -> dict[int, float]:
    """Resolve verified ``handbook_facts`` values into soft logit-boost IDs."""
    if not handbook_facts:
        return {}
    excluded = exclude_ids or set()
    boost_val = float(boost)
    boosted: dict[int, float] = {}
    for value in handbook_facts.values():
        if not value:
            continue
        variants = [str(value)]
        if not variants[0][0].isspace():
            variants.append(" " + variants[0])
        for variant in variants:
            for tid in _encode_no_special(tokenizer, variant):
                if tid in excluded:
                    continue
                prev = boosted.get(tid)
                if prev is None or boost_val > prev:
                    boosted[tid] = boost_val
    return boosted


def make_holographic_bias_fn(
    egm: Any,
    tokenizer: Any,
    queries: Sequence[tuple[str, str]],
    *,
    boost: float = 4.0,
    steps: int = 6,
    beta: float = 16.0,
    min_confidence: float = 0.0,
) -> Callable[[mx.array], dict[int, float]]:
    """Build a ``holographic_bias_fn`` querying ``HierarchicalHolographicEGM``.

    Settles ``queries`` against ``egm.query_batch_settled(...)`` and maps the
    settled target symbols to token-ID boosts for live co-decoding.
    """
    query_list = list(queries)
    boost_val = float(boost)
    min_conf = float(min_confidence)

    def _bias_fn(tokens: mx.array) -> dict[int, float]:
        if not query_list:
            return {}
        results = egm.query_batch_settled(
            query_list,
            steps=steps,
            beta=beta,
        )
        dynamic_boosts: dict[int, float] = {}
        for symbol, confidence, _energy in results:
            if not symbol or float(confidence) < min_conf:
                continue
            for variant in (str(symbol), " " + str(symbol)):
                for tid in _encode_no_special(tokenizer, variant):
                    prev = dynamic_boosts.get(tid)
                    if prev is None or boost_val > prev:
                        dynamic_boosts[tid] = boost_val
        return dynamic_boosts

    return _bias_fn


class HandbookEgmLogitProcessor:
    """Live ``mlx_lm`` logit processor enforcing ``.handbook`` + EGM energy terms.

    Compatible with ``mlx_lm.generate(..., logits_processors=[processor])``.
    Applies soft ``.craft``/``.handbook`` and dynamic holographic EGM boosts
    first, then enforces the hard ``forbidden_token_ids`` barrier
    ($E_{\\text{hard}} = \\infty$, clamped to ``-inf``) so forbidden tokens
    strictly receive ``0.0`` probability under ``softmax``.
    """

    def __init__(
        self,
        *,
        forbidden_token_ids: set[int] | Sequence[int] | None = None,
        boosted_token_ids: Mapping[int, float] | None = None,
        holographic_bias_fn: Callable[[mx.array], Mapping[int, float] | None] | None = None,
        hard_clamp_value: float = -math.inf,
        forbidden_terms: Sequence[str] = (),
        tokenizer: Any = None,
    ) -> None:
        self.forbidden_token_ids: set[int] = {
            int(tid) for tid in (forbidden_token_ids or ()) if int(tid) >= 0
        }
        self.boosted_token_ids: dict[int, float] = {
            int(tid): float(val)
            for tid, val in (boosted_token_ids or {}).items()
            if int(tid) >= 0 and math.isfinite(float(val))
        }
        self.holographic_bias_fn = holographic_bias_fn
        self.hard_clamp_value: float = float(hard_clamp_value)
        self.forbidden_terms: tuple[str, ...] = tuple(t for t in forbidden_terms if t)
        self._tokenizer = tokenizer
        self._vocab_by_first_char: dict[str, list[tuple[str, int]]] | None = None
        self._max_term_len: int = max((len(t) for t in self.forbidden_terms), default=0)

        # Live telemetry counters
        self.steps_processed: int = 0
        self.hard_clamps_applied: int = 0
        self.soft_boosts_applied: int = 0

        # Cached vocab-indexed MLX tensors keyed by vocab_size
        self._cached_vocab_size: int | None = None
        self._forbidden_mask: mx.array | None = None
        self._valid_forbidden_count: int = 0
        self._boost_indices: mx.array | None = None
        self._boost_values: mx.array | None = None
        self._valid_boost_count: int = 0

    def _dynamic_prefix_forbidden_ids(
        self,
        tokens: mx.array,
        vocab_size: int,
    ) -> list[int]:
        """Clamp any next token that would complete a multi-token forbidden term."""
        if not self.forbidden_terms or self._tokenizer is None:
            return []
        if tokens is None or tokens.size == 0:
            return []
        decode_fn = getattr(self._tokenizer, "decode", None)
        if not callable(decode_fn):
            return []

        flat_toks = tokens.reshape(-1)
        tail_n = min(int(flat_toks.shape[0]), max(8, self._max_term_len))
        tail_ids = [int(x) for x in flat_toks[-tail_n:].tolist()]
        try:
            recent = decode_fn(tail_ids)
        except Exception:
            return []
        if not recent:
            return []

        remainders: list[str] = []
        for term in self.forbidden_terms:
            max_prefix = min(len(term) - 1, len(recent))
            for k in range(max_prefix, 0, -1):
                if recent.endswith(term[:k]):
                    remainders.append(term[k:])
        if not remainders:
            return []

        if self._vocab_by_first_char is None:
            vocab = _get_tokenizer_vocab(self._tokenizer)
            index: dict[str, list[tuple[str, int]]] = {}
            if vocab:
                for piece, tid in vocab.items():
                    tid_i = int(tid)
                    if not (0 <= tid_i < vocab_size):
                        continue
                    norm = _normalize_bpe_piece(piece)
                    if norm:
                        index.setdefault(norm[0], []).append((norm, tid_i))
            self._vocab_by_first_char = index

        clamped: set[int] = set()
        for rem in remainders:
            for piece_norm, tid in self._vocab_by_first_char.get(rem[0], ()):
                if piece_norm.startswith(rem) or rem.startswith(piece_norm):
                    # If piece_norm completes `rem` (piece_norm.startswith(rem)),
                    # it would immediately emit the forbidden term.
                    if piece_norm.startswith(rem):
                        clamped.add(tid)
        return sorted(clamped)

    def _ensure_vocab_cache(self, vocab_size: int) -> None:
        if self._cached_vocab_size == vocab_size:
            return
        self._cached_vocab_size = vocab_size

        valid_forbidden = sorted(
            tid for tid in self.forbidden_token_ids if 0 <= tid < vocab_size
        )
        self._valid_forbidden_count = len(valid_forbidden)
        if valid_forbidden:
            mask = mx.zeros((vocab_size,), dtype=mx.bool_)
            idx = mx.array(valid_forbidden, dtype=mx.int32)
            self._forbidden_mask = mask.at[idx].add(True)
        else:
            self._forbidden_mask = None

        valid_boosts = [
            (tid, bonus)
            for tid, bonus in sorted(self.boosted_token_ids.items())
            if 0 <= tid < vocab_size
        ]
        self._valid_boost_count = len(valid_boosts)
        if valid_boosts:
            self._boost_indices = mx.array(
                [tid for tid, _ in valid_boosts], dtype=mx.int32
            )
            self._boost_values = mx.array(
                [bonus for _, bonus in valid_boosts], dtype=mx.float32
            )
        else:
            self._boost_indices = None
            self._boost_values = None

    @staticmethod
    def _add_at_last_axis(
        logits: mx.array,
        indices: mx.array,
        values: mx.array,
    ) -> mx.array:
        vals = values.astype(logits.dtype)
        if logits.ndim == 1:
            return logits.at[indices].add(vals)
        if logits.ndim == 2:
            return logits.at[:, indices].add(vals)
        flat = logits.reshape(-1, logits.shape[-1])
        flat = flat.at[:, indices].add(vals)
        return flat.reshape(logits.shape)

    def __call__(self, tokens: mx.array, logits: mx.array) -> mx.array:
        """Apply soft handbook/EGM boosts and hard forbidden-token clamps."""
        vocab_size = int(logits.shape[-1])
        self._ensure_vocab_cache(vocab_size)
        self.steps_processed += 1

        out = logits

        # 1. Static soft .handbook / .craft boosts
        if self._boost_indices is not None and self._boost_values is not None:
            out = self._add_at_last_axis(out, self._boost_indices, self._boost_values)
            self.soft_boosts_applied += self._valid_boost_count

        # 2. Dynamic holographic EGM boosts mid-generation
        if self.holographic_bias_fn is not None:
            dyn_bias = self.holographic_bias_fn(tokens)
            if dyn_bias:
                valid_dyn = [
                    (int(tid), float(val))
                    for tid, val in dyn_bias.items()
                    if 0 <= int(tid) < vocab_size and math.isfinite(float(val))
                ]
                if valid_dyn:
                    dyn_idx = mx.array([tid for tid, _ in valid_dyn], dtype=mx.int32)
                    dyn_val = mx.array(
                        [val for _, val in valid_dyn], dtype=mx.float32
                    )
                    out = self._add_at_last_axis(out, dyn_idx, dyn_val)
                    self.soft_boosts_applied += len(valid_dyn)

        # 3. Hard invariant barrier (E_hard = +inf -> logit = -inf => prob = 0.0)
        # Applied last so hard invariants strictly override any soft boost.
        if self._forbidden_mask is not None:
            clamp_val = mx.array(self.hard_clamp_value, dtype=out.dtype)
            out = mx.where(self._forbidden_mask, clamp_val, out)
            self.hard_clamps_applied += self._valid_forbidden_count

        # 4. Dynamic multi-token prefix-completion guard (blocks BPE subword evasion)
        dyn_forbidden = self._dynamic_prefix_forbidden_ids(tokens, vocab_size)
        if dyn_forbidden:
            dyn_mask = mx.zeros((vocab_size,), dtype=mx.bool_)
            dyn_mask = dyn_mask.at[mx.array(dyn_forbidden, dtype=mx.int32)].add(True)
            clamp_val = mx.array(self.hard_clamp_value, dtype=out.dtype)
            out = mx.where(dyn_mask, clamp_val, out)
            self.hard_clamps_applied += len(dyn_forbidden)

        return out

    def telemetry(self) -> dict[str, int]:
        """Return live telemetry snapshot for this processor."""
        return {
            "steps_processed": self.steps_processed,
            "hard_clamps_applied": self.hard_clamps_applied,
            "soft_boosts_applied": self.soft_boosts_applied,
            "forbidden_token_count": len(self.forbidden_token_ids),
            "boosted_token_count": len(self.boosted_token_ids),
        }


def generate_co_decoded(
    model: Any,
    tokenizer: Any,
    prompt: str,
    *,
    forbidden_terms: Sequence[str] = (),
    handbook_facts: dict[str, str] | None = None,
    max_tokens: int = 32,
    fact_boost: float = 3.0,
    holographic_bias_fn: Callable[[mx.array], Mapping[int, float] | None] | None = None,
    verbose: bool = False,
    **generate_kwargs: Any,
) -> dict[str, Any]:
    """Generate text with live ``.handbook`` + EGM logit co-decoding in ``mlx_lm``.

    Resolves ``forbidden_terms`` and ``handbook_facts`` into token IDs via
    ``tokenizer.encode(...)``, constructs a :class:`HandbookEgmLogitProcessor`,
    invokes ``mlx_lm.generate(..., logits_processors=[proc])``, and returns::

        {
            "text": str,
            "telemetry": dict[str, int],
            "forbidden_violations": int,
        }
    """
    import mlx_lm

    forbidden_ids = resolve_forbidden_token_ids(tokenizer, forbidden_terms)
    boosted_ids = resolve_handbook_fact_boosts(
        tokenizer,
        handbook_facts,
        boost=fact_boost,
        exclude_ids=forbidden_ids,
    )

    proc = HandbookEgmLogitProcessor(
        forbidden_token_ids=forbidden_ids,
        boosted_token_ids=boosted_ids,
        holographic_bias_fn=holographic_bias_fn,
        forbidden_terms=forbidden_terms,
        tokenizer=tokenizer,
    )

    extra_processors = list(generate_kwargs.pop("logits_processors", None) or ())
    logits_processors = [proc, *extra_processors]

    text = mlx_lm.generate(
        model,
        tokenizer,
        prompt=prompt,
        max_tokens=max_tokens,
        verbose=verbose,
        logits_processors=logits_processors,
        **generate_kwargs,
    )

    forbidden_violations = sum(
        text.count(term) for term in forbidden_terms if term
    )

    return {
        "text": text,
        "telemetry": proc.telemetry(),
        "forbidden_violations": int(forbidden_violations),
    }


__all__ = [
    "HandbookEgmLogitProcessor",
    "generate_co_decoded",
    "make_holographic_bias_fn",
    "resolve_forbidden_token_ids",
    "resolve_handbook_fact_boosts",
]

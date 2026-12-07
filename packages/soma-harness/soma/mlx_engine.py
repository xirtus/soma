# SPDX-License-Identifier: GPL-3.0-or-later
"""Live MLX Virtual-Memory Craft Pager & Spine Engine.

Provides two Apple Silicon MLX-native runtime components for Soma's living-mind
architecture:
- :class:`CraftPager`: Virtual-memory LRU pager for Tier 2 ``.craft`` cartridges
  mounted on SSD and paged into unified RAM under a strict byte/count budget
  (``hot_bytes <= max_hot_bytes``).
- :class:`LivingMlxEngine`: Unified Spine runtime wrapping ``mlx_lm.load`` (or
  an injectable backend for deterministic testing) with :class:`CraftPager`,
  :class:`MlxWorldModelCritic`, and :class:`MlxFastWeightCortex` residual-stream
  modulation.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import inspect
import math
from pathlib import Path
import re
from typing import Any, Callable
import zlib

import mlx.core as mx
import numpy as np

from .critic import CriticPrediction
from .mlx_neural import MlxFastWeightCortex, MlxWorldModelCritic, _to_mx_f32

_TOKEN_RE = re.compile(r"[A-Za-z0-9_#+.:-]+")


@dataclass
class _SsdCraftEntry:
    craft_id: str
    size_bytes: int
    loader_fn: Callable[[], Any] | None


@dataclass
class _HotCraftEntry:
    craft_id: str
    size_bytes: int
    payload: Any


class CraftPager:
    """Virtual-memory LRU pager for Tier 2 ``.craft`` cartridges.

    Tracks crafts mounted on SSD versus hot-resident crafts in unified RAM and
    strictly enforces ``hot_bytes <= max_hot_bytes`` (and optional
    ``max_hot_crafts``) by evicting least-recently-used crafts before paging in
    new ones.
    """

    def __init__(
        self,
        *,
        max_hot_bytes: int = 512 * 1024 * 1024,
        max_hot_crafts: int | None = None,
    ) -> None:
        if max_hot_bytes < 0:
            raise ValueError(f"max_hot_bytes must be >= 0, got {max_hot_bytes}")
        if max_hot_crafts is not None and max_hot_crafts < 0:
            raise ValueError(f"max_hot_crafts must be >= 0, got {max_hot_crafts}")

        self.max_hot_bytes: int = int(max_hot_bytes)
        self.max_hot_crafts: int | None = (
            int(max_hot_crafts) if max_hot_crafts is not None else None
        )

        # SSD-mounted catalog: craft_id -> _SsdCraftEntry
        self._ssd: dict[str, _SsdCraftEntry] = {}
        # Hot-resident in unified RAM in LRU -> MRU order
        self._hot: OrderedDict[str, _HotCraftEntry] = OrderedDict()
        self._hot_bytes: int = 0

        # Telemetry counters
        self._page_ins: int = 0
        self._evictions: int = 0
        self._hits: int = 0
        self._misses: int = 0

    def register_cold(
        self,
        craft_id: str,
        size_bytes: int,
        loader_fn: Callable[[], Any] | None = None,
    ) -> None:
        """Register an SSD-resident craft without paging it into unified RAM."""
        if not craft_id:
            raise ValueError("craft_id must be a non-empty string")
        if size_bytes < 0:
            raise ValueError(f"size_bytes must be >= 0, got {size_bytes}")
        self._ssd[craft_id] = _SsdCraftEntry(
            craft_id=craft_id,
            size_bytes=int(size_bytes),
            loader_fn=loader_fn,
        )

    def mount(
        self,
        craft_id: str,
        size_bytes: int | None = None,
        loader_fn: Callable[[], Any] | None = None,
    ) -> Any:
        """Mount/access ``craft_id``, paging it into unified RAM on a cold miss.

        If ``craft_id`` is already hot in unified RAM (and its byte size has not
        changed), this is a cache hit: the craft is promoted to MRU and its
        hot payload is returned without invoking ``loader_fn``.

        Otherwise, LRU crafts are evicted as needed so that
        ``hot_bytes <= max_hot_bytes`` (and ``hot_count <= max_hot_crafts``)
        holds strictly before paging in the requested craft.
        """
        if not craft_id:
            raise ValueError("craft_id must be a non-empty string")

        # Fast path: cache hit when already hot in unified RAM
        if craft_id in self._hot:
            hot_entry = self._hot[craft_id]
            if size_bytes is None or int(size_bytes) == hot_entry.size_bytes:
                if loader_fn is not None and craft_id in self._ssd:
                    self._ssd[craft_id].loader_fn = loader_fn
                self._hot.move_to_end(craft_id)
                self._hits += 1
                return hot_entry.payload
            # Size changed for an existing hot craft: evict old copy first
            self.evict(craft_id)

        # Resolve SSD metadata
        ssd_entry = self._ssd.get(craft_id)
        resolved_size = (
            int(size_bytes)
            if size_bytes is not None
            else (ssd_entry.size_bytes if ssd_entry is not None else None)
        )
        if resolved_size is None:
            raise KeyError(f"craft {craft_id!r} is not mounted on SSD and size_bytes was not provided")
        if resolved_size < 0:
            raise ValueError(f"size_bytes must be >= 0, got {resolved_size}")

        resolved_loader = (
            loader_fn
            if loader_fn is not None
            else (ssd_entry.loader_fn if ssd_entry is not None else None)
        )

        # Record in SSD catalog (even if oversized, SSD knows it exists)
        self._ssd[craft_id] = _SsdCraftEntry(
            craft_id=craft_id,
            size_bytes=resolved_size,
            loader_fn=resolved_loader,
        )

        # Strict budget feasibility check BEFORE evicting any currently hot crafts
        if resolved_size > self.max_hot_bytes:
            raise MemoryError(
                f"craft {craft_id!r} requires {resolved_size} bytes, "
                f"exceeding max_hot_bytes={self.max_hot_bytes}"
            )
        if self.max_hot_crafts is not None and self.max_hot_crafts == 0:
            raise MemoryError(
                f"craft {craft_id!r} cannot be paged in when max_hot_crafts=0"
            )

        # Enforce RAM budget strictly via LRU eviction before paging in
        while self._hot and (
            (self._hot_bytes + resolved_size > self.max_hot_bytes)
            or (self.max_hot_crafts is not None and len(self._hot) >= self.max_hot_crafts)
        ):
            self.evict_lru()

        # Page in from SSD into unified RAM
        payload = resolved_loader() if resolved_loader is not None else {"craft_id": craft_id}
        self._hot[craft_id] = _HotCraftEntry(
            craft_id=craft_id,
            size_bytes=resolved_size,
            payload=payload,
        )
        self._hot_bytes += resolved_size
        self._page_ins += 1
        self._misses += 1
        return payload

    def page_in(self, craft_id: str) -> Any:
        """Page in an already-registered SSD craft by ``craft_id``."""
        return self.mount(craft_id)

    def evict_lru(self) -> str | None:
        """Evict the least-recently-used hot craft from unified RAM."""
        if not self._hot:
            return None
        craft_id, entry = self._hot.popitem(last=False)
        self._hot_bytes = max(0, self._hot_bytes - entry.size_bytes)
        self._evictions += 1
        return craft_id

    def evict(self, craft_id: str) -> bool:
        """Evict a specific craft from unified RAM if hot."""
        entry = self._hot.pop(craft_id, None)
        if entry is None:
            return False
        self._hot_bytes = max(0, self._hot_bytes - entry.size_bytes)
        self._evictions += 1
        return True

    def is_hot(self, craft_id: str) -> bool:
        """Return True iff ``craft_id`` is currently resident in unified RAM."""
        return craft_id in self._hot

    def is_mounted(self, craft_id: str) -> bool:
        """Return True iff ``craft_id`` is registered on SSD."""
        return craft_id in self._ssd

    def hot_crafts(self) -> list[str]:
        """Return hot craft IDs ordered from least-recently-used to most-recently-used."""
        return list(self._hot.keys())

    def stats(self) -> dict[str, int | float]:
        """Return virtual-memory paging telemetry."""
        total = self._hits + self._misses
        hit_rate = float(self._hits / total) if total > 0 else 0.0
        return {
            "hot_count": len(self._hot),
            "hot_bytes": self._hot_bytes,
            "page_ins": self._page_ins,
            "evictions": self._evictions,
            "hit_rate": hit_rate,
            "hits": self._hits,
            "misses": self._misses,
            "max_hot_bytes": self.max_hot_bytes,
            "ssd_count": len(self._ssd),
        }


def _project_vector_mlx(vec: mx.array, target_dim: int, seed: int = 17) -> mx.array:
    """Deterministically project a 1D MLX float32 vector to ``target_dim``."""
    v = _to_mx_f32(vec).reshape(-1)
    d_in = int(v.shape[0])
    if d_in == target_dim:
        return v
    rng = np.random.default_rng(seed + d_in * 1009 + target_dim * 37)
    mat = rng.normal(0.0, 1.0 / math.sqrt(max(d_in, 1)), size=(d_in, target_dim)).astype(np.float32)
    proj = mx.array(mat, dtype=mx.float32)
    return v @ proj


def _text_to_mlx_hidden(text: str, dim: int) -> mx.array:
    """Encode arbitrary text into a normalized MLX float32 hidden state of shape ``(dim,)``."""
    if dim <= 0:
        raise ValueError(f"dim must be positive, got {dim}")
    acc = np.zeros(dim, dtype=np.float32)
    tokens = _TOKEN_RE.findall(text.lower())
    for pos, tok in enumerate(tokens[:512]):
        h1 = zlib.crc32(f"tok:{tok}".encode("utf-8"))
        sign1 = 1.0 if ((h1 >> 16) & 1) == 0 else -1.0
        acc[h1 % dim] += sign1

        h2 = zlib.crc32(f"pos:{pos % 32}:{tok}".encode("utf-8"))
        sign2 = 1.0 if ((h2 >> 16) & 1) == 0 else -1.0
        acc[h2 % dim] += 0.5 * sign2

        # Character 3-grams for morphological/numeric sensitivity
        if len(tok) >= 3:
            for i in range(min(len(tok) - 2, 16)):
                tri = tok[i : i + 3]
                h3 = zlib.crc32(f"tri:{tri}".encode("utf-8"))
                sign3 = 1.0 if ((h3 >> 16) & 1) == 0 else -1.0
                acc[h3 % dim] += 0.25 * sign3

    # Fold sequence length and checksum signal so even empty/punctuation text is non-degenerate
    acc[0] += float(math.log1p(len(text))) * 0.1
    if dim > 1:
        acc[1] += float(math.log1p(len(tokens))) * 0.1

    h = mx.array(acc, dtype=mx.float32)
    norm = mx.sqrt(mx.sum(h * h))
    h = mx.where(norm > 1e-6, h / mx.maximum(norm, mx.array(1e-6, dtype=mx.float32)), h)
    mx.eval(h)
    return h


class LivingMlxEngine:
    """Live MLX Spine engine with virtual-memory craft paging and online plasticity.

    Integrates:
      - ``mlx_lm.load`` / ``mlx_lm.generate`` (or an injectable backend for tests)
      - :class:`CraftPager` for Tier 2 ``.craft`` cartridge hot-swapping
      - :class:`MlxFastWeightCortex` for Titans-style residual-stream modulation
      - :class:`MlxWorldModelCritic` for hidden-state outcome scoring
    """

    def __init__(
        self,
        *,
        model_path: str | Path | None = None,
        backend: Any | None = None,
        pager: CraftPager | None = None,
        critic: MlxWorldModelCritic | None = None,
        cortex: MlxFastWeightCortex | None = None,
        hidden_dim: int = 64,
        residual_scale: float = 0.1,
        max_hot_bytes: int = 512 * 1024 * 1024,
        max_hot_crafts: int | None = None,
        lazy_load: bool = False,
    ) -> None:
        if hidden_dim <= 0:
            raise ValueError(f"hidden_dim must be positive, got {hidden_dim}")
        self.hidden_dim: int = int(hidden_dim)
        self.residual_scale: float = float(residual_scale)
        self.model_path: Path | None = Path(model_path) if model_path is not None else None
        self.backend: Any | None = backend

        self.pager: CraftPager = (
            pager
            if pager is not None
            else CraftPager(max_hot_bytes=max_hot_bytes, max_hot_crafts=max_hot_crafts)
        )
        self.cortex: MlxFastWeightCortex = (
            cortex if cortex is not None else MlxFastWeightCortex(dim=self.hidden_dim)
        )
        # Align hidden_dim with an injected cortex if provided
        self.hidden_dim = self.cortex.dim

        self.critic: MlxWorldModelCritic = (
            critic
            if critic is not None
            else MlxWorldModelCritic(
                feat_dim=max(8, self.hidden_dim),
                latent_dim=max(4, min(32, self.hidden_dim // 2)),
                hidden_dim=max(8, self.hidden_dim),
                seed=0,
            )
        )

        self._model: Any | None = None
        self._tokenizer: Any | None = None

        if self.model_path is not None and self.backend is None and not lazy_load:
            self.load_model()

    def load_model(self, model_path: str | Path | None = None) -> None:
        """Load the MLX Spine model and tokenizer via ``mlx_lm.load``."""
        target = Path(model_path) if model_path is not None else self.model_path
        if target is None:
            raise ValueError("model_path must be specified to load an MLX model")
        import mlx_lm

        loaded = mlx_lm.load(str(target))
        self._model, self._tokenizer = loaded[0], loaded[1]
        self.model_path = target

    def register_craft(
        self,
        craft_id: str,
        size_bytes: int,
        loader_fn: Callable[[], Any] | None = None,
    ) -> None:
        """Register an SSD-mounted craft with the engine's :class:`CraftPager`."""
        self.pager.register_cold(craft_id, size_bytes, loader_fn=loader_fn)

    def extract_hidden_state(self, text: str, *, dim: int = 64) -> mx.array:
        """Extract a real MLX float32 hidden representation ``mx.array`` of shape ``(dim,)``."""
        if dim <= 0:
            raise ValueError(f"dim must be positive, got {dim}")

        if self.backend is not None and hasattr(self.backend, "extract_hidden_state"):
            raw = self.backend.extract_hidden_state(text, dim=dim)
            h = _to_mx_f32(raw)
            if h.ndim > 1:
                h = mx.mean(h.reshape(-1, h.shape[-1]), axis=0)
            h = _project_vector_mlx(h, dim)
            mx.eval(h)
            return h

        if self._model is not None and self._tokenizer is not None:
            token_ids = self._tokenizer.encode(text)
            if not token_ids:
                return _text_to_mlx_hidden(text, dim)
            ids_arr = mx.array([token_ids], dtype=mx.int32)
            inner = getattr(self._model, "model", self._model)
            embed = getattr(inner, "embed_tokens", None)
            if callable(embed):
                emb = embed(ids_arr)  # (1, T, d_model)
                pooled = mx.mean(emb[0], axis=0).astype(mx.float32)
                h = _project_vector_mlx(pooled, dim)
                mx.eval(h)
                return h

        return _text_to_mlx_hidden(text, dim)

    def learn_online(
        self,
        prompt: str,
        target_text: str,
        *,
        surprise: float,
        lr: float = 0.15,
        momentum: float = 0.7,
        decay: float = 0.05,
    ) -> None:
        """Update the residual-stream fast-weight cortex from an online episode."""
        h_prompt = self.extract_hidden_state(prompt, dim=self.cortex.dim)
        h_target = self.extract_hidden_state(target_text, dim=self.cortex.dim)
        self.cortex.update_hidden(
            h_prompt,
            h_target,
            surprise=surprise,
            lr=lr,
            momentum=momentum,
            decay=decay,
        )

    def _invoke_backend_generate(
        self,
        prompt: str,
        *,
        max_tokens: int,
        temperature: float,
        hidden_state: mx.array,
        craft_id: str | None,
        craft_payload: Any,
    ) -> str:
        assert self.backend is not None
        fn = self.backend.generate if hasattr(self.backend, "generate") else self.backend
        sig = inspect.signature(fn)
        params = sig.parameters
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())

        kwargs: dict[str, Any] = {}
        optional_args = {
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
            "hidden_state": hidden_state,
            "craft_id": craft_id,
            "craft_payload": craft_payload,
        }
        for key, val in optional_args.items():
            if has_var_kw or key in params:
                kwargs[key] = val
        return str(fn(prompt, **kwargs))

    def generate_with_plasticity(
        self,
        prompt: str,
        *,
        craft_id: str | None = None,
        max_tokens: int = 64,
        temperature: float = 0.0,
    ) -> dict[str, Any]:
        """Generate a response with Tier 2 craft paging, fast-weight modulation, and critic scoring.

        Steps:
          1. If ``craft_id`` is given, page it into unified RAM via :class:`CraftPager`.
          2. Extract the prompt's MLX float32 hidden state ``h_prompt``.
          3. Apply optional craft residual delta + :meth:`MlxFastWeightCortex.inject_residual`.
          4. Generate text via the injected backend, loaded ``mlx_lm`` Spine, or deterministic fallback.
          5. Score ``(h_mod, h_resp)`` with :class:`MlxWorldModelCritic`.
        """
        craft_paged_in = False
        craft_payload: Any = None
        if craft_id is not None:
            was_hot = self.pager.is_hot(craft_id)
            craft_payload = self.pager.page_in(craft_id)
            craft_paged_in = not was_hot

        # Extract prompt hidden state and apply residual-stream fast-weight modulation
        h_prompt = self.extract_hidden_state(prompt, dim=self.cortex.dim)
        if isinstance(craft_payload, dict) and "residual_bias" in craft_payload:
            bias = _project_vector_mlx(_to_mx_f32(craft_payload["residual_bias"]), self.cortex.dim)
            h_prompt = h_prompt + bias

        h_mod = self.cortex.inject_residual(h_prompt, scale=self.residual_scale)
        hidden_norm_arr = mx.sqrt(mx.sum(h_mod * h_mod))
        mx.eval(h_mod, hidden_norm_arr)
        hidden_norm = float(hidden_norm_arr.item())

        # Generate completion text
        if self.backend is not None:
            text = self._invoke_backend_generate(
                prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                hidden_state=h_mod,
                craft_id=craft_id,
                craft_payload=craft_payload,
            )
        elif self._model is not None and self._tokenizer is not None:
            import mlx_lm
            from mlx_lm.sample_utils import make_sampler

            sampler = make_sampler(temp=float(temperature))
            text = str(
                mlx_lm.generate(
                    self._model,
                    self._tokenizer,
                    prompt=prompt,
                    max_tokens=int(max_tokens),
                    sampler=sampler,
                )
            )
        else:
            craft_tag = f"[craft={craft_id}] " if craft_id is not None else ""
            raw = f"{craft_tag}{prompt.strip()} | norm={hidden_norm:.4f}"
            words = raw.split()
            text = " ".join(words[: max(1, int(max_tokens))])

        # Score modulated prompt hidden state + response hidden state with MLX JEPA critic
        h_resp = self.extract_hidden_state(text, dim=self.cortex.dim)
        critic_pred = self.critic.predict_hidden(h_mod, h_resp)
        assert isinstance(critic_pred, CriticPrediction)

        return {
            "text": text,
            "craft_id": craft_id,
            "craft_paged_in": craft_paged_in,
            "pager_stats": self.pager.stats(),
            "critic_pred": critic_pred,
            "hidden_norm": hidden_norm,
        }

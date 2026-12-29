"""Pure-MLX Dynamic Disk-Backed QLoRA Slot Allocator & Stage-2 Verifier-Gated Dreaming.

Implements Megawave XXIV-2 continual sleep consolidation primitives:

1. ``DynamicCraftSlotAllocator``: eliminates fixed spare-expert exhaustion by
   dynamically allocating disk-backed, hot-swappable ``LowRankCraftExpansion``
   slots keyed by ``domain`` (``<slots_dir>/<domain>.craft.safetensors`` +
   SHA-256 manifest) while keeping Tier-0 Spine weights and all previously
   consolidated domain slots strictly frozen.
2. ``DreamCandidate`` & ``DreamGradientUtilityFilter``: Stage-2 verifier-gated
   dreaming that synthesizes cross-domain edge-case dreams from active EGM
   ground-truth items and historical domain slots, scores slot L2 gradient
   utility (``||grad_slot||_2``), and retains only dreams passing both
   ``grad_utility >= min_grad_utility`` and deterministic ``verifier_fn``.
3. ``SleepStageOrchestrator``: runs the complete 2-stage sleep cycle on MLX:
   Stage 1 (knowledge seeding from ``sleep_consolidation_batch.jsonl`` via
   ``ContextToWeightSleepDistiller`` anchored by ``FrozenTeacherAnchor``),
   Stage 2 (verifier-gated dreaming + held-out regression gate with atomic
   rollback), disk persistence, and ``InPlaceDownProjHook.rollback()`` to wipe
   temporary wake overflow buffers.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
import numpy as np
from safetensors.numpy import load_file as load_safetensors
from safetensors.numpy import save_file as save_safetensors

from .context_sleep_distill import (
    ContextToWeightSleepDistiller,
    FrozenTeacherAnchor,
    LowRankCraftExpansion,
    _array_to_bytes,
    _base_logits_and_hidden,
    _infer_model_dims,
    _kl_divergence,
    _normalize_token_batch,
)
from .inplace_ttt import InPlaceDownProjHook
from .mlx_muon import MuonAdamWHybrid

try:
    import blake3 as _blake3
except ImportError:  # pragma: no cover - optional fallback when blake3 package is absent
    _blake3 = None

_MANIFEST_FORMAT = "soma.craft.slots/0.1"
_LOBE_FORMAT = "soma.lobe/1.0"


def _file_blake3(path: Path) -> str:
    """Compute BLAKE3 (or BLAKE2b-256 fallback) hex digest over exact bytes of ``path``."""
    data = path.read_bytes()
    if _blake3 is not None:
        return _blake3.blake3(data).hexdigest()
    return hashlib.blake2b(data, digest_size=32).hexdigest()


class SlotFreezeError(RuntimeError):
    """Raised fail-closed when a frozen ``.craft`` or ``.lobe`` slot drifts or is overwritten."""


def _validate_domain_name(domain: str) -> str:
    """Validate a domain identifier for bounded filesystem slot naming."""
    if not isinstance(domain, str):
        raise TypeError(f"domain must be a str, got {type(domain).__name__}")
    cleaned = domain.strip()
    if not cleaned:
        raise ValueError("domain must be non-empty")
    if "/" in cleaned or "\\" in cleaned or "\x00" in cleaned or ".." in cleaned:
        raise ValueError(f"Invalid domain identifier {domain!r}")
    if cleaned in {".", ".."}:
        raise ValueError(f"Invalid domain identifier {domain!r}")
    return cleaned


def _tensor_sha256(a_arr: mx.array, b_arr: mx.array) -> str:
    """Compute deterministic SHA-256 digest over ``(A, B)`` slot tensors."""
    mx.eval(a_arr, b_arr)
    hasher = hashlib.sha256()
    for name, arr in (("A", a_arr), ("B", b_arr)):
        hasher.update(name.encode("utf-8"))
        hasher.update(b"\x00")
        hasher.update(str(arr.dtype).encode("utf-8"))
        hasher.update(b"\x00")
        hasher.update(repr(tuple(arr.shape)).encode("utf-8"))
        hasher.update(b"\x00")
        hasher.update(_array_to_bytes(arr))
        hasher.update(b"\xff")
    return hasher.hexdigest()


def _file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest over exact bytes of ``path``."""
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(65536)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def _mx_to_numpy_for_safetensors(arr: mx.array) -> tuple[np.ndarray, str]:
    """Convert an MLX tensor to a contiguous NumPy array and dtype label."""
    mx.eval(arr)
    if arr.dtype == mx.bfloat16:
        return np.ascontiguousarray(np.asarray(arr.view(mx.uint16))), "bfloat16"
    if arr.dtype == mx.float16:
        return np.ascontiguousarray(np.asarray(arr)), "float16"
    return np.ascontiguousarray(np.asarray(arr.astype(mx.float32))), "float32"


def _numpy_to_mx_from_safetensors(arr: np.ndarray, dtype_name: str) -> mx.array:
    """Restore an MLX tensor from a loaded safetensors NumPy array."""
    if dtype_name == "bfloat16":
        return mx.array(arr, dtype=mx.uint16).view(mx.bfloat16)
    if dtype_name == "float16":
        return mx.array(arr, dtype=mx.float16)
    return mx.array(arr, dtype=mx.float32)


def _atomic_write_bytes(target: Path, payload: bytes) -> None:
    """Write ``payload`` to ``target`` atomically via a sibling temp file."""
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(target.parent), prefix=f".{target.name}.", suffix=".tmp"
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def _atomic_save_safetensors(
    tensors: dict[str, np.ndarray],
    target: Path,
    metadata: dict[str, str],
) -> None:
    """Write a ``.safetensors`` file atomically via sibling temp file + ``os.replace``."""
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(target.parent), prefix=f".{target.name}.", suffix=".tmp"
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        save_safetensors(tensors, str(tmp_path), metadata=metadata)
        os.replace(tmp_path, target)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def _dtype_from_name(dtype_name: str) -> mx.Dtype:
    if dtype_name == "bfloat16":
        return mx.bfloat16
    if dtype_name == "float16":
        return mx.float16
    return mx.float32


class DynamicCraftSlotAllocator:
    """Disk-backed, hot-swappable ``LowRankCraftExpansion`` slot allocator.

    Allocates domain-keyed ``.craft.safetensors`` or ``.lobe`` cartridge slots
    under ``slots_dir`` with a SHA-256 manifest, eliminating fixed spare-expert
    exhaustion while keeping Tier-0 Spine weights and all previously
    consolidated slots strictly frozen.
    """

    def __init__(
        self,
        slots_dir: str | Path,
        *,
        manifest_name: str = "manifest.json",
        scale: float = 1.0,
        dtype: mx.Dtype = mx.float32,
        slot_format: str = "craft",
    ) -> None:
        if slot_format not in {"craft", "lobe"}:
            raise ValueError(
                f"slot_format must be 'craft' or 'lobe', got {slot_format!r}"
            )
        self.slots_dir = Path(slots_dir)
        self.slots_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.slots_dir / manifest_name
        self.scale = float(scale)
        self.dtype = dtype
        self.slot_format = slot_format

        self._manifest: dict[str, Any] = {"format": _MANIFEST_FORMAT, "slots": {}}
        # In-memory immutable record of (file_sha256, tensor_sha256) to detect any
        # external mutation to either slot files or manifest.json on disk.
        self._expected_hashes: dict[str, tuple[str, str]] = {}

        if self.manifest_path.exists():
            loaded = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            slots = loaded.get("slots", {})
            if not isinstance(slots, dict):
                raise ValueError(f"Malformed manifest slots in {self.manifest_path}")
            self._manifest = {"format": loaded.get("format", _MANIFEST_FORMAT), "slots": dict(slots)}
            for dom, entry in slots.items():
                self._expected_hashes[dom] = (
                    str(entry["sha256"]),
                    str(entry["tensor_sha256"]),
                )
            self.verify_older_slots_frozen()

    def lobe_dir(self, domain: str) -> Path:
        """Return the canonical ``<slots_dir>/<domain>.lobe`` cartridge directory."""
        dom = _validate_domain_name(domain)
        return self.slots_dir / f"{dom}.lobe"

    def slot_path(self, domain: str) -> Path:
        """Return the canonical slot tensor path for ``self.slot_format``."""
        dom = _validate_domain_name(domain)
        if self.slot_format == "lobe":
            return self.slots_dir / f"{dom}.lobe" / "adapter.safetensors"
        return self.slots_dir / f"{dom}.craft.safetensors"

    def _resolve_disk_slot(self, dom: str) -> tuple[Path, dict[str, Any] | None] | None:
        """Resolve an existing ``.lobe`` or legacy ``.craft`` slot on disk for ``dom``."""
        manifest_entry = self._manifest["slots"].get(dom)
        if manifest_entry is not None:
            path = self.slots_dir / str(manifest_entry["filename"])
            if path.exists():
                return path, dict(manifest_entry)
            return None

        lobe_adapter = self.slots_dir / f"{dom}.lobe" / "adapter.safetensors"
        if lobe_adapter.exists():
            lobe_meta: dict[str, Any] | None = None
            lobe_json = lobe_adapter.parent / "lobe.json"
            if lobe_json.exists():
                lobe_meta = json.loads(lobe_json.read_text(encoding="utf-8"))
            return lobe_adapter, lobe_meta

        flat_lobe = self.slots_dir / f"{dom}.lobe.safetensors"
        if flat_lobe.exists():
            return flat_lobe, None

        legacy_craft = self.slots_dir / f"{dom}.craft.safetensors"
        if legacy_craft.exists():
            return legacy_craft, None

        return None

    def list_domains(self) -> list[str]:
        """Return sorted list of consolidated domain names in the manifest."""
        return sorted(self._manifest.get("slots", {}).keys())

    def slot_hashes(self) -> dict[str, str]:
        """Return mapping of consolidated ``domain -> file_sha256``."""
        return {
            dom: str(entry["sha256"])
            for dom, entry in self._manifest.get("slots", {}).items()
        }

    def verify_older_slots_frozen(self) -> bool:
        """Assert SHA-256 bit-identity of all existing consolidated slots on disk."""
        disk_manifest_slots: dict[str, Any] = {}
        if self.manifest_path.exists():
            raw_manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            disk_manifest_slots = raw_manifest.get("slots", {})

        for dom, (expected_file_sha, expected_tensor_sha) in self._expected_hashes.items():
            if dom not in disk_manifest_slots:
                raise SlotFreezeError(
                    f"Consolidated slot {dom!r} was removed from manifest {self.manifest_path}"
                )
            disk_entry = disk_manifest_slots[dom]
            if (
                disk_entry.get("sha256") != expected_file_sha
                or disk_entry.get("tensor_sha256") != expected_tensor_sha
            ):
                raise SlotFreezeError(
                    f"Manifest hash mismatch for frozen slot {dom!r}"
                )

            path = self.slots_dir / str(disk_entry.get("filename", f"{dom}.craft.safetensors"))
            if not path.exists():
                raise SlotFreezeError(f"Missing frozen slot file for {dom!r}: {path}")

            actual_file_sha = _file_sha256(path)
            if actual_file_sha != expected_file_sha:
                raise SlotFreezeError(
                    f"File SHA-256 drift detected for frozen slot {dom!r}: "
                    f"expected {expected_file_sha}, got {actual_file_sha}"
                )

            lobe_json = path.parent / "lobe.json"
            if path.name == "adapter.safetensors" and lobe_json.exists():
                lobe_meta = json.loads(lobe_json.read_text(encoding="utf-8"))
                recorded_sha = lobe_meta.get("adapter_sha256") or lobe_meta.get("digest_sha256")
                if recorded_sha is not None and recorded_sha != expected_file_sha:
                    raise SlotFreezeError(
                        f"lobe.json digest drift detected for frozen slot {dom!r}: "
                        f"expected {expected_file_sha}, got {recorded_sha}"
                    )

            loaded_np = load_safetensors(str(path))
            dtype_name = str(disk_entry.get("dtype", "float32"))
            a_arr = _numpy_to_mx_from_safetensors(loaded_np["A"], dtype_name)
            b_arr = _numpy_to_mx_from_safetensors(loaded_np["B"], dtype_name)
            actual_tensor_sha = _tensor_sha256(a_arr, b_arr)
            if actual_tensor_sha != expected_tensor_sha:
                raise SlotFreezeError(
                    f"Tensor SHA-256 drift detected for frozen slot {dom!r}: "
                    f"expected {expected_tensor_sha}, got {actual_tensor_sha}"
                )

        return True

    def _load_slot_from_file(
        self,
        dom: str,
        path: Path,
        meta: dict[str, Any] | None,
        *,
        expected_dims: tuple[int, int, int] | None = None,
    ) -> LowRankCraftExpansion:
        loaded_np = load_safetensors(str(path))
        if "A" not in loaded_np or "B" not in loaded_np:
            raise ValueError(f"Slot file {path} missing required 'A' and 'B' tensors")

        a_np = loaded_np["A"]
        b_np = loaded_np["B"]
        inferred_d_model = int(a_np.shape[0])
        inferred_rank = int(a_np.shape[1])
        inferred_vocab = int(b_np.shape[1])

        if meta is not None and "d_model" in meta and "vocab_size" in meta and "rank" in meta:
            d_model = int(meta["d_model"])
            vocab_size = int(meta["vocab_size"])
            rank = int(meta["rank"])
        else:
            d_model = inferred_d_model
            vocab_size = inferred_vocab
            rank = inferred_rank

        if expected_dims is not None and (d_model, vocab_size, rank) != expected_dims:
            raise ValueError(
                f"Existing slot {dom!r} has dims "
                f"(d_model={d_model}, vocab_size={vocab_size}, rank={rank}), "
                f"cannot load as {expected_dims}"
            )

        dtype_name = "float32"
        if meta is not None:
            if isinstance(meta.get("dtype"), str):
                dtype_name = str(meta["dtype"])
            elif isinstance(meta.get("dtypes"), dict) and isinstance(meta["dtypes"].get("A"), str):
                dtype_name = str(meta["dtypes"]["A"])
        elif a_np.dtype == np.float16:
            dtype_name = "float16"

        dtype = _dtype_from_name(dtype_name)
        scale = float(meta.get("scale", self.scale)) if meta is not None else self.scale
        slot = LowRankCraftExpansion(
            hidden_size=d_model,
            vocab_size=vocab_size,
            rank=rank,
            scale=scale,
            dtype=dtype,
        )
        slot.load_craft_weights(
            {
                "A": _numpy_to_mx_from_safetensors(a_np, dtype_name),
                "B": _numpy_to_mx_from_safetensors(b_np, dtype_name),
            }
        )
        mx.eval(slot.A, slot.B)
        return slot

    def allocate_or_load_slot(
        self,
        domain: str,
        d_model: int,
        vocab_size: int,
        rank: int = 8,
    ) -> LowRankCraftExpansion:
        """Allocate a fresh ``LowRankCraftExpansion`` or load a verified frozen slot."""
        dom = _validate_domain_name(domain)
        if d_model < 1 or vocab_size < 1 or rank < 1:
            raise ValueError(
                f"d_model ({d_model}), vocab_size ({vocab_size}), and rank ({rank}) must be >= 1"
            )

        existing = self._manifest["slots"].get(dom)
        if existing is not None:
            self.verify_older_slots_frozen()
            path = self.slots_dir / str(existing["filename"])
            return self._load_slot_from_file(
                dom,
                path,
                existing,
                expected_dims=(int(d_model), int(vocab_size), int(rank)),
            )

        resolved = self._resolve_disk_slot(dom)
        if resolved is not None:
            path, meta = resolved
            return self._load_slot_from_file(
                dom,
                path,
                meta,
                expected_dims=(int(d_model), int(vocab_size), int(rank)),
            )

        slot = LowRankCraftExpansion(
            hidden_size=int(d_model),
            vocab_size=int(vocab_size),
            rank=int(rank),
            scale=self.scale,
            dtype=self.dtype,
        )
        mx.eval(slot.A, slot.B)
        return slot

    def load_slot(self, domain: str) -> LowRankCraftExpansion:
        """Hot-load an already-consolidated ``.lobe`` or legacy ``.craft`` domain slot."""
        dom = _validate_domain_name(domain)
        existing = self._manifest["slots"].get(dom)
        if existing is not None:
            return self.allocate_or_load_slot(
                dom,
                d_model=int(existing["d_model"]),
                vocab_size=int(existing["vocab_size"]),
                rank=int(existing["rank"]),
            )

        resolved = self._resolve_disk_slot(dom)
        if resolved is None:
            raise KeyError(f"Unknown consolidated domain slot: {dom!r}")
        path, meta = resolved
        return self._load_slot_from_file(dom, path, meta)

    def save_slot(
        self,
        domain: str,
        slot: LowRankCraftExpansion,
        *,
        allow_overwrite: bool = False,
        engram_ids: Sequence[str] | None = None,
    ) -> Path:
        """Persist ``slot`` atomically using ``self.slot_format`` (``.lobe`` or ``.craft``)."""
        dom = _validate_domain_name(domain)
        if not isinstance(slot, LowRankCraftExpansion):
            raise TypeError(
                f"slot must be LowRankCraftExpansion, got {type(slot).__name__}"
            )

        # Verify all previously consolidated slots remain strictly bit-identical.
        self.verify_older_slots_frozen()

        if dom in self._manifest["slots"] and not allow_overwrite:
            raise SlotFreezeError(
                f"Consolidated slot {dom!r} is strictly frozen; refusing overwrite"
            )

        weights = slot.to_craft_weights()
        a_np, dtype_name = _mx_to_numpy_for_safetensors(weights["A"])
        b_np, _ = _mx_to_numpy_for_safetensors(weights["B"])
        tensor_sha = _tensor_sha256(weights["A"], weights["B"])

        path = self.slot_path(dom)
        st_metadata = {
            "domain": dom,
            "d_model": str(slot.hidden_size),
            "vocab_size": str(slot.vocab_size),
            "rank": str(slot.rank),
            "scale": repr(float(slot.scale)),
            "dtype": dtype_name,
            "tensor_sha256": tensor_sha,
        }
        if self.slot_format == "lobe":
            st_metadata["format"] = _LOBE_FORMAT

        _atomic_save_safetensors({"A": a_np, "B": b_np}, path, metadata=st_metadata)
        file_sha = _file_sha256(path)
        file_blake3 = _file_blake3(path)

        if self.slot_format == "lobe":
            lobe_manifest = {
                "format": _LOBE_FORMAT,
                "domain": dom,
                "adapter_file": path.name,
                "adapter_sha256": file_sha,
                "adapter_blake3": file_blake3,
                "digest_sha256": file_sha,
                "digest_blake3": file_blake3,
                "tensor_sha256": tensor_sha,
                "d_model": int(slot.hidden_size),
                "vocab_size": int(slot.vocab_size),
                "rank": int(slot.rank),
                "scale": float(slot.scale),
                "dtype": dtype_name,
                "engram_ids": [str(eid) for eid in (engram_ids or ())],
            }
            _atomic_write_bytes(
                path.parent / "lobe.json",
                (json.dumps(lobe_manifest, indent=2, sort_keys=True) + "\n").encode("utf-8"),
            )

        rel_filename = path.relative_to(self.slots_dir).as_posix()
        self._manifest["slots"][dom] = {
            "domain": dom,
            "filename": rel_filename,
            "format": _LOBE_FORMAT if self.slot_format == "lobe" else "soma.craft/0.1",
            "sha256": file_sha,
            "blake3": file_blake3,
            "tensor_sha256": tensor_sha,
            "d_model": int(slot.hidden_size),
            "vocab_size": int(slot.vocab_size),
            "rank": int(slot.rank),
            "scale": float(slot.scale),
            "dtype": dtype_name,
        }
        self._expected_hashes[dom] = (file_sha, tensor_sha)

        manifest_bytes = (json.dumps(self._manifest, indent=2, sort_keys=True) + "\n").encode(
            "utf-8"
        )
        _atomic_write_bytes(self.manifest_path, manifest_bytes)
        return path


class DynamicQlolaSlotManager(DynamicCraftSlotAllocator):
    """Disk-backed QLoRA slot manager emitting ``.lobe`` cartridges by default.

    Persists slots as ``<slots_dir>/<domain>.lobe/adapter.safetensors`` +
    ``lobe.json`` (``format = "soma.lobe/1.0"``) while seamlessly verifying and
    loading both ``.lobe`` cartridges and legacy ``.craft.safetensors`` files.
    """

    def __init__(
        self,
        slots_dir: str | Path,
        *,
        manifest_name: str = "manifest.json",
        scale: float = 1.0,
        dtype: mx.Dtype = mx.float32,
        slot_format: str = "lobe",
    ) -> None:
        super().__init__(
            slots_dir,
            manifest_name=manifest_name,
            scale=scale,
            dtype=dtype,
            slot_format=slot_format,
        )


def apply_slot_logits(
    model: nn.Module,
    slot: LowRankCraftExpansion,
    tokens: mx.array,
    mask: mx.array | str | None = None,
) -> mx.array:
    """Evaluate ``base_logits + slot(h_out)`` for a hot-swapped domain slot."""
    tok = _normalize_token_batch(tokens, name="tokens")
    base_logits, h_out = _base_logits_and_hidden(model, tok, mask=mask)
    return base_logits + slot(h_out)


@dataclass
class DreamCandidate:
    """Candidate cross-domain dream synthesized for Stage-2 verifier-gated dreaming."""

    dream_id: str
    active_domain: str
    historical_domain: str
    prompt: str
    context_text: str = ""
    context_tokens: list[int] | None = None
    query_tokens: list[int] | None = None
    source_item: dict[str, Any] = field(default_factory=dict)
    grad_utility: float = 0.0
    verifier_passed: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)


def _extract_item_text(item: dict[str, Any], keys: tuple[str, ...]) -> str:
    for key in keys:
        val = item.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return ""


def _extract_item_tokens(item: dict[str, Any], keys: tuple[str, ...]) -> list[int] | None:
    for key in keys:
        val = item.get(key)
        if isinstance(val, (list, tuple)) and len(val) > 0:
            return [int(t) for t in val]
    return None


def _invoke_tokenizer(
    tokenizer_fn: Callable[[Any], Any] | None,
    dream: DreamCandidate,
) -> mx.array | None:
    """Tokenize a ``DreamCandidate`` into an ``(B, T)`` ``mx.int32`` batch or ``None``."""
    if tokenizer_fn is None:
        if dream.query_tokens:
            return _normalize_token_batch(mx.array(dream.query_tokens, dtype=mx.int32))
        return None

    try:
        raw = tokenizer_fn(dream.prompt)
    except (TypeError, AttributeError):
        raw = tokenizer_fn(dream)

    if raw is None:
        return None
    if isinstance(raw, mx.array):
        if raw.size == 0 or (raw.ndim >= 1 and raw.shape[-1] == 0):
            return None
        return _normalize_token_batch(raw)

    seq = list(raw)
    if not seq:
        return None
    return _normalize_token_batch(mx.array(seq, dtype=mx.int32))


class DreamGradientUtilityFilter:
    """Stage-2 verifier-gated dream synthesizer and L2 gradient-utility filter."""

    def synthesize_cross_domain_dreams(
        self,
        active_egm_items: list[dict[str, Any]],
        historical_domains: list[str],
        *,
        max_dreams: int = 8,
    ) -> list[DreamCandidate]:
        """Pair active EGM ground-truth items with historical domain slots."""
        if max_dreams < 0:
            raise ValueError(f"max_dreams must be >= 0, got {max_dreams}")
        if not active_egm_items or not historical_domains or max_dreams == 0:
            return []

        dreams: list[DreamCandidate] = []
        n_hist = len(historical_domains)
        idx = 0
        for item_idx, item in enumerate(active_egm_items):
            active_dom = str(item.get("domain", "active"))
            # Pair each item across historical domains deterministically,
            # avoiding self-pairing unless only the same domain is available.
            ordered_hist = [d for d in historical_domains if d != active_dom]
            if not ordered_hist:
                ordered_hist = list(historical_domains)

            for offset in range(len(ordered_hist)):
                if len(dreams) >= max_dreams:
                    return dreams
                hist_dom = ordered_hist[(item_idx + offset) % len(ordered_hist)]
                base_prompt = _extract_item_text(
                    item, ("prompt", "query", "query_text", "text", "span", "content")
                )
                ctx_text = _extract_item_text(item, ("context", "context_text", "system_context"))
                ctx_tokens = _extract_item_tokens(item, ("context_tokens", "prompt_tokens"))
                qry_tokens = _extract_item_tokens(
                    item, ("query_tokens", "target_tokens", "tokens", "span_tokens")
                )

                if base_prompt:
                    combined_prompt = f"[cross-domain:{active_dom}+{hist_dom}] {base_prompt}"
                else:
                    combined_prompt = f"[cross-domain:{active_dom}+{hist_dom}] span-{item_idx}"

                dreams.append(
                    DreamCandidate(
                        dream_id=f"dream-{idx:03d}-{active_dom}-x-{hist_dom}",
                        active_domain=active_dom,
                        historical_domain=hist_dom,
                        prompt=combined_prompt,
                        context_text=ctx_text,
                        context_tokens=ctx_tokens,
                        query_tokens=qry_tokens,
                        source_item=dict(item),
                        metadata={"pair_index": idx, "hist_count": n_hist},
                    )
                )
                idx += 1

        return dreams

    def score_gradient_utility(
        self,
        model: nn.Module,
        slot: LowRankCraftExpansion,
        token_batch: mx.array,
    ) -> float:
        """Compute ``||grad_slot||_2`` on ``token_batch`` without mutating ``slot``."""
        if not isinstance(slot, LowRankCraftExpansion):
            raise TypeError(
                f"slot must be LowRankCraftExpansion, got {type(slot).__name__}"
            )
        if not isinstance(token_batch, mx.array):
            token_batch = mx.array(token_batch)
        if token_batch.size == 0 or (token_batch.ndim >= 1 and token_batch.shape[-1] == 0):
            return 0.0

        tok = _normalize_token_batch(token_batch, name="token_batch")
        base_logits, h_out = _base_logits_and_hidden(model, tok)
        base_logits = mx.stop_gradient(base_logits)
        h_out = mx.stop_gradient(h_out)

        if int(tok.shape[1]) >= 2:
            h_in = h_out[:, :-1, :]
            b_logits = base_logits[:, :-1, :]
            targets = tok[:, 1:]
        else:
            h_in = h_out
            b_logits = base_logits
            targets = tok

        def _ntp_loss(craft_module: LowRankCraftExpansion) -> mx.array:
            logits = b_logits + craft_module(h_in)
            return nn.losses.cross_entropy(
                logits.astype(mx.float32), targets, reduction="mean"
            )

        _, grads = nn.value_and_grad(slot, _ntp_loss)(slot)
        flat_grads = [g.astype(mx.float32) for _, g in tree_flatten(grads)]
        if not flat_grads:
            return 0.0

        sq_norm = mx.array(0.0, dtype=mx.float32)
        for g in flat_grads:
            sq_norm = sq_norm + mx.sum(g * g)
        l2_norm = mx.sqrt(sq_norm)
        mx.eval(l2_norm)
        return float(l2_norm.item())

    def filter_verified_dreams(
        self,
        dreams: Sequence[DreamCandidate],
        *,
        model: nn.Module,
        slot: LowRankCraftExpansion,
        tokenizer_fn: Callable[[Any], Any] | None,
        verifier_fn: Callable[[DreamCandidate], bool],
        min_grad_utility: float = 1e-4,
    ) -> list[DreamCandidate]:
        """Retain only dreams passing both ``grad_utility >= min_grad_utility`` and ``verifier_fn``."""
        if min_grad_utility < 0.0 or not math.isfinite(float(min_grad_utility)):
            raise ValueError(
                f"min_grad_utility must be finite and >= 0.0, got {min_grad_utility}"
            )

        kept: list[DreamCandidate] = []
        for dream in dreams:
            passed = bool(verifier_fn(dream))
            dream.verifier_passed = passed
            if not passed:
                dream.grad_utility = 0.0
                continue

            tok = _invoke_tokenizer(tokenizer_fn, dream)
            if tok is None:
                dream.grad_utility = 0.0
                continue

            utility = self.score_gradient_utility(model, slot, tok)
            dream.grad_utility = utility
            if utility >= float(min_grad_utility):
                kept.append(dream)

        return kept


def _default_byte_tokenize(text: str, vocab_size: int) -> list[int]:
    """Deterministic byte-level fallback tokenizer bounded to ``[1, vocab_size - 1]``."""
    raw = text.encode("utf-8")
    if not raw:
        return [1, 2]
    mod = max(2, vocab_size - 1)
    tokens = [(b % mod) + 1 for b in raw]
    if len(tokens) == 1:
        tokens.append((tokens[0] % mod) + 1)
    return tokens


def load_consolidation_batch(jsonl_path: str | Path) -> list[dict[str, Any]]:
    """Load ground-truth consolidation spans from ``sleep_consolidation_batch.jsonl``."""
    path = Path(jsonl_path)
    if not path.exists():
        raise FileNotFoundError(f"Consolidation batch file not found: {path}")

    items: list[dict[str, Any]] = []
    for line_no, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        parsed = json.loads(stripped)
        if not isinstance(parsed, dict):
            raise ValueError(
                f"Expected JSON object at {path}:{line_no}, got {type(parsed).__name__}"
            )
        items.append(parsed)
    return items


def _resolve_span_tokens(
    item: dict[str, Any],
    *,
    vocab_size: int,
    tokenizer_fn: Callable[[Any], Any] | None,
) -> tuple[mx.array | None, mx.array, mx.array | None]:
    """Resolve ``(context_tokens, query_tokens, anchor_tokens)`` from an archive item."""
    ctx_list = _extract_item_tokens(item, ("context_tokens", "prompt_tokens"))
    qry_list = _extract_item_tokens(
        item, ("query_tokens", "target_tokens", "tokens", "span_tokens")
    )
    anc_list = _extract_item_tokens(item, ("anchor_tokens",))

    if qry_list is None:
        qry_text = _extract_item_text(
            item, ("query", "query_text", "text", "span", "content", "prompt")
        )
        if qry_text:
            if tokenizer_fn is not None:
                tok_out = tokenizer_fn(qry_text)
                qry_list = [int(t) for t in (tok_out.tolist() if isinstance(tok_out, mx.array) else tok_out)]
            else:
                qry_list = _default_byte_tokenize(qry_text, vocab_size)

    if ctx_list is None:
        ctx_text = _extract_item_text(item, ("context", "context_text", "system_context"))
        if ctx_text:
            if tokenizer_fn is not None:
                tok_out = tokenizer_fn(ctx_text)
                ctx_list = [int(t) for t in (tok_out.tolist() if isinstance(tok_out, mx.array) else tok_out)]
            else:
                ctx_list = _default_byte_tokenize(ctx_text, vocab_size)

    if anc_list is None:
        anc_text = _extract_item_text(item, ("anchor", "anchor_text"))
        if anc_text:
            if tokenizer_fn is not None:
                tok_out = tokenizer_fn(anc_text)
                anc_list = [int(t) for t in (tok_out.tolist() if isinstance(tok_out, mx.array) else tok_out)]
            else:
                anc_list = _default_byte_tokenize(anc_text, vocab_size)

    if not qry_list:
        raise ValueError(f"Consolidation item missing query tokens/text: {item!r}")

    # Single unified token sequence without explicit context: split prefix as context.
    if ctx_list is None and len(qry_list) >= 4:
        mid = len(qry_list) // 2
        ctx_list = qry_list[:mid]
        qry_list = qry_list[mid:]

    ctx_arr = (
        _normalize_token_batch(mx.array(ctx_list, dtype=mx.int32), name="context_tokens")
        if ctx_list
        else None
    )
    qry_arr = _normalize_token_batch(mx.array(qry_list, dtype=mx.int32), name="query_tokens")
    anc_arr = (
        _normalize_token_batch(mx.array(anc_list, dtype=mx.int32), name="anchor_tokens")
        if anc_list
        else None
    )
    return ctx_arr, qry_arr, anc_arr


class SleepStageOrchestrator:
    """2-stage pure-MLX sleep consolidation orchestrator.

    - **Stage 1 (Knowledge Seeding):** loads ground-truth spans from
      ``sleep_consolidation_batch.jsonl``, allocates a domain slot via
      ``DynamicCraftSlotAllocator``, and distills context into ``LowRankCraftExpansion``
      via ``ContextToWeightSleepDistiller`` anchored by ``FrozenTeacherAnchor``.
    - **Stage 2 (Verifier-Gated Dreaming + Held-Out Regression Gate):** filters
      cross-domain dreams with ``DreamGradientUtilityFilter``, refines the slot on
      verified high-utility dreams, validates against ``regression_eval_fn`` with
      atomic rollback on regression, persists the verified slot to disk, and
      calls ``inplace_hook.rollback()`` to wipe temporary wake overflow buffers.
    """

    def __init__(
        self,
        model: nn.Module,
        allocator: DynamicCraftSlotAllocator,
        *,
        teacher: FrozenTeacherAnchor | None = None,
        inplace_hook: InPlaceDownProjHook | None = None,
        dream_filter: DreamGradientUtilityFilter | None = None,
        rank: int = 8,
        craft_scale: float = 1.0,
        anchor_beta: float = 0.5,
        kl_mode: str = "reverse",
        temperature: float = 1.0,
    ) -> None:
        if not isinstance(model, nn.Module):
            raise TypeError(f"model must be an nn.Module, got {type(model).__name__}")
        if not isinstance(allocator, DynamicCraftSlotAllocator):
            raise TypeError(
                f"allocator must be DynamicCraftSlotAllocator, got {type(allocator).__name__}"
            )
        if inplace_hook is not None and not isinstance(inplace_hook, InPlaceDownProjHook):
            raise TypeError(
                f"inplace_hook must be InPlaceDownProjHook, got {type(inplace_hook).__name__}"
            )

        self.model = model
        self.model.eval()
        self.model.freeze(recurse=True)
        self.allocator = allocator
        self.teacher = teacher
        self.inplace_hook = inplace_hook
        self.dream_filter = dream_filter or DreamGradientUtilityFilter()
        self.rank = int(rank)
        self.craft_scale = float(craft_scale)
        self.anchor_beta = float(anchor_beta)
        self.kl_mode = kl_mode
        self.temperature = float(temperature)

    def _refine_slot_on_dream(
        self,
        slot: LowRankCraftExpansion,
        dream_tokens: mx.array,
        anchor_tokens: mx.array | None,
        *,
        steps: int,
        lr: float,
    ) -> tuple[float, float]:
        """Refine ``slot`` on a verified dream batch with bounded anchor KL."""
        tok = _normalize_token_batch(dream_tokens, name="dream_tokens")
        base_logits, h_out = _base_logits_and_hidden(self.model, tok)
        base_logits = mx.stop_gradient(base_logits)
        h_out = mx.stop_gradient(h_out)

        if int(tok.shape[1]) >= 2:
            h_in = h_out[:, :-1, :]
            b_logits = base_logits[:, :-1, :]
            targets = tok[:, 1:]
        else:
            h_in = h_out
            b_logits = base_logits
            targets = tok

        has_anchor = anchor_tokens is not None and self.anchor_beta > 0.0
        if has_anchor:
            assert anchor_tokens is not None
            anc = _normalize_token_batch(anchor_tokens, name="anchor_tokens")
            base_a_logits, h_a = _base_logits_and_hidden(self.model, anc)
            base_a_logits = mx.stop_gradient(base_a_logits)
            h_a = mx.stop_gradient(h_a)
            mx.eval(b_logits, h_in, base_a_logits, h_a)
        else:
            base_a_logits = None
            h_a = None
            mx.eval(b_logits, h_in)

        def _dream_loss(craft_module: LowRankCraftExpansion) -> mx.array:
            logits = b_logits + craft_module(h_in)
            loss = nn.losses.cross_entropy(
                logits.astype(mx.float32), targets, reduction="mean"
            )
            if has_anchor:
                assert base_a_logits is not None and h_a is not None
                student_a = base_a_logits + craft_module(h_a)
                anc_kl = _kl_divergence(
                    student_a, base_a_logits, temperature=self.temperature
                )
                loss = loss + self.anchor_beta * anc_kl
            return loss

        loss_before_arr = _dream_loss(slot)
        mx.eval(loss_before_arr)
        loss_before = float(loss_before_arr.item())

        optimizer = MuonAdamWHybrid(lr=lr)
        value_and_grad = nn.value_and_grad(slot, _dream_loss)
        loss_after = loss_before
        for step_idx in range(steps):
            loss_val, grads = value_and_grad(slot)
            optimizer.step(slot, grads, step_idx)
            mx.eval(loss_val, slot.parameters())
            loss_after = float(loss_val.item())

        return loss_before, loss_after

    def run_sleep_cycle(
        self,
        domain: str,
        batch_path: str | Path,
        *,
        tokenizer_fn: Callable[[Any], Any] | None = None,
        verifier_fn: Callable[[DreamCandidate], bool] | None = None,
        regression_eval_fn: Callable[[nn.Module, LowRankCraftExpansion], float] | None = None,
        historical_domains: Sequence[str] | None = None,
        max_regression: float = 0.05,
        min_grad_utility: float = 1e-4,
        max_dreams: int = 8,
        stage1_steps: int = 10,
        stage1_lr: float = 5e-2,
        stage2_steps: int = 6,
        stage2_lr: float = 2e-2,
        allow_overwrite: bool = False,
    ) -> dict[str, Any]:
        """Execute Stage 1 (Knowledge Seeding) + Stage 2 (Verifier-Gated Dreaming)."""
        dom = _validate_domain_name(domain)
        if max_regression < 0.0 or not math.isfinite(float(max_regression)):
            raise ValueError(
                f"max_regression must be finite and >= 0.0, got {max_regression}"
            )
        if stage1_steps < 1 or stage2_steps < 1:
            raise ValueError("stage1_steps and stage2_steps must be >= 1")
        if tokenizer_fn is None or verifier_fn is None:
            raise ValueError(
                "run_sleep_cycle requires explicit tokenizer_fn and verifier_fn; "
                "refusing to verify dreams with placeholder defaults"
            )

        # Verify all previously consolidated slots and Tier-0 hook integrity up front.
        self.allocator.verify_older_slots_frozen()
        if self.inplace_hook is not None and not self.inplace_hook.verify_tier0_integrity():
            raise SlotFreezeError("InPlaceDownProjHook Tier-0 snapshot integrity check failed")

        teacher = self.teacher if self.teacher is not None else FrozenTeacherAnchor(self.model)
        teacher.assert_immutable()

        raw_items = load_consolidation_batch(batch_path)
        domain_items = [it for it in raw_items if it.get("domain") == dom]
        if domain_items:
            active_items = domain_items
        elif raw_items and all("domain" not in it for it in raw_items):
            active_items = raw_items
        else:
            raise ValueError(f"No consolidation spans found for domain {dom!r} in {batch_path}")

        d_model, vocab_size = _infer_model_dims(self.model)
        slot = self.allocator.allocate_or_load_slot(
            dom, d_model=d_model, vocab_size=vocab_size, rank=self.rank
        )
        slot.scale = self.craft_scale

        # Snapshot pre-sleep slot tensors for atomic rollback on held-out regression.
        init_weights = slot.to_craft_weights()
        pre_sleep_weights = {
            "A": mx.array(init_weights["A"]),
            "B": mx.array(init_weights["B"]),
        }
        mx.eval(pre_sleep_weights["A"], pre_sleep_weights["B"])

        baseline_reg_score: float | None = None
        if regression_eval_fn is not None:
            baseline_reg_score = float(regression_eval_fn(self.model, slot))

        # --- Stage 1: Knowledge Seeding ---
        distiller = ContextToWeightSleepDistiller(
            base_model=self.model,
            teacher=teacher,
            craft=slot,
            rank=self.rank,
            craft_scale=self.craft_scale,
            anchor_beta=self.anchor_beta,
            kl_mode=self.kl_mode,
            temperature=self.temperature,
        )

        stage1_stats: list[dict[str, float | int | str]] = []
        last_anchor_tokens: mx.array | None = None
        for item in active_items:
            ctx_tok, qry_tok, anc_tok = _resolve_span_tokens(
                item, vocab_size=vocab_size, tokenizer_fn=tokenizer_fn
            )
            if anc_tok is not None:
                last_anchor_tokens = anc_tok
            res = distiller.consolidate_context(
                ctx_tok,
                qry_tok,
                anchor_tokens=anc_tok,
                steps=stage1_steps,
                lr=stage1_lr,
            )
            stage1_stats.append(res)

        teacher.assert_immutable()

        # --- Stage 2: Verifier-Gated Dreaming ---
        if historical_domains is not None:
            hist_list = [str(d) for d in historical_domains]
        else:
            hist_list = [d for d in self.allocator.list_domains() if d != dom]
        if not hist_list:
            hist_list = [f"{dom}-tier0"]

        dreams = self.dream_filter.synthesize_cross_domain_dreams(
            active_items, hist_list, max_dreams=max_dreams
        )
        effective_verifier = verifier_fn
        effective_tokenizer = tokenizer_fn
        verified_dreams = self.dream_filter.filter_verified_dreams(
            dreams,
            model=self.model,
            slot=slot,
            tokenizer_fn=effective_tokenizer,
            verifier_fn=effective_verifier,
            min_grad_utility=min_grad_utility,
        )

        stage2_losses: list[tuple[float, float]] = []
        for dream in verified_dreams:
            dream_tok = _invoke_tokenizer(effective_tokenizer, dream)
            if dream_tok is None:
                continue
            loss_pair = self._refine_slot_on_dream(
                slot,
                dream_tok,
                last_anchor_tokens,
                steps=stage2_steps,
                lr=stage2_lr,
            )
            stage2_losses.append(loss_pair)

        teacher.assert_immutable()

        # --- Held-Out Regression Gate ---
        post_reg_score: float | None = None
        if regression_eval_fn is not None:
            assert baseline_reg_score is not None
            post_reg_score = float(regression_eval_fn(self.model, slot))
            if post_reg_score < baseline_reg_score - float(max_regression):
                slot.load_craft_weights(pre_sleep_weights)
                mx.eval(slot.A, slot.B)
                self.allocator.verify_older_slots_frozen()
                teacher.assert_immutable()
                return {
                    "accepted": False,
                    "rolled_back": True,
                    "reason": "held_out_regression",
                    "domain": dom,
                    "slot_path": None,
                    "stage1_spans": len(stage1_stats),
                    "stage1_stats": stage1_stats,
                    "dreams_synthesized": len(dreams),
                    "dreams_verified": len(verified_dreams),
                    "stage2_losses": stage2_losses,
                    "baseline_reg_score": baseline_reg_score,
                    "post_reg_score": post_reg_score,
                    "older_slots_frozen": True,
                    "inplace_rollback_ms": None,
                    "inplace_at_tier0": (
                        self.inplace_hook.is_at_tier0()
                        if self.inplace_hook is not None
                        else None
                    ),
                    "teacher_hash": teacher.fingerprint(),
                }

        # Verify older slots remain bit-identical before & after persisting new slot.
        self.allocator.verify_older_slots_frozen()
        slot_path = self.allocator.save_slot(dom, slot, allow_overwrite=allow_overwrite)
        self.allocator.verify_older_slots_frozen()

        inplace_rollback_ms: float | None = None
        inplace_at_tier0: bool | None = None
        if self.inplace_hook is not None:
            inplace_rollback_ms = self.inplace_hook.rollback()
            inplace_at_tier0 = (
                self.inplace_hook.is_at_tier0()
                and self.inplace_hook.verify_tier0_integrity()
            )

        return {
            "accepted": True,
            "rolled_back": False,
            "reason": "verified",
            "domain": dom,
            "slot_path": str(slot_path),
            "stage1_spans": len(stage1_stats),
            "stage1_stats": stage1_stats,
            "dreams_synthesized": len(dreams),
            "dreams_verified": len(verified_dreams),
            "stage2_losses": stage2_losses,
            "baseline_reg_score": baseline_reg_score,
            "post_reg_score": post_reg_score,
            "older_slots_frozen": True,
            "inplace_rollback_ms": inplace_rollback_ms,
            "inplace_at_tier0": inplace_at_tier0,
            "teacher_hash": teacher.fingerprint(),
        }


__all__ = [
    "DreamCandidate",
    "DreamGradientUtilityFilter",
    "DynamicCraftSlotAllocator",
    "DynamicQlolaSlotManager",
    "SleepStageOrchestrator",
    "SlotFreezeError",
    "apply_slot_logits",
    "load_consolidation_batch",
]

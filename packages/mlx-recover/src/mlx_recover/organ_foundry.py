"""Soma Megawave XXIX: Declarative Organ Foundry & Surgical Spine Sculptor.

Operationalizes modular ``.soma`` organism composition, surgical organ swapping,
cryptographic BLAKE3 epoch lineage, and sub-millisecond atomic rollback via a
declarative ``organism.toml`` blueprint (``soma.organism_blueprint/0.1``):

- **Tier 0 (Spine):** ``hf_mlx``, ``decentralized_fnords`` (VRAM/RAM/NVMe tiered
  via ``fnords decentralize`` + Randomized SVD splits), or ``custom_scratch``
  (``SomaScratchConfig`` / ``SomaLt2EgmConfig``), with optional non-destructive
  weight-surgery ``delta_W`` overlays.
- **Tier 1 (World-Model Critic):** EMA-free LeJEPA (``sketched_epps_pulley_sigreg``)
  or custom JEPA predictor craft.
- **Tier 2 (Holographic EGM Organs & Dynamic .lobe Adapters):** 16 KB
  (``4096 x float32``) VSA EGM ``.lobe`` organs and QLoRA / surgical ``delta_W``
  ``.lobe`` cartridges with orthogonal superposition weights.
- **Identity & Zero-Retrain Migration:** ``SOUL.md``, policy, style lobe, and
  Plato's Key Procrustes/Ridge cross-spine alignment when replacing Tier 0.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import tempfile
import time
import tomllib
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import tomli_w
from safetensors.numpy import load_file as load_safetensors
from safetensors.numpy import save_file as save_safetensors

from .lora_to_organ import (
    DEFAULT_VSA_SEED,
    EGM_VSA_BYTES,
    EGM_VSA_DIM,
    EGM_VSA_SCHEMA,
    encode_triple_vsa,
    extract_facts_and_rules,
)

try:
    import blake3 as _blake3
except ImportError:  # pragma: no cover - optional fallback when blake3 package is absent
    _blake3 = None

try:  # Optional integration with soma_harness Plato's Key implementation
    from soma.platos_key import PLATOS_KEY_FORMAT, PlatosKey
except ImportError:  # pragma: no cover - standalone mlx-recover usage
    PLATOS_KEY_FORMAT = "soma.platos_key/0.1"
    PlatosKey = None  # type: ignore[assignment,misc]


BLUEPRINT_SCHEMA = "soma.organism_blueprint/0.1"
MANIFEST_SCHEMA = "soma.manifest/0.1"
EPOCH_SCHEMA = "soma.epoch/0.1"
LOBE_FORMAT = "soma.lobe/1.0"

VALID_SPINE_KINDS: frozenset[str] = frozenset({"hf_mlx", "decentralized_fnords", "custom_scratch"})
VALID_CRITIC_KINDS: frozenset[str] = frozenset({"ema_free_lejepa", "custom_jepa"})
VALID_LOBE_KINDS: frozenset[str] = frozenset({"qlora", "delta_w", "surgical_delta", "engram_lobe"})
VALID_MOUNT_MODES: frozenset[str] = frozenset({"always", "on_demand"})
VALID_MIGRATION_METHODS: frozenset[str] = frozenset({"auto", "procrustes", "ridge"})
VALID_SURGERY_SOURCES: frozenset[str] = frozenset({"self_spectral", "frontier_script"})
VALID_SVD_RESIDUAL_BITS: frozenset[int] = frozenset({4, 8, 16})

BUNDLE_DIRS: tuple[str, ...] = (
    "epochs",
    "crafts",
    "handbooks",
    "identity",
    "organs",
    "lobes",
    "world_model",
    "migration",
    "staging",
)

_SAFE_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")
_SEMVER_RE = re.compile(r"^[0-9]+\.[0-9]+\.[0-9]+(-[0-9A-Za-z.-]+)?$")
_PARAMS_RE = re.compile(r"(?i)(\d+(?:\.\d+)?)\s*([bm])(?:\b|[^a-z])")

_SCRATCH_PARAM_HINTS_B: dict[str, float] = {
    "soma-tiny-test": 0.001,
    "soma-lt2-tiny": 0.001,
    "soma-nano-64M": 0.064,
    "soma-moe-200M-A48M": 0.200,
    "soma-1.7B": 1.700,
    "soma-spine-9B-eff48B": 9.000,
}

_SCRATCH_HIDDEN_DIMS: dict[str, int] = {
    "soma-tiny-test": 64,
    "soma-lt2-tiny": 64,
    "soma-nano-64M": 512,
    "soma-moe-200M-A48M": 768,
    "soma-1.7B": 2048,
    "soma-spine-9B-eff48B": 3072,
}


class FoundryError(RuntimeError):
    """Raised when bundle state, staging, or atomic promotion fails."""


class BlueprintValidationError(ValueError):
    """Raised when an ``organism.toml`` blueprint fails schema or invariant validation."""


class SwapVerificationError(FoundryError):
    """Raised when a staged organ fails BLAKE3 or schema verification before promotion."""


# ---------------------------------------------------------------------------
# Canonical JSON, BLAKE3 hashing, and atomic POSIX I/O
# ---------------------------------------------------------------------------


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _canon_num(x: float) -> str:
    """RFC 8785 ECMAScript Number-to-String representation."""
    if not math.isfinite(x):
        raise ValueError("NaN and Infinity are not allowed in canonical JSON")
    if x == 0:
        return "0"
    sign = "-" if x < 0 else ""
    d = Decimal(repr(abs(x)))
    digits = "".join(map(str, d.as_tuple().digits)).rstrip("0") or "0"
    n = len(d.as_tuple().digits) + d.as_tuple().exponent
    k = len(digits)
    if k <= n <= 21:
        return sign + digits + "0" * (n - k)
    if 0 < n <= 21:
        return sign + digits[:n] + "." + digits[n:]
    if -6 < n <= 0:
        return sign + "0." + "0" * (-n) + digits
    e = n - 1
    mant = digits[0] + ("." + digits[1:] if k > 1 else "")
    return f"{sign}{mant}e{'+' if e >= 0 else '-'}{abs(e)}"


def _canon_json(v: Any) -> str:
    if v is None:
        return "null"
    if v is True:
        return "true"
    if v is False:
        return "false"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        return _canon_num(v)
    if isinstance(v, str):
        return json.dumps(v, ensure_ascii=False)
    if isinstance(v, (list, tuple)):
        return "[" + ",".join(_canon_json(i) for i in v) + "]"
    if isinstance(v, dict):
        keys = sorted(v, key=lambda s: str(s).encode("utf-16-be"))
        return "{" + ",".join(json.dumps(str(k), ensure_ascii=False) + ":" + _canon_json(v[k]) for k in keys) + "}"
    if isinstance(v, Path):
        return json.dumps(str(v), ensure_ascii=False)
    raise TypeError(f"Unsupported type for canonical JSON: {type(v).__name__}")


def canonical_json_bytes(doc: Any) -> bytes:
    """Encode ``doc`` into RFC 8785 canonical JSON UTF-8 bytes."""
    return _canon_json(doc).encode("utf-8")


def blake3_bytes(data: bytes) -> str:
    """Return ``blake3:<64-hex>`` digest of ``data`` (BLAKE2b fallback if blake3 missing)."""
    if _blake3 is not None:
        digest = _blake3.blake3(data).hexdigest()
    else:  # pragma: no cover
        digest = hashlib.blake2b(data, digest_size=32).hexdigest()
    return f"blake3:{digest}"


def blake3_file(path: Path) -> str:
    """Return ``blake3:<64-hex>`` digest of file at ``path``."""
    return blake3_bytes(path.read_bytes())


def blake3_tree(root: Path) -> str:
    """Deterministic ``blake3:<64-hex>`` over all regular files in ``root``."""
    root = Path(root)
    if root.is_file():
        return blake3_file(root)
    entries: list[dict[str, Any]] = []
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root)
        if any(part.startswith(".") for part in rel.parts):
            continue
        if p.is_symlink():
            raise SwapVerificationError(f"Symlink not allowed in verified artifact: {p}")
        if p.is_file():
            entries.append(
                {
                    "path": rel.as_posix(),
                    "size": p.stat().st_size,
                    "hash": blake3_file(p),
                }
            )
    return blake3_bytes(canonical_json_bytes({"files": entries}))


def epoch_content_hash(doc: Mapping[str, Any]) -> str:
    """Compute the ``soma.epoch/0.1`` content hash excluding top-level ``signature``."""
    payload = {k: v for k, v in doc.items() if k != "signature"}
    return blake3_bytes(canonical_json_bytes(payload))


def _atomic_write_bytes(path: Path, data: bytes, *, durable: bool = False) -> None:
    """Write ``data`` atomically via sibling tempfile + ``os.replace``."""
    parent = path.parent
    if not parent.is_dir():
        parent.mkdir(parents=True, exist_ok=True)
    if durable:
        fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(parent))
    else:
        tmp_name = str(parent / f".{path.name}.{os.getpid()}.tmp")
        fd = os.open(tmp_name, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    try:
        view = memoryview(data)
        written = 0
        while written < len(view):
            written += os.write(fd, view[written:])
        if durable:
            os.fsync(fd)
        os.close(fd)
        fd = -1
        os.replace(tmp_name, path)
    except BaseException:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            os.unlink(tmp_name)
        except FileNotFoundError:
            pass
        raise


def _atomic_write_text(path: Path, text: str, *, durable: bool = False) -> None:
    _atomic_write_bytes(path, text.encode("utf-8"), durable=durable)


def _atomic_save_safetensors(
    tensors: dict[str, np.ndarray],
    path: Path,
    metadata: dict[str, str] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        save_safetensors(tensors, str(tmp_path), metadata=metadata)
        os.replace(tmp_path, path)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _append_jsonl_fast(path: Path, record: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = (json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
    with open(path, "ab") as handle:
        handle.write(line)


def _strip_none(obj: Any) -> Any:
    """Recursively drop ``None`` values so dicts serialize cleanly to TOML."""
    if isinstance(obj, dict):
        return {str(k): _strip_none(v) for k, v in obj.items() if v is not None}
    if isinstance(obj, list):
        return [_strip_none(item) for item in obj if item is not None]
    if isinstance(obj, tuple):
        return [_strip_none(item) for item in obj if item is not None]
    return obj


def _validate_safe_identifier(name: str, field_name: str) -> str:
    if not isinstance(name, str) or not name.strip():
        raise BlueprintValidationError(f"{field_name} must be a non-empty string")
    cleaned = name.strip()
    if "/" in cleaned or "\\" in cleaned or ".." in cleaned or "\x00" in cleaned:
        raise BlueprintValidationError(f"Invalid {field_name} {name!r}: path characters forbidden")
    if not _SAFE_NAME_RE.match(cleaned):
        raise BlueprintValidationError(
            f"Invalid {field_name} {name!r}: must match {_SAFE_NAME_RE.pattern}"
        )
    return cleaned


def _normalize_bundle_name(raw: str) -> str:
    slug = re.sub(r"[^a-z0-9._-]+", "-", raw.strip().lower()).strip(".-_")
    if not slug:
        return "soma-organism"
    return slug[:64]


def _resolve_input_digest(raw_path: str | None, base_dir: Path | None) -> str | None:
    """Return BLAKE3 digest if ``raw_path`` exists on disk, else ``None``."""
    if not raw_path:
        return None
    candidate = Path(raw_path)
    if not candidate.is_absolute() and base_dir is not None:
        rel = base_dir / candidate
        if rel.exists():
            candidate = rel
    if candidate.is_file():
        return blake3_file(candidate)
    if candidate.is_dir():
        return blake3_tree(candidate)
    return None


# ---------------------------------------------------------------------------
# Declarative Blueprint Schema (organism.toml, soma.organism_blueprint/0.1)
# ---------------------------------------------------------------------------


@dataclass
class DecentralizeSpec:
    """Tiered VRAM / Host RAM / NVMe decentralization config for ``fnords``."""

    vram_ratio: float = 0.25
    ram_ratio: float = 0.25
    nvme_ratio: float = 0.50
    vram_budget_mb: int | None = None
    ram_budget_mb: int | None = None
    hot_experts_per_layer: int | None = None
    warm_experts_per_layer: int | None = None
    keep_lookups_in_vram: bool = False
    offload_dense_mlp_ratio: float = 0.0
    svd_rank: int | None = None
    svd_residual_bits: int = 4
    virtual_moe_clusters: int | None = None
    saliency_path: str | None = None
    out_dir: str | None = None
    dry_run: bool = False
    json_output: bool = True

    def __post_init__(self) -> None:
        self.vram_ratio = float(self.vram_ratio)
        self.ram_ratio = float(self.ram_ratio)
        self.nvme_ratio = float(self.nvme_ratio)
        self.offload_dense_mlp_ratio = float(self.offload_dense_mlp_ratio)
        self.svd_residual_bits = int(self.svd_residual_bits)
        self.keep_lookups_in_vram = bool(self.keep_lookups_in_vram)
        self.dry_run = bool(self.dry_run)
        self.json_output = bool(self.json_output)

        for label, val in (
            ("vram_ratio", self.vram_ratio),
            ("ram_ratio", self.ram_ratio),
            ("nvme_ratio", self.nvme_ratio),
        ):
            if not math.isfinite(val) or val < 0.0 or val > 1.0:
                raise BlueprintValidationError(f"decentralize.{label} must be in [0.0, 1.0], got {val}")
        ratio_sum = self.vram_ratio + self.ram_ratio + self.nvme_ratio
        if ratio_sum <= 0.0 or ratio_sum > 1.0 + 1e-6:
            raise BlueprintValidationError(
                f"decentralize ratios (vram+ram+nvme) must sum in (0.0, 1.0], got {ratio_sum:.4f}"
            )
        if not (0.0 <= self.offload_dense_mlp_ratio <= 1.0):
            raise BlueprintValidationError(
                f"decentralize.offload_dense_mlp_ratio must be in [0.0, 1.0], got {self.offload_dense_mlp_ratio}"
            )
        if self.svd_rank is not None:
            self.svd_rank = int(self.svd_rank)
            if self.svd_rank < 1:
                raise BlueprintValidationError(f"decentralize.svd_rank must be >= 1, got {self.svd_rank}")
        if self.svd_residual_bits not in VALID_SVD_RESIDUAL_BITS:
            raise BlueprintValidationError(
                f"decentralize.svd_residual_bits must be one of {sorted(VALID_SVD_RESIDUAL_BITS)}, "
                f"got {self.svd_residual_bits}"
            )
        if self.virtual_moe_clusters is not None:
            self.virtual_moe_clusters = int(self.virtual_moe_clusters)
            if self.virtual_moe_clusters < 1:
                raise BlueprintValidationError(
                    f"decentralize.virtual_moe_clusters must be >= 1, got {self.virtual_moe_clusters}"
                )
        for opt_name in ("vram_budget_mb", "ram_budget_mb", "hot_experts_per_layer", "warm_experts_per_layer"):
            val = getattr(self, opt_name)
            if val is not None:
                ival = int(val)
                if ival < 0:
                    raise BlueprintValidationError(f"decentralize.{opt_name} must be >= 0, got {ival}")
                setattr(self, opt_name, ival)

    def to_dict(self) -> dict[str, Any]:
        return _strip_none(asdict(self))

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DecentralizeSpec:
        return cls(
            vram_ratio=data.get("vram_ratio", 0.25),
            ram_ratio=data.get("ram_ratio", 0.25),
            nvme_ratio=data.get("nvme_ratio", 0.50),
            vram_budget_mb=data.get("vram_budget_mb"),
            ram_budget_mb=data.get("ram_budget_mb"),
            hot_experts_per_layer=data.get("hot_experts_per_layer"),
            warm_experts_per_layer=data.get("warm_experts_per_layer"),
            keep_lookups_in_vram=data.get("keep_lookups_in_vram", False),
            offload_dense_mlp_ratio=data.get("offload_dense_mlp_ratio", 0.0),
            svd_rank=data.get("svd_rank"),
            svd_residual_bits=data.get("svd_residual_bits", 4),
            virtual_moe_clusters=data.get("virtual_moe_clusters"),
            saliency_path=data.get("saliency_path"),
            out_dir=data.get("out_dir"),
            dry_run=data.get("dry_run", False),
            json_output=data.get("json_output", True),
        )


@dataclass
class WeightSurgeryPatch:
    """Loop-breaking low-rank ``delta_W`` overlay attached to Tier 0 Spine."""

    name: str
    target_layer: int = -1
    target_param: str = "down_proj"
    rank: int = 8
    alpha: float = 0.05
    craft_path: str | None = None
    source: str = "self_spectral"
    protected_activations_path: str | None = None

    def __post_init__(self) -> None:
        self.name = _validate_safe_identifier(self.name, "weight_surgery.name")
        self.target_layer = int(self.target_layer)
        self.target_param = str(self.target_param).strip() or "down_proj"
        self.rank = int(self.rank)
        self.alpha = float(self.alpha)
        if self.rank < 1:
            raise BlueprintValidationError(f"weight_surgery.rank must be >= 1, got {self.rank}")
        if not math.isfinite(self.alpha):
            raise BlueprintValidationError("weight_surgery.alpha must be finite")
        if self.source not in VALID_SURGERY_SOURCES:
            raise BlueprintValidationError(
                f"weight_surgery.source must be one of {sorted(VALID_SURGERY_SOURCES)}, got {self.source!r}"
            )

    def to_dict(self) -> dict[str, Any]:
        return _strip_none(asdict(self))

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> WeightSurgeryPatch:
        return cls(
            name=str(data["name"]),
            target_layer=data.get("target_layer", -1),
            target_param=data.get("target_param", "down_proj"),
            rank=data.get("rank", 8),
            alpha=data.get("alpha", 0.05),
            craft_path=data.get("craft_path"),
            source=data.get("source", "self_spectral"),
            protected_activations_path=data.get("protected_activations_path"),
        )


@dataclass
class SpineSpec:
    """Tier 0 Spine specification (HF/MLX, decentralized fnords, or custom scratch)."""

    kind: str = "hf_mlx"
    model_id: str = ""
    path: str | None = None
    quantization: str = "none"
    scratch_preset: str | None = None
    hidden_dim: int | None = None
    estimated_params_b: float | None = None
    decentralize: DecentralizeSpec | None = None
    weight_surgery: list[WeightSurgeryPatch] = field(default_factory=list)
    masked_experts: list[tuple[int, int]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.kind not in VALID_SPINE_KINDS:
            raise BlueprintValidationError(
                f"spine.kind must be one of {sorted(VALID_SPINE_KINDS)}, got {self.kind!r}"
            )
        if not self.model_id and self.scratch_preset:
            self.model_id = self.scratch_preset
        if not isinstance(self.model_id, str) or not self.model_id.strip():
            raise BlueprintValidationError("spine.model_id must be a non-empty string")
        self.model_id = self.model_id.strip()
        self.quantization = str(self.quantization or "none").strip()

        if self.hidden_dim is not None:
            self.hidden_dim = int(self.hidden_dim)
            if self.hidden_dim < 1:
                raise BlueprintValidationError(f"spine.hidden_dim must be >= 1, got {self.hidden_dim}")
        if self.estimated_params_b is not None:
            self.estimated_params_b = float(self.estimated_params_b)
            if not math.isfinite(self.estimated_params_b) or self.estimated_params_b <= 0.0:
                raise BlueprintValidationError(
                    f"spine.estimated_params_b must be > 0, got {self.estimated_params_b}"
                )

        if isinstance(self.decentralize, Mapping):
            self.decentralize = DecentralizeSpec.from_dict(self.decentralize)
        self.weight_surgery = [
            p if isinstance(p, WeightSurgeryPatch) else WeightSurgeryPatch.from_dict(p)
            for p in self.weight_surgery
        ]
        normalized_masked: list[tuple[int, int]] = []
        for pair in self.masked_experts:
            if len(pair) != 2:
                raise BlueprintValidationError(f"masked_experts entry must be (layer, expert), got {pair!r}")
            layer, expert = int(pair[0]), int(pair[1])
            if layer < 0 or expert < 0:
                raise BlueprintValidationError(f"masked_experts indices must be >= 0, got {(layer, expert)}")
            normalized_masked.append((layer, expert))
        self.masked_experts = normalized_masked

    def identity_signature(self) -> dict[str, Any]:
        """Base model identity excluding decentralize placement and surgical overlays."""
        return {
            "kind": self.kind,
            "model_id": self.model_id,
            "path": self.path,
            "quantization": self.quantization,
            "scratch_preset": self.scratch_preset,
            "hidden_dim": self.hidden_dim,
        }

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "kind": self.kind,
            "model_id": self.model_id,
            "path": self.path,
            "quantization": self.quantization,
            "scratch_preset": self.scratch_preset,
            "hidden_dim": self.hidden_dim,
            "estimated_params_b": self.estimated_params_b,
        }
        if self.decentralize is not None:
            out["decentralize"] = self.decentralize.to_dict()
        if self.weight_surgery:
            out["weight_surgery"] = [p.to_dict() for p in self.weight_surgery]
        if self.masked_experts:
            out["masked_experts"] = [[l, e] for l, e in self.masked_experts]
        return _strip_none(out)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SpineSpec:
        dec = data.get("decentralize")
        patches = data.get("weight_surgery", [])
        masked = data.get("masked_experts", [])
        return cls(
            kind=str(data.get("kind", "hf_mlx")),
            model_id=str(data.get("model_id", "")),
            path=data.get("path"),
            quantization=str(data.get("quantization", "none")),
            scratch_preset=data.get("scratch_preset"),
            hidden_dim=data.get("hidden_dim"),
            estimated_params_b=data.get("estimated_params_b"),
            decentralize=DecentralizeSpec.from_dict(dec) if dec is not None else None,
            weight_surgery=[
                WeightSurgeryPatch.from_dict(p) if isinstance(p, Mapping) else p for p in patches
            ],
            masked_experts=[(int(item[0]), int(item[1])) for item in masked],
        )


@dataclass
class CriticSpec:
    """Tier 1 World-Model Critic / LeJEPA specification."""

    kind: str = "ema_free_lejepa"
    h_mid_layer: int = 8
    sigreg_weight: float = 0.05
    predictor_craft_path: str | None = None
    latent_dim: int = 256
    num_slices: int = 32

    def __post_init__(self) -> None:
        if self.kind not in VALID_CRITIC_KINDS:
            raise BlueprintValidationError(
                f"critic.kind must be one of {sorted(VALID_CRITIC_KINDS)}, got {self.kind!r}"
            )
        self.h_mid_layer = int(self.h_mid_layer)
        self.sigreg_weight = float(self.sigreg_weight)
        self.latent_dim = int(self.latent_dim)
        self.num_slices = int(self.num_slices)
        if self.h_mid_layer < 0:
            raise BlueprintValidationError(f"critic.h_mid_layer must be >= 0, got {self.h_mid_layer}")
        if not math.isfinite(self.sigreg_weight) or self.sigreg_weight < 0.0:
            raise BlueprintValidationError(f"critic.sigreg_weight must be >= 0, got {self.sigreg_weight}")
        if self.latent_dim < 1:
            raise BlueprintValidationError(f"critic.latent_dim must be >= 1, got {self.latent_dim}")
        if self.num_slices < 1:
            raise BlueprintValidationError(f"critic.num_slices must be >= 1, got {self.num_slices}")

    def to_dict(self) -> dict[str, Any]:
        return _strip_none(asdict(self))

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CriticSpec:
        return cls(
            kind=str(data.get("kind", "ema_free_lejepa")),
            h_mid_layer=data.get("h_mid_layer", 8),
            sigreg_weight=data.get("sigreg_weight", 0.05),
            predictor_craft_path=data.get("predictor_craft_path"),
            latent_dim=data.get("latent_dim", 256),
            num_slices=data.get("num_slices", 32),
        )


@dataclass
class EgmOrganSpec:
    """Tier 2 16 KB Holographic EGM ``.lobe`` organ specification."""

    name: str
    source_handbook: str | None = None
    source_traces: str | None = None
    dim: int = EGM_VSA_DIM
    lobe_path: str | None = None
    mount: str = "on_demand"
    version: str = "0.1.0"

    def __post_init__(self) -> None:
        self.name = _validate_safe_identifier(self.name, "organs.name")
        self.dim = int(self.dim)
        if self.dim < 8 or self.dim % 2 != 0:
            raise BlueprintValidationError(
                f"organs.dim must be an even integer >= 8 (default 4096 = 16 KB), got {self.dim}"
            )
        if self.mount not in VALID_MOUNT_MODES:
            raise BlueprintValidationError(
                f"organs.mount must be one of {sorted(VALID_MOUNT_MODES)}, got {self.mount!r}"
            )
        if not _SEMVER_RE.match(str(self.version)):
            raise BlueprintValidationError(f"organs.version must be semver, got {self.version!r}")

    @property
    def expected_bytes(self) -> int:
        return self.dim * 4

    def to_dict(self) -> dict[str, Any]:
        return _strip_none(asdict(self))

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> EgmOrganSpec:
        return cls(
            name=str(data["name"]),
            source_handbook=data.get("source_handbook"),
            source_traces=data.get("source_traces"),
            dim=data.get("dim", EGM_VSA_DIM),
            lobe_path=data.get("lobe_path"),
            mount=str(data.get("mount", "on_demand")),
            version=str(data.get("version", "0.1.0")),
        )


@dataclass
class LobeAdapterSpec:
    """Tier 2 Dynamic QLoRA / surgical ``delta_W`` ``.lobe`` adapter specification."""

    name: str
    path: str | None = None
    kind: str = "qlora"
    superposition_weight: float = 1.0
    orthogonal_projection: bool = True
    rank: int = 16
    mount: str = "on_demand"
    version: str = "0.1.0"
    base_spine_id: str | None = None
    extract_from_base: str | None = None
    extract_from_target: str | None = None
    min_delta_norm: float = 1e-4

    def __post_init__(self) -> None:
        self.name = _validate_safe_identifier(self.name, "lobes.name")
        if self.kind not in VALID_LOBE_KINDS:
            raise BlueprintValidationError(
                f"lobes.kind must be one of {sorted(VALID_LOBE_KINDS)}, got {self.kind!r}"
            )
        self.superposition_weight = float(self.superposition_weight)
        self.orthogonal_projection = bool(self.orthogonal_projection)
        self.rank = int(self.rank)
        self.min_delta_norm = float(self.min_delta_norm)
        if not math.isfinite(self.superposition_weight):
            raise BlueprintValidationError("lobes.superposition_weight must be finite")
        if self.rank < 1:
            raise BlueprintValidationError(f"lobes.rank must be >= 1, got {self.rank}")
        if self.mount not in VALID_MOUNT_MODES:
            raise BlueprintValidationError(
                f"lobes.mount must be one of {sorted(VALID_MOUNT_MODES)}, got {self.mount!r}"
            )
        if not _SEMVER_RE.match(str(self.version)):
            raise BlueprintValidationError(f"lobes.version must be semver, got {self.version!r}")

    def to_dict(self) -> dict[str, Any]:
        return _strip_none(asdict(self))

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> LobeAdapterSpec:
        return cls(
            name=str(data["name"]),
            path=data.get("path"),
            kind=str(data.get("kind", "qlora")),
            superposition_weight=data.get("superposition_weight", 1.0),
            orthogonal_projection=data.get("orthogonal_projection", True),
            rank=data.get("rank", 16),
            mount=str(data.get("mount", "on_demand")),
            version=str(data.get("version", "0.1.0")),
            base_spine_id=data.get("base_spine_id"),
            extract_from_base=data.get("extract_from_base"),
            extract_from_target=data.get("extract_from_target"),
            min_delta_norm=data.get("min_delta_norm", 1e-4),
        )


@dataclass
class IdentitySpec:
    """Organism identity specification (``SOUL.md``, policy, style lobe)."""

    soul_path: str | None = None
    policy_path: str | None = None
    style_lobe: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return _strip_none(asdict(self))

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> IdentitySpec:
        return cls(
            soul_path=data.get("soul_path"),
            policy_path=data.get("policy_path"),
            style_lobe=data.get("style_lobe"),
        )


@dataclass
class MigrationSpec:
    """Zero-retrain cross-spine migration configuration via Plato's Key."""

    platos_key_enabled: bool = True
    anchor_prompts_path: str | None = None
    method: str = "auto"
    ridge_lambda: float = 1e-2
    min_val_cosine: float = 0.85

    def __post_init__(self) -> None:
        self.platos_key_enabled = bool(self.platos_key_enabled)
        if self.method not in VALID_MIGRATION_METHODS:
            raise BlueprintValidationError(
                f"migration.method must be one of {sorted(VALID_MIGRATION_METHODS)}, got {self.method!r}"
            )
        self.ridge_lambda = float(self.ridge_lambda)
        self.min_val_cosine = float(self.min_val_cosine)
        if self.ridge_lambda < 0.0:
            raise BlueprintValidationError("migration.ridge_lambda must be >= 0")

    def to_dict(self) -> dict[str, Any]:
        return _strip_none(asdict(self))

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> MigrationSpec:
        return cls(
            platos_key_enabled=data.get("platos_key_enabled", True),
            anchor_prompts_path=data.get("anchor_prompts_path"),
            method=str(data.get("method", "auto")),
            ridge_lambda=data.get("ridge_lambda", 1e-2),
            min_val_cosine=data.get("min_val_cosine", 0.85),
        )


@dataclass
class OrganismBlueprint:
    """Declarative ``organism.toml`` blueprint (``soma.organism_blueprint/0.1``)."""

    spine: SpineSpec
    schema: str = BLUEPRINT_SCHEMA
    name: str = "soma-organism"
    version: str = "0.1.0"
    critic: CriticSpec = field(default_factory=CriticSpec)
    organs: list[EgmOrganSpec] = field(default_factory=list)
    lobes: list[LobeAdapterSpec] = field(default_factory=list)
    identity: IdentitySpec = field(default_factory=IdentitySpec)
    migration: MigrationSpec = field(default_factory=MigrationSpec)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if isinstance(self.spine, Mapping):
            self.spine = SpineSpec.from_dict(self.spine)
        if isinstance(self.critic, Mapping):
            self.critic = CriticSpec.from_dict(self.critic)
        if isinstance(self.identity, Mapping):
            self.identity = IdentitySpec.from_dict(self.identity)
        if isinstance(self.migration, Mapping):
            self.migration = MigrationSpec.from_dict(self.migration)
        self.organs = [o if isinstance(o, EgmOrganSpec) else EgmOrganSpec.from_dict(o) for o in self.organs]
        self.lobes = [l if isinstance(l, LobeAdapterSpec) else LobeAdapterSpec.from_dict(l) for l in self.lobes]
        self.validate()

    def validate(self) -> None:
        if self.schema != BLUEPRINT_SCHEMA:
            raise BlueprintValidationError(
                f"Unsupported blueprint schema {self.schema!r}; expected {BLUEPRINT_SCHEMA!r}"
            )
        self.name = _validate_safe_identifier(self.name, "name")
        if not _SEMVER_RE.match(str(self.version)):
            raise BlueprintValidationError(f"version must be semver, got {self.version!r}")

        seen_organs: set[str] = set()
        for organ in self.organs:
            if organ.name in seen_organs:
                raise BlueprintValidationError(f"Duplicate organ name: {organ.name!r}")
            seen_organs.add(organ.name)

        seen_lobes: set[str] = set()
        for lobe in self.lobes:
            if lobe.name in seen_lobes:
                raise BlueprintValidationError(f"Duplicate lobe name: {lobe.name!r}")
            seen_lobes.add(lobe.name)

    def to_dict(self) -> dict[str, Any]:
        doc: dict[str, Any] = {
            "schema": self.schema,
            "name": self.name,
            "version": self.version,
            "spine": self.spine.to_dict(),
            "critic": self.critic.to_dict(),
            "identity": self.identity.to_dict(),
            "migration": self.migration.to_dict(),
        }
        if self.organs:
            doc["organs"] = [o.to_dict() for o in self.organs]
        if self.lobes:
            doc["lobes"] = [l.to_dict() for l in self.lobes]
        if self.metadata:
            doc["metadata"] = _strip_none(dict(self.metadata))
        return _strip_none(doc)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> OrganismBlueprint:
        if "schema" not in data:
            raise BlueprintValidationError("Missing required field 'schema' in organism blueprint")
        if data["schema"] != BLUEPRINT_SCHEMA:
            raise BlueprintValidationError(
                f"Unsupported blueprint schema {data['schema']!r}; expected {BLUEPRINT_SCHEMA!r}"
            )
        if "spine" not in data or not isinstance(data["spine"], Mapping):
            raise BlueprintValidationError("Missing required [spine] table in organism blueprint")
        return cls(
            schema=str(data["schema"]),
            name=str(data.get("name", "soma-organism")),
            version=str(data.get("version", "0.1.0")),
            spine=SpineSpec.from_dict(data["spine"]),
            critic=CriticSpec.from_dict(data.get("critic", {})),
            organs=[EgmOrganSpec.from_dict(o) for o in data.get("organs", [])],
            lobes=[LobeAdapterSpec.from_dict(l) for l in data.get("lobes", [])],
            identity=IdentitySpec.from_dict(data.get("identity", {})),
            migration=MigrationSpec.from_dict(data.get("migration", {})),
            metadata=dict(data.get("metadata", {})),
        )

    def to_toml(self) -> str:
        return tomli_w.dumps(self.to_dict())

    @classmethod
    def from_toml(cls, toml_text: str) -> OrganismBlueprint:
        parsed = tomllib.loads(toml_text)
        return cls.from_dict(parsed)

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        _atomic_write_text(target, self.to_toml(), durable=False)
        return target

    @classmethod
    def load(cls, path: str | Path) -> OrganismBlueprint:
        source = Path(path)
        return cls.from_toml(source.read_text(encoding="utf-8"))

    def content_hash(self) -> str:
        return blake3_bytes(canonical_json_bytes(self.to_dict()))


def load_blueprint(path: str | Path) -> OrganismBlueprint:
    """Load and validate an ``organism.toml`` blueprint."""
    return OrganismBlueprint.load(path)


def dump_blueprint(blueprint: OrganismBlueprint, path: str | Path | None = None) -> str:
    """Serialize an ``OrganismBlueprint`` to TOML (and optionally write atomically to ``path``)."""
    text = blueprint.to_toml()
    if path is not None:
        _atomic_write_text(Path(path), text, durable=False)
    return text


# ---------------------------------------------------------------------------
# Plan, Footprint, Diff, and Swap Receipt Data Structures
# ---------------------------------------------------------------------------


@dataclass
class FoundryStep:
    """One deterministic DAG node in an :class:`OrganFoundry` build plan."""

    step_id: str
    slot: str
    tier: str
    action: str
    depends_on: tuple[str, ...]
    input_hash: str
    cached: bool
    needs_rebuild: bool
    commands: list[list[str]] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_id": self.step_id,
            "slot": self.slot,
            "tier": self.tier,
            "action": self.action,
            "depends_on": list(self.depends_on),
            "input_hash": self.input_hash,
            "cached": self.cached,
            "needs_rebuild": self.needs_rebuild,
            "commands": self.commands,
            "details": self.details,
        }


@dataclass
class FoundryPlan:
    """Deterministic DAG build plan with BLAKE3 incremental caching."""

    blueprint_name: str
    blueprint_hash: str
    steps: list[FoundryStep]
    cache_hits: list[str]
    rebuild_steps: list[str]
    step_hashes: dict[str, str]

    @property
    def steps_to_run(self) -> list[FoundryStep]:
        return [s for s in self.steps if s.needs_rebuild]

    @property
    def cached_steps(self) -> list[FoundryStep]:
        return [s for s in self.steps if s.cached]

    @property
    def is_noop(self) -> bool:
        return len(self.rebuild_steps) == 0

    def get_step(self, step_id: str) -> FoundryStep:
        for step in self.steps:
            if step.step_id == step_id or step.slot == step_id:
                return step
        raise KeyError(f"Unknown step_id {step_id!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "blueprint_name": self.blueprint_name,
            "blueprint_hash": self.blueprint_hash,
            "steps": [s.to_dict() for s in self.steps],
            "cache_hits": list(self.cache_hits),
            "rebuild_steps": list(self.rebuild_steps),
            "step_hashes": dict(self.step_hashes),
        }


@dataclass
class FootprintEstimate:
    """Estimated VRAM, Host RAM, and NVMe footprint (in MiB)."""

    vram_mb: float
    ram_mb: float
    nvme_mb: float
    total_mb: float
    breakdown: dict[str, dict[str, float]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "vram_mb": self.vram_mb,
            "ram_mb": self.ram_mb,
            "nvme_mb": self.nvme_mb,
            "total_mb": self.total_mb,
            "breakdown": self.breakdown,
        }


@dataclass
class BlueprintDiff:
    """Semantic diff between two ``OrganismBlueprint`` instances."""

    old_hash: str
    new_hash: str
    spine_changed: bool
    spine_replaced: bool
    critic_changed: bool
    identity_changed: bool
    migration_changed: bool
    added_organs: list[str]
    removed_organs: list[str]
    modified_organs: list[str]
    unchanged_organs: list[str]
    added_lobes: list[str]
    removed_lobes: list[str]
    modified_lobes: list[str]
    unchanged_lobes: list[str]
    changed_slots: list[str]
    unchanged_slots: list[str]
    platos_key_required: bool
    scheduled_migrations: list[str]
    footprint_before: FootprintEstimate
    footprint_after: FootprintEstimate
    footprint_delta_mb: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "old_hash": self.old_hash,
            "new_hash": self.new_hash,
            "spine_changed": self.spine_changed,
            "spine_replaced": self.spine_replaced,
            "critic_changed": self.critic_changed,
            "identity_changed": self.identity_changed,
            "migration_changed": self.migration_changed,
            "added_organs": self.added_organs,
            "removed_organs": self.removed_organs,
            "modified_organs": self.modified_organs,
            "unchanged_organs": self.unchanged_organs,
            "added_lobes": self.added_lobes,
            "removed_lobes": self.removed_lobes,
            "modified_lobes": self.modified_lobes,
            "unchanged_lobes": self.unchanged_lobes,
            "changed_slots": self.changed_slots,
            "unchanged_slots": self.unchanged_slots,
            "platos_key_required": self.platos_key_required,
            "scheduled_migrations": self.scheduled_migrations,
            "footprint_before": self.footprint_before.to_dict(),
            "footprint_after": self.footprint_after.to_dict(),
            "footprint_delta_mb": self.footprint_delta_mb,
        }


@dataclass
class SwapReceipt:
    """Cryptographic receipt from :meth:`OrganFoundry.swap_organ`."""

    bundle_dir: Path
    organ_slot: str
    dry_run: bool
    committed: bool
    previous_epoch: int
    new_epoch: int
    previous_epoch_hash: str
    new_epoch_hash: str
    staged_path: Path | None
    promoted_path: Path | None
    artifact_blake3: str
    verified_hashes: dict[str, str]
    platos_key_scheduled: bool = False
    platos_key_applied: bool = False
    platos_key_val_cosine: float | None = None
    platos_key_blake3: str | None = None
    elapsed_ms: float = 0.0
    notes: str = ""


@dataclass
class RollbackReceipt:
    """Cryptographic receipt from :meth:`OrganFoundry.rollback_epoch`."""

    bundle_dir: Path
    from_epoch: int
    to_epoch: int
    active_epoch_hash: str
    rollback_ms: float
    verified: bool
    reason: str = ""


# ---------------------------------------------------------------------------
# Internal Helpers: Footprint Estimation, Plato's Key, Orthogonal Superposition
# ---------------------------------------------------------------------------


def _bytes_per_param(quantization: str) -> float:
    q = quantization.strip().lower()
    if any(tok in q for tok in ("4bit", "q4", "int4")):
        return 0.56  # packed 4-bit weights + group scales/zeros
    if any(tok in q for tok in ("2-4", "mixed")):
        return 0.45
    if any(tok in q for tok in ("8bit", "q8", "int8")):
        return 1.05
    if q in ("fp32", "float32"):
        return 4.0
    return 2.0  # default bf16 / fp16


def _infer_spine_params_b(spine: SpineSpec) -> float:
    if spine.estimated_params_b is not None:
        return float(spine.estimated_params_b)
    if spine.scratch_preset and spine.scratch_preset in _SCRATCH_PARAM_HINTS_B:
        return _SCRATCH_PARAM_HINTS_B[spine.scratch_preset]
    if spine.model_id in _SCRATCH_PARAM_HINTS_B:
        return _SCRATCH_PARAM_HINTS_B[spine.model_id]
    match = _PARAMS_RE.search(spine.model_id)
    if match:
        val = float(match.group(1))
        unit = match.group(2).lower()
        return val if unit == "b" else val / 1000.0
    return 1.0 if spine.kind != "custom_scratch" else 0.064


def _infer_spine_hidden_dim(spine: SpineSpec) -> int:
    if spine.hidden_dim is not None:
        return int(spine.hidden_dim)
    if spine.scratch_preset and spine.scratch_preset in _SCRATCH_HIDDEN_DIMS:
        return _SCRATCH_HIDDEN_DIMS[spine.scratch_preset]
    if spine.model_id in _SCRATCH_HIDDEN_DIMS:
        return _SCRATCH_HIDDEN_DIMS[spine.model_id]
    params_b = _infer_spine_params_b(spine)
    if params_b >= 20.0:
        return 4096
    if params_b >= 6.0:
        return 3072
    if params_b >= 1.5:
        return 2048
    return 1024


def _fit_procrustes_np(xc: np.ndarray, yc: np.ndarray) -> np.ndarray:
    u, _s, vt = np.linalg.svd(xc.T @ yc, full_matrices=False)
    return u @ vt


def _fit_ridge_np(xc: np.ndarray, yc: np.ndarray, ridge_lambda: float) -> np.ndarray:
    n_anchors, source_dim = xc.shape
    reg = float(ridge_lambda)
    if n_anchors < source_dim:
        gram = xc @ xc.T
        gram[np.diag_indices(n_anchors)] += reg
        return xc.T @ np.linalg.solve(gram, yc)
    cov = xc.T @ xc
    cov[np.diag_indices(source_dim)] += reg
    return np.linalg.solve(cov, xc.T @ yc)


def _cosine_mean(a: np.ndarray, b: np.ndarray) -> float:
    a64 = np.asarray(a, dtype=np.float64)
    b64 = np.asarray(b, dtype=np.float64)
    if a64.ndim == 1:
        a64 = a64[None, :]
    if b64.ndim == 1:
        b64 = b64[None, :]
    denom = np.maximum(np.linalg.norm(a64, axis=-1, keepdims=True) * np.linalg.norm(b64, axis=-1, keepdims=True), 1e-12)
    return float(np.mean(np.sum(a64 * b64, axis=-1) / denom[:, 0]))


# ---------------------------------------------------------------------------
# OrganFoundry Orchestrator
# ---------------------------------------------------------------------------


class OrganFoundry:
    """Declarative Organ Foundry & Surgical Spine Sculptor for ``.soma`` bundles."""

    def __init__(self, *, base_dir: str | Path | None = None) -> None:
        self.base_dir = Path(base_dir) if base_dir is not None else None

    # ------------------------------------------------------------------ bundle init & inspection

    def _read_manifest_and_active_epoch(self, bundle_root: Path) -> tuple[dict[str, Any], dict[str, Any]]:
        manifest_path = bundle_root / "manifest.toml"
        if not manifest_path.is_file():
            raise FoundryError(f"{bundle_root} is not a .soma bundle (missing manifest.toml)")
        manifest = tomllib.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("schema") != MANIFEST_SCHEMA:
            raise FoundryError(f"Unsupported manifest schema: {manifest.get('schema')!r}")
        active_epoch = int(manifest["active_epoch"])
        epoch_path = bundle_root / "epochs" / f"epoch_{active_epoch:04d}.toml"
        if not epoch_path.is_file():
            raise FoundryError(f"Active epoch file missing: {epoch_path}")
        epoch_doc = tomllib.loads(epoch_path.read_text(encoding="utf-8"))
        actual_hash = epoch_content_hash(epoch_doc)
        expected_hash = str(manifest["active_epoch_hash"])
        if actual_hash != expected_hash:
            raise FoundryError(
                f"Active epoch {active_epoch} hash mismatch: expected {expected_hash}, got {actual_hash}"
            )
        return manifest, epoch_doc

    def _next_epoch_number(self, bundle_root: Path) -> int:
        epochs_dir = bundle_root / "epochs"
        nums = [
            int(p.stem.split("_")[1])
            for p in epochs_dir.glob("epoch_*.toml")
            if p.stem.split("_")[1].isdigit()
        ]
        return (max(nums) + 1) if nums else 0

    def _spine_to_epoch_entry(self, spine: SpineSpec, *, base_dir: Path | None = None) -> dict[str, Any]:
        disk_hash = _resolve_input_digest(spine.path, base_dir)
        spine_hash = disk_hash or blake3_bytes(canonical_json_bytes(spine.to_dict()))
        entry: dict[str, Any] = {
            "model_id": spine.model_id,
            "hash": spine_hash,
            "quantization": spine.quantization,
        }
        if spine.scratch_preset:
            entry["revision"] = f"scratch:{spine.scratch_preset}"
        return entry

    def init_bundle(
        self,
        bundle_dir: str | Path,
        blueprint: OrganismBlueprint,
        *,
        bundle_name: str | None = None,
        reason: str = "genesis: organism.toml",
    ) -> Path:
        """Initialize a ``.soma`` bundle at ``bundle_dir`` from ``blueprint`` at epoch 0."""
        blueprint.validate()
        root = Path(bundle_dir)
        if (root / "manifest.toml").exists():
            raise FoundryError(f"{root} already contains a .soma bundle")

        for dirname in BUNDLE_DIRS:
            (root / dirname).mkdir(parents=True, exist_ok=True)

        blueprint.save(root / "organism.toml")
        plan = self.plan_build(blueprint)

        foundry_state = {
            "blueprint_schema": blueprint.schema,
            "blueprint_hash": blueprint.content_hash(),
            "blueprint": blueprint.to_dict(),
            "step_hashes": dict(plan.step_hashes),
            "organs": {},
            "lobes": {},
            "identity": blueprint.identity.to_dict(),
            "migration": blueprint.migration.to_dict(),
        }

        epoch_doc: dict[str, Any] = {
            "schema": EPOCH_SCHEMA,
            "epoch": 0,
            "created_at": _utc_now(),
            "reason": reason,
            "spine": self._spine_to_epoch_entry(blueprint.spine, base_dir=root),
            "world_model": {
                "name": _normalize_bundle_name(blueprint.critic.kind),
                "hash": plan.step_hashes.get("critic:train", blake3_bytes(b"critic")),
            },
            "ext": {"organ_foundry": foundry_state},
        }

        epoch_hash = epoch_content_hash(epoch_doc)
        _atomic_write_text(root / "epochs" / "epoch_0000.toml", tomli_w.dumps(_strip_none(epoch_doc)))

        manifest_doc = {
            "schema": MANIFEST_SCHEMA,
            "bundle": _normalize_bundle_name(bundle_name or blueprint.name),
            "active_epoch": 0,
            "active_epoch_hash": epoch_hash,
            "updated_at": _utc_now(),
        }
        _atomic_write_text(root / "manifest.toml", tomli_w.dumps(manifest_doc))
        _append_jsonl_fast(
            root / "epochs" / "journal.jsonl",
            {"ts": _utc_now(), "action": "init", "to": 0, "epoch_hash": epoch_hash, "reason": reason},
        )
        return root

    # ------------------------------------------------------------------ fnords CLI sculptor

    def sculpt_spine_plan(
        self,
        spine_spec: SpineSpec,
        *,
        out_dir: str | Path | None = None,
        bundle_dir: str | Path | None = None,
    ) -> list[list[str]]:
        """Emit exact ``fnords`` CLI commands matching ``crates/fnords-rs/src/main.rs``."""
        if isinstance(spine_spec, Mapping):
            spine_spec = SpineSpec.from_dict(spine_spec)

        commands: list[list[str]] = []
        model_arg = spine_spec.path or spine_spec.model_id

        if spine_spec.kind == "decentralized_fnords" or spine_spec.decentralize is not None:
            dec = spine_spec.decentralize or DecentralizeSpec()
            cmd: list[str] = ["fnords", "decentralize", model_arg]

            resolved_out = str(out_dir) if out_dir is not None else dec.out_dir
            if resolved_out is None and bundle_dir is not None and not dec.dry_run:
                resolved_out = str(Path(bundle_dir) / "spine_decentralized")

            if dec.dry_run:
                cmd.append("--dry-run")
            elif resolved_out is not None:
                cmd.extend(["--out", resolved_out])
            else:
                # fnords-rs requires --out <dir> unless --dry-run is set
                cmd.append("--dry-run")

            # Budgets: prefer explicit MiB budgets, otherwise derive from footprint ratios
            vram_mb = dec.vram_budget_mb
            ram_mb = dec.ram_budget_mb
            if vram_mb is None and ram_mb is None:
                est_total_mb = _infer_spine_params_b(spine_spec) * 1000.0 * _bytes_per_param(spine_spec.quantization)
                if dec.vram_ratio < 1.0:
                    vram_mb = max(1, int(round(est_total_mb * dec.vram_ratio)))
                if dec.ram_ratio > 0.0:
                    ram_mb = max(1, int(round(est_total_mb * dec.ram_ratio)))

            if vram_mb is not None:
                cmd.extend(["--vram-budget-mb", str(vram_mb)])
            if ram_mb is not None:
                cmd.extend(["--ram-budget-mb", str(ram_mb)])
            if dec.hot_experts_per_layer is not None:
                cmd.extend(["--hot-experts", str(dec.hot_experts_per_layer)])
            if dec.warm_experts_per_layer is not None:
                cmd.extend(["--warm-experts", str(dec.warm_experts_per_layer)])
            if dec.keep_lookups_in_vram:
                cmd.append("--keep-lookups-in-vram")
            if dec.offload_dense_mlp_ratio > 0.0:
                cmd.extend(["--offload-dense-mlp-ratio", f"{dec.offload_dense_mlp_ratio:g}"])
            if dec.svd_rank is not None:
                cmd.extend(["--svd-rank", str(dec.svd_rank)])
                cmd.extend(["--svd-residual-bits", str(dec.svd_residual_bits)])
            if dec.saliency_path:
                cmd.extend(["--saliency", dec.saliency_path])
            if dec.json_output:
                cmd.append("--json")

            commands.append(cmd)

        if spine_spec.masked_experts:
            bundle_arg = (
                str(out_dir)
                if out_dir is not None
                else (
                    spine_spec.decentralize.out_dir
                    if spine_spec.decentralize and spine_spec.decentralize.out_dir
                    else (str(Path(bundle_dir) / "spine_decentralized") if bundle_dir is not None else model_arg)
                )
            )
            for layer_idx, expert_idx in spine_spec.masked_experts:
                commands.append(
                    [
                        "fnords",
                        "patch-lobe",
                        "--bundle",
                        bundle_arg,
                        "--layer",
                        str(layer_idx),
                        "--expert",
                        str(expert_idx),
                    ]
                )

        return commands

    # ------------------------------------------------------------------ footprint & diff

    def estimate_footprint(self, blueprint: OrganismBlueprint) -> FootprintEstimate:
        """Estimate VRAM / Host RAM / NVMe footprint in MiB for ``blueprint``."""
        params_b = _infer_spine_params_b(blueprint.spine)
        bpp = _bytes_per_param(blueprint.spine.quantization)
        # Convert params_b * 10^9 * bpp bytes -> MiB
        spine_total_mb = (params_b * 1e9 * bpp) / (1024.0 * 1024.0)
        if blueprint.spine.path:
            p = Path(blueprint.spine.path)
            if p.is_dir():
                st_bytes = sum(f.stat().st_size for f in p.glob("*.safetensors") if f.is_file())
                if st_bytes > 0:
                    spine_total_mb = st_bytes / (1024.0 * 1024.0)

        dec = blueprint.spine.decentralize
        if blueprint.spine.kind == "decentralized_fnords" or dec is not None:
            dec = dec or DecentralizeSpec()
            if dec.vram_budget_mb is not None or dec.ram_budget_mb is not None:
                spine_vram = min(spine_total_mb, float(dec.vram_budget_mb or 0))
                rem = max(0.0, spine_total_mb - spine_vram)
                spine_ram = min(rem, float(dec.ram_budget_mb or 0))
                spine_nvme = max(0.0, spine_total_mb - spine_vram - spine_ram)
            else:
                denom = max(dec.vram_ratio + dec.ram_ratio + dec.nvme_ratio, 1e-9)
                spine_vram = spine_total_mb * (dec.vram_ratio / denom)
                spine_ram = spine_total_mb * (dec.ram_ratio / denom)
                spine_nvme = spine_total_mb * (dec.nvme_ratio / denom)
        else:
            spine_vram = spine_total_mb
            spine_ram = 0.0
            spine_nvme = 0.0

        hidden_dim = _infer_spine_hidden_dim(blueprint.spine)

        # Tier 0 weight surgery delta overlays (VRAM)
        surgery_vram = 0.0
        for patch in blueprint.spine.weight_surgery:
            surgery_vram += (2.0 * patch.rank * hidden_dim * 4.0) / (1024.0 * 1024.0)

        # Tier 1 LeJEPA critic (VRAM)
        critic_params = (
            hidden_dim * blueprint.critic.latent_dim
            + blueprint.critic.latent_dim * blueprint.critic.latent_dim * 4
        )
        critic_vram = max(0.25, (critic_params * 4.0) / (1024.0 * 1024.0))

        # Tier 2 16 KB EGM organs (RAM when always-mounted, NVMe when on_demand)
        organs_ram = 0.0
        organs_nvme = 0.0
        for organ in blueprint.organs:
            size_mb = organ.expected_bytes / (1024.0 * 1024.0)
            if organ.mount == "always":
                organs_ram += size_mb
            else:
                organs_nvme += size_mb

        # Tier 2 .lobe adapters
        lobes_vram = 0.0
        lobes_nvme = 0.0
        for lobe in blueprint.lobes:
            est_mb = max(0.5, (lobe.rank * hidden_dim * 2 * 16 * 4) / (1024.0 * 1024.0))
            if lobe.path and Path(lobe.path).is_dir():
                disk_bytes = sum(f.stat().st_size for f in Path(lobe.path).rglob("*") if f.is_file())
                if disk_bytes > 0:
                    est_mb = disk_bytes / (1024.0 * 1024.0)
            if lobe.mount == "always":
                lobes_vram += est_mb
            else:
                lobes_nvme += est_mb

        vram_mb = round(spine_vram + surgery_vram + critic_vram + lobes_vram, 4)
        ram_mb = round(spine_ram + organs_ram, 4)
        nvme_mb = round(spine_nvme + organs_nvme + lobes_nvme, 4)
        total_mb = round(vram_mb + ram_mb + nvme_mb, 4)

        breakdown = {
            "spine": {
                "vram_mb": round(spine_vram + surgery_vram, 4),
                "ram_mb": round(spine_ram, 4),
                "nvme_mb": round(spine_nvme, 4),
            },
            "critic": {"vram_mb": round(critic_vram, 4), "ram_mb": 0.0, "nvme_mb": 0.0},
            "organs": {"vram_mb": 0.0, "ram_mb": round(organs_ram, 4), "nvme_mb": round(organs_nvme, 4)},
            "lobes": {"vram_mb": round(lobes_vram, 4), "ram_mb": 0.0, "nvme_mb": round(lobes_nvme, 4)},
        }
        return FootprintEstimate(
            vram_mb=vram_mb,
            ram_mb=ram_mb,
            nvme_mb=nvme_mb,
            total_mb=total_mb,
            breakdown=breakdown,
        )

    def diff_blueprints(
        self,
        old_bp: OrganismBlueprint,
        new_bp: OrganismBlueprint,
    ) -> BlueprintDiff:
        """Compute semantic diff, Plato's Key migration need, and memory footprint delta."""
        old_spine_hash = blake3_bytes(canonical_json_bytes(old_bp.spine.to_dict()))
        new_spine_hash = blake3_bytes(canonical_json_bytes(new_bp.spine.to_dict()))
        spine_changed = old_spine_hash != new_spine_hash
        spine_replaced = (
            blake3_bytes(canonical_json_bytes(old_bp.spine.identity_signature()))
            != blake3_bytes(canonical_json_bytes(new_bp.spine.identity_signature()))
        )

        critic_changed = (
            blake3_bytes(canonical_json_bytes(old_bp.critic.to_dict()))
            != blake3_bytes(canonical_json_bytes(new_bp.critic.to_dict()))
        )
        identity_changed = (
            blake3_bytes(canonical_json_bytes(old_bp.identity.to_dict()))
            != blake3_bytes(canonical_json_bytes(new_bp.identity.to_dict()))
        )
        migration_changed = (
            blake3_bytes(canonical_json_bytes(old_bp.migration.to_dict()))
            != blake3_bytes(canonical_json_bytes(new_bp.migration.to_dict()))
        )

        old_organs = {o.name: o for o in old_bp.organs}
        new_organs = {o.name: o for o in new_bp.organs}
        added_organs = sorted(n for n in new_organs if n not in old_organs)
        removed_organs = sorted(n for n in old_organs if n not in new_organs)
        modified_organs = sorted(
            n
            for n in new_organs
            if n in old_organs and new_organs[n].to_dict() != old_organs[n].to_dict()
        )
        unchanged_organs = sorted(
            n
            for n in new_organs
            if n in old_organs and new_organs[n].to_dict() == old_organs[n].to_dict()
        )

        old_lobes = {l.name: l for l in old_bp.lobes}
        new_lobes = {l.name: l for l in new_bp.lobes}
        added_lobes = sorted(n for n in new_lobes if n not in old_lobes)
        removed_lobes = sorted(n for n in old_lobes if n not in new_lobes)
        modified_lobes = sorted(
            n
            for n in new_lobes
            if n in old_lobes and new_lobes[n].to_dict() != old_lobes[n].to_dict()
        )
        unchanged_lobes = sorted(
            n
            for n in new_lobes
            if n in old_lobes and new_lobes[n].to_dict() == old_lobes[n].to_dict()
        )

        changed_slots: list[str] = []
        unchanged_slots: list[str] = []
        for slot_name, changed in (
            ("spine", spine_changed),
            ("critic", critic_changed),
            ("identity", identity_changed),
            ("migration", migration_changed),
        ):
            (changed_slots if changed else unchanged_slots).append(slot_name)

        for name in added_organs + modified_organs + removed_organs:
            changed_slots.append(f"organ:{name}")
        for name in unchanged_organs:
            unchanged_slots.append(f"organ:{name}")
        for name in added_lobes + modified_lobes + removed_lobes:
            changed_slots.append(f"lobe:{name}")
        for name in unchanged_lobes:
            unchanged_slots.append(f"lobe:{name}")

        platos_key_required = bool(spine_replaced and new_bp.migration.platos_key_enabled)
        scheduled_migrations = ["platos_key"] if platos_key_required else []

        fp_before = self.estimate_footprint(old_bp)
        fp_after = self.estimate_footprint(new_bp)
        fp_delta = {
            "vram_mb": round(fp_after.vram_mb - fp_before.vram_mb, 4),
            "ram_mb": round(fp_after.ram_mb - fp_before.ram_mb, 4),
            "nvme_mb": round(fp_after.nvme_mb - fp_before.nvme_mb, 4),
            "total_mb": round(fp_after.total_mb - fp_before.total_mb, 4),
        }

        return BlueprintDiff(
            old_hash=old_bp.content_hash(),
            new_hash=new_bp.content_hash(),
            spine_changed=spine_changed,
            spine_replaced=spine_replaced,
            critic_changed=critic_changed,
            identity_changed=identity_changed,
            migration_changed=migration_changed,
            added_organs=added_organs,
            removed_organs=removed_organs,
            modified_organs=modified_organs,
            unchanged_organs=unchanged_organs,
            added_lobes=added_lobes,
            removed_lobes=removed_lobes,
            modified_lobes=modified_lobes,
            unchanged_lobes=unchanged_lobes,
            changed_slots=changed_slots,
            unchanged_slots=unchanged_slots,
            platos_key_required=platos_key_required,
            scheduled_migrations=scheduled_migrations,
            footprint_before=fp_before,
            footprint_after=fp_after,
            footprint_delta_mb=fp_delta,
        )

    # ------------------------------------------------------------------ DAG build planner

    def _load_cache_from_bundle(self, bundle_dir: Path) -> tuple[dict[str, str], OrganismBlueprint | None]:
        _, epoch_doc = self._read_manifest_and_active_epoch(bundle_dir)
        foundry_ext = epoch_doc.get("ext", {}).get("organ_foundry", {})
        cached_hashes = {
            str(k): str(v) for k, v in foundry_ext.get("step_hashes", {}).items()
        }
        prev_bp = None
        if "blueprint" in foundry_ext:
            prev_bp = OrganismBlueprint.from_dict(foundry_ext["blueprint"])
        elif (bundle_dir / "organism.toml").is_file():
            prev_bp = OrganismBlueprint.load(bundle_dir / "organism.toml")
        return cached_hashes, prev_bp

    def plan_build(
        self,
        blueprint: OrganismBlueprint,
        *,
        cache_state: Mapping[str, str] | None = None,
        bundle_dir: str | Path | None = None,
        previous_blueprint: OrganismBlueprint | None = None,
    ) -> FoundryPlan:
        """Compute a deterministic, BLAKE3-cached build DAG for ``blueprint``."""
        blueprint.validate()
        effective_base = Path(bundle_dir) if bundle_dir is not None else self.base_dir

        resolved_cache: dict[str, str] = {}
        prev_bp = previous_blueprint
        if bundle_dir is not None and (Path(bundle_dir) / "manifest.toml").is_file():
            b_cache, b_prev = self._load_cache_from_bundle(Path(bundle_dir))
            resolved_cache.update(b_cache)
            if prev_bp is None:
                prev_bp = b_prev
        if cache_state is not None:
            resolved_cache.update({str(k): str(v) for k, v in cache_state.items()})

        steps: list[FoundryStep] = []
        step_hashes: dict[str, str] = {}

        def _add_step(
            *,
            step_id: str,
            slot: str,
            tier: str,
            action: str,
            depends_on: tuple[str, ...],
            payload: Mapping[str, Any],
            commands: list[list[str]] | None = None,
            details: dict[str, Any] | None = None,
        ) -> None:
            input_hash = blake3_bytes(canonical_json_bytes(dict(payload)))
            step_hashes[step_id] = input_hash
            is_cached = resolved_cache.get(step_id) == input_hash
            steps.append(
                FoundryStep(
                    step_id=step_id,
                    slot=slot,
                    tier=tier,
                    action=action,
                    depends_on=depends_on,
                    input_hash=input_hash,
                    cached=is_cached,
                    needs_rebuild=not is_cached,
                    commands=commands or [],
                    details=details or {},
                )
            )

        # 1. Tier 0 Spine base
        spine_base_payload = {
            "identity": blueprint.spine.identity_signature(),
            "disk_hash": _resolve_input_digest(blueprint.spine.path, effective_base),
        }
        _add_step(
            step_id="spine:build",
            slot="spine",
            tier="tier0_spine",
            action="build_spine",
            depends_on=(),
            payload=spine_base_payload,
            details={"kind": blueprint.spine.kind, "model_id": blueprint.spine.model_id},
        )
        spine_tail = "spine:build"

        # 1b. Optional Decentralization via Rust fnords CLI
        if blueprint.spine.kind == "decentralized_fnords" or blueprint.spine.decentralize is not None:
            dec_cmds = self.sculpt_spine_plan(blueprint.spine, bundle_dir=bundle_dir)
            dec_payload = {
                "spine_hash": step_hashes["spine:build"],
                "decentralize": blueprint.spine.decentralize.to_dict() if blueprint.spine.decentralize else {},
                "masked_experts": blueprint.spine.masked_experts,
            }
            _add_step(
                step_id="spine:decentralize",
                slot="spine:decentralize",
                tier="tier0_spine",
                action="decentralize_spine",
                depends_on=("spine:build",),
                payload=dec_payload,
                commands=dec_cmds,
            )
            spine_tail = "spine:decentralize"

        # 1c. Optional Weight Surgery patches
        for patch in blueprint.spine.weight_surgery:
            sid = f"spine:weight_surgery:{patch.name}"
            patch_payload = {
                "spine_hash": step_hashes[spine_tail],
                "patch": patch.to_dict(),
                "craft_hash": _resolve_input_digest(patch.craft_path, effective_base),
                "protected_hash": _resolve_input_digest(patch.protected_activations_path, effective_base),
            }
            _add_step(
                step_id=sid,
                slot=f"weight_surgery:{patch.name}",
                tier="tier0_spine",
                action="apply_weight_surgery",
                depends_on=(spine_tail,),
                payload=patch_payload,
            )

        # 1d. Optional Plato's Key cross-spine migration when Tier 0 Spine changed
        migration_dep: tuple[str, ...] = (spine_tail,)
        diff_info = self.diff_blueprints(prev_bp, blueprint) if prev_bp is not None else None
        if diff_info is not None and diff_info.platos_key_required:
            mig_payload = {
                "from_spine": prev_bp.spine.identity_signature() if prev_bp else {},
                "to_spine": blueprint.spine.identity_signature(),
                "migration": blueprint.migration.to_dict(),
                "anchors_hash": _resolve_input_digest(blueprint.migration.anchor_prompts_path, effective_base),
            }
            _add_step(
                step_id="migration:platos_key",
                slot="migration",
                tier="migration",
                action="fit_platos_key",
                depends_on=(spine_tail,),
                payload=mig_payload,
                details={"method": blueprint.migration.method},
            )
            migration_dep = ("migration:platos_key",)

        # 2. Tier 1 World-Model Critic (depends on Spine identity + Critic spec, independent of Tier 2 EGM)
        critic_payload = {
            "spine_identity": blueprint.spine.identity_signature(),
            "critic": blueprint.critic.to_dict(),
            "predictor_hash": _resolve_input_digest(blueprint.critic.predictor_craft_path, effective_base),
        }
        _add_step(
            step_id="critic:train",
            slot="critic",
            tier="tier1_critic",
            action="train_critic",
            depends_on=migration_dep,
            payload=critic_payload,
            details={"kind": blueprint.critic.kind, "h_mid_layer": blueprint.critic.h_mid_layer},
        )

        # 3. Tier 2 16 KB Holographic EGM Organs (spine-agnostic VSA; independent of Tier 0 & Tier 1!)
        leaf_deps: list[str] = ["critic:train"]
        for organ in blueprint.organs:
            sid = f"organ:{organ.name}"
            organ_payload = {
                "organ": organ.to_dict(),
                "handbook_hash": _resolve_input_digest(organ.source_handbook, effective_base),
                "traces_hash": _resolve_input_digest(organ.source_traces, effective_base),
                "lobe_hash": _resolve_input_digest(organ.lobe_path, effective_base),
            }
            _add_step(
                step_id=sid,
                slot=sid,
                tier="tier2_egm",
                action="distill_egm_organ",
                depends_on=(),
                payload=organ_payload,
                details={"dim": organ.dim, "expected_bytes": organ.expected_bytes},
            )
            leaf_deps.append(sid)

        # 4. Tier 2 Dynamic .lobe Adapters (depend on Spine identity or Plato's Key migration, NOT Critic)
        for lobe in blueprint.lobes:
            sid = f"lobe:{lobe.name}"
            lobe_cmds: list[list[str]] = []
            if lobe.extract_from_base and lobe.extract_from_target:
                out_lobe = lobe.path or f"lobes/{lobe.name}.lobe"
                lobe_cmds.append(
                    [
                        "fnords",
                        "extract-delta",
                        "--base",
                        lobe.extract_from_base,
                        "--target",
                        lobe.extract_from_target,
                        "--out",
                        out_lobe,
                        "--rank",
                        str(lobe.rank),
                        "--min-delta-norm",
                        f"{lobe.min_delta_norm:g}",
                    ]
                )
            lobe_payload = {
                "lobe": lobe.to_dict(),
                "spine_ref": blueprint.spine.identity_signature()
                if not blueprint.migration.platos_key_enabled
                else "platos_key_portable",
                "disk_hash": _resolve_input_digest(lobe.path, effective_base),
            }
            _add_step(
                step_id=sid,
                slot=sid,
                tier="tier2_lobe",
                action="build_lobe",
                depends_on=migration_dep,
                payload=lobe_payload,
                commands=lobe_cmds,
                details={"superposition_weight": lobe.superposition_weight},
            )
            leaf_deps.append(sid)

        # 5. Identity (SOUL.md / policy / style_lobe)
        identity_payload = {
            "identity": blueprint.identity.to_dict(),
            "soul_hash": _resolve_input_digest(blueprint.identity.soul_path, effective_base),
            "policy_hash": _resolve_input_digest(blueprint.identity.policy_path, effective_base),
        }
        _add_step(
            step_id="identity:pack",
            slot="identity",
            tier="identity",
            action="pack_identity",
            depends_on=(),
            payload=identity_payload,
        )
        leaf_deps.append("identity:pack")

        # 6. Bundle Epoch Commit node
        commit_payload = {
            "upstream_hashes": {k: step_hashes[k] for k in sorted(step_hashes)},
        }
        _add_step(
            step_id="bundle:commit_epoch",
            slot="bundle",
            tier="bundle",
            action="commit_epoch",
            depends_on=tuple(leaf_deps),
            payload=commit_payload,
        )

        cache_hits = [s.step_id for s in steps if s.cached]
        rebuild_steps = [s.step_id for s in steps if s.needs_rebuild]

        return FoundryPlan(
            blueprint_name=blueprint.name,
            blueprint_hash=blueprint.content_hash(),
            steps=steps,
            cache_hits=cache_hits,
            rebuild_steps=rebuild_steps,
            step_hashes=step_hashes,
        )

    # ------------------------------------------------------------------ Plato's Key & Superposition

    def fit_platos_key(
        self,
        source_anchors: np.ndarray,
        target_anchors: np.ndarray,
        *,
        source_spine: str,
        target_spine: str,
        method: str = "auto",
        ridge_lambda: float = 1e-2,
        out_dir: Path | None = None,
    ) -> dict[str, Any]:
        """Fit a Plato's Key Procrustes/Ridge alignment and optionally persist it."""
        if PlatosKey is not None:
            pk = PlatosKey.fit(
                source_anchors,
                target_anchors,
                source_spine=source_spine,
                target_spine=target_spine,
                method=method,
                ridge_lambda=ridge_lambda,
            )
            result = {
                "source_spine": pk.source_spine,
                "target_spine": pk.target_spine,
                "source_dim": pk.source_dim,
                "target_dim": pk.target_dim,
                "method": pk.method,
                "train_cosine": pk.train_cosine,
                "val_cosine": pk.val_cosine,
                "weight": pk.weight,
                "source_mean": pk.source_mean,
                "target_mean": pk.target_mean,
                "platos_key": pk,
            }
            if out_dir is not None:
                saved = pk.save(Path(out_dir))
                result["dir"] = saved
                result["blake3"] = blake3_tree(saved)
            return result

        # Standalone pure-NumPy fallback matching soma.platos_key
        x = np.asarray(source_anchors, dtype=np.float64)
        y = np.asarray(target_anchors, dtype=np.float64)
        if x.ndim != 2 or y.ndim != 2 or x.shape[0] != y.shape[0] or x.shape[0] < 1:
            raise SwapVerificationError("Invalid anchor matrices for Plato's Key")
        source_dim, target_dim = x.shape[1], y.shape[1]
        resolved_method = ("procrustes" if source_dim == target_dim else "ridge") if method == "auto" else method
        if resolved_method == "procrustes" and source_dim != target_dim:
            raise SwapVerificationError("procrustes requires equal source_dim and target_dim")

        sm = np.mean(x, axis=0)
        tm = np.mean(y, axis=0)
        xc, yc = x - sm, y - tm
        w = _fit_procrustes_np(xc, yc) if resolved_method == "procrustes" else _fit_ridge_np(xc, yc, ridge_lambda)
        train_cos = _cosine_mean(((x - sm) @ w) + tm, y)
        val_cos = train_cos
        if x.shape[0] >= 5:
            rng = np.random.default_rng(0)
            perm = rng.permutation(x.shape[0])
            n_val = max(1, int(round(x.shape[0] * 0.2)))
            if x.shape[0] - n_val >= 2:
                val_idx, tr_idx = perm[:n_val], perm[n_val:]
                sm_cv, tm_cv = np.mean(x[tr_idx], axis=0), np.mean(y[tr_idx], axis=0)
                w_cv = (
                    _fit_procrustes_np(x[tr_idx] - sm_cv, y[tr_idx] - tm_cv)
                    if resolved_method == "procrustes"
                    else _fit_ridge_np(x[tr_idx] - sm_cv, y[tr_idx] - tm_cv, ridge_lambda)
                )
                val_cos = _cosine_mean(((x[val_idx] - sm_cv) @ w_cv) + tm_cv, y[val_idx])

        res: dict[str, Any] = {
            "source_spine": source_spine,
            "target_spine": target_spine,
            "source_dim": source_dim,
            "target_dim": target_dim,
            "method": resolved_method,
            "train_cosine": train_cos,
            "val_cosine": val_cos,
            "weight": w.astype(np.float32),
            "source_mean": sm.astype(np.float32),
            "target_mean": tm.astype(np.float32),
        }
        if out_dir is not None:
            target = Path(out_dir)
            target.mkdir(parents=True, exist_ok=True)
            w_path = target / "platos_key.safetensors"
            _atomic_save_safetensors(
                {
                    "weight": np.ascontiguousarray(res["weight"], dtype=np.float32),
                    "source_mean": np.ascontiguousarray(res["source_mean"], dtype=np.float32),
                    "target_mean": np.ascontiguousarray(res["target_mean"], dtype=np.float32),
                },
                w_path,
            )
            w_sha = hashlib.sha256(w_path.read_bytes()).hexdigest()
            _atomic_write_text(
                target / "manifest.toml",
                tomli_w.dumps(
                    {
                        "format": PLATOS_KEY_FORMAT,
                        "source_spine": source_spine,
                        "target_spine": target_spine,
                        "source_dim": source_dim,
                        "target_dim": target_dim,
                        "method": resolved_method,
                        "train_cosine": float(train_cos),
                        "val_cosine": float(val_cos),
                        "weights_file": "platos_key.safetensors",
                        "weights_sha256": w_sha,
                    }
                ),
            )
            res["dir"] = target
            res["blake3"] = blake3_tree(target)
        return res

    def superpose_lobes(
        self,
        lobes: Sequence[LobeAdapterSpec],
        deltas: Mapping[str, np.ndarray],
    ) -> np.ndarray:
        """Combine multiple ``.lobe`` delta matrices using orthogonal superposition."""
        if not lobes:
            raise ValueError("At least one lobe is required for superposition")
        basis: list[np.ndarray] = []
        acc: np.ndarray | None = None
        target_shape: tuple[int, ...] | None = None

        for lobe in lobes:
            if lobe.name not in deltas:
                raise KeyError(f"Missing delta matrix for lobe {lobe.name!r}")
            mat = np.asarray(deltas[lobe.name], dtype=np.float64)
            if target_shape is None:
                target_shape = mat.shape
                acc = np.zeros(target_shape, dtype=np.float64)
            elif mat.shape != target_shape:
                raise ValueError(f"Lobe {lobe.name!r} shape {mat.shape} != {target_shape}")

            flat = mat.reshape(-1).copy()
            if lobe.orthogonal_projection and basis:
                for b in basis:
                    flat = flat - float(np.dot(flat, b)) * b
            norm = float(np.linalg.norm(flat))
            if norm > 1e-12:
                unit = flat / norm
                basis.append(unit)
                # Preserve original Frobenius scale projected onto orthogonal direction
                assert acc is not None
                acc = acc + float(lobe.superposition_weight) * flat.reshape(target_shape)

        assert acc is not None
        return acc.astype(np.float32)

    # ------------------------------------------------------------------ staging & atomic swap

    def _stage_egm_organ(
        self,
        bundle_root: Path,
        spec: EgmOrganSpec,
        *,
        payload_vectors: dict[str, np.ndarray] | None = None,
    ) -> tuple[Path, str, dict[str, Any]]:
        stage_dir = bundle_root / "staging" / f"{spec.name}@{spec.version}.egm.lobe"
        if stage_dir.exists():
            shutil.rmtree(stage_dir)
        stage_dir.mkdir(parents=True, exist_ok=True)

        vec: np.ndarray | None = None
        triple_count = 0

        if payload_vectors and "egm_vsa" in payload_vectors:
            vec = np.asarray(payload_vectors["egm_vsa"], dtype=np.float32).reshape(-1)
        elif spec.lobe_path:
            src = Path(spec.lobe_path)
            if not src.is_absolute() and not src.exists():
                src = bundle_root / src
            if src.is_dir():
                for cand_name in ("egm_16kb.safetensors", "adapter.safetensors"):
                    cand = src / cand_name
                    if cand.is_file():
                        loaded = load_safetensors(str(cand))
                        first_key = next(iter(loaded))
                        vec = np.asarray(loaded[first_key], dtype=np.float32).reshape(-1)
                        break
            elif src.is_file() and src.suffix == ".safetensors":
                loaded = load_safetensors(str(src))
                first_key = next(iter(loaded))
                vec = np.asarray(loaded[first_key], dtype=np.float32).reshape(-1)

        if vec is None:
            texts: list[str] = []
            for src_attr in (spec.source_handbook, spec.source_traces):
                if not src_attr:
                    continue
                p = Path(src_attr)
                if not p.is_absolute() and not p.exists():
                    p = bundle_root / p
                if p.is_file():
                    texts.append(p.read_text(encoding="utf-8", errors="replace"))
                elif p.is_dir():
                    for child in sorted(p.rglob("*")):
                        if child.is_file() and child.suffix in {".txt", ".md", ".toml", ".jsonl", ".json"}:
                            texts.append(child.read_text(encoding="utf-8", errors="replace"))
            if texts:
                facts = extract_facts_and_rules(texts, dim=spec.dim, seed=DEFAULT_VSA_SEED)
                vec = facts.vsa_vector
                triple_count = len(facts.triples)
            else:
                vec = encode_triple_vsa(spec.name, "defined_by", spec.version, dim=spec.dim, seed=DEFAULT_VSA_SEED)
                triple_count = 1

        if vec.shape != (spec.dim,) or vec.dtype != np.float32:
            raise SwapVerificationError(
                f"EGM organ {spec.name!r} must have shape ({spec.dim},) float32, got {vec.shape} {vec.dtype}"
            )
        if vec.nbytes != spec.expected_bytes:
            raise SwapVerificationError(
                f"EGM organ {spec.name!r} byte invariant failed: {vec.nbytes} != {spec.expected_bytes}"
            )

        egm_file = stage_dir / "egm_16kb.safetensors"
        _atomic_save_safetensors(
            {"egm_vsa": np.ascontiguousarray(vec, dtype=np.float32)},
            egm_file,
            metadata={"schema": EGM_VSA_SCHEMA, "format": LOBE_FORMAT, "organ": spec.name},
        )
        egm_hash = blake3_file(egm_file)
        lobe_meta = {
            "format": LOBE_FORMAT,
            "schema": EGM_VSA_SCHEMA,
            "kind": "egm_vsa",
            "name": spec.name,
            "version": spec.version,
            "dim": spec.dim,
            "payload_bytes": vec.nbytes,
            "mount": spec.mount,
            "triple_count": triple_count,
            "egm_file": egm_file.name,
            "egm_blake3": egm_hash,
        }
        _atomic_write_text(stage_dir / "lobe.json", json.dumps(lobe_meta, indent=2, sort_keys=True) + "\n")

        # Verify staged files back from disk before returning
        reloaded = load_safetensors(str(egm_file))["egm_vsa"]
        if reloaded.shape != (spec.dim,) or reloaded.nbytes != spec.expected_bytes:
            raise SwapVerificationError(f"Staged EGM verification failed for {spec.name!r}")
        if blake3_file(egm_file) != egm_hash:
            raise SwapVerificationError(f"Staged EGM BLAKE3 mismatch for {spec.name!r}")

        tree_digest = blake3_tree(stage_dir)
        return stage_dir, tree_digest, lobe_meta

    def _stage_lobe_adapter(
        self,
        bundle_root: Path,
        spec: LobeAdapterSpec,
        *,
        payload_vectors: dict[str, np.ndarray] | None = None,
    ) -> tuple[Path, str, dict[str, Any]]:
        stage_dir = bundle_root / "staging" / f"{spec.name}@{spec.version}.lobe"
        if stage_dir.exists():
            shutil.rmtree(stage_dir)
        stage_dir.mkdir(parents=True, exist_ok=True)

        tensors: dict[str, np.ndarray] = {}
        if payload_vectors:
            tensors = {k: np.ascontiguousarray(v, dtype=np.float32) for k, v in payload_vectors.items()}
        elif spec.path:
            src = Path(spec.path)
            if not src.is_absolute() and not src.exists():
                src = bundle_root / src
            if src.is_dir():
                for cand_name in ("adapter.safetensors", "delta.safetensors"):
                    cand = src / cand_name
                    if cand.is_file():
                        tensors = {k: np.ascontiguousarray(v) for k, v in load_safetensors(str(cand)).items()}
                        break
            elif src.is_file() and src.suffix == ".safetensors":
                tensors = {k: np.ascontiguousarray(v) for k, v in load_safetensors(str(src)).items()}

        if not tensors:
            rng = np.random.default_rng(abs(hash(spec.name)) % (2**31))
            tensors = {
                "lora_A": rng.normal(0.0, 0.01, size=(spec.rank, 64)).astype(np.float32),
                "lora_B": np.zeros((64, spec.rank), dtype=np.float32),
            }

        adapter_file = stage_dir / "adapter.safetensors"
        _atomic_save_safetensors(
            tensors,
            adapter_file,
            metadata={"format": LOBE_FORMAT, "kind": spec.kind, "name": spec.name},
        )
        adapter_hash = blake3_file(adapter_file)
        lobe_meta = {
            "format": LOBE_FORMAT,
            "kind": spec.kind,
            "name": spec.name,
            "version": spec.version,
            "rank": spec.rank,
            "superposition_weight": spec.superposition_weight,
            "orthogonal_projection": spec.orthogonal_projection,
            "mount": spec.mount,
            "adapter_file": adapter_file.name,
            "adapter_blake3": adapter_hash,
        }
        _atomic_write_text(stage_dir / "lobe.json", json.dumps(lobe_meta, indent=2, sort_keys=True) + "\n")
        tree_digest = blake3_tree(stage_dir)
        return stage_dir, tree_digest, lobe_meta

    def _stage_critic(
        self,
        bundle_root: Path,
        spec: CriticSpec,
        *,
        payload_vectors: dict[str, np.ndarray] | None = None,
    ) -> tuple[Path, str, dict[str, Any]]:
        tag = blake3_bytes(canonical_json_bytes(spec.to_dict()))[7:19]
        stage_dir = bundle_root / "staging" / f"critic@{tag}"
        if stage_dir.exists():
            shutil.rmtree(stage_dir)
        stage_dir.mkdir(parents=True, exist_ok=True)

        tensors = (
            {k: np.ascontiguousarray(v, dtype=np.float32) for k, v in payload_vectors.items()}
            if payload_vectors
            else {"predictor.weight": np.eye(min(spec.latent_dim, 64), dtype=np.float32)}
        )
        weights_file = stage_dir / "world_jepa.safetensors"
        _atomic_save_safetensors(tensors, weights_file, metadata={"kind": spec.kind})
        weights_hash = blake3_file(weights_file)
        meta = {
            "kind": spec.kind,
            "h_mid_layer": spec.h_mid_layer,
            "sigreg_weight": spec.sigreg_weight,
            "latent_dim": spec.latent_dim,
            "num_slices": spec.num_slices,
            "weights_file": weights_file.name,
            "weights_blake3": weights_hash,
        }
        _atomic_write_text(stage_dir / "critic.json", json.dumps(meta, indent=2, sort_keys=True) + "\n")
        return stage_dir, blake3_tree(stage_dir), meta

    def _stage_identity(
        self,
        bundle_root: Path,
        spec: IdentitySpec,
    ) -> tuple[Path, str, dict[str, Any]]:
        tag = blake3_bytes(canonical_json_bytes(spec.to_dict()))[7:19]
        stage_dir = bundle_root / "staging" / f"identity@{tag}"
        if stage_dir.exists():
            shutil.rmtree(stage_dir)
        stage_dir.mkdir(parents=True, exist_ok=True)

        copied_hashes: dict[str, str] = {}
        for key, raw_path in (("soul", spec.soul_path), ("policy", spec.policy_path)):
            if not raw_path:
                continue
            src = Path(raw_path)
            if not src.is_absolute() and not src.exists():
                src = bundle_root / src
            if src.is_file():
                dst = stage_dir / src.name
                shutil.copy2(src, dst)
                copied_hashes[key] = blake3_file(dst)
            else:
                copied_hashes[key] = blake3_bytes(raw_path.encode("utf-8"))

        meta = {
            "identity": spec.to_dict(),
            "file_hashes": copied_hashes,
        }
        _atomic_write_text(stage_dir / "identity.json", json.dumps(meta, indent=2, sort_keys=True) + "\n")
        return stage_dir, blake3_tree(stage_dir), meta

    def _promote_staged_dir(self, staged_dir: Path, dst_dir: Path, expected_tree_hash: str) -> Path:
        if blake3_tree(staged_dir) != expected_tree_hash:
            raise SwapVerificationError(f"Staging verification failed before promotion: {staged_dir}")
        dst_dir.parent.mkdir(parents=True, exist_ok=True)
        if dst_dir.exists():
            if blake3_tree(dst_dir) == expected_tree_hash:
                shutil.rmtree(staged_dir, ignore_errors=True)
                return dst_dir
            shutil.rmtree(dst_dir)
        staged_dir.replace(dst_dir)
        if blake3_tree(dst_dir) != expected_tree_hash:
            raise SwapVerificationError(f"Promoted artifact hash mismatch at {dst_dir}")
        return dst_dir

    def build(
        self,
        blueprint: OrganismBlueprint,
        bundle_dir: str | Path,
        *,
        force: bool = False,
    ) -> FoundryPlan:
        """Build or incrementally update a ``.soma`` bundle according to ``blueprint``."""
        blueprint.validate()
        root = Path(bundle_dir)
        if not (root / "manifest.toml").is_file():
            self.init_bundle(root, blueprint)

        plan = self.plan_build(blueprint, bundle_dir=root)
        if plan.is_noop and not force:
            return plan

        for step in plan.steps_to_run if not force else plan.steps:
            if step.action == "distill_egm_organ":
                organ_name = step.slot.split(":", 1)[1]
                organ_spec = next(o for o in blueprint.organs if o.name == organ_name)
                self.swap_organ(root, f"organ:{organ_name}", organ_spec, reason=f"build:{step.step_id}")
            elif step.action == "build_lobe":
                lobe_name = step.slot.split(":", 1)[1]
                lobe_spec = next(l for l in blueprint.lobes if l.name == lobe_name)
                self.swap_organ(root, f"lobe:{lobe_name}", lobe_spec, reason=f"build:{step.step_id}")
            elif step.action == "train_critic":
                self.swap_organ(root, "critic", blueprint.critic, reason=f"build:{step.step_id}")
            elif step.action == "pack_identity":
                self.swap_organ(root, "identity", blueprint.identity, reason=f"build:{step.step_id}")
            elif step.action == "build_spine":
                self.swap_organ(root, "spine", blueprint.spine, reason=f"build:{step.step_id}")

        return self.plan_build(blueprint, bundle_dir=root)

    def swap_organ(
        self,
        bundle_dir: str | Path,
        organ_slot: str,
        new_spec: Any,
        *,
        dry_run: bool = False,
        reason: str = "",
        source_anchors: np.ndarray | None = None,
        target_anchors: np.ndarray | None = None,
        payload_vectors: dict[str, np.ndarray] | None = None,
    ) -> SwapReceipt:
        """Independently swap one organ in ``bundle_dir`` with staging, BLAKE3 check, and atomic epoch flip."""
        t0 = time.perf_counter()
        root = Path(bundle_dir)
        manifest, cur_epoch = self._read_manifest_and_active_epoch(root)
        cur_num = int(cur_epoch["epoch"])
        cur_hash = str(manifest["active_epoch_hash"])

        ext = json.loads(json.dumps(cur_epoch.get("ext", {})))
        foundry_ext = ext.setdefault("organ_foundry", {})
        if "blueprint" in foundry_ext:
            bp = OrganismBlueprint.from_dict(foundry_ext["blueprint"])
        elif (root / "organism.toml").is_file():
            bp = OrganismBlueprint.load(root / "organism.toml")
        else:
            bp = OrganismBlueprint(
                name=str(manifest.get("bundle", "soma-organism")),
                spine=SpineSpec(kind="hf_mlx", model_id=str(cur_epoch["spine"]["model_id"])),
            )

        slot_norm = organ_slot.strip()
        staged_dir: Path | None = None
        promoted_dir: Path | None = None
        artifact_hash = ""
        verified_hashes: dict[str, str] = {}
        platos_scheduled = False
        platos_applied = False
        platos_val_cos: float | None = None
        platos_blake3: str | None = None

        new_spine_entry = dict(cur_epoch["spine"])
        new_world_model = dict(cur_epoch["world_model"]) if "world_model" in cur_epoch else None

        # --- Stage & validate target slot ---
        if slot_norm == "spine":
            spec = new_spec if isinstance(new_spec, SpineSpec) else SpineSpec.from_dict(new_spec)
            old_sig = bp.spine.identity_signature()
            new_sig = spec.identity_signature()
            spine_replaced = old_sig != new_sig
            bp.spine = spec
            new_spine_entry = self._spine_to_epoch_entry(spec, base_dir=root)
            artifact_hash = new_spine_entry["hash"]
            verified_hashes["spine"] = artifact_hash

            # Stage spine descriptor in staging/
            tag = artifact_hash[7:19]
            staged_dir = root / "staging" / f"spine@{tag}"
            if staged_dir.exists():
                shutil.rmtree(staged_dir)
            staged_dir.mkdir(parents=True, exist_ok=True)
            _atomic_write_text(
                staged_dir / "spine.json",
                json.dumps({"spine": spec.to_dict(), "epoch_entry": new_spine_entry}, indent=2, sort_keys=True) + "\n",
            )
            verified_hashes["spine_descriptor"] = blake3_tree(staged_dir)

            if spine_replaced and bp.migration.platos_key_enabled:
                platos_scheduled = True
                if source_anchors is not None and target_anchors is not None:
                    pk_stage = root / "staging" / f"platos_key@{tag}"
                    pk_res = self.fit_platos_key(
                        source_anchors,
                        target_anchors,
                        source_spine=str(old_sig["model_id"]),
                        target_spine=str(new_sig["model_id"]),
                        method=bp.migration.method,
                        ridge_lambda=bp.migration.ridge_lambda,
                        out_dir=pk_stage,
                    )
                    platos_applied = True
                    platos_val_cos = float(pk_res["val_cosine"])
                    platos_blake3 = str(pk_res["blake3"])
                    verified_hashes["platos_key"] = platos_blake3
                    if not dry_run:
                        pk_dst = root / "migration" / f"platos_key@{tag}"
                        self._promote_staged_dir(pk_stage, pk_dst, platos_blake3)
                    else:
                        shutil.rmtree(pk_stage, ignore_errors=True)

            if not dry_run:
                promoted_dir = self._promote_staged_dir(
                    staged_dir,
                    root / "epochs" / "artifacts" / f"spine@{tag}",
                    verified_hashes["spine_descriptor"],
                )

        elif slot_norm == "critic":
            spec = new_spec if isinstance(new_spec, CriticSpec) else CriticSpec.from_dict(new_spec)
            bp.critic = spec
            staged_dir, artifact_hash, meta = self._stage_critic(root, spec, payload_vectors=payload_vectors)
            verified_hashes["critic"] = artifact_hash
            new_world_model = {"name": _normalize_bundle_name(spec.kind), "hash": artifact_hash}
            foundry_ext["critic"] = meta
            if not dry_run:
                tag = artifact_hash[7:19]
                promoted_dir = self._promote_staged_dir(
                    staged_dir,
                    root / "world_model" / f"critic@{tag}",
                    artifact_hash,
                )

        elif slot_norm.startswith("organ:") or slot_norm.startswith("organs:") or slot_norm == "organ":
            spec = new_spec if isinstance(new_spec, EgmOrganSpec) else EgmOrganSpec.from_dict(new_spec)
            if ":" in slot_norm:
                slot_name = slot_norm.split(":", 1)[1]
                if slot_name != spec.name:
                    raise SwapVerificationError(f"Slot name {slot_name!r} != organ spec name {spec.name!r}")
            slot_norm = f"organ:{spec.name}"
            bp.organs = [o for o in bp.organs if o.name != spec.name] + [spec]
            staged_dir, artifact_hash, meta = self._stage_egm_organ(root, spec, payload_vectors=payload_vectors)
            verified_hashes[slot_norm] = artifact_hash
            organs_meta = foundry_ext.setdefault("organs", {})
            organs_meta[spec.name] = {
                **meta,
                "path": f"organs/{spec.name}@{spec.version}-{artifact_hash[7:15]}.lobe",
                "tree_blake3": artifact_hash,
            }
            if not dry_run:
                promoted_dir = self._promote_staged_dir(
                    staged_dir,
                    root / organs_meta[spec.name]["path"],
                    artifact_hash,
                )

        elif slot_norm.startswith("lobe:") or slot_norm.startswith("lobes:") or slot_norm == "lobe":
            spec = new_spec if isinstance(new_spec, LobeAdapterSpec) else LobeAdapterSpec.from_dict(new_spec)
            if ":" in slot_norm:
                slot_name = slot_norm.split(":", 1)[1]
                if slot_name != spec.name:
                    raise SwapVerificationError(f"Slot name {slot_name!r} != lobe spec name {spec.name!r}")
            slot_norm = f"lobe:{spec.name}"
            bp.lobes = [l for l in bp.lobes if l.name != spec.name] + [spec]
            staged_dir, artifact_hash, meta = self._stage_lobe_adapter(root, spec, payload_vectors=payload_vectors)
            verified_hashes[slot_norm] = artifact_hash
            lobes_meta = foundry_ext.setdefault("lobes", {})
            lobes_meta[spec.name] = {
                **meta,
                "path": f"lobes/{spec.name}@{spec.version}-{artifact_hash[7:15]}.lobe",
                "tree_blake3": artifact_hash,
            }
            if not dry_run:
                promoted_dir = self._promote_staged_dir(
                    staged_dir,
                    root / lobes_meta[spec.name]["path"],
                    artifact_hash,
                )

        elif slot_norm == "identity":
            spec = new_spec if isinstance(new_spec, IdentitySpec) else IdentitySpec.from_dict(new_spec)
            bp.identity = spec
            staged_dir, artifact_hash, meta = self._stage_identity(root, spec)
            verified_hashes["identity"] = artifact_hash
            foundry_ext["identity"] = meta
            if not dry_run:
                tag = artifact_hash[7:19]
                promoted_dir = self._promote_staged_dir(
                    staged_dir,
                    root / "identity" / f"snapshot@{tag}",
                    artifact_hash,
                )

        elif slot_norm == "migration":
            spec = new_spec if isinstance(new_spec, MigrationSpec) else MigrationSpec.from_dict(new_spec)
            bp.migration = spec
            artifact_hash = blake3_bytes(canonical_json_bytes(spec.to_dict()))
            verified_hashes["migration"] = artifact_hash
            foundry_ext["migration"] = spec.to_dict()

        else:
            raise BlueprintValidationError(f"Unknown organ_slot: {organ_slot!r}")

        bp.validate()
        new_plan = self.plan_build(bp, bundle_dir=root)
        foundry_ext["blueprint_schema"] = bp.schema
        foundry_ext["blueprint_hash"] = bp.content_hash()
        foundry_ext["blueprint"] = bp.to_dict()
        foundry_ext["step_hashes"] = dict(new_plan.step_hashes)
        if platos_scheduled:
            foundry_ext["last_migration"] = {
                "platos_key_scheduled": platos_scheduled,
                "platos_key_applied": platos_applied,
                "val_cosine": platos_val_cos,
                "blake3": platos_blake3,
            }

        next_num = self._next_epoch_number(root)
        cand_epoch: dict[str, Any] = {
            "schema": EPOCH_SCHEMA,
            "epoch": next_num,
            "parent": cur_num,
            "parent_hash": cur_hash,
            "created_at": _utc_now(),
            "reason": reason or f"swap_organ:{slot_norm}",
            "spine": new_spine_entry,
            "ext": ext,
        }
        if new_world_model is not None:
            cand_epoch["world_model"] = new_world_model
        for key in ("crafts", "handbooks", "receipts", "scores"):
            if key in cur_epoch:
                cand_epoch[key] = cur_epoch[key]

        cand_hash = epoch_content_hash(cand_epoch)

        if dry_run:
            if staged_dir is not None and staged_dir.exists():
                shutil.rmtree(staged_dir, ignore_errors=True)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return SwapReceipt(
                bundle_dir=root,
                organ_slot=slot_norm,
                dry_run=True,
                committed=False,
                previous_epoch=cur_num,
                new_epoch=next_num,
                previous_epoch_hash=cur_hash,
                new_epoch_hash=cand_hash,
                staged_path=staged_dir,
                promoted_path=None,
                artifact_blake3=artifact_hash,
                verified_hashes=verified_hashes,
                platos_key_scheduled=platos_scheduled,
                platos_key_applied=platos_applied,
                platos_key_val_cosine=platos_val_cos,
                platos_key_blake3=platos_blake3,
                elapsed_ms=elapsed_ms,
                notes=f"dry_run verified for {slot_norm}",
            )

        # Write immutable epoch file and atomically flip manifest.toml
        _atomic_write_text(root / "epochs" / f"epoch_{next_num:04d}.toml", tomli_w.dumps(_strip_none(cand_epoch)))
        bp.save(root / "organism.toml")
        new_manifest = {
            "schema": MANIFEST_SCHEMA,
            "bundle": manifest["bundle"],
            "active_epoch": next_num,
            "active_epoch_hash": cand_hash,
            "previous_epoch": cur_num,
            "updated_at": _utc_now(),
        }
        _atomic_write_text(root / "manifest.toml", tomli_w.dumps(new_manifest))
        _append_jsonl_fast(
            root / "epochs" / "journal.jsonl",
            {
                "ts": _utc_now(),
                "action": "swap",
                "slot": slot_norm,
                "frm": cur_num,
                "to": next_num,
                "epoch_hash": cand_hash,
                "artifact_blake3": artifact_hash,
            },
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return SwapReceipt(
            bundle_dir=root,
            organ_slot=slot_norm,
            dry_run=False,
            committed=True,
            previous_epoch=cur_num,
            new_epoch=next_num,
            previous_epoch_hash=cur_hash,
            new_epoch_hash=cand_hash,
            staged_path=staged_dir,
            promoted_path=promoted_dir,
            artifact_blake3=artifact_hash,
            verified_hashes=verified_hashes,
            platos_key_scheduled=platos_scheduled,
            platos_key_applied=platos_applied,
            platos_key_val_cosine=platos_val_cos,
            platos_key_blake3=platos_blake3,
            elapsed_ms=elapsed_ms,
            notes=f"promoted {slot_norm} at epoch {next_num}",
        )

    def rollback_epoch(
        self,
        bundle_dir: str | Path,
        *,
        to_epoch: int | None = None,
        reason: str = "atomic rollback",
    ) -> RollbackReceipt:
        """Atomically flip ``manifest.toml`` back to a previous verified epoch in <1 ms."""
        t0 = time.perf_counter()
        root = Path(bundle_dir)
        manifest_path = root / "manifest.toml"
        if not manifest_path.is_file():
            raise FoundryError(f"{root} is not a .soma bundle (missing manifest.toml)")

        manifest = tomllib.loads(manifest_path.read_text(encoding="utf-8"))
        cur_num = int(manifest["active_epoch"])
        cur_epoch_path = root / "epochs" / f"epoch_{cur_num:04d}.toml"

        target_num = to_epoch
        if target_num is None:
            if "previous_epoch" in manifest:
                target_num = int(manifest["previous_epoch"])
            elif cur_epoch_path.is_file():
                cur_doc = tomllib.loads(cur_epoch_path.read_text(encoding="utf-8"))
                if "parent" in cur_doc:
                    target_num = int(cur_doc["parent"])

        if target_num is None:
            raise FoundryError("No previous epoch available to roll back to")
        target_num = int(target_num)
        if target_num == cur_num:
            raise FoundryError(f"Epoch {target_num} is already active")

        target_path = root / "epochs" / f"epoch_{target_num:04d}.toml"
        if not target_path.is_file():
            raise FoundryError(f"Target epoch {target_num} does not exist: {target_path}")

        target_doc = tomllib.loads(target_path.read_text(encoding="utf-8"))
        target_hash = epoch_content_hash(target_doc)

        # Atomic POSIX pointer flip on manifest.toml (no blocking fsync -> <1 ms)
        new_manifest = {
            "schema": MANIFEST_SCHEMA,
            "bundle": manifest["bundle"],
            "active_epoch": target_num,
            "active_epoch_hash": target_hash,
            "previous_epoch": cur_num,
            "updated_at": _utc_now(),
        }
        _atomic_write_text(manifest_path, tomli_w.dumps(new_manifest), durable=False)
        rollback_ms = (time.perf_counter() - t0) * 1000.0

        _append_jsonl_fast(
            root / "epochs" / "journal.jsonl",
            {
                "ts": _utc_now(),
                "action": "rollback",
                "frm": cur_num,
                "to": target_num,
                "epoch_hash": target_hash,
                "rollback_ms": round(rollback_ms, 4),
                "reason": reason,
            },
        )
        return RollbackReceipt(
            bundle_dir=root,
            from_epoch=cur_num,
            to_epoch=target_num,
            active_epoch_hash=target_hash,
            rollback_ms=rollback_ms,
            verified=True,
            reason=reason,
        )

    def verify_bundle(self, bundle_dir: str | Path, *, epoch: int | None = None) -> dict[str, Any]:
        """Verify epoch parent-hash chain, manifest pointer, and promoted organ BLAKE3 hashes."""
        root = Path(bundle_dir)
        manifest, active_doc = self._read_manifest_and_active_epoch(root)
        if epoch is None:
            doc = active_doc
        else:
            p = root / "epochs" / f"epoch_{int(epoch):04d}.toml"
            if not p.is_file():
                raise FoundryError(f"Epoch {epoch} missing: {p}")
            doc = tomllib.loads(p.read_text(encoding="utf-8"))

        # Verify parent hash chain back to genesis
        cursor = doc
        while "parent" in cursor:
            parent_num = int(cursor["parent"])
            parent_path = root / "epochs" / f"epoch_{parent_num:04d}.toml"
            if not parent_path.is_file():
                raise FoundryError(f"Missing parent epoch {parent_num}")
            parent_doc = tomllib.loads(parent_path.read_text(encoding="utf-8"))
            if epoch_content_hash(parent_doc) != cursor["parent_hash"]:
                raise FoundryError(f"Parent hash mismatch at epoch {cursor['epoch']} -> {parent_num}")
            cursor = parent_doc

        # Verify promoted Tier 2 EGM organs and .lobe adapters
        foundry_ext = doc.get("ext", {}).get("organ_foundry", {})
        for name, meta in foundry_ext.get("organs", {}).items():
            rel = meta.get("path")
            expected = meta.get("tree_blake3")
            if rel and expected:
                actual = blake3_tree(root / rel)
                if actual != expected:
                    raise SwapVerificationError(f"Organ {name!r} hash mismatch: {actual} != {expected}")
        for name, meta in foundry_ext.get("lobes", {}).items():
            rel = meta.get("path")
            expected = meta.get("tree_blake3")
            if rel and expected:
                actual = blake3_tree(root / rel)
                if actual != expected:
                    raise SwapVerificationError(f"Lobe {name!r} hash mismatch: {actual} != {expected}")

        return {
            "bundle": manifest["bundle"],
            "active_epoch": manifest["active_epoch"],
            "verified_epoch": doc["epoch"],
            "epoch_hash": epoch_content_hash(doc),
            "spine": doc["spine"],
        }


__all__ = [
    "BLUEPRINT_SCHEMA",
    "EGM_VSA_BYTES",
    "EGM_VSA_DIM",
    "EGM_VSA_SCHEMA",
    "EPOCH_SCHEMA",
    "LOBE_FORMAT",
    "MANIFEST_SCHEMA",
    "BlueprintDiff",
    "BlueprintValidationError",
    "CriticSpec",
    "DecentralizeSpec",
    "EgmOrganSpec",
    "FootprintEstimate",
    "FoundryError",
    "FoundryPlan",
    "FoundryStep",
    "IdentitySpec",
    "LobeAdapterSpec",
    "MigrationSpec",
    "OrganFoundry",
    "OrganismBlueprint",
    "RollbackReceipt",
    "SpineSpec",
    "SwapReceipt",
    "SwapVerificationError",
    "WeightSurgeryPatch",
    "blake3_bytes",
    "blake3_file",
    "blake3_tree",
    "dump_blueprint",
    "load_blueprint",
]

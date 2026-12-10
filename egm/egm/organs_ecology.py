"""Wave 3: Multi-Organ Ecology (`struct_layout`, `protocol_frame`, `mmio_invariants`).

Provides:
  - `embed_prompt(text, dim=32)`: deterministic, lightweight semantic embedding
    mapping prompts onto normalized domain-separated vectors for cosine routing
    against `router_trigger.vec`.
  - `protocol_frame_observations()` and `mmio_invariant_observations()`:
    typed relational invariant datasets for `MetaTopologySynthesizer`.
  - `build_organ_ecology(out_dir, *, base_model_id, base_hash)`:
    builds and exports 3 verified `soma.craft/0.2` (`kind = "organ"`) crafts:
      1. `struct-layout.craft` (C/Rust ABI alignment & padding via `export_organ_craft`)
      2. `protocol-frame.craft` (wire-protocol framing/checksum FSM via `MetaTopologySynthesizer`)
      3. `mmio-invariants.craft` (hardware MMIO/BAR0/volatile/PKRU rules via `MetaTopologySynthesizer`)
  - `OrganEcology`: loads verified organ crafts from a directory and routes
    incoming prompts via `embed_prompt` + cosine similarity.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any, Sequence

import numpy as np
import soma_contract as sc

from .meta_egm import MetaTopologySynthesizer
from .model import EGM
from .organ import export_organ_craft

# ------------------------------------------------- Deterministic Prompt Embedding

_TOKEN_RE = re.compile(r"[a-z0-9]+")

# Domain lexicons ordered to match the 3 orthogonal semantic subspaces.
_DOMAIN_LEXICONS: tuple[tuple[str, frozenset[str]], ...] = (
    (
        "struct-layout",
        frozenset(
            {
                "abi",
                "align",
                "aligned",
                "alignment",
                "bindgen",
                "c",
                "cstruct",
                "extern",
                "ffi",
                "field",
                "fields",
                "i16",
                "i32",
                "i64",
                "i8",
                "isize",
                "layout",
                "offset",
                "offsetof",
                "pack",
                "packed",
                "pad",
                "padding",
                "repr",
                "rust",
                "size",
                "sizeof",
                "struct",
                "structs",
                "sysv",
                "tail",
                "u128",
                "u16",
                "u32",
                "u64",
                "u8",
                "usize",
            }
        ),
    ),
    (
        "protocol-frame",
        frozenset(
            {
                "ack",
                "bigendian",
                "checksum",
                "crc",
                "crc16",
                "crc32",
                "decode",
                "decoder",
                "delimiter",
                "deserialize",
                "encode",
                "encoder",
                "endian",
                "eof",
                "frame",
                "frames",
                "framing",
                "fsm",
                "handshake",
                "header",
                "len",
                "length",
                "magic",
                "message",
                "network",
                "packet",
                "packets",
                "parse",
                "parser",
                "payload",
                "protocol",
                "serialize",
                "socket",
                "stream",
                "tcp",
                "tlv",
                "udp",
                "wire",
            }
        ),
    ),
    (
        "mmio-invariants",
        frozenset(
            {
                "apic",
                "bar",
                "bar0",
                "bar1",
                "barrier",
                "capability",
                "cr3",
                "csr",
                "device",
                "dma",
                "driver",
                "fence",
                "gp",
                "hardware",
                "interrupt",
                "iommu",
                "irq",
                "kernel",
                "mmio",
                "msr",
                "pci",
                "pcie",
                "pkey",
                "pkeys",
                "pkru",
                "privilege",
                "protection",
                "qemu",
                "reg",
                "register",
                "registers",
                "ring",
                "tlb",
                "uart",
                "volatile",
            }
        ),
    ),
)

_CANONICAL_TRIGGERS: dict[str, str] = {
    "struct-layout": (
        "rust c abi struct repr packed alignment padding offsetof sizeof field tail layout u8 u16 u32 u64"
    ),
    "protocol-frame": (
        "wire protocol frame packet header length payload crc crc32 checksum eof tlv parser framing fsm"
    ),
    "mmio-invariants": (
        "kernel driver hardware mmio bar0 volatile register irq dma ring pkru protection key privilege"
    ),
}


def _stable_hash_int(key: str) -> int:
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little", signed=False)


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def embed_prompt(text: str, dim: int = 32) -> list[float]:
    """Deterministically embed a prompt into a unit-normalized vector of length `dim`.

    Uses three orthogonal domain subspaces (ABI/struct, wire-protocol/frame,
    MMIO/kernel/hardware) plus a low-weight SHA-256 hashed residual subspace so
    cosine routing against `router_trigger.vec` cleanly separates the three
    domains while remaining sensitive to general tokens.
    """
    dim = int(dim)
    if dim < 4:
        raise ValueError(f"dim must be >= 4, got {dim}")

    tokens = _tokenize(text)
    vec = np.zeros((dim,), dtype=np.float64)
    if not tokens:
        return [0.0] * dim

    n_domains = len(_DOMAIN_LEXICONS)
    # Partition vector into 3 orthogonal domain blocks + residual hash block
    block = max(1, dim // (n_domains + 1))
    residual_start = n_domains * block
    residual_len = dim - residual_start

    for tok in tokens:
        matched_domain = False
        for d_idx, (_, lexicon) in enumerate(_DOMAIN_LEXICONS):
            if tok in lexicon:
                matched_domain = True
                base = d_idx * block
                # Primary domain anchor coordinate for strong intra-domain cosine similarity
                vec[base] += 2.0
                # Deterministic sub-feature inside the domain's orthogonal slice
                if block > 1:
                    h = _stable_hash_int(f"dom:{d_idx}:{tok}")
                    sub_idx = base + 1 + (h % (block - 1))
                    vec[sub_idx] += 0.5

        if residual_len > 0:
            h = _stable_hash_int(f"res:{tok}")
            idx = residual_start + (h % residual_len)
            sign = 1.0 if ((h >> 8) & 1) == 0 else -1.0
            weight = 0.08 if matched_domain else 0.15
            vec[idx] += sign * weight

    norm = float(np.linalg.norm(vec))
    if norm > 0.0:
        vec /= norm
    return [float(x) for x in vec]


# -------------------------------------------- Domain Relational Observations


def protocol_frame_observations() -> list[tuple[str, str, str, bool]]:
    """Valid and invalid wire-protocol frame FSM transitions (header -> length -> payload -> crc -> eof)."""
    return [
        # Valid frame-state transitions
        ("idle", "recv_magic", "header", True),
        ("header", "parse_len", "length", True),
        ("length", "read_bytes", "payload", True),
        ("length", "zero_len", "crc", True),
        ("payload", "verify_crc", "crc", True),
        ("crc", "commit_frame", "eof", True),
        ("eof", "reset_parser", "idle", True),
        # Invalid / out-of-order / truncated frame transitions
        ("idle", "read_bytes", "payload", False),
        ("idle", "verify_crc", "crc", False),
        ("idle", "commit_frame", "eof", False),
        ("header", "read_bytes", "payload", False),
        ("header", "verify_crc", "crc", False),
        ("header", "commit_frame", "eof", False),
        ("length", "commit_frame", "eof", False),
        ("length", "parse_len", "header", False),
        ("payload", "commit_frame", "eof", False),
        ("payload", "parse_len", "length", False),
        ("crc", "read_bytes", "payload", False),
        ("eof", "verify_crc", "crc", False),
    ]


def mmio_invariant_observations() -> list[tuple[str, str, str, bool]]:
    """Valid and invalid hardware MMIO / BAR0 / volatile / PKRU driver register rules."""
    return [
        # Valid hardware driver / MMIO / PKRU access rules
        ("kernel_driver", "volatile_write", "bar0_ctrl", True),
        ("kernel_driver", "volatile_read", "bar0_ctrl", True),
        ("kernel_driver", "volatile_read", "bar0_status", True),
        ("kernel_driver", "irq_ack", "bar0_irq", True),
        ("kernel_driver", "dma_map", "dma_ring", True),
        ("dma_engine", "dma_read", "dma_ring", True),
        ("dma_engine", "dma_write", "dma_ring", True),
        ("pkru_owner", "pkru_read", "pkru_secret", True),
        ("pkru_owner", "pkru_write", "pkru_secret", True),
        ("user_app", "volatile_read", "bar0_status", True),
        # Invalid / unsafe MMIO, non-volatile, and PKRU violations
        ("user_app", "volatile_write", "bar0_ctrl", False),
        ("user_app", "irq_ack", "bar0_irq", False),
        ("user_app", "pkru_read", "pkru_secret", False),
        ("user_app", "pkru_write", "pkru_secret", False),
        ("kernel_driver", "nonvolatile_write", "bar0_ctrl", False),
        ("kernel_driver", "volatile_write", "bar0_status", False),
        ("dma_engine", "volatile_write", "bar0_ctrl", False),
        ("dma_engine", "pkru_read", "pkru_secret", False),
        ("dma_engine", "pkru_write", "pkru_secret", False),
        ("pkru_owner", "volatile_write", "bar0_ctrl", False),
    ]


# ------------------------------------------------------- Ecology Builder


def build_organ_ecology(
    out_dir: Path | str,
    *,
    base_model_id: str,
    base_hash: str,
    dim: int = 32,
    version: str = "0.2.0",
) -> dict[str, Path]:
    """Build and export 3 verified `soma.craft/0.2` (`kind = "organ"`) crafts.

    Exports:
      - `struct-layout.craft`: C/Rust ABI alignment & padding organ
      - `protocol-frame.craft`: wire-protocol framing/checksum FSM organ
      - `mmio-invariants.craft`: hardware MMIO / BAR0 / volatile / PKRU organ

    Returns a mapping `{organ_craft_name: craft_dir}`.
    """
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)

    # 1. struct-layout.craft via export_organ_craft
    struct_model = EGM(d=16, seed=7, route=True, dtype=np.float32)
    struct_weights = {k: np.array(v) for k, v in struct_model.p.items()}
    struct_dir = export_organ_craft(
        struct_weights,
        root / "struct-layout.craft",
        name="struct-layout",
        version=version,
        base_model_id=base_model_id,
        base_hash=base_hash,
        organ_name="struct_layout",
        verifier="repr_c_layout",
        domains=("rust", "c", "abi"),
        keywords=("struct", "repr", "layout", "alignment", "padding", "offset", "packed"),
        trigger_vec=embed_prompt(_CANONICAL_TRIGGERS["struct-layout"], dim=dim),
        description="C/Rust ABI struct alignment and padding organ",
    )

    # 2. protocol-frame.craft via MetaTopologySynthesizer
    proto_synth = MetaTopologySynthesizer(
        protocol_frame_observations(),
        embed_dim=8,
        hidden_dim=16,
        margin=2.0,
        steps=200,
        seed=17,
    )
    proto_dir = proto_synth.export_as_organ(
        root / "protocol-frame.craft",
        name="protocol-frame",
        version=version,
        base_model_id=base_model_id,
        base_hash=base_hash,
        organ_name="protocol_frame",
        verifier="protocol_frame_fsm",
        domains=("network", "protocol", "wire"),
        keywords=("protocol", "frame", "header", "length", "payload", "crc", "checksum", "eof"),
        trigger_vec=embed_prompt(_CANONICAL_TRIGGERS["protocol-frame"], dim=dim),
        description="Wire-protocol framing and checksum FSM invariant organ",
    )

    # 3. mmio-invariants.craft via MetaTopologySynthesizer
    mmio_synth = MetaTopologySynthesizer(
        mmio_invariant_observations(),
        embed_dim=8,
        hidden_dim=16,
        margin=2.0,
        steps=200,
        seed=29,
    )
    mmio_dir = mmio_synth.export_as_organ(
        root / "mmio-invariants.craft",
        name="mmio-invariants",
        version=version,
        base_model_id=base_model_id,
        base_hash=base_hash,
        organ_name="mmio_invariants",
        verifier="mmio_pkru_invariants",
        domains=("kernel", "hardware", "mmio", "security"),
        keywords=("mmio", "bar0", "volatile", "pkru", "irq", "dma", "register", "driver"),
        trigger_vec=embed_prompt(_CANONICAL_TRIGGERS["mmio-invariants"], dim=dim),
        description="Hardware MMIO / BAR0 / volatile / PKRU access invariant organ",
    )

    crafts = {
        "struct-layout": struct_dir,
        "protocol-frame": proto_dir,
        "mmio-invariants": mmio_dir,
    }
    for craft_path in crafts.values():
        sc.verify_craft_dir(craft_path, base_hash=base_hash)
    return crafts


# ------------------------------------------------------- OrganEcology Router


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


class OrganEcology:
    """Loads verified organ crafts from a directory and routes prompts via cosine similarity."""

    def __init__(
        self,
        ecology_dir: Path | str,
        *,
        base_hash: str | None = None,
    ) -> None:
        self.ecology_dir = Path(ecology_dir)
        self.base_hash = base_hash
        self.organs: dict[str, dict[str, Any]] = {}
        self.dim: int = 32
        self._load_all()

    def _load_all(self) -> None:
        if not self.ecology_dir.is_dir():
            raise FileNotFoundError(f"ecology directory not found: {self.ecology_dir}")

        dims: set[int] = set()
        for child in sorted(self.ecology_dir.iterdir()):
            if not child.is_dir():
                continue
            if not (child / "craft.toml").is_file():
                continue
            manifest = sc.verify_craft_dir(child, base_hash=self.base_hash)
            if manifest.get("kind") != "organ":
                continue
            tv_rel = manifest.get("router", {}).get("trigger_vec")
            if not tv_rel:
                continue
            raw_vec = json.loads((child / tv_rel).read_text(encoding="utf-8"))
            vec = np.asarray(raw_vec, dtype=np.float64)
            if vec.ndim != 1 or vec.size == 0:
                raise ValueError(f"invalid router_trigger.vec in {child}")
            dims.add(int(vec.size))
            name = str(manifest["name"])
            self.organs[name] = {
                "name": name,
                "craft_dir": child,
                "manifest": manifest,
                "trigger_vec": vec,
            }

        if not self.organs:
            raise ValueError(f"no verified organ crafts with router_trigger.vec found in {self.ecology_dir}")
        if len(dims) != 1:
            raise ValueError(f"inconsistent router_trigger.vec dimensions across organs: {sorted(dims)}")
        self.dim = next(iter(dims))

    def score_all(self, prompt: str) -> list[tuple[str, float, Path]]:
        """Return all organs ranked descending by cosine similarity to `prompt`."""
        q = np.asarray(embed_prompt(prompt, dim=self.dim), dtype=np.float64)
        scored: list[tuple[str, float, Path]] = []
        for name, entry in self.organs.items():
            sim = _cosine_similarity(q, entry["trigger_vec"])
            scored.append((name, sim, entry["craft_dir"]))
        scored.sort(key=lambda item: (-item[1], item[0]))
        return scored

    def route(self, prompt: str) -> tuple[str, float, Path]:
        """Route `prompt` to the highest-similarity organ.

        Returns `(selected_organ_name, similarity_score, craft_dir)`.
        """
        ranked = self.score_all(prompt)
        return ranked[0]

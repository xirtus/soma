"""Megawave XV-1 (``soma transmute``): Post-LoRA Capsule Transpiler.

Transmutes a legacy LoRA (or fine-tuning dataset + activation deltas) into
Soma's four post-LoRA spine-agnostic primitives:

1. ``extract_facts_and_rules``: Mines ``(subject, relation, object)`` triples,
   exact hex/ABI/register assignments, and invariant rules from verified
   text/code examples, packing triples into an exact 16 KB
   (``4096 x float32``, 16,384 bytes) holographic VSA superposition vector
   (``egm_16kb.safetensors``) plus hard FSM rules (``handbook_fsm.toml``).
2. ``extract_steering_vectors``: Computes ``delta_H = h_mid_lora - h_mid_base``
   and extracts top-``k`` right singular steering directions ``V_k``
   (``k x d``, ``float32``), singular weights ``s_k`` (``k``), and explained
   variance ratio into ``steering_vectors.safetensors``.
3. ``compile_fast_weight_snapshot``: Runs verified ``(key, value)`` pairs
   through the Gated DeltaNet-2 / Titans linear fast-weight recurrence
   ``S_t = (1 - beta) * S_{t-1} + eta * (v_t (x) k_t)`` and freezes
   ``S_skill`` (``d_state x d_state``, ``float32``) into
   ``fast_weight_snapshot.safetensors`` for zero-extra-FLOP skill loading.
4. ``transmute_lora_to_capsule``: Orchestrates all three extractors, writes
   artifacts atomically into ``out_dir``, emits ``capsule.json``
   (``schema = "soma.capsule/0.1"``) with SHA-256 and BLAKE2b digests, and
   returns a structured ``TransmuteReport``.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import tomli_w
from safetensors.numpy import save_file

CAPSULE_SCHEMA = "soma.capsule/0.1"
HANDBOOK_FSM_SCHEMA = "soma.handbook_fsm/0.1"
EGM_VSA_SCHEMA = "soma.egm_vsa/0.1"
EGM_VSA_DIM = 4096
EGM_VSA_BYTES = EGM_VSA_DIM * 4  # 16,384 bytes (exact 16 KB float32 vector)
DEFAULT_VSA_SEED = 0x534F4D41
DEFAULT_LORA_SIZE_BYTES = 50 * 1024 * 1024  # Nominal 50 MiB LoRA baseline

_VALID_BINDING_MODES = frozenset({"circular_conv", "elementwise"})

_RE_OFFSETOF = re.compile(
    r"\boffsetof\s*\(\s*(?:struct\s+)?([A-Za-z_][A-Za-z0-9_:]*)\s*,\s*"
    r"([A-Za-z_][A-Za-z0-9_]*)\s*\)\s*(==|=)\s*(0x[0-9A-Fa-f_]+|\d+)\b"
)
_RE_SIZE_ALIGN = re.compile(
    r"\b(sizeof|alignof)\s*\(\s*(?:struct\s+)?([A-Za-z_][A-Za-z0-9_:]*)\s*\)"
    r"\s*(==|=)\s*(0x[0-9A-Fa-f_]+|\d+)\b"
)
_RE_HEX_ASSIGN = re.compile(
    r"(?m)(?:^|[\s;(,])(?:(?:let(?:\s+mut)?|const|static|#define)\s+)?"
    r"([A-Za-z_][A-Za-z0-9_]*)(?:\s*:\s*[A-Za-z0-9_<>:*&]+)?"
    r"\s*(==|:=|=)\s*(0x[0-9A-Fa-f_]+)\b"
)
_RE_UPPER_DEC_ASSIGN = re.compile(
    r"(?m)(?:^|[\s;(,])(?:(?:let(?:\s+mut)?|const|static|#define)\s+)?"
    r"([A-Z][A-Z0-9_]{1,})\s*(==|:=|=)\s*(\d+)\b"
)
_RE_BIT_INVARIANT = re.compile(
    r"\b([A-Za-z_][A-Za-z0-9_.]*)\s*([&%])\s*(0x[0-9A-Fa-f_]+|\d+)\s*"
    r"(==|!=)\s*(0x[0-9A-Fa-f_]+|\d+)\b"
)
_RE_INVARIANT_LINE = re.compile(
    r"(?im)^\s*(?:invariant|rule|must|assert!?|static_assert)\s*[:(]\s*(.+?)\s*\)?\s*;?\s*$"
)
_RE_TUPLE_TRIPLE = re.compile(
    r"\(\s*([A-Za-z_][A-Za-z0-9_.:-]*)\s*,\s*"
    r"([A-Za-z_][A-Za-z0-9_.:-]*)\s*,\s*"
    r"([A-Za-z0-9_.:/-]+)\s*\)"
)
_RE_ARROW_TRIPLE = re.compile(
    r"\b([A-Za-z_][A-Za-z0-9_.:]*)\s*->\s*"
    r"([A-Za-z_][A-Za-z0-9_.:]*)\s*->\s*"
    r"([A-Za-z0-9_.:/-]+)\b"
)
_RE_RELATIONAL_TRIPLE = re.compile(
    r"\b([A-Za-z_][A-Za-z0-9_.:]*)\s+"
    r"(maps_to|owns|requires|uses|returns|inherits|binds_to|guards|aligns_to|"
    r"is_a|has_offset|has_size|equals)\s+"
    r"([A-Za-z0-9_.:/-]+)\b"
)


@dataclass(frozen=True)
class SymbolicTriple:
    """Normalized ``(subject, relation, object)`` fact mined from verified input."""

    subject: str
    relation: str
    obj: str
    source_index: int = 0

    def as_tuple(self) -> tuple[str, str, str]:
        return (self.subject, self.relation, self.obj)


@dataclass(frozen=True)
class HandbookRule:
    """Single deterministic ``.handbook`` FSM invariant or ABI/register rule."""

    rule_id: str
    kind: str
    symbol: str
    operator: str
    expected: str
    raw: str
    source_index: int = 0


@dataclass(frozen=True)
class FactsAndRulesResult:
    """Output of :func:`extract_facts_and_rules`."""

    triples: tuple[SymbolicTriple, ...]
    rules: tuple[HandbookRule, ...]
    vsa_vector: np.ndarray
    handbook_doc: dict[str, Any]
    egm_bytes: int
    binding_mode: str
    seed: int
    egm_path: Path | None = None
    handbook_path: Path | None = None


@dataclass(frozen=True)
class SteeringExtractionResult:
    """Output of :func:`extract_steering_vectors`."""

    basis: np.ndarray
    weights: np.ndarray
    explained_variance_ratio: np.ndarray
    cumulative_variance_ratio: float
    total_energy: float
    rank: int
    hidden_dim: int
    steering_path: Path | None = None
    file_bytes: int | None = None


@dataclass(frozen=True)
class FastWeightSnapshotResult:
    """Output of :func:`compile_fast_weight_snapshot`."""

    state_matrix: np.ndarray
    d_state: int
    num_pairs: int
    beta: float
    eta: float
    normalize_keys: bool
    delta_rule: bool
    snapshot_path: Path | None = None
    file_bytes: int | None = None


@dataclass(frozen=True)
class TransmuteReport:
    """Structured report returned by :func:`transmute_lora_to_capsule`."""

    schema: str
    capsule_name: str
    out_dir: Path
    capsule_json_path: Path
    egm_16kb_path: Path
    handbook_fsm_path: Path
    steering_vectors_path: Path
    fast_weight_snapshot_path: Path
    egm_16kb_bytes: int
    handbook_bytes: int
    steering_bytes: int
    snapshot_bytes: int
    total_capsule_bytes: int
    lora_size_bytes: int
    compression_ratio_vs_lora: float
    triple_count: int
    rule_count: int
    steering_rank: int
    steering_explained_variance_ratio: float
    snapshot_d_state: int
    snapshot_num_pairs: int
    digests: dict[str, dict[str, str]]

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        for key in (
            "out_dir",
            "capsule_json_path",
            "egm_16kb_path",
            "handbook_fsm_path",
            "steering_vectors_path",
            "fast_weight_snapshot_path",
        ):
            payload[key] = str(payload[key])
        return payload


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    """Write ``data`` to ``path`` atomically via a temporary sibling file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def _atomic_save_safetensors(
    tensors: dict[str, np.ndarray],
    path: Path,
    metadata: dict[str, str] | None = None,
) -> None:
    """Write a ``.safetensors`` file atomically via ``tempfile`` + ``os.replace``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        save_file(tensors, str(tmp_path), metadata=metadata)
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def _file_digests(path: Path) -> dict[str, str]:
    """Compute SHA-256 and BLAKE2b-256 hex digests for ``path``."""
    data = path.read_bytes()
    return {
        "sha256": hashlib.sha256(data).hexdigest(),
        "blake2b": hashlib.blake2b(data, digest_size=32).hexdigest(),
    }


def _coerce_example_text(item: str | Mapping[str, Any]) -> str:
    """Extract text content from either a string or a mapping record."""
    if isinstance(item, str):
        return item
    if isinstance(item, Mapping):
        parts: list[str] = []
        for key in ("text", "code", "fact", "rule", "prompt", "completion", "output"):
            val = item.get(key)
            if isinstance(val, str) and val.strip():
                parts.append(val)
        return "\n".join(parts)
    raise TypeError(f"Expected str or Mapping for verified example, got {type(item).__name__}")


def _normalize_numeric_literal(raw: str) -> str:
    """Strip visual underscore separators from numeric literals."""
    return raw.replace("_", "")


def _seed_for_token(token: str, seed: int) -> int:
    """Derive a deterministic 64-bit RNG seed from ``(seed, token)``."""
    digest = hashlib.blake2b(
        f"{seed}:{token}".encode("utf-8"),
        digest_size=8,
    ).digest()
    return int.from_bytes(digest, "little", signed=False)


def vsa_atom_vector(
    token: str,
    dim: int = EGM_VSA_DIM,
    seed: int = DEFAULT_VSA_SEED,
    binding_mode: str = "circular_conv",
) -> np.ndarray:
    """Generate a deterministic unit-norm VSA basis vector for ``token``.

    - In ``"circular_conv"`` mode, generates a unitary real Holographic Reduced
      Representation vector whose Fourier bins have unit complex magnitude,
      making circular involution an exact algebraic inverse.
    - In ``"elementwise"`` mode, generates a scaled bipolar Rademacher vector in
      ``{-1/sqrt(dim), +1/sqrt(dim)}``, making elementwise multiplication an
      exact self-inverse.
    """
    if dim < 8 or dim % 2 != 0:
        raise ValueError(f"VSA dim must be an even integer >= 8, got {dim}")
    if binding_mode not in _VALID_BINDING_MODES:
        raise ValueError(
            f"Unsupported binding_mode {binding_mode!r}; expected one of {sorted(_VALID_BINDING_MODES)}"
        )

    rng = np.random.default_rng(_seed_for_token(token, seed))
    if binding_mode == "elementwise":
        signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float64), size=dim)
        vec = signs / np.sqrt(float(dim))
        return vec.astype(np.float32)

    # Unitary HRR vector: unit-magnitude Fourier spectrum -> exact involution inverse.
    n_complex = dim // 2 + 1
    phases = rng.uniform(0.0, 2.0 * np.pi, size=n_complex)
    spectrum = np.exp(1j * phases)
    spectrum[0] = 1.0 if rng.random() >= 0.5 else -1.0
    spectrum[-1] = 1.0 if rng.random() >= 0.5 else -1.0
    vec = np.fft.irfft(spectrum, n=dim)
    norm = float(np.linalg.norm(vec))
    if norm > 0.0:
        vec = vec / norm
    return vec.astype(np.float32)


def vsa_bind(a: np.ndarray, b: np.ndarray, mode: str = "circular_conv") -> np.ndarray:
    """Bind two VSA vectors via circular convolution or elementwise multiplication."""
    if mode not in _VALID_BINDING_MODES:
        raise ValueError(f"Unsupported binding mode {mode!r}")
    a64 = np.asarray(a, dtype=np.float64)
    b64 = np.asarray(b, dtype=np.float64)
    if a64.shape != b64.shape or a64.ndim != 1:
        raise ValueError(f"Expected matching 1D vectors, got {a64.shape} and {b64.shape}")

    if mode == "elementwise":
        # Preserve unit scale: each component is +/- 1/sqrt(D), so scale by sqrt(D).
        bound = (a64 * b64) * np.sqrt(float(a64.shape[0]))
        return bound.astype(np.float32)

    bound = np.fft.irfft(np.fft.rfft(a64) * np.fft.rfft(b64), n=a64.shape[0])
    return bound.astype(np.float32)


def vsa_unbind(bound: np.ndarray, key: np.ndarray, mode: str = "circular_conv") -> np.ndarray:
    """Approximately invert :func:`vsa_bind` to recover the paired vector."""
    if mode not in _VALID_BINDING_MODES:
        raise ValueError(f"Unsupported binding mode {mode!r}")
    k64 = np.asarray(key, dtype=np.float64)
    if mode == "elementwise":
        return vsa_bind(bound, k64, mode="elementwise")

    inv_key = np.empty_like(k64)
    inv_key[0] = k64[0]
    inv_key[1:] = k64[:0:-1]
    return vsa_bind(bound, inv_key, mode="circular_conv")


def encode_triple_vsa(
    subject: str,
    relation: str,
    obj: str,
    *,
    dim: int = EGM_VSA_DIM,
    seed: int = DEFAULT_VSA_SEED,
    binding_mode: str = "circular_conv",
) -> np.ndarray:
    """Encode a ``(subject, relation, object)`` triple as a role-bound VSA vector."""
    v_s = vsa_bind(
        vsa_atom_vector(f"atom:{subject}", dim=dim, seed=seed, binding_mode=binding_mode),
        vsa_atom_vector("role:subject", dim=dim, seed=seed, binding_mode=binding_mode),
        mode=binding_mode,
    )
    v_r = vsa_bind(
        vsa_atom_vector(f"atom:{relation}", dim=dim, seed=seed, binding_mode=binding_mode),
        vsa_atom_vector("role:relation", dim=dim, seed=seed, binding_mode=binding_mode),
        mode=binding_mode,
    )
    v_o = vsa_bind(
        vsa_atom_vector(f"atom:{obj}", dim=dim, seed=seed, binding_mode=binding_mode),
        vsa_atom_vector("role:object", dim=dim, seed=seed, binding_mode=binding_mode),
        mode=binding_mode,
    )
    sr = vsa_bind(v_s, v_r, mode=binding_mode)
    triple_vec = vsa_bind(sr, v_o, mode=binding_mode).astype(np.float64)
    norm = float(np.linalg.norm(triple_vec))
    if norm > 0.0:
        triple_vec /= norm
    return triple_vec.astype(np.float32)


def query_vsa_object(
    superposition: np.ndarray,
    subject: str,
    relation: str,
    candidate_obj: str,
    *,
    seed: int = DEFAULT_VSA_SEED,
    binding_mode: str = "circular_conv",
) -> float:
    """Return cosine similarity between unbound ``(subject, relation)`` and ``candidate_obj``."""
    dim = int(np.asarray(superposition).shape[0])
    v_s = vsa_bind(
        vsa_atom_vector(f"atom:{subject}", dim=dim, seed=seed, binding_mode=binding_mode),
        vsa_atom_vector("role:subject", dim=dim, seed=seed, binding_mode=binding_mode),
        mode=binding_mode,
    )
    v_r = vsa_bind(
        vsa_atom_vector(f"atom:{relation}", dim=dim, seed=seed, binding_mode=binding_mode),
        vsa_atom_vector("role:relation", dim=dim, seed=seed, binding_mode=binding_mode),
        mode=binding_mode,
    )
    v_o = vsa_bind(
        vsa_atom_vector(f"atom:{candidate_obj}", dim=dim, seed=seed, binding_mode=binding_mode),
        vsa_atom_vector("role:object", dim=dim, seed=seed, binding_mode=binding_mode),
        mode=binding_mode,
    )
    recovered = vsa_unbind(superposition, vsa_bind(v_s, v_r, mode=binding_mode), mode=binding_mode)
    denom = float(np.linalg.norm(recovered) * np.linalg.norm(v_o))
    if denom <= 1e-12:
        return 0.0
    return float(np.dot(recovered.astype(np.float64), v_o.astype(np.float64)) / denom)


def _mine_single_example(
    text: str,
    source_index: int,
) -> tuple[list[SymbolicTriple], list[tuple[str, str, str, str, str]]]:
    """Extract symbolic triples and raw rule tuples from one verified snippet."""
    triples: list[SymbolicTriple] = []
    raw_rules: list[tuple[str, str, str, str, str]] = []

    for match in _RE_OFFSETOF.finditer(text):
        typ, field_name, _op, val_raw = match.groups()
        val = _normalize_numeric_literal(val_raw)
        triples.append(SymbolicTriple(f"{typ}.{field_name}", "offsetof", val, source_index))
        raw_rules.append(
            ("abi_offset", f"offsetof({typ}, {field_name})", "==", val, match.group(0).strip())
        )

    for match in _RE_SIZE_ALIGN.finditer(text):
        fn_name, typ, _op, val_raw = match.groups()
        val = _normalize_numeric_literal(val_raw)
        kind = "abi_size" if fn_name == "sizeof" else "abi_align"
        triples.append(SymbolicTriple(typ, fn_name, val, source_index))
        raw_rules.append((kind, f"{fn_name}({typ})", "==", val, match.group(0).strip()))

    for match in _RE_BIT_INVARIANT.finditer(text):
        lhs, bit_op, mask_raw, cmp_op, rhs_raw = match.groups()
        mask = _normalize_numeric_literal(mask_raw)
        rhs = _normalize_numeric_literal(rhs_raw)
        triples.append(SymbolicTriple(lhs, f"{bit_op}_{mask}_{cmp_op}", rhs, source_index))
        raw_rules.append(
            ("bit_invariant", f"{lhs} {bit_op} {mask}", cmp_op, rhs, match.group(0).strip())
        )

    for match in _RE_HEX_ASSIGN.finditer(text):
        ident, _op, hex_raw = match.groups()
        hex_val = _normalize_numeric_literal(hex_raw)
        triples.append(SymbolicTriple(ident, "equals", hex_val, source_index))
        raw_rules.append(("register_assign", ident, "==", hex_val, match.group(0).strip()))

    for match in _RE_UPPER_DEC_ASSIGN.finditer(text):
        ident, _op, dec_raw = match.groups()
        dec_val = _normalize_numeric_literal(dec_raw)
        triples.append(SymbolicTriple(ident, "equals", dec_val, source_index))
        raw_rules.append(("abi_constant", ident, "==", dec_val, match.group(0).strip()))

    for match in _RE_INVARIANT_LINE.finditer(text):
        cond = match.group(1).strip()
        raw_rules.append(("invariant", cond, "holds", "true", match.group(0).strip()))

    for match in _RE_TUPLE_TRIPLE.finditer(text):
        subj, rel, obj = match.groups()
        triples.append(SymbolicTriple(subj, rel, obj, source_index))

    for match in _RE_ARROW_TRIPLE.finditer(text):
        subj, rel, obj = match.groups()
        triples.append(SymbolicTriple(subj, rel, obj, source_index))

    for match in _RE_RELATIONAL_TRIPLE.finditer(text):
        subj, rel, obj = match.groups()
        triples.append(SymbolicTriple(subj, rel, obj, source_index))

    return triples, raw_rules


def _build_handbook_fsm_doc(
    triples: Sequence[SymbolicTriple],
    rules: Sequence[HandbookRule],
    *,
    dim: int,
    binding_mode: str,
) -> dict[str, Any]:
    """Assemble the TOML-serializable ``.handbook`` hard FSM rule document."""
    return {
        "handbook": {
            "schema": HANDBOOK_FSM_SCHEMA,
            "rule_count": len(rules),
            "triple_count": len(triples),
            "vsa_tensor": "egm.vsa_superposition",
            "vsa_dim": dim,
            "vsa_bytes": dim * 4,
            "binding_mode": binding_mode,
            "initial_state": "S0_IDLE",
            "terminal_states": ["S_VERIFIED", "S_REJECTED"],
        },
        "fsm": {
            "states": [
                "S0_IDLE",
                "S1_EXTRACT_FACT",
                "S2_CHECK_RULES",
                "S_VERIFIED",
                "S_REJECTED",
            ],
            "deterministic": True,
            "transitions": [
                {
                    "from": "S0_IDLE",
                    "on_event": "claim_received",
                    "to": "S1_EXTRACT_FACT",
                    "guard": "non_empty_claim",
                },
                {
                    "from": "S1_EXTRACT_FACT",
                    "on_event": "symbol_matched",
                    "to": "S2_CHECK_RULES",
                    "guard": "symbol_in_handbook",
                },
                {
                    "from": "S2_CHECK_RULES",
                    "on_event": "invariant_satisfied",
                    "to": "S_VERIFIED",
                    "guard": "all_matching_rules_pass",
                },
                {
                    "from": "S2_CHECK_RULES",
                    "on_event": "invariant_violated",
                    "to": "S_REJECTED",
                    "guard": "any_matching_rule_fails",
                },
            ],
        },
        "rules": [
            {
                "id": rule.rule_id,
                "kind": rule.kind,
                "symbol": rule.symbol,
                "operator": rule.operator,
                "expected": rule.expected,
                "raw": rule.raw,
                "source_index": rule.source_index,
                "on_match": "S_VERIFIED",
                "on_violation": "S_REJECTED",
            }
            for rule in rules
        ],
        "triples": [
            {
                "subject": t.subject,
                "relation": t.relation,
                "object": t.obj,
                "source_index": t.source_index,
            }
            for t in triples
        ],
    }


def extract_facts_and_rules(
    verified_examples: Sequence[str | Mapping[str, Any]],
    *,
    out_dir: str | Path | None = None,
    dim: int = EGM_VSA_DIM,
    seed: int = DEFAULT_VSA_SEED,
    binding_mode: str = "circular_conv",
) -> FactsAndRulesResult:
    """Mine symbolic triples & invariant rules and pack them into 16 KB VSA + FSM TOML.

    Writes ``egm_16kb.safetensors`` (``4096 x float32``, exact 16,384-byte tensor)
    and ``handbook_fsm.toml`` when ``out_dir`` is provided.
    """
    if dim != EGM_VSA_DIM:
        raise ValueError(
            f"egm_16kb requires dim={EGM_VSA_DIM} (16384 bytes float32), got {dim}"
        )
    if binding_mode not in _VALID_BINDING_MODES:
        raise ValueError(
            f"Unsupported binding_mode {binding_mode!r}; expected one of {sorted(_VALID_BINDING_MODES)}"
        )

    dedup_triples: list[SymbolicTriple] = []
    seen_triples: set[tuple[str, str, str]] = set()
    dedup_rules: list[HandbookRule] = []
    seen_rules: set[tuple[str, str, str, str]] = set()

    for idx, item in enumerate(verified_examples):
        text = _coerce_example_text(item)
        triples, raw_rules = _mine_single_example(text, idx)

        for triple in triples:
            key = triple.as_tuple()
            if key not in seen_triples:
                seen_triples.add(key)
                dedup_triples.append(triple)

        for kind, symbol, operator, expected, raw in raw_rules:
            rkey = (kind, symbol, operator, expected)
            if rkey not in seen_rules:
                seen_rules.add(rkey)
                rule_id = f"R{len(dedup_rules) + 1:04d}"
                dedup_rules.append(
                    HandbookRule(
                        rule_id=rule_id,
                        kind=kind,
                        symbol=symbol,
                        operator=operator,
                        expected=expected,
                        raw=raw,
                        source_index=idx,
                    )
                )

    superposition = np.zeros(dim, dtype=np.float64)
    for triple in dedup_triples:
        superposition += encode_triple_vsa(
            triple.subject,
            triple.relation,
            triple.obj,
            dim=dim,
            seed=seed,
            binding_mode=binding_mode,
        ).astype(np.float64)

    norm = float(np.linalg.norm(superposition))
    if norm > 0.0:
        superposition /= norm
    vsa_f32 = np.ascontiguousarray(superposition, dtype=np.float32)

    handbook_doc = _build_handbook_fsm_doc(
        dedup_triples,
        dedup_rules,
        dim=dim,
        binding_mode=binding_mode,
    )

    egm_path: Path | None = None
    handbook_path: Path | None = None
    if out_dir is not None:
        target_dir = Path(out_dir)
        target_dir.mkdir(parents=True, exist_ok=True)
        egm_path = target_dir / "egm_16kb.safetensors"
        handbook_path = target_dir / "handbook_fsm.toml"

        _atomic_save_safetensors(
            {"egm.vsa_superposition": vsa_f32},
            egm_path,
            metadata={
                "schema": EGM_VSA_SCHEMA,
                "dim": str(dim),
                "bytes": str(vsa_f32.nbytes),
                "triple_count": str(len(dedup_triples)),
                "binding_mode": binding_mode,
            },
        )
        _atomic_write_bytes(handbook_path, tomli_w.dumps(handbook_doc).encode("utf-8"))

    return FactsAndRulesResult(
        triples=tuple(dedup_triples),
        rules=tuple(dedup_rules),
        vsa_vector=vsa_f32,
        handbook_doc=handbook_doc,
        egm_bytes=int(vsa_f32.nbytes),
        binding_mode=binding_mode,
        seed=seed,
        egm_path=egm_path,
        handbook_path=handbook_path,
    )


def extract_steering_vectors(
    h_mid_base: np.ndarray,
    h_mid_lora: np.ndarray,
    *,
    k: int = 8,
    variance_threshold: float | None = None,
    out_dir: str | Path | None = None,
) -> SteeringExtractionResult:
    """Extract top-``k`` right singular steering directions from ``h_mid_lora - h_mid_base``.

    Saves ``steering.basis`` (``r x d``, ``float32``) and ``steering.weights``
    (``r``, ``float32``) into ``steering_vectors.safetensors`` when ``out_dir``
    is provided.
    """
    base = np.asarray(h_mid_base, dtype=np.float64)
    lora = np.asarray(h_mid_lora, dtype=np.float64)

    if base.ndim != 2 or lora.ndim != 2:
        raise ValueError(
            f"Expected 2D arrays (N, d) for h_mid_base and h_mid_lora, got {base.shape} and {lora.shape}"
        )
    if base.shape != lora.shape:
        raise ValueError(
            f"Shape mismatch: h_mid_base {base.shape} != h_mid_lora {lora.shape}"
        )
    if base.shape[0] < 1 or base.shape[1] < 1:
        raise ValueError(f"Expected non-empty activations, got shape {base.shape}")
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    if variance_threshold is not None and not (0.0 < variance_threshold <= 1.0):
        raise ValueError(
            f"variance_threshold must be in (0.0, 1.0], got {variance_threshold}"
        )

    delta_h = lora - base
    _u, singular_values, vt = np.linalg.svd(delta_h, full_matrices=False)

    energies = singular_values ** 2
    total_energy = float(np.sum(energies))
    max_rank = min(k, int(singular_values.shape[0]))

    if variance_threshold is not None and total_energy > 0.0:
        cum = np.cumsum(energies[:max_rank]) / total_energy
        hits = np.nonzero(cum >= variance_threshold)[0]
        rank = int(hits[0]) + 1 if hits.size > 0 else max_rank
    else:
        rank = max_rank

    basis = np.ascontiguousarray(vt[:rank], dtype=np.float32)
    weights = np.ascontiguousarray(singular_values[:rank], dtype=np.float32)

    if total_energy > 0.0:
        evr = np.ascontiguousarray(energies[:rank] / total_energy, dtype=np.float32)
        cum_evr = float(np.sum(evr))
    else:
        evr = np.zeros((rank,), dtype=np.float32)
        cum_evr = 0.0

    steering_path: Path | None = None
    file_bytes: int | None = None
    if out_dir is not None:
        target_dir = Path(out_dir)
        target_dir.mkdir(parents=True, exist_ok=True)
        steering_path = target_dir / "steering_vectors.safetensors"
        _atomic_save_safetensors(
            {
                "steering.basis": basis,
                "steering.weights": weights,
            },
            steering_path,
            metadata={
                "schema": "soma.steering/0.1",
                "rank": str(rank),
                "hidden_dim": str(base.shape[1]),
                "cumulative_variance_ratio": f"{cum_evr:.6f}",
            },
        )
        file_bytes = int(steering_path.stat().st_size)

    return SteeringExtractionResult(
        basis=basis,
        weights=weights,
        explained_variance_ratio=evr,
        cumulative_variance_ratio=cum_evr,
        total_energy=total_energy,
        rank=rank,
        hidden_dim=int(base.shape[1]),
        steering_path=steering_path,
        file_bytes=file_bytes,
    )


def _unpack_key_value_pairs(
    keys_or_pairs: Sequence[tuple[np.ndarray, np.ndarray]] | tuple[np.ndarray, np.ndarray] | np.ndarray,
    values: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Normalize ``(keys, values)`` inputs into two float64 ``(M, d_state)`` arrays."""
    if values is not None:
        k_arr = np.asarray(keys_or_pairs, dtype=np.float64)
        v_arr = np.asarray(values, dtype=np.float64)
    elif isinstance(keys_or_pairs, tuple) and len(keys_or_pairs) == 2:
        first = np.asarray(keys_or_pairs[0], dtype=np.float64)
        second = np.asarray(keys_or_pairs[1], dtype=np.float64)
        if first.ndim == 2 and second.ndim == 2:
            k_arr, v_arr = first, second
        else:
            k_arr = np.stack([np.asarray(p[0], dtype=np.float64) for p in keys_or_pairs], axis=0)
            v_arr = np.stack([np.asarray(p[1], dtype=np.float64) for p in keys_or_pairs], axis=0)
    else:
        pair_list = list(keys_or_pairs)
        if not pair_list:
            raise ValueError("Expected at least one (key, value) activation pair")
        k_arr = np.stack([np.asarray(p[0], dtype=np.float64) for p in pair_list], axis=0)
        v_arr = np.stack([np.asarray(p[1], dtype=np.float64) for p in pair_list], axis=0)

    if k_arr.ndim != 2 or v_arr.ndim != 2:
        raise ValueError(f"Expected 2D key/value matrices, got {k_arr.shape} and {v_arr.shape}")
    if k_arr.shape != v_arr.shape:
        raise ValueError(f"Key/value shape mismatch: {k_arr.shape} != {v_arr.shape}")
    if k_arr.shape[0] < 1 or k_arr.shape[1] < 1:
        raise ValueError(f"Expected non-empty key/value pairs, got shape {k_arr.shape}")
    if k_arr.shape[1] != v_arr.shape[1]:
        raise ValueError("Square fast-weight state requires key_dim == value_dim")
    return k_arr, v_arr


def compile_fast_weight_snapshot(
    keys_or_pairs: Sequence[tuple[np.ndarray, np.ndarray]] | tuple[np.ndarray, np.ndarray] | np.ndarray,
    values: np.ndarray | None = None,
    *,
    out_dir: str | Path | None = None,
    beta: float = 0.01,
    eta: float = 1.0,
    normalize_keys: bool = True,
    delta_rule: bool = False,
    initial_state: np.ndarray | None = None,
) -> FastWeightSnapshotResult:
    """Compile verified ``(key, value)`` pairs into a frozen fast-weight matrix ``S_skill``.

    Applies the Gated DeltaNet-2 / Titans linear fast-weight recurrence::

        S_t = (1 - beta) * S_{t-1} + eta * (v_t (x) k_t)

    and freezes ``S_skill`` (``d_state x d_state``, ``float32``) into
    ``fast_weight_snapshot.safetensors`` under ``snapshot.state_matrix``.
    """
    if not (0.0 <= beta < 1.0):
        raise ValueError(f"beta must be in [0.0, 1.0), got {beta}")
    if eta <= 0.0:
        raise ValueError(f"eta must be > 0.0, got {eta}")

    keys, vals = _unpack_key_value_pairs(keys_or_pairs, values)
    num_pairs, d_state = keys.shape

    if initial_state is not None:
        state = np.asarray(initial_state, dtype=np.float64).copy()
        if state.shape != (d_state, d_state):
            raise ValueError(
                f"initial_state must have shape {(d_state, d_state)}, got {state.shape}"
            )
    else:
        state = np.zeros((d_state, d_state), dtype=np.float64)

    decay = 1.0 - float(beta)
    eta_f = float(eta)
    for t in range(num_pairs):
        k_t = keys[t]
        if normalize_keys:
            k_norm = float(np.linalg.norm(k_t))
            if k_norm > 1e-12:
                k_t = k_t / k_norm
        v_t = vals[t]
        if delta_rule:
            v_t = v_t - (state @ k_t)
        state = decay * state + eta_f * np.outer(v_t, k_t)

    state_f32 = np.ascontiguousarray(state, dtype=np.float32)

    snapshot_path: Path | None = None
    file_bytes: int | None = None
    if out_dir is not None:
        target_dir = Path(out_dir)
        target_dir.mkdir(parents=True, exist_ok=True)
        snapshot_path = target_dir / "fast_weight_snapshot.safetensors"
        _atomic_save_safetensors(
            {"snapshot.state_matrix": state_f32},
            snapshot_path,
            metadata={
                "schema": "soma.fast_weight_snapshot/0.1",
                "d_state": str(d_state),
                "num_pairs": str(num_pairs),
                "beta": str(beta),
                "eta": str(eta),
            },
        )
        file_bytes = int(snapshot_path.stat().st_size)

    return FastWeightSnapshotResult(
        state_matrix=state_f32,
        d_state=d_state,
        num_pairs=num_pairs,
        beta=float(beta),
        eta=float(eta),
        normalize_keys=normalize_keys,
        delta_rule=delta_rule,
        snapshot_path=snapshot_path,
        file_bytes=file_bytes,
    )


def recall_from_fast_weight_snapshot(
    state_matrix: np.ndarray,
    queries: np.ndarray,
    *,
    normalize_queries: bool = True,
) -> np.ndarray:
    """Recall value vectors from a frozen ``S_skill`` matrix for query vector(s)."""
    s = np.asarray(state_matrix, dtype=np.float64)
    q = np.asarray(queries, dtype=np.float64)
    single = q.ndim == 1
    if single:
        q = q[None, :]
    if normalize_queries:
        norms = np.linalg.norm(q, axis=-1, keepdims=True)
        q = np.where(norms > 1e-12, q / np.maximum(norms, 1e-12), q)
    out = (q @ s.T).astype(np.float32)
    return out[0] if single else out


def _resolve_lora_size_bytes(
    lora_size_bytes: int | None,
    lora_path: str | Path | None,
) -> int:
    """Resolve the baseline LoRA byte size for compression-ratio accounting."""
    if lora_size_bytes is not None:
        if lora_size_bytes <= 0:
            raise ValueError(f"lora_size_bytes must be > 0, got {lora_size_bytes}")
        return int(lora_size_bytes)

    if lora_path is not None:
        p = Path(lora_path)
        if not p.exists():
            raise FileNotFoundError(f"LoRA path does not exist: {p}")
        if p.is_file():
            size = int(p.stat().st_size)
        else:
            size = sum(int(f.stat().st_size) for f in p.rglob("*") if f.is_file())
        if size <= 0:
            raise ValueError(f"Resolved LoRA byte size must be > 0, got {size}")
        return size

    return DEFAULT_LORA_SIZE_BYTES


def transmute_lora_to_capsule(
    out_dir: str | Path,
    *,
    verified_examples: Sequence[str | Mapping[str, Any]],
    h_mid_base: np.ndarray,
    h_mid_lora: np.ndarray,
    fast_weight_pairs: Sequence[tuple[np.ndarray, np.ndarray]] | tuple[np.ndarray, np.ndarray],
    capsule_name: str = "soma-capsule",
    lora_size_bytes: int | None = None,
    lora_path: str | Path | None = None,
    steering_k: int = 8,
    steering_variance_threshold: float | None = None,
    vsa_seed: int = DEFAULT_VSA_SEED,
    vsa_binding_mode: str = "circular_conv",
    fast_weight_beta: float = 0.01,
    fast_weight_eta: float = 1.0,
    fast_weight_normalize_keys: bool = True,
    fast_weight_delta_rule: bool = False,
) -> TransmuteReport:
    """Transmute a legacy LoRA + verified examples into a spine-agnostic ``.capsule``.

    Writes into ``out_dir``:
    - ``egm_16kb.safetensors`` (exact ``16384``-byte VSA vector)
    - ``handbook_fsm.toml`` (hard deterministic FSM rules)
    - ``steering_vectors.safetensors`` (top-``k`` SVD steering basis & weights)
    - ``fast_weight_snapshot.safetensors`` (frozen ``S_skill`` matrix)
    - ``capsule.json`` (``schema = "soma.capsule/0.1"`` with SHA-256 & BLAKE2b digests)
    """
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    nominal_lora_bytes = _resolve_lora_size_bytes(lora_size_bytes, lora_path)

    facts_res = extract_facts_and_rules(
        verified_examples,
        out_dir=target_dir,
        seed=vsa_seed,
        binding_mode=vsa_binding_mode,
    )
    steering_res = extract_steering_vectors(
        h_mid_base,
        h_mid_lora,
        k=steering_k,
        variance_threshold=steering_variance_threshold,
        out_dir=target_dir,
    )
    snapshot_res = compile_fast_weight_snapshot(
        fast_weight_pairs,
        out_dir=target_dir,
        beta=fast_weight_beta,
        eta=fast_weight_eta,
        normalize_keys=fast_weight_normalize_keys,
        delta_rule=fast_weight_delta_rule,
    )

    assert facts_res.egm_path is not None
    assert facts_res.handbook_path is not None
    assert steering_res.steering_path is not None
    assert snapshot_res.snapshot_path is not None

    egm_file_bytes = int(facts_res.egm_path.stat().st_size)
    handbook_bytes = int(facts_res.handbook_path.stat().st_size)
    steering_bytes = int(steering_res.steering_path.stat().st_size)
    snapshot_bytes = int(snapshot_res.snapshot_path.stat().st_size)
    total_capsule_bytes = egm_file_bytes + handbook_bytes + steering_bytes + snapshot_bytes
    compression_ratio = float(nominal_lora_bytes) / float(total_capsule_bytes)

    digests = {
        "egm_16kb": _file_digests(facts_res.egm_path),
        "handbook_fsm": _file_digests(facts_res.handbook_path),
        "steering_vectors": _file_digests(steering_res.steering_path),
        "fast_weight_snapshot": _file_digests(snapshot_res.snapshot_path),
    }

    manifest: dict[str, Any] = {
        "schema": CAPSULE_SCHEMA,
        "capsule_name": capsule_name,
        "spine_agnostic": True,
        "lora_size_bytes": nominal_lora_bytes,
        "egm_16kb_bytes": facts_res.egm_bytes,
        "handbook_bytes": handbook_bytes,
        "steering_bytes": steering_bytes,
        "snapshot_bytes": snapshot_bytes,
        "total_capsule_bytes": total_capsule_bytes,
        "compression_ratio_vs_lora": compression_ratio,
        "facts": {
            "triple_count": len(facts_res.triples),
            "rule_count": len(facts_res.rules),
            "vsa_dim": EGM_VSA_DIM,
            "binding_mode": facts_res.binding_mode,
        },
        "steering": {
            "rank": steering_res.rank,
            "hidden_dim": steering_res.hidden_dim,
            "explained_variance_ratio": steering_res.cumulative_variance_ratio,
            "singular_weights": [float(w) for w in steering_res.weights],
        },
        "fast_weight_snapshot": {
            "d_state": snapshot_res.d_state,
            "num_pairs": snapshot_res.num_pairs,
            "beta": snapshot_res.beta,
            "eta": snapshot_res.eta,
            "normalize_keys": snapshot_res.normalize_keys,
            "delta_rule": snapshot_res.delta_rule,
        },
        "artifacts": {
            "egm_16kb": {
                "path": facts_res.egm_path.name,
                "bytes": egm_file_bytes,
                "tensor_bytes": facts_res.egm_bytes,
                **digests["egm_16kb"],
            },
            "handbook_fsm": {
                "path": facts_res.handbook_path.name,
                "bytes": handbook_bytes,
                **digests["handbook_fsm"],
            },
            "steering_vectors": {
                "path": steering_res.steering_path.name,
                "bytes": steering_bytes,
                **digests["steering_vectors"],
            },
            "fast_weight_snapshot": {
                "path": snapshot_res.snapshot_path.name,
                "bytes": snapshot_bytes,
                **digests["fast_weight_snapshot"],
            },
        },
    }

    capsule_json_path = target_dir / "capsule.json"
    _atomic_write_bytes(
        capsule_json_path,
        (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8"),
    )

    return TransmuteReport(
        schema=CAPSULE_SCHEMA,
        capsule_name=capsule_name,
        out_dir=target_dir,
        capsule_json_path=capsule_json_path,
        egm_16kb_path=facts_res.egm_path,
        handbook_fsm_path=facts_res.handbook_path,
        steering_vectors_path=steering_res.steering_path,
        fast_weight_snapshot_path=snapshot_res.snapshot_path,
        egm_16kb_bytes=facts_res.egm_bytes,
        handbook_bytes=handbook_bytes,
        steering_bytes=steering_bytes,
        snapshot_bytes=snapshot_bytes,
        total_capsule_bytes=total_capsule_bytes,
        lora_size_bytes=nominal_lora_bytes,
        compression_ratio_vs_lora=compression_ratio,
        triple_count=len(facts_res.triples),
        rule_count=len(facts_res.rules),
        steering_rank=steering_res.rank,
        steering_explained_variance_ratio=steering_res.cumulative_variance_ratio,
        snapshot_d_state=snapshot_res.d_state,
        snapshot_num_pairs=snapshot_res.num_pairs,
        digests=digests,
    )

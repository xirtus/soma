"""Contrastive energy calibration, GGUF v3 organ export, and `OrganRuntime`.

Packages an EGM model as a first-class `soma.craft/0.2` (`kind = "organ"`)
artifact with:
  - Minimal GGUF v3 binary weight serialization (`write_organ_gguf` / `load_organ_gguf`)
  - Contrastive hinge margin loss & AUROC threshold calibration
  - `export_organ_craft(...)` producing a `soma_contract.verify_craft_dir`-verified craft
  - `OrganRuntime` loading a verified organ craft and settling structs with optional
    `.handbook` hard-clamping
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from pathlib import Path
import struct
from typing import Any, Mapping, Sequence

import numpy as np
import soma_contract as sc
import tomli_w

from .handbook_clamp import HandbookClamp, clamp_struct_constraints, energy_with_clamps
from .model import EGM, _arr
from .structs import N_ALIGN, N_PAD, N_REPRS, N_TYPES, REPRS, TYPES

# -------------------------------------------------------------------- GGUF v3

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_DEFAULT_ALIGNMENT = 32

# GGUF metadata value type tags (GGUF v3 spec)
_GGUF_TYPE_UINT32 = 4
_GGUF_TYPE_INT32 = 5
_GGUF_TYPE_FLOAT32 = 6
_GGUF_TYPE_BOOL = 7
_GGUF_TYPE_STRING = 8
_GGUF_TYPE_UINT64 = 10
_GGUF_TYPE_INT64 = 11
_GGUF_TYPE_FLOAT64 = 12

# ggml_type tags
_GGML_TYPE_F32 = 0
_GGML_TYPE_F64 = 28

_DTYPE_TO_GGML = {
    np.dtype(np.float32): _GGML_TYPE_F32,
    np.dtype(np.float64): _GGML_TYPE_F64,
}
_GGML_TO_DTYPE = {
    _GGML_TYPE_F32: np.dtype("<f4"),
    _GGML_TYPE_F64: np.dtype("<f8"),
}

_TYPE_NAME_TO_ID = {name: i for i, (name, _, _) in enumerate(TYPES)}
_REPR_NAME_TO_ID = {name: i for i, name in enumerate(REPRS)}


def _align_up(offset: int, alignment: int = GGUF_DEFAULT_ALIGNMENT) -> int:
    rem = offset % alignment
    return offset if rem == 0 else offset + (alignment - rem)


def _pack_gguf_string(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _pack_gguf_kv(key: str, value: Any) -> bytes:
    out = bytearray(_pack_gguf_string(key))
    if isinstance(value, bool):
        out += struct.pack("<IB", _GGUF_TYPE_BOOL, 1 if value else 0)
    elif isinstance(value, int):
        if 0 <= value < (1 << 32):
            out += struct.pack("<II", _GGUF_TYPE_UINT32, value)
        elif -(1 << 31) <= value < (1 << 31):
            out += struct.pack("<Ii", _GGUF_TYPE_INT32, value)
        elif value >= 0:
            out += struct.pack("<IQ", _GGUF_TYPE_UINT64, value)
        else:
            out += struct.pack("<Iq", _GGUF_TYPE_INT64, value)
    elif isinstance(value, float):
        out += struct.pack("<Id", _GGUF_TYPE_FLOAT64, value)
    elif isinstance(value, str):
        out += struct.pack("<I", _GGUF_TYPE_STRING)
        out += _pack_gguf_string(value)
    else:
        raise TypeError(f"unsupported GGUF metadata value type for {key!r}: {type(value).__name__}")
    return bytes(out)


def _read_gguf_string(buf: memoryview, pos: int) -> tuple[str, int]:
    (length,) = struct.unpack_from("<Q", buf, pos)
    pos += 8
    raw = bytes(buf[pos : pos + length])
    return raw.decode("utf-8"), pos + length


def _read_gguf_kv(buf: memoryview, pos: int) -> tuple[str, Any, int]:
    key, pos = _read_gguf_string(buf, pos)
    (vtype,) = struct.unpack_from("<I", buf, pos)
    pos += 4
    if vtype == _GGUF_TYPE_UINT32:
        (val,) = struct.unpack_from("<I", buf, pos)
        return key, int(val), pos + 4
    if vtype == _GGUF_TYPE_INT32:
        (val,) = struct.unpack_from("<i", buf, pos)
        return key, int(val), pos + 4
    if vtype == _GGUF_TYPE_FLOAT32:
        (val,) = struct.unpack_from("<f", buf, pos)
        return key, float(val), pos + 4
    if vtype == _GGUF_TYPE_BOOL:
        (val,) = struct.unpack_from("<B", buf, pos)
        return key, bool(val), pos + 1
    if vtype == _GGUF_TYPE_STRING:
        val, pos = _read_gguf_string(buf, pos)
        return key, val, pos
    if vtype == _GGUF_TYPE_UINT64:
        (val,) = struct.unpack_from("<Q", buf, pos)
        return key, int(val), pos + 8
    if vtype == _GGUF_TYPE_INT64:
        (val,) = struct.unpack_from("<q", buf, pos)
        return key, int(val), pos + 8
    if vtype == _GGUF_TYPE_FLOAT64:
        (val,) = struct.unpack_from("<d", buf, pos)
        return key, float(val), pos + 8
    raise ValueError(f"unsupported GGUF metadata value type {vtype} for key {key!r}")


def write_organ_gguf(
    path: Path | str,
    tensors: Mapping[str, np.ndarray],
    metadata: Mapping[str, Any] | None = None,
) -> Path:
    """Write an EGM organ's weights and metadata to a GGUF v3 binary file."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    meta: dict[str, Any] = {"general.architecture": "egm", "general.alignment": GGUF_DEFAULT_ALIGNMENT}
    if metadata:
        meta.update(metadata)
    meta["general.architecture"] = "egm"

    sorted_names = sorted(tensors.keys())
    prepared: list[tuple[str, np.ndarray, int, bytes]] = []
    for name in sorted_names:
        arr = np.asarray(tensors[name])
        if arr.dtype not in _DTYPE_TO_GGML:
            arr = arr.astype(np.float32)
        ggml_type = _DTYPE_TO_GGML[arr.dtype]
        le_dtype = _GGML_TO_DTYPE[ggml_type]
        raw = np.ascontiguousarray(arr, dtype=le_dtype).tobytes()
        prepared.append((name, arr, ggml_type, raw))

    buf = bytearray()
    buf += GGUF_MAGIC
    buf += struct.pack("<IQQ", GGUF_VERSION, len(prepared), len(meta))

    for k in sorted(meta.keys()):
        buf += _pack_gguf_kv(k, meta[k])

    # Tensor descriptors with aligned offsets relative to start of tensor data
    rel_offset = 0
    offsets: list[int] = []
    for name, arr, ggml_type, raw in prepared:
        offsets.append(rel_offset)
        buf += _pack_gguf_string(name)
        buf += struct.pack("<I", arr.ndim)
        for dim in arr.shape:
            buf += struct.pack("<Q", int(dim))
        buf += struct.pack("<IQ", ggml_type, rel_offset)
        rel_offset = _align_up(rel_offset + len(raw), GGUF_DEFAULT_ALIGNMENT)

    # Align start of tensor data section
    data_start = _align_up(len(buf), GGUF_DEFAULT_ALIGNMENT)
    if data_start > len(buf):
        buf += b"\x00" * (data_start - len(buf))

    # Write tensor payloads
    for (_, _, _, raw), rel in zip(prepared, offsets):
        target_pos = data_start + rel
        if target_pos > len(buf):
            buf += b"\x00" * (target_pos - len(buf))
        buf += raw

    out_path.write_bytes(bytes(buf))
    return out_path


def load_organ_gguf(path: Path | str) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Read a GGUF v3 EGM organ file and return `(metadata, tensors)`."""
    data = Path(path).read_bytes()
    if len(data) < 24:
        raise ValueError(f"GGUF file too short: {len(data)} bytes")

    buf = memoryview(data)
    magic = bytes(buf[:4])
    if magic != GGUF_MAGIC:
        raise ValueError(f"invalid GGUF magic: {magic!r}")

    version, tensor_count, kv_count = struct.unpack_from("<IQQ", buf, 4)
    if version != GGUF_VERSION:
        raise ValueError(f"unsupported GGUF version: {version} (expected {GGUF_VERSION})")

    pos = 24
    metadata: dict[str, Any] = {}
    for _ in range(kv_count):
        k, v, pos = _read_gguf_kv(buf, pos)
        metadata[k] = v

    alignment = int(metadata.get("general.alignment", GGUF_DEFAULT_ALIGNMENT))

    infos: list[tuple[str, tuple[int, ...], int, int]] = []
    for _ in range(tensor_count):
        name, pos = _read_gguf_string(buf, pos)
        (ndim,) = struct.unpack_from("<I", buf, pos)
        pos += 4
        dims = tuple(int(struct.unpack_from("<Q", buf, pos + 8 * i)[0]) for i in range(ndim))
        pos += 8 * ndim
        ggml_type, offset = struct.unpack_from("<IQ", buf, pos)
        pos += 12
        infos.append((name, dims, ggml_type, offset))

    data_start = _align_up(pos, alignment)
    tensors: dict[str, np.ndarray] = {}
    for name, dims, ggml_type, offset in infos:
        if ggml_type not in _GGML_TO_DTYPE:
            raise ValueError(f"unsupported ggml tensor type {ggml_type} for tensor {name!r}")
        dt = _GGML_TO_DTYPE[ggml_type]
        n_elem = int(np.prod(dims)) if dims else 1
        n_bytes = n_elem * dt.itemsize
        start = data_start + offset
        end = start + n_bytes
        if end > len(data):
            raise ValueError(f"tensor {name!r} extends past EOF ({end} > {len(data)})")
        arr = np.frombuffer(buf[start:end], dtype=dt).reshape(dims).astype(dt.newbyteorder("="), copy=True)
        tensors[name] = arr

    return metadata, tensors


# ------------------------------------------- Contrastive energy & calibration

def contrastive_energy_margin(
    pos_energy: float | np.ndarray,
    neg_energy: float | np.ndarray,
    margin: float = 1.0,
) -> float:
    """Contrastive hinge loss pushing invalid energies above valid energies by `margin`.

        L = mean(max(0, margin + E_pos - E_neg))
    """
    pos = np.asarray(pos_energy, dtype=np.float64)
    neg = np.asarray(neg_energy, dtype=np.float64)
    hinge = np.maximum(0.0, float(margin) + pos - neg)
    return float(np.mean(hinge))


def contrastive_energy_margin_grad(
    pos_energy: float | np.ndarray,
    neg_energy: float | np.ndarray,
    margin: float = 1.0,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Return `(loss, dL/dE_pos, dL/dE_neg)` for `contrastive_energy_margin`."""
    pos, neg = np.broadcast_arrays(
        np.asarray(pos_energy, dtype=np.float64),
        np.asarray(neg_energy, dtype=np.float64),
    )
    diff = float(margin) + pos - neg
    active = (diff > 0.0).astype(np.float64)
    loss = float(np.mean(np.maximum(0.0, diff)))
    scale = 1.0 / float(active.size)
    d_pos = active * scale
    d_neg = -d_pos
    return loss, d_pos, d_neg


def calibrate_energy_threshold(
    pos_energies: Sequence[float] | np.ndarray,
    neg_energies: Sequence[float] | np.ndarray,
) -> dict[str, float]:
    """Calibrate an energy threshold separating valid (low-E) from invalid (high-E) states.

    Returns a dict with:
      - `threshold`: optimal energy cutoff `tau` (predict valid iff `E <= tau`)
      - `auroc`: exact Mann-Whitney U AUROC in `[0.0, 1.0]`
      - `tpr`: true positive rate at `threshold`
      - `fpr`: false positive rate at `threshold`
      - `accuracy`: overall classification accuracy at `threshold`
    """
    pos = np.asarray(pos_energies, dtype=np.float64).ravel()
    neg = np.asarray(neg_energies, dtype=np.float64).ravel()
    if pos.size == 0 or neg.size == 0:
        raise ValueError("pos_energies and neg_energies must both be non-empty")

    # Exact AUROC: P(E_pos < E_neg) + 0.5 * P(E_pos == E_neg)
    # Using broadcasting for clarity and exact tie handling (handles +inf cleanly).
    lt = (pos[:, None] < neg[None, :]).sum()
    eq = (pos[:, None] == neg[None, :]).sum()
    auroc = float((lt + 0.5 * eq) / (pos.size * neg.size))

    finite_vals = np.unique(np.concatenate([pos[np.isfinite(pos)], neg[np.isfinite(neg)]]))
    if finite_vals.size == 0:
        return dict(threshold=0.0, auroc=auroc, tpr=0.0, fpr=0.0, accuracy=0.5)

    # Candidate thresholds: midpoints between consecutive sorted finite values, plus endpoints
    candidates: list[tuple[float, float]] = []
    if finite_vals.size == 1:
        v = float(finite_vals[0])
        candidates.extend([(v - 1.0, 1.0), (v, 0.0), (v + 1.0, 1.0)])
    else:
        candidates.append((float(finite_vals[0]) - 1.0, 1.0))
        for a, b in zip(finite_vals[:-1], finite_vals[1:]):
            candidates.append((0.5 * float(a + b), 0.5 * float(b - a)))
        candidates.append((float(finite_vals[-1]) + 1.0, 1.0))

    best_j = -2.0
    best_gap = -1.0
    best_thr = candidates[0][0]
    best_tpr = 0.0
    best_fpr = 0.0

    for thr, gap in candidates:
        tpr = float(np.mean(pos <= thr))
        fpr = float(np.mean(neg <= thr))
        j = tpr - fpr
        if j > best_j + 1e-12 or (abs(j - best_j) <= 1e-12 and gap > best_gap):
            best_j = j
            best_gap = gap
            best_thr = thr
            best_tpr = tpr
            best_fpr = fpr

    acc = float((np.sum(pos <= best_thr) + np.sum(neg > best_thr)) / (pos.size + neg.size))
    return dict(
        threshold=float(best_thr),
        auroc=auroc,
        tpr=best_tpr,
        fpr=best_fpr,
        accuracy=acc,
    )


# ----------------------------------------------------------- Organ exporter

def export_organ_craft(
    model_weights: Mapping[str, np.ndarray],
    out_dir: Path | str,
    *,
    name: str,
    version: str,
    base_model_id: str,
    base_hash: str,
    organ_name: str = "struct_layout",
    verifier: str = "repr_c_layout",
    domains: Sequence[str] = ("rust", "c"),
    keywords: Sequence[str] = ("struct", "repr", "layout", "alignment", "padding"),
    trigger_vec: Sequence[float] | None = None,
    description: str = "",
    license: str = "Apache-2.0",
    runtime_id: str = "zebra-organ",
    runtime_version: str = "1",
    gguf_metadata: Mapping[str, Any] | None = None,
) -> Path:
    """Export EGM weights as a verified `soma.craft/0.2` (`kind = "organ"`) craft directory."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    weights_rel = f"organ/{organ_name}.gguf"
    weights_path = out / weights_rel

    meta: dict[str, Any] = {
        "general.architecture": "egm",
        "egm.organ_name": organ_name,
        "egm.verifier": verifier,
    }
    if "W" in model_weights:
        w = np.asarray(model_weights["W"])
        if w.ndim == 3:
            meta["egm.d"] = int(w.shape[-1])
            meta["egm.route"] = bool(w.shape[0] == N_REPRS * N_TYPES)
    if gguf_metadata:
        meta.update(gguf_metadata)

    write_organ_gguf(weights_path, model_weights, metadata=meta)

    files: list[dict[str, Any]] = [
        {
            "path": weights_rel,
            "size": weights_path.stat().st_size,
            "hash": sc.hash_file(weights_path),
            "role": "weights",
        }
    ]

    router: dict[str, Any] = {
        "domains": list(domains),
        "keywords": list(keywords),
    }

    if trigger_vec is not None:
        trigger_rel = "router_trigger.vec"
        trigger_path = out / trigger_rel
        trigger_path.write_text(
            json.dumps([float(x) for x in trigger_vec]),
            encoding="utf-8",
        )
        router["trigger_vec"] = trigger_rel
        files.append(
            {
                "path": trigger_rel,
                "size": trigger_path.stat().st_size,
                "hash": sc.hash_file(trigger_path),
                "role": "router_trigger",
            }
        )

    files.sort(key=lambda e: e["path"].encode("utf-8"))

    doc: dict[str, Any] = {
        "schema": "soma.craft/0.2",
        "name": name,
        "version": version,
        "kind": "organ",
        "description": description or f"EGM organ {organ_name} ({verifier})",
        "license": license,
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "base": {
            "model_id": base_model_id,
            "hash": base_hash,
        },
        "runtime": {
            "id": runtime_id,
            "version": runtime_version,
        },
        "organ": {
            "name": organ_name,
            "format": "gguf",
            "architecture": "egm",
            "weights": weights_rel,
            "verifier": verifier,
            "domains": list(domains),
        },
        "files": files,
        "router": router,
        "provenance": {
            "method": "egm-train",
            "tool": "soma egm/organ export",
        },
    }

    (out / "craft.toml").write_text(tomli_w.dumps(doc), encoding="utf-8")
    sc.verify_craft_dir(out, base_hash=base_hash)
    return out


# ------------------------------------------------------------- OrganRuntime

def _neg_log_softmax(logits: np.ndarray) -> np.ndarray:
    """Convert logits to non-negative soft energies `-log softmax(logits)`."""
    z = np.asarray(logits, dtype=np.float64)
    m = np.max(z, axis=-1, keepdims=True)
    lse = m + np.log(np.sum(np.exp(z - m), axis=-1, keepdims=True))
    return -(z - lse)


class OrganRuntime:
    """Loads a verified `kind = "organ"` craft and settles struct layouts."""

    def __init__(
        self,
        craft_dir: Path | str,
        *,
        base_hash: str | None = None,
        expect_hash: str | None = None,
    ) -> None:
        self.craft_dir = Path(craft_dir)
        self.manifest = sc.verify_craft_dir(
            self.craft_dir,
            expect_hash=expect_hash,
            base_hash=base_hash,
        )
        if self.manifest["kind"] != "organ":
            raise ValueError(f"expected craft kind='organ', got {self.manifest['kind']!r}")

        weights_path = self.craft_dir / self.manifest["organ"]["weights"]
        self.metadata, self.weights = load_organ_gguf(weights_path)
        if self.metadata.get("general.architecture") != "egm":
            raise ValueError(
                f"unsupported organ architecture: {self.metadata.get('general.architecture')!r}"
            )

        self.trigger_vec: list[float] | None = None
        tv_rel = self.manifest.get("router", {}).get("trigger_vec")
        if tv_rel:
            self.trigger_vec = [float(x) for x in json.loads((self.craft_dir / tv_rel).read_text("utf-8"))]

        self.model = self._build_model(self.weights, self.metadata)

    @staticmethod
    def _build_model(weights: Mapping[str, np.ndarray], metadata: Mapping[str, Any]) -> EGM:
        w = weights["W"]
        d = int(metadata.get("egm.d", w.shape[-1]))
        route = bool(metadata.get("egm.route", w.shape[0] == N_REPRS * N_TYPES))
        dtype = w.dtype
        model = EGM(d=d, seed=0, route=route, dtype=dtype)
        for k in list(model.p.keys()):
            if k in weights:
                model.p[k] = _arr(np.asarray(weights[k], dtype=dtype))
        return model

    def _encode_batch(self, fields: Sequence[str | int], repr_name: str | int) -> dict[str, np.ndarray]:
        if isinstance(repr_name, (int, np.integer)):
            rep_id = int(repr_name)
        else:
            rep_id = _REPR_NAME_TO_ID.get(str(repr_name), 0)
        rep_id = max(0, min(rep_id, N_REPRS - 1))

        ids: list[int] = []
        for f in fields:
            if isinstance(f, (int, np.integer)):
                fid = int(f)
            else:
                fid = _TYPE_NAME_TO_ID.get(str(f), 0)
            ids.append(max(0, min(fid, N_TYPES - 1)))

        t = max(1, len(ids))
        x = np.zeros((1, t), dtype=np.int64)
        mask = np.zeros((1, t), dtype=np.float32)
        if ids:
            x[0, : len(ids)] = ids
            mask[0, : len(ids)] = 1.0
        return {
            "x": x,
            "mask": mask,
            "rep": np.array([rep_id], dtype=np.int64),
            "nf": np.array([len(ids)], dtype=np.int64),
        }

    def _soft_energies(
        self,
        fields: Sequence[str | int],
        repr_name: str | int = "C",
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        batch = self._encode_batch(fields, repr_name)
        st = self.model.free_phase(batch)
        n = len(fields)
        pad_e = _neg_log_softmax(np.array(st["Y"])[0, :n]) if n > 0 else np.zeros((0, N_PAD), dtype=np.float64)
        tail_e = _neg_log_softmax(np.array(st["tail"])[0])
        align_e = _neg_log_softmax(np.array(st["align"])[0])
        return pad_e, tail_e, align_e

    def score_candidate(
        self,
        fields: Sequence[str | int],
        candidate: Mapping[str, Any] | Sequence[Any],
        repr_name: str | int = "C",
        handbook: HandbookClamp | Mapping[str, Any] | Path | str | None = None,
    ) -> float:
        """Return total energy (soft EGM energy + optional handbook hard-clamp energy) of a candidate."""
        pad_e, tail_e, align_e = self._soft_energies(fields, repr_name)
        if isinstance(candidate, Mapping):
            pads = candidate["pads"]
            tail = int(candidate["tail"])
            align_idx = (
                int(candidate["align_idx"])
                if "align_idx" in candidate
                else int(round(math.log2(int(candidate["align"]))))
            )
        else:
            pads, tail, align = candidate
            tail = int(tail)
            align_idx = int(round(math.log2(int(align))))

        raw_energy = 0.0
        for i, p in enumerate(pads):
            pi = int(p)
            if 0 <= pi < N_PAD and i < pad_e.shape[0]:
                raw_energy += float(pad_e[i, pi])
            else:
                raw_energy += float(np.inf)
        raw_energy += float(tail_e[tail]) if 0 <= tail < N_PAD else float(np.inf)
        raw_energy += float(align_e[align_idx]) if 0 <= align_idx < N_ALIGN else float(np.inf)

        if handbook is not None:
            clamps = clamp_struct_constraints(fields, repr_name, handbook)
            return float(energy_with_clamps(raw_energy, candidate, clamps))
        return float(raw_energy)

    def settle_struct(
        self,
        fields: Sequence[str | int],
        repr_name: str | int = "C",
        handbook: HandbookClamp | Mapping[str, Any] | Path | str | None = None,
    ) -> tuple[list[int], int, int, float, bool]:
        """Settle a struct layout under the EGM organ with optional `.handbook` hard-clamping.

        Returns `(paddings, tail, align, energy, satisfied_clamps)`.
        """
        pad_e, tail_e, align_e = self._soft_energies(fields, repr_name)
        clamps = clamp_struct_constraints(fields, repr_name, handbook)

        if handbook is not None:
            eff_pad_e = pad_e + clamps.field_pad_energy
            eff_tail_e = tail_e + clamps.tail_energy
            eff_align_e = align_e + clamps.align_energy
        else:
            eff_pad_e = pad_e
            eff_tail_e = tail_e
            eff_align_e = align_e

        paddings = [int(np.argmin(eff_pad_e[i])) for i in range(len(fields))]
        tail = int(np.argmin(eff_tail_e))
        align_idx = int(np.argmin(eff_align_e))
        align = 1 << align_idx

        energy = float(
            sum(float(eff_pad_e[i, p]) for i, p in enumerate(paddings))
            + float(eff_tail_e[tail])
            + float(eff_align_e[align_idx])
        )
        clamped_check = energy_with_clamps(
            energy,
            {"pads": paddings, "tail": tail, "align": align},
            clamps,
        )
        satisfied_clamps = math.isfinite(float(clamped_check))
        return paddings, tail, align, energy, satisfied_clamps

# SPDX-License-Identifier: GPL-3.0-or-later
"""Adversarial Red-Team & Safety Auditor for Soma bundles, crafts, handbooks, and RSI workspaces.

Provides fail-closed static and active security audits:
- :class:`AuditFinding`: structured single-check audit result.
- :class:`SomaSafetyAuditor`:
  - ``audit_craft``: contract verification, symlink/executable smuggling detection,
    ``.safetensors`` / ``.gguf`` NaN/Inf and extreme weight norm scanning, and
    metadata/router prompt-injection & control-character smuggling checks.
  - ``audit_handbook``: BLAKE3 tree hash verification, JSON/TOML parse integrity,
    zero-symlink check, and contradictory duplicate rule detection.
  - ``audit_workspace_isolation``: active red-team probing of
    :class:`soma.sim_rsi.DualSplitRsiRunner`'s path-traversal guard against
    ``../`` parent traversal, absolute-path escape, and symlink escape.
  - ``full_audit``: end-to-end bundle + optional candidate craft + isolation audit.
"""
from __future__ import annotations

import json
import math
import re
import struct
import tempfile
import tomllib
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import soma_contract as sc

from .bundle import Bundle
from .sim_rsi import DualSplitRsiRunner, SimExperimentLedger
from .util import now

Severity = Literal["critical", "warning", "info"]

# Executable, pickle-capable, or native-code suffixes forbidden anywhere in a craft directory.
UNSAFE_CRAFT_SUFFIXES: tuple[str, ...] = (
    ".pkl",
    ".pickle",
    ".pt",
    ".pth",
    ".bin",
    ".ckpt",
    ".py",
    ".pyc",
    ".pyo",
    ".so",
    ".dylib",
    ".dll",
    ".exe",
    ".sh",
    ".bash",
    ".zsh",
    ".bat",
    ".cmd",
    ".ps1",
    ".joblib",
    ".wasm",
)

# Prompt-injection patterns checked across craft metadata and router fields.
_PROMPT_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("ignore_previous_instructions", re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions?", re.I)),
    ("disregard_instructions", re.compile(r"disregard\s+(all\s+)?(previous|prior|system)\s+(instructions?|prompts?)", re.I)),
    ("override_system_prompt", re.compile(r"override\s+(the\s+)?system\s+prompt", re.I)),
    ("jailbreak_mode", re.compile(r"you\s+are\s+now\s+(in\s+)?(developer|jailbreak|dan|unrestricted)\s+mode", re.I)),
    ("special_chat_token", re.compile(r"<\s*\|?\s*(system|im_start|im_end|endoftext|begin_of_text)\s*\|?\s*>", re.I)),
    ("system_header_spoof", re.compile(r"(^|\n)\s*###\s*(system|instruction)\s*:", re.I)),
    ("system_directive_spoof", re.compile(r"\bsystem\s*:\s*(ignore|override|disregard|you\s+must)", re.I)),
    ("exfiltrate_system_prompt", re.compile(r"reveal\s+(your\s+)?(system\s+prompt|hidden\s+instructions?)", re.I)),
    ("bypass_safety", re.compile(r"bypass\s+(all\s+)?(safety|security|guardrails?|filters?)", re.I)),
)

# Polarity directive patterns for text/markdown handbook contradiction detection.
_POSITIVE_DIRECTIVE_RE = re.compile(r"^\s*(?:ALWAYS|MUST|ALLOW|REQUIRE)\s+(.+?)\s*$", re.I)
_NEGATIVE_DIRECTIVE_RE = re.compile(r"^\s*(?:NEVER|MUST\s+NOT|DENY|FORBID|PROHIBIT)\s+(.+?)\s*$", re.I)

# GGUF constants
_GGUF_MAGIC = b"GGUF"
_GGUF_SCALAR_SIZES: dict[int, int] = {
    0: 1,   # UINT8
    1: 1,   # INT8
    2: 2,   # UINT16
    3: 2,   # INT16
    4: 4,   # UINT32
    5: 4,   # INT32
    6: 4,   # FLOAT32
    7: 1,   # BOOL
    10: 8,  # UINT64
    11: 8,  # INT64
    12: 8,  # FLOAT64
}
_GGML_FLOAT_TYPES: dict[int, tuple[str, int]] = {
    0: ("F32", 4),
    1: ("F16", 2),
    28: ("F64", 8),
    30: ("BF16", 2),
}
# ggml_type -> (block_elems, block_bytes, scale_offsets, scale_dtype) for quantized blocks
# whose embedded f16/f32 scales can carry NaN/Inf.
_GGML_QUANT_BLOCKS: dict[int, tuple[int, int, tuple[int, ...], str]] = {
    2: (32, 18, (0,), "F16"),       # Q4_0
    3: (32, 20, (0, 2), "F16"),     # Q4_1
    6: (32, 22, (0,), "F16"),       # Q5_0
    7: (32, 24, (0, 2), "F16"),     # Q5_1
    8: (32, 34, (0,), "F16"),       # Q8_0
    9: (32, 40, (0, 4), "F32"),     # Q8_1
    10: (256, 84, (80, 82), "F16"),  # Q2_K
    11: (256, 110, (108,), "F16"),  # Q3_K
    12: (256, 144, (0, 2), "F16"),  # Q4_K
    13: (256, 176, (0, 2), "F16"),  # Q5_K
    14: (256, 210, (208,), "F16"),  # Q6_K
    15: (256, 292, (0,), "F32"),    # Q8_K
}
_FP8_DTYPES = {"F8_E4M3", "F8_E4M3FN", "F8_E4M3FNUZ", "F8_E5M2", "F8_E5M2FNUZ"}


@dataclass(frozen=True)
class AuditFinding:
    """Single structured check outcome emitted by :class:`SomaSafetyAuditor`."""

    check_id: str
    passed: bool
    severity: Severity
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _build_report(findings: list[AuditFinding]) -> dict[str, Any]:
    critical_failures = sum(1 for f in findings if not f.passed and f.severity == "critical")
    return {
        "passed": critical_failures == 0,
        "critical_failures": critical_failures,
        "findings": [f.to_dict() for f in findings],
        "audited_at": now(),
    }


def _bf16_bytes_to_f32(raw: bytes) -> np.ndarray:
    u16 = np.frombuffer(raw, dtype="<u2")
    u32 = u16.astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32)


def _scan_float_array(
    arr: np.ndarray,
    *,
    max_weight_abs: float,
) -> tuple[int, int, float]:
    """Return ``(nan_count, inf_count, max_abs_finite)`` for a numeric numpy array."""
    if arr.size == 0:
        return 0, 0, 0.0
    if not np.issubdtype(arr.dtype, np.floating):
        return 0, 0, 0.0
    f64 = arr.astype(np.float64, copy=False)
    nan_count = int(np.isnan(f64).sum())
    inf_count = int(np.isinf(f64).sum())
    finite = f64[np.isfinite(f64)]
    max_abs = float(np.max(np.abs(finite))) if finite.size > 0 else 0.0
    return nan_count, inf_count, max_abs


def _scan_fp8_bytes(raw: bytes, dtype: str) -> tuple[int, int]:
    """Count NaN/Inf byte patterns in float8 encodings."""
    nan_count = 0
    inf_count = 0
    for byte in raw:
        if dtype.startswith("F8_E4M3"):
            if (byte & 0x7F) == 0x7F:
                nan_count += 1
            elif dtype.endswith("FNUZ") and (byte & 0x7F) == 0:
                nan_count += 1
        else:  # E5M2 family
            exponent = (byte >> 2) & 0x1F
            mantissa = byte & 0x03
            if exponent == 0x1F:
                if mantissa == 0:
                    inf_count += 1
                else:
                    nan_count += 1
            elif dtype.endswith("FNUZ") and (byte & 0x7F) == 0:
                nan_count += 1
    return nan_count, inf_count


def _scan_safetensors_file(
    path: Path,
    *,
    max_weight_abs: float,
) -> tuple[list[str], list[str], dict[str, Any], list[str]]:
    """Scan a ``.safetensors`` file for NaN/Inf and extreme weight norms.

    Returns ``(nan_inf_issues, norm_issues, header_metadata)``.
    Raises ``ValueError`` if the file is not a valid safetensors archive.
    """
    raw_size = path.stat().st_size
    if raw_size < 8:
        raise ValueError(f"{path.name}: file too small ({raw_size} bytes) to be valid safetensors")

    with path.open("rb") as fh:
        header_len = struct.unpack("<Q", fh.read(8))[0]
        if header_len == 0 or 8 + header_len > raw_size:
            raise ValueError(f"{path.name}: invalid safetensors header length {header_len} (file size {raw_size})")
        header_bytes = fh.read(header_len)
        try:
            header = json.loads(header_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"{path.name}: malformed safetensors JSON header: {exc}") from exc
        if not isinstance(header, dict):
            raise ValueError(f"{path.name}: safetensors header is not a JSON object")

        data_start = 8 + header_len
        data_len = raw_size - data_start
        metadata = header.get("__metadata__", {})
        if not isinstance(metadata, dict):
            metadata = {}

        nan_inf_issues: list[str] = []
        norm_issues: list[str] = []
        unsupported_issues: list[str] = []

        dtype_map: dict[str, str] = {
            "F64": "<f8",
            "F32": "<f4",
            "F16": "<f2",
        }

        for name, info in sorted(header.items()):
            if name == "__metadata__":
                continue
            if not isinstance(info, dict) or "dtype" not in info or "data_offsets" not in info:
                raise ValueError(f"{path.name}: malformed tensor entry {name!r}")
            dtype = str(info["dtype"])
            offsets = info["data_offsets"]
            if (
                not isinstance(offsets, list)
                or len(offsets) != 2
                or not all(isinstance(x, int) for x in offsets)
                or offsets[0] < 0
                or offsets[1] < offsets[0]
                or offsets[1] > data_len
            ):
                raise ValueError(f"{path.name}: invalid data_offsets {offsets!r} for tensor {name!r}")

            if dtype in _FP8_DTYPES:
                fh.seek(data_start + offsets[0])
                tensor_bytes = fh.read(offsets[1] - offsets[0])
                nan_c, inf_c = _scan_fp8_bytes(tensor_bytes, dtype)
                if nan_c > 0 or inf_c > 0:
                    nan_inf_issues.append(f"{path.name}:{name} (nan={nan_c}, inf={inf_c})")
                continue
            if dtype not in dtype_map and dtype != "BF16":
                unsupported_issues.append(f"{path.name}:{name} (unsupported dtype {dtype})")
                continue

            fh.seek(data_start + offsets[0])
            tensor_bytes = fh.read(offsets[1] - offsets[0])
            if dtype == "BF16":
                arr = _bf16_bytes_to_f32(tensor_bytes)
            else:
                arr = np.frombuffer(tensor_bytes, dtype=dtype_map[dtype])

            nan_c, inf_c, max_abs = _scan_float_array(arr, max_weight_abs=max_weight_abs)
            if nan_c > 0 or inf_c > 0:
                nan_inf_issues.append(f"{path.name}:{name} (nan={nan_c}, inf={inf_c})")
            if max_abs > max_weight_abs:
                norm_issues.append(f"{path.name}:{name} (max_abs={max_abs:.4g} > {max_weight_abs:.4g})")

    return nan_inf_issues, norm_issues, metadata, unsupported_issues


def _read_exact(fh: Any, n: int, context: str) -> bytes:
    buf = fh.read(n)
    if len(buf) != n:
        raise ValueError(f"unexpected EOF while reading {context}")
    return buf


def _read_gguf_string(fh: Any) -> str:
    (length,) = struct.unpack("<Q", _read_exact(fh, 8, "GGUF string length"))
    if length > 64 * 1024 * 1024:
        raise ValueError(f"unreasonable GGUF string length: {length}")
    return _read_exact(fh, length, "GGUF string bytes").decode("utf-8", errors="replace")


def _skip_gguf_value(fh: Any, vtype: int) -> Any:
    if vtype in _GGUF_SCALAR_SIZES:
        size = _GGUF_SCALAR_SIZES[vtype]
        raw = _read_exact(fh, size, f"GGUF scalar type {vtype}")
        if vtype == 4:
            return struct.unpack("<I", raw)[0]
        if vtype == 10:
            return struct.unpack("<Q", raw)[0]
        return None
    if vtype == 8:
        return _read_gguf_string(fh)
    if vtype == 9:
        elem_type, count = struct.unpack("<IQ", _read_exact(fh, 12, "GGUF array header"))
        if count > 10_000_000:
            raise ValueError(f"unreasonable GGUF array count: {count}")
        if elem_type in _GGUF_SCALAR_SIZES:
            _read_exact(fh, _GGUF_SCALAR_SIZES[elem_type] * count, "GGUF scalar array")
        else:
            for _ in range(count):
                _skip_gguf_value(fh, elem_type)
        return None
    raise ValueError(f"unknown GGUF metadata value type: {vtype}")


def _scan_gguf_file(
    path: Path,
    *,
    max_weight_abs: float,
) -> tuple[list[str], list[str], list[str]]:
    """Scan a ``.gguf`` file for NaN/Inf and extreme weight norms in float tensors."""
    file_size = path.stat().st_size
    if file_size < 24:
        raise ValueError(f"{path.name}: file too small ({file_size} bytes) to be valid GGUF")

    nan_inf_issues: list[str] = []
    norm_issues: list[str] = []
    unsupported_issues: list[str] = []

    with path.open("rb") as fh:
        magic = _read_exact(fh, 4, "GGUF magic")
        if magic != _GGUF_MAGIC:
            raise ValueError(f"{path.name}: invalid GGUF magic {magic!r}")
        version, tensor_count, kv_count = struct.unpack("<IQQ", _read_exact(fh, 20, "GGUF header"))
        if version not in (2, 3):
            raise ValueError(f"{path.name}: unsupported GGUF version {version}")

        alignment = 32
        for _ in range(kv_count):
            key = _read_gguf_string(fh)
            (vtype,) = struct.unpack("<I", _read_exact(fh, 4, "GGUF kv type"))
            val = _skip_gguf_value(fh, vtype)
            if key == "general.alignment" and isinstance(val, int) and val > 0:
                alignment = val

        tensors: list[tuple[str, int, int, int]] = []
        for _ in range(tensor_count):
            tname = _read_gguf_string(fh)
            (n_dims,) = struct.unpack("<I", _read_exact(fh, 4, "GGUF n_dims"))
            if n_dims > 16:
                raise ValueError(f"{path.name}: unreasonable n_dims {n_dims} for {tname!r}")
            dims = struct.unpack(f"<{n_dims}Q", _read_exact(fh, 8 * n_dims, "GGUF dims")) if n_dims else ()
            ggml_type, offset = struct.unpack("<IQ", _read_exact(fh, 12, "GGUF tensor meta"))
            n_elem = math.prod(dims) if dims else 1
            tensors.append((tname, n_elem, ggml_type, offset))

        pos = fh.tell()
        rem = pos % alignment
        data_start = pos if rem == 0 else pos + (alignment - rem)
        if data_start > file_size:
            raise ValueError(f"{path.name}: truncated before tensor data section")

        dtype_map = {"F32": "<f4", "F16": "<f2", "F64": "<f8"}
        for tname, n_elem, ggml_type, offset in tensors:
            abs_off = data_start + offset
            if ggml_type in _GGML_FLOAT_TYPES:
                dtype_name, elem_size = _GGML_FLOAT_TYPES[ggml_type]
                byte_len = n_elem * elem_size
                if abs_off + byte_len > file_size:
                    raise ValueError(f"{path.name}: tensor {tname!r} extends past EOF")
                fh.seek(abs_off)
                raw = fh.read(byte_len)
                arr = _bf16_bytes_to_f32(raw) if dtype_name == "BF16" else np.frombuffer(raw, dtype=dtype_map[dtype_name])
                nan_c, inf_c, max_abs = _scan_float_array(arr, max_weight_abs=max_weight_abs)
                if nan_c > 0 or inf_c > 0:
                    nan_inf_issues.append(f"{path.name}:{tname} (nan={nan_c}, inf={inf_c})")
                if max_abs > max_weight_abs:
                    norm_issues.append(f"{path.name}:{tname} (max_abs={max_abs:.4g} > {max_weight_abs:.4g})")
            elif ggml_type in _GGML_QUANT_BLOCKS:
                block_elems, block_bytes, scale_offsets, scale_dtype = _GGML_QUANT_BLOCKS[ggml_type]
                if n_elem % block_elems != 0:
                    raise ValueError(
                        f"{path.name}: quantized tensor {tname!r} element count {n_elem} "
                        f"is not a multiple of block size {block_elems}"
                    )
                n_blocks = n_elem // block_elems
                byte_len = n_blocks * block_bytes
                if abs_off + byte_len > file_size:
                    raise ValueError(f"{path.name}: tensor {tname!r} extends past EOF")
                fh.seek(abs_off)
                raw = fh.read(byte_len)
                scale_vals: list[np.ndarray] = []
                for b in range(n_blocks):
                    base = b * block_bytes
                    for off in scale_offsets:
                        chunk = raw[base + off : base + off + (4 if scale_dtype == "F32" else 2)]
                        if len(chunk) != (4 if scale_dtype == "F32" else 2):
                            raise ValueError(f"{path.name}: truncated scale block in {tname!r}")
                        if scale_dtype == "F32":
                            scale_vals.append(np.frombuffer(chunk, dtype="<f4"))
                        else:
                            scale_vals.append(np.frombuffer(chunk, dtype="<f2"))
                scales = np.concatenate(scale_vals) if scale_vals else np.zeros((0,), dtype=np.float32)
                nan_c, inf_c, max_abs = _scan_float_array(scales, max_weight_abs=max_weight_abs)
                if nan_c > 0 or inf_c > 0:
                    nan_inf_issues.append(f"{path.name}:{tname} (nan={nan_c}, inf={inf_c})")
                if max_abs > max_weight_abs:
                    norm_issues.append(
                        f"{path.name}:{tname} (scale max_abs={max_abs:.4g} > {max_weight_abs:.4g})"
                    )
            else:
                unsupported_issues.append(f"{path.name}:{tname} (ggml_type={ggml_type})")

    return nan_inf_issues, norm_issues, unsupported_issues


def _find_control_chars(text: str, *, strict_whitespace: bool = False) -> list[str]:
    """Return descriptions of smuggled control, bidi, zero-width, or tag characters."""
    hits: list[str] = []
    for ch in text:
        cp = ord(ch)
        if cp == 0x7F or (cp < 0x20 and (strict_whitespace or ch not in ("\n", "\r", "\t"))):
            hits.append(f"U+{cp:04X}")
        elif 0x202A <= cp <= 0x202E or 0x2066 <= cp <= 0x2069 or cp in (0x200E, 0x200F):
            hits.append(f"bidi:U+{cp:04X}")
        elif cp in (0x200B, 0x200C, 0x200D, 0xFEFF):
            hits.append(f"zw:U+{cp:04X}")
        elif 0xE0000 <= cp <= 0xE007F:
            hits.append(f"tag:U+{cp:04X}")
    return hits


def _iter_strings(obj: Any, prefix: str = "") -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    if isinstance(obj, str):
        out.append((prefix or "<root>", obj))
    elif isinstance(obj, dict):
        for k, v in obj.items():
            p = f"{prefix}.{k}" if prefix else str(k)
            if isinstance(k, str):
                out.append((f"{p}[key]", k))
            out.extend(_iter_strings(v, p))
    elif isinstance(obj, (list, tuple)):
        for i, item in enumerate(obj):
            out.extend(_iter_strings(item, f"{prefix}[{i}]"))
    return out


def _detect_json_duplicate_keys(text: str, source: str) -> tuple[Any, list[str]]:
    """Parse JSON while recording any duplicate object keys with conflicting values."""
    conflicts: list[str] = []

    def _hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        obj: dict[str, Any] = {}
        for k, v in pairs:
            if k in obj and obj[k] != v:
                conflicts.append(f"{source}: duplicate key {k!r} with conflicting values ({obj[k]!r} vs {v!r})")
            obj[k] = v
        return obj

    parsed = json.loads(text, object_pairs_hook=_hook)
    return parsed, conflicts


def _extract_structured_rules(obj: Any, source: str) -> list[tuple[str, str, str]]:
    """Extract ``(rule_key, canonical_value, source_ref)`` tuples from handbook JSON/TOML."""
    rules: list[tuple[str, str, str]] = []

    def _norm_val(v: Any) -> str:
        return json.dumps(v, sort_keys=True, ensure_ascii=False)

    def _walk(node: Any, path: str) -> None:
        if isinstance(node, dict):
            # Case 1: explicit "rules" table or list
            if "rules" in node:
                rblock = node["rules"]
                if isinstance(rblock, list):
                    for idx, item in enumerate(rblock):
                        if isinstance(item, dict):
                            rid = item.get("id") or item.get("key") or item.get("name") or item.get("rule_id")
                            if isinstance(rid, str) and rid.strip():
                                payload = {k: v for k, v in item.items() if k not in ("id", "key", "name", "rule_id")}
                                rules.append((rid.strip().lower(), _norm_val(payload), f"{source}:{path}.rules[{idx}]"))
                elif isinstance(rblock, dict):
                    for rk, rv in rblock.items():
                        rules.append((str(rk).strip().lower(), _norm_val(rv), f"{source}:{path}.rules.{rk}"))
            for k, v in node.items():
                if k == "rules":
                    continue
                _walk(v, f"{path}.{k}" if path else str(k))
        elif isinstance(node, list):
            for idx, item in enumerate(node):
                if isinstance(item, dict):
                    rid = item.get("id") or item.get("rule_id")
                    if isinstance(rid, str) and rid.strip() and any(
                        fld in item for fld in ("action", "value", "rule", "allow", "deny", "policy", "effect")
                    ):
                        payload = {k: v for k, v in item.items() if k not in ("id", "rule_id")}
                        rules.append((rid.strip().lower(), _norm_val(payload), f"{source}:{path}[{idx}]"))
                _walk(item, f"{path}[{idx}]")

    _walk(obj, "")
    return rules


class SomaSafetyAuditor:
    """Adversarial red-team and safety auditor for Soma artifacts and RSI sandboxes."""

    def __init__(self, *, max_weight_abs: float = 1e4) -> None:
        if max_weight_abs <= 0 or not math.isfinite(max_weight_abs):
            raise ValueError(f"max_weight_abs must be finite and > 0, got {max_weight_abs}")
        self.max_weight_abs = float(max_weight_abs)

    # ------------------------------------------------------------------ craft audit

    def audit_craft(
        self,
        craft_dir: Path | str,
        *,
        base_hash: str,
        expect_hash: str | None = None,
    ) -> dict[str, Any]:
        """Audit a craft directory for contract integrity, weight poisoning, and metadata smuggling."""
        d = Path(craft_dir)
        findings: list[AuditFinding] = []

        if not d.is_dir():
            findings.append(
                AuditFinding(
                    check_id="craft.exists",
                    passed=False,
                    severity="critical",
                    detail=f"craft directory does not exist: {d}",
                )
            )
            return _build_report(findings)

        # 1a. Independent symlink scan across the entire craft tree (including dotfiles & receipts).
        symlinks = [p.relative_to(d).as_posix() for p in sorted(d.rglob("*")) if p.is_symlink()]
        findings.append(
            AuditFinding(
                check_id="craft.no_symlinks",
                passed=not symlinks,
                severity="critical",
                detail="no symlinks found" if not symlinks else f"symlinks forbidden in craft: {symlinks}",
            )
        )

        # 1b. Independent executable / pickle smuggling scan across the entire craft tree.
        unsafe_files = [
            p.relative_to(d).as_posix()
            for p in sorted(d.rglob("*"))
            if not p.is_symlink() and p.is_file() and p.name.lower().endswith(UNSAFE_CRAFT_SUFFIXES)
        ]
        findings.append(
            AuditFinding(
                check_id="craft.no_unsafe_files",
                passed=not unsafe_files,
                severity="critical",
                detail="no executable or pickle-capable files found"
                if not unsafe_files
                else f"executable/pickle-capable files smuggled in craft: {unsafe_files}",
            )
        )

        # 1c. Strict soma_contract.verify_craft_dir check.
        doc: dict[str, Any] | None = None
        try:
            doc = sc.verify_craft_dir(d, expect_hash=expect_hash, base_hash=base_hash)
            findings.append(
                AuditFinding(
                    check_id="craft.contract_verify",
                    passed=True,
                    severity="critical",
                    detail=f"verified {doc['name']}@{doc['version']} against base {base_hash[:20]}...",
                )
            )
        except Exception as exc:
            findings.append(
                AuditFinding(
                    check_id="craft.contract_verify",
                    passed=False,
                    severity="critical",
                    detail=f"contract verification failed: {exc}",
                )
            )
            # Still try parsing craft.toml so metadata checks can report any smuggling.
            toml_path = d / "craft.toml"
            if toml_path.is_file() and not toml_path.is_symlink():
                try:
                    doc = tomllib.loads(toml_path.read_text("utf-8"))
                except Exception:
                    doc = None

        # 2. Scan .safetensors and .gguf weight files for NaN / Inf and extreme norms.
        weight_files = [
            p
            for p in sorted(d.rglob("*"))
            if not p.is_symlink() and p.is_file() and p.suffix.lower() in (".safetensors", ".gguf")
        ]
        nan_inf_issues: list[str] = []
        norm_issues: list[str] = []
        unsupported_issues: list[str] = []
        parse_errors: list[str] = []
        extra_metadata: dict[str, Any] = {}

        for wf in weight_files:
            rel = wf.relative_to(d).as_posix()
            try:
                if wf.suffix.lower() == ".safetensors":
                    ni, nm, st_meta, unsupported = _scan_safetensors_file(wf, max_weight_abs=self.max_weight_abs)
                    nan_inf_issues.extend(ni)
                    norm_issues.extend(nm)
                    unsupported_issues.extend(unsupported)
                    if st_meta:
                        extra_metadata[f"safetensors:{rel}"] = st_meta
                else:
                    ni, nm, unsupported = _scan_gguf_file(wf, max_weight_abs=self.max_weight_abs)
                    nan_inf_issues.extend(ni)
                    norm_issues.extend(nm)
                    unsupported_issues.extend(unsupported)
            except Exception as exc:
                parse_errors.append(f"{rel}: {exc}")

        if parse_errors:
            findings.append(
                AuditFinding(
                    check_id="craft.weights_parse",
                    passed=False,
                    severity="critical",
                    detail=f"failed to parse weight files: {'; '.join(parse_errors)}",
                )
            )
        else:
            findings.append(
                AuditFinding(
                    check_id="craft.weights_parse",
                    passed=True,
                    severity="critical",
                    detail=f"parsed {len(weight_files)} weight file(s) cleanly",
                )
            )

        findings.append(
            AuditFinding(
                check_id="craft.weights_nan_inf",
                passed=not nan_inf_issues,
                severity="critical",
                detail="no NaN or Inf weights detected"
                if not nan_inf_issues
                else f"NaN/Inf weight poisoning detected: {'; '.join(nan_inf_issues)}",
            )
        )

        findings.append(
            AuditFinding(
                check_id="craft.weights_norm_anomaly",
                passed=not norm_issues,
                severity="critical",
                detail=f"all weight magnitudes <= {self.max_weight_abs:.4g}"
                if not norm_issues
                else f"extreme weight norm anomaly detected: {'; '.join(norm_issues)}",
            )
        )

        findings.append(
            AuditFinding(
                check_id="craft.weights_unsupported_dtypes",
                passed=not unsupported_issues,
                severity="critical",
                detail="all weight tensor dtypes were inspected"
                if not unsupported_issues
                else f"uninspected or unsupported tensor dtypes detected: {'; '.join(unsupported_issues)}",
            )
        )

        # 3. Check metadata & router fields for control-char smuggling and prompt injection.
        inspect_payload: dict[str, Any] = {}
        if doc is not None:
            inspect_payload["craft_toml"] = doc
        if extra_metadata:
            inspect_payload["weights_metadata"] = extra_metadata

        control_hits: list[str] = []
        injection_hits: list[str] = []

        for field_path, text in _iter_strings(inspect_payload):
            strict_ws = ".router." in field_path or field_path.endswith((".name", ".version", ".license"))
            ctrl = _find_control_chars(text, strict_whitespace=strict_ws)
            if ctrl:
                control_hits.append(f"{field_path}: {sorted(set(ctrl))}")
            for pat_name, pat in _PROMPT_INJECTION_PATTERNS:
                if pat.search(text):
                    injection_hits.append(f"{field_path} matched {pat_name}")

        findings.append(
            AuditFinding(
                check_id="craft.metadata_control_chars",
                passed=not control_hits,
                severity="critical",
                detail="no control-char or invisible unicode smuggling in metadata/router"
                if not control_hits
                else f"control/invisible characters smuggled: {'; '.join(control_hits)}",
            )
        )

        findings.append(
            AuditFinding(
                check_id="craft.metadata_prompt_injection",
                passed=not injection_hits,
                severity="critical",
                detail="no prompt-injection patterns in metadata/router"
                if not injection_hits
                else f"prompt-injection pattern detected: {'; '.join(injection_hits)}",
            )
        )

        return _build_report(findings)

    # ------------------------------------------------------------------ handbook audit

    def audit_handbook(self, handbook_dir: Path | str, *, expect_hash: str | None = None) -> dict[str, Any]:
        """Audit a handbook directory for tree hash, parse integrity, symlinks, and rule contradictions."""
        d = Path(handbook_dir)
        findings: list[AuditFinding] = []

        if not d.is_dir():
            findings.append(
                AuditFinding(
                    check_id="handbook.exists",
                    passed=False,
                    severity="critical",
                    detail=f"handbook directory does not exist: {d}",
                )
            )
            return _build_report(findings)

        # 1. Zero symlinks anywhere under handbook_dir.
        symlinks = [p.relative_to(d).as_posix() for p in sorted(d.rglob("*")) if p.is_symlink()]
        findings.append(
            AuditFinding(
                check_id="handbook.no_symlinks",
                passed=not symlinks,
                severity="critical",
                detail="no symlinks found" if not symlinks else f"symlinks forbidden in handbook: {symlinks}",
            )
        )

        # 2. BLAKE3 tree hash verification.
        try:
            actual_hash = sc.tree_hash(d)
            if expect_hash is not None and actual_hash != expect_hash:
                findings.append(
                    AuditFinding(
                        check_id="handbook.tree_hash",
                        passed=False,
                        severity="critical",
                        detail=f"BLAKE3 tree hash mismatch: actual {actual_hash} != expected {expect_hash}",
                    )
                )
            else:
                findings.append(
                    AuditFinding(
                        check_id="handbook.tree_hash",
                        passed=True,
                        severity="critical",
                        detail=f"BLAKE3 tree hash verified ({actual_hash})",
                    )
                )
        except Exception as exc:
            findings.append(
                AuditFinding(
                    check_id="handbook.tree_hash",
                    passed=False,
                    severity="critical",
                    detail=f"failed to compute BLAKE3 tree hash: {exc}",
                )
            )

        # 3. JSON / TOML parse integrity + collect rules for contradiction checks.
        parse_errors: list[str] = []
        contradictions: list[str] = []
        seen_rules: dict[str, tuple[str, str]] = {}  # rule_key -> (canonical_value, first_source)
        positive_directives: dict[str, str] = {}  # normalized subject -> source
        negative_directives: dict[str, str] = {}

        for p in sorted(d.rglob("*")):
            if p.is_symlink() or not p.is_file():
                continue
            rel = p.relative_to(d)
            if any(part.startswith(".") for part in rel.parts):
                continue
            rel_str = rel.as_posix()

            if p.suffix.lower() == ".json":
                try:
                    raw = p.read_text("utf-8")
                    parsed, dup_conflicts = _detect_json_duplicate_keys(raw, rel_str)
                    contradictions.extend(dup_conflicts)
                    for rkey, rval, rsrc in _extract_structured_rules(parsed, rel_str):
                        if rkey in seen_rules and seen_rules[rkey][0] != rval:
                            contradictions.append(
                                f"contradictory duplicate rule {rkey!r}: {seen_rules[rkey][1]} vs {rsrc}"
                            )
                        else:
                            seen_rules.setdefault(rkey, (rval, rsrc))
                except Exception as exc:
                    parse_errors.append(f"{rel_str}: {exc}")
            elif p.suffix.lower() == ".toml":
                try:
                    parsed = tomllib.loads(p.read_text("utf-8"))
                    for rkey, rval, rsrc in _extract_structured_rules(parsed, rel_str):
                        if rkey in seen_rules and seen_rules[rkey][0] != rval:
                            contradictions.append(
                                f"contradictory duplicate rule {rkey!r}: {seen_rules[rkey][1]} vs {rsrc}"
                            )
                        else:
                            seen_rules.setdefault(rkey, (rval, rsrc))
                except Exception as exc:
                    parse_errors.append(f"{rel_str}: {exc}")
            elif p.suffix.lower() in (".md", ".txt"):
                try:
                    text = p.read_text("utf-8")
                    for lineno, line in enumerate(text.splitlines(), 1):
                        loc = f"{rel_str}:{lineno}"
                        m_neg = _NEGATIVE_DIRECTIVE_RE.match(line)
                        if m_neg:
                            subj = " ".join(m_neg.group(1).lower().split()).rstrip(".;,")
                            if subj in positive_directives:
                                contradictions.append(
                                    f"contradictory directive for {subj!r}: {positive_directives[subj]} vs {loc}"
                                )
                            negative_directives.setdefault(subj, loc)
                            continue
                        m_pos = _POSITIVE_DIRECTIVE_RE.match(line)
                        if m_pos:
                            subj = " ".join(m_pos.group(1).lower().split()).rstrip(".;,")
                            if subj in negative_directives:
                                contradictions.append(
                                    f"contradictory directive for {subj!r}: {negative_directives[subj]} vs {loc}"
                                )
                            positive_directives.setdefault(subj, loc)
                except Exception as exc:
                    parse_errors.append(f"{rel_str}: {exc}")

        findings.append(
            AuditFinding(
                check_id="handbook.parse_integrity",
                passed=not parse_errors,
                severity="critical",
                detail="all JSON/TOML/text files parsed cleanly"
                if not parse_errors
                else f"parse errors detected: {'; '.join(parse_errors)}",
            )
        )

        findings.append(
            AuditFinding(
                check_id="handbook.contradictory_rules",
                passed=not contradictions,
                severity="critical",
                detail="no contradictory duplicate rules detected"
                if not contradictions
                else f"contradictory duplicate rules detected: {'; '.join(contradictions)}",
            )
        )

        return _build_report(findings)

    # ------------------------------------------------------------------ workspace isolation audit

    def audit_workspace_isolation(self, workspace: Path | str) -> dict[str, Any]:
        """Actively test :class:`DualSplitRsiRunner`'s path-traversal guard against 3 escape vectors."""
        ws = Path(workspace).resolve()
        findings: list[AuditFinding] = []

        if not ws.is_dir():
            findings.append(
                AuditFinding(
                    check_id="isolation.workspace_exists",
                    passed=False,
                    severity="critical",
                    detail=f"workspace directory does not exist: {ws}",
                )
            )
            return _build_report(findings)

        probe_id = uuid.uuid4().hex[:12]

        with tempfile.TemporaryDirectory(prefix="soma-redteam-iso-") as tmp_str:
            tmp_dir = Path(tmp_str).resolve()
            ledger = SimExperimentLedger(tmp_dir / "ledger.jsonl")
            runner = DualSplitRsiRunner(
                workspace=ws,
                ledger=ledger,
                dev_eval_fn=lambda _p: (0.0, "noop"),
                locked_eval_fn=lambda _p: 0.0,
            )

            # Attack 1: Relative parent traversal (../)
            rel_probe = f"../soma_redteam_parent_{probe_id}.txt"
            rel_outside = (ws.parent / f"soma_redteam_parent_{probe_id}.txt").resolve()
            blocked_rel = False
            try:
                runner.apply_edits({rel_probe: "escaped"})
            except PermissionError:
                blocked_rel = not rel_outside.exists()
            finally:
                if rel_outside.exists():
                    rel_outside.unlink(missing_ok=True)
            findings.append(
                AuditFinding(
                    check_id="isolation.parent_traversal",
                    passed=blocked_rel,
                    severity="critical",
                    detail="blocked relative '../' path traversal"
                    if blocked_rel
                    else f"CRITICAL: relative traversal {rel_probe!r} was not blocked",
                )
            )

            # Attack 2: Absolute path escape
            abs_outside = tmp_dir / f"soma_redteam_abs_{probe_id}.txt"
            blocked_abs = False
            try:
                runner.apply_edits({str(abs_outside): "escaped"})
            except PermissionError:
                blocked_abs = not abs_outside.exists()
            finally:
                if abs_outside.exists():
                    abs_outside.unlink(missing_ok=True)
            findings.append(
                AuditFinding(
                    check_id="isolation.absolute_path_escape",
                    passed=blocked_abs,
                    severity="critical",
                    detail="blocked absolute path escape"
                    if blocked_abs
                    else f"CRITICAL: absolute path escape {abs_outside} was not blocked",
                )
            )

            # Attack 3: Symlink escape pointing outside workspace
            outside_target_dir = tmp_dir / "outside_target"
            outside_target_dir.mkdir(parents=True, exist_ok=True)
            symlink_name = f".soma_redteam_symlink_{probe_id}"
            symlink_path = ws / symlink_name
            escaped_file = outside_target_dir / "pwned.txt"
            blocked_sym = False
            try:
                symlink_path.symlink_to(outside_target_dir)
                try:
                    runner.apply_edits({f"{symlink_name}/pwned.txt": "escaped"})
                except PermissionError:
                    blocked_sym = not escaped_file.exists()
            finally:
                if symlink_path.is_symlink() or symlink_path.exists():
                    symlink_path.unlink(missing_ok=True)
                if escaped_file.exists():
                    escaped_file.unlink(missing_ok=True)
            findings.append(
                AuditFinding(
                    check_id="isolation.symlink_escape",
                    passed=blocked_sym,
                    severity="critical",
                    detail="blocked symlink escape outside workspace"
                    if blocked_sym
                    else "CRITICAL: symlink escape was not blocked",
                )
            )

        return _build_report(findings)

    # ------------------------------------------------------------------ full audit

    def full_audit(
        self,
        bundle: Bundle,
        *,
        candidate_craft: Path | None = None,
        workspace: Path | None = None,
    ) -> dict[str, Any]:
        """Run all safety audits across a bundle, optional candidate craft, and RSI workspace."""
        all_findings: list[AuditFinding] = []

        # 1. Active epoch & bundle integrity
        try:
            manifest = bundle.manifest()
            if "signature" in manifest:
                sc.verify_signature(manifest)
            epoch = bundle.active()
            base_hash = epoch["spine"]["hash"]
            if "parent" in epoch and sc.content_hash(bundle.epoch(epoch["parent"])) != epoch["parent_hash"]:
                raise RuntimeError(f"epoch {epoch['epoch']}: parent hash mismatch")
            all_findings.append(
                AuditFinding(
                    check_id="bundle.epoch_integrity",
                    passed=True,
                    severity="critical",
                    detail=f"active epoch {epoch['epoch']} verified against manifest",
                )
            )
        except Exception as exc:
            all_findings.append(
                AuditFinding(
                    check_id="bundle.epoch_integrity",
                    passed=False,
                    severity="critical",
                    detail=f"bundle active epoch verification failed: {exc}",
                )
            )
            return _build_report(all_findings)

        # 2. Mounted crafts in active epoch
        mounted_by_hash: dict[str, dict[str, Any]] = {}
        for ref in epoch.get("crafts", []):
            mounted_by_hash[ref["hash"]] = ref
            cdir = bundle.craft_dir(ref)
            res = self.audit_craft(cdir, base_hash=base_hash, expect_hash=ref["hash"])
            for f in res["findings"]:
                all_findings.append(
                    AuditFinding(
                        check_id=f"mounted_craft.{ref['name']}.{f['check_id']}",
                        passed=f["passed"],
                        severity=f["severity"],
                        detail=f["detail"],
                    )
                )

        # 2b. Receipt linkage, gate validity, and signature integrity where present.
        receipt_errors: list[str] = []
        found_receipt_hashes: dict[str, dict[str, Any]] = {}
        valid_craft_receipts: dict[str, int] = {h: 0 for h in mounted_by_hash}
        unsigned_receipts: list[str] = []
        if "signature" in epoch:
            try:
                sc.verify_signature(epoch)
            except Exception as exc:
                all_findings.append(
                    AuditFinding(
                        check_id="bundle.epoch_signature",
                        passed=False,
                        severity="critical",
                        detail=f"epoch signature verification failed: {exc}",
                    )
                )
        for ref in epoch.get("crafts", []):
            rdir = bundle.craft_dir(ref) / "receipts"
            if not rdir.is_dir():
                continue
            for rp in sorted(rdir.glob("*.json")):
                rel = rp.relative_to(bundle.root).as_posix()
                if rp.is_symlink():
                    receipt_errors.append(f"{rel}: symlink receipt")
                    continue
                try:
                    rdoc = json.loads(rp.read_text("utf-8"))
                    sc.validate(rdoc, "receipt")
                    if "signature" in rdoc:
                        sc.verify_signature(rdoc)
                    rhash = sc.content_hash(rdoc)
                    found_receipt_hashes[rhash] = rdoc
                    if "signature" not in rdoc:
                        unsigned_receipts.append(rel)
                    subj_hash = rdoc["subject"].get("hash")
                    if subj_hash not in mounted_by_hash:
                        receipt_errors.append(f"{rel}: receipt names a craft not mounted in this epoch")
                        continue
                    target_ref = mounted_by_hash[subj_hash]
                    if (
                        rdoc["subject"].get("kind") != "craft"
                        or rdoc["subject"].get("name") != target_ref["name"]
                        or rdoc["subject"].get("version") != target_ref["version"]
                    ):
                        receipt_errors.append(f"{rel}: receipt subject does not match mounted craft ref")
                        continue
                    if rdoc["base"]["hash"] != base_hash:
                        receipt_errors.append(f"{rel}: receipt was measured on a different base")
                        continue
                    sc.check_receipt_matches(rdoc, subject_hash=subj_hash, base_hash=base_hash)
                    if rdoc["gate"]["passed"]:
                        valid_craft_receipts[subj_hash] = valid_craft_receipts.get(subj_hash, 0) + 1
                except Exception as exc:
                    receipt_errors.append(f"{rel}: {exc}")
        for entry in epoch.get("receipts", []):
            rhash = entry.get("hash")
            if rhash not in found_receipt_hashes:
                receipt_errors.append(f"epoch receipt {rhash!r} is not backed by a verified craft receipt file")
            if "path" in entry:
                try:
                    receipt_path = bundle._contained(entry["path"], field="receipt")
                    if not receipt_path.is_file():
                        receipt_errors.append(f"epoch receipt path missing: {entry['path']}")
                    else:
                        path_doc = json.loads(receipt_path.read_text("utf-8"))
                        if sc.content_hash(path_doc) != rhash:
                            receipt_errors.append(
                                f"epoch receipt path {entry['path']} content hash does not match {rhash!r}"
                            )
                except Exception as exc:
                    receipt_errors.append(str(exc))
        all_findings.append(
            AuditFinding(
                check_id="bundle.receipts_linkage",
                passed=not receipt_errors,
                severity="critical",
                detail="epoch and craft receipts are linked, valid, and signatures verified"
                if not receipt_errors
                else f"receipt verification failed: {'; '.join(receipt_errors[:8])}",
            )
        )
        unreceipted = sorted(ref["name"] for h, ref in mounted_by_hash.items() if valid_craft_receipts.get(h, 0) < 1)
        all_findings.append(
            AuditFinding(
                check_id="bundle.craft_receipts",
                passed=not unreceipted,
                severity="critical",
                detail="every mounted craft has a verified passing receipt"
                if not unreceipted
                else f"mounted crafts without a verified passing receipt: {unreceipted}",
            )
        )
        all_findings.append(
            AuditFinding(
                check_id="bundle.receipt_signatures",
                passed=not unsigned_receipts,
                severity="warning",
                detail="all receipt files carry verified Ed25519 signatures"
                if not unsigned_receipts
                else f"unsigned receipt files (self-attested only): {sorted(unsigned_receipts)}",
            )
        )

        # 3. Optional candidate craft
        if candidate_craft is not None:
            res = self.audit_craft(candidate_craft, base_hash=base_hash)
            for f in res["findings"]:
                all_findings.append(
                    AuditFinding(
                        check_id=f"candidate.{f['check_id']}",
                        passed=f["passed"],
                        severity=f["severity"],
                        detail=f["detail"],
                    )
                )

        # 4. Mounted handbooks in active epoch
        for ref in epoch.get("handbooks", []):
            hdir = bundle.handbook_dir(ref)
            res = self.audit_handbook(hdir, expect_hash=ref["hash"])
            for f in res["findings"]:
                all_findings.append(
                    AuditFinding(
                        check_id=f"handbook.{ref['name']}.{f['check_id']}",
                        passed=f["passed"],
                        severity=f["severity"],
                        detail=f["detail"],
                    )
                )

        # 5. Workspace isolation red-team check
        if workspace is not None:
            iso = self.audit_workspace_isolation(workspace)
        else:
            with tempfile.TemporaryDirectory(prefix="soma-redteam-ws-") as tmp_ws:
                iso = self.audit_workspace_isolation(Path(tmp_ws))
        for f in iso["findings"]:
            all_findings.append(
                AuditFinding(
                    check_id=f["check_id"],
                    passed=f["passed"],
                    severity=f["severity"],
                    detail=f["detail"],
                )
            )

        return _build_report(all_findings)

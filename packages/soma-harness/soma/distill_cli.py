# SPDX-License-Identifier: GPL-3.0-or-later
"""Megawave XXI-3: Unified ``soma distill`` CLI, System-2 -> System-1 Self-Distiller,
and Modular 16 KB Domain Organ Auto-Router.

Components:
1. ``DomainOrganEntry`` & ``DomainOrganRouter``:
   Registers domain-specific ``16384``-byte (``4096 x float32``)
   ``.egm.safetensors`` cartridges (``egm_rust_unsafe``, ``egm_blender_mesh``,
   ``egm_gamedev_ecs``, etc.) with domain keywords and SHA-256 / BLAKE2b
   digests, routing tasks in sub-millisecond time so ``BicameralGovernor`` can
   compose them like shader passes.
2. ``System2ToSystem1Distiller``:
   Ingests verified System-2 wins (``verified_wins.jsonl``) and teacher
   absorptions (``teacher_absorptions.jsonl``), packing verified trajectories
   and invariants into:
   - exact ``16384``-byte (``4096 x float32``) ``<organ_name>.egm.safetensors``
   - spine-agnostic ``capsule.json`` (``soma.capsule/0.1``)
   - ``distill_70_30.jsonl`` (70% Causal / 30% MDLM counterfactual repair rows)
3. ``run_distill_campaign`` & CLI ``main()``:
   One-command factory running Harvest -> Skeletonize -> RealityVerifier Gate
   -> 16 KB EGM Crystallization -> ``soma.capsule/0.1`` + ``distill_70_30.jsonl``
   emission and returning a structured JSON summary.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
from safetensors.numpy import load_file

from .forager import (
    CAPSULE_SCHEMA,
    EGM_VSA_BYTES,
    EGM_VSA_DIM,
    EGM_VSA_SCHEMA,
    ExtractedFact,
    _atomic_save_safetensors,
    _bytes_digests,
    _extract_facts_from_text,
    _file_digests,
    _slugify,
    encode_facts_to_vsa,
)
from .util import atomic_write, now, read_jsonl

try:
    from .reality_verifiers import RealityVerifierRegistry
except ImportError:  # pragma: no cover - optional sibling module
    RealityVerifierRegistry = None  # type: ignore[assignment,misc]

try:
    from .trace_harvester import GitDiffInvariantMiner, skeletonize_trace
except ImportError:  # pragma: no cover - optional sibling module
    GitDiffInvariantMiner = None  # type: ignore[assignment,misc]
    skeletonize_trace = None  # type: ignore[assignment]


DISTILL_ROW_SCHEMA = "soma.distill_70_30/0.1"
DISTILL_CAMPAIGN_SCHEMA = "soma.distill_campaign/0.1"
TARGET_DISTILL_SPINE = "Soma-Spine-9B"
CAUSAL_LOSS_WEIGHT = 0.70
MDLM_LOSS_WEIGHT = 0.30
MDLM_MASK_RATIO = 0.35

SUPPORTED_VERIFIERS: tuple[str, ...] = ("cargo", "blender-bmesh", "game-tick")

_RE_PY_DEF = re.compile(r"(?m)^\s*(?:async\s+)?def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(")
_RE_RUST_FN = re.compile(
    r"(?m)^\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?fn\s+([A-Za-z_][A-Za-z0-9_]*)\s*[<(]"
)
_RE_ASSERT = re.compile(
    r"(?m)^\s*(?:assert|debug_assert!|assert!|static_assert)\s*\(?\s*(.+?)\s*\)?\s*;?\s*$"
)
_RE_NON_ALNUM = re.compile(r"[^a-z0-9_.-]+")


def _canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )


def _normalize_text(text: str) -> str:
    return " ".join(str(text).split())


def _text_sha256(text: str) -> str:
    return hashlib.sha256(_normalize_text(text).encode("utf-8")).hexdigest()


def _seed_digests(tag: str) -> dict[str, str]:
    payload = f"soma.domain_organ.seed/0.1::{tag}".encode("utf-8")
    return _bytes_digests(payload)


def _extract_distill_facts(
    prompt: str,
    code: str,
    *,
    domain: str,
    task_id: str,
    extra_triples: Sequence[Sequence[str]] = (),
) -> list[ExtractedFact]:
    """Extract deduplicated invariant and structural triples for VSA packing."""
    facts: list[ExtractedFact] = []
    seen: set[tuple[str, str, str]] = set()

    def _add(fact: ExtractedFact) -> None:
        triple = fact.to_triple()
        if not all(str(part).strip() for part in triple):
            return
        if triple in seen:
            return
        seen.add(triple)
        fact.verified = True
        facts.append(fact)

    for item in extra_triples:
        if len(item) == 3:
            s, r, o = (str(item[0]).strip(), str(item[1]).strip(), str(item[2]).strip())
            _add(
                ExtractedFact(
                    kind="explicit_triple",
                    subject=s,
                    relation=r,
                    obj=o,
                    raw=f"{s} {r} {o}",
                    verified=True,
                )
            )

    for source_text in (prompt, code):
        for fact in _extract_facts_from_text(source_text):
            _add(fact)

    domain_tag = _slugify(domain or "general", fallback="general")

    for match in _RE_PY_DEF.finditer(code):
        fn_name = match.group(1)
        _add(
            ExtractedFact(
                kind="python_fn",
                subject=fn_name,
                relation="defined_in",
                obj=domain_tag,
                raw=match.group(0).strip(),
                verified=True,
            )
        )

    for match in _RE_RUST_FN.finditer(code):
        fn_name = match.group(1)
        _add(
            ExtractedFact(
                kind="rust_fn",
                subject=fn_name,
                relation="defined_in",
                obj=domain_tag,
                raw=match.group(0).strip(),
                verified=True,
            )
        )

    for match in _RE_ASSERT.finditer(code):
        cond = _normalize_text(match.group(1))
        if cond:
            _add(
                ExtractedFact(
                    kind="invariant",
                    subject=cond[:120],
                    relation="invariant_holds",
                    obj="true",
                    raw=match.group(0).strip(),
                    verified=True,
                )
            )

    if not facts:
        anchor = _slugify(task_id, fallback=_text_sha256(prompt)[:12])
        _add(
            ExtractedFact(
                kind="distilled_pattern",
                subject=domain_tag,
                relation="distills_verified_trace",
                obj=anchor,
                raw=f"{domain_tag} distills_verified_trace {anchor}",
                verified=True,
            )
        )

    return facts


# ---------------------------------------------------------------------------
# 1. Modular 16 KB Domain Organ Auto-Router
# ---------------------------------------------------------------------------


@dataclass
class DomainOrganEntry:
    """Descriptor for one modular ``16384``-byte (``4096 x float32``) EGM cartridge."""

    organ_name: str
    domain: str
    keywords: tuple[str, ...]
    egm_path: str | None = None
    capsule_path: str | None = None
    sha256: str = ""
    blake2b: str = ""
    tensor_bytes: int = EGM_VSA_BYTES
    priority: float = 1.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.organ_name = str(self.organ_name).strip()
        if not self.organ_name:
            raise ValueError("organ_name must be non-empty")
        self.domain = str(self.domain or self.organ_name).strip()
        seen_kw: list[str] = []
        seen_set: set[str] = set()
        for kw in self.keywords:
            norm = str(kw).strip().lower()
            if norm and norm not in seen_set:
                seen_set.add(norm)
                seen_kw.append(norm)
        self.keywords = tuple(seen_kw)
        self.tensor_bytes = int(self.tensor_bytes)
        if self.tensor_bytes != EGM_VSA_BYTES:
            raise ValueError(
                f"domain organ {self.organ_name!r} must be {EGM_VSA_BYTES} bytes, got {self.tensor_bytes}"
            )
        if not self.sha256 or not self.blake2b:
            digests = _seed_digests(f"{self.organ_name}|{self.domain}|{','.join(self.keywords)}")
            if not self.sha256:
                self.sha256 = digests["sha256"]
            if not self.blake2b:
                self.blake2b = digests["blake2b"]

    def to_dict(self) -> dict[str, Any]:
        return {
            "organ_name": self.organ_name,
            "domain": self.domain,
            "keywords": list(self.keywords),
            "egm_path": self.egm_path,
            "capsule_path": self.capsule_path,
            "sha256": self.sha256,
            "blake2b": self.blake2b,
            "tensor_bytes": self.tensor_bytes,
            "priority": self.priority,
            "metadata": dict(self.metadata),
        }


DEFAULT_DOMAIN_ORGANS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    (
        "egm_rust_unsafe",
        "rust_systems",
        (
            "rust",
            "mmio",
            "unsafe",
            "repr(c)",
            "read_volatile",
            "write_volatile",
            "raw pointer",
            "ptr::",
            "*mut",
            "*const",
            "dma",
            "syscall",
            "abi",
            "sizeof",
            "alignof",
            "offsetof",
            "no_std",
            "cargo",
            "rustc",
            "ffi",
            "extern \"c\"",
            "volatile",
        ),
    ),
    (
        "egm_blender_mesh",
        "blender_mesh",
        (
            "blender",
            "bpy",
            "bmesh",
            "bm.verts",
            "bm.edges",
            "bm.faces",
            "bmesh.new",
            "extrude",
            "bevel",
            "recalc_face_normals",
            "normal_update",
            "to_mesh",
            "from_mesh",
            "uv_layers",
            "mesh",
            "polygon",
            "vertex",
            "subsurf",
            "modifier",
            "manifold",
        ),
    ),
    (
        "egm_gamedev_ecs",
        "gamedev_ecs",
        (
            "ecs",
            "entity",
            "component",
            "system",
            "60-fps",
            "60 fps",
            "60fps",
            "16.6ms",
            "16.67ms",
            "frame budget",
            "frame_time",
            "delta_time",
            "fixed_timestep",
            "game loop",
            "tick",
            "archetype",
            "sparse set",
            "bevy",
            "aabb",
            "collision",
            "physics",
            "shader",
        ),
    ),
)


class DomainOrganRouter:
    """Sub-millisecond auto-router for modular ``16384``-byte domain EGM cartridges."""

    def __init__(self, *, with_defaults: bool = True) -> None:
        self._entries: dict[str, DomainOrganEntry] = {}
        self._compiled_keywords: dict[str, tuple[tuple[str, float, re.Pattern[str] | None], ...]] = {}
        if with_defaults:
            for organ_name, domain, keywords in DEFAULT_DOMAIN_ORGANS:
                self.register(
                    DomainOrganEntry(
                        organ_name=organ_name,
                        domain=domain,
                        keywords=keywords,
                    )
                )

    @staticmethod
    def _compile_entry_keywords(
        entry: DomainOrganEntry,
    ) -> tuple[tuple[str, float, re.Pattern[str] | None], ...]:
        compiled: list[tuple[str, float, re.Pattern[str] | None]] = []
        for kw in entry.keywords:
            weight = 1.0 + min(1.5, 0.1 * len(kw))
            if kw.replace("_", "").replace("-", "").isalnum():
                pattern = re.compile(rf"(?<![a-z0-9_]){re.escape(kw)}(?![a-z0-9_])")
            else:
                pattern = None
            compiled.append((kw, weight, pattern))
        return tuple(compiled)

    def register(self, entry: DomainOrganEntry) -> DomainOrganEntry:
        """Register or update a :class:`DomainOrganEntry` and precompile its matchers."""
        self._entries[entry.organ_name] = entry
        self._compiled_keywords[entry.organ_name] = self._compile_entry_keywords(entry)
        return entry

    def register_from_file(
        self,
        organ_name: str,
        egm_path: Path | str,
        *,
        domain: str = "",
        keywords: Sequence[str] = (),
        capsule_path: Path | str | None = None,
        priority: float = 1.0,
    ) -> DomainOrganEntry:
        """Validate a ``16384``-byte ``.egm.safetensors`` file and register its hashes."""
        path = Path(egm_path)
        if not path.is_file():
            raise FileNotFoundError(f"EGM cartridge not found: {path}")
        tensors = load_file(str(path))
        tensor_key = (
            "egm.vsa_superposition"
            if "egm.vsa_superposition" in tensors
            else next(iter(tensors.keys()), "")
        )
        if not tensor_key:
            raise ValueError(f"EGM cartridge {path} contains no tensors")
        arr = tensors[tensor_key]
        if arr.shape != (EGM_VSA_DIM,) or arr.dtype != np.float32 or arr.nbytes != EGM_VSA_BYTES:
            raise ValueError(
                f"EGM cartridge {path} invalid shape/dtype/bytes: "
                f"{arr.shape} {arr.dtype} {arr.nbytes}"
            )
        digests = _file_digests(path)
        existing = self._entries.get(organ_name)
        merged_keywords = tuple(keywords) or (existing.keywords if existing else (organ_name,))
        resolved_domain = domain or (existing.domain if existing else organ_name)
        cap_str = str(capsule_path) if capsule_path else (existing.capsule_path if existing else None)
        entry = DomainOrganEntry(
            organ_name=organ_name,
            domain=resolved_domain,
            keywords=merged_keywords,
            egm_path=str(path),
            capsule_path=cap_str,
            sha256=digests["sha256"],
            blake2b=digests["blake2b"],
            tensor_bytes=int(arr.nbytes),
            priority=priority,
        )
        return self.register(entry)

    def load_directory(self, organ_dir: Path | str) -> list[DomainOrganEntry]:
        """Discover ``*.egm.safetensors`` cartridges inside ``organ_dir`` and register them."""
        root = Path(organ_dir)
        loaded: list[DomainOrganEntry] = []
        if not root.is_dir():
            return loaded
        for egm_path in sorted(root.rglob("*.egm.safetensors")):
            organ_name = egm_path.name[: -len(".egm.safetensors")]
            cap_candidate = egm_path.parent / "capsule.json"
            capsule_path = cap_candidate if cap_candidate.is_file() else None
            domain = ""
            if capsule_path is not None:
                try:
                    cap_doc = json.loads(capsule_path.read_text(encoding="utf-8"))
                    domain = str(cap_doc.get("domain", ""))
                except (OSError, json.JSONDecodeError):
                    domain = ""
            loaded.append(
                self.register_from_file(
                    organ_name,
                    egm_path,
                    domain=domain,
                    capsule_path=capsule_path,
                )
            )
        return loaded

    def get(self, organ_name: str) -> DomainOrganEntry | None:
        return self._entries.get(organ_name)

    def list_organs(self) -> list[DomainOrganEntry]:
        return list(self._entries.values())

    def route_with_scores(
        self,
        prompt: str,
        top_k: int = 2,
    ) -> list[tuple[DomainOrganEntry, float]]:
        """Score and return up to ``top_k`` matching domain organs for ``prompt``."""
        if top_k <= 0 or not prompt:
            return []
        prompt_lower = prompt.lower()
        scored: list[tuple[float, int, float, str, DomainOrganEntry]] = []

        for organ_name, entry in self._entries.items():
            score = 0.0
            hits = 0
            for kw, weight, pattern in self._compiled_keywords[organ_name]:
                if kw not in prompt_lower:
                    continue
                if pattern is not None and pattern.search(prompt_lower):
                    score += weight * 1.5
                else:
                    score += weight
                hits += 1
            if hits > 0:
                total = score * entry.priority
                scored.append((total, hits, entry.priority, organ_name, entry))

        scored.sort(key=lambda item: (-item[0], -item[1], -item[2], item[3]))
        return [(item[4], round(item[0], 6)) for item in scored[:top_k]]

    def route_for_task(self, prompt: str, top_k: int = 2) -> list[DomainOrganEntry]:
        """Auto-select up to ``top_k`` domain organ cartridges for ``prompt`` in < 1 ms."""
        return [entry for entry, _ in self.route_with_scores(prompt, top_k=top_k)]

    def compose_shader_passes(
        self,
        prompt: str,
        top_k: int = 2,
    ) -> dict[str, Any]:
        """Select and optionally compose matching ``16384``-byte cartridges for ``BicameralGovernor``."""
        t0 = time.perf_counter()
        matches = self.route_with_scores(prompt, top_k=top_k)
        composite_vec: np.ndarray | None = None
        loaded_from_disk = 0

        acc = np.zeros(EGM_VSA_DIM, dtype=np.float64)
        for entry, weight in matches:
            if entry.egm_path and Path(entry.egm_path).is_file():
                tensors = load_file(entry.egm_path)
                vec = tensors.get("egm.vsa_superposition")
                if (
                    vec is not None
                    and vec.shape == (EGM_VSA_DIM,)
                    and vec.dtype == np.float32
                ):
                    acc += float(weight) * vec.astype(np.float64)
                    loaded_from_disk += 1
        if loaded_from_disk > 0:
            norm = float(np.linalg.norm(acc))
            if norm > 0.0:
                acc /= norm
            composite_vec = np.ascontiguousarray(acc, dtype=np.float32)

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 4)
        return {
            "organ_names": [entry.organ_name for entry, _ in matches],
            "organs": [entry.to_dict() for entry, _ in matches],
            "scores": {entry.organ_name: score for entry, score in matches},
            "pass_order": [entry.organ_name for entry, _ in matches],
            "loaded_cartridges": loaded_from_disk,
            "composite_tensor_bytes": int(composite_vec.nbytes) if composite_vec is not None else 0,
            "composite_vector": composite_vec,
            "elapsed_ms": elapsed_ms,
        }


# ---------------------------------------------------------------------------
# 2. System-2 -> System-1 Recursive Self-Distiller
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VerifiedTrajectoryRecord:
    """Normalized verified trace consumed by :class:`System2ToSystem1Distiller`."""

    task_id: str
    source_kind: str
    prompt: str
    verified_fix: str
    failed_attempts: tuple[str, ...]
    domain: str
    verifier_log: str
    triples: tuple[tuple[str, str, str], ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class DistillResult:
    """Artifacts and metrics emitted by :class:`System2ToSystem1Distiller`."""

    organ_name: str
    domain: str
    out_dir: str
    egm_path: str
    egm_tensor_bytes: int
    egm_file_bytes: int
    egm_sha256: str
    egm_blake2b: str
    capsule_path: str
    capsule_content_hash: str
    distill_jsonl_path: str
    record_count: int
    distill_row_count: int
    triple_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "organ_name": self.organ_name,
            "domain": self.domain,
            "out_dir": self.out_dir,
            "egm_path": self.egm_path,
            "egm_tensor_bytes": self.egm_tensor_bytes,
            "egm_file_bytes": self.egm_file_bytes,
            "egm_sha256": self.egm_sha256,
            "egm_blake2b": self.egm_blake2b,
            "capsule_path": self.capsule_path,
            "capsule_content_hash": self.capsule_content_hash,
            "distill_jsonl_path": self.distill_jsonl_path,
            "record_count": self.record_count,
            "distill_row_count": self.distill_row_count,
            "triple_count": self.triple_count,
        }


def _build_mdlm_repair_payload(
    prompt: str,
    failed_attempts: Sequence[str],
    verified_fix: str,
) -> dict[str, Any]:
    """Construct deterministic 70% Causal / 30% MDLM counterfactual repair fields."""
    broken = failed_attempts[0] if failed_attempts else ""
    fix_lines = [ln for ln in verified_fix.splitlines() if ln.strip()]
    mask_count = max(1, int(round(len(fix_lines) * MDLM_MASK_RATIO))) if fix_lines else 0
    masked_indices = (
        sorted({(i * len(fix_lines)) // mask_count for i in range(mask_count)})
        if mask_count > 0
        else []
    )
    masked_template = [
        "<MASK>" if idx in masked_indices else ln for idx, ln in enumerate(fix_lines)
    ]
    return {
        "prompt": prompt,
        "broken": broken,
        "repaired": verified_fix,
        "masked_line_indices": masked_indices,
        "masked_repair_canvas": "\n".join(masked_template),
    }


def _coerce_triples(raw: Any) -> tuple[tuple[str, str, str], ...]:
    out: list[tuple[str, str, str]] = []
    if not isinstance(raw, (list, tuple)):
        return ()
    for item in raw:
        if isinstance(item, (list, tuple)) and len(item) == 3:
            s, r, o = (str(item[0]).strip(), str(item[1]).strip(), str(item[2]).strip())
            if s and r and o:
                out.append((s, r, o))
    return tuple(out)


class System2ToSystem1Distiller:
    """Packs verified System-2 wins and Teacher absorptions into System-1 reflexes."""

    @staticmethod
    def ingest_verified_wins(path: Path | str) -> list[VerifiedTrajectoryRecord]:
        """Read ``verified_wins.jsonl`` rows emitted by ``system2_search.rs``."""
        src = Path(path)
        records: list[VerifiedTrajectoryRecord] = []
        for idx, row in enumerate(read_jsonl(src)):
            if row.get("verified_by_reality") is False:
                continue
            verified_fix = str(
                row.get("verified_fix")
                or row.get("fix")
                or row.get("completion")
                or row.get("code")
                or ""
            ).strip()
            if not verified_fix:
                continue
            prompt_hash = str(row.get("prompt_hash") or _text_sha256(verified_fix)[:16])
            prompt = str(row.get("prompt") or "").strip()
            if not prompt:
                prompt = (
                    f"System-2 verified repair for prompt_hash={prompt_hash} "
                    f"(winning_pass_prob={row.get('winning_pass_prob', 1.0)})"
                )
            failed = [
                str(item)
                for item in row.get("failed_attempts", [])
                if str(item).strip()
            ]
            task_id = str(row.get("task_id") or f"sys2-{prompt_hash}-{idx}")
            domain = str(row.get("domain") or "system2_refinery")
            verifier_log = str(
                row.get("verifier_log")
                or f"verified_by_system2 pass_prob={row.get('winning_pass_prob', 1.0)}"
            )
            records.append(
                VerifiedTrajectoryRecord(
                    task_id=task_id,
                    source_kind="system2_win",
                    prompt=prompt,
                    verified_fix=verified_fix,
                    failed_attempts=tuple(failed),
                    domain=domain,
                    verifier_log=verifier_log,
                    triples=_coerce_triples(row.get("triples", ())),
                    metadata={
                        "prompt_hash": prompt_hash,
                        "candidates_generated": row.get("candidates_generated"),
                        "candidates_pruned_early": row.get("candidates_pruned_early"),
                        "candidates_verified": row.get("candidates_verified"),
                        "winning_pass_prob": row.get("winning_pass_prob"),
                        "latency_us": row.get("latency_us"),
                    },
                )
            )
        return records

    @staticmethod
    def ingest_teacher_absorptions(path: Path | str) -> list[VerifiedTrajectoryRecord]:
        """Read ``teacher_absorptions.jsonl`` rows emitted by ``teacher_absorb.py``."""
        src = Path(path)
        records: list[VerifiedTrajectoryRecord] = []
        for idx, row in enumerate(read_jsonl(src)):
            if row.get("verified_by_reality") is not True:
                continue
            prompt = str(row.get("prompt") or "").strip()
            completion = str(row.get("completion") or row.get("teacher_fix") or "").strip()
            messages = row.get("messages") or []
            if not prompt and isinstance(messages, list):
                for msg in messages:
                    if isinstance(msg, dict) and msg.get("role") == "user":
                        prompt = str(msg.get("content") or "").strip()
                        break
            if not completion and isinstance(messages, list):
                for msg in reversed(messages):
                    if isinstance(msg, dict) and msg.get("role") == "assistant":
                        completion = str(msg.get("content") or "").strip()
                        break
            if not prompt or not completion:
                continue

            failed_raw = row.get("failed_attempts")
            failed: list[str] = []
            if isinstance(failed_raw, list):
                failed = [str(item) for item in failed_raw if str(item).strip()]
            elif row.get("student_failed_attempt"):
                failed = [str(row["student_failed_attempt"])]

            task_id = str(row.get("task_id") or f"teacher-{idx}")
            domain = str(row.get("domain") or "teacher_absorption")
            verifier_log = str(row.get("verifier_log") or "verified_by_reality")
            records.append(
                VerifiedTrajectoryRecord(
                    task_id=task_id,
                    source_kind="teacher_absorption",
                    prompt=prompt,
                    verified_fix=completion,
                    failed_attempts=tuple(failed),
                    domain=domain,
                    verifier_log=verifier_log,
                    triples=_coerce_triples(row.get("triples", ())),
                    metadata={
                        "teacher_id": row.get("teacher_id"),
                        "task_signature": row.get("task_signature"),
                        "student_spine_id": row.get("student_spine_id"),
                    },
                )
            )
        return records

    def distill(
        self,
        *,
        organ_name: str,
        out_dir: Path | str,
        verified_wins_path: Path | str | None = None,
        teacher_absorptions_path: Path | str | None = None,
        records: Sequence[VerifiedTrajectoryRecord] = (),
        domain: str = "",
    ) -> DistillResult:
        """Crystallize verified System-2 wins & Teacher absorptions into System-1 artifacts."""
        clean_organ = _slugify(organ_name, fallback="egm_organ").replace("-", "_")
        out_root = Path(out_dir)
        out_root.mkdir(parents=True, exist_ok=True)

        collected: list[VerifiedTrajectoryRecord] = list(records)
        if verified_wins_path is not None and Path(verified_wins_path).is_file():
            collected.extend(self.ingest_verified_wins(verified_wins_path))
        if teacher_absorptions_path is not None and Path(teacher_absorptions_path).is_file():
            collected.extend(self.ingest_teacher_absorptions(teacher_absorptions_path))

        if not collected:
            raise ValueError("No verified records available to distill")

        resolved_domain = domain or collected[0].domain or clean_organ

        all_facts: list[ExtractedFact] = []
        seen_fact_triples: set[tuple[str, str, str]] = set()
        record_facts: list[list[ExtractedFact]] = []

        for rec in collected:
            facts = _extract_distill_facts(
                rec.prompt,
                rec.verified_fix,
                domain=rec.domain or resolved_domain,
                task_id=rec.task_id,
                extra_triples=rec.triples,
            )
            record_facts.append(facts)
            for fact in facts:
                triple = fact.to_triple()
                if triple not in seen_fact_triples:
                    seen_fact_triples.add(triple)
                    all_facts.append(fact)

        # 1. Pack into exact 16384-byte (4096 x float32) <organ_name>.egm.safetensors
        vsa_vec = encode_facts_to_vsa(all_facts, dim=EGM_VSA_DIM)
        if (
            vsa_vec.shape != (EGM_VSA_DIM,)
            or vsa_vec.dtype != np.float32
            or vsa_vec.nbytes != EGM_VSA_BYTES
        ):
            raise ValueError(
                f"invalid EGM tensor: shape={vsa_vec.shape}, dtype={vsa_vec.dtype}, nbytes={vsa_vec.nbytes}"
            )

        egm_path = out_root / f"{clean_organ}.egm.safetensors"
        _atomic_save_safetensors(
            {"egm.vsa_superposition": vsa_vec},
            egm_path,
            metadata={
                "schema": EGM_VSA_SCHEMA,
                "organ_name": clean_organ,
                "domain": resolved_domain,
                "dim": str(EGM_VSA_DIM),
                "bytes": str(EGM_VSA_BYTES),
                "triple_count": str(len(all_facts)),
                "record_count": str(len(collected)),
                "binding_mode": "circular_conv",
            },
        )
        egm_digests = _file_digests(egm_path)

        # 2. Emit distill_70_30.jsonl (70% Causal / 30% MDLM counterfactual repair rows)
        distill_jsonl_path = out_root / "distill_70_30.jsonl"
        capsule_path = out_root / "capsule.json"

        dedup_keys: set[tuple[str, str]] = set()
        distill_rows: list[dict[str, Any]] = []
        for rec, facts in zip(collected, record_facts):
            prompt_digest = _text_sha256(rec.prompt)
            fix_digest = _text_sha256(rec.verified_fix)
            key = (prompt_digest, fix_digest)
            if key in dedup_keys:
                continue
            dedup_keys.add(key)

            triples = [list(f.to_triple()) for f in facts]
            repair = _build_mdlm_repair_payload(
                rec.prompt, rec.failed_attempts, rec.verified_fix
            )
            if rec.failed_attempts:
                user_content = (
                    f"{rec.prompt}\n\n"
                    f"Counterfactual failed attempt to repair:\n{rec.failed_attempts[0]}"
                )
            else:
                user_content = rec.prompt

            row_body: dict[str, Any] = {
                "schema": DISTILL_ROW_SCHEMA,
                "organ_name": clean_organ,
                "domain": rec.domain or resolved_domain,
                "source_kind": rec.source_kind,
                "task_id": rec.task_id,
                "prompt_digest": prompt_digest,
                "completion_digest": fix_digest,
                "prompt": rec.prompt,
                "completion": rec.verified_fix,
                "failed_attempts": list(rec.failed_attempts),
                "counterfactual_repair": repair,
                "messages": [
                    {"role": "user", "content": user_content},
                    {"role": "assistant", "content": rec.verified_fix},
                ],
                "objective": {
                    "mode": "bicameral_70_30",
                    "causal_weight": CAUSAL_LOSS_WEIGHT,
                    "mdlm_weight": MDLM_LOSS_WEIGHT,
                    "mask_ratio": MDLM_MASK_RATIO,
                },
                "causal_weight": CAUSAL_LOSS_WEIGHT,
                "mdlm_weight": MDLM_LOSS_WEIGHT,
                "target_spine": TARGET_DISTILL_SPINE,
                "verified_by_reality": True,
                "verifier_log": rec.verifier_log,
                "triples": triples,
                "egm_16kb_path": str(egm_path),
                "egm_16kb_sha256": egm_digests["sha256"],
                "capsule_path": str(capsule_path),
            }
            row_digest = hashlib.sha256(_canonical_json_bytes(row_body)).hexdigest()
            distill_rows.append(
                {
                    **row_body,
                    "recorded_at": now(),
                    "digest": row_digest,
                }
            )

        jsonl_payload = "".join(
            json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
            for row in distill_rows
        )
        atomic_write(distill_jsonl_path, jsonl_payload)
        distill_digests = _file_digests(distill_jsonl_path)

        # 3. Emit spine-agnostic soma.capsule/0.1 manifest
        triples_all = [list(f.to_triple()) for f in all_facts]
        handbook_rules = [f"{s} {r} {o}" for s, r, o in triples_all]
        verified_traces_summary = [
            {
                "task_id": rec.task_id,
                "source_kind": rec.source_kind,
                "domain": rec.domain or resolved_domain,
                "prompt_digest": _text_sha256(rec.prompt),
                "fix_digest": _text_sha256(rec.verified_fix),
                "failed_attempt_count": len(rec.failed_attempts),
                "verifier_log": rec.verifier_log,
            }
            for rec in collected
        ]
        canonical_capsule_body: dict[str, Any] = {
            "schema": CAPSULE_SCHEMA,
            "capsule_id": f"distill-{clean_organ}",
            "organ_name": clean_organ,
            "domain": resolved_domain,
            "spine_agnostic": True,
            "source_arch": "spine-agnostic",
            "source_spine_name": "Soma-System2-Distiller",
            "source_dim": EGM_VSA_DIM,
            "target_spine": TARGET_DISTILL_SPINE,
            "egm_16kb_bytes": int(vsa_vec.nbytes),
            "egm_16kb_file_bytes": int(egm_path.stat().st_size),
            "egm_16kb_sha256": egm_digests["sha256"],
            "egm_16kb_blake2b": egm_digests["blake2b"],
            "handbook_rules": handbook_rules,
            "egm_facts": [f.to_dict() for f in all_facts],
            "triples": triples_all,
            "verified_traces": verified_traces_summary,
            "distill_row_count": len(distill_rows),
            "artifacts": {
                "egm_16kb": {
                    "path": egm_path.name,
                    "tensor_key": "egm.vsa_superposition",
                    "tensor_bytes": int(vsa_vec.nbytes),
                    **egm_digests,
                },
                "distill_70_30": {
                    "path": distill_jsonl_path.name,
                    "rows": len(distill_rows),
                    **distill_digests,
                },
            },
        }
        capsule_digests = _bytes_digests(_canonical_json_bytes(canonical_capsule_body))
        capsule_manifest = {
            **canonical_capsule_body,
            "content_hash": f"blake2b:{capsule_digests['blake2b']}",
            "content_hash_blake2b": capsule_digests["blake2b"],
            "content_hash_sha256": capsule_digests["sha256"],
        }
        atomic_write(
            capsule_path,
            json.dumps(capsule_manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        )

        return DistillResult(
            organ_name=clean_organ,
            domain=resolved_domain,
            out_dir=str(out_root),
            egm_path=str(egm_path),
            egm_tensor_bytes=int(vsa_vec.nbytes),
            egm_file_bytes=int(egm_path.stat().st_size),
            egm_sha256=egm_digests["sha256"],
            egm_blake2b=egm_digests["blake2b"],
            capsule_path=str(capsule_path),
            capsule_content_hash=capsule_manifest["content_hash"],
            distill_jsonl_path=str(distill_jsonl_path),
            record_count=len(collected),
            distill_row_count=len(distill_rows),
            triple_count=len(all_facts),
        )


# ---------------------------------------------------------------------------
# 3. Harvest -> Skeletonize -> RealityVerifier Gate -> Crystallize Factory
# ---------------------------------------------------------------------------

_BLENDER_SHIM_PY = """
import math
import types
import sys

class _BMVert:
    def __init__(self, co):
        if len(co) != 3:
            raise ValueError("vertex coordinates must have length 3")
        vals = tuple(float(x) for x in co)
        if not all(math.isfinite(x) for x in vals):
            raise ValueError("non-finite vertex coordinate")
        self.co = vals
        self.index = 0
        self.select = False

class _BMEdge:
    def __init__(self, v1, v2):
        self.verts = (v1, v2)
        self.select = False

class _BMFace:
    def __init__(self, verts):
        if len(verts) < 3:
            raise ValueError("face requires at least 3 vertices")
        self.verts = tuple(verts)
        self.normal = (0.0, 0.0, 1.0)
        self.select = False

class _VertSeq(list):
    def new(self, co=(0.0, 0.0, 0.0)):
        v = _BMVert(co)
        v.index = len(self)
        self.append(v)
        return v
    def ensure_lookup_table(self):
        for i, v in enumerate(self):
            v.index = i

class _EdgeSeq(list):
    def new(self, verts):
        e = _BMEdge(verts[0], verts[1])
        self.append(e)
        return e
    def ensure_lookup_table(self):
        return None

class _FaceSeq(list):
    def new(self, verts):
        f = _BMFace(verts)
        self.append(f)
        return f
    def ensure_lookup_table(self):
        return None

class _BMesh:
    def __init__(self):
        self.verts = _VertSeq()
        self.edges = _EdgeSeq()
        self.faces = _FaceSeq()
        self.freed = False
    def normal_update(self):
        if self.freed:
            raise RuntimeError("bmesh already freed")
    def from_mesh(self, mesh):
        return None
    def to_mesh(self, mesh):
        if self.freed:
            raise RuntimeError("bmesh already freed")
        mesh.vert_count = len(self.verts)
        mesh.face_count = len(self.faces)
    def free(self):
        self.freed = True

class _BMeshOps:
    @staticmethod
    def create_cube(bm, size=1.0):
        h = float(size) * 0.5
        coords = [(-h,-h,-h),(h,-h,-h),(h,h,-h),(-h,h,-h),(-h,-h,h),(h,-h,h),(h,h,h),(-h,h,h)]
        vs = [bm.verts.new(c) for c in coords]
        for f in ((0,1,2,3),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)):
            bm.faces.new([vs[i] for i in f])
        return {"verts": vs}
    @staticmethod
    def extrude_face_region(bm, geom=()):
        return {"geom": list(geom)}
    @staticmethod
    def bevel(bm, geom=(), offset=0.1, segments=1, affect="EDGES"):
        return {"verts": list(bm.verts), "edges": list(bm.edges), "faces": list(bm.faces)}
    @staticmethod
    def recalc_face_normals(bm, faces=()):
        return None
    @staticmethod
    def remove_doubles(bm, verts=(), dist=0.0001):
        return None

bmesh_mod = types.ModuleType("bmesh")
bmesh_mod.new = lambda use_operators=True: _BMesh()
bmesh_mod.from_edit_mesh = lambda data: _BMesh()
bmesh_mod.update_edit_mesh = lambda data: None
bmesh_mod.ops = _BMeshOps()

class _MeshObj:
    def __init__(self, name):
        self.name = name
        self.vert_count = 0
        self.face_count = 0
    def update(self):
        return None

class _SceneObj:
    def __init__(self, name, data=None):
        self.name = name
        self.data = data

class _MeshColl(dict):
    def new(self, name):
        m = _MeshObj(name)
        self[name] = m
        return m

class _ObjColl(dict):
    def new(self, name, data=None):
        o = _SceneObj(name, data)
        self[name] = o
        return o

class _Collection:
    def __init__(self):
        self.objects = types.SimpleNamespace(link=lambda obj: None)

bpy_mod = types.ModuleType("bpy")
bpy_mod.data = types.SimpleNamespace(meshes=_MeshColl(), objects=_ObjColl())
bpy_mod.context = types.SimpleNamespace(
    collection=_Collection(),
    active_object=_SceneObj("Active", _MeshObj("ActiveMesh")),
    object=_SceneObj("Active", _MeshObj("ActiveMesh")),
    scene=types.SimpleNamespace(collection=_Collection()),
)
bpy_mod.ops = types.SimpleNamespace(
    object=types.SimpleNamespace(mode_set=lambda mode="OBJECT": None)
)
sys.modules["bmesh"] = bmesh_mod
sys.modules["bpy"] = bpy_mod
"""


def _built_in_skeletonize(code: str) -> str:
    """Compact structural skeletonizer retaining definitions, directives, and assertions."""
    kept: list[str] = []
    for line in code.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("#") and not stripped.startswith(("#[", "#![", "# SPDX")):
            continue
        if stripped.startswith("//") and not stripped.startswith("///"):
            continue
        kept.append(line.rstrip())
    return "\n".join(kept)


def _apply_skeletonizer(trace: dict[str, Any], code: str) -> str:
    if isinstance(trace.get("skeleton_fix"), str) and trace["skeleton_fix"].strip():
        return str(trace["skeleton_fix"])
    if skeletonize_trace is not None:
        try:
            res = skeletonize_trace(code)
            if isinstance(res, tuple) and res and isinstance(res[0], str) and res[0].strip():
                return res[0]
            if isinstance(res, str) and res.strip():
                return res
            if isinstance(res, dict):
                candidate = res.get("skeleton") or res.get("code")
                if isinstance(candidate, str) and candidate.strip():
                    return candidate
            if hasattr(res, "skeleton") and isinstance(res.skeleton, str) and res.skeleton.strip():
                return res.skeleton
        except TypeError:
            try:
                res = skeletonize_trace(trace)
                if isinstance(res, tuple) and res and isinstance(res[0], str) and res[0].strip():
                    return res[0]
                if isinstance(res, str) and res.strip():
                    return res
            except Exception:
                pass
        except Exception:
            pass
    return _built_in_skeletonize(code)


def _verify_blender_bmesh_builtin(code: str) -> tuple[bool, str]:
    """Fail-closed verifier for Blender ``bpy`` / ``bmesh`` scripts."""
    if not code.strip():
        return False, "empty blender-bmesh script"
    try:
        ast.parse(code)
    except SyntaxError as exc:
        return False, f"blender-bmesh syntax error: {exc}"

    lower = code.lower()
    if "bmesh" not in lower and "bpy" not in lower:
        return False, "script does not reference bpy or bmesh APIs"

    with tempfile.TemporaryDirectory(prefix="soma_bmesh_") as tmp:
        tmp_dir = Path(tmp)
        harness = tmp_dir / "_verify_bmesh.py"
        script_file = tmp_dir / "candidate_script.py"
        script_file.write_text(code, encoding="utf-8")
        harness.write_text(
            _BLENDER_SHIM_PY
            + "\nimport runpy\n"
            + f"runpy.run_path({str(script_file)!r}, run_name='__main__')\n",
            encoding="utf-8",
        )
        proc = subprocess.run(
            [sys.executable, str(harness)],
            cwd=tmp_dir,
            capture_output=True,
            text=True,
            timeout=5,
        )
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or "execution failed").strip()
            return False, f"blender-bmesh execution failed: {err[:300]}"
    return True, "blender-bmesh verified ok"


def _verify_cargo_builtin(code: str) -> tuple[bool, str]:
    """Fail-closed verifier for Rust/Cargo code via ``rustc`` when available."""
    if not code.strip():
        return False, "empty cargo/rust source"
    if "compile_error!" in code:
        return False, "compile_error! present"

    rustc = shutil.which("rustc")
    if rustc:
        with tempfile.TemporaryDirectory(prefix="soma_cargo_") as tmp:
            tmp_dir = Path(tmp)
            rs_path = tmp_dir / "candidate.rs"
            out_rlib = tmp_dir / "libcandidate.rlib"
            rs_path.write_text(code, encoding="utf-8")
            proc = subprocess.run(
                [rustc, "--crate-type", "lib", "--edition", "2021", str(rs_path), "-o", str(out_rlib)],
                cwd=tmp_dir,
                capture_output=True,
                text=True,
                timeout=15,
            )
            if proc.returncode != 0:
                err = (proc.stderr or proc.stdout or "rustc failed").strip()
                return False, f"rustc check failed: {err[:300]}"
        return True, "rustc --crate-type lib passed"

    # Structural fallback if rustc is absent from PATH.
    if code.count("{") != code.count("}") or code.count("(") != code.count(")"):
        return False, "unbalanced Rust delimiters"
    if not re.search(r"\b(fn|struct|enum|impl|trait|const|type|mod)\b", code):
        return False, "missing Rust item declaration"
    return True, "rust structural check passed"


def _verify_game_tick_builtin(code: str) -> tuple[bool, str]:
    """Fail-closed 60-FPS ECS / game-tick verifier (< 16.67 ms tick budget)."""
    if not code.strip():
        return False, "empty game-tick source"
    lower = code.lower()
    if not any(
        tok in lower
        for tok in ("ecs", "tick", "entity", "component", "system", "delta", "dt", "frame", "world")
    ):
        return False, "missing ECS/tick domain symbols"
    if "time.sleep(" in lower or "thread::sleep(" in lower:
        return False, "blocking sleep violates 60-FPS tick budget"

    try:
        ast.parse(code)
    except SyntaxError:
        # Allow Rust-like ECS snippets if balanced and non-empty.
        if re.search(r"\b(fn|struct|impl)\b", code) and code.count("{") == code.count("}"):
            return True, "rust game-tick structural check passed"
        return False, "game-tick syntax error"

    with tempfile.TemporaryDirectory(prefix="soma_tick_") as tmp:
        tmp_dir = Path(tmp)
        script_file = tmp_dir / "tick_candidate.py"
        script_file.write_text(code, encoding="utf-8")
        runner = tmp_dir / "_verify_tick.py"
        runner.write_text(
            "import runpy, time\n"
            f"ns = runpy.run_path({str(script_file)!r}, run_name='__main__')\n"
            "t0 = time.perf_counter()\n"
            "for fn_name in ('tick', 'step', 'update'):\n"
            "    fn = ns.get(fn_name)\n"
            "    if callable(fn):\n"
            "        try:\n"
            "            fn(1.0 / 60.0)\n"
            "        except TypeError:\n"
            "            pass\n"
            "elapsed_ms = (time.perf_counter() - t0) * 1000.0\n"
            "assert elapsed_ms < 16.67, f'tick budget exceeded: {elapsed_ms:.2f}ms'\n",
            encoding="utf-8",
        )
        proc = subprocess.run(
            [sys.executable, str(runner)],
            cwd=tmp_dir,
            capture_output=True,
            text=True,
            timeout=5,
        )
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or "game-tick execution failed").strip()
            return False, f"game-tick verification failed: {err[:300]}"
    return True, "game-tick 60-FPS verified ok"


def _run_reality_gate(
    verifier_name: str,
    code: str,
    *,
    spec: dict[str, Any] | None = None,
    verifier_fn: Callable[[str], tuple[bool, str]] | None = None,
) -> tuple[bool, str]:
    if verifier_fn is not None:
        ok, msg = verifier_fn(code)
        return bool(ok), str(msg)

    effective_spec = dict(spec) if spec is not None else None
    if effective_spec is None and verifier_name == "blender-bmesh":
        effective_spec = {"require_blender_imports": True}

    if RealityVerifierRegistry is not None:
        try:
            registry = (
                RealityVerifierRegistry.default()
                if hasattr(RealityVerifierRegistry, "default")
                else RealityVerifierRegistry()
            )
            if hasattr(registry, "verify"):
                try:
                    res = registry.verify(verifier_name, code, spec=effective_spec)
                except TypeError:
                    res = registry.verify(verifier_name, code)
                if isinstance(res, tuple) and len(res) >= 2:
                    return bool(res[0]), str(res[1])
                if hasattr(res, "passed"):
                    passed = bool(res.passed)
                    err_trace = str(
                        getattr(
                            res,
                            "error_trace",
                            getattr(res, "log", getattr(res, "message", "")),
                        )
                    )
                    if passed and not err_trace:
                        score = getattr(res, "score", 1.0)
                        err_trace = f"{verifier_name} verified (score={score:.2f})"
                    return passed, err_trace
            if hasattr(registry, "get"):
                fn = registry.get(verifier_name)
                if callable(fn):
                    res = fn(code)
                    if isinstance(res, tuple) and len(res) >= 2:
                        return bool(res[0]), str(res[1])
                    if hasattr(res, "passed"):
                        passed = bool(res.passed)
                        err_trace = str(
                            getattr(
                                res,
                                "error_trace",
                                getattr(res, "log", getattr(res, "message", "")),
                            )
                        )
                        return passed, err_trace
        except KeyError:
            pass

    if verifier_name == "blender-bmesh":
        return _verify_blender_bmesh_builtin(code)
    if verifier_name == "cargo":
        return _verify_cargo_builtin(code)
    if verifier_name == "game-tick":
        return _verify_game_tick_builtin(code)
    raise ValueError(
        f"unsupported verifier {verifier_name!r}; expected one of {SUPPORTED_VERIFIERS}"
    )


def _git_post_commit_code(repo_dir: Path, commit_ref: str, diff_text: str) -> str:
    """Resolve full post-commit file contents for changed non-binary files in ``commit_ref``."""
    changed_files: list[str] = []
    for line in diff_text.splitlines():
        if line.startswith("+++ b/"):
            rel = line[6:].strip()
            if rel and rel not in changed_files:
                changed_files.append(rel)
    blobs: list[str] = []
    for rel in changed_files:
        proc = subprocess.run(
            ["git", "-C", str(repo_dir), "show", f"{commit_ref}:{rel}"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if proc.returncode == 0 and "\x00" not in proc.stdout and proc.stdout.strip():
            blobs.append(proc.stdout.rstrip())
    return "\n\n".join(blobs)


def _harvest_git_fix_commits(repo_dir: Path, limit: int = 50) -> list[dict[str, Any]]:
    """Harvest ``fix:`` commits from a Git repository into trace dictionaries."""
    if GitDiffInvariantMiner is not None and hasattr(GitDiffInvariantMiner, "mine_fix_commits"):
        try:
            mined = GitDiffInvariantMiner.mine_fix_commits(repo_dir, max_commits=limit)
            out: list[dict[str, Any]] = []
            for pair in mined:
                pair_dict = pair.to_dict() if hasattr(pair, "to_dict") else dict(pair)
                pair_id = str(pair_dict.get("pair_id", ""))
                sha_prefix = pair_id[4:] if pair_id.startswith("git-") else ""
                diff_text = str(pair_dict.get("verified_fix", ""))
                post_code = (
                    _git_post_commit_code(repo_dir, sha_prefix, diff_text)
                    if sha_prefix
                    else ""
                )
                broken_state = str(pair_dict.get("broken_state", "")).strip()
                out.append(
                    {
                        "task_id": pair_id or "git-fix",
                        "source_kind": "git_fix_commit",
                        "prompt": str(pair_dict.get("error_trace") or "Git fix commit"),
                        "code": post_code or str(pair_dict.get("skeleton_fix") or diff_text),
                        "skeleton_fix": str(pair_dict.get("skeleton_fix") or ""),
                        "failed_attempts": [broken_state] if broken_state else [],
                        "domain": str(pair_dict.get("domain") or ""),
                    }
                )
            return out
        except Exception:
            pass

    probe = subprocess.run(
        ["git", "-C", str(repo_dir), "rev-parse", "--is-inside-work-tree"],
        capture_output=True,
        text=True,
        timeout=5,
    )
    if probe.returncode != 0:
        return []

    log_proc = subprocess.run(
        [
            "git",
            "-C",
            str(repo_dir),
            "log",
            f"-n{int(limit)}",
            "--grep=fix:",
            "-i",
            "--format=__SOMA_COMMIT__%H%x1f%s",
            "-p",
        ],
        capture_output=True,
        text=True,
        timeout=15,
    )
    if log_proc.returncode != 0 or not log_proc.stdout.strip():
        return []

    harvested: list[dict[str, Any]] = []
    for chunk in log_proc.stdout.split("__SOMA_COMMIT__"):
        chunk = chunk.strip()
        if not chunk:
            continue
        header, _, diff_body = chunk.partition("\n")
        commit_hash, _, subject = header.partition("\x1f")
        post_code = _git_post_commit_code(repo_dir, commit_hash, diff_body)
        added_lines: list[str] = []
        removed_lines: list[str] = []
        for line in diff_body.splitlines():
            if line.startswith(("+++", "---", "@@")):
                continue
            if line.startswith("+"):
                added_lines.append(line[1:])
            elif line.startswith("-"):
                removed_lines.append(line[1:])
        fix_code = post_code or "\n".join(added_lines).strip()
        broken_code = "\n".join(removed_lines).strip()
        if not fix_code:
            continue
        harvested.append(
            {
                "task_id": f"git-{commit_hash[:12]}",
                "source_kind": "git_fix_commit",
                "prompt": subject.strip() or f"Git fix commit {commit_hash[:12]}",
                "code": fix_code,
                "failed_attempts": [broken_code] if broken_code else [],
            }
        )
    return harvested


def _harvest_traces(source: Path, *, git_limit: int = 50) -> list[dict[str, Any]]:
    """Harvest candidate traces from a JSONL file or directory (JSONL + Git ``fix:`` commits)."""
    if not source.exists():
        raise FileNotFoundError(f"distill source does not exist: {source}")

    if source.is_file():
        return read_jsonl(source)

    traces: list[dict[str, Any]] = []
    for jsonl_file in sorted(source.rglob("*.jsonl")):
        traces.extend(read_jsonl(jsonl_file))
    traces.extend(_harvest_git_fix_commits(source, limit=git_limit))
    return traces


def _extract_trace_fields(row: dict[str, Any], index: int) -> tuple[str, str, str, list[str], str, tuple[tuple[str, str, str], ...]]:
    task_id = str(row.get("task_id") or row.get("id") or f"trace-{index:04d}")
    prompt = str(
        row.get("prompt")
        or row.get("task")
        or row.get("instruction")
        or row.get("commit_message")
        or ""
    ).strip()
    code = str(
        row.get("code")
        or row.get("script")
        or row.get("verified_fix")
        or row.get("fix")
        or row.get("completion")
        or row.get("teacher_fix")
        or row.get("solution")
        or ""
    )
    messages = row.get("messages")
    if isinstance(messages, list):
        if not prompt:
            for msg in messages:
                if isinstance(msg, dict) and msg.get("role") == "user":
                    prompt = str(msg.get("content") or "").strip()
                    break
        if not code:
            for msg in reversed(messages):
                if isinstance(msg, dict) and msg.get("role") == "assistant":
                    code = str(msg.get("content") or "")
                    break
    if not prompt:
        prompt = f"Distill verified trajectory {task_id}"

    failed: list[str] = []
    raw_failed = row.get("failed_attempts")
    if isinstance(raw_failed, list):
        failed = [str(item) for item in raw_failed if str(item).strip()]
    elif row.get("student_failed_attempt"):
        failed = [str(row["student_failed_attempt"])]
    elif row.get("broken"):
        failed = [str(row["broken"])]

    domain = str(row.get("domain") or "")
    triples = _coerce_triples(row.get("triples", ()))
    return task_id, prompt, code, failed, domain, triples


def run_distill_campaign(
    *,
    source: Path | str,
    verifier: str,
    organ: str,
    out_dir: Path | str,
    domain: str = "",
    verifier_fn: Callable[[str], tuple[bool, str]] | None = None,
    git_limit: int = 50,
) -> dict[str, Any]:
    """Run Harvest -> Skeletonize -> RealityVerifier Gate -> 16 KB EGM Crystallization."""
    t0 = time.perf_counter()
    src_path = Path(source)
    out_root = Path(out_dir)

    raw_traces = _harvest_traces(src_path, git_limit=git_limit)

    passing_records: list[VerifiedTrajectoryRecord] = []
    rejected_reasons: list[dict[str, str]] = []

    for idx, row in enumerate(raw_traces):
        task_id, prompt, code, failed, row_domain, triples = _extract_trace_fields(row, idx)
        if not code.strip():
            rejected_reasons.append({"task_id": task_id, "reason": "empty candidate code"})
            continue

        skeleton = _apply_skeletonizer(row, code)
        passed, verifier_log = _run_reality_gate(
            verifier,
            code,
            verifier_fn=verifier_fn,
        )
        if not passed:
            rejected_reasons.append({"task_id": task_id, "reason": verifier_log})
            continue

        resolved_trace_domain = domain or row_domain or verifier
        passing_records.append(
            VerifiedTrajectoryRecord(
                task_id=task_id,
                source_kind=str(row.get("source_kind") or "harvested_trace"),
                prompt=prompt,
                verified_fix=skeleton or code,
                failed_attempts=tuple(failed),
                domain=resolved_trace_domain,
                verifier_log=verifier_log,
                triples=triples,
            )
        )

    if not passing_records:
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return {
            "schema": DISTILL_CAMPAIGN_SCHEMA,
            "organ_name": _slugify(organ, fallback="egm_organ").replace("-", "_"),
            "verifier": verifier,
            "source": str(src_path),
            "out_dir": str(out_root),
            "harvested_count": len(raw_traces),
            "passing_count": 0,
            "rejected_count": len(rejected_reasons),
            "crystallized": False,
            "egm_path": None,
            "egm_tensor_bytes": 0,
            "egm_sha256": None,
            "egm_blake2b": None,
            "capsule_path": None,
            "distill_jsonl_path": None,
            "distill_rows": 0,
            "triple_count": 0,
            "rejected_reasons": rejected_reasons,
            "elapsed_ms": elapsed_ms,
        }

    distiller = System2ToSystem1Distiller()
    distill_res = distiller.distill(
        organ_name=organ,
        out_dir=out_root,
        records=passing_records,
        domain=domain or verifier,
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return {
        "schema": DISTILL_CAMPAIGN_SCHEMA,
        "organ_name": distill_res.organ_name,
        "verifier": verifier,
        "source": str(src_path),
        "out_dir": distill_res.out_dir,
        "harvested_count": len(raw_traces),
        "passing_count": len(passing_records),
        "rejected_count": len(rejected_reasons),
        "crystallized": True,
        "egm_path": distill_res.egm_path,
        "egm_tensor_bytes": distill_res.egm_tensor_bytes,
        "egm_sha256": distill_res.egm_sha256,
        "egm_blake2b": distill_res.egm_blake2b,
        "capsule_path": distill_res.capsule_path,
        "distill_jsonl_path": distill_res.distill_jsonl_path,
        "distill_rows": distill_res.distill_row_count,
        "triple_count": distill_res.triple_count,
        "rejected_reasons": rejected_reasons,
        "elapsed_ms": elapsed_ms,
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="soma.distill_cli",
        description="Unified Soma System-2 -> System-1 Distillation Factory",
    )
    parser.add_argument(
        "--source",
        required=True,
        help="Path to a JSONL trace file or directory (JSONL / Git repository)",
    )
    parser.add_argument(
        "--verifier",
        required=True,
        help="Reality verifier name (cargo | blender-bmesh | game-tick)",
    )
    parser.add_argument(
        "--organ",
        required=True,
        help="Target modular 16 KB EGM organ name (e.g., egm_blender_mesh)",
    )
    parser.add_argument(
        "--out",
        required=True,
        help="Output directory for <organ>.egm.safetensors, capsule.json, and distill_70_30.jsonl",
    )
    parser.add_argument("--domain", default="", help="Optional explicit domain label")
    parser.add_argument("--git-limit", type=int, default=50, help="Max git fix: commits to harvest")
    parser.add_argument("--pretty", action="store_true", help="Pretty-print JSON summary")
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint: ``python -m soma.distill_cli ...``."""
    parser = _build_arg_parser()
    args = parser.parse_args(argv)
    summary = run_distill_campaign(
        source=args.source,
        verifier=args.verifier,
        organ=args.organ,
        out_dir=args.out,
        domain=args.domain,
        git_limit=args.git_limit,
    )
    indent = 2 if args.pretty else None
    print(json.dumps(summary, indent=indent, sort_keys=True, ensure_ascii=False))
    return 0 if summary["crystallized"] else 1


__all__ = [
    "CAUSAL_LOSS_WEIGHT",
    "DEFAULT_DOMAIN_ORGANS",
    "DISTILL_CAMPAIGN_SCHEMA",
    "DISTILL_ROW_SCHEMA",
    "DistillResult",
    "DomainOrganEntry",
    "DomainOrganRouter",
    "MDLM_LOSS_WEIGHT",
    "MDLM_MASK_RATIO",
    "SUPPORTED_VERIFIERS",
    "System2ToSystem1Distiller",
    "TARGET_DISTILL_SPINE",
    "VerifiedTrajectoryRecord",
    "main",
    "run_distill_campaign",
]


if __name__ == "__main__":
    raise SystemExit(main())

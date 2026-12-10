# SPDX-License-Identifier: GPL-3.0-or-later
"""Megawave XX-3: Teacher -> Student ``soma sleep`` Absorption Pipeline.

Uses frontier models (for example ``kimi-k3.1-local`` or Anthropic Claude) as
**Teachers, not crutches**. Every escalated fix is:

1. Requested from ``teacher_fn`` **once** (no recursive teacher loops).
2. Gated through ``reality_verifier_fn`` (fail-closed: unverified output is
   rejected with zero artifacts written).
3. Distilled into:
   - an exact ``16384``-byte (``4096 x float32``) ``egm_16kb.safetensors``
     holographic VSA superposition vector of extracted invariant/pattern triples,
   - a spine-agnostic ``capsule.json`` (``soma.capsule/0.1``) carrying the
     verified ``(prompt, student_failed_attempt, teacher_fix, verifier_log)``
     proof, and
   - a ``70% Causal / 30% MDLM`` distillation sample appended atomically to
     ``<out_dir>/teacher_absorptions.jsonl`` for overnight ``soma sleep``
     absorption into ``Soma-Spine-9B``.
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
from safetensors.numpy import load_file  # noqa: F401 - re-exported / parity check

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
from .util import append_jsonl, atomic_write, now, read_jsonl

logger = logging.getLogger(__name__)

TEACHER_ABSORPTION_SCHEMA = "soma.teacher_absorption/0.1"
ABSORPTIONS_FILENAME = "teacher_absorptions.jsonl"
TARGET_DISTILL_SPINE = "Soma-Spine-9B"
CAUSAL_LOSS_WEIGHT = 0.70
MDLM_LOSS_WEIGHT = 0.30
MDLM_MASK_RATIO = 0.35

_RE_PY_DEF_SIG = re.compile(r"(?m)^\s*(?:async\s+)?def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(")
_RE_RUST_FN_SIG = re.compile(
    r"(?m)^\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?fn\s+([A-Za-z_][A-Za-z0-9_]*)\s*[<(]"
)
_RE_ASSERT_STMT = re.compile(
    r"(?m)^\s*(?:assert|debug_assert!|assert!|static_assert)\s*\(?\s*(.+?)\s*\)?\s*;?\s*$"
)


def _normalize_text(text: str) -> str:
    return " ".join(str(text).split())


def compute_prompt_digest(prompt: str) -> str:
    """Return deterministic SHA-256 hex digest for normalized ``prompt`` text."""
    norm = _normalize_text(prompt)
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def compute_task_signature(prompt: str, domain: str = "") -> str:
    """Return deterministic SHA-256 signature for ``(domain, prompt)`` deduplication."""
    norm_prompt = _normalize_text(prompt)
    norm_domain = str(domain).strip().lower()
    payload = f"{norm_domain}::{norm_prompt}" if norm_domain else norm_prompt
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )


def _extract_invariant_facts(
    prompt: str,
    teacher_fix: str,
    *,
    domain: str,
    task_id: str,
) -> list[ExtractedFact]:
    """Extract deduplicated invariant/pattern triples from ``(prompt, teacher_fix)``."""
    facts: list[ExtractedFact] = []
    seen_triples: set[tuple[str, str, str]] = set()

    def _add(fact: ExtractedFact) -> None:
        triple = fact.to_triple()
        if not all(str(part).strip() for part in triple):
            return
        if triple in seen_triples:
            return
        seen_triples.add(triple)
        fact.verified = True
        facts.append(fact)

    for source_text in (prompt, teacher_fix):
        for fact in _extract_facts_from_text(source_text):
            _add(fact)

    domain_tag = _slugify(domain or "general", fallback="general")

    for match in _RE_PY_DEF_SIG.finditer(teacher_fix):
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

    for match in _RE_RUST_FN_SIG.finditer(teacher_fix):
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

    for match in _RE_ASSERT_STMT.finditer(teacher_fix):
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
        anchor_obj = _slugify(task_id, fallback=compute_prompt_digest(prompt)[:12])
        _add(
            ExtractedFact(
                kind="teacher_pattern",
                subject=domain_tag,
                relation="absorbs_verified_fix",
                obj=anchor_obj,
                raw=f"{domain_tag} absorbs_verified_fix {anchor_obj}",
                verified=True,
            )
        )

    return facts


@dataclass(frozen=True)
class EscalationRequest:
    """Escalation payload sent once from a Student Spine to a Teacher model."""

    task_id: str
    prompt: str
    student_failed_attempt: str
    failure_log: str
    domain: str
    student_spine_id: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "prompt": self.prompt,
            "student_failed_attempt": self.student_failed_attempt,
            "failure_log": self.failure_log,
            "domain": self.domain,
            "student_spine_id": self.student_spine_id,
        }


@dataclass
class AbsorptionRecord:
    """Outcome record (``soma.teacher_absorption/0.1``) of one teacher escalation."""

    task_id: str
    teacher_id: str
    verified_by_reality: bool
    verifier_log: str
    egm_16kb_path: str | None
    capsule_path: str | None
    distill_sample: dict[str, Any]
    digest: str
    schema: str = TEACHER_ABSORPTION_SCHEMA

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "task_id": self.task_id,
            "teacher_id": self.teacher_id,
            "verified_by_reality": self.verified_by_reality,
            "verifier_log": self.verifier_log,
            "egm_16kb_path": self.egm_16kb_path,
            "capsule_path": self.capsule_path,
            "distill_sample": dict(self.distill_sample),
            "digest": self.digest,
        }


def check_pattern_absorbed(out_dir: Path | str, task_signature: str) -> bool:
    """Return ``True`` if ``task_signature`` is already crystallized in ``teacher_absorptions.jsonl``.

    Matches either a precomputed ``compute_task_signature`` / ``compute_prompt_digest``
    hex digest, a raw prompt string, a ``task_id``, or a record ``digest``, and only
    considers entries with ``verified_by_reality is True``.
    """
    sig = str(task_signature).strip()
    if not sig:
        return False

    absorptions_path = Path(out_dir) / ABSORPTIONS_FILENAME
    if not absorptions_path.is_file():
        return False

    sig_prompt_digest = compute_prompt_digest(sig)
    for entry in read_jsonl(absorptions_path):
        if entry.get("verified_by_reality") is not True:
            continue
        if sig in {
            entry.get("task_signature"),
            entry.get("prompt_digest"),
            entry.get("task_id"),
            entry.get("digest"),
        }:
            return True
        if sig_prompt_digest == entry.get("prompt_digest"):
            return True
        if sig_prompt_digest == entry.get("task_signature"):
            return True
    return False


class TeacherAbsorptionPipeline:
    """Single-shot Teacher -> Reality Gate -> 16 KB EGM + Capsule + 70/30 MDLM refinery queue."""

    @staticmethod
    def task_signature(prompt: str, domain: str = "") -> str:
        """Compute canonical deduplication signature for ``(prompt, domain)``."""
        return compute_task_signature(prompt, domain)

    @staticmethod
    def check_pattern_absorbed(out_dir: Path | str, task_signature: str) -> bool:
        """Check whether ``task_signature`` is already crystallized in ``teacher_absorptions.jsonl``."""
        return check_pattern_absorbed(out_dir, task_signature)

    def escalate_and_absorb(
        self,
        request: EscalationRequest,
        *,
        teacher_fn: Callable[[str, str, str], str],
        reality_verifier_fn: Callable[[str], tuple[bool, str]],
        out_dir: Path | str,
        teacher_id: str = "kimi-k3.1-local",
    ) -> AbsorptionRecord:
        """Escalate once to ``teacher_fn``, enforce fail-closed reality verification, and absorb.

        On verification failure, refuses to emit ``egm_16kb.safetensors``, refuses to
        emit ``capsule.json``, and writes nothing to ``teacher_absorptions.jsonl``.
        """
        out_root = Path(out_dir)
        task_sig = compute_task_signature(request.prompt, request.domain)
        prompt_digest = compute_prompt_digest(request.prompt)

        # 1. Single-shot teacher call (no recursive teacher retries/loops).
        teacher_fix = teacher_fn(
            request.prompt,
            request.student_failed_attempt,
            request.failure_log,
        )
        if not isinstance(teacher_fix, str):
            raise TypeError(
                f"teacher_fn must return str, got {type(teacher_fix).__name__}"
            )

        # 2. Reality gate.
        verified_raw, verifier_log_raw = reality_verifier_fn(teacher_fix)
        verified = bool(verified_raw)
        verifier_log = str(verifier_log_raw)

        # 3. Fail-Closed Reality Gate: zero unverified teacher output enters Soma.
        if not verified:
            logger.warning(
                "teacher_absorb rejected unverified fix for task_id=%s teacher_id=%s log=%s",
                request.task_id,
                teacher_id,
                verifier_log,
            )
            rejection_body = {
                "schema": TEACHER_ABSORPTION_SCHEMA,
                "task_id": request.task_id,
                "task_signature": task_sig,
                "teacher_id": teacher_id,
                "verified_by_reality": False,
                "verifier_log": verifier_log,
            }
            rejection_digest = hashlib.sha256(_canonical_json_bytes(rejection_body)).hexdigest()
            return AbsorptionRecord(
                task_id=request.task_id,
                teacher_id=teacher_id,
                verified_by_reality=False,
                verifier_log=verifier_log,
                egm_16kb_path=None,
                capsule_path=None,
                distill_sample={},
                digest=rejection_digest,
            )

        # 4a. Extract invariant/pattern triples and pack into exact 16384-byte (4096 x float32) EGM.
        facts = _extract_invariant_facts(
            request.prompt,
            teacher_fix,
            domain=request.domain,
            task_id=request.task_id,
        )
        vsa_vec = encode_facts_to_vsa(facts, dim=EGM_VSA_DIM)
        if (
            vsa_vec.shape != (EGM_VSA_DIM,)
            or vsa_vec.dtype != np.float32
            or vsa_vec.nbytes != EGM_VSA_BYTES
        ):
            raise ValueError(
                f"invalid EGM tensor: shape={vsa_vec.shape}, dtype={vsa_vec.dtype}, nbytes={vsa_vec.nbytes}"
            )

        task_slug = _slugify(request.task_id, fallback=task_sig[:16])
        capsule_dir = out_root / "capsules" / task_slug
        capsule_dir.mkdir(parents=True, exist_ok=True)

        egm_path = capsule_dir / "egm_16kb.safetensors"
        _atomic_save_safetensors(
            {"egm.vsa_superposition": vsa_vec},
            egm_path,
            metadata={
                "schema": EGM_VSA_SCHEMA,
                "dim": str(EGM_VSA_DIM),
                "bytes": str(EGM_VSA_BYTES),
                "triple_count": str(len(facts)),
                "binding_mode": "circular_conv",
                "task_id": request.task_id,
                "teacher_id": teacher_id,
                "domain": request.domain,
            },
        )
        egm_digests = _file_digests(egm_path)

        # 4b. Emit spine-agnostic soma.capsule/0.1 manifest containing verified proof.
        triples = [list(f.to_triple()) for f in facts]
        handbook_rules = [f"{s} {r} {o}" for s, r, o in triples]
        verified_proof = {
            "prompt": request.prompt,
            "student_failed_attempt": request.student_failed_attempt,
            "teacher_fix": teacher_fix,
            "verifier_log": verifier_log,
            "verified_by_reality": True,
        }
        canonical_capsule_body: dict[str, Any] = {
            "schema": CAPSULE_SCHEMA,
            "capsule_id": f"teacher-absorb-{task_slug}",
            "spine_agnostic": True,
            "source_arch": "spine-agnostic",
            "source_spine_name": teacher_id,
            "task_id": request.task_id,
            "task_signature": task_sig,
            "domain": request.domain,
            "teacher_id": teacher_id,
            "origin_student_spine_id": request.student_spine_id,
            "egm_16kb_bytes": int(vsa_vec.nbytes),
            "egm_16kb_file_bytes": int(egm_path.stat().st_size),
            "egm_16kb_sha256": egm_digests["sha256"],
            "egm_16kb_blake2b": egm_digests["blake2b"],
            "handbook_rules": handbook_rules,
            "egm_facts": [f.to_dict() for f in facts],
            "triples": triples,
            "proof": verified_proof,
            "artifacts": {
                "egm_16kb": {
                    "path": egm_path.name,
                    "tensor_key": "egm.vsa_superposition",
                    "tensor_bytes": int(vsa_vec.nbytes),
                    **egm_digests,
                }
            },
        }
        capsule_digests = _bytes_digests(_canonical_json_bytes(canonical_capsule_body))
        capsule_manifest = {
            **canonical_capsule_body,
            "content_hash": f"blake2b:{capsule_digests['blake2b']}",
            "content_hash_blake2b": capsule_digests["blake2b"],
            "content_hash_sha256": capsule_digests["sha256"],
        }
        capsule_path = capsule_dir / "capsule.json"
        atomic_write(
            capsule_path,
            json.dumps(capsule_manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        )

        # 4c. Append ready-to-train 70% Causal / 30% MDLM distillation sample to teacher_absorptions.jsonl.
        sample_body: dict[str, Any] = {
            "schema": TEACHER_ABSORPTION_SCHEMA,
            "task_id": request.task_id,
            "task_signature": task_sig,
            "prompt_digest": prompt_digest,
            "domain": request.domain,
            "teacher_id": teacher_id,
            "student_spine_id": request.student_spine_id,
            "target_spine": TARGET_DISTILL_SPINE,
            "verified_by_reality": True,
            "verifier_log": verifier_log,
            "messages": [
                {"role": "user", "content": request.prompt},
                {"role": "assistant", "content": teacher_fix},
            ],
            "prompt": request.prompt,
            "completion": teacher_fix,
            "objective": {
                "mode": "bicameral_70_30",
                "causal_weight": CAUSAL_LOSS_WEIGHT,
                "mdlm_weight": MDLM_LOSS_WEIGHT,
                "mask_ratio": MDLM_MASK_RATIO,
            },
            "causal_weight": CAUSAL_LOSS_WEIGHT,
            "mdlm_weight": MDLM_LOSS_WEIGHT,
            "triples": triples,
            "egm_16kb_path": str(egm_path),
            "egm_16kb_sha256": egm_digests["sha256"],
            "capsule_path": str(capsule_path),
            "capsule_content_hash": capsule_manifest["content_hash"],
        }
        record_digest = hashlib.sha256(_canonical_json_bytes(sample_body)).hexdigest()
        distill_sample: dict[str, Any] = {
            **sample_body,
            "recorded_at": now(),
            "digest": record_digest,
        }

        absorptions_path = out_root / ABSORPTIONS_FILENAME
        append_jsonl(absorptions_path, distill_sample)

        return AbsorptionRecord(
            task_id=request.task_id,
            teacher_id=teacher_id,
            verified_by_reality=True,
            verifier_log=verifier_log,
            egm_16kb_path=str(egm_path),
            capsule_path=str(capsule_path),
            distill_sample=distill_sample,
            digest=record_digest,
        )


__all__ = [
    "ABSORPTIONS_FILENAME",
    "AbsorptionRecord",
    "CAUSAL_LOSS_WEIGHT",
    "EscalationRequest",
    "MDLM_LOSS_WEIGHT",
    "MDLM_MASK_RATIO",
    "TARGET_DISTILL_SPINE",
    "TEACHER_ABSORPTION_SCHEMA",
    "TeacherAbsorptionPipeline",
    "check_pattern_absorbed",
    "compute_prompt_digest",
    "compute_task_signature",
]

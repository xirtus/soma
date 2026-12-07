# SPDX-License-Identifier: GPL-3.0-or-later
"""Cross-Spine Knowledge Capsule Grafting (`soma graft`).

Enables heterogeneous Soma Spines (for example an M5 Ultra ``Kimi-K3.1`` Spine
and an 8 GB RTX 3060 ``Qwen3-8B`` Spine) to exchange verified breakthroughs as
compact ``soma.capsule/0.1`` capsules without sharing base model weights:

1. **Immediate Symbolic Transfer (Zero Training):** installs
   ``capsule.handbook_rules`` and ``capsule.egm_facts`` into
   ``grafted_handbook.toml`` and ``grafted_egm.json``.
2. **Cross-Spine Latent Alignment:** translates contrastive passing/failing
   hidden activations from ``capsule.source_dim`` into the local Spine's
   dimension via :class:`PlatosKey` (when provided) or a deterministic
   orthogonal random-projection bridge.
3. **Local ``.craft`` Synthesis & Gate:** runs :class:`WeightSurgeon` and
   :class:`ReversibleWeightOverlay` on the local Spine weights, verifies
   ``grafted_score > baseline_score`` via ``eval_fn``, and either crystallizes
   a local ``.craft`` bundle pinned to ``target_spine_hash`` or performs an
   atomic sub-millisecond rollback.
"""
from __future__ import annotations

import hashlib
import json
import re
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import tomli_w

from .platos_key import PlatosKey
from .util import atomic_write, now
from .weight_surgeon import (
    ReversibleWeightOverlay,
    WeightSurgeon,
    verify_craft_bundle,
)

CAPSULE_SCHEMA = "soma.capsule/0.1"
HANDBOOK_GRAFT_SCHEMA = "soma.graft_handbook/0.1"
EGM_GRAFT_SCHEMA = "soma.graft_egm/0.1"


def _json_ready(value: Any) -> Any:
    """Recursively convert numpy/Path objects into deterministic JSON types."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _json_ready(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(v) for v in value]
    return value


def _sanitize_name(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(name)).strip("._")
    return cleaned or "capsule"


def _coerce_activation_vector(act: Any, expected_dim: int) -> np.ndarray:
    """Normalize a 1D or 2D trace activation into a 1D float32 vector."""
    arr = np.asarray(act, dtype=np.float32)
    if arr.ndim == 2:
        if arr.shape[0] == 0:
            raise ValueError("trace activation has zero rows")
        arr = np.mean(arr, axis=0, dtype=np.float32)
    if arr.ndim != 1:
        raise ValueError(f"trace activation must be 1D or 2D, got shape {arr.shape}")
    if arr.shape[0] != expected_dim:
        raise ValueError(
            f"trace activation dim {arr.shape[0]} != capsule.source_dim {expected_dim}"
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError("trace activation contains non-finite values")
    return np.ascontiguousarray(arr, dtype=np.float32)


def _deterministic_ortho_bridge(
    source_dim: int,
    target_dim: int,
    seed_tag: str,
) -> np.ndarray:
    """Build a deterministic orthonormal projection matrix ``(source_dim, target_dim)``."""
    digest = hashlib.sha256(
        f"soma.graft.ortho_bridge|{source_dim}|{target_dim}|{seed_tag}".encode("utf-8")
    ).digest()
    seed = int.from_bytes(digest[:8], "little", signed=False)
    rng = np.random.default_rng(seed)
    if source_dim >= target_dim:
        raw = rng.standard_normal((source_dim, target_dim))
        q, _ = np.linalg.qr(raw, mode="reduced")
        return np.ascontiguousarray(q, dtype=np.float32)
    raw = rng.standard_normal((target_dim, source_dim))
    q, _ = np.linalg.qr(raw, mode="reduced")
    return np.ascontiguousarray(q.T, dtype=np.float32)


@dataclass
class KnowledgeCapsule:
    """Portable cross-Spine knowledge capsule matching ``soma.capsule/0.1``."""

    capsule_id: str
    source_spine_name: str
    source_arch: str
    egm_facts: list[dict[str, Any]]
    handbook_rules: list[str]
    verified_traces: list[dict[str, Any]]
    source_dim: int
    schema: str = CAPSULE_SCHEMA

    def __post_init__(self) -> None:
        if self.schema != CAPSULE_SCHEMA:
            raise ValueError(
                f"unexpected capsule schema {self.schema!r}, expected {CAPSULE_SCHEMA!r}"
            )
        self.capsule_id = str(self.capsule_id)
        self.source_spine_name = str(self.source_spine_name)
        self.source_arch = str(self.source_arch)
        self.source_dim = int(self.source_dim)
        if self.source_dim <= 0:
            raise ValueError(f"source_dim must be positive, got {self.source_dim}")
        self.egm_facts = [_json_ready(dict(f)) for f in self.egm_facts]
        self.handbook_rules = [str(r) for r in self.handbook_rules]
        self.verified_traces = [_json_ready(dict(t)) for t in self.verified_traces]

    def _canonical_payload(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "capsule_id": self.capsule_id,
            "source_spine_name": self.source_spine_name,
            "source_arch": self.source_arch,
            "source_dim": self.source_dim,
            "egm_facts": _json_ready(self.egm_facts),
            "handbook_rules": list(self.handbook_rules),
            "verified_traces": _json_ready(self.verified_traces),
        }

    def content_hash(self) -> str:
        """Return deterministic SHA-256 hex digest of the capsule payload."""
        canonical = json.dumps(
            self._canonical_payload(),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        ).encode("utf-8")
        return hashlib.sha256(canonical).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        """Serialize the capsule including its ``content_hash``."""
        doc = self._canonical_payload()
        doc["content_hash"] = self.content_hash()
        return doc

    def save(self, path: str | Path) -> Path:
        """Persist the capsule to JSON atomically."""
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(self.to_dict(), indent=2, sort_keys=True, ensure_ascii=False)
        atomic_write(dest, payload + "\n")
        return dest

    @classmethod
    def load(cls, path: str | Path) -> KnowledgeCapsule:
        """Load and hash-verify a ``soma.capsule/0.1`` JSON file."""
        src = Path(path)
        doc = json.loads(src.read_text(encoding="utf-8"))
        schema = doc.get("schema")
        if schema != CAPSULE_SCHEMA:
            raise ValueError(
                f"unexpected capsule schema {schema!r}, expected {CAPSULE_SCHEMA!r}"
            )
        capsule = cls(
            capsule_id=doc["capsule_id"],
            source_spine_name=doc["source_spine_name"],
            source_arch=doc["source_arch"],
            egm_facts=doc.get("egm_facts", []),
            handbook_rules=doc.get("handbook_rules", []),
            verified_traces=doc.get("verified_traces", []),
            source_dim=int(doc["source_dim"]),
            schema=schema,
        )
        expected_hash = doc.get("content_hash")
        if expected_hash is not None and capsule.content_hash() != expected_hash:
            raise ValueError(
                f"capsule content_hash mismatch: {capsule.content_hash()} != {expected_hash}"
            )
        return capsule


@dataclass
class GraftResult:
    """Outcome of grafting a :class:`KnowledgeCapsule` onto a local Spine."""

    accepted: bool
    capsule_id: str
    target_spine_hash: str
    handbook_rules_installed: int
    egm_facts_installed: int
    craft_path: Path | None
    baseline_score: float
    grafted_score: float
    rollback_ms: float
    reason: str


def _install_symbolic_transfer(capsule: KnowledgeCapsule, out_dir: Path) -> tuple[int, int]:
    """Install handbook rules and EGM facts into ``out_dir`` with zero training."""
    out_dir.mkdir(parents=True, exist_ok=True)

    handbook_path = out_dir / "grafted_handbook.toml"
    if handbook_path.exists():
        hb_doc = tomllib.loads(handbook_path.read_text(encoding="utf-8"))
    else:
        hb_doc = {
            "schema": HANDBOOK_GRAFT_SCHEMA,
            "rules": [],
            "entries": [],
        }

    existing_rules = list(hb_doc.get("rules", []))
    seen_rules = set(existing_rules)
    entries = list(hb_doc.get("entries", []))
    rules_installed = 0
    for rule in capsule.handbook_rules:
        rules_installed += 1
        if rule not in seen_rules:
            existing_rules.append(rule)
            seen_rules.add(rule)
        entries.append(
            {
                "capsule_id": capsule.capsule_id,
                "source_spine": capsule.source_spine_name,
                "source_arch": capsule.source_arch,
                "installed_at": now(),
                "rule": rule,
            }
        )
    hb_doc["schema"] = HANDBOOK_GRAFT_SCHEMA
    hb_doc["updated_at"] = now()
    hb_doc["rules"] = existing_rules
    hb_doc["entries"] = entries
    atomic_write(handbook_path, tomli_w.dumps(hb_doc))

    egm_path = out_dir / "grafted_egm.json"
    if egm_path.exists():
        egm_doc = json.loads(egm_path.read_text(encoding="utf-8"))
    else:
        egm_doc = {
            "schema": EGM_GRAFT_SCHEMA,
            "facts": [],
            "capsules": [],
        }

    existing_facts = list(egm_doc.get("facts", []))
    seen_fact_keys = {
        json.dumps(f, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        for f in existing_facts
    }
    facts_installed = 0
    for fact in capsule.egm_facts:
        facts_installed += 1
        key = json.dumps(fact, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        if key not in seen_fact_keys:
            existing_facts.append(fact)
            seen_fact_keys.add(key)

    capsules_meta = list(egm_doc.get("capsules", []))
    capsules_meta.append(
        {
            "capsule_id": capsule.capsule_id,
            "content_hash": capsule.content_hash(),
            "source_spine_name": capsule.source_spine_name,
            "source_arch": capsule.source_arch,
            "installed_at": now(),
            "fact_count": facts_installed,
        }
    )
    egm_doc["schema"] = EGM_GRAFT_SCHEMA
    egm_doc["updated_at"] = now()
    egm_doc["facts"] = existing_facts
    egm_doc["capsules"] = capsules_meta
    atomic_write(
        egm_path,
        json.dumps(egm_doc, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
    )
    return rules_installed, facts_installed


def _pin_craft_manifest(
    craft_path: Path,
    *,
    capsule: KnowledgeCapsule,
    target_spine_hash: str,
) -> None:
    """Pin ``target_spine_hash`` and capsule provenance into the crystallized ``.craft``."""
    manifest_path = craft_path / "manifest.toml"
    manifest = tomllib.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["target_spine_hash"] = target_spine_hash
    manifest["capsule_id"] = capsule.capsule_id
    manifest["capsule_content_hash"] = capsule.content_hash()
    atomic_write(manifest_path, tomli_w.dumps(manifest))
    verify_craft_bundle(craft_path)


class CrossSpineGrafter:
    """Distills and gates a foreign :class:`KnowledgeCapsule` onto a local Spine."""

    def __init__(
        self,
        *,
        layer_idx: int = 0,
        rank: int = 4,
        alpha: float = 0.05,
    ) -> None:
        self.layer_idx = int(layer_idx)
        self.rank = int(rank)
        self.alpha = float(alpha)

    @staticmethod
    def _extract_contrast_pairs(capsule: KnowledgeCapsule) -> tuple[np.ndarray, np.ndarray]:
        pass_vecs: list[np.ndarray] = []
        fail_vecs: list[np.ndarray] = []
        for trace in capsule.verified_traces:
            if not bool(trace.get("verdict_passed", False)):
                continue
            if "pass_activation" not in trace or "fail_activation" not in trace:
                continue
            pass_vecs.append(
                _coerce_activation_vector(trace["pass_activation"], capsule.source_dim)
            )
            fail_vecs.append(
                _coerce_activation_vector(trace["fail_activation"], capsule.source_dim)
            )
        if not pass_vecs:
            return (
                np.empty((0, capsule.source_dim), dtype=np.float32),
                np.empty((0, capsule.source_dim), dtype=np.float32),
            )
        return np.stack(pass_vecs, axis=0), np.stack(fail_vecs, axis=0)

    @staticmethod
    def _align_latents(
        pass_arr: np.ndarray,
        fail_arr: np.ndarray,
        *,
        source_dim: int,
        target_dim: int,
        source_spine_name: str,
        target_spine_hash: str,
        platos_key: PlatosKey | None,
    ) -> tuple[np.ndarray, np.ndarray, str]:
        if platos_key is not None:
            if platos_key.source_dim != source_dim:
                raise ValueError(
                    f"PlatosKey source_dim {platos_key.source_dim} != capsule.source_dim {source_dim}"
                )
            aligned_pass = platos_key.translate(pass_arr)
            aligned_fail = platos_key.translate(fail_arr)
            return aligned_pass, aligned_fail, f"platos_key:{platos_key.method}"

        if source_dim != target_dim:
            bridge = _deterministic_ortho_bridge(
                source_dim,
                target_dim,
                seed_tag=f"{source_spine_name}->{target_spine_hash}",
            )
            aligned_pass = np.ascontiguousarray(pass_arr @ bridge, dtype=np.float32)
            aligned_fail = np.ascontiguousarray(fail_arr @ bridge, dtype=np.float32)
            return aligned_pass, aligned_fail, "ortho_bridge"

        return (
            np.ascontiguousarray(pass_arr, dtype=np.float32),
            np.ascontiguousarray(fail_arr, dtype=np.float32),
            "identity",
        )

    def graft_capsule(
        self,
        capsule: KnowledgeCapsule,
        *,
        target_spine_hash: str,
        target_weights: dict[str, np.ndarray],
        target_param: str,
        eval_fn: Callable[[dict[str, np.ndarray]], float],
        out_dir: Path,
        platos_key: PlatosKey | None = None,
        target_layer: int | None = None,
        rank: int | None = None,
        alpha: float | None = None,
        alpha_candidates: Sequence[float] | None = None,
        protected_activations: Any | None = None,
    ) -> GraftResult:
        """Graft a :class:`KnowledgeCapsule` onto ``target_weights`` with bounded verification."""
        out_path = Path(out_dir)
        eff_layer = self.layer_idx if target_layer is None else int(target_layer)
        eff_rank = self.rank if rank is None else int(rank)
        eff_alpha = self.alpha if alpha is None else float(alpha)

        # 1. Immediate symbolic transfer (zero training)
        rules_installed, facts_installed = _install_symbolic_transfer(capsule, out_path)

        # 2. Prepare overlay and baseline evaluation
        overlay = ReversibleWeightOverlay(target_weights)
        spine_hash_before = overlay.fingerprint()
        baseline_score = float(eval_fn(target_weights))
        out_dim, in_dim = overlay.resolve_weight_shape(eff_layer, target_param)

        pass_arr, fail_arr = self._extract_contrast_pairs(capsule)
        if pass_arr.shape[0] == 0:
            return GraftResult(
                accepted=False,
                capsule_id=capsule.capsule_id,
                target_spine_hash=target_spine_hash,
                handbook_rules_installed=rules_installed,
                egm_facts_installed=facts_installed,
                craft_path=None,
                baseline_score=baseline_score,
                grafted_score=baseline_score,
                rollback_ms=0.0,
                reason="rejected: capsule contains no verified contrastive traces",
            )

        # 3. Cross-Spine latent alignment
        target_dim = platos_key.target_dim if platos_key is not None else out_dim
        aligned_pass, aligned_fail, alignment_mode = self._align_latents(
            pass_arr,
            fail_arr,
            source_dim=capsule.source_dim,
            target_dim=target_dim,
            source_spine_name=capsule.source_spine_name,
            target_spine_hash=target_spine_hash,
            platos_key=platos_key,
        )

        # 4. Local .craft synthesis & falsifiable evaluation gate
        surgeon = WeightSurgeon(
            layer_idx=eff_layer,
            target_param=target_param,
            rank=eff_rank,
            alpha=eff_alpha,
        )
        diagnostic = surgeon.diagnose_activations(
            aligned_pass, aligned_fail, layer_idx=eff_layer
        )
        candidates = list(alpha_candidates) if alpha_candidates is not None else [eff_alpha]

        best_score = baseline_score
        best_delta = None
        last_score = baseline_score
        last_rollback_ms = 0.0

        for cand_alpha in candidates:
            delta = surgeon.synthesize_delta(
                diagnostic,
                (out_dim, in_dim),
                rank=eff_rank,
                alpha=float(cand_alpha),
                protected_activations=protected_activations,
                target_param=target_param,
                source="frontier_script",
                pass_states=aligned_pass,
                fail_states=aligned_fail,
            )
            delta.metadata.update(
                {
                    "capsule_id": capsule.capsule_id,
                    "capsule_content_hash": capsule.content_hash(),
                    "source_spine_name": capsule.source_spine_name,
                    "source_arch": capsule.source_arch,
                    "source_dim": int(capsule.source_dim),
                    "target_spine_hash": target_spine_hash,
                    "alignment_mode": alignment_mode,
                }
            )
            overlay.apply(delta)
            score = float(eval_fn(target_weights))
            last_score = score
            last_rollback_ms = overlay.rollback()
            if score > best_score:
                best_score = score
                best_delta = delta

        if best_delta is not None and best_score > baseline_score:
            overlay.apply(best_delta)
            craft_name = f"graft_{_sanitize_name(capsule.capsule_id)}"
            craft_path = overlay.crystallize_craft(best_delta, out_path, craft_name)
            _pin_craft_manifest(
                craft_path,
                capsule=capsule,
                target_spine_hash=target_spine_hash,
            )
            return GraftResult(
                accepted=True,
                capsule_id=capsule.capsule_id,
                target_spine_hash=target_spine_hash,
                handbook_rules_installed=rules_installed,
                egm_facts_installed=facts_installed,
                craft_path=craft_path,
                baseline_score=baseline_score,
                grafted_score=best_score,
                rollback_ms=0.0,
                reason=(
                    f"accepted via {alignment_mode} "
                    f"(score {baseline_score:.4f} -> {best_score:.4f})"
                ),
            )

        if overlay.is_applied:
            last_rollback_ms = overlay.rollback()
        spine_hash_after = overlay.fingerprint()
        if spine_hash_after != spine_hash_before:
            raise RuntimeError(
                f"atomic rollback fingerprint mismatch: {spine_hash_after} != {spine_hash_before}"
            )
        return GraftResult(
            accepted=False,
            capsule_id=capsule.capsule_id,
            target_spine_hash=target_spine_hash,
            handbook_rules_installed=rules_installed,
            egm_facts_installed=facts_installed,
            craft_path=None,
            baseline_score=baseline_score,
            grafted_score=last_score,
            rollback_ms=float(last_rollback_ms),
            reason=(
                f"rejected via {alignment_mode} "
                f"(grafted_score={last_score:.4f} <= baseline={baseline_score:.4f}); "
                f"atomic rollback in {last_rollback_ms:.4f}ms"
            ),
        )

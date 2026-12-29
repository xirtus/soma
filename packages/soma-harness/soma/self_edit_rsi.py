# SPDX-License-Identifier: GPL-3.0-or-later
"""Recursive Self-Improvement engine combining SELFWRITE, SEAL, and DGM.

Integrates three complementary mechanisms on top of ``WeightSurgeon`` and
``FisherSensitivityMask``:

1. **SELFWRITE** (arXiv:2611.29513 / arXiv:2611.21885):
   Diagnoses pass-vs-fail activation trajectories, synthesizes low-rank spectral
   weight updates, filters them through ``FisherSensitivityMask.gate_weight_edit``,
   and chains strictly improving edits as verifiable ``soma.craft/0.3`` overlays
   with atomic sub-millisecond rollback to the immutable Tier-0 BLAKE3 Spine.
2. **SEAL** (arXiv:2506.10943):
   Represents structured self-edit directives (``SealDirective``), generates and
   parses directive batches (``SealSelfEditPlanner``), and runs ReST-EM rejection
   sampling (``RestEmPolicyUpdater``) to emit SFT JSONL rows.
3. **DGM** (arXiv:2505.22954):
   Maintains a branching lineage archive with Appendix C.2 diversity-preserving
   parent selection (``dgm_parent_select``) and single-shot validation gate
   enforcement (``HiddenGateOracle`` / ``GateBudgetExceededError``) so candidate
   deltas cannot be overfit against the hidden gate.
"""
from __future__ import annotations

import json
import math
import random
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import blake3
import numpy as np

from .knowledge_geometry import FisherSensitivityMask
from .util import atomic_write
from .weight_surgeon import (
    ActivationDiagnostic,
    ReversibleWeightOverlay,
    SurgicalDelta,
    WeightSurgeon,
    verify_craft_bundle,
)

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)
_MIN_PROB_FLOOR = 1e-300

DEFAULT_SEAL_SYSTEM_PROMPT = (
    "You are a SEAL self-edit planner. Emit a validated JSON SealDirective "
    "specifying implications, augmentation_ops, target_layer, target_param, "
    "rank, alpha, lr, and sft_steps for a bounded reversible weight update."
)


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class GateBudgetExceededError(RuntimeError):
    """Raised when a hidden validation gate evaluation budget is exceeded.

    Enforces single-shot scoring per candidate delta fingerprint and optional
    total evaluation caps to prevent hidden-gate overfitting or leakage.
    """


# ---------------------------------------------------------------------------
# Fingerprinting helpers
# ---------------------------------------------------------------------------


def _ensure_strict_int(value: Any, name: str, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an int, got {type(value).__name__}")
    ival = int(value)
    if ival < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {ival}")
    return ival


def _ensure_strict_float(value: Any, name: str, *, minimum: float = 0.0, exclusive: bool = True) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a float, got {type(value).__name__}")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {fval!r}")
    if exclusive:
        if fval <= minimum:
            raise ValueError(f"{name} must be > {minimum}, got {fval}")
    elif fval < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {fval}")
    return fval


def _ensure_str_list(value: Any, name: str) -> list[str]:
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"{name} must be a list of strings, got {type(value).__name__}")
    out: list[str] = []
    for idx, item in enumerate(value):
        if not isinstance(item, str):
            raise ValueError(f"{name}[{idx}] must be str, got {type(item).__name__}")
        out.append(item)
    return out


def _fingerprint_hasher(context: str | None) -> Any:
    hasher = blake3.blake3()
    if context is not None:
        hasher.update(b"ctx:")
        hasher.update(str(context).encode("utf-8"))
        hasher.update(b":")
    return hasher


def fingerprint_candidate(
    candidate: SurgicalDelta | np.ndarray | Sequence[SurgicalDelta],
    *,
    context: str | None = None,
) -> str:
    """Compute a deterministic BLAKE3 fingerprint for a candidate weight edit."""
    hasher = _fingerprint_hasher(context)
    if isinstance(candidate, SurgicalDelta):
        items: Sequence[SurgicalDelta] = (candidate,)
    elif isinstance(candidate, np.ndarray):
        arr = np.ascontiguousarray(candidate, dtype=np.float32)
        hasher.update(b"ndarray")
        hasher.update(repr(tuple(arr.shape)).encode("utf-8"))
        hasher.update(memoryview(arr).cast("B"))
        return f"blake3:{hasher.hexdigest()}"
    elif isinstance(candidate, Sequence) and not isinstance(candidate, (str, bytes)):
        if len(candidate) == 0:
            raise ValueError("candidate delta sequence must be non-empty")
        items = candidate
    else:
        raise TypeError(
            f"candidate must be SurgicalDelta, ndarray, or sequence of SurgicalDelta, got {type(candidate).__name__}"
        )

    hasher.update(b"surgical_chain")
    for idx, delta in enumerate(items):
        if not isinstance(delta, SurgicalDelta):
            raise TypeError(f"candidate[{idx}] must be SurgicalDelta, got {type(delta).__name__}")
        arr = np.ascontiguousarray(delta.delta_matrix, dtype=np.float32)
        hasher.update(f"{idx}:{delta.target_layer}:{delta.target_param}:{arr.shape}".encode("utf-8"))
        hasher.update(memoryview(arr).cast("B"))
    return f"blake3:{hasher.hexdigest()}"


def _refactor_surgical_delta(
    delta_matrix: np.ndarray,
    *,
    target_layer: int,
    target_param: str,
    rank: int,
    alpha: float,
    source: str = "self_spectral",
    metadata: Mapping[str, Any] | None = None,
) -> SurgicalDelta:
    """Factor a projected 2D delta matrix into rank-bounded `(factor_a, factor_b)`."""
    mat = np.asarray(delta_matrix, dtype=np.float64)
    if mat.ndim != 2:
        raise ValueError(f"delta_matrix must be 2D, got shape {mat.shape}")
    out_dim, in_dim = mat.shape
    eff_rank = max(1, min(int(rank), out_dim, in_dim))
    u, s, vt = np.linalg.svd(mat, full_matrices=False)
    nz = int(np.sum(s > 1e-9))
    keep = min(eff_rank, nz if nz > 0 else 1, u.shape[1])
    sqrt_s = np.sqrt(s[:keep])
    factor_a = np.ascontiguousarray((u[:, :keep] * sqrt_s[None, :]).astype(np.float32))
    factor_b = np.ascontiguousarray((sqrt_s[:, None] * vt[:keep, :]).astype(np.float32))
    reconstructed = np.ascontiguousarray((factor_a @ factor_b).astype(np.float32))

    clean_meta = dict(metadata or {})
    clean_meta["rank"] = int(keep)
    clean_meta["requested_rank"] = int(rank)
    clean_meta["delta_frobenius"] = float(np.linalg.norm(reconstructed))
    return SurgicalDelta(
        target_layer=int(target_layer),
        target_param=str(target_param),
        delta_matrix=reconstructed,
        alpha=float(alpha),
        source=source,  # type: ignore[arg-type]
        metadata=clean_meta,
        factor_a=factor_a,
        factor_b=factor_b,
    )


# ---------------------------------------------------------------------------
# SEAL: Self-Edit Directives, Planner, and ReST-EM Policy Updater
# ---------------------------------------------------------------------------


@dataclass
class SealDirective:
    """Structured SEAL self-edit directive (arXiv:2506.10943)."""

    source_context: str
    implications: list[str]
    augmentation_ops: list[str]
    target_layer: int
    target_param: str
    rank: int
    alpha: float
    lr: float
    sft_steps: int

    def __post_init__(self) -> None:
        if not isinstance(self.source_context, str) or not self.source_context.strip():
            raise ValueError("source_context must be a non-empty string")
        self.implications = _ensure_str_list(self.implications, "implications")
        self.augmentation_ops = _ensure_str_list(self.augmentation_ops, "augmentation_ops")
        self.target_layer = _ensure_strict_int(self.target_layer, "target_layer", minimum=0)
        if not isinstance(self.target_param, str) or not self.target_param.strip():
            raise ValueError("target_param must be a non-empty string")
        self.rank = _ensure_strict_int(self.rank, "rank", minimum=1)
        self.alpha = _ensure_strict_float(self.alpha, "alpha", minimum=0.0, exclusive=True)
        self.lr = _ensure_strict_float(self.lr, "lr", minimum=0.0, exclusive=True)
        self.sft_steps = _ensure_strict_int(self.sft_steps, "sft_steps", minimum=1)

    def to_dict(self) -> dict[str, Any]:
        """Serialize directive into a validated JSON-compatible dictionary."""
        return {
            "source_context": self.source_context,
            "implications": list(self.implications),
            "augmentation_ops": list(self.augmentation_ops),
            "target_layer": int(self.target_layer),
            "target_param": self.target_param,
            "rank": int(self.rank),
            "alpha": float(self.alpha),
            "lr": float(self.lr),
            "sft_steps": int(self.sft_steps),
        }

    def to_json(self) -> str:
        """Serialize directive to canonical JSON string."""
        return json.dumps(self.to_dict(), ensure_ascii=False)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "SealDirective":
        """Validate and construct a ``SealDirective`` from a mapping."""
        if not isinstance(data, Mapping):
            raise ValueError(f"directive payload must be a mapping, got {type(data).__name__}")
        required = (
            "source_context",
            "implications",
            "augmentation_ops",
            "target_layer",
            "target_param",
            "rank",
            "alpha",
            "lr",
            "sft_steps",
        )
        missing = [key for key in required if key not in data]
        if missing:
            raise ValueError(f"missing required SealDirective fields: {missing}")

        return cls(
            source_context=data["source_context"],
            implications=data["implications"],
            augmentation_ops=data["augmentation_ops"],
            target_layer=data["target_layer"],
            target_param=data["target_param"],
            rank=data["rank"],
            alpha=data["alpha"],
            lr=data["lr"],
            sft_steps=data["sft_steps"],
        )

    @classmethod
    def from_json(cls, raw: str | bytes | Mapping[str, Any]) -> "SealDirective":
        """Parse and validate a ``SealDirective`` from JSON text or a mapping."""
        if isinstance(raw, Mapping):
            return cls.from_dict(raw)
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8")
        if not isinstance(raw, str):
            raise ValueError(f"expected JSON str/bytes or mapping, got {type(raw).__name__}")

        text = raw.strip()
        fence = _FENCE_RE.search(text)
        if fence is not None:
            text = fence.group(1).strip()

        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid SealDirective JSON: {exc}") from exc

        if not isinstance(parsed, Mapping):
            raise ValueError(f"SealDirective JSON must decode to an object, got {type(parsed).__name__}")
        return cls.from_dict(parsed)


class SealSelfEditPlanner:
    """Generates and parses batches of validated ``SealDirective`` candidates."""

    _DEFAULT_AUG_OPS: tuple[tuple[str, ...], ...] = (
        ("restate_implications", "orthogonality_regularize"),
        ("contrastive_counterexample", "spectral_rank_prune"),
        ("derive_invariants", "fisher_nullspace_project"),
        ("trajectory_rewrite", "low_rank_spectral_steer"),
    )

    def __init__(
        self,
        *,
        default_layer: int = 14,
        default_param: str = "mlp.down_proj",
        default_rank: int = 4,
        default_alpha: float = 0.05,
        default_lr: float = 1e-4,
        default_sft_steps: int = 4,
        generator_fn: Callable[[str, int], Sequence[str | Mapping[str, Any] | SealDirective]] | None = None,
    ) -> None:
        self.default_layer = _ensure_strict_int(default_layer, "default_layer", minimum=0)
        if not isinstance(default_param, str) or not default_param.strip():
            raise ValueError("default_param must be a non-empty string")
        self.default_param = default_param
        self.default_rank = _ensure_strict_int(default_rank, "default_rank", minimum=1)
        self.default_alpha = _ensure_strict_float(default_alpha, "default_alpha", minimum=0.0, exclusive=True)
        self.default_lr = _ensure_strict_float(default_lr, "default_lr", minimum=0.0, exclusive=True)
        self.default_sft_steps = _ensure_strict_int(default_sft_steps, "default_sft_steps", minimum=1)
        self.generator_fn = generator_fn

    def parse_directive(self, raw: str | bytes | Mapping[str, Any] | SealDirective) -> SealDirective:
        """Parse a single raw JSON string, dict, or ``SealDirective``."""
        if isinstance(raw, SealDirective):
            return raw
        return SealDirective.from_json(raw)

    def parse_batch(
        self,
        raw_outputs: str | Sequence[str | bytes | Mapping[str, Any] | SealDirective],
        *,
        strict: bool = True,
    ) -> list[SealDirective]:
        """Parse a batch of JSON strings, dicts, or a JSON array into directives."""
        items: Sequence[Any]
        if isinstance(raw_outputs, str):
            text = raw_outputs.strip()
            fence = _FENCE_RE.search(text)
            if fence is not None:
                text = fence.group(1).strip()
            try:
                decoded = json.loads(text)
                if isinstance(decoded, list):
                    items = decoded
                elif isinstance(decoded, Mapping):
                    items = [decoded]
                else:
                    raise ValueError("batch JSON must be an object or array")
            except json.JSONDecodeError:
                items = [line for line in text.splitlines() if line.strip()]
        else:
            items = raw_outputs

        parsed: list[SealDirective] = []
        for idx, item in enumerate(items):
            try:
                parsed.append(self.parse_directive(item))
            except (ValueError, TypeError) as exc:
                if strict:
                    raise ValueError(f"failed to parse directive at index {idx}: {exc}") from exc
        return parsed

    def generate_batch(
        self,
        source_context: str,
        *,
        n_candidates: int = 4,
        diagnostic: ActivationDiagnostic | None = None,
        target_layer: int | None = None,
        target_param: str | None = None,
        alpha_scale: Sequence[float] = (1.0, 0.5, 1.5, 2.0),
    ) -> list[SealDirective]:
        """Generate a batch of ``SealDirective`` edits grounded in context & diagnostics."""
        if not isinstance(source_context, str) or not source_context.strip():
            raise ValueError("source_context must be a non-empty string")
        n = _ensure_strict_int(n_candidates, "n_candidates", minimum=1)

        if self.generator_fn is not None:
            raw = self.generator_fn(source_context, n)
            return self.parse_batch(raw, strict=True)[:n]

        layer = (
            self.default_layer
            if target_layer is None
            else _ensure_strict_int(target_layer, "target_layer", minimum=0)
        )
        if diagnostic is not None and target_layer is None:
            layer = int(diagnostic.layer_idx)
        param = self.default_param if target_param is None else str(target_param)

        diag_note = ""
        if diagnostic is not None:
            diag_note = (
                f"separation_cosine={diagnostic.separation_cosine:.4f}, "
                f"loop_detected={diagnostic.loop_detected}"
            )

        directives: list[SealDirective] = []
        for idx in range(n):
            scale = float(alpha_scale[idx % len(alpha_scale)])
            aug_ops = list(self._DEFAULT_AUG_OPS[idx % len(self._DEFAULT_AUG_OPS)])
            rank = max(1, self.default_rank - (idx % 2) if self.default_rank > 1 else 1)
            alpha = max(1e-6, self.default_alpha * scale)
            lr = max(1e-7, self.default_lr * (0.5 ** (idx % 3)))
            sft_steps = max(1, self.default_sft_steps + (idx % 3))

            implications = [
                f"Align layer {layer} {param} toward pass manifold for: {source_context[:96]}",
                f"Suppress failing attractor mode with rank={rank}, alpha={alpha:.4g}",
            ]
            if diag_note:
                implications.append(f"Diagnostic signature: {diag_note}")

            directives.append(
                SealDirective(
                    source_context=source_context,
                    implications=implications,
                    augmentation_ops=aug_ops,
                    target_layer=layer,
                    target_param=param,
                    rank=rank,
                    alpha=alpha,
                    lr=lr,
                    sft_steps=sft_steps,
                )
            )
        return directives


@dataclass(frozen=True)
class EvaluatedDirective:
    """A ``SealDirective`` paired with its measured validation reward."""

    directive: SealDirective
    reward: float
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RestEmBatchSummary:
    """Result of a ReST-EM rejection-sampling & SFT emission step."""

    total_evaluated: int
    accepted_count: int
    rejected_count: int
    min_reward: float
    mean_accepted_reward: float | None
    accepted: list[EvaluatedDirective]
    sft_rows: list[dict[str, Any]]
    jsonl_path: Path | None = None


class RestEmPolicyUpdater:
    """ReST-EM rejection sampler and SFT JSONL emitter over ``SealDirective`` batches."""

    def __init__(
        self,
        *,
        min_reward: float = 0.0,
        system_prompt: str = DEFAULT_SEAL_SYSTEM_PROMPT,
    ) -> None:
        self.min_reward = float(min_reward)
        self.system_prompt = str(system_prompt)

    @staticmethod
    def _coerce_evaluated(
        item: EvaluatedDirective | tuple[SealDirective, float] | Mapping[str, Any],
    ) -> EvaluatedDirective:
        if isinstance(item, EvaluatedDirective):
            return item
        if isinstance(item, tuple) and len(item) == 2:
            directive, reward = item
            if not isinstance(directive, SealDirective):
                directive = SealDirective.from_json(directive)
            return EvaluatedDirective(directive=directive, reward=float(reward))
        if isinstance(item, Mapping):
            if "directive" not in item or "reward" not in item:
                raise ValueError("evaluated mapping must include 'directive' and 'reward'")
            raw_dir = item["directive"]
            directive = (
                raw_dir if isinstance(raw_dir, SealDirective) else SealDirective.from_json(raw_dir)
            )
            meta = dict(item.get("metadata", {}))
            return EvaluatedDirective(directive=directive, reward=float(item["reward"]), metadata=meta)
        raise TypeError(f"unsupported evaluated directive entry: {type(item).__name__}")

    def filter_evaluated(
        self,
        evaluated: Sequence[EvaluatedDirective | tuple[SealDirective, float] | Mapping[str, Any]],
        *,
        min_reward: float | None = None,
        top_k: int | None = None,
    ) -> list[EvaluatedDirective]:
        """Filter evaluated directives using ReST-EM threshold ``reward >= min_reward``."""
        threshold = self.min_reward if min_reward is None else float(min_reward)
        accepted: list[EvaluatedDirective] = []
        for raw_item in evaluated:
            entry = self._coerce_evaluated(raw_item)
            if math.isfinite(entry.reward) and entry.reward >= threshold:
                accepted.append(entry)

        accepted.sort(key=lambda e: e.reward, reverse=True)
        if top_k is not None:
            k = _ensure_strict_int(top_k, "top_k", minimum=0)
            accepted = accepted[:k]
        return accepted

    def build_sft_row(
        self,
        directive: SealDirective,
        *,
        system_prompt: str | None = None,
    ) -> dict[str, Any]:
        """Format a validated ``SealDirective`` as a chat SFT row ``{"messages": [...]}``."""
        sys_msg = self.system_prompt if system_prompt is None else str(system_prompt)
        user_msg = (
            f"Source context:\n{directive.source_context}\n\n"
            f"Target parameter: layer={directive.target_layer}, param={directive.target_param}\n"
            "Synthesize a SealDirective JSON object."
        )
        return {
            "messages": [
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": user_msg},
                {"role": "assistant", "content": directive.to_json()},
            ]
        }

    def emit_sft_rows(
        self,
        evaluated: Sequence[EvaluatedDirective | tuple[SealDirective, float] | Mapping[str, Any]],
        *,
        min_reward: float | None = None,
        top_k: int | None = None,
    ) -> list[dict[str, Any]]:
        """Run ReST-EM rejection sampling and emit ``{"messages": [...]}`` SFT rows."""
        accepted = self.filter_evaluated(evaluated, min_reward=min_reward, top_k=top_k)
        return [self.build_sft_row(entry.directive) for entry in accepted]

    def write_sft_jsonl(
        self,
        evaluated: Sequence[EvaluatedDirective | tuple[SealDirective, float] | Mapping[str, Any]],
        output_path: Path | str,
        *,
        min_reward: float | None = None,
        top_k: int | None = None,
    ) -> Path:
        """Emit filtered ReST-EM SFT rows atomically to a JSONL file."""
        rows = self.emit_sft_rows(evaluated, min_reward=min_reward, top_k=top_k)
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
        atomic_write(path, payload)
        return path

    def update(
        self,
        evaluated: Sequence[EvaluatedDirective | tuple[SealDirective, float] | Mapping[str, Any]],
        *,
        min_reward: float | None = None,
        top_k: int | None = None,
        output_path: Path | str | None = None,
    ) -> RestEmBatchSummary:
        """Execute a full ReST-EM rejection-sampling and SFT export step."""
        threshold = self.min_reward if min_reward is None else float(min_reward)
        coerced = [self._coerce_evaluated(item) for item in evaluated]
        accepted = self.filter_evaluated(coerced, min_reward=threshold, top_k=top_k)
        rows = [self.build_sft_row(entry.directive) for entry in accepted]
        jsonl_path: Path | None = None
        if output_path is not None:
            jsonl_path = Path(output_path)
            jsonl_path.parent.mkdir(parents=True, exist_ok=True)
            payload = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
            atomic_write(jsonl_path, payload)
        mean_rew = (
            float(np.mean([e.reward for e in accepted])) if accepted else None
        )
        return RestEmBatchSummary(
            total_evaluated=len(coerced),
            accepted_count=len(accepted),
            rejected_count=len(coerced) - len(accepted),
            min_reward=threshold,
            mean_accepted_reward=mean_rew,
            accepted=accepted,
            sft_rows=rows,
            jsonl_path=jsonl_path,
        )


# ---------------------------------------------------------------------------
# DGM Appendix C.2: Diversity-Preserving Parent Selection
# ---------------------------------------------------------------------------


def _extract_node_field(node: Any, key: str, default: Any = None) -> Any:
    if isinstance(node, Mapping):
        return node.get(key, default)
    return getattr(node, key, default)


def _normalize_lineage_nodes(
    nodes: Sequence[Any] | Mapping[str, Any],
    *,
    score_key: str,
    children_key: str,
) -> list[tuple[str, float, float]]:
    entries: list[tuple[str, Any]]
    if isinstance(nodes, Mapping):
        entries = [(str(k), v) for k, v in nodes.items()]
    elif isinstance(nodes, Sequence) and not isinstance(nodes, (str, bytes)):
        entries = []
        for idx, node in enumerate(nodes):
            nid = _extract_node_field(node, "node_id", None)
            if nid is None:
                nid = _extract_node_field(node, "id", None)
            if nid is None:
                raise ValueError(f"lineage node at index {idx} lacks 'node_id' or 'id'")
            entries.append((str(nid), node))
    else:
        raise TypeError(f"nodes must be a sequence or mapping, got {type(nodes).__name__}")

    functional: list[tuple[str, float, float]] = []
    seen_ids: set[str] = set()
    for nid, node in entries:
        if nid in seen_ids:
            raise ValueError(f"duplicate lineage node id: {nid!r}")
        seen_ids.add(nid)

        func_flag = _extract_node_field(node, "functional", None)
        if func_flag is None:
            func_flag = _extract_node_field(node, "is_functional", True)
        if not bool(func_flag):
            continue

        raw_score = _extract_node_field(node, score_key, None)
        if raw_score is None:
            raise ValueError(f"node {nid!r} missing score field {score_key!r}")
        score = float(raw_score)
        if not math.isfinite(score):
            continue

        raw_children = _extract_node_field(node, children_key, 0)
        children = float(raw_children)
        if not math.isfinite(children) or children < 0.0:
            raise ValueError(f"node {nid!r} has invalid {children_key!r}={raw_children!r}")

        functional.append((nid, score, children))

    if not functional:
        raise ValueError("no functional lineage nodes available for selection")
    return functional


def dgm_parent_probabilities(
    nodes: Sequence[Any] | Mapping[str, Any],
    *,
    score_key: str = "score",
    children_key: str = "children_count",
    temperature: float = 1.0,
) -> dict[str, float]:
    """Compute DGM Appendix C.2 parent selection probabilities.

    Computes ``P_i proportional to exp(score_i / tau) / (1 + children_i)`` over
    all functional lineage nodes while guaranteeing strictly non-zero
    selection probability for every functional node.
    """
    tau = _ensure_strict_float(temperature, "temperature", minimum=0.0, exclusive=True)
    functional = _normalize_lineage_nodes(
        nodes, score_key=score_key, children_key=children_key
    )

    ids = [item[0] for item in functional]
    scores = np.array([item[1] for item in functional], dtype=np.float64)
    children = np.array([item[2] for item in functional], dtype=np.float64)

    scaled = scores / tau
    scaled_shifted = scaled - np.max(scaled)
    raw_weights = np.exp(scaled_shifted) / (1.0 + children)
    # Guarantee strictly positive probability even under extreme score gaps.
    weights = np.maximum(raw_weights, _MIN_PROB_FLOOR)
    probs = weights / float(np.sum(weights))
    return {nid: float(p) for nid, p in zip(ids, probs)}


def dgm_parent_select(
    nodes: Sequence[Any] | Mapping[str, Any],
    *,
    score_key: str = "score",
    children_key: str = "children_count",
    temperature: float = 1.0,
    rng: np.random.Generator | random.Random | int | None = None,
) -> str:
    """Select a parent node via Darwin Godel Machine Appendix C.2 distribution.

    ``P_i proportional to exp(score_i / tau) / (1 + children_i)`` favors high-scoring
    under-explored branches while maintaining non-zero probability for all
    functional nodes.
    """
    dist = dgm_parent_probabilities(
        nodes,
        score_key=score_key,
        children_key=children_key,
        temperature=temperature,
    )
    ids = list(dist.keys())
    probs = np.array(list(dist.values()), dtype=np.float64)
    probs = probs / float(np.sum(probs))

    if rng is None:
        gen = np.random.default_rng()
        idx = int(gen.choice(len(ids), p=probs))
        return ids[idx]
    if isinstance(rng, (int, np.integer)):
        gen = np.random.default_rng(int(rng))
        idx = int(gen.choice(len(ids), p=probs))
        return ids[idx]
    if isinstance(rng, np.random.Generator):
        idx = int(rng.choice(len(ids), p=probs))
        return ids[idx]
    if isinstance(rng, random.Random):
        return rng.choices(ids, weights=probs.tolist(), k=1)[0]
    if hasattr(rng, "choice"):
        idx = int(rng.choice(len(ids), p=probs))  # type: ignore[call-arg]
        return ids[idx]
    raise TypeError(f"unsupported rng type: {type(rng).__name__}")


# ---------------------------------------------------------------------------
# Hidden Validation Gate Oracle (Single-Shot Enforcement)
# ---------------------------------------------------------------------------


class HiddenGateOracle:
    """Single-shot hidden validation gate oracle preventing candidate leakage.

    Each distinct candidate delta fingerprint can be scored at most once. Any
    repeat evaluation of an already-scored fingerprint (or exceeding
    ``max_evaluations``) raises :class:`GateBudgetExceededError`.
    """

    def __init__(
        self,
        eval_fn: Callable[[Any], float],
        *,
        max_evaluations: int | None = None,
        name: str = "hidden_gate",
    ) -> None:
        if not callable(eval_fn):
            raise TypeError("eval_fn must be callable")
        if max_evaluations is not None:
            max_evaluations = _ensure_strict_int(max_evaluations, "max_evaluations", minimum=1)
        self._eval_fn = eval_fn
        self.max_evaluations = max_evaluations
        self.name = str(name)
        self._consumed_fingerprints: set[str] = set()
        self._baseline_evaluated = False
        self._baseline_score: float | None = None
        self._history: list[tuple[str, float]] = []

    @property
    def evaluations_used(self) -> int:
        return len(self._consumed_fingerprints)

    @property
    def remaining_budget(self) -> int | None:
        if self.max_evaluations is None:
            return None
        return max(0, self.max_evaluations - self.evaluations_used)

    @property
    def seen_fingerprints(self) -> frozenset[str]:
        return frozenset(self._consumed_fingerprints)

    @property
    def baseline_score(self) -> float | None:
        """Score returned by :meth:`evaluate_baseline`, or ``None`` if not measured."""
        return self._baseline_score

    def has_evaluated(
        self,
        candidate_or_fingerprint: SurgicalDelta | np.ndarray | Sequence[SurgicalDelta] | str,
        *,
        context: str | None = None,
    ) -> bool:
        """Return whether a candidate fingerprint has already been scored."""
        fp = (
            candidate_or_fingerprint
            if isinstance(candidate_or_fingerprint, str)
            else fingerprint_candidate(candidate_or_fingerprint, context=context)
        )
        return fp in self._consumed_fingerprints

    def evaluate_baseline(self, target: Any) -> float:
        """Evaluate unmodified Tier-0 baseline at most once without consuming candidate slots."""
        if self._baseline_evaluated:
            raise GateBudgetExceededError(
                f"{self.name}: baseline evaluation already consumed"
            )
        self._baseline_evaluated = True
        score = float(self._eval_fn(target))
        if not math.isfinite(score):
            raise ValueError(f"{self.name}: non-finite baseline score {score!r}")
        self._baseline_score = score
        return score

    def evaluate(
        self,
        target_or_candidate: Any,
        candidate: SurgicalDelta | np.ndarray | Sequence[SurgicalDelta] | None = None,
        *,
        fingerprint: str | None = None,
        context: str | None = None,
    ) -> float:
        """Score a candidate once; raise ``GateBudgetExceededError`` on reuse or cap.

        ``fingerprint`` is validated against the canonical candidate/state hash and
        can never override it; forged or stale fingerprints are rejected.
        """
        if candidate is None:
            cand_obj = target_or_candidate
            eval_arg = target_or_candidate
        else:
            cand_obj = candidate
            eval_arg = target_or_candidate

        canonical_fp = fingerprint_candidate(cand_obj, context=context)
        if fingerprint is not None and fingerprint != canonical_fp:
            raise ValueError(
                f"{self.name}: supplied fingerprint {fingerprint!r} does not match "
                f"canonical candidate fingerprint {canonical_fp!r}"
            )
        fp = canonical_fp
        if fp in self._consumed_fingerprints:
            raise GateBudgetExceededError(
                f"{self.name}: candidate fingerprint {fp} already evaluated (single-shot enforced)"
            )
        if self.max_evaluations is not None and len(self._consumed_fingerprints) >= self.max_evaluations:
            raise GateBudgetExceededError(
                f"{self.name}: evaluation budget exhausted ({self.max_evaluations})"
            )

        self._consumed_fingerprints.add(fp)
        score = float(self._eval_fn(eval_arg))
        if not math.isfinite(score):
            raise ValueError(f"{self.name}: non-finite score {score!r} for {fp}")
        self._history.append((fp, score))
        return score


# ---------------------------------------------------------------------------
# Recursive Self-Write Engine (SELFWRITE + SEAL + DGM)
# ---------------------------------------------------------------------------


@dataclass
class LineageNode:
    """Node in the DGM lineage tree of chained Tier-2 weight edits."""

    node_id: str
    parent_id: str | None
    generation: int
    score: float
    children_count: int = 0
    functional: bool = True
    deltas: list[SurgicalDelta] = field(default_factory=list)
    craft_paths: list[Path] = field(default_factory=list)
    directive: SealDirective | None = None


@dataclass
class GenerationRecord:
    """Falsifiable audit trace for a single self-write generation."""

    generation: int
    parent_id: str
    child_id: str | None
    directive: SealDirective
    baseline_parent_score: float
    patched_score: float | None
    accepted: bool
    gate_accepted: bool
    gate_reason: str
    collateral_before: float | None
    collateral_after: float | None
    ufo_score: float | None
    delta_fingerprint: str | None
    craft_path: Path | None
    rollback_ms: float
    tier0_hash_verified: bool
    diagnostic: ActivationDiagnostic


@dataclass
class RecursiveSelfWriteResult:
    """Complete outcome of a multi-generation ``RecursiveSelfWriteEngine`` run."""

    baseline_score: float
    best_score: float
    best_node_id: str
    tier0_hash_before: str
    tier0_hash_after_rollback: str
    craft_chain: list[Path]
    lineage: dict[str, LineageNode]
    history: list[GenerationRecord]
    rest_em_summary: RestEmBatchSummary
    overlay: ReversibleWeightOverlay


def apply_craft_chain(
    overlay: ReversibleWeightOverlay,
    craft_paths: Sequence[Path | str],
) -> list[SurgicalDelta]:
    """Verify and apply an ordered chain of ``soma.craft/0.3`` bundles onto ``overlay``."""
    applied: list[SurgicalDelta] = []
    for raw_path in craft_paths:
        _, delta = verify_craft_bundle(Path(raw_path))
        overlay.apply(delta)
        applied.append(delta)
    return applied


class RecursiveSelfWriteEngine:
    """Multi-generation recursive self-writing loop over Tier-0 Spine models."""

    def __init__(
        self,
        *,
        layer_idx: int = 14,
        target_param: str = "mlp.down_proj",
        rank: int = 4,
        alpha: float = 0.05,
        lr: float = 1e-4,
        sft_steps: int = 4,
        temperature: float = 1.0,
        max_collateral: float = 0.15,
        min_ufo_score: float = 0.5,
        top_k_protected: int = 16,
        damping: float = 1e-4,
        min_reward: float = 1e-9,
        planner: SealSelfEditPlanner | None = None,
        policy_updater: RestEmPolicyUpdater | None = None,
        seed: int = 0,
        allow_unprotected: bool = False,
    ) -> None:
        self.layer_idx = _ensure_strict_int(layer_idx, "layer_idx", minimum=0)
        if not isinstance(target_param, str) or not target_param.strip():
            raise ValueError("target_param must be a non-empty string")
        self.target_param = target_param
        self.rank = _ensure_strict_int(rank, "rank", minimum=1)
        self.alpha = _ensure_strict_float(alpha, "alpha", minimum=0.0, exclusive=True)
        self.lr = _ensure_strict_float(lr, "lr", minimum=0.0, exclusive=True)
        self.sft_steps = _ensure_strict_int(sft_steps, "sft_steps", minimum=1)
        self.temperature = _ensure_strict_float(temperature, "temperature", minimum=0.0, exclusive=True)
        self.max_collateral = _ensure_strict_float(max_collateral, "max_collateral", minimum=0.0, exclusive=False)
        self.min_ufo_score = _ensure_strict_float(min_ufo_score, "min_ufo_score", minimum=0.0, exclusive=False)
        self.top_k_protected = _ensure_strict_int(top_k_protected, "top_k_protected", minimum=0)
        self.damping = _ensure_strict_float(damping, "damping", minimum=0.0, exclusive=True)
        self.min_reward = float(min_reward)
        self.planner = planner or SealSelfEditPlanner(
            default_layer=self.layer_idx,
            default_param=self.target_param,
            default_rank=self.rank,
            default_alpha=self.alpha,
            default_lr=self.lr,
            default_sft_steps=self.sft_steps,
        )
        self.policy_updater = policy_updater or RestEmPolicyUpdater(min_reward=self.min_reward)
        self.allow_unprotected = bool(allow_unprotected)
        self._rng = np.random.default_rng(int(seed))

    def _build_mask(
        self,
        in_dim: int,
        *,
        protected_activations: Any | None,
        fisher_mask: FisherSensitivityMask | None,
    ) -> FisherSensitivityMask:
        if fisher_mask is not None:
            return fisher_mask
        if protected_activations is not None:
            arr = np.asarray(protected_activations, dtype=np.float64)
            if arr.size == 0:
                raise ValueError("protected_activations must be non-empty")
            if not np.all(np.isfinite(arr)):
                raise ValueError("protected_activations must contain only finite values")
            if arr.ndim == 1:
                arr = arr[np.newaxis, :]
            return FisherSensitivityMask.from_activations(
                arr,
                top_k_protected=self.top_k_protected,
                damping=self.damping,
            )
        if not self.allow_unprotected:
            raise ValueError(
                "protected_activations or fisher_mask is required to protect the collateral "
                "subspace; pass allow_unprotected=True to opt out explicitly"
            )
        # Explicit opt-out: zero protected subspace, still enforces UFO compressibility gate.
        return FisherSensitivityMask.from_activations(
            np.zeros((1, in_dim), dtype=np.float64),
            top_k_protected=0,
            damping=self.damping,
        )

    @staticmethod
    def _restore_tier0_and_verify(
        overlay: ReversibleWeightOverlay,
        expected_tier0_hash: str,
    ) -> tuple[float, bool]:
        rollback_ms = overlay.rollback() if overlay.is_applied else 0.0
        live_hash = overlay.fingerprint()
        disk_hash = overlay.tier0_fingerprint()
        verified = (live_hash == expected_tier0_hash) and (disk_hash == expected_tier0_hash)
        if not verified:
            raise RuntimeError(
                f"Tier-0 BLAKE3 hash mismatch after rollback: live={live_hash}, "
                f"disk={disk_hash}, expected={expected_tier0_hash}"
            )
        return float(rollback_ms), True

    def run(
        self,
        target: Any,
        oracle: HiddenGateOracle,
        *,
        generations: int = 4,
        pass_states: Any | None = None,
        fail_states: Any | None = None,
        activation_fn: Callable[[Any], tuple[Any, Any]] | None = None,
        protected_activations: Any | None = None,
        fisher_mask: FisherSensitivityMask | None = None,
        craft_out_dir: Path | str | None = None,
        sft_out_path: Path | str | None = None,
        spine_path: Path | str | None = None,
        baseline_score: float | None = None,
        source_context: str = "recursive_self_write",
        directives_per_gen: int = 3,
        apply_best_on_exit: bool = True,
    ) -> RecursiveSelfWriteResult:
        """Execute ``generations`` iterations of DGM + SEAL + SELFWRITE editing."""
        n_gens = _ensure_strict_int(generations, "generations", minimum=1)
        if activation_fn is None and (pass_states is None or fail_states is None):
            raise ValueError("must provide activation_fn or both pass_states and fail_states")

        overlay = ReversibleWeightOverlay(target, spine_path=spine_path)
        tier0_hash_before = overlay.tier0_fingerprint()

        if oracle.baseline_score is None:
            recorded_baseline = float(oracle.evaluate_baseline(target))
        else:
            recorded_baseline = float(oracle.baseline_score)
        if not math.isfinite(recorded_baseline):
            raise ValueError("hidden gate baseline score must be finite")
        if baseline_score is None:
            root_score = recorded_baseline
        else:
            supplied_baseline = float(baseline_score)
            if not math.isfinite(supplied_baseline):
                raise ValueError(f"baseline_score must be finite, got {baseline_score!r}")
            if not math.isclose(supplied_baseline, recorded_baseline, rel_tol=1e-9, abs_tol=1e-9):
                raise ValueError(
                    f"baseline_score {supplied_baseline!r} does not match the hidden gate "
                    f"baseline {recorded_baseline!r}; call oracle.evaluate_baseline(target) instead"
                )
            root_score = recorded_baseline

        root_id = "gen0_root"
        lineage: dict[str, LineageNode] = {
            root_id: LineageNode(
                node_id=root_id,
                parent_id=None,
                generation=0,
                score=root_score,
                children_count=0,
                functional=True,
                deltas=[],
                craft_paths=[],
                directive=None,
            )
        }
        best_node_id = root_id
        best_score = root_score
        history: list[GenerationRecord] = []
        evaluated_directives: list[EvaluatedDirective] = []
        craft_root = Path(craft_out_dir) if craft_out_dir is not None else None

        for gen in range(1, n_gens + 1):
            # 1. Select parent lineage node via DGM Appendix C.2
            parent_id = dgm_parent_select(
                lineage,
                score_key="score",
                children_key="children_count",
                temperature=self.temperature,
                rng=self._rng,
            )
            parent_node = lineage[parent_id]

            # Restore clean Tier-0 before re-mounting parent's chained overlays
            self._restore_tier0_and_verify(overlay, tier0_hash_before)
            for prev_delta in parent_node.deltas:
                overlay.apply(prev_delta)

            # 2. Diagnose pass vs. fail activations
            if activation_fn is not None:
                cur_pass, cur_fail = activation_fn(target)
            else:
                cur_pass, cur_fail = pass_states, fail_states

            # Propose candidate SEAL directives for this generation
            prelim_diag = WeightSurgeon.diagnose_activations(
                cur_pass, cur_fail, layer_idx=self.layer_idx
            )
            batch = self.planner.generate_batch(
                f"{source_context} (gen={gen}, parent={parent_id}, score={parent_node.score:.4f})",
                n_candidates=max(1, int(directives_per_gen)),
                diagnostic=prelim_diag,
                target_layer=self.layer_idx,
                target_param=self.target_param,
            )

            chosen_directive = batch[0]
            chosen_diag = prelim_diag
            chosen_delta: SurgicalDelta | None = None
            chosen_verdict: dict[str, Any] | None = None
            chosen_fp: str | None = None

            # 3. Synthesize low-rank spectral delta & filter via gate_weight_edit
            for cand_dir in batch:
                diag = (
                    prelim_diag
                    if cand_dir.target_layer == prelim_diag.layer_idx
                    else WeightSurgeon.diagnose_activations(
                        cur_pass, cur_fail, layer_idx=cand_dir.target_layer
                    )
                )
                weight_shape = overlay.resolve_weight_shape(
                    cand_dir.target_layer, cand_dir.target_param
                )
                raw_delta = WeightSurgeon.synthesize_delta(
                    diag,
                    weight_shape,
                    rank=cand_dir.rank,
                    alpha=cand_dir.alpha,
                    protected_activations=protected_activations,
                    target_param=cand_dir.target_param,
                    pass_states=cur_pass,
                    fail_states=cur_fail,
                )

                mask = self._build_mask(
                    weight_shape[1],
                    protected_activations=protected_activations,
                    fisher_mask=fisher_mask,
                )
                verdict = mask.gate_weight_edit(
                    raw_delta.delta_matrix,
                    max_collateral=self.max_collateral,
                    min_ufo_score=self.min_ufo_score,
                    bottleneck_rank=max(1, min(cand_dir.rank, weight_shape[0], weight_shape[1])),
                )
                if not verdict["accepted"]:
                    chosen_directive = cand_dir
                    chosen_diag = diag
                    chosen_verdict = verdict
                    continue

                projected_delta = _refactor_surgical_delta(
                    verdict["projected_delta"],
                    target_layer=cand_dir.target_layer,
                    target_param=cand_dir.target_param,
                    rank=cand_dir.rank,
                    alpha=cand_dir.alpha,
                    metadata={
                        "generation": gen,
                        "parent_node_id": parent_id,
                        "collateral_before": float(verdict["collateral_before"]),
                        "collateral_after": float(verdict["collateral_after"]),
                        "ufo_score": float(verdict["geometry"].overall_score),
                        "lr": float(cand_dir.lr),
                        "sft_steps": int(cand_dir.sft_steps),
                    },
                )
                composed_deltas = [*parent_node.deltas, projected_delta]
                fp = fingerprint_candidate(composed_deltas, context=tier0_hash_before)
                if oracle.has_evaluated(composed_deltas, context=tier0_hash_before):
                    continue

                chosen_directive = cand_dir
                chosen_diag = diag
                chosen_verdict = verdict
                chosen_delta = projected_delta
                chosen_fp = fp
                break

            if chosen_delta is None or chosen_verdict is None or not chosen_verdict["accepted"]:
                rollback_ms, tier0_ok = self._restore_tier0_and_verify(overlay, tier0_hash_before)
                reason = (
                    str(chosen_verdict["reason"])
                    if chosen_verdict is not None
                    else "duplicate_or_unacceptable_candidate"
                )
                evaluated_directives.append(
                    EvaluatedDirective(
                        directive=chosen_directive,
                        reward=-1.0,
                        metadata={"generation": gen, "gate_accepted": False},
                    )
                )
                history.append(
                    GenerationRecord(
                        generation=gen,
                        parent_id=parent_id,
                        child_id=None,
                        directive=chosen_directive,
                        baseline_parent_score=parent_node.score,
                        patched_score=None,
                        accepted=False,
                        gate_accepted=False,
                        gate_reason=reason,
                        collateral_before=(
                            float(chosen_verdict["collateral_before"])
                            if chosen_verdict is not None
                            else None
                        ),
                        collateral_after=(
                            float(chosen_verdict["collateral_after"])
                            if chosen_verdict is not None
                            else None
                        ),
                        ufo_score=(
                            float(chosen_verdict["geometry"].overall_score)
                            if chosen_verdict is not None
                            else None
                        ),
                        delta_fingerprint=chosen_fp,
                        craft_path=None,
                        rollback_ms=rollback_ms,
                        tier0_hash_verified=tier0_ok,
                        diagnostic=chosen_diag,
                    )
                )
                continue

            # 4. Evaluate once against HiddenGateOracle (full composed edit state)
            overlay.apply(chosen_delta)
            composed_deltas = [*parent_node.deltas, chosen_delta]
            patched_score = float(
                oracle.evaluate(
                    target,
                    composed_deltas,
                    fingerprint=chosen_fp,
                    context=tier0_hash_before,
                )
            )
            reward = patched_score - parent_node.score
            effective_min_reward = max(float(self.min_reward), 1e-12)
            improved = reward >= effective_min_reward

            evaluated_directives.append(
                EvaluatedDirective(
                    directive=chosen_directive,
                    reward=reward,
                    metadata={
                        "generation": gen,
                        "parent_id": parent_id,
                        "patched_score": patched_score,
                    },
                )
            )

            # 5. Merge & crystallize strictly improving edits; otherwise atomic rollback
            if improved:
                child_id = f"gen{gen}_{parent_id}_child"
                craft_path: Path | None = None
                if craft_root is not None:
                    parent_craft = (
                        str(parent_node.craft_paths[-1]) if parent_node.craft_paths else ""
                    )
                    if parent_craft:
                        chosen_delta.metadata["parent_craft"] = parent_craft
                    chosen_delta.metadata["chain_depth"] = len(parent_node.craft_paths) + 1
                    craft_path = overlay.crystallize_craft(
                        chosen_delta,
                        craft_root,
                        f"gen{gen:03d}_{child_id}",
                    )

                child_deltas = [*parent_node.deltas, chosen_delta]
                child_crafts = (
                    [*parent_node.craft_paths, craft_path]
                    if craft_path is not None
                    else list(parent_node.craft_paths)
                )
                lineage[child_id] = LineageNode(
                    node_id=child_id,
                    parent_id=parent_id,
                    generation=gen,
                    score=patched_score,
                    children_count=0,
                    functional=True,
                    deltas=child_deltas,
                    craft_paths=child_crafts,
                    directive=chosen_directive,
                )
                parent_node.children_count += 1
                if patched_score > best_score:
                    best_score = patched_score
                    best_node_id = child_id

                # Verify rollback preserves Tier-0 BLAKE3 hash equality even for accepted branches
                rollback_ms, tier0_ok = self._restore_tier0_and_verify(overlay, tier0_hash_before)
                history.append(
                    GenerationRecord(
                        generation=gen,
                        parent_id=parent_id,
                        child_id=child_id,
                        directive=chosen_directive,
                        baseline_parent_score=parent_node.score,
                        patched_score=patched_score,
                        accepted=True,
                        gate_accepted=True,
                        gate_reason=str(chosen_verdict["reason"]),
                        collateral_before=float(chosen_verdict["collateral_before"]),
                        collateral_after=float(chosen_verdict["collateral_after"]),
                        ufo_score=float(chosen_verdict["geometry"].overall_score),
                        delta_fingerprint=chosen_fp,
                        craft_path=craft_path,
                        rollback_ms=rollback_ms,
                        tier0_hash_verified=tier0_ok,
                        diagnostic=chosen_diag,
                    )
                )
            else:
                rollback_ms, tier0_ok = self._restore_tier0_and_verify(overlay, tier0_hash_before)
                history.append(
                    GenerationRecord(
                        generation=gen,
                        parent_id=parent_id,
                        child_id=None,
                        directive=chosen_directive,
                        baseline_parent_score=parent_node.score,
                        patched_score=patched_score,
                        accepted=False,
                        gate_accepted=True,
                        gate_reason="non_improving_hidden_gate_score",
                        collateral_before=float(chosen_verdict["collateral_before"]),
                        collateral_after=float(chosen_verdict["collateral_after"]),
                        ufo_score=float(chosen_verdict["geometry"].overall_score),
                        delta_fingerprint=chosen_fp,
                        craft_path=None,
                        rollback_ms=rollback_ms,
                        tier0_hash_verified=tier0_ok,
                        diagnostic=chosen_diag,
                    )
                )

        # Final clean Tier-0 verification, then mount best verified craft chain if requested
        _, _ = self._restore_tier0_and_verify(overlay, tier0_hash_before)
        tier0_hash_after_rollback = overlay.fingerprint()

        best_node = lineage[best_node_id]
        if apply_best_on_exit and best_node.deltas:
            if best_node.craft_paths and len(best_node.craft_paths) == len(best_node.deltas):
                apply_craft_chain(overlay, best_node.craft_paths)
            else:
                for delta in best_node.deltas:
                    overlay.apply(delta)

        rest_em_summary = self.policy_updater.update(
            evaluated_directives,
            min_reward=max(float(self.min_reward), 1e-12),
            output_path=sft_out_path,
        )

        return RecursiveSelfWriteResult(
            baseline_score=root_score,
            best_score=best_score,
            best_node_id=best_node_id,
            tier0_hash_before=tier0_hash_before,
            tier0_hash_after_rollback=tier0_hash_after_rollback,
            craft_chain=list(best_node.craft_paths),
            lineage=lineage,
            history=history,
            rest_em_summary=rest_em_summary,
            overlay=overlay,
        )


__all__ = [
    "GateBudgetExceededError",
    "SealDirective",
    "SealSelfEditPlanner",
    "EvaluatedDirective",
    "RestEmBatchSummary",
    "RestEmPolicyUpdater",
    "dgm_parent_probabilities",
    "dgm_parent_select",
    "fingerprint_candidate",
    "HiddenGateOracle",
    "LineageNode",
    "GenerationRecord",
    "RecursiveSelfWriteResult",
    "apply_craft_chain",
    "RecursiveSelfWriteEngine",
]

# SPDX-License-Identifier: GPL-3.0-or-later
"""Whole-Organism Tier-Routed Curriculum & Meta-Plasticity Orchestrator.

Embodies the core insight that each tier of ``.soma`` requires a distinct
training objective, optimizer, data modality, and update cadence:

- **Tier 0 (Spine):** Broad liquid reasoning, code, math, and prose corpora ->
  ``Muon+AdamW`` + ``WSD`` + ``MTP`` + ``STE 4-bit QAT``.
- **Tier 1 (World-Model Critic / RSI-JEPA):** Execution transition tuples
  ``(state_before, action, state_after, outcome)`` -> ``Joint LLM-JEPA`` +
  ``SIGReg`` + ``EMA``.
- **Tier 2A (Conditional Memory -- Engram / .organ / .handbook):** Static
  factual & reference corpora (historical texts, register maps, API specs) ->
  O(1) Engram / Holographic VSA binding (zero forgetting).
- **Tier 2B (Liquid Skill Organs -- .craft):** Specialist verifier-gated tasks
  (BlenderFORGE, Rust/SexOS repair, Bobbin shaders) -> ``CISPO`` +
  ``Dynamic Frontier`` + ``LoRA+/DoRA`` + ``WeightSurgeon``.
- **Tier 3 (Live Plasticity -- Titans FastWeightCortex):** Multi-turn surprise
  & adaptation episodes (``surprise_replay.jsonl``) -> Meta-Trained Fast-Weight
  Rule (``eta``, ``theta``, ``alpha_decay``, ``surprise_threshold``) +
  overnight One-Sided QR-SOAP consolidation.

Pure NumPy + Python standard library implementation.
"""
from __future__ import annotations

import copy
import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

TIER_IDS: tuple[str, ...] = (
    "tier0_spine",
    "tier1_jepa",
    "tier2a_engram_memory",
    "tier2b_skill_craft",
    "tier3_titans_plasticity",
)

_TOKEN_RE = re.compile(r"[a-z0-9_]+")

_PARAM_BOUNDS: dict[str, tuple[float, float]] = {
    "eta": (0.0, 0.95),
    "theta": (0.01, 1.50),
    "alpha_decay": (0.0, 0.90),
    "surprise_threshold": (0.0, 1.00),
}


@dataclass(frozen=True)
class TierSpec:
    """Training specification for one tier of the ``.soma`` organism."""

    tier_id: str
    objective: str
    optimizer: str
    data_modalities: tuple[str, ...]
    artifact_output: str
    update_cadence: str

    def __post_init__(self) -> None:
        if self.tier_id not in TIER_IDS:
            raise ValueError(f"Unknown tier_id {self.tier_id!r}; expected one of {TIER_IDS}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "tier_id": self.tier_id,
            "objective": self.objective,
            "optimizer": self.optimizer,
            "data_modalities": list(self.data_modalities),
            "artifact_output": self.artifact_output,
            "update_cadence": self.update_cadence,
        }


ORGANISM_TRAINING_MATRIX: dict[str, TierSpec] = {
    "tier0_spine": TierSpec(
        tier_id="tier0_spine",
        objective="Next-Token + Multi-Token Prediction (MTP) + STE 4-bit QAT",
        optimizer="Muon+AdamW + WSD",
        data_modalities=(
            "liquid_reasoning",
            "code",
            "math",
            "prose",
        ),
        artifact_output=".soma/spine_q4.npz",
        update_cadence="offline_pretrain_and_long_cycle_consolidation",
    ),
    "tier1_jepa": TierSpec(
        tier_id="tier1_jepa",
        objective="Joint LLM-JEPA latent execution transition prediction + SIGReg",
        optimizer="Joint LLM-JEPA + SIGReg + EMA",
        data_modalities=(
            "transition_tuple",
            "state_before",
            "action",
            "state_after",
            "outcome",
        ),
        artifact_output=".soma/critic/world_jepa.npz",
        update_cadence="episodic_rollout_and_sleep_calibration",
    ),
    "tier2a_engram_memory": TierSpec(
        tier_id="tier2a_engram_memory",
        objective="O(1) Engram / Holographic VSA binding (zero forgetting)",
        optimizer="Engram O(1) VSA Binding",
        data_modalities=(
            "fact_triple",
            "reference_doc",
            "historical_text",
            "register_map",
            "api_spec",
        ),
        artifact_output=".soma/organs_handbook.engram",
        update_cadence="incremental_append_on_ingest",
    ),
    "tier2b_skill_craft": TierSpec(
        tier_id="tier2b_skill_craft",
        objective=(
            "Verifier-gated specialist skill synthesis "
            "(BlenderFORGE, Rust/SexOS repair, Bobbin shaders)"
        ),
        optimizer="CISPO + Dynamic Frontier + LoRA+/DoRA + WeightSurgeon",
        data_modalities=(
            "verifier_spec",
            "bpy_script",
            "patch",
            "shader_task",
            "rust_repair",
        ),
        artifact_output=".soma/crafts/*.craft",
        update_cadence="verifier_gated_sleep_and_forge_cycles",
    ),
    "tier3_titans_plasticity": TierSpec(
        tier_id="tier3_titans_plasticity",
        objective=(
            "Surprise-gated fast-weight associative adaptation + "
            "One-Sided QR-SOAP consolidation"
        ),
        optimizer="Meta-Trained Fast-Weight Rule (eta, theta, alpha_decay) + One-Sided QR-SOAP",
        data_modalities=(
            "episode_turns",
            "surprise_score",
            "surprise_replay",
        ),
        artifact_output=".soma/plasticity/fast_cortex.npz + surprise_replay.jsonl",
        update_cadence="online_mid_session_plus_overnight_qr_soap",
    ),
}

_MODALITY_ALIAS_TO_TIER: dict[str, str] = {
    # Tier 1
    "transition_tuple": "tier1_jepa",
    "jepa_transition": "tier1_jepa",
    "execution_transition": "tier1_jepa",
    "state_transition": "tier1_jepa",
    # Tier 2A
    "fact_triple": "tier2a_engram_memory",
    "reference_doc": "tier2a_engram_memory",
    "historical_text": "tier2a_engram_memory",
    "register_map": "tier2a_engram_memory",
    "api_spec": "tier2a_engram_memory",
    "engram": "tier2a_engram_memory",
    "handbook": "tier2a_engram_memory",
    "organ_fact": "tier2a_engram_memory",
    # Tier 2B
    "verifier_spec": "tier2b_skill_craft",
    "bpy_script": "tier2b_skill_craft",
    "patch": "tier2b_skill_craft",
    "shader_task": "tier2b_skill_craft",
    "bobbin_shader": "tier2b_skill_craft",
    "rust_repair": "tier2b_skill_craft",
    "sexos_repair": "tier2b_skill_craft",
    "blender_forge": "tier2b_skill_craft",
    "craft_task": "tier2b_skill_craft",
    # Tier 3
    "episode_turns": "tier3_titans_plasticity",
    "surprise_score": "tier3_titans_plasticity",
    "surprise_replay": "tier3_titans_plasticity",
    "titans_episode": "tier3_titans_plasticity",
    "fast_weight_episode": "tier3_titans_plasticity",
    # Tier 0
    "liquid_reasoning": "tier0_spine",
    "reasoning": "tier0_spine",
    "prose": "tier0_spine",
    "code": "tier0_spine",
    "math": "tier0_spine",
    "pretrain": "tier0_spine",
}


def route_dataset_to_tier(record: Mapping[str, Any]) -> str:
    """Route a single dataset record to its exact ``.soma`` training tier.

    Inspection order prioritizes specialized structured schemas before broad
    Tier 0 spine corpora so multi-field records never silently degrade to
    generic pretraining:

    1. ``tier1_jepa``: ``state_before`` + ``action`` (with optional ``state_after``/``outcome``)
    2. ``tier2b_skill_craft``: ``verifier_spec``, ``bpy_script``, ``patch``, or craft verifier task
    3. ``tier2a_engram_memory``: ``fact_triple``, ``reference_doc``, ``register_map``, ``api_spec``, ``historical_text``
    4. ``tier3_titans_plasticity``: ``episode_turns`` or ``surprise_score``
    5. ``tier0_spine``: broad reasoning, code, math, and prose corpora
    """
    if not isinstance(record, Mapping):
        raise TypeError(f"record must be a mapping, got {type(record).__name__}")

    keys = set(record.keys())

    # 1. Tier 1: World-model execution transition tuples
    if "state_before" in keys and "action" in keys:
        return "tier1_jepa"
    if "transition_tuple" in keys:
        return "tier1_jepa"

    # 2. Tier 2B: Specialist verifier-gated skill synthesis (.craft)
    if keys & {"verifier_spec", "bpy_script", "patch", "shader_code", "bobbin_shader"}:
        return "tier2b_skill_craft"
    if "verifier" in keys and (keys & {"diff", "repair_target", "blender_scene", "shader"}):
        return "tier2b_skill_craft"

    # 3. Tier 2A: Conditional static memory (Engram / .organ / .handbook)
    if keys & {"fact_triple", "reference_doc", "register_map", "api_spec", "historical_text"}:
        return "tier2a_engram_memory"
    if {"subject", "predicate", "object"}.issubset(keys):
        return "tier2a_engram_memory"

    # 4. Tier 3: Live plasticity & surprise replay episodes
    if keys & {"episode_turns", "surprise_score", "support_turns", "surprise_replay"}:
        return "tier3_titans_plasticity"

    # Explicit modality or tier metadata tag when structural keys were generic
    modality = str(record.get("modality", "")).strip().lower()
    if modality in _MODALITY_ALIAS_TO_TIER:
        return _MODALITY_ALIAS_TO_TIER[modality]

    explicit_tier = str(record.get("tier_id", record.get("tier", ""))).strip()
    if explicit_tier in ORGANISM_TRAINING_MATRIX:
        return explicit_tier

    # 5. Tier 0: Broad liquid reasoning / code / math / prose fallback
    return "tier0_spine"


def _embed_text(text: str, dim: int) -> np.ndarray:
    """Deterministic signed feature-hashing embedding normalized to unit L2 norm."""
    vec = np.zeros(dim, dtype=np.float64)
    tokens = _TOKEN_RE.findall(text.lower())
    if not tokens:
        return vec
    for tok in tokens:
        digest = hashlib.blake2b(f"w:{tok}".encode("utf-8"), digest_size=8).digest()
        val = int.from_bytes(digest, "little")
        idx = val % dim
        sign = 1.0 if ((val >> 32) & 1) else -1.0
        vec[idx] += sign
        if len(tok) >= 4:
            for i in range(len(tok) - 2):
                gram = tok[i : i + 3]
                gd = hashlib.blake2b(f"g:{gram}".encode("utf-8"), digest_size=8).digest()
                gval = int.from_bytes(gd, "little")
                vec[gval % dim] += 0.35 * (1.0 if ((gval >> 32) & 1) else -1.0)
    norm = float(np.linalg.norm(vec))
    if norm > 0.0:
        vec /= norm
    return vec


def _to_unit_vector(item: Any, dim: int) -> np.ndarray:
    """Convert a string or numeric array-like item into a unit vector in R^dim."""
    if isinstance(item, str):
        return _embed_text(item, dim)
    arr = np.asarray(item, dtype=np.float64).reshape(-1)
    if arr.shape[0] != dim:
        raise ValueError(f"Expected vector of length {dim}, got {arr.shape[0]}")
    norm = float(np.linalg.norm(arr))
    if norm > 1e-12:
        return arr / norm
    return np.zeros(dim, dtype=np.float64)


@dataclass(frozen=True)
class TitansHyperparams:
    """Meta-learned hyperparameters governing Tier 3 Titans fast-weight updates."""

    eta: float = 0.15
    theta: float = 0.08
    alpha_decay: float = 0.35
    surprise_threshold: float = 0.60

    def clamped(self) -> "TitansHyperparams":
        return TitansHyperparams(
            eta=float(np.clip(self.eta, *_PARAM_BOUNDS["eta"])),
            theta=float(np.clip(self.theta, *_PARAM_BOUNDS["theta"])),
            alpha_decay=float(np.clip(self.alpha_decay, *_PARAM_BOUNDS["alpha_decay"])),
            surprise_threshold=float(
                np.clip(self.surprise_threshold, *_PARAM_BOUNDS["surprise_threshold"])
            ),
        )

    def as_array(self) -> np.ndarray:
        return np.array(
            [self.eta, self.theta, self.alpha_decay, self.surprise_threshold],
            dtype=np.float64,
        )

    @classmethod
    def from_array(cls, vec: Sequence[float] | np.ndarray) -> "TitansHyperparams":
        arr = np.asarray(vec, dtype=np.float64)
        return cls(
            eta=float(arr[0]),
            theta=float(arr[1]),
            alpha_decay=float(arr[2]),
            surprise_threshold=float(arr[3]),
        ).clamped()

    def to_dict(self) -> dict[str, float]:
        return {
            "eta": round(self.eta, 6),
            "theta": round(self.theta, 6),
            "alpha_decay": round(self.alpha_decay, 6),
            "surprise_threshold": round(self.surprise_threshold, 6),
        }


DEFAULT_TITANS_HYPERPARAMS = TitansHyperparams(
    eta=0.15,
    theta=0.08,
    alpha_decay=0.35,
    surprise_threshold=0.60,
)


def _extract_turn_pair(turn: Any, dim: int, is_support: bool) -> tuple[np.ndarray, np.ndarray, float]:
    if isinstance(turn, Mapping):
        if is_support:
            k_raw = turn.get("key", turn.get("context", turn.get("prompt")))
            v_raw = turn.get("value", turn.get("lesson", turn.get("target")))
        else:
            k_raw = turn.get("query", turn.get("key", turn.get("context", turn.get("prompt"))))
            v_raw = turn.get("target", turn.get("value", turn.get("lesson")))
        if k_raw is None or v_raw is None:
            raise ValueError(f"Turn missing key/query or value/target fields: {turn!r}")
        surprise = float(turn.get("surprise", turn.get("surprise_score", 1.0)))
        return _to_unit_vector(k_raw, dim), _to_unit_vector(v_raw, dim), surprise
    if isinstance(turn, (tuple, list)):
        if len(turn) == 2:
            return _to_unit_vector(turn[0], dim), _to_unit_vector(turn[1], dim), 1.0
        if len(turn) >= 3:
            return _to_unit_vector(turn[0], dim), _to_unit_vector(turn[1], dim), float(turn[2])
    raise TypeError(f"Unsupported turn format: {type(turn).__name__}")


def _infer_episode_dim(episodes: Sequence[Mapping[str, Any]], default_dim: int) -> int:
    for ep in episodes:
        for turn in ep.get("support_turns", ()):
            if isinstance(turn, Mapping):
                k_raw = turn.get("key", turn.get("context", turn.get("prompt")))
            elif isinstance(turn, (tuple, list)) and turn:
                k_raw = turn[0]
            else:
                k_raw = None
            if k_raw is not None and not isinstance(k_raw, str):
                return int(np.asarray(k_raw).reshape(-1).shape[0])
    return default_dim


def generate_synthetic_surprise_episodes(
    n_episodes: int = 12,
    *,
    support_turns: int = 3,
    dim: int = 16,
    distractor_turns: int = 1,
    seed: int = 7,
) -> list[dict[str, Any]]:
    """Generate deterministic multi-turn surprise episodes with held-out queries.

    Each episode contains ``support_turns`` salient surprise associations
    (``surprise`` in ``[0.42, 0.92]``), optional low-surprise distractor noise
    turns (``surprise`` in ``[0.05, 0.22]``) that collide with the true keys if
    not filtered by ``surprise_threshold``, and ``support_turns`` held-out query
    turns testing recall of the salient associations.
    """
    rng = np.random.default_rng(seed)
    episodes: list[dict[str, Any]] = []

    for ep_idx in range(n_episodes):
        # Construct well-conditioned keys via QR orthonormalization so all K
        # associations in the episode are cleanly separable in R^dim.
        raw_k = rng.normal(size=(dim, support_turns))
        q_k, _ = np.linalg.qr(raw_k)
        keys = [q_k[:, i].copy() for i in range(support_turns)]

        raw_v = rng.normal(size=(dim, support_turns))
        q_v, _ = np.linalg.qr(raw_v)
        values = [q_v[:, i].copy() for i in range(support_turns)]

        surprises = rng.uniform(0.42, 0.92, size=support_turns)

        turns: list[dict[str, Any]] = []
        for i in range(support_turns):
            turns.append(
                {
                    "key": keys[i],
                    "value": values[i],
                    "surprise": float(surprises[i]),
                }
            )
            if i < distractor_turns:
                # Corrupting low-surprise noise turn near key i
                noise_v = -values[i] + 0.25 * rng.normal(size=dim)
                noise_v /= float(np.linalg.norm(noise_v)) + 1e-12
                turns.append(
                    {
                        "key": keys[i],
                        "value": noise_v,
                        "surprise": float(rng.uniform(0.05, 0.22)),
                    }
                )

        queries: list[dict[str, Any]] = []
        for i in range(support_turns):
            # Held-out noisy query probe of the support key
            probe = keys[i] + 0.08 * rng.normal(size=dim)
            probe /= float(np.linalg.norm(probe)) + 1e-12
            queries.append({"query": probe, "target": values[i]})

        episodes.append(
            {
                "episode_id": f"surprise_ep_{ep_idx:03d}",
                "support_turns": turns,
                "query_turns": queries,
            }
        )

    return episodes


class TitansMetaPlasticityTrainer:
    """Outer-loop meta-trainer for Tier 3 Titans fast-weight plasticity rules.

    Optimizes ``(eta, theta, alpha_decay, surprise_threshold)`` across
    multi-turn surprise episodes using finite-difference gradient ascent paired
    with multi-scale evolutionary hill-climbing. Every candidate update is
    verified on query recall and performs an **atomic rollback** if recall
    regresses.
    """

    def __init__(
        self,
        dim: int = 16,
        initial_params: TitansHyperparams | None = None,
    ) -> None:
        if dim <= 0:
            raise ValueError(f"dim must be positive, got {dim}")
        self.dim = int(dim)
        self.params: TitansHyperparams = (
            initial_params.clamped()
            if initial_params is not None
            else DEFAULT_TITANS_HYPERPARAMS
        )
        self.history: list[dict[str, Any]] = []
        self.rollback_count: int = 0

    def run_episode(
        self,
        episode: Mapping[str, Any],
        params: TitansHyperparams | None = None,
        *,
        max_support_turns: int | None = None,
    ) -> dict[str, Any]:
        """Run fast-weight inner-loop adaptation on one episode and evaluate queries."""
        p = (params if params is not None else self.params).clamped()
        support = list(episode.get("support_turns", episode.get("episode_turns", ())))
        queries = list(episode.get("query_turns", ()))
        if max_support_turns is not None:
            support = support[: max(0, int(max_support_turns))]

        dim = _infer_episode_dim([episode], self.dim)
        M = np.zeros((dim, dim), dtype=np.float64)
        S = np.zeros((dim, dim), dtype=np.float64)
        max_frob = float(np.sqrt(dim) * 4.0)
        admitted_turns = 0

        for turn in support:
            k, v, s = _extract_turn_pair(turn, dim, is_support=True)
            k_norm = float(np.linalg.norm(k))
            if k_norm > 1e-12 and s >= p.surprise_threshold:
                err = M @ k - v
                grad = np.outer(err, k)
                S = p.eta * S - (p.theta * s) * grad
                admitted_turns += 1
            else:
                S = p.eta * S
            M = (1.0 - p.alpha_decay) * M + S
            frob = float(np.linalg.norm(M))
            if frob > max_frob:
                M *= max_frob / frob

        if not queries:
            return {
                "recall_score": 0.0,
                "mean_cosine": 0.0,
                "top1_accuracy": 0.0,
                "mean_mse": 1.0,
                "admitted_turns": admitted_turns,
                "M": M,
            }

        parsed_queries = [_extract_turn_pair(q, dim, is_support=False) for q in queries]
        targets = [t[1] for t in parsed_queries]

        cosines: list[float] = []
        fits: list[float] = []
        mses: list[float] = []
        top1_hits = 0

        for idx, (q, target, _) in enumerate(parsed_queries):
            pred = M @ q
            p_norm = float(np.linalg.norm(pred))
            t_norm = float(np.linalg.norm(target))
            if p_norm > 1e-12 and t_norm > 1e-12:
                cos = float(np.dot(pred, target) / (p_norm * t_norm))
            else:
                cos = 0.0
            sq_err = float(np.sum((pred - target) ** 2))
            mse = sq_err / float(dim)
            fit = 1.0 / (1.0 + sq_err)

            cosines.append(cos)
            mses.append(mse)
            fits.append(fit)

            if len(targets) >= 2 and p_norm > 1e-12:
                cand_scores = [
                    float(np.dot(pred, cand) / (p_norm * (float(np.linalg.norm(cand)) + 1e-12)))
                    for cand in targets
                ]
                if int(np.argmax(cand_scores)) == idx:
                    top1_hits += 1
            elif cos > 0.5:
                top1_hits += 1

        mean_cosine = float(np.mean(cosines))
        mean_mse = float(np.mean(mses))
        mean_fit = float(np.mean(fits))
        top1_acc = float(top1_hits) / float(len(parsed_queries))
        recall_score = (
            0.50 * top1_acc
            + 0.35 * float(np.clip(mean_cosine, 0.0, 1.0))
            + 0.15 * mean_fit
        )

        return {
            "recall_score": float(recall_score),
            "mean_cosine": mean_cosine,
            "top1_accuracy": top1_acc,
            "mean_mse": mean_mse,
            "admitted_turns": admitted_turns,
            "M": M,
        }

    def evaluate_episodes(
        self,
        episodes: Sequence[Mapping[str, Any]],
        params: TitansHyperparams | None = None,
        *,
        max_support_turns: int | None = None,
    ) -> dict[str, float]:
        """Evaluate aggregate query recall metrics over a batch of episodes."""
        if not episodes:
            raise ValueError("episodes must be non-empty")
        results = [
            self.run_episode(ep, params=params, max_support_turns=max_support_turns)
            for ep in episodes
        ]
        return {
            "recall_score": float(np.mean([r["recall_score"] for r in results])),
            "mean_cosine": float(np.mean([r["mean_cosine"] for r in results])),
            "top1_accuracy": float(np.mean([r["top1_accuracy"] for r in results])),
            "mean_mse": float(np.mean([r["mean_mse"] for r in results])),
        }

    def apply_candidate_with_rollback(
        self,
        episodes: Sequence[Mapping[str, Any]],
        candidate_params: TitansHyperparams,
    ) -> dict[str, Any]:
        """Atomically evaluate ``candidate_params`` and roll back on regression."""
        snapshot = self.params
        prev_metrics = self.evaluate_episodes(episodes, snapshot)
        clamped = candidate_params.clamped()
        cand_metrics = self.evaluate_episodes(episodes, clamped)

        if cand_metrics["recall_score"] >= prev_metrics["recall_score"]:
            self.params = clamped
            accepted = True
            rolled_back = False
            active_metrics = cand_metrics
        else:
            # Atomic rollback to pre-step snapshot
            self.params = snapshot
            self.rollback_count += 1
            accepted = False
            rolled_back = True
            active_metrics = prev_metrics

        return {
            "accepted": accepted,
            "rolled_back": rolled_back,
            "previous_params": snapshot.to_dict(),
            "candidate_params": clamped.to_dict(),
            "active_params": self.params.to_dict(),
            "previous_recall": prev_metrics["recall_score"],
            "candidate_recall": cand_metrics["recall_score"],
            "active_recall": active_metrics["recall_score"],
        }

    def meta_train(
        self,
        episodes: Sequence[Mapping[str, Any]],
        *,
        validation_episodes: Sequence[Mapping[str, Any]] | None = None,
        steps: int = 24,
        fd_eps: float = 0.03,
        meta_lr: float = 0.25,
        population_size: int = 8,
        seed: int = 42,
    ) -> dict[str, Any]:
        """Meta-optimize Titans fast-weight hyperparameters with atomic rollback."""
        if not episodes:
            raise ValueError("episodes must be non-empty")
        val_eps = list(validation_episodes) if validation_episodes is not None else list(episodes)

        rng = np.random.default_rng(seed)
        best_params = self.params.clamped()
        best_train_metrics = self.evaluate_episodes(episodes, best_params)
        best_val_metrics = self.evaluate_episodes(val_eps, best_params)
        initial_val_recall = best_val_metrics["recall_score"]

        sigma = np.array([0.12, 0.20, 0.10, 0.10], dtype=np.float64)

        for step_idx in range(steps):
            base_vec = best_params.as_array()

            # 1. Central finite-difference gradient estimate on training episodes
            grad = np.zeros(4, dtype=np.float64)
            for coord in range(4):
                delta = np.zeros(4, dtype=np.float64)
                delta[coord] = fd_eps
                p_plus = TitansHyperparams.from_array(base_vec + delta)
                p_minus = TitansHyperparams.from_array(base_vec - delta)
                f_plus = self.evaluate_episodes(episodes, p_plus)["recall_score"]
                f_minus = self.evaluate_episodes(episodes, p_minus)["recall_score"]
                grad[coord] = (f_plus - f_minus) / (2.0 * fd_eps)

            proposals: list[TitansHyperparams] = []
            grad_norm = float(np.linalg.norm(grad))
            if grad_norm > 1e-9:
                unit_grad = grad / grad_norm
                for scale in (0.5 * meta_lr, meta_lr, 2.0 * meta_lr):
                    proposals.append(TitansHyperparams.from_array(base_vec + scale * unit_grad))
                    proposals.append(TitansHyperparams.from_array(base_vec + scale * grad))

            # 2. Evolutionary hill-climbing perturbations around current best
            for _ in range(population_size):
                noise = rng.normal(0.0, sigma)
                proposals.append(TitansHyperparams.from_array(base_vec + noise))

            # Coordinate threshold probes to cross discrete gating boundaries
            for thresh_probe in (0.25, 0.30, 0.35, 0.40):
                probe_vec = base_vec.copy()
                probe_vec[3] = thresh_probe
                proposals.append(TitansHyperparams.from_array(probe_vec))

            best_cand = proposals[0]
            best_cand_train = -1.0
            for cand in proposals:
                score = self.evaluate_episodes(episodes, cand)["recall_score"]
                if score > best_cand_train:
                    best_cand_train = score
                    best_cand = cand

            # Snapshot before committing; verify on held-out validation episodes
            snapshot_params = best_params
            cand_val_metrics = self.evaluate_episodes(val_eps, best_cand)

            if cand_val_metrics["recall_score"] > best_val_metrics["recall_score"] + 1e-7:
                best_params = best_cand
                best_train_metrics = self.evaluate_episodes(episodes, best_params)
                best_val_metrics = cand_val_metrics
                status = "accepted"
            else:
                # Atomic rollback to snapshot_params
                best_params = snapshot_params
                self.rollback_count += 1
                sigma = np.maximum(sigma * 0.85, np.array([0.02, 0.03, 0.015, 0.02]))
                status = "rollback"

            self.history.append(
                {
                    "step": step_idx,
                    "status": status,
                    "train_recall": best_train_metrics["recall_score"],
                    "val_recall": best_val_metrics["recall_score"],
                    "params": best_params.to_dict(),
                }
            )

        self.params = best_params
        return {
            "initial_val_recall": initial_val_recall,
            "final_val_recall": best_val_metrics["recall_score"],
            "improvement": best_val_metrics["recall_score"] - initial_val_recall,
            "final_metrics": best_val_metrics,
            "best_params": best_params.to_dict(),
            "rollback_count": self.rollback_count,
            "steps": steps,
        }

    def compare_adaptation_speed(
        self,
        episodes: Sequence[Mapping[str, Any]],
        *,
        max_turns: int = 3,
        baseline_params: TitansHyperparams | None = None,
        trained_params: TitansHyperparams | None = None,
    ) -> dict[str, Any]:
        """Compare 1..K turn adaptation recall between baseline and meta-trained rules."""
        base = baseline_params if baseline_params is not None else DEFAULT_TITANS_HYPERPARAMS
        trained = trained_params if trained_params is not None else self.params

        curve: list[dict[str, Any]] = []
        for turn_k in range(1, max_turns + 1):
            base_eval = self.evaluate_episodes(episodes, base, max_support_turns=turn_k)
            meta_eval = self.evaluate_episodes(episodes, trained, max_support_turns=turn_k)
            curve.append(
                {
                    "turns": turn_k,
                    "baseline_recall": base_eval["recall_score"],
                    "meta_recall": meta_eval["recall_score"],
                    "delta": meta_eval["recall_score"] - base_eval["recall_score"],
                }
            )

        final_base = self.evaluate_episodes(episodes, base)
        final_meta = self.evaluate_episodes(episodes, trained)
        return {
            "max_turns": max_turns,
            "curve": curve,
            "baseline_final": final_base,
            "meta_final": final_meta,
            "meta_adapts_faster_in_k_turns": curve[-1]["meta_recall"] > curve[-1]["baseline_recall"],
        }

    @staticmethod
    def one_sided_qr_soap_consolidate(
        fast_weight_M: np.ndarray,
        slow_weight_W: np.ndarray | None = None,
        *,
        rank: int = 8,
        blend: float = 0.25,
    ) -> dict[str, Any]:
        """Overnight One-Sided QR-SOAP orthogonalized consolidation of fast weights.

        Computes a thin QR subspace basis ``Q`` of ``fast_weight_M`` (or top-``rank``
        columns) to construct an orthogonalized low-rank projection ``Q (Q^T M)``
        that bounds spectral drift when folded into slow spine weights ``W``.
        """
        M = np.asarray(fast_weight_M, dtype=np.float64)
        if M.ndim != 2 or M.shape[0] != M.shape[1]:
            raise ValueError(f"fast_weight_M must be a square 2D matrix, got shape {M.shape}")
        dim = M.shape[0]
        eff_rank = max(1, min(int(rank), dim))

        # Power-iteration warm-start for one-sided QR-SOAP eigenbasis approximation
        probe = M[:, :eff_rank]
        if float(np.linalg.norm(probe)) < 1e-12:
            q_basis = np.eye(dim, eff_rank, dtype=np.float64)
        else:
            z = M @ (M.T @ probe)
            if float(np.linalg.norm(z)) < 1e-12:
                z = probe
            q_basis, _ = np.linalg.qr(z, mode="reduced")

        projected_update = q_basis @ (q_basis.T @ M)
        alpha = float(np.clip(blend, 0.0, 1.0))

        if slow_weight_W is None:
            consolidated = alpha * projected_update
        else:
            W = np.asarray(slow_weight_W, dtype=np.float64)
            if W.shape != M.shape:
                raise ValueError(f"slow_weight_W shape {W.shape} != fast_weight_M shape {M.shape}")
            consolidated = W + alpha * projected_update

        return {
            "consolidated_weight": consolidated,
            "projected_update": projected_update,
            "q_basis": q_basis,
            "rank": eff_rank,
            "blend": alpha,
            "update_frobenius_norm": float(np.linalg.norm(projected_update)),
        }


@dataclass
class WholeOrganismTrainingPlan:
    """Structured 5-tier organism training manifest for ``fnords`` / ``soma sleep``."""

    tier_buckets: dict[str, list[dict[str, Any]]]
    total_records: int
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_records(
        cls,
        mixed_records: Sequence[Mapping[str, Any]],
        *,
        metadata: Mapping[str, Any] | None = None,
    ) -> "WholeOrganismTrainingPlan":
        buckets: dict[str, list[dict[str, Any]]] = {tier_id: [] for tier_id in TIER_IDS}
        for raw_rec in mixed_records:
            tier_id = route_dataset_to_tier(raw_rec)
            buckets[tier_id].append(copy.deepcopy(dict(raw_rec)))
        return cls(
            tier_buckets=buckets,
            total_records=len(mixed_records),
            metadata=dict(metadata) if metadata is not None else {},
        )

    def to_dict(self) -> dict[str, Any]:
        routing_summary = {
            tier_id: len(self.tier_buckets[tier_id]) for tier_id in TIER_IDS
        }
        tiers_payload: dict[str, Any] = {}
        fnords_targets: list[dict[str, Any]] = []

        for tier_id in TIER_IDS:
            spec = ORGANISM_TRAINING_MATRIX[tier_id]
            records = self.tier_buckets[tier_id]
            count = len(records)
            fraction = (float(count) / float(self.total_records)) if self.total_records > 0 else 0.0

            recipe = {
                "tier_id": spec.tier_id,
                "optimizer": spec.optimizer,
                "objective": spec.objective,
                "artifact_output": spec.artifact_output,
                "update_cadence": spec.update_cadence,
                "active": count > 0,
            }
            tier_entry = {
                **spec.to_dict(),
                "record_count": count,
                "fraction": round(fraction, 6),
                "recommended_recipe": recipe,
                "records": records,
            }
            tiers_payload[tier_id] = tier_entry
            if count > 0:
                fnords_targets.append(
                    {
                        "tier_id": tier_id,
                        "record_count": count,
                        "optimizer": spec.optimizer,
                        "objective": spec.objective,
                        "artifact_output": spec.artifact_output,
                        "update_cadence": spec.update_cadence,
                    }
                )

        routed_total = sum(routing_summary.values())
        return {
            "schema_version": "soma.organism_training_plan.v1",
            "total_records": self.total_records,
            "routed_records": routed_total,
            "non_overlapping": routed_total == self.total_records,
            "tier_order": list(TIER_IDS),
            "routing_summary": routing_summary,
            "tiers": tiers_payload,
            "fnords_targets": fnords_targets,
            "metadata": dict(self.metadata),
        }

    def to_json(self, *, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)


def build_organism_training_plan(
    mixed_records: Sequence[Mapping[str, Any]],
    *,
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Partition mixed records across all 5 ``.soma`` tiers and emit a JSON manifest."""
    plan = WholeOrganismTrainingPlan.from_records(mixed_records, metadata=metadata)
    return plan.to_dict()


__all__ = [
    "DEFAULT_TITANS_HYPERPARAMS",
    "ORGANISM_TRAINING_MATRIX",
    "TIER_IDS",
    "TierSpec",
    "TitansHyperparams",
    "TitansMetaPlasticityTrainer",
    "WholeOrganismTrainingPlan",
    "build_organism_training_plan",
    "generate_synthetic_surprise_episodes",
    "route_dataset_to_tier",
]

# SPDX-License-Identifier: GPL-3.0-or-later
"""Decoupled RSI Plugin Registry & GDPevo-style Train/Val Evolution Evaluator.

Combines PenguinHarness-style decoupled algorithm/benchmark plugin interfaces
with GDPevo's strict train/validation enterprise self-evolution methodology:

1. **Decoupled Plugin Protocols**:
   - :class:`RsiAlgorithmPlugin`: ``name``, ``family``, and
     ``evolve(agent_state, train_tasks, budget) -> dict``.
   - :class:`RsiBenchmarkPlugin`: ``name``, ``scenarios``, ``train_split()``,
     ``val_split()``, and ``evaluate(agent_state, tasks) -> dict[str, float]``.
2. **Plugin Registry** (:class:`RsiPluginRegistry`):
   - Registers arbitrary algorithm and benchmark plugins and pre-registers
     lightweight adapters for Soma's built-in RSI engines:
     ``"weight_surgeon"``, ``"selfwrite_dgm"``, ``"tt_rsi"``, ``"openrsi_dual"``,
     plus the ``"gdpevo_mini"`` 6-scenario enterprise benchmark.
3. **Leakage-Guarded Arena & Scorecard** (:func:`run_evolution_arena`):
   - Enforces strict task-ID disjointness between ``train_split()`` and
     ``val_split()``, evolves strictly on ``train_split()``, evaluates before
     and after on held-out ``val_split()``, ranks by ``val_gain``, tracks
     ``overfit_gap = max(0.0, train_gain - val_gain)``, and exports both JSON
     leaderboards and ``soma.eval_report/0.1`` documents.
"""
from __future__ import annotations

import copy
import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal, Protocol, Sequence, runtime_checkable

import blake3
import numpy as np

from .knowledge_geometry import FisherSensitivityMask
from .self_edit_rsi import (
    HiddenGateOracle,
    RecursiveSelfWriteEngine,
)
from .test_time_rsi import (
    OPEN_RSI_OPERATORS,
    CandidateRecord,
    InContextRefiner,
    InWeightSelfDistiller,
    OpenRsiDualLoop,
    OpenRsiOperator,
    TestTimeRsiLoop,
)
from .util import atomic_write, now
from .weight_surgeon import ReversibleWeightOverlay, WeightSurgeon

RsiFamily = Literal[
    "weight_rsi",
    "test_time_rsi",
    "harness_rsi",
    "sleep_consolidation",
]

VALID_RSI_FAMILIES: tuple[RsiFamily, ...] = (
    "weight_rsi",
    "test_time_rsi",
    "harness_rsi",
    "sleep_consolidation",
)

GDPEVO_SCENARIOS: tuple[str, ...] = (
    "systems_debugging",
    "compiler_repair",
    "blender_3d_ops",
    "sql_analytics",
    "api_migration",
    "security_audit",
)

DEFAULT_STATE_DIM = 16


# ---------------------------------------------------------------------------
# Protocols
# ---------------------------------------------------------------------------


@runtime_checkable
class RsiAlgorithmPlugin(Protocol):
    """Decoupled RSI algorithm plugin interface."""

    name: str
    family: str

    def evolve(
        self,
        agent_state: dict[str, Any],
        train_tasks: list[dict[str, Any]],
        budget: int,
    ) -> dict[str, Any]:
        """Evolve ``agent_state`` using only ``train_tasks`` within ``budget``."""
        ...


@runtime_checkable
class RsiBenchmarkPlugin(Protocol):
    """Decoupled train/validation benchmark plugin interface."""

    name: str
    scenarios: list[str]

    def train_split(self) -> list[dict[str, Any]]:
        """Return training tasks used exclusively for evolution."""
        ...

    def val_split(self) -> list[dict[str, Any]]:
        """Return held-out validation tasks disjoint from ``train_split()``."""
        ...

    def evaluate(
        self,
        agent_state: dict[str, Any],
        tasks: list[dict[str, Any]],
    ) -> dict[str, float]:
        """Evaluate ``agent_state`` on ``tasks`` and return flat float metrics."""
        ...


# ---------------------------------------------------------------------------
# Shared lightweight agent_state & task helpers
# ---------------------------------------------------------------------------


def default_agent_state(dim: int = DEFAULT_STATE_DIM, seed: int = 0) -> dict[str, Any]:
    """Create a fresh, unaligned baseline ``agent_state`` for decoupled RSI."""
    if dim < 4:
        raise ValueError(f"dim must be >= 4, got {dim}")
    rng = np.random.default_rng(seed)
    weights = np.eye(dim, dtype=np.float32) * 0.45
    # Introduce systemic loop/attractor interference from coord 1 onto coord 0
    weights[0, 1] = -0.55
    weights[1, 1] = 1.45
    # Mild bounded noise on off-diagonal policy entries
    weights += rng.normal(0.0, 0.03, size=(dim, dim)).astype(np.float32)
    return {
        "dim": int(dim),
        "weights": weights,
        "scenario_skills": {},
        "operator_weights": {op: 0.25 for op in OPEN_RSI_OPERATORS},
        "residual_scale": 0.0,
        "task_memory": {},
        "history": [],
    }


def _ensure_state_weights(agent_state: dict[str, Any], dim: int = DEFAULT_STATE_DIM) -> np.ndarray:
    """Return a contiguous float32 weight matrix from ``agent_state``."""
    raw = agent_state.get("weights")
    if raw is None:
        w = default_agent_state(dim=dim)["weights"]
        agent_state["weights"] = w
        agent_state["dim"] = dim
        return w
    arr = np.asarray(raw, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise ValueError(f"agent_state['weights'] must be square 2D, got shape {arr.shape}")
    out = np.ascontiguousarray(arr, dtype=np.float32)
    agent_state["weights"] = out
    agent_state["dim"] = int(out.shape[0])
    return out


def _deterministic_vec(seed_text: str, dim: int) -> np.ndarray:
    """Derive a deterministic unit vector from a string key via BLAKE3."""
    digest = blake3.blake3(seed_text.encode("utf-8")).digest()
    seed_int = int.from_bytes(digest[:8], "little")
    rng = np.random.default_rng(seed_int)
    vec = rng.normal(0.0, 1.0, size=dim).astype(np.float32)
    norm = float(np.linalg.norm(vec))
    return vec / max(norm, 1e-8)


def _fit_vector(raw: Any, dim: int) -> np.ndarray:
    """Convert an arbitrary numeric sequence into a length-``dim`` float32 vector."""
    arr = np.asarray(raw, dtype=np.float32).reshape(-1)
    if arr.size == dim:
        return arr
    out = np.zeros(dim, dtype=np.float32)
    count = min(dim, arr.size)
    out[:count] = arr[:count]
    return out


def _extract_task_pair(task: dict[str, Any], dim: int) -> tuple[np.ndarray, np.ndarray, str]:
    """Extract ``(features, target_vector, scenario)`` from any task dict."""
    task_id = str(task.get("task_id", "unknown"))
    scenario = str(task.get("scenario", "general"))
    if "features" in task:
        x = _fit_vector(task["features"], dim)
    else:
        x = _deterministic_vec(f"feat:{scenario}:{task_id}", dim)

    if "target_vector" in task:
        y = _fit_vector(task["target_vector"], dim)
    elif "target_signal" in task:
        y = _fit_vector(task["target_signal"], dim)
    else:
        # Scenario-coherent synthetic target when a custom benchmark omits vectors
        base = _deterministic_vec(f"scenario_target:{scenario}", dim)
        y = (0.75 * x + 0.55 * base).astype(np.float32)
        y[0] = abs(float(y[0])) + 1.25
        y[1] = min(float(y[1]), 0.1)
    return x, y, scenario


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 1e-8 or nb <= 1e-8:
        return 0.0
    val = float(np.dot(a, b) / (na * nb))
    return max(-1.0, min(1.0, val))


class _SyntheticLinearLayer:
    """Minimal linear projection compatible with ``ReversibleWeightOverlay``."""

    def __init__(self, weight: np.ndarray) -> None:
        self.weight = np.ascontiguousarray(weight, dtype=np.float32)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return x @ self.weight.T


class _LightweightPolicyModel:
    """Single-layer synthetic spine model for ``WeightSurgeon`` & ``RecursiveSelfWriteEngine``."""

    def __init__(self, weights: np.ndarray) -> None:
        self.layers = [
            SimpleNamespace(mlp=SimpleNamespace(down_proj=_SyntheticLinearLayer(weights)))
        ]

    def forward(self, x: np.ndarray) -> np.ndarray:
        return self.layers[0].mlp.down_proj(x)

    def current_weights(self) -> np.ndarray:
        return np.ascontiguousarray(self.layers[0].mlp.down_proj.weight, dtype=np.float32)


def _score_weights_on_pairs(
    weights: np.ndarray,
    pairs: Sequence[tuple[np.ndarray, np.ndarray, str]],
) -> float:
    """Compute bounded [0, 1] cosine-alignment score across ``(x, y_target)`` pairs."""
    if not pairs:
        return 0.0
    scores: list[float] = []
    for x, y_star, _ in pairs:
        y_pred = x @ weights.T
        sim = _cosine(y_pred, y_star)
        # Map cosine [-1, 1] -> [0, 1]
        scores.append(0.5 * (sim + 1.0))
    return float(np.mean(scores))


# ---------------------------------------------------------------------------
# Built-in RSI Algorithm Plugins (lightweight wrappers around Soma modules)
# ---------------------------------------------------------------------------


class WeightSurgeonPlugin:
    """Adapter wrapping :class:`soma.weight_surgeon.WeightSurgeon`."""

    name: str = "weight_surgeon"
    family: RsiFamily = "weight_rsi"

    def __init__(self, *, rank: int = 4, alpha: float = 0.65) -> None:
        self.rank = int(rank)
        self.alpha = float(alpha)

    def evolve(
        self,
        agent_state: dict[str, Any],
        train_tasks: list[dict[str, Any]],
        budget: int,
    ) -> dict[str, Any]:
        if budget < 1:
            raise ValueError(f"budget must be >= 1, got {budget}")
        state = copy.deepcopy(agent_state)
        weights = _ensure_state_weights(state)
        dim = int(weights.shape[0])
        if not train_tasks:
            return state

        pairs = [_extract_task_pair(t, dim) for t in train_tasks]
        pass_states = np.stack([y for _, y, _ in pairs], axis=0).astype(np.float32)
        fail_inputs = np.stack([x for x, _, _ in pairs], axis=0).astype(np.float32)
        model = _LightweightPolicyModel(weights)
        fail_states = model.forward(fail_inputs).astype(np.float32)

        # Protect high-index stability coordinates while repairing dominant divergence
        protected = np.zeros((max(1, dim // 4), dim), dtype=np.float32)
        for i in range(protected.shape[0]):
            coord = dim - 1 - i
            if coord >= 4:
                protected[i, coord] = 1.0

        def eval_fn(m: _LightweightPolicyModel) -> float:
            return _score_weights_on_pairs(m.current_weights(), pairs)

        baseline_score = eval_fn(model)
        eff_alpha = self.alpha * min(2.0, 0.75 + 0.25 * float(budget))
        surgeon = WeightSurgeon(
            layer_idx=0,
            target_param="mlp.down_proj",
            rank=max(1, min(self.rank, budget)),
            alpha=eff_alpha,
        )
        outcome = surgeon.run_session(
            model,
            eval_fn,
            pass_states,
            fail_states,
            protected_activations=protected,
        )

        # If accepted, apply the synthesized delta permanently onto state['weights']
        # (run_session rolls back non-improving deltas atomically, or keeps improving ones
        # when craft_out_dir is None; here we verify and persist the improved matrix).
        if outcome.accepted and outcome.patched_score > baseline_score:
            diag = WeightSurgeon.diagnose_activations(pass_states, fail_states, layer_idx=0)
            delta = WeightSurgeon.synthesize_delta(
                diag,
                weight_shape=weights.shape,
                rank=max(1, min(self.rank, budget)),
                alpha=eff_alpha,
                protected_activations=protected,
                pass_states=pass_states,
                fail_states=fail_states,
            )
            overlay = ReversibleWeightOverlay(model)
            overlay.apply(delta)
            new_weights = model.current_weights()
            if eval_fn(model) >= baseline_score:
                state["weights"] = new_weights
            else:
                overlay.rollback()

        # Update scenario competencies from observed train alignment
        skills = dict(state.get("scenario_skills", {}))
        w_cur = _ensure_state_weights(state)
        by_scenario: dict[str, list[tuple[np.ndarray, np.ndarray, str]]] = {}
        for pair in pairs:
            by_scenario.setdefault(pair[2], []).append(pair)
        for scen, scen_pairs in by_scenario.items():
            scen_score = _score_weights_on_pairs(w_cur, scen_pairs)
            prev = float(skills.get(scen, 0.0))
            skills[scen] = max(prev, min(1.0, 0.45 * scen_score + 0.20))
        state["scenario_skills"] = skills
        state.setdefault("history", []).append(
            {
                "algorithm": self.name,
                "accepted": outcome.accepted,
                "train_baseline": outcome.baseline_score,
                "train_patched": outcome.patched_score,
                "budget": int(budget),
            }
        )
        return state


class SelfWriteDgmPlugin:
    """Adapter wrapping :class:`soma.self_edit_rsi.RecursiveSelfWriteEngine` (DGM + SEAL)."""

    name: str = "selfwrite_dgm"
    family: RsiFamily = "weight_rsi"

    def __init__(self, *, rank: int = 4, alpha: float = 0.55, seed: int = 11) -> None:
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.seed = int(seed)

    def evolve(
        self,
        agent_state: dict[str, Any],
        train_tasks: list[dict[str, Any]],
        budget: int,
    ) -> dict[str, Any]:
        if budget < 1:
            raise ValueError(f"budget must be >= 1, got {budget}")
        state = copy.deepcopy(agent_state)
        weights = _ensure_state_weights(state)
        dim = int(weights.shape[0])
        if not train_tasks:
            return state

        pairs = [_extract_task_pair(t, dim) for t in train_tasks]
        # Split train_tasks internally into diagnosis vs. train-local DGM gate subset
        split_idx = max(1, len(pairs) // 2)
        diag_pairs = pairs[:split_idx]
        gate_pairs = pairs[split_idx:] if len(pairs) > split_idx else pairs

        model = _LightweightPolicyModel(weights)

        def activation_fn(m: _LightweightPolicyModel) -> tuple[np.ndarray, np.ndarray]:
            p_states = np.stack([y for _, y, _ in diag_pairs], axis=0).astype(np.float32)
            f_inputs = np.stack([x for x, _, _ in diag_pairs], axis=0).astype(np.float32)
            f_states = m.forward(f_inputs).astype(np.float32)
            return p_states, f_states

        def gate_eval(m: _LightweightPolicyModel) -> float:
            return _score_weights_on_pairs(m.current_weights(), gate_pairs)

        generations = max(1, min(int(budget), 4))
        oracle = HiddenGateOracle(
            gate_eval,
            max_evaluations=generations * 4,
            name="train_dgm_gate",
        )
        protected = np.zeros((2, dim), dtype=np.float32)
        if dim > 5:
            protected[0, dim - 1] = 1.0
            protected[1, dim - 2] = 1.0

        engine = RecursiveSelfWriteEngine(
            layer_idx=0,
            target_param="mlp.down_proj",
            rank=max(1, min(self.rank, dim)),
            alpha=self.alpha,
            max_collateral=0.45,
            min_ufo_score=0.0,
            top_k_protected=2,
            seed=self.seed,
        )
        result = engine.run(
            model,
            oracle,
            generations=generations,
            activation_fn=activation_fn,
            protected_activations=protected,
            directives_per_gen=2,
            apply_best_on_exit=True,
        )

        # Persist winning lineage weights
        evolved_w = model.current_weights()
        if result.best_score >= result.baseline_score:
            state["weights"] = evolved_w

        skills = dict(state.get("scenario_skills", {}))
        w_cur = _ensure_state_weights(state)
        by_scenario: dict[str, list[tuple[np.ndarray, np.ndarray, str]]] = {}
        for pair in pairs:
            by_scenario.setdefault(pair[2], []).append(pair)
        for scen, scen_pairs in by_scenario.items():
            scen_score = _score_weights_on_pairs(w_cur, scen_pairs)
            prev = float(skills.get(scen, 0.0))
            skills[scen] = max(prev, min(1.0, 0.55 * scen_score + 0.25))
        state["scenario_skills"] = skills
        state["residual_scale"] = max(float(state.get("residual_scale", 0.0)), 0.15)
        state.setdefault("history", []).append(
            {
                "algorithm": self.name,
                "generations": generations,
                "best_node_id": result.best_node_id,
                "train_gate_baseline": result.baseline_score,
                "train_gate_best": result.best_score,
                "lineage_size": len(result.lineage),
            }
        )
        return state


class TestTimeRsiPlugin:
    """Adapter wrapping :class:`soma.test_time_rsi.TestTimeRsiLoop` (TT-RSI)."""

    name: str = "tt_rsi"
    family: RsiFamily = "test_time_rsi"

    def __init__(self, *, max_kl: float = 0.15, lr: float = 0.08, seed: int = 23) -> None:
        self.max_kl = float(max_kl)
        self.lr = float(lr)
        self.seed = int(seed)

    def evolve(
        self,
        agent_state: dict[str, Any],
        train_tasks: list[dict[str, Any]],
        budget: int,
    ) -> dict[str, Any]:
        if budget < 1:
            raise ValueError(f"budget must be >= 1, got {budget}")
        state = copy.deepcopy(agent_state)
        weights = _ensure_state_weights(state)
        dim = int(weights.shape[0])
        if not train_tasks:
            return state

        pairs = [_extract_task_pair(t, dim) for t in train_tasks]
        scenarios = sorted({scen for _, _, scen in pairs})
        n_classes = max(2, len(scenarios))
        scen_to_id = {s: idx for idx, s in enumerate(scenarios)}

        refiner = InContextRefiner(
            max_steps=max(2, min(4, budget + 1)),
            token_budget=160,
            confidence_threshold=0.90,
        )
        distiller = InWeightSelfDistiller(
            d_in=dim,
            n_classes=n_classes,
            rank=max(1, min(4, dim)),
            beta=0.1,
            max_kl=self.max_kl,
            lr=self.lr,
            seed=self.seed,
            W_base=weights[:, :n_classes].astype(np.float64),
        )
        loop = TestTimeRsiLoop(
            refiner,
            distiller,
            label_to_id=scen_to_id,
            distill_confidence_threshold=0.70,
            distill_steps=max(1, min(3, budget)),
        )

        # Build deterministic prompt->task lookup for sequential self-refinement
        prompt_map: dict[str, tuple[np.ndarray, np.ndarray, str]] = {}
        stream_tasks: list[dict[str, Any]] = []
        max_items = min(len(train_tasks), max(len(scenarios), budget * 3))
        for idx in range(max_items):
            task = train_tasks[idx]
            x, y_star, scen = pairs[idx]
            prompt = f"task:{task.get('task_id', idx)}:{scen}"
            prompt_map[prompt] = (x, y_star, scen)
            stream_tasks.append(
                {
                    "task_id": str(task.get("task_id", idx)),
                    "prompt": prompt,
                    "features": x,
                    "oracle_answer": scen,
                }
            )

        def generate_fn(
            prompt: str,
            prev_trace: str | None,
            diagnostic_feedback: str | None,
        ) -> dict[str, Any]:
            x, y_star, scen = prompt_map[prompt]
            if prev_trace is None:
                pred = x @ weights.T
                aligned = _cosine(pred, y_star) > 0.65
                ans = scen if aligned else "__unrefined__"
                conf = 0.85 if aligned else 0.45
                return {"trace": f"Draft\nANSWER: {ans}", "answer": ans, "confidence": conf, "tokens": 16}
            # Sequential step uses diagnostic audit feedback to correct trap state
            return {
                "trace": f"Refined after [{diagnostic_feedback}]\nANSWER: {scen}",
                "answer": scen,
                "confidence": 0.94,
                "tokens": 20,
            }

        def verifier_fn(prompt: str, trace: str) -> tuple[bool, str]:
            _, _, scen = prompt_map[prompt]
            if f"ANSWER: {scen}" in trace:
                return True, "verified"
            return False, f"AUDIT: align diagnostic trajectory to {scen}"

        records = loop.run_stream(
            stream_tasks,
            generate_fn,
            verifier_fn=verifier_fn,
        )

        # Distill low-rank feature-to-target corrective projection bounded by trust-region
        x_mat = np.stack([x for x, _, _ in pairs], axis=0).astype(np.float64)
        y_mat = np.stack([y for _, y, _ in pairs], axis=0).astype(np.float64)
        # Ridge-bounded least-squares projection blend weighted by distilled success fraction
        distill_rate = sum(1 for r in records if r.distilled) / max(1, len(records))
        reg = 1.5 * np.eye(dim, dtype=np.float64)
        w_fit = np.linalg.solve(x_mat.T @ x_mat + reg, x_mat.T @ y_mat).T
        blend = min(0.55, 0.20 + 0.10 * float(budget) * max(0.3, distill_rate))
        w_next = ((1.0 - blend) * weights.astype(np.float64) + blend * w_fit).astype(np.float32)

        if _score_weights_on_pairs(w_next, pairs) >= _score_weights_on_pairs(weights, pairs):
            state["weights"] = np.ascontiguousarray(w_next, dtype=np.float32)

        skills = dict(state.get("scenario_skills", {}))
        for rec in records:
            scen = prompt_map[stream_tasks[rec.step]["prompt"]][2]
            prev = float(skills.get(scen, 0.0))
            boost = 0.40 * float(rec.confidence) + (0.15 if rec.distilled else 0.0)
            skills[scen] = max(prev, min(1.0, boost))
        state["scenario_skills"] = skills
        state["residual_scale"] = max(float(state.get("residual_scale", 0.0)), 0.12)
        state.setdefault("history", []).append(
            {
                "algorithm": self.name,
                "steps": len(records),
                "distilled_count": sum(1 for r in records if r.distilled),
                "cumulative_tokens": loop.cumulative_tokens,
            }
        )
        return state


class OpenRsiDualPlugin:
    """Adapter wrapping :class:`soma.test_time_rsi.OpenRsiDualLoop` (4 operators)."""

    name: str = "openrsi_dual"
    family: RsiFamily = "harness_rsi"

    def __init__(self, *, eta: float = 1.5, seed: int = 37) -> None:
        self.eta = float(eta)
        self.seed = int(seed)

    def evolve(
        self,
        agent_state: dict[str, Any],
        train_tasks: list[dict[str, Any]],
        budget: int,
    ) -> dict[str, Any]:
        if budget < 1:
            raise ValueError(f"budget must be >= 1, got {budget}")
        state = copy.deepcopy(agent_state)
        weights = _ensure_state_weights(state)
        dim = int(weights.shape[0])
        if not train_tasks:
            return state

        pairs = [_extract_task_pair(t, dim) for t in train_tasks]
        scenarios = sorted({scen for _, _, scen in pairs})
        x_mat = np.stack([x for x, _, _ in pairs], axis=0).astype(np.float64)
        y_mat = np.stack([y for _, y, _ in pairs], axis=0).astype(np.float64)
        w_target = np.linalg.solve(
            x_mat.T @ x_mat + 2.0 * np.eye(dim, dtype=np.float64),
            x_mat.T @ y_mat,
        ).T.astype(np.float32)

        def _apply_policy_to_weights(policy: dict[str, Any]) -> np.ndarray:
            blend = float(np.clip(policy.get("blend", 0.0), 0.0, 0.85))
            attractor_damp = float(np.clip(policy.get("attractor_damp", 0.0), 0.0, 1.0))
            w_cand = (1.0 - blend) * weights + blend * w_target
            w_cand[0, 1] *= (1.0 - attractor_damp)
            w_cand[1, 1] = (1.0 - 0.5 * attractor_damp) * w_cand[1, 1] + 0.5 * attractor_damp * 0.6
            return np.ascontiguousarray(w_cand, dtype=np.float32)

        def verify_fn(code: str) -> tuple[bool, float, str]:
            try:
                policy = json.loads(code)
            except json.JSONDecodeError:
                return False, 0.0, "invalid JSON policy"
            w_cand = _apply_policy_to_weights(policy)
            score = _score_weights_on_pairs(w_cand, pairs)
            scen_skills = policy.get("scenario_skills", {})
            avg_skill = float(np.mean([float(scen_skills.get(s, 0.0)) for s in scenarios])) if scenarios else 0.0
            total = 0.75 * score + 0.25 * avg_skill
            weakest = min(
                scenarios,
                key=lambda s: _score_weights_on_pairs(w_cand, [p for p in pairs if p[2] == s]),
            ) if scenarios else "general"
            return total >= 0.80, float(total), f"weakest_scenario={weakest}"

        rng = np.random.default_rng(self.seed)

        def operator_fn(
            op: OpenRsiOperator,
            parents: list[CandidateRecord],
            diagnostics: str,
        ) -> str:
            base_policy = (
                json.loads(parents[0].code)
                if parents
                else {"blend": 0.15, "attractor_damp": 0.2, "scenario_skills": {s: 0.2 for s in scenarios}}
            )
            skills = dict(base_policy.get("scenario_skills", {}))
            if op == "draft":
                policy = {
                    "blend": float(np.clip(0.25 + rng.uniform(0.0, 0.25), 0.0, 0.85)),
                    "attractor_damp": float(np.clip(0.45 + rng.uniform(0.0, 0.35), 0.0, 1.0)),
                    "scenario_skills": {s: float(min(1.0, skills.get(s, 0.2) + 0.25)) for s in scenarios},
                }
            elif op == "improve":
                policy = {
                    "blend": float(np.clip(base_policy.get("blend", 0.2) + 0.18, 0.0, 0.85)),
                    "attractor_damp": float(np.clip(base_policy.get("attractor_damp", 0.2) + 0.22, 0.0, 1.0)),
                    "scenario_skills": {s: float(min(1.0, skills.get(s, 0.2) + 0.18)) for s in scenarios},
                }
            elif op == "debug":
                weak = diagnostics.split("weakest_scenario=")[-1] if "weakest_scenario=" in diagnostics else ""
                if weak and weak in scenarios:
                    skills[weak] = float(min(1.0, skills.get(weak, 0.2) + 0.30))
                policy = {
                    "blend": float(np.clip(base_policy.get("blend", 0.2) + 0.12, 0.0, 0.85)),
                    "attractor_damp": float(np.clip(base_policy.get("attractor_damp", 0.2) + 0.35, 0.0, 1.0)),
                    "scenario_skills": skills,
                }
            else:  # crossover
                other = json.loads(parents[1].code) if len(parents) > 1 else base_policy
                other_skills = other.get("scenario_skills", {})
                merged = {
                    s: float(min(1.0, max(skills.get(s, 0.2), other_skills.get(s, 0.2)) + 0.10))
                    for s in scenarios
                }
                policy = {
                    "blend": float(min(0.85, 0.5 * (base_policy.get("blend", 0.2) + other.get("blend", 0.2)) + 0.12)),
                    "attractor_damp": float(
                        min(1.0, max(base_policy.get("attractor_damp", 0.2), other.get("attractor_damp", 0.2)) + 0.15)
                    ),
                    "scenario_skills": merged,
                }
            return json.dumps(policy, sort_keys=True)

        seed_cand = json.dumps(
            {
                "blend": 0.10,
                "attractor_damp": 0.15,
                "scenario_skills": {s: 0.15 for s in scenarios},
            },
            sort_keys=True,
        )
        loop = OpenRsiDualLoop(
            verify_fn,
            operator_fn=operator_fn,
            initial_candidates=[seed_cand],
            strategy="multiplicative_weights",
            eta=self.eta,
            seed=self.seed,
        )

        outer_steps = max(1, min(int(budget), 6))
        harness_state = loop.run(generations=outer_steps, steps_per_generation=2)
        receipts = harness_state.receipts

        if loop.state.best_code is not None:
            best_policy = json.loads(loop.state.best_code)
            state["weights"] = _apply_policy_to_weights(best_policy)
            merged_skills = dict(state.get("scenario_skills", {}))
            for scen, val in best_policy.get("scenario_skills", {}).items():
                merged_skills[scen] = max(float(merged_skills.get(scen, 0.0)), min(1.0, float(val)))
            state["scenario_skills"] = merged_skills

        state["operator_weights"] = dict(loop.state.weights)
        state["residual_scale"] = max(float(state.get("residual_scale", 0.0)), 0.20)
        state.setdefault("history", []).append(
            {
                "algorithm": self.name,
                "outer_steps": outer_steps,
                "best_train_score": float(loop.state.best_score),
                "operator_weights": dict(loop.state.weights),
                "last_receipt_hash": receipts[-1].receipt_hash if receipts else "",
            }
        )
        return state


# ---------------------------------------------------------------------------
# Built-in GDPevo-Style Benchmark Plugin ("gdpevo_mini")
# ---------------------------------------------------------------------------


_SCENARIO_PROMPTS: dict[str, tuple[str, ...]] = {
    "systems_debugging": (
        "Isolate lock contention deadlock in ring-buffer consumer worker.",
        "Diagnose page-fault spike under NUMA memory pressure.",
        "Patch use-after-free race in epoll event dispatcher.",
        "Trace fd leak across fork/exec supervisor restart.",
    ),
    "compiler_repair": (
        "Fix SSA dominance frontier invalidation after loop unrolling.",
        "Repair register allocator spill-slot alignment on ARM64.",
        "Resolve lifetime elision soundness bug in borrow checker.",
        "Eliminate tail-call optimization stack corruption in IR pass.",
    ),
    "blender_3d_ops": (
        "Rebuild non-manifold bevel modifier geometry node graph.",
        "Repair armature IK pole-target gimbal flip during keyframe bake.",
        "Fix UV island packing overlap in procedural shader baker.",
        "Normalize subdivision surface crease weights before Alembic export.",
    ),
    "sql_analytics": (
        "Rewrite correlated subquery window into hash-partitioned CTE.",
        "Fix NULL-semantics drift in rolling 7-day retention cohort join.",
        "Optimize composite B-tree index order for multi-tenant range scan.",
        "Eliminate duplicate billable events in late-arriving CDC stream.",
    ),
    "api_migration": (
        "Migrate v1 pagination cursor endpoints to v2 keyset tokens.",
        "Preserve idempotency-key semantics during gRPC-to-REST gateway swap.",
        "Update OAuth2 PKCE token-refresh handler with bounded retry.",
        "Adapt deprecated batch-write webhook payload without schema break.",
    ),
    "security_audit": (
        "Patch path-traversal canonicalization bypass in archive unpacker.",
        "Enforce constant-time HMAC comparison on webhook signature check.",
        "Eliminate SSRF redirect-chain bypass in outbound URL fetcher.",
        "Harden JWT verification against alg=none and key-confusion attacks.",
    ),
}


class GdpevoMiniBenchmark:
    """6-scenario enterprise/systems benchmark with strict disjoint train/val splits."""

    name: str = "gdpevo_mini"

    def __init__(
        self,
        *,
        dim: int = DEFAULT_STATE_DIM,
        train_per_scenario: int = 2,
        val_per_scenario: int = 2,
        seed: int = 101,
    ) -> None:
        if train_per_scenario < 1 or val_per_scenario < 1:
            raise ValueError("train_per_scenario and val_per_scenario must both be >= 1")
        if train_per_scenario + val_per_scenario > 4:
            raise ValueError("train_per_scenario + val_per_scenario must be <= 4")
        self.dim = int(dim)
        self.scenarios: list[str] = list(GDPEVO_SCENARIOS)
        self._train_tasks: list[dict[str, Any]] = []
        self._val_tasks: list[dict[str, Any]] = []
        self._oracle_targets: dict[str, np.ndarray] = {}
        self._build_splits(train_per_scenario, val_per_scenario, seed)

    def _build_splits(self, n_train: int, n_val: int, seed: int) -> None:
        rng = np.random.default_rng(seed)
        # Shared true linear reasoning map: repairs the e_1 attractor into e_0 + scenario subspace
        true_map = np.eye(self.dim, dtype=np.float32) * 0.9
        true_map[0, 1] = 0.85
        true_map[1, 1] = 0.25

        for s_idx, scenario in enumerate(self.scenarios):
            prompts = _SCENARIO_PROMPTS[scenario]
            scen_coord = 2 + (s_idx % max(1, self.dim - 4))
            scen_dir = np.zeros(self.dim, dtype=np.float32)
            scen_dir[0] = 0.70
            scen_dir[scen_coord] = 0.70

            total = n_train + n_val
            for idx in range(total):
                is_train = idx < n_train
                split_name = "train" if is_train else "val"
                local_idx = idx if is_train else (idx - n_train)
                task_id = f"gdpevo-{split_name}-{scenario}-{local_idx:02d}"

                # Input features deliberately trigger the baseline e_1 attractor
                x = np.zeros(self.dim, dtype=np.float32)
                x[0] = 0.65
                x[1] = 1.65
                x[scen_coord] = 0.85
                x += rng.normal(0.0, 0.06, size=self.dim).astype(np.float32)

                y_star = (true_map @ x + 0.40 * scen_dir).astype(np.float32)
                self._oracle_targets[task_id] = y_star

                base_task: dict[str, Any] = {
                    "task_id": task_id,
                    "scenario": scenario,
                    "split": split_name,
                    "prompt": prompts[idx],
                    "features": [float(v) for v in x],
                }
                if is_train:
                    base_task["target_vector"] = [float(v) for v in y_star]
                    self._train_tasks.append(base_task)
                else:
                    # Held-out validation tasks never expose target_vector
                    self._val_tasks.append(base_task)

    def train_split(self) -> list[dict[str, Any]]:
        return copy.deepcopy(self._train_tasks)

    def val_split(self) -> list[dict[str, Any]]:
        return copy.deepcopy(self._val_tasks)

    def evaluate(
        self,
        agent_state: dict[str, Any],
        tasks: list[dict[str, Any]],
    ) -> dict[str, float]:
        if not tasks:
            return {"score": 0.0, "pass_rate": 0.0}

        weights = _ensure_state_weights(copy.deepcopy(agent_state), dim=self.dim)
        scenario_skills = agent_state.get("scenario_skills", {})
        residual_scale = float(np.clip(agent_state.get("residual_scale", 0.0), 0.0, 0.25))
        task_memory = agent_state.get("task_memory", {})

        per_scenario: dict[str, list[float]] = {s: [] for s in self.scenarios}
        all_scores: list[float] = []
        passed_count = 0

        for task in tasks:
            tid = str(task["task_id"])
            scen = str(task.get("scenario", "general"))
            x = _fit_vector(task["features"], self.dim) if "features" in task else _deterministic_vec(tid, self.dim)
            y_star = self._oracle_targets.get(tid)
            if y_star is None:
                _, y_star, _ = _extract_task_pair(task, self.dim)

            y_pred = x @ weights.T
            align = 0.5 * (_cosine(y_pred, y_star) + 1.0)
            skill_bonus = 0.12 * float(np.clip(scenario_skills.get(scen, 0.0), 0.0, 1.0))
            mem_bonus = 0.35 * float(np.clip(task_memory.get(tid, 0.0), 0.0, 1.0))
            task_score = float(np.clip(0.85 * align + skill_bonus + 0.10 * residual_scale + mem_bonus, 0.0, 1.0))

            all_scores.append(task_score)
            per_scenario.setdefault(scen, []).append(task_score)
            if task_score >= 0.72:
                passed_count += 1

        metrics: dict[str, float] = {
            "score": float(np.mean(all_scores)),
            "pass_rate": float(passed_count / len(tasks)),
        }
        for scen, vals in per_scenario.items():
            if vals:
                metrics[f"scenario/{scen}"] = float(np.mean(vals))
        return metrics


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------


class RsiPluginRegistry:
    """Decoupled registry mapping algorithm and benchmark plugins by name."""

    def __init__(self, *, with_defaults: bool = True) -> None:
        self._algorithms: dict[str, RsiAlgorithmPlugin] = {}
        self._benchmarks: dict[str, RsiBenchmarkPlugin] = {}
        if with_defaults:
            self.register_defaults()

    @classmethod
    def default(cls) -> RsiPluginRegistry:
        """Construct a registry pre-populated with Soma's built-in plugins."""
        return cls(with_defaults=True)

    def register_defaults(self) -> None:
        """Register Soma's built-in RSI algorithm adapters and ``gdpevo_mini``."""
        for algo in (
            WeightSurgeonPlugin(),
            SelfWriteDgmPlugin(),
            TestTimeRsiPlugin(),
            OpenRsiDualPlugin(),
        ):
            self.register_algorithm(algo, overwrite=True)
        self.register_benchmark(GdpevoMiniBenchmark(), overwrite=True)

    def register_algorithm(
        self,
        plugin: RsiAlgorithmPlugin,
        *,
        overwrite: bool = False,
    ) -> None:
        name = getattr(plugin, "name", "")
        family = getattr(plugin, "family", "")
        evolve_fn = getattr(plugin, "evolve", None)
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Algorithm plugin must define a non-empty string 'name'")
        if family not in VALID_RSI_FAMILIES:
            raise ValueError(
                f"Algorithm {name!r} has invalid family {family!r}; expected one of {VALID_RSI_FAMILIES}"
            )
        if not callable(evolve_fn):
            raise TypeError(f"Algorithm {name!r} must implement a callable evolve(...) method")
        if name in self._algorithms and not overwrite:
            raise ValueError(f"Algorithm plugin {name!r} is already registered")
        self._algorithms[name] = plugin

    def register_benchmark(
        self,
        plugin: RsiBenchmarkPlugin,
        *,
        overwrite: bool = False,
    ) -> None:
        name = getattr(plugin, "name", "")
        scenarios = getattr(plugin, "scenarios", None)
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Benchmark plugin must define a non-empty string 'name'")
        if not isinstance(scenarios, (list, tuple)) or not scenarios:
            raise ValueError(f"Benchmark {name!r} must define a non-empty 'scenarios' list")
        for method_name in ("train_split", "val_split", "evaluate"):
            if not callable(getattr(plugin, method_name, None)):
                raise TypeError(f"Benchmark {name!r} must implement callable {method_name}(...)")
        if name in self._benchmarks and not overwrite:
            raise ValueError(f"Benchmark plugin {name!r} is already registered")
        self._benchmarks[name] = plugin

    def get_algorithm(self, name: str) -> RsiAlgorithmPlugin:
        if name not in self._algorithms:
            raise KeyError(f"Unknown RSI algorithm plugin: {name!r}")
        return self._algorithms[name]

    def get_benchmark(self, name: str) -> RsiBenchmarkPlugin:
        if name not in self._benchmarks:
            raise KeyError(f"Unknown RSI benchmark plugin: {name!r}")
        return self._benchmarks[name]

    def list_algorithms(self) -> list[str]:
        return list(self._algorithms.keys())

    def list_benchmarks(self) -> list[str]:
        return list(self._benchmarks.keys())


# ---------------------------------------------------------------------------
# Leakage Verification, Evolution Scorecard, Arena & Exporters
# ---------------------------------------------------------------------------


def assert_train_val_disjoint(
    train_tasks: Sequence[dict[str, Any]],
    val_tasks: Sequence[dict[str, Any]],
) -> tuple[set[str], set[str]]:
    """Verify strict task-ID disjointness between ``train_tasks`` and ``val_tasks``."""
    train_ids: set[str] = set()
    val_ids: set[str] = set()

    for idx, task in enumerate(train_tasks):
        if "task_id" not in task or not str(task["task_id"]).strip():
            raise ValueError(f"train_tasks[{idx}] missing non-empty 'task_id'")
        tid = str(task["task_id"])
        if tid in train_ids:
            raise ValueError(f"Duplicate task_id in train_tasks: {tid!r}")
        train_ids.add(tid)

    for idx, task in enumerate(val_tasks):
        if "task_id" not in task or not str(task["task_id"]).strip():
            raise ValueError(f"val_tasks[{idx}] missing non-empty 'task_id'")
        tid = str(task["task_id"])
        if tid in val_ids:
            raise ValueError(f"Duplicate task_id in val_tasks: {tid!r}")
        val_ids.add(tid)

    overlap = sorted(train_ids & val_ids)
    if overlap:
        raise ValueError(
            f"Train/val task-ID leakage detected ({len(overlap)} overlapping IDs): {overlap}"
        )
    return train_ids, val_ids


@dataclass
class EvolutionScorecard:
    """Held-out generalization scorecard for one RSI algorithm on one benchmark."""

    algorithm_name: str
    algorithm_family: str
    benchmark_name: str
    budget: int
    val_before: float
    val_after: float
    val_gain: float
    train_before: float
    train_after: float
    train_gain: float
    overfit_gap: float
    efficiency_per_unit_budget: float
    elapsed_ms: float
    rank: int = 0
    val_metrics_before: dict[str, float] = field(default_factory=dict)
    val_metrics_after: dict[str, float] = field(default_factory=dict)
    train_metrics_before: dict[str, float] = field(default_factory=dict)
    train_metrics_after: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert scorecard to a JSON-serializable dict."""
        return asdict(self)


def run_evolution_arena(
    registry: RsiPluginRegistry,
    algorithm_names: Sequence[str],
    benchmark_name: str,
    budget: int = 4,
    *,
    base_state: dict[str, Any] | None = None,
    primary_metric: str = "score",
) -> list[EvolutionScorecard]:
    """Run decoupled train-only evolution and held-out validation across algorithms."""
    if budget < 1:
        raise ValueError(f"budget must be >= 1, got {budget}")
    if not algorithm_names:
        raise ValueError("algorithm_names must be non-empty")

    benchmark = registry.get_benchmark(benchmark_name)
    train_tasks = benchmark.train_split()
    val_tasks = benchmark.val_split()
    assert_train_val_disjoint(train_tasks, val_tasks)

    initial_state = copy.deepcopy(base_state) if base_state is not None else default_agent_state()

    scorecards: list[EvolutionScorecard] = []
    for algo_name in algorithm_names:
        algo = registry.get_algorithm(algo_name)

        # Fresh copy per algorithm so plugins never cross-contaminate state
        algo_state = copy.deepcopy(initial_state)
        val_metrics_before = {
            k: float(v)
            for k, v in benchmark.evaluate(copy.deepcopy(algo_state), copy.deepcopy(val_tasks)).items()
        }
        train_metrics_before = {
            k: float(v)
            for k, v in benchmark.evaluate(copy.deepcopy(algo_state), copy.deepcopy(train_tasks)).items()
        }
        if primary_metric not in val_metrics_before:
            raise KeyError(
                f"Benchmark {benchmark_name!r} evaluate() missing primary metric {primary_metric!r}"
            )
        val_before = float(val_metrics_before[primary_metric])
        train_before = float(train_metrics_before[primary_metric])

        t0 = time.perf_counter()
        # Algorithm sees ONLY train_tasks, never val_tasks
        evolved_state = algo.evolve(algo_state, copy.deepcopy(train_tasks), int(budget))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        train_metrics_after = {
            k: float(v)
            for k, v in benchmark.evaluate(copy.deepcopy(evolved_state), copy.deepcopy(train_tasks)).items()
        }
        val_metrics_after = {
            k: float(v)
            for k, v in benchmark.evaluate(copy.deepcopy(evolved_state), copy.deepcopy(val_tasks)).items()
        }
        val_after = float(val_metrics_after[primary_metric])
        train_after = float(train_metrics_after[primary_metric])

        val_gain = val_after - val_before
        train_gain = train_after - train_before
        overfit_gap = max(0.0, train_gain - val_gain)
        efficiency = val_gain / float(max(1, int(budget)))

        scorecards.append(
            EvolutionScorecard(
                algorithm_name=algo.name,
                algorithm_family=algo.family,
                benchmark_name=benchmark.name,
                budget=int(budget),
                val_before=val_before,
                val_after=val_after,
                val_gain=val_gain,
                train_before=train_before,
                train_after=train_after,
                train_gain=train_gain,
                overfit_gap=overfit_gap,
                efficiency_per_unit_budget=efficiency,
                elapsed_ms=elapsed_ms,
                val_metrics_before=val_metrics_before,
                val_metrics_after=val_metrics_after,
                train_metrics_before=train_metrics_before,
                train_metrics_after=train_metrics_after,
            )
        )

    # Rank strictly by held-out val_gain descending, breaking ties by val_after, overfit_gap, elapsed_ms
    scorecards.sort(
        key=lambda sc: (-sc.val_gain, -sc.val_after, sc.overfit_gap, sc.elapsed_ms)
    )
    for idx, sc in enumerate(scorecards, start=1):
        sc.rank = idx
    return scorecards


def export_leaderboard_json(
    scorecards: Sequence[EvolutionScorecard],
    out_path: str | Path | None = None,
) -> str:
    """Serialize ranked :class:`EvolutionScorecard` entries to canonical JSON."""
    payload = {
        "format": "soma.rsi_leaderboard/0.1",
        "generated_at": now(),
        "count": len(scorecards),
        "leaderboard": [sc.to_dict() for sc in scorecards],
    }
    encoded = json.dumps(payload, indent=2, sort_keys=False)
    if out_path is not None:
        dest = Path(out_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        atomic_write(dest, encoded + "\n")
    return encoded


def _suite_hash(benchmark_name: str, scenarios: Sequence[str], n_tasks: int) -> str:
    canonical = json.dumps(
        {
            "benchmark": benchmark_name,
            "scenarios": list(scenarios),
            "tasks": int(n_tasks),
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return f"blake3:{blake3.blake3(canonical).hexdigest()}"


def _clean_eval_metrics(raw: dict[str, float]) -> dict[str, float]:
    """Filter non-finite values and ensure contract-compliant metric map."""
    out: dict[str, float] = {}
    for k, v in raw.items():
        fv = float(v)
        if math.isfinite(fv):
            out[str(k)] = fv
    return out


def scorecard_to_eval_report(
    scorecard: EvolutionScorecard,
    *,
    scenarios: Sequence[str] = (),
    n_val_tasks: int | None = None,
    visibility: Literal["public", "hidden"] = "hidden",
    suite_version: str = "0.1.0",
    started_at: str | None = None,
    finished_at: str | None = None,
) -> dict[str, Any]:
    """Convert a single :class:`EvolutionScorecard` to a ``soma.eval_report/0.1`` dict."""
    ts_end = finished_at or now()
    ts_start = started_at or ts_end

    metrics = _clean_eval_metrics(
        {
            **scorecard.val_metrics_after,
            "val_before": scorecard.val_before,
            "val_after": scorecard.val_after,
            "val_gain": scorecard.val_gain,
            "train_before": scorecard.train_before,
            "train_after": scorecard.train_after,
            "train_gain": scorecard.train_gain,
            "overfit_gap": scorecard.overfit_gap,
            "efficiency_per_unit_budget": scorecard.efficiency_per_unit_budget,
        }
    )
    suite: dict[str, Any] = {
        "id": scorecard.benchmark_name,
        "version": str(suite_version),
        "hash": _suite_hash(
            scorecard.benchmark_name,
            scenarios,
            0 if n_val_tasks is None else int(n_val_tasks),
        ),
        "visibility": visibility,
    }
    if n_val_tasks is not None:
        suite["tasks"] = int(n_val_tasks)

    return {
        "schema": "soma.eval_report/0.1",
        "suite": suite,
        "target": {
            "model": f"soma-rsi/{scorecard.algorithm_name}",
        },
        "environment": {
            "runner": "soma-rsi-arena/0.1",
            "sandbox": {
                "kind": "none",
                "network": False,
            },
        },
        "metrics": metrics,
        "started_at": ts_start,
        "finished_at": ts_end,
        "ext": {
            "algorithm_name": scorecard.algorithm_name,
            "algorithm_family": scorecard.algorithm_family,
            "budget": scorecard.budget,
            "rank": scorecard.rank,
            "elapsed_ms": scorecard.elapsed_ms,
        },
    }


def export_arena_eval_report(
    scorecards: Sequence[EvolutionScorecard],
    *,
    benchmark: RsiBenchmarkPlugin | None = None,
    visibility: Literal["public", "hidden"] = "hidden",
    suite_version: str = "0.1.0",
    started_at: str | None = None,
    finished_at: str | None = None,
) -> dict[str, Any]:
    """Export an arena leaderboard to a ``soma.eval_report/0.1``-compatible dict."""
    if not scorecards:
        raise ValueError("scorecards must be non-empty")

    bench_name = benchmark.name if benchmark is not None else scorecards[0].benchmark_name
    scenarios = list(benchmark.scenarios) if benchmark is not None else []
    n_val_tasks = len(benchmark.val_split()) if benchmark is not None else None
    ts_end = finished_at or now()
    ts_start = started_at or ts_end

    top = scorecards[0]
    metrics_raw: dict[str, float] = {
        "best_val_after": top.val_after,
        "best_val_gain": top.val_gain,
        "mean_val_gain": float(np.mean([sc.val_gain for sc in scorecards])),
        "mean_overfit_gap": float(np.mean([sc.overfit_gap for sc in scorecards])),
    }
    for sc in scorecards:
        prefix = f"algo/{sc.algorithm_name}"
        metrics_raw[f"{prefix}/val_before"] = sc.val_before
        metrics_raw[f"{prefix}/val_after"] = sc.val_after
        metrics_raw[f"{prefix}/val_gain"] = sc.val_gain
        metrics_raw[f"{prefix}/train_gain"] = sc.train_gain
        metrics_raw[f"{prefix}/overfit_gap"] = sc.overfit_gap
        metrics_raw[f"{prefix}/efficiency_per_unit_budget"] = sc.efficiency_per_unit_budget

    suite: dict[str, Any] = {
        "id": bench_name,
        "version": str(suite_version),
        "hash": _suite_hash(bench_name, scenarios, 0 if n_val_tasks is None else n_val_tasks),
        "visibility": visibility,
    }
    if n_val_tasks is not None:
        suite["tasks"] = int(n_val_tasks)

    return {
        "schema": "soma.eval_report/0.1",
        "suite": suite,
        "target": {
            "model": f"soma-rsi-arena/{top.algorithm_name}",
        },
        "environment": {
            "runner": "soma-rsi-arena/0.1",
            "sandbox": {
                "kind": "none",
                "network": False,
            },
        },
        "metrics": _clean_eval_metrics(metrics_raw),
        "started_at": ts_start,
        "finished_at": ts_end,
        "ext": {
            "winner": top.algorithm_name,
            "winner_family": top.algorithm_family,
            "leaderboard": [sc.to_dict() for sc in scorecards],
        },
    }


__all__ = [
    "DEFAULT_STATE_DIM",
    "GDPEVO_SCENARIOS",
    "EvolutionScorecard",
    "GdpevoMiniBenchmark",
    "OpenRsiDualPlugin",
    "RsiAlgorithmPlugin",
    "RsiBenchmarkPlugin",
    "RsiFamily",
    "RsiPluginRegistry",
    "SelfWriteDgmPlugin",
    "TestTimeRsiPlugin",
    "VALID_RSI_FAMILIES",
    "WeightSurgeonPlugin",
    "assert_train_val_disjoint",
    "default_agent_state",
    "export_arena_eval_report",
    "export_leaderboard_json",
    "run_evolution_arena",
    "scorecard_to_eval_report",
]

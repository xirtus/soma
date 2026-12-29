# SPDX-License-Identifier: GPL-3.0-or-later
"""Vals-style Soma RSI Index & Judge-Harness Self-Optimization.

Implements:
  - ``reference_anchored_log_score``: Smooth, strictly monotonic log-anchored
    scoring mapping ``baseline -> 0.0``, ``reference -> 50.0``, and
    ``optimum -> 100.0`` (supporting both higher-is-better and lower-is-better
    metrics).
  - ``SomaRsiIndex``: 4-pillar composite RSI Index (``post_training_craft``,
    ``judge_harness``, ``holographic_compression``, ``epistemic_autonomy``).
  - ``cohens_kappa``: Exact Cohen's kappa inter-rater agreement metric.
  - ``JudgeHarnessOptimizer``: Optimizes ``WorldModelCritic`` decision
    threshold ``tau`` and epistemic surprise penalty ``lambda`` on a dev split
    to maximize Cohen's kappa against ground truth, then evaluates on a locked
    held-out split.
"""
from __future__ import annotations

import math
from typing import Any, Sequence

from .critic import WorldModelCritic

PILLAR_NAMES: tuple[str, ...] = (
    "post_training_craft",
    "judge_harness",
    "holographic_compression",
    "epistemic_autonomy",
)

DEFAULT_ANCHORS: dict[str, dict[str, float]] = {
    "post_training_craft": {
        "baseline": 0.20,
        "reference": 0.65,
        "optimum": 0.98,
    },
    "judge_harness": {
        "baseline": 0.00,
        "reference": 0.60,
        "optimum": 0.95,
    },
    "holographic_compression": {
        "baseline": 1.00,
        "reference": 4.00,
        "optimum": 32.00,
    },
    "epistemic_autonomy": {
        "baseline": 0.25,
        "reference": 0.70,
        "optimum": 0.98,
    },
}


def reference_anchored_log_score(
    value: float,
    *,
    baseline: float,
    reference: float,
    optimum: float,
) -> float:
    """Map a raw metric onto a 0..100 Vals-style reference-anchored log scale.

    Anchors:
      - ``value`` at or worse than ``baseline`` -> ``0.0``
      - ``value == reference`` -> ``50.0``
      - ``value`` at or better than ``optimum`` -> ``100.0``

    Uses the unique closed-form smooth log curve
    ``100 * ln(1 + c * t) / ln(1 + c)`` on normalized progress
    ``t = (value - baseline) / (optimum - baseline)`` where
    ``c = (1 - 2 * t_ref) / (t_ref ** 2)`` guarantees ``f(0) = 0``,
    ``f(t_ref) = 50``, ``f(1) = 100``, and strict monotonicity everywhere on
    ``[0, 1]``. Supports both higher-is-better (``baseline < reference < optimum``)
    and lower-is-better (``baseline > reference > optimum``) metrics.
    """
    val = float(value)
    base = float(baseline)
    ref = float(reference)
    opt = float(optimum)

    if any(math.isnan(x) or math.isinf(x) for x in (val, base, ref, opt)):
        raise ValueError("value, baseline, reference, and optimum must be finite numbers")

    span = opt - base
    if span == 0.0:
        raise ValueError("baseline and optimum must be distinct")

    t_ref = (ref - base) / span
    if not (0.0 < t_ref < 1.0):
        raise ValueError(
            f"reference ({ref}) must lie strictly between baseline ({base}) and optimum ({opt})"
        )

    t = (val - base) / span
    if t <= 0.0:
        return 0.0
    if t >= 1.0:
        return 100.0
    if val == ref or abs(t - t_ref) == 0.0:
        return 50.0

    c = (1.0 - 2.0 * t_ref) / (t_ref * t_ref)
    if abs(c) < 1e-12:
        score = 100.0 * t
    else:
        # Evaluate log1p(c * t) / log1p(c) via exact factored identities so
        # that c -> -1 (t_ref -> 1) cannot suffer catastrophic cancellation:
        #   1 + c     = (1 - t_ref)^2 / t_ref^2
        #   1 + c * t = ((t_ref - t)^2 + t*(1 - t)) / t_ref^2
        log_num = math.log((t_ref - t) ** 2 + t * (1.0 - t)) - 2.0 * math.log(t_ref)
        log_den = 2.0 * (math.log1p(-t_ref) - math.log(t_ref))
        score = 100.0 * log_num / log_den

    if score < 0.0:
        return 0.0
    if score > 100.0:
        return 100.0
    return float(score)


class SomaRsiIndex:
    """Composite 4-pillar Soma RSI Index evaluator."""

    def __init__(
        self,
        *,
        anchors: dict[str, dict[str, float]] | None = None,
        weights: dict[str, float] | None = None,
    ) -> None:
        self.anchors: dict[str, dict[str, float]] = {
            name: dict(spec) for name, spec in DEFAULT_ANCHORS.items()
        }
        if anchors:
            for name, spec in anchors.items():
                self.anchors[name] = {
                    "baseline": float(spec["baseline"]),
                    "reference": float(spec["reference"]),
                    "optimum": float(spec["optimum"]),
                }

        self.weights: dict[str, float] = (
            {k: float(v) for k, v in weights.items()} if weights else {}
        )

    def score_all(
        self,
        measurements: dict[str, float],
        *,
        anchors: dict[str, dict[str, float]] | None = None,
    ) -> dict[str, Any]:
        """Compute per-pillar log-anchored scores and weighted composite index.

        Raises ``ValueError`` when no measurements are supplied or the weights
        of the measured pillars sum to a non-positive value.
        """
        if not measurements:
            raise ValueError("measurements must contain at least one pillar")

        effective_anchors: dict[str, dict[str, float]] = {
            name: dict(spec) for name, spec in self.anchors.items()
        }
        if anchors:
            for name, spec in anchors.items():
                effective_anchors[name] = {
                    "baseline": float(spec["baseline"]),
                    "reference": float(spec["reference"]),
                    "optimum": float(spec["optimum"]),
                }

        pillars: dict[str, dict[str, float]] = {}
        weighted_sum = 0.0
        total_weight = 0.0

        for name, raw_val in measurements.items():
            if name not in effective_anchors:
                raise KeyError(f"Unknown RSI Index pillar {name!r}; no anchors configured")
            spec = effective_anchors[name]
            b = float(spec["baseline"])
            r = float(spec["reference"])
            o = float(spec["optimum"])
            idx_score = reference_anchored_log_score(
                float(raw_val),
                baseline=b,
                reference=r,
                optimum=o,
            )
            pillars[name] = {
                "raw": float(raw_val),
                "index_score": float(idx_score),
                "baseline": b,
                "reference": r,
                "optimum": o,
            }
            w = float(self.weights.get(name, 1.0))
            if w < 0.0:
                raise ValueError(f"Pillar weight for {name!r} must be non-negative, got {w}")
            weighted_sum += w * idx_score
            total_weight += w

        if total_weight <= 0.0:
            raise ValueError(
                "total pillar weight must be positive (all measured pillars have zero weight)"
            )

        composite = weighted_sum / total_weight
        return {
            "composite_index": float(composite),
            "pillars": pillars,
        }


def cohens_kappa(y_true: Sequence[bool], y_pred: Sequence[bool]) -> float:
    """Compute exact binary Cohen's kappa agreement in ``[-1.0, 1.0]``."""
    n = len(y_true)
    if n != len(y_pred):
        raise ValueError(f"y_true and y_pred must have the same length ({n} != {len(y_pred)})")
    if n == 0:
        return 0.0

    tp = tn = fp = fn = 0
    for truth, pred in zip(y_true, y_pred):
        t = bool(truth)
        p = bool(pred)
        if t and p:
            tp += 1
        elif not t and not p:
            tn += 1
        elif not t and p:
            fp += 1
        else:
            fn += 1

    po = (tp + tn) / n
    pe = ((tp + fn) * (tp + fp) + (tn + fp) * (tn + fn)) / (n * n)
    denom = 1.0 - pe
    if abs(denom) < 1e-15:
        return 1.0 if abs(1.0 - po) < 1e-15 else 0.0

    kappa = (po - pe) / denom
    if kappa > 1.0:
        return 1.0
    if kappa < -1.0:
        return -1.0
    return float(kappa)


def _extract_example(example: dict[str, Any] | tuple[Any, ...]) -> tuple[str, str, bool, int]:
    """Normalize a dict or tuple example to ``(prompt, candidate, passed, handbook_hits)``."""
    if isinstance(example, tuple):
        if len(example) == 3:
            prompt, candidate, passed = example
            return str(prompt), str(candidate), bool(passed), 0
        if len(example) == 4:
            prompt, candidate, passed, hits = example
            return str(prompt), str(candidate), bool(passed), int(hits or 0)
        raise ValueError(f"Expected 3- or 4-tuple example, got length {len(example)}")

    prompt = str(
        example.get("prompt")
        or example.get("user_prompt")
        or example.get("query")
        or ""
    )
    candidate = str(
        example.get("candidate")
        or example.get("response")
        or example.get("patch")
        or example.get("completion")
        or example.get("output")
        or ""
    )
    if "ground_truth_passed" in example:
        passed = bool(example["ground_truth_passed"])
    else:
        passed = bool(example.get("passed", False))
    hits = int(example.get("handbook_hits", 0) or 0)
    return prompt, candidate, passed, hits


def _kappa_from_counts(tp: int, tn: int, fp: int, fn: int) -> float:
    n = tp + tn + fp + fn
    if n == 0:
        return 0.0
    po = (tp + tn) / n
    pe = ((tp + fn) * (tp + fp) + (tn + fp) * (tn + fn)) / (n * n)
    denom = 1.0 - pe
    if abs(denom) < 1e-15:
        return 1.0 if abs(1.0 - po) < 1e-15 else 0.0
    kappa = (po - pe) / denom
    return max(-1.0, min(1.0, float(kappa)))


class JudgeHarnessOptimizer:
    """Optimize a ``WorldModelCritic`` judge harness (threshold + surprise penalty).

    Given a critic and a dev split of verified examples, searches for the
    decision threshold ``tau`` and epistemic surprise weight ``lambda`` in the
    rule::

        predicted_pass = (pass_prob - lambda * epistemic_surprise) >= tau

    to maximize Cohen's kappa on the dev split, and evaluates the tuned harness
    on a locked held-out split without peeking at locked labels.
    """

    def __init__(
        self,
        *,
        default_threshold: float = 0.5,
        default_surprise_weight: float = 0.25,
        surprise_weight_grid: Sequence[float] | None = None,
    ) -> None:
        self.default_threshold = float(default_threshold)
        self.default_surprise_weight = float(default_surprise_weight)
        if surprise_weight_grid is not None:
            weights = [float(w) for w in surprise_weight_grid]
        else:
            weights = [round(i * 0.05, 4) for i in range(0, 31)]  # 0.00 .. 1.50
        if self.default_surprise_weight not in weights:
            weights.append(self.default_surprise_weight)
        self.surprise_weight_grid: tuple[float, ...] = tuple(sorted(set(weights)))

    @staticmethod
    def _predict_split(
        critic: WorldModelCritic,
        examples: Sequence[dict[str, Any] | tuple[Any, ...]],
    ) -> tuple[list[float], list[float], list[bool]]:
        pass_probs: list[float] = []
        surprises: list[float] = []
        labels: list[bool] = []
        for ex in examples:
            prompt, candidate, passed, hits = _extract_example(ex)
            pred = critic.predict(prompt, candidate, handbook_hits=hits)
            pass_probs.append(float(pred.pass_prob))
            surprises.append(float(pred.epistemic_surprise))
            labels.append(bool(passed))
        return pass_probs, surprises, labels

    @staticmethod
    def _eval_harness(
        pass_probs: Sequence[float],
        surprises: Sequence[float],
        labels: Sequence[bool],
        *,
        threshold: float,
        surprise_weight: float,
    ) -> float:
        preds = [
            (p - surprise_weight * e) >= threshold
            for p, e in zip(pass_probs, surprises)
        ]
        return cohens_kappa(labels, preds)

    @staticmethod
    def predict_passed(
        critic: WorldModelCritic,
        prompt: str,
        candidate: str,
        *,
        threshold: float,
        surprise_weight: float,
        handbook_hits: int = 0,
    ) -> bool:
        """Apply a tuned ``(threshold, surprise_weight)`` judge harness."""
        pred = critic.predict(prompt, candidate, handbook_hits=handbook_hits)
        return (pred.pass_prob - surprise_weight * pred.epistemic_surprise) >= threshold

    def optimize(
        self,
        critic: WorldModelCritic,
        dev_examples: Sequence[dict[str, Any] | tuple[Any, ...]],
        locked_examples: Sequence[dict[str, Any] | tuple[Any, ...]],
    ) -> dict[str, float | bool]:
        """Tune ``(threshold, surprise_weight)`` on dev and evaluate on locked split."""
        dev_p, dev_e, dev_y = self._predict_split(critic, dev_examples)
        lock_p, lock_e, lock_y = self._predict_split(critic, locked_examples)

        dev_kappa_before = self._eval_harness(
            dev_p,
            dev_e,
            dev_y,
            threshold=self.default_threshold,
            surprise_weight=self.default_surprise_weight,
        )
        locked_kappa_before = self._eval_harness(
            lock_p,
            lock_e,
            lock_y,
            threshold=self.default_threshold,
            surprise_weight=self.default_surprise_weight,
        )

        best_tau = self.default_threshold
        best_lam = self.default_surprise_weight
        best_kappa = dev_kappa_before
        best_acc = (
            sum(
                ((p - best_lam * e) >= best_tau) == y
                for p, e, y in zip(dev_p, dev_e, dev_y)
            )
            / len(dev_y)
            if dev_y
            else 0.0
        )
        best_dist = 0.0

        n_dev = len(dev_y)
        if n_dev > 0:
            total_pos = sum(1 for y in dev_y if y)
            total_neg = n_dev - total_pos

            def _maybe_update(cand_tau: float, cand_lam: float, tp: int, tn: int, fp: int, fn: int) -> None:
                nonlocal best_tau, best_lam, best_kappa, best_acc, best_dist
                k = _kappa_from_counts(tp, tn, fp, fn)
                acc = (tp + tn) / n_dev
                dist = (cand_tau - self.default_threshold) ** 2 + (
                    cand_lam - self.default_surprise_weight
                ) ** 2
                if (
                    k > best_kappa + 1e-12
                    or (abs(k - best_kappa) <= 1e-12 and acc > best_acc + 1e-12)
                    or (
                        abs(k - best_kappa) <= 1e-12
                        and abs(acc - best_acc) <= 1e-12
                        and dist < best_dist - 1e-12
                    )
                ):
                    best_tau = float(cand_tau)
                    best_lam = float(cand_lam)
                    best_kappa = float(k)
                    best_acc = float(acc)
                    best_dist = float(dist)

            for lam in self.surprise_weight_grid:
                pairs = sorted(
                    ((p - lam * e, y) for p, e, y in zip(dev_p, dev_e, dev_y)),
                    key=lambda item: item[0],
                )
                # Sweep threshold from below min score to above max score.
                # At split index idx, items [0..idx-1] are predicted False and
                # items [idx..n_dev-1] are predicted True.
                tp = total_pos
                fp = total_neg
                tn = 0
                fn = 0

                # Threshold strictly below min score (all predicted True)
                _maybe_update(pairs[0][0] - 1e-6, lam, tp, tn, fp, fn)

                i = 0
                while i < n_dev:
                    score_i = pairs[i][0]
                    # Advance across all tied scores simultaneously
                    j = i
                    while j < n_dev and pairs[j][0] == score_i:
                        if pairs[j][1]:
                            tp -= 1
                            fn += 1
                        else:
                            fp -= 1
                            tn += 1
                        j += 1

                    if j < n_dev:
                        mid_tau = 0.5 * (score_i + pairs[j][0])
                    else:
                        mid_tau = score_i + 1e-6
                    _maybe_update(mid_tau, lam, tp, tn, fp, fn)
                    i = j

        dev_kappa_after = self._eval_harness(
            dev_p,
            dev_e,
            dev_y,
            threshold=best_tau,
            surprise_weight=best_lam,
        )
        locked_kappa_after = self._eval_harness(
            lock_p,
            lock_e,
            lock_y,
            threshold=best_tau,
            surprise_weight=best_lam,
        )

        return {
            "best_threshold": float(best_tau),
            "best_surprise_weight": float(best_lam),
            "dev_kappa_before": float(dev_kappa_before),
            "dev_kappa_after": float(dev_kappa_after),
            "locked_kappa_before": float(locked_kappa_before),
            "locked_kappa_after": float(locked_kappa_after),
            "improved_on_locked": bool(locked_kappa_after > locked_kappa_before + 1e-12),
        }

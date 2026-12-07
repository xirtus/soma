# SPDX-License-Identifier: GPL-3.0-or-later
"""TT-RSI (arXiv:2611.30965) & OpenRSI 4-Operator Dual-Loop (pure NumPy + stdlib).

Implements two complementary recursive self-improvement loops at test time:

1. **TT-RSI (Label-Free In-Context + In-Weight Test-Time RSI)**:
   - ``InContextRefiner``: Sequential reasoning refinement over
     ``t = 0 .. T - 1`` passing ``(prompt, prev_trace, diagnostic_feedback)``
     into ``generate_fn``, tracking token budget, convergence, and early-exit
     when confidence or a verifier passes.
   - ``InWeightSelfDistiller``: Label-free on-policy self-distillation (SDFT)
     distilling successful sequential refinements into a low-rank adapter
     ``A @ B`` on a linear/softmax head by minimizing
     ``L_SDFT = NLL_theta(y_refined | x) + beta * KL(pi_theta(.|x) || pi_ref(.|x))``
     with a strict trust-region KL cap (``max_kl``). Any step violating
     ``kl > max_kl`` triggers an atomic rollback restoring bit-exact weights.
   - ``TestTimeRsiLoop``: Alternates ``InContextRefiner -> InWeightSelfDistiller``
     across test-time tasks, tracking token budget vs. accuracy and exposing
     ``compare_against_self_consistency(...)``.

2. **OpenRSI Dual-Loop (4 Atomic OpenMLE Operators)**:
   - ``OpenRsiOperator = Literal["draft", "improve", "debug", "crossover"]``
   - ``OpenRsiDualLoop``: Inner loop applies the 4 operators against a
     verifier callback to evolve code/harness candidates; outer loop inspects
     trajectory history (``wins``, ``failures``, ``operator_yield``) and
     updates ``HarnessState`` operator weights via multiplicative weights or
     UCB while logging auditable, falsifiable receipts.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import math
import re
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

OpenRsiOperator = Literal["draft", "improve", "debug", "crossover"]
OPEN_RSI_OPERATORS: tuple[OpenRsiOperator, ...] = ("draft", "improve", "debug", "crossover")

_ANSWER_RE = re.compile(r"(?:^|\n)\s*ANSWER\s*:\s*(.+?)\s*(?:$|\n)", re.IGNORECASE)


def _default_extract_answer(trace: str) -> str:
    """Extract a canonical answer string from a reasoning trace."""
    text = trace.strip()
    if not text:
        return ""
    match = _ANSWER_RE.search(text)
    if match:
        return match.group(1).strip()
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return lines[-1] if lines else text


def _call_verifier(
    verifier_fn: Callable[..., Any],
    prompt: str,
    trace: str,
) -> tuple[bool, str]:
    """Invoke a verifier supporting either ``(prompt, trace)`` or ``(trace,)``."""
    try:
        sig = inspect.signature(verifier_fn)
        positional = [
            p
            for p in sig.parameters.values()
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values())
        if has_varargs or len(positional) >= 2:
            raw = verifier_fn(prompt, trace)
        else:
            raw = verifier_fn(trace)
    except (ValueError, TypeError):
        raw = verifier_fn(prompt, trace)

    if isinstance(raw, tuple):
        passed = bool(raw[0])
        feedback = str(raw[1]) if len(raw) > 1 and raw[1] is not None else ""
        return passed, feedback
    if isinstance(raw, dict):
        passed = bool(raw.get("passed", raw.get("ok", False)))
        feedback = str(raw.get("diagnostics", raw.get("feedback", "")))
        return passed, feedback
    return bool(raw), ""


def _log_softmax(logits: np.ndarray) -> np.ndarray:
    """Numerically bounded log-softmax along the last axis."""
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    log_sum_exp = np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
    return shifted - log_sum_exp


def _sha256_json(payload: dict[str, Any]) -> str:
    """Compute a deterministic SHA-256 digest over canonical JSON."""
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


# ---------------------------------------------------------------------------
# 1. InContextRefiner
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RefinementStep:
    """Single sequential reasoning iteration inside ``InContextRefiner``."""

    step: int
    trace: str
    answer: str
    confidence: float
    tokens: int
    cumulative_tokens: int
    diagnostic_feedback: str | None = None
    verified: bool | None = None


@dataclass(frozen=True)
class RefinementResult:
    """Outcome of a sequential ``InContextRefiner.refine`` trajectory."""

    prompt: str
    final_trace: str
    final_answer: str
    confidence: float
    steps_taken: int
    tokens_used: int
    token_budget: int | None
    converged: bool
    verified: bool
    early_exit_reason: str
    history: tuple[RefinementStep, ...]


class InContextRefiner:
    """Sequential in-context reasoning refiner (TT-RSI Phase 1).

    At each step ``t = 0 .. T - 1``, invokes
    ``generate_fn(prompt, prev_trace, diagnostic_feedback)``, inspects
    verification/convergence signals, and exits early once verified, converged,
    or bounded by ``token_budget``.
    """

    def __init__(
        self,
        *,
        max_steps: int = 5,
        token_budget: int | None = None,
        confidence_threshold: float = 0.9,
        convergence_patience: int = 2,
        confidence_tol: float = 1e-3,
        extract_answer_fn: Callable[[str], str] | None = None,
        diagnostic_fn: Callable[[str, str, int], str | None] | None = None,
        verifier_fn: Callable[..., Any] | None = None,
    ) -> None:
        if max_steps < 1:
            raise ValueError("max_steps must be >= 1")
        if token_budget is not None and token_budget < 1:
            raise ValueError("token_budget must be >= 1 when specified")
        if convergence_patience < 1:
            raise ValueError("convergence_patience must be >= 1")

        self.max_steps = int(max_steps)
        self.token_budget = token_budget
        self.confidence_threshold = float(confidence_threshold)
        self.convergence_patience = int(convergence_patience)
        self.confidence_tol = float(confidence_tol)
        self.extract_answer_fn = extract_answer_fn or _default_extract_answer
        self.diagnostic_fn = diagnostic_fn
        self.verifier_fn = verifier_fn

    def _normalize_output(self, raw: Any) -> tuple[str, str, float, int, str | None]:
        """Normalize diverse ``generate_fn`` outputs into canonical fields."""
        if isinstance(raw, Mapping):
            trace = str(raw.get("trace", raw.get("output", raw.get("answer", ""))))
            ans_raw = raw.get("answer")
            answer = str(ans_raw).strip() if ans_raw is not None else self.extract_answer_fn(trace)
            confidence = float(raw.get("confidence", 0.5))
            tokens = int(raw.get("tokens", max(1, len(trace.split()))))
            diag = raw.get("diagnostic_feedback", raw.get("feedback"))
            return trace, answer, min(1.0, max(0.0, confidence)), max(0, tokens), (str(diag) if diag else None)

        if isinstance(raw, tuple):
            if len(raw) == 2:
                trace = str(raw[0])
                confidence = float(raw[1])
                answer = self.extract_answer_fn(trace)
                tokens = max(1, len(trace.split()))
            elif len(raw) == 3:
                trace = str(raw[0])
                confidence = float(raw[1])
                tokens = int(raw[2])
                answer = self.extract_answer_fn(trace)
            elif len(raw) >= 4:
                trace = str(raw[0])
                answer = str(raw[1]).strip()
                confidence = float(raw[2])
                tokens = int(raw[3])
            else:
                trace = str(raw[0]) if raw else ""
                answer = self.extract_answer_fn(trace)
                confidence = 0.5
                tokens = max(1, len(trace.split()))
            return trace, answer, min(1.0, max(0.0, confidence)), max(0, tokens), None

        trace = str(raw)
        answer = self.extract_answer_fn(trace)
        tokens = max(1, len(trace.split()))
        return trace, answer, 0.5, tokens, None

    def refine(
        self,
        prompt: str,
        generate_fn: Callable[[str, str | None, str | None], Any],
        *,
        token_budget: int | None = None,
        verifier_fn: Callable[..., Any] | None = None,
        diagnostic_fn: Callable[[str, str, int], str | None] | None = None,
    ) -> RefinementResult:
        """Run sequential refinement up to ``max_steps`` or ``token_budget``."""
        budget = self.token_budget if token_budget is None else token_budget
        active_verifier = verifier_fn if verifier_fn is not None else self.verifier_fn
        active_diagnostic = diagnostic_fn if diagnostic_fn is not None else self.diagnostic_fn

        history: list[RefinementStep] = []
        prev_trace: str | None = None
        diagnostic_feedback: str | None = None
        tokens_used = 0
        same_answer_streak = 0
        prev_answer: str | None = None
        prev_confidence = 0.0
        converged = False
        final_verified = False
        early_exit_reason = "max_steps_reached"

        for step in range(self.max_steps):
            if budget is not None and tokens_used >= budget and step > 0:
                early_exit_reason = "token_budget_exhausted"
                break

            raw = generate_fn(prompt, prev_trace, diagnostic_feedback)
            trace, answer, confidence, step_tokens, step_diag = self._normalize_output(raw)
            tokens_used += step_tokens

            verified_flag: bool | None = None
            verifier_feedback = ""
            if active_verifier is not None:
                verified_flag, verifier_feedback = _call_verifier(active_verifier, prompt, trace)
                final_verified = verified_flag

            if answer == prev_answer and step > 0:
                same_answer_streak += 1
            else:
                same_answer_streak = 1

            next_feedback: str | None = None
            if not (verified_flag is True):
                if active_diagnostic is not None:
                    next_feedback = active_diagnostic(prompt, trace, step)
                elif verifier_feedback:
                    next_feedback = verifier_feedback
                elif step_diag:
                    next_feedback = step_diag
                else:
                    next_feedback = (
                        f"Self-audit step {step}: re-check intermediate steps and edge cases "
                        f"for candidate answer '{answer}' (confidence={confidence:.2f})."
                    )

            history.append(
                RefinementStep(
                    step=step,
                    trace=trace,
                    answer=answer,
                    confidence=confidence,
                    tokens=step_tokens,
                    cumulative_tokens=tokens_used,
                    diagnostic_feedback=next_feedback,
                    verified=verified_flag,
                )
            )

            # Check early-exit triggers in priority order.
            if verified_flag is True:
                converged = True
                early_exit_reason = "verifier_passed"
                break

            if active_verifier is None and confidence >= self.confidence_threshold:
                converged = True
                early_exit_reason = "confidence_converged"
                break

            if (
                active_verifier is None
                and self.convergence_patience > 1
                and same_answer_streak >= self.convergence_patience
                and abs(confidence - prev_confidence) <= self.confidence_tol
            ):
                converged = True
                early_exit_reason = "answer_converged"
                break

            if budget is not None and tokens_used >= budget:
                early_exit_reason = "token_budget_exhausted"
                break

            prev_trace = trace
            prev_answer = answer
            prev_confidence = confidence
            diagnostic_feedback = next_feedback

        last = history[-1]
        return RefinementResult(
            prompt=prompt,
            final_trace=last.trace,
            final_answer=last.answer,
            confidence=last.confidence,
            steps_taken=len(history),
            tokens_used=tokens_used,
            token_budget=budget,
            converged=converged,
            verified=final_verified,
            early_exit_reason=early_exit_reason,
            history=tuple(history),
        )

    def majority_vote_self_consistency(
        self,
        prompt: str,
        generate_fn: Callable[[str, str | None, str | None], Any],
        *,
        num_samples: int = 5,
        token_budget: int | None = None,
    ) -> dict[str, Any]:
        """Run independent parallel draws (t=0) and take majority vote."""
        if num_samples < 1:
            raise ValueError("num_samples must be >= 1")

        votes: Counter[str] = Counter()
        samples: list[dict[str, Any]] = []
        tokens_used = 0

        for idx in range(num_samples):
            if token_budget is not None and tokens_used >= token_budget and idx > 0:
                break
            raw = generate_fn(prompt, None, None)
            trace, answer, confidence, step_tokens, _ = self._normalize_output(raw)
            tokens_used += step_tokens
            votes[answer] += 1
            samples.append(
                {
                    "sample": idx,
                    "trace": trace,
                    "answer": answer,
                    "confidence": confidence,
                    "tokens": step_tokens,
                }
            )

        majority_answer, majority_count = votes.most_common(1)[0]
        return {
            "answer": majority_answer,
            "vote_count": majority_count,
            "total_samples": len(samples),
            "tokens_used": tokens_used,
            "vote_distribution": dict(votes),
            "samples": samples,
        }


# ---------------------------------------------------------------------------
# 2. InWeightSelfDistiller (SDFT with Trust-Region KL Cap + Atomic Rollback)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DistillationReceipt:
    """Auditable receipt for an ``InWeightSelfDistiller`` update attempt."""

    applied: bool
    rolled_back: bool
    reason: str
    steps_completed: int
    nll_before: float
    nll_after: float
    kl_before: float
    kl_after: float
    kl_attempted: float
    loss_before: float
    loss_after: float
    target_log_prob_before: float
    target_log_prob_after: float
    max_kl: float
    beta: float
    lr: float
    receipt_hash: str


class InWeightSelfDistiller:
    """Label-free on-policy self-distiller (SDFT-style) on a low-rank adapter.

    Maintains a frozen base linear/softmax head ``(W_base, b_base)`` and a
    trainable low-rank adapter ``delta_W = scale * (A @ B)``, minimizing:

        L_SDFT = NLL_theta(y_refined | x) + beta * KL(pi_theta(.|x) || pi_ref(.|x))

    Before updating, weights are snapshotted. If any step violates the
    trust-region bound ``kl > max_kl`` (or produces non-finite values), an
    atomic rollback restores bit-exact adapter weights ``(A, B)``.
    """

    def __init__(
        self,
        d_in: int,
        n_classes: int,
        *,
        rank: int = 4,
        alpha: float | None = None,
        beta: float = 0.1,
        max_kl: float = 0.05,
        lr: float = 0.05,
        init_std: float = 0.05,
        seed: int = 0,
        W_base: np.ndarray | None = None,
        b_base: np.ndarray | None = None,
    ) -> None:
        if d_in < 1 or n_classes < 2:
            raise ValueError("d_in must be >= 1 and n_classes must be >= 2")
        if rank < 1:
            raise ValueError("rank must be >= 1")
        if beta < 0.0 or max_kl <= 0.0 or lr <= 0.0:
            raise ValueError("beta >= 0, max_kl > 0, and lr > 0 are required")

        self.d_in = int(d_in)
        self.n_classes = int(n_classes)
        self.rank = int(rank)
        self.alpha = float(rank if alpha is None else alpha)
        self.scale = self.alpha / float(self.rank)
        self.beta = float(beta)
        self.max_kl = float(max_kl)
        self.lr = float(lr)

        rng = np.random.default_rng(seed)
        if W_base is None:
            self.W_base = rng.normal(0.0, 0.2, size=(self.d_in, self.n_classes)).astype(np.float64)
        else:
            w_arr = np.asarray(W_base, dtype=np.float64)
            if w_arr.shape != (self.d_in, self.n_classes):
                raise ValueError(f"W_base shape {w_arr.shape} != {(self.d_in, self.n_classes)}")
            self.W_base = w_arr.copy()

        if b_base is None:
            self.b_base = np.zeros(self.n_classes, dtype=np.float64)
        else:
            b_arr = np.asarray(b_base, dtype=np.float64)
            if b_arr.shape != (self.n_classes,):
                raise ValueError(f"b_base shape {b_arr.shape} != {(self.n_classes,)}")
            self.b_base = b_arr.copy()

        # Classic LoRA initialization: A ~ N(0, init_std), B = 0 -> initial delta_W == 0.
        self.A = rng.normal(0.0, init_std, size=(self.d_in, self.rank)).astype(np.float64)
        self.B = np.zeros((self.rank, self.n_classes), dtype=np.float64)
        self.receipts: list[DistillationReceipt] = []

    def _as_batch(self, x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[None, :]
        if arr.ndim != 2 or arr.shape[1] != self.d_in:
            raise ValueError(f"Expected features of shape (N, {self.d_in}) or ({self.d_in},), got {arr.shape}")
        return arr

    def _as_targets(self, y_refined: np.ndarray | Sequence[int] | int, batch_size: int) -> np.ndarray:
        if isinstance(y_refined, (int, np.integer)):
            targets = np.full(batch_size, int(y_refined), dtype=np.int64)
        else:
            targets = np.asarray(y_refined, dtype=np.int64).reshape(-1)
        if targets.shape[0] != batch_size:
            raise ValueError(f"Target count {targets.shape[0]} != batch size {batch_size}")
        if np.any((targets < 0) | (targets >= self.n_classes)):
            raise ValueError(f"Target class indices must lie in [0, {self.n_classes - 1}]")
        return targets

    def effective_weights(self) -> np.ndarray:
        """Return ``W_base + scale * (A @ B)``."""
        return self.W_base + self.scale * (self.A @ self.B)

    def ref_logits(self, x: np.ndarray) -> np.ndarray:
        """Compute logits under the frozen reference head ``pi_ref``."""
        xb = self._as_batch(x)
        return xb @ self.W_base + self.b_base

    def logits(self, x: np.ndarray) -> np.ndarray:
        """Compute logits under the adapted head ``pi_theta``."""
        xb = self._as_batch(x)
        return xb @ self.effective_weights() + self.b_base

    def log_probs(self, x: np.ndarray) -> np.ndarray:
        """Compute ``log pi_theta(. | x)``."""
        return _log_softmax(self.logits(x))

    def probs(self, x: np.ndarray) -> np.ndarray:
        """Compute ``pi_theta(. | x)``."""
        return np.exp(self.log_probs(x))

    def ref_log_probs(self, x: np.ndarray) -> np.ndarray:
        """Compute ``log pi_ref(. | x)``."""
        return _log_softmax(self.ref_logits(x))

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Return argmax class predictions under ``pi_theta``."""
        return np.argmax(self.logits(x), axis=-1)

    def target_log_prob(self, x: np.ndarray, y_refined: np.ndarray | Sequence[int] | int) -> float:
        """Return mean log-probability assigned to ``y_refined``."""
        xb = self._as_batch(x)
        targets = self._as_targets(y_refined, xb.shape[0])
        lp = self.log_probs(xb)
        return float(np.mean(lp[np.arange(xb.shape[0]), targets]))

    def kl_divergence(self, x: np.ndarray) -> float:
        """Compute mean ``KL(pi_theta(.|x) || pi_ref(.|x))`` over the batch."""
        xb = self._as_batch(x)
        log_p = self.log_probs(xb)
        log_p_ref = self.ref_log_probs(xb)
        p = np.exp(log_p)
        kl = np.sum(p * (log_p - log_p_ref), axis=-1)
        return float(np.mean(np.maximum(0.0, kl)))

    def sdft_loss(
        self,
        x: np.ndarray,
        y_refined: np.ndarray | Sequence[int] | int,
        *,
        beta: float | None = None,
    ) -> tuple[float, float, float]:
        """Compute ``(L_SDFT, NLL, KL)`` for ``(x, y_refined)``."""
        cur_beta = self.beta if beta is None else float(beta)
        xb = self._as_batch(x)
        targets = self._as_targets(y_refined, xb.shape[0])
        log_p = self.log_probs(xb)
        log_p_ref = self.ref_log_probs(xb)
        p = np.exp(log_p)
        nll = float(-np.mean(log_p[np.arange(xb.shape[0]), targets]))
        kl = float(np.mean(np.maximum(0.0, np.sum(p * (log_p - log_p_ref), axis=-1))))
        return nll + cur_beta * kl, nll, kl

    def snapshot(self) -> tuple[np.ndarray, np.ndarray]:
        """Return a bit-exact copy of the low-rank adapter matrices ``(A, B)``."""
        return self.A.copy(), self.B.copy()

    def restore(self, snap: tuple[np.ndarray, np.ndarray]) -> None:
        """Atomically restore ``(A, B)`` from a snapshot."""
        snap_a, snap_b = snap
        self.A = snap_a.copy()
        self.B = snap_b.copy()

    def distill(
        self,
        x: np.ndarray,
        y_refined: np.ndarray | Sequence[int] | int,
        *,
        lr: float | None = None,
        beta: float | None = None,
        max_kl: float | None = None,
        steps: int = 1,
        atomic_round: bool = False,
    ) -> DistillationReceipt:
        """Run SDFT updates bounded by ``kl <= max_kl`` with atomic rollback.

        Args:
            x: Feature matrix ``(N, d_in)`` or single vector ``(d_in,)``.
            y_refined: Label-free target class index/indices produced by
                sequential refinement.
            lr: Optional learning rate override.
            beta: Optional KL regularization weight override.
            max_kl: Optional trust-region KL cap override.
            steps: Number of gradient steps to attempt.
            atomic_round: When True, if any step in a multi-step call violates
                ``max_kl``, roll back the entire call; when False (default),
                roll back the violating step to its pre-step bit-exact snapshot
                and keep prior valid steps.
        """
        if steps < 1:
            raise ValueError("steps must be >= 1")
        cur_lr = self.lr if lr is None else float(lr)
        cur_beta = self.beta if beta is None else float(beta)
        cur_max_kl = self.max_kl if max_kl is None else float(max_kl)

        xb = self._as_batch(x)
        n = xb.shape[0]
        targets = self._as_targets(y_refined, n)

        round_snap = self.snapshot()
        loss_before, nll_before, kl_before = self.sdft_loss(xb, targets, beta=cur_beta)
        tlp_before = self.target_log_prob(xb, targets)

        one_hot = np.zeros((n, self.n_classes), dtype=np.float64)
        one_hot[np.arange(n), targets] = 1.0

        steps_completed = 0
        rolled_back = False
        reason = "accepted"
        kl_attempted = kl_before

        for _ in range(steps):
            step_snap = self.snapshot()

            log_p = self.log_probs(xb)
            log_p_ref = self.ref_log_probs(xb)
            p = np.exp(log_p)
            kl_vec = np.sum(p * (log_p - log_p_ref), axis=-1)

            # Analytical gradient of L_SDFT w.r.t. logits z:
            # d(NLL)/dz = p - e_y
            # d(KL(p||p_ref))/dz = p * ((log p - log p_ref) - KL(p||p_ref))
            grad_z = ((p - one_hot) + cur_beta * p * ((log_p - log_p_ref) - kl_vec[:, None])) / float(n)
            if not np.all(np.isfinite(grad_z)):
                self.restore(round_snap if atomic_round else step_snap)
                rolled_back = True
                reason = "non_finite_gradient"
                kl_attempted = float("inf")
                break

            grad_w_delta = xb.T @ grad_z
            grad_a = self.scale * (grad_w_delta @ self.B.T)
            grad_b = self.scale * (self.A.T @ grad_w_delta)

            self.A = self.A - cur_lr * grad_a
            self.B = self.B - cur_lr * grad_b

            if not (np.all(np.isfinite(self.A)) and np.all(np.isfinite(self.B))):
                self.restore(round_snap if atomic_round else step_snap)
                rolled_back = True
                reason = "non_finite_weights"
                kl_attempted = float("inf")
                break

            kl_post = self.kl_divergence(xb)
            kl_attempted = kl_post
            if not math.isfinite(kl_post) or kl_post > cur_max_kl:
                self.restore(round_snap if atomic_round else step_snap)
                rolled_back = True
                reason = "kl_trust_region_exceeded"
                if atomic_round:
                    steps_completed = 0
                break

            steps_completed += 1

        loss_after, nll_after, kl_after = self.sdft_loss(xb, targets, beta=cur_beta)
        tlp_after = self.target_log_prob(xb, targets)
        applied = steps_completed > 0

        payload = {
            "applied": applied,
            "rolled_back": rolled_back,
            "reason": reason,
            "steps_completed": steps_completed,
            "kl_after": round(kl_after, 10),
            "kl_attempted": round(kl_attempted, 10) if math.isfinite(kl_attempted) else "inf",
            "tlp_before": round(tlp_before, 10),
            "tlp_after": round(tlp_after, 10),
        }
        receipt = DistillationReceipt(
            applied=applied,
            rolled_back=rolled_back,
            reason=reason,
            steps_completed=steps_completed,
            nll_before=nll_before,
            nll_after=nll_after,
            kl_before=kl_before,
            kl_after=kl_after,
            kl_attempted=kl_attempted,
            loss_before=loss_before,
            loss_after=loss_after,
            target_log_prob_before=tlp_before,
            target_log_prob_after=tlp_after,
            max_kl=cur_max_kl,
            beta=cur_beta,
            lr=cur_lr,
            receipt_hash=_sha256_json(payload),
        )
        self.receipts.append(receipt)
        return receipt


# ---------------------------------------------------------------------------
# 3. TestTimeRsiLoop (Alternating In-Context + In-Weight TT-RSI)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TestTimeStepRecord:
    """Per-task telemetry record for ``TestTimeRsiLoop``."""

    __test__ = False

    step: int
    task_id: str
    refined_answer: str
    confidence: float
    verified: bool
    early_exit_reason: str
    tokens_used: int
    cumulative_tokens: int
    distilled: bool
    distill_receipt: DistillationReceipt | None
    correct: bool | None
    running_accuracy: float | None
    distiller_pred: int | None
    distiller_pred_correct: bool | None


@dataclass(frozen=True)
class SelfConsistencyComparison:
    """Comparison summary between TT-RSI and majority-vote Self-Consistency."""

    num_tasks: int
    tt_rsi_accuracy: float
    self_consistency_accuracy: float
    accuracy_delta: float
    tt_rsi_tokens: int
    self_consistency_tokens: int
    tt_rsi_wins: int
    self_consistency_wins: int
    ties: int
    per_task: tuple[dict[str, Any], ...]


class TestTimeRsiLoop:
    """Alternates ``InContextRefiner -> InWeightSelfDistiller`` at test time.

    Distillation is strictly label-free: ``InWeightSelfDistiller`` only ever
    receives the refined prediction ``y_refined`` produced by
    ``InContextRefiner``, never any ground-truth ``oracle_answer``. Optional
    ``oracle_answer`` values are used solely for accuracy telemetry.
    """

    __test__ = False

    def __init__(
        self,
        refiner: InContextRefiner,
        distiller: InWeightSelfDistiller,
        *,
        label_to_id: Mapping[str, int] | None = None,
        answer_to_class_fn: Callable[[str], int | None] | None = None,
        distill_confidence_threshold: float = 0.7,
        distill_steps: int = 1,
    ) -> None:
        self.refiner = refiner
        self.distiller = distiller
        self.label_to_id: dict[str, int] = dict(label_to_id) if label_to_id is not None else {}
        self.answer_to_class_fn = answer_to_class_fn
        self.distill_confidence_threshold = float(distill_confidence_threshold)
        self.distill_steps = int(distill_steps)

        self.history: list[TestTimeStepRecord] = []
        self.cumulative_tokens = 0
        self._evaluated_count = 0
        self._correct_count = 0

    def _resolve_class_id(self, answer: str) -> int | None:
        if self.answer_to_class_fn is not None:
            cid = self.answer_to_class_fn(answer)
            if cid is not None and 0 <= cid < self.distiller.n_classes:
                return int(cid)
            return None
        if answer in self.label_to_id:
            cid = self.label_to_id[answer]
            return cid if 0 <= cid < self.distiller.n_classes else None
        if len(self.label_to_id) < self.distiller.n_classes:
            cid = len(self.label_to_id)
            self.label_to_id[answer] = cid
            return cid
        return None

    def run_step(
        self,
        task_id: str,
        prompt: str,
        features: np.ndarray,
        generate_fn: Callable[[str, str | None, str | None], Any],
        *,
        verifier_fn: Callable[..., Any] | None = None,
        oracle_answer: str | None = None,
        eval_fn: Callable[[str, str], bool] | None = None,
    ) -> TestTimeStepRecord:
        """Execute one TT-RSI cycle: refine in-context, then distill in-weight."""
        step_idx = len(self.history)
        ref_result = self.refiner.refine(prompt, generate_fn, verifier_fn=verifier_fn)
        self.cumulative_tokens += ref_result.tokens_used

        distilled = False
        receipt: DistillationReceipt | None = None
        should_distill = ref_result.verified or (
            ref_result.confidence >= self.distill_confidence_threshold
        )
        target_cid = self._resolve_class_id(ref_result.final_answer) if should_distill else None

        if should_distill and target_cid is not None:
            receipt = self.distiller.distill(
                features,
                target_cid,
                steps=self.distill_steps,
            )
            distilled = receipt.applied

        distiller_pred = int(self.distiller.predict(features)[0])

        correct: bool | None = None
        running_accuracy: float | None = None
        distiller_pred_correct: bool | None = None
        if oracle_answer is not None:
            correct = (
                eval_fn(ref_result.final_answer, oracle_answer)
                if eval_fn is not None
                else (ref_result.final_answer == oracle_answer)
            )
            self._evaluated_count += 1
            if correct:
                self._correct_count += 1
            running_accuracy = self._correct_count / float(self._evaluated_count)

            oracle_cid = self.label_to_id.get(oracle_answer)
            if oracle_cid is None and self.answer_to_class_fn is not None:
                oracle_cid = self.answer_to_class_fn(oracle_answer)
            if oracle_cid is not None:
                distiller_pred_correct = distiller_pred == oracle_cid

        record = TestTimeStepRecord(
            step=step_idx,
            task_id=task_id,
            refined_answer=ref_result.final_answer,
            confidence=ref_result.confidence,
            verified=ref_result.verified,
            early_exit_reason=ref_result.early_exit_reason,
            tokens_used=ref_result.tokens_used,
            cumulative_tokens=self.cumulative_tokens,
            distilled=distilled,
            distill_receipt=receipt,
            correct=correct,
            running_accuracy=running_accuracy,
            distiller_pred=distiller_pred,
            distiller_pred_correct=distiller_pred_correct,
        )
        self.history.append(record)
        return record

    def run_stream(
        self,
        tasks: Sequence[Mapping[str, Any]],
        generate_fn: Callable[[str, str | None, str | None], Any],
        *,
        verifier_fn: Callable[..., Any] | None = None,
        eval_fn: Callable[[str, str], bool] | None = None,
    ) -> list[TestTimeStepRecord]:
        """Run ``run_step`` over a sequence of task dictionaries."""
        records: list[TestTimeStepRecord] = []
        for idx, task in enumerate(tasks):
            records.append(
                self.run_step(
                    task_id=str(task.get("task_id", f"task-{idx}")),
                    prompt=str(task["prompt"]),
                    features=np.asarray(task["features"], dtype=np.float64),
                    generate_fn=generate_fn,
                    verifier_fn=verifier_fn,
                    oracle_answer=task.get("oracle_answer"),
                    eval_fn=eval_fn,
                )
            )
        return records

    def token_accuracy_curve(self) -> list[tuple[int, float]]:
        """Return ``[(cumulative_tokens, running_accuracy), ...]`` for evaluated tasks."""
        return [
            (rec.cumulative_tokens, rec.running_accuracy)
            for rec in self.history
            if rec.running_accuracy is not None
        ]

    def compare_against_self_consistency(
        self,
        tasks: Sequence[Mapping[str, Any]],
        generate_fn: Callable[[str, str | None, str | None], Any],
        *,
        sc_samples: int = 5,
        verifier_fn: Callable[..., Any] | None = None,
        eval_fn: Callable[[str, str], bool] | None = None,
    ) -> SelfConsistencyComparison:
        """Benchmark TT-RSI against majority-vote Self-Consistency on ``tasks``.

        Each task dict must contain ``"prompt"``, ``"features"``, and
        ``"oracle_answer"`` (used strictly for post-hoc evaluation).
        """
        if not tasks:
            raise ValueError("tasks must be non-empty")

        tt_correct = 0
        sc_correct = 0
        tt_tokens = 0
        sc_tokens = 0
        tt_wins = 0
        sc_wins = 0
        ties = 0
        per_task: list[dict[str, Any]] = []

        for idx, task in enumerate(tasks):
            task_id = str(task.get("task_id", f"task-{idx}"))
            prompt = str(task["prompt"])
            features = np.asarray(task["features"], dtype=np.float64)
            oracle = str(task["oracle_answer"])

            tt_rec = self.run_step(
                task_id=task_id,
                prompt=prompt,
                features=features,
                generate_fn=generate_fn,
                verifier_fn=verifier_fn,
                oracle_answer=oracle,
                eval_fn=eval_fn,
            )
            sc_out = self.refiner.majority_vote_self_consistency(
                prompt,
                generate_fn,
                num_samples=sc_samples,
            )
            sc_ans = str(sc_out["answer"])
            sc_ok = eval_fn(sc_ans, oracle) if eval_fn is not None else (sc_ans == oracle)
            tt_ok = bool(tt_rec.correct)

            tt_tokens += tt_rec.tokens_used
            sc_tokens += int(sc_out["tokens_used"])
            if tt_ok:
                tt_correct += 1
            if sc_ok:
                sc_correct += 1

            if tt_ok and not sc_ok:
                tt_wins += 1
            elif sc_ok and not tt_ok:
                sc_wins += 1
            else:
                ties += 1

            per_task.append(
                {
                    "task_id": task_id,
                    "oracle_answer": oracle,
                    "tt_rsi_answer": tt_rec.refined_answer,
                    "tt_rsi_correct": tt_ok,
                    "tt_rsi_tokens": tt_rec.tokens_used,
                    "sc_answer": sc_ans,
                    "sc_correct": sc_ok,
                    "sc_tokens": int(sc_out["tokens_used"]),
                }
            )

        n = float(len(tasks))
        tt_acc = tt_correct / n
        sc_acc = sc_correct / n
        return SelfConsistencyComparison(
            num_tasks=len(tasks),
            tt_rsi_accuracy=tt_acc,
            self_consistency_accuracy=sc_acc,
            accuracy_delta=tt_acc - sc_acc,
            tt_rsi_tokens=tt_tokens,
            self_consistency_tokens=sc_tokens,
            tt_rsi_wins=tt_wins,
            self_consistency_wins=sc_wins,
            ties=ties,
            per_task=tuple(per_task),
        )


# ---------------------------------------------------------------------------
# 4. OpenRSI 4-Operator Dual-Loop (draft, improve, debug, crossover)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CandidateRecord:
    """Evaluated candidate artifact inside ``OpenRsiDualLoop``."""

    candidate_id: str
    code: str
    score: float
    passed: bool
    diagnostics: str
    operator: OpenRsiOperator | None
    parent_ids: tuple[str, ...]
    generation: int


@dataclass(frozen=True)
class InnerStepRecord:
    """Single inner-loop operator application and verification outcome."""

    generation: int
    step: int
    operator: OpenRsiOperator
    parent_ids: tuple[str, ...]
    candidate_id: str
    score_before: float
    score_after: float
    passed: bool
    yield_delta: float
    win: bool
    diagnostics: str


@dataclass(frozen=True)
class OuterLoopReceipt:
    """Auditable receipt emitted by the OpenRSI outer meta-loop."""

    generation: int
    strategy: str
    weights_before: dict[OpenRsiOperator, float]
    weights_after: dict[OpenRsiOperator, float]
    wins: dict[OpenRsiOperator, int]
    failures: dict[OpenRsiOperator, int]
    operator_yield: dict[OpenRsiOperator, float]
    best_score_before: float
    best_score_after: float
    receipt_hash: str


@dataclass
class HarnessState:
    """Mutable, auditable state maintained across ``OpenRsiDualLoop`` generations."""

    generation: int = 0
    weights: dict[OpenRsiOperator, float] = field(
        default_factory=lambda: {op: 0.25 for op in OPEN_RSI_OPERATORS}
    )
    counts: dict[OpenRsiOperator, int] = field(
        default_factory=lambda: {op: 0 for op in OPEN_RSI_OPERATORS}
    )
    wins: dict[OpenRsiOperator, int] = field(
        default_factory=lambda: {op: 0 for op in OPEN_RSI_OPERATORS}
    )
    failures: dict[OpenRsiOperator, int] = field(
        default_factory=lambda: {op: 0 for op in OPEN_RSI_OPERATORS}
    )
    operator_yield: dict[OpenRsiOperator, float] = field(
        default_factory=lambda: {op: 0.0 for op in OPEN_RSI_OPERATORS}
    )
    best_candidate_id: str | None = None
    best_code: str | None = None
    best_score: float = 0.0
    population: list[CandidateRecord] = field(default_factory=list)
    inner_history: list[InnerStepRecord] = field(default_factory=list)
    receipts: list[OuterLoopReceipt] = field(default_factory=list)


def _normalize_verifier_outcome(raw: Any) -> tuple[bool, float, str]:
    """Normalize verifier output into ``(passed, score, diagnostics)``."""
    if isinstance(raw, Mapping):
        passed = bool(raw.get("passed", raw.get("ok", False)))
        score = float(raw.get("score", 1.0 if passed else 0.0))
        diag = str(raw.get("diagnostics", raw.get("feedback", "")))
        return passed, score, diag
    if isinstance(raw, tuple):
        if len(raw) >= 3:
            return bool(raw[0]), float(raw[1]), str(raw[2])
        if len(raw) == 2:
            if isinstance(raw[0], bool):
                return raw[0], (1.0 if raw[0] else 0.0), str(raw[1])
            return float(raw[0]) >= 1.0, float(raw[0]), str(raw[1])
        if len(raw) == 1:
            val = float(raw[0])
            return val >= 1.0, val, ""
    if isinstance(raw, bool):
        return raw, (1.0 if raw else 0.0), ""
    val = float(raw)
    return val >= 1.0, val, ""


class OpenRsiDualLoop:
    """OpenRSI dual-loop evolutionary optimizer over 4 atomic OpenMLE operators.

    - **Inner loop**: Selects among ``draft``, ``improve``, ``debug``, and
      ``crossover`` using ``HarnessState.weights`` (or UCB scores), applies the
      operator to candidate(s) from the population, and evaluates the resulting
      artifact with ``verify_fn``.
    - **Outer loop**: Inspects generation trajectory history (``wins``,
      ``failures``, ``operator_yield``) and updates operator selection weights
      via bounded multiplicative weights or UCB, emitting a SHA-256 receipt.
    """

    def __init__(
        self,
        verify_fn: Callable[[str], Any],
        *,
        operator_fn: Callable[[OpenRsiOperator, list[CandidateRecord], str], str] | None = None,
        operator_fns: Mapping[OpenRsiOperator, Callable[[list[CandidateRecord], str], str]] | None = None,
        initial_candidates: Sequence[str] = (),
        strategy: Literal["multiplicative_weights", "ucb"] = "multiplicative_weights",
        eta: float = 1.5,
        ucb_c: float = 1.0,
        min_weight: float = 0.02,
        max_population: int = 16,
        seed: int = 0,
    ) -> None:
        if operator_fn is None and operator_fns is None:
            raise ValueError("Either operator_fn or operator_fns must be provided")
        if strategy not in ("multiplicative_weights", "ucb"):
            raise ValueError(f"Unsupported strategy: {strategy}")
        if not (0.0 < min_weight < 0.25):
            raise ValueError("min_weight must lie in (0.0, 0.25)")

        self.verify_fn = verify_fn
        self.operator_fn = operator_fn
        self.operator_fns = dict(operator_fns) if operator_fns is not None else {}
        self.strategy = strategy
        self.eta = float(eta)
        self.ucb_c = float(ucb_c)
        self.min_weight = float(min_weight)
        self.max_population = max(2, int(max_population))
        self.rng = np.random.default_rng(seed)

        self.state = HarnessState()
        self._next_id = 0

        for code in initial_candidates:
            self._register_candidate(
                code=code,
                operator=None,
                parent_ids=(),
                generation=0,
            )

    def _new_candidate_id(self) -> str:
        cid = f"cand-{self._next_id:04d}"
        self._next_id += 1
        return cid

    def _register_candidate(
        self,
        *,
        code: str,
        operator: OpenRsiOperator | None,
        parent_ids: tuple[str, ...],
        generation: int,
    ) -> CandidateRecord:
        passed, score, diagnostics = _normalize_verifier_outcome(self.verify_fn(code))
        rec = CandidateRecord(
            candidate_id=self._new_candidate_id(),
            code=code,
            score=score,
            passed=passed,
            diagnostics=diagnostics,
            operator=operator,
            parent_ids=parent_ids,
            generation=generation,
        )
        self.state.population.append(rec)
        if self.state.best_candidate_id is None or rec.score > self.state.best_score:
            self.state.best_candidate_id = rec.candidate_id
            self.state.best_code = rec.code
            self.state.best_score = rec.score

        self._prune_population()
        return rec

    def _prune_population(self) -> None:
        """Keep bounded population preserving top candidates plus recent failures for debugging."""
        if len(self.state.population) <= self.max_population:
            return
        ranked = sorted(self.state.population, key=lambda c: (c.passed, c.score), reverse=True)
        failing = [c for c in self.state.population if not c.passed]
        keep_fail = failing[-min(2, len(failing)) :]
        keep_ids = {c.candidate_id for c in keep_fail}
        kept: list[CandidateRecord] = list(keep_fail)
        for cand in ranked:
            if cand.candidate_id not in keep_ids and len(kept) < self.max_population:
                kept.append(cand)
                keep_ids.add(cand.candidate_id)
        self.state.population = kept

    def _apply_operator(
        self,
        op: OpenRsiOperator,
        parents: list[CandidateRecord],
        diagnostics: str,
    ) -> str:
        if op in self.operator_fns:
            return self.operator_fns[op](parents, diagnostics)
        if self.operator_fn is None:
            raise KeyError(f"No handler registered for operator '{op}'")
        return self.operator_fn(op, parents, diagnostics)

    def _select_parents(
        self,
        op: OpenRsiOperator,
    ) -> tuple[OpenRsiOperator, list[CandidateRecord], float, str]:
        """Select parents, baseline score, and diagnostic context for ``op``."""
        pop = self.state.population
        if not pop:
            return "draft", [], 0.0, ""

        if op == "draft":
            return "draft", [], self.state.best_score, self.state.best_code or ""

        if op == "improve":
            passing = [c for c in pop if c.passed]
            pool = passing if passing else pop
            parent = max(pool, key=lambda c: c.score)
            return "improve", [parent], parent.score, parent.diagnostics

        if op == "debug":
            failing = [c for c in pop if not c.passed]
            if failing:
                # Pick the highest-potential failing candidate to repair.
                parent = max(failing, key=lambda c: c.score)
            else:
                parent = min(pop, key=lambda c: c.score)
            return "debug", [parent], parent.score, parent.diagnostics

        # crossover
        if len(pop) < 2:
            parent = pop[0]
            return "improve", [parent], parent.score, parent.diagnostics
        ranked = sorted(pop, key=lambda c: c.score, reverse=True)
        # Prefer two distinct codes when available.
        p1 = ranked[0]
        p2 = next((c for c in ranked[1:] if c.code != p1.code), ranked[1])
        baseline = max(p1.score, p2.score)
        diag = f"p1({p1.score:.3f}): {p1.diagnostics} | p2({p2.score:.3f}): {p2.diagnostics}"
        return "crossover", [p1, p2], baseline, diag

    def _choose_operator(self) -> OpenRsiOperator:
        if self.strategy == "ucb":
            total = sum(self.state.counts.values())
            for op in OPEN_RSI_OPERATORS:
                if self.state.counts[op] == 0:
                    return op
            ucb_scores = np.array(
                [
                    (self.state.operator_yield[op] / float(self.state.counts[op]))
                    + self.ucb_c * math.sqrt(math.log(total + 1.0) / float(self.state.counts[op]))
                    for op in OPEN_RSI_OPERATORS
                ],
                dtype=np.float64,
            )
            # Softmax sampling over UCB scores weighted by min_weight floor for diversity.
            probs = np.exp(ucb_scores - np.max(ucb_scores))
            probs = probs / np.sum(probs)
            probs = np.maximum(probs, self.min_weight)
            probs = probs / np.sum(probs)
        else:
            probs = np.array([self.state.weights[op] for op in OPEN_RSI_OPERATORS], dtype=np.float64)
            probs = probs / np.sum(probs)

        idx = int(self.rng.choice(len(OPEN_RSI_OPERATORS), p=probs))
        return OPEN_RSI_OPERATORS[idx]

    def run_inner_generation(self, steps_per_generation: int = 4) -> list[InnerStepRecord]:
        """Run one inner-loop generation applying operators against ``verify_fn``."""
        if steps_per_generation < 1:
            raise ValueError("steps_per_generation must be >= 1")

        gen = self.state.generation
        records: list[InnerStepRecord] = []

        for step in range(steps_per_generation):
            sampled_op = self._choose_operator()
            op, parents, score_before, diagnostics = self._select_parents(sampled_op)
            new_code = self._apply_operator(op, parents, diagnostics)
            parent_ids = tuple(p.candidate_id for p in parents)

            cand = self._register_candidate(
                code=new_code,
                operator=op,
                parent_ids=parent_ids,
                generation=gen,
            )

            yield_delta = cand.score - score_before
            win = (cand.score > score_before) or (cand.passed and any(not p.passed for p in parents))

            self.state.counts[op] += 1
            if win:
                self.state.wins[op] += 1
            else:
                self.state.failures[op] += 1
            self.state.operator_yield[op] += max(0.0, yield_delta)

            rec = InnerStepRecord(
                generation=gen,
                step=step,
                operator=op,
                parent_ids=parent_ids,
                candidate_id=cand.candidate_id,
                score_before=score_before,
                score_after=cand.score,
                passed=cand.passed,
                yield_delta=yield_delta,
                win=win,
                diagnostics=cand.diagnostics,
            )
            self.state.inner_history.append(rec)
            records.append(rec)

        return records

    def step_outer_loop(
        self,
        generation_records: Sequence[InnerStepRecord],
        *,
        best_score_before: float | None = None,
    ) -> OuterLoopReceipt:
        """Inspect inner-loop trajectory history and update ``HarnessState.weights``."""
        weights_before = dict(self.state.weights)
        prior_best = self.state.best_score if best_score_before is None else float(best_score_before)

        gen_wins: dict[OpenRsiOperator, int] = {op: 0 for op in OPEN_RSI_OPERATORS}
        gen_failures: dict[OpenRsiOperator, int] = {op: 0 for op in OPEN_RSI_OPERATORS}
        gen_yield: dict[OpenRsiOperator, float] = {op: 0.0 for op in OPEN_RSI_OPERATORS}
        gen_counts: dict[OpenRsiOperator, int] = {op: 0 for op in OPEN_RSI_OPERATORS}

        for rec in generation_records:
            op = rec.operator
            gen_counts[op] += 1
            if rec.win:
                gen_wins[op] += 1
                gen_yield[op] += max(0.0, rec.yield_delta)
            else:
                gen_failures[op] += 1

        if self.strategy == "multiplicative_weights":
            raw_weights: dict[OpenRsiOperator, float] = {}
            for op in OPEN_RSI_OPERATORS:
                n_op = gen_counts[op]
                if n_op > 0:
                    mean_yield = gen_yield[op] / float(n_op)
                    win_rate = gen_wins[op] / float(n_op)
                    fail_rate = gen_failures[op] / float(n_op)
                    reward = max(-1.0, min(2.0, mean_yield + 0.5 * win_rate - 0.25 * fail_rate))
                else:
                    reward = 0.0
                raw_weights[op] = weights_before[op] * math.exp(self.eta * reward)
        else:
            total = max(1, sum(self.state.counts.values()))
            raw_weights = {}
            for op in OPEN_RSI_OPERATORS:
                cnt = max(1, self.state.counts[op])
                mean_y = self.state.operator_yield[op] / float(cnt)
                ucb = mean_y + self.ucb_c * math.sqrt(math.log(total + 1.0) / float(cnt))
                raw_weights[op] = math.exp(min(10.0, ucb))

        # Normalize with bounded probability floor min_weight via convex mixture.
        total_raw = sum(raw_weights.values())
        probs = {op: raw_weights[op] / total_raw for op in OPEN_RSI_OPERATORS}
        slack = 1.0 - float(len(OPEN_RSI_OPERATORS)) * self.min_weight
        self.state.weights = {op: self.min_weight + slack * probs[op] for op in OPEN_RSI_OPERATORS}

        gen_idx = self.state.generation
        self.state.generation += 1

        payload = {
            "generation": gen_idx,
            "strategy": self.strategy,
            "weights_before": {op: round(weights_before[op], 8) for op in OPEN_RSI_OPERATORS},
            "weights_after": {op: round(self.state.weights[op], 8) for op in OPEN_RSI_OPERATORS},
            "wins": dict(self.state.wins),
            "failures": dict(self.state.failures),
            "operator_yield": {op: round(self.state.operator_yield[op], 8) for op in OPEN_RSI_OPERATORS},
            "best_score_before": round(prior_best, 8),
            "best_score_after": round(self.state.best_score, 8),
        }
        receipt = OuterLoopReceipt(
            generation=gen_idx,
            strategy=self.strategy,
            weights_before=weights_before,
            weights_after=dict(self.state.weights),
            wins=dict(self.state.wins),
            failures=dict(self.state.failures),
            operator_yield=dict(self.state.operator_yield),
            best_score_before=prior_best,
            best_score_after=self.state.best_score,
            receipt_hash=_sha256_json(payload),
        )
        self.state.receipts.append(receipt)
        return receipt

    def run(self, generations: int = 6, steps_per_generation: int = 4) -> HarnessState:
        """Run ``generations`` alternating inner-loop / outer-loop cycles."""
        if generations < 1:
            raise ValueError("generations must be >= 1")
        for _ in range(generations):
            best_before = self.state.best_score
            gen_records = self.run_inner_generation(steps_per_generation=steps_per_generation)
            self.step_outer_loop(gen_records, best_score_before=best_before)
        return self.state


__all__ = [
    "CandidateRecord",
    "DistillationReceipt",
    "HarnessState",
    "InContextRefiner",
    "InWeightSelfDistiller",
    "InnerStepRecord",
    "OPEN_RSI_OPERATORS",
    "OpenRsiDualLoop",
    "OpenRsiOperator",
    "OuterLoopReceipt",
    "RefinementResult",
    "RefinementStep",
    "SelfConsistencyComparison",
    "TestTimeRsiLoop",
    "TestTimeStepRecord",
]

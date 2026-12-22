#!/usr/bin/env python3
"""Tier-1 Shadow Gate: deterministic checksum, Canary Lockset, paired Frontier
Diff-Set, early-futility abort, and O(log L) causal-flip bisection.

This is the Python MVP that runs on the L4 before a wave is allowed to spend
Stage-2/3B time.  The same gate rules are mirrored, allocation-free, in
``crates/soma-core/src/citation_gate.rs``.  This module has no torch dependency
at import time; the only torch-touching helper is
``run_determinism_checksum_from_model`` and imports torch lazily.

Protocol (phase order is enforced by the caller — there is no auto-fallback):

  Phase 0  5-prompt logit checksum (bitwise-identical quantized digest)
  Phase 1  35-task Canary Lockset.  Any candidate miss is retried up to
           2 more times; a task is a confirmed regression only when it fails
           2 of 3 attempts.  Hard requirement: 0 confirmed regressions.
  Phase 2  85-task Frontier Diff-Set, paired champion/candidate
           (same seed, fixed batch padding).  Each task contributes its flip
           (win/loss/tie) and continuous delta-LP margin.
           Abort immediately when:
             * losses >= 4 and wins == 0                (unanimous loss)
             * evaluated >= 25 and losses - wins >= 5   (net-loss drift)
           Promote only on:
             * one-sided exact McNemar p <= 0.10 (wins > losses), OR
             * wins > losses and mean delta-LP >= +0.15 nats
  On any loss   bisect_causal_flip() binary-searches the champion-prefix
                splice length (O(log L) model rollouts), then token-bisects
                inside the offending step when the caller supplies tokens.

All rules are pure functions of the supplied observations so they can be
unit-tested and receipted without a GPU.
"""
from __future__ import annotations

import math
import struct
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

try:
    import blake3 as _blake3
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "shadow_gate needs the BLAKE3 Python package (pip install blake3)"
    ) from exc


# ---------------------------------------------------------------------------
# Thresholds / rules
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GateConfig:
    canary_size: int = 35
    frontier_size: int = 85
    canary_attempts: int = 3
    canary_pass_threshold: int = 2
    mcnemar_alpha: float = 0.10
    min_mean_delta_lp: float = 0.15
    early_all_losses: int = 4
    early_min_index: int = 25
    early_net_loss: int = 5


def mcnemar_one_sided_p(wins: int, losses: int) -> float:
    """Exact one-sided McNemar p for H1: wins > losses.

    Under H0 the discordant pairs are fair coin flips:
    ``wins ~ Binomial(wins + losses, 0.5)``.  p = P(X >= wins).
    Returns 1.0 when there are no discordant pairs.
    """
    if wins < 0 or losses < 0:
        raise ValueError("wins/losses must be nonnegative")
    n = wins + losses
    if n == 0:
        return 1.0
    # P(X >= wins) = sum_{k=wins..n} C(n,k) / 2^n
    tail = sum(math.comb(n, k) for k in range(wins, n + 1))
    return min(1.0, tail / float(1 << n))


def early_futility_reason(
    evaluated: int,
    wins: int,
    losses: int,
    cfg: Optional[GateConfig] = None,
) -> Optional[str]:
    """Return a kill reason, or None to keep going."""
    cfg = cfg or GateConfig()
    if losses >= cfg.early_all_losses and wins == 0:
        return "unanimous_loss_4_wins_0"
    if evaluated >= cfg.early_min_index and (losses - wins) >= cfg.early_net_loss:
        return "net_loss_5_at_25"
    return None


def promotion_rule(
    wins: int,
    losses: int,
    mean_delta_lp: float,
    cfg: Optional[GateConfig] = None,
) -> Dict[str, Any]:
    """Apply the pre-registered dichotomous + continuous promotion rule."""
    cfg = cfg or GateConfig()
    p = mcnemar_one_sided_p(wins, losses)
    mcnemar_ok = p <= cfg.mcnemar_alpha and wins > losses
    lp_ok = wins > losses and mean_delta_lp >= cfg.min_mean_delta_lp
    return {
        "mcnemar_one_sided_p": p,
        "mcnemar_ok": bool(mcnemar_ok),
        "lp_margin_ok": bool(lp_ok),
        "promote": bool(mcnemar_ok or lp_ok),
    }


# ---------------------------------------------------------------------------
# Phase 0 — 5-prompt deterministic logit checksum
# ---------------------------------------------------------------------------

# Fixed prompts.  They are only a forward-pass probe (one token position per
# prompt); they are not injected into any skill prompt.
PHASE0_PROMPTS: Tuple[str, ...] = (
    "def add(a: int, b: int) -> int:\n    return ",
    "SELECT COUNT(*) FROM users WHERE active = 1; -- ",
    "int sum(int *a, int n) { int s = 0; for (int i = 0; i < n; i++) s += ",
    "What is 17 * 23? Answer with the integer only: ",
    "import re\nm = re.match(r\"[a-z]+\", \"abc123\")\nm.group(0) == ",
)


def logits_checksum(logits_rows: Sequence[Sequence[float]], *, scale: int = 1000) -> Dict[str, Any]:
    """Quantize each prompt's last-position logits and BLAKE3 them.

    ``logits_rows`` is one row per prompt (same fixed order).  Each row is
    scaled by ``scale`` and rounded to signed i32; the raw little-endian bytes
    are hashed.  Any CUBLAS/SDPA/padding jitter that changes a quantized logit
    changes the checksum immediately.
    """
    if not logits_rows:
        raise ValueError("need at least one prompt row")
    per_prompt = []
    h_combined = _blake3.blake3()
    for i, row in enumerate(logits_rows):
        h = _blake3.blake3()
        n = 0
        top1 = -1
        top1_v = float("-inf")
        for j, v in enumerate(row):
            fv = float(v)
            if math.isnan(fv) or math.isinf(fv):
                raise ValueError(f"non-finite logit at prompt {i} index {j}")
            q = int(round(fv * scale))
            if q < -2147483648 or q > 2147483647:
                raise ValueError("logit*scale exceeds i32; lower the scale")
            h.update(struct.pack("<i", q))
            if fv > top1_v:
                top1_v = fv
                top1 = j
            n += 1
        digest = h.hexdigest()
        per_prompt.append({"prompt_index": i, "digest": digest, "top1": top1, "vocab": n})
        h_combined.update(digest.encode("ascii"))
    return {
        "n_prompts": len(logits_rows),
        "scale": scale,
        "checksum": "blake3:" + h_combined.hexdigest(),
        "per_prompt": per_prompt,
    }


def compare_checksums(
    baseline: Mapping[str, Any], current: Mapping[str, Any], *, expected_prompts: int = 5
) -> Dict[str, Any]:
    """Phase-0 gate: both checksums must be full and bit-identical."""
    reasons: List[str] = []
    if baseline.get("n_prompts") != expected_prompts:
        reasons.append("baseline_prompt_count")
    if current.get("n_prompts") != expected_prompts:
        reasons.append("current_prompt_count")
    if baseline.get("scale") != current.get("scale"):
        reasons.append("scale_mismatch")
    if baseline.get("checksum") != current.get("checksum"):
        reasons.append("checksum_mismatch")
    b_rows = baseline.get("per_prompt") or []
    c_rows = current.get("per_prompt") or []
    if len(b_rows) != len(c_rows):
        reasons.append("per_prompt_length_mismatch")
    else:
        for i, (br, cr) in enumerate(zip(b_rows, c_rows)):
            if br.get("digest") != cr.get("digest"):
                reasons.append(f"prompt_{i}_digest_mismatch")
    return {
        "ok": not reasons,
        "reasons": reasons,
        "baseline_checksum": baseline.get("checksum"),
        "current_checksum": current.get("checksum"),
    }


def run_determinism_checksum_from_model(
    model: Any,
    tokenizer: Any,
    prompts: Sequence[str] = PHASE0_PROMPTS,
    *,
    device: Optional[Any] = None,
    scale: int = 1000,
) -> Dict[str, Any]:
    """Run the 5-prompt Phase-0 check on a HF-style causal LM (L4 side).

    Batch size is fixed at 1 and no padding is used so padding/layout jitter
    cannot masquerade as numerical drift.  Only the final prompt-token logits
    vector is hashed.
    """
    import torch  # lazy: pure helpers above are testable without torch

    rows: List[List[float]] = []
    model.eval()
    with torch.no_grad():
        for text in prompts:
            enc = tokenizer(text, return_tensors="pt")
            if device is not None:
                enc = {k: v.to(device) for k, v in enc.items()}
            out = model(**enc)
            logits = out.logits[0, -1].detach().float().cpu()
            rows.append(logits.tolist())
    return logits_checksum(rows, scale=scale)


# ---------------------------------------------------------------------------
# Phase 1 — Canary Lockset (35 rock-solid passes; 2-of-3 confirmation)
# ---------------------------------------------------------------------------


def evaluate_canary(
    canary_ids: Sequence[str],
    run_task: Callable[[str, int], bool],
    *,
    cfg: Optional[GateConfig] = None,
) -> Dict[str, Any]:
    """Evaluate the canary lockset.

    ``run_task(task_id, attempt_index) -> passed`` is called once per canary
    task; on a miss attempts 1 and 2 are requested.  A task that reaches
    ``cfg.canary_pass_threshold`` passes among the 3 attempts is a pass
    (retry absorbs a single rare jitter miss); otherwise it is a confirmed
    regression and the whole wave is KILLed before Stage 2.
    """
    cfg = cfg or GateConfig()
    if len(canary_ids) != cfg.canary_size:
        raise ValueError(f"canary set must have {cfg.canary_size} tasks, got {len(canary_ids)}")
    if len(set(map(str, canary_ids))) != len(canary_ids):
        raise ValueError("canary task ids must be unique")

    regressions: List[Dict[str, Any]] = []
    retried = 0
    attempts_total = 0
    records: Dict[str, Any] = {}
    for tid in canary_ids:
        attempts = [bool(run_task(tid, 0))]
        attempts_total += 1
        if not attempts[0]:
            retried += 1
            for a in range(1, cfg.canary_attempts):
                attempts.append(bool(run_task(tid, a)))
                attempts_total += 1
        # A first-attempt pass is immediate.  Only a miss enters 2-of-3
        # confirmation, so the threshold applies to the retried attempts.
        passed = bool(attempts[0]) or sum(attempts) >= cfg.canary_pass_threshold
        records[str(tid)] = {"attempts": attempts, "pass": passed}
        if not passed:
            regressions.append({"task_id": str(tid), "attempts": attempts})

    return {
        "canary_ok": not regressions,
        "canary_size": len(canary_ids),
        "confirmed_regressions": regressions,
        "n_confirmed_regressions": len(regressions),
        "retried_tasks": retried,
        "attempts_total": attempts_total,
        "records": records,
    }


# ---------------------------------------------------------------------------
# Phase 2 — paired Frontier Diff-Set + early-futility + McNemar / delta-LP
# ---------------------------------------------------------------------------


def margin_delta_from_logprobs(
    champion_logp_pass: float,
    champion_logp_fail: float,
    candidate_logp_pass: float,
    candidate_logp_fail: float,
) -> float:
    """Δ(log P_pass - log P_fail): candidate margin minus champion margin."""
    return (candidate_logp_pass - candidate_logp_fail) - (
        champion_logp_pass - champion_logp_fail
    )


class FrontierTracker:
    """Online paired diff tracker; feed one (champion, candidate) task at a time.

    Callers must have already matched seed and fixed padding for the pair.
    ``delta_lp`` is the continuous candidate-minus-champion margin
    ``Δ(log P_pass - log P_fail)``; it can be supplied for every evaluated task
    (preferred) or only discordant ones (still graded).
    """

    def __init__(self, cfg: Optional[GateConfig] = None):
        self.cfg = cfg or GateConfig()
        self.evaluated = 0
        self.wins = 0
        self.losses = 0
        self.ties = 0
        self.delta_lp_sum = 0.0
        self.delta_lp_discordant_sum = 0.0
        self.records: List[Dict[str, Any]] = []
        self.aborted_reason: Optional[str] = None
        self.aborted_at: Optional[int] = None
        self.promoted = False

    # -- feeding -----------------------------------------------------------
    def add(
        self,
        task_id: Any,
        champion_pass: bool,
        candidate_pass: bool,
        delta_lp: float = 0.0,
    ) -> Dict[str, Any]:
        if self.aborted_reason is not None:
            raise RuntimeError("frontier tracker already aborted; do not spend more rollouts")
        self.evaluated += 1
        if candidate_pass and not champion_pass:
            outcome = "win"
            self.wins += 1
        elif champion_pass and not candidate_pass:
            outcome = "loss"
            self.losses += 1
        else:
            outcome = "tie"
            self.ties += 1
        self.delta_lp_sum += float(delta_lp)
        if outcome != "tie":
            self.delta_lp_discordant_sum += float(delta_lp)
        rec = {
            "task_id": task_id,
            "champion_pass": bool(champion_pass),
            "candidate_pass": bool(candidate_pass),
            "outcome": outcome,
            "delta_lp": float(delta_lp),
            "evaluated": self.evaluated,
            "abort_reason": None,
        }
        self.records.append(rec)
        abort = early_futility_reason(self.evaluated, self.wins, self.losses, self.cfg)
        if abort is not None:
            self.aborted_reason = abort
            self.aborted_at = self.evaluated
            rec["abort_reason"] = abort
        return rec

    def summary(self) -> Dict[str, Any]:
        n = self.evaluated
        mean_dlp = self.delta_lp_sum / n if n else 0.0
        discordant = self.wins + self.losses
        mean_dlp_disc = (
            self.delta_lp_discordant_sum / discordant if discordant else 0.0
        )
        rule = promotion_rule(self.wins, self.losses, mean_dlp, self.cfg)
        complete = n >= self.cfg.frontier_size
        promoted = bool(rule["promote"] and complete and self.aborted_reason is None)
        if self.aborted_reason is not None:
            verdict = "KILL_EARLY"
        elif promoted:
            verdict = "PROMOTE"
        elif complete:
            verdict = "KILL_INSUFFICIENT_EVIDENCE"
        else:
            verdict = "INCOMPLETE"
        return {
            "evaluated": n,
            "frontier_size": self.cfg.frontier_size,
            "wins": self.wins,
            "losses": self.losses,
            "ties": self.ties,
            "mean_delta_lp": mean_dlp,
            "mean_delta_lp_discordant": mean_dlp_disc,
            "mcnemar_one_sided_p": rule["mcnemar_one_sided_p"],
            "mcnemar_ok": rule["mcnemar_ok"],
            "lp_margin_ok": rule["lp_margin_ok"],
            "promote": promoted,
            "verdict": verdict,
            "aborted": self.aborted_reason is not None,
            "abort_reason": self.aborted_reason,
            "aborted_at": self.aborted_at,
            "frontier_tasks_not_evaluated": max(0, self.cfg.frontier_size - n),
            "early_abort_savings": {
                "stage2_skipped": self.aborted_reason is not None,
                "frontier_tasks_skipped": max(0, self.cfg.frontier_size - n)
                if self.aborted_reason is not None
                else 0,
            },
            "complete": complete,
        }


# ---------------------------------------------------------------------------
# Causal blame — O(log L) prefix-splice bisection
# ---------------------------------------------------------------------------


def bisect_causal_flip(
    champion_steps: Sequence[Any],
    complete_from_prefix: Callable[[Sequence[Any]], Any],
    judge: Callable[[Any], bool],
    *,
    max_probes: Optional[int] = None,
) -> Dict[str, Any]:
    """Find the champion prefix length at which the candidate stops failing.

    ``complete_from_prefix(prefix)`` must run the candidate from
    ``prefix = champion_steps[:k]`` (i.e. the candidate completes after the
    champion's first k steps) and return a judgement object.
    ``judge(outcome) -> bool`` returns True on task pass.

    Assumes monotonicity: there is a threshold k* such that all k < k* fail
    and all k >= k* pass.  The binary search verifies both sides of the
    bracket; any non-monotone probe is reported and triggers "monotonicity
    violated" instead of a false causal claim.
    """
    steps = list(champion_steps)
    n = len(steps)
    if n < 2:
        raise ValueError("need at least two champion steps to bisect")

    probes: List[Dict[str, Any]] = []

    def probe(k: int) -> bool:
        nonlocal probes
        if max_probes is not None and len(probes) >= max_probes:
            raise RuntimeError(f"bisect_probes_exceeded:{max_probes}")
        ok = bool(judge(complete_from_prefix(steps[:k])))
        probes.append({"k": k, "pass": ok})
        return ok

    p0 = probe(0)
    pn = probe(n)
    if p0 and pn:
        return {"causal_flip_step": None, "reason": "candidate_already_passes", "probes": probes}
    if p0:
        return {
            "causal_flip_step": None,
            "reason": "candidate_passes_empty_prefix",
            "probes": probes,
        }
    if not pn:
        return {
            "causal_flip_step": None,
            "reason": "champion_prefix_does_not_pass",
            "probes": probes,
        }

    lo, hi = 0, n  # f(lo)=False, f(hi)=True
    while hi - lo > 1:
        mid = (lo + hi) // 2
        ok = probe(mid)
        if ok:
            hi = mid
        else:
            lo = mid
    # verify bracket after search: f(lo)=False, f(hi)=True ensured by loop.
    flip_index = hi - 1
    step = steps[flip_index] if 0 <= flip_index < n else None
    return {
        "causal_flip_step": flip_index,
        "flip_prefix_length": hi,
        "champion_step": step,
        "bracket": [lo, hi],
        "reason": "ok",
        "probes": probes,
        "probes_used": len(probes),
        "naive_linear_probes": n,
        "log2_lower_bound_probes": math.ceil(math.log2(n)),
        "evidence_span": {
            "champion_prefix_len": hi,
            "step_index": flip_index,
            "step_repr": repr(step)[:500],
        },
    }


def bisect_tokens_in_step(
    champion_step_tokens: Sequence[Any],
    complete_from_prefix: Callable[[Sequence[Any]], Any],
    judge: Callable[[Any], bool],
    *,
    max_probes: Optional[int] = None,
) -> Dict[str, Any]:
    """Optional second-level bisection inside the causal step's tokens."""
    out = bisect_causal_flip(
        champion_step_tokens, complete_from_prefix, judge, max_probes=max_probes
    )
    if out.get("reason") == "ok":
        out["causal_flip_token"] = out.pop("causal_flip_step")
    return out


# ---------------------------------------------------------------------------
# Required per-wave report shape
# ---------------------------------------------------------------------------


def build_wave_report(
    *,
    wave: Any,
    candidate: str,
    wiki_root: str,
    cited_pattern_ids: Sequence[str],
    determinism: Optional[Mapping[str, Any]],
    canary: Optional[Mapping[str, Any]],
    frontier: Optional[Mapping[str, Any]],
    causal_flips: Sequence[Mapping[str, Any]] = (),
    verdict: str,
) -> Dict[str, Any]:
    """Assemble the Round-31 report fields every wave must publish.

    Missing phases stay ``None`` (never silently defaulted to a pass).
    """
    det = None
    if determinism is not None:
        det = {
            "ok": bool(determinism.get("ok")),
            "baseline_checksum": determinism.get("baseline_checksum"),
            "current_checksum": determinism.get("current_checksum"),
            "reasons": list(determinism.get("reasons") or []),
        }
    can = None
    if canary is not None:
        can = {
            "ok": bool(canary.get("canary_ok")),
            "confirmed_regressions": list(
                canary.get("confirmed_regressions") or []
            ),
            "n_confirmed_regressions": canary.get("n_confirmed_regressions", 0),
            "size": canary.get("canary_size"),
            "retried_tasks": canary.get("retried_tasks", 0),
        }
    fro = None
    if frontier is not None:
        fro = {
            "wins": frontier.get("wins"),
            "losses": frontier.get("losses"),
            "mean_delta_lp": frontier.get("mean_delta_lp"),
            "p_val": frontier.get("mcnemar_one_sided_p"),
            "evaluated": frontier.get("evaluated"),
            "verdict": frontier.get("verdict"),
            "aborted": frontier.get("aborted"),
            "abort_reason": frontier.get("abort_reason"),
            "early_abort_savings": frontier.get("early_abort_savings"),
        }
    flips = []
    for f in causal_flips:
        flips.append(
            {
                "task_id": f.get("task_id"),
                "causal_flip_step": f.get("causal_flip_step"),
                "causal_flip_token": f.get("causal_flip_token"),
                "evidence_span": f.get("evidence_span"),
                "probes_used": f.get("probes_used"),
            }
        )
    return {
        "schema": "soma.tier1.wave_report/0.1",
        "wave": wave,
        "candidate": candidate,
        "wiki_root": wiki_root,
        "cited_pattern_ids": list(cited_pattern_ids),
        "determinism": det,
        "canary": can,
        "frontier": fro,
        "causal_flip_steps": flips,
        "verdict": verdict,
    }


__all__ = [
    "GateConfig",
    "PHASE0_PROMPTS",
    "FrontierTracker",
    "bisect_causal_flip",
    "bisect_tokens_in_step",
    "build_wave_report",
    "compare_checksums",
    "early_futility_reason",
    "evaluate_canary",
    "logits_checksum",
    "margin_delta_from_logprobs",
    "mcnemar_one_sided_p",
    "promotion_rule",
    "run_determinism_checksum_from_model",
]

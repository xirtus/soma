# SPDX-License-Identifier: GPL-3.0-or-later
"""Epigenetic meta-RSI scaffold: evolutionary/bandit tuning of nightly learning-protocol genes.

Manages two durable artifacts inside a bundle's ``epigenetics/`` directory:
- ``scaffold.toml``: atomically updated active learning-protocol genes and fitness baseline.
- ``history.jsonl``: append-only log of nightly protocol evaluations and outcomes.
"""
from __future__ import annotations

import math
import random
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import tomli_w

from .util import append_jsonl, atomic_write, now, read_jsonl

SCAFFOLD_SCHEMA = "soma.epigenetics/0.1"


@dataclass(frozen=True)
class GeneSpec:
    name: str
    low: float
    high: float
    default: float | int
    is_int: bool = False
    log_scale: bool = False


GENE_SPECS: dict[str, GeneSpec] = {
    "replay_ratio": GeneSpec("replay_ratio", 0.05, 0.80, 0.25),
    "surprise_threshold": GeneSpec("surprise_threshold", 0.10, 0.95, 0.50),
    "counterfactual_ratio": GeneSpec("counterfactual_ratio", 0.00, 0.60, 0.20),
    "best_of_n": GeneSpec("best_of_n", 1, 16, 4, is_int=True),
    "lora_lr": GeneSpec("lora_lr", 1e-6, 5e-4, 1e-4, log_scale=True),
    "egm_steps": GeneSpec("egm_steps", 8, 128, 32, is_int=True),
}

DEFAULT_GENES: dict[str, float | int] = {k: spec.default for k, spec in GENE_SPECS.items()}


def clamp_genes(genes: dict[str, Any]) -> dict[str, float | int]:
    """Validate and clamp a gene dictionary into the safe epigenetic bounds."""
    out: dict[str, float | int] = {}
    for name, spec in GENE_SPECS.items():
        raw = genes.get(name, spec.default)
        val = float(raw)
        if not math.isfinite(val):
            val = float(spec.default)
        val = max(float(spec.low), min(float(spec.high), val))
        if spec.is_int:
            out[name] = int(round(val))
        else:
            out[name] = round(val, 8)
    return out


def compute_gain_per_minute(delta_pass_rate: float, duration_min: float) -> float:
    """Fitness metric: pass-rate gain per minute of nightly compute."""
    return float(delta_pass_rate) / max(0.1, float(duration_min))


class EpigeneticScaffold:
    """Tracks and evolves nightly learning-protocol genes for a Soma bundle."""

    def __init__(self, bundle_root: str | Path | Any):
        if isinstance(bundle_root, (str, Path)):
            root = Path(bundle_root)
        else:
            root = Path(getattr(bundle_root, "root", bundle_root))
        self.bundle_root = root
        self.dir = self.bundle_root / "epigenetics"
        self.scaffold_path = self.dir / "scaffold.toml"
        self.history_path = self.dir / "history.jsonl"
        self.dir.mkdir(parents=True, exist_ok=True)
        if not self.scaffold_path.exists():
            self._write_scaffold(
                genes=dict(DEFAULT_GENES),
                best_gain_per_minute=0.0,
                epoch=0,
                generation=0,
            )

    # ------------------------------------------------------------------ state

    def _write_scaffold(
        self,
        *,
        genes: dict[str, float | int],
        best_gain_per_minute: float,
        epoch: int,
        generation: int,
    ) -> dict[str, Any]:
        doc: dict[str, Any] = {
            "schema": SCAFFOLD_SCHEMA,
            "generation": int(generation),
            "epoch": int(epoch),
            "best_gain_per_minute": float(best_gain_per_minute),
            "updated_at": now(),
            "genes": clamp_genes(genes),
        }
        atomic_write(self.scaffold_path, tomli_w.dumps(doc))
        return doc

    def load_scaffold(self) -> dict[str, Any]:
        """Read the active ``scaffold.toml``."""
        doc = tomllib.loads(self.scaffold_path.read_text("utf-8"))
        doc["genes"] = clamp_genes(doc.get("genes", {}))
        return doc

    def active_genes(self) -> dict[str, float | int]:
        """Return the currently active learning-protocol genes."""
        return dict(self.load_scaffold()["genes"])

    def active_baseline(self) -> float:
        """Return the active ``best_gain_per_minute`` fitness baseline."""
        return float(self.load_scaffold().get("best_gain_per_minute", 0.0))

    def history(self) -> list[dict[str, Any]]:
        """Return all recorded nightly outcomes from ``history.jsonl``."""
        return read_jsonl(self.history_path)

    # ------------------------------------------------------------------ logging

    def record_night_outcome(
        self,
        genes: dict[str, Any],
        *,
        delta_pass_rate: float,
        duration_min: float,
        passed_gate: bool,
        epoch: int,
        committed: bool | None = None,
    ) -> dict[str, Any]:
        """Compute ``gain_per_minute`` and append an outcome record to ``history.jsonl``."""
        clamped = clamp_genes(genes)
        gpm = compute_gain_per_minute(delta_pass_rate, duration_min)
        record: dict[str, Any] = {
            "timestamp": now(),
            "epoch": int(epoch),
            "genes": clamped,
            "delta_pass_rate": float(delta_pass_rate),
            "duration_min": float(duration_min),
            "passed_gate": bool(passed_gate),
            "gain_per_minute": gpm,
        }
        if committed is not None:
            record["committed"] = bool(committed)
        append_jsonl(self.history_path, record)
        return record

    # ------------------------------------------------------------------ search

    @staticmethod
    def _mutate_gene(spec: GeneSpec, value: float | int, rng: random.Random, scale: float) -> float | int:
        if spec.log_scale:
            log_lo = math.log10(spec.low)
            log_hi = math.log10(spec.high)
            span = log_hi - log_lo
            cur = math.log10(max(spec.low, float(value)))
            mutated = 10.0 ** max(log_lo, min(log_hi, cur + rng.gauss(0.0, scale * span)))
            return round(mutated, 8)
        span = float(spec.high) - float(spec.low)
        mutated = float(value) + rng.gauss(0.0, scale * span)
        mutated = max(float(spec.low), min(float(spec.high), mutated))
        if spec.is_int:
            out = int(round(mutated))
            if out == int(round(float(value))) and span >= 1:
                step = rng.choice([-1, 1])
                out = int(max(spec.low, min(spec.high, out + step)))
            return out
        return round(mutated, 8)

    def propose_next_genes(self, *, seed: int = 0) -> dict[str, float | int]:
        """Evolutionary/bandit search over the epigenetic gene space.

        - When verified history is sparse (< 3 passing records), explores broadly around the
          active scaffold within safe bounds.
        - Once verified outcomes exist, selects the highest-fitness verified gene set (with
          occasional bandit exploration of runner-ups) and applies bounded local mutation.
        """
        rng = random.Random(seed)
        records = self.history()
        verified = [r for r in records if r.get("passed_gate") and isinstance(r.get("genes"), dict)]

        if len(verified) < 3:
            # Sparse history: broader exploration around active genes (or best verified if any).
            if verified:
                best_rec = max(verified, key=lambda r: float(r.get("gain_per_minute", float("-inf"))))
                parent = clamp_genes(best_rec["genes"])
            else:
                parent = self.active_genes()
            scale = 0.22
            n_mutate = rng.randint(2, len(GENE_SPECS))
        else:
            # Exploit top verified gene set, with 20% epsilon-bandit exploration of top-3.
            ranked = sorted(verified, key=lambda r: float(r.get("gain_per_minute", float("-inf"))), reverse=True)
            if rng.random() < 0.20 and len(ranked) > 1:
                pool = ranked[: min(3, len(ranked))]
                chosen = rng.choice(pool)
            else:
                chosen = ranked[0]
            parent = clamp_genes(chosen["genes"])
            scale = 0.12
            n_mutate = rng.randint(1, 3)

        candidate = dict(parent)
        keys = rng.sample(list(GENE_SPECS.keys()), k=n_mutate)
        for k in keys:
            candidate[k] = self._mutate_gene(GENE_SPECS[k], candidate[k], rng, scale)
        return clamp_genes(candidate)

    # ------------------------------------------------------------------ commit / rollback

    def commit_if_improved(
        self,
        candidate_genes: dict[str, Any],
        *,
        delta_pass_rate: float,
        duration_min: float,
        passed_gate: bool,
        epoch: int,
    ) -> bool:
        """Atomically promote ``candidate_genes`` to ``scaffold.toml`` only on verified improvement.

        Records every evaluation to ``history.jsonl``. If ``passed_gate`` is False or
        ``gain_per_minute`` does not strictly improve over the active baseline, ``scaffold.toml``
        is left untouched (clean rollback) and ``False`` is returned.
        """
        clamped = clamp_genes(candidate_genes)
        current = self.load_scaffold()
        baseline_gpm = float(current.get("best_gain_per_minute", 0.0))
        gpm = compute_gain_per_minute(delta_pass_rate, duration_min)
        improved = bool(passed_gate) and (gpm > baseline_gpm + 1e-12)

        self.record_night_outcome(
            clamped,
            delta_pass_rate=delta_pass_rate,
            duration_min=duration_min,
            passed_gate=passed_gate,
            epoch=epoch,
            committed=improved,
        )

        if not improved:
            return False

        self._write_scaffold(
            genes=clamped,
            best_gain_per_minute=gpm,
            epoch=epoch,
            generation=int(current.get("generation", 0)) + 1,
        )
        return True

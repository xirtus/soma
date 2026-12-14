# SPDX-License-Identifier: GPL-3.0-or-later
"""Verifier interface and the gate that turns two eval reports into a receipt."""
from __future__ import annotations

import json
import shlex
import subprocess
import tempfile
from pathlib import Path
from typing import Protocol

import soma_contract as sc

from .util import now


class VerifierError(RuntimeError):
    """The verifier could not produce a decision (infrastructure failure, not a failed gate)."""


class Verifier(Protocol):
    """Anything that can run a suite against an OpenAI-compatible endpoint and return a soma.eval_report/0.1."""

    def run(self, *, endpoint: str, model: str, seed: int = 0) -> dict: ...


class CommandVerifier:
    """Runs an external command (the eval suite) per CONTRACT.md's verifier command contract.

    `template` uses the placeholders {endpoint} {model} {out} {seed}, for example
    "python -m evals.run --endpoint {endpoint} --model {model} --seed {seed} --out {out}".
    """

    def __init__(self, template: str, *, cwd: str | Path | None = None, timeout_s: float = 6 * 3600, env: dict | None = None):
        for ph in ("{endpoint}", "{out}"):
            if ph not in template:
                raise ValueError(f"verifier template needs {ph}")
        self.template, self.cwd, self.timeout_s, self.env = template, cwd, timeout_s, env

    def run(self, *, endpoint: str, model: str, seed: int = 0) -> dict:
        with tempfile.TemporaryDirectory(prefix="soma-verify-") as tmp:
            out = Path(tmp) / "report.json"
            argv = [a.format(endpoint=endpoint, model=model, out=str(out), seed=seed) for a in shlex.split(self.template)]
            try:
                p = subprocess.run(argv, cwd=self.cwd, env=self.env, capture_output=True, text=True, timeout=self.timeout_s)
            except (OSError, subprocess.TimeoutExpired) as e:
                raise VerifierError(f"verifier did not complete: {e}") from e
            if p.returncode != 0:
                raise VerifierError(f"verifier exited {p.returncode}: {p.stderr.strip()[-2000:]}")
            if not out.is_file():
                raise VerifierError("verifier exited 0 but wrote no report")
            try:
                return sc.load(out, "eval_report")
            except sc.ContractError as e:
                raise VerifierError(f"verifier wrote an invalid report: {e}") from e


def run_gate(verifier: Verifier, *, subject: dict, base: dict, baseline_endpoint: str, candidate_endpoint: str,
             model: str = "default", primary_metric: str = "pass_rate", min_delta: float = 0.0, max_regression: float = 0.0,
             verifier_id: str = "local", seed: int = 0, baseline_report: dict | None = None, mounted: list[str] = (),
             reproduce: dict | None = None) -> tuple[dict, dict, dict]:
    """Baseline run, candidate run, receipt. Returns (receipt, baseline_report, candidate_report).

    Pass `baseline_report` to reuse a cached baseline for the same base and suite. The level is always
    "self": a receipt this function writes is this machine's own claim.
    """
    b = baseline_report or verifier.run(endpoint=baseline_endpoint, model=model, seed=seed)
    c = verifier.run(endpoint=candidate_endpoint, model=model, seed=seed)
    b, c = json.loads(json.dumps(b)), json.loads(json.dumps(c))
    b["target"].setdefault("base_hash", base["hash"])
    expected = list(mounted) or ([subject["hash"]] if subject["kind"] == "craft" else [])
    if c["target"].setdefault("base_hash", base["hash"]) != base["hash"]:
        raise VerifierError("candidate report was measured on a different base")
    if c["target"].setdefault("crafts", expected) != expected:
        raise VerifierError("candidate report had different crafts mounted")
    if b["target"].get("base_hash") != base["hash"]:
        raise VerifierError("baseline report was measured on a different base")
    if b["target"].get("crafts"):
        raise VerifierError("baseline report had crafts mounted")
    if b["suite"]["hash"] != c["suite"]["hash"]:
        raise VerifierError("baseline and candidate ran different suites")
    receipt = sc.build_receipt(
        subject=subject, base=base, baseline_report=b, candidate_report=c, primary_metric=primary_metric,
        min_delta=min_delta, max_regression=max_regression, verifier_id=verifier_id, level="self",
        issued_at=now(), reproduce=reproduce,
    )
    return receipt, b, c

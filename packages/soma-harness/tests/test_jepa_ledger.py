# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for Wave J0: soma.jepa_transition/1.0 schema and ExecutedTransitionLedger."""
from __future__ import annotations

import json
from importlib import resources
from pathlib import Path

import jsonschema
import pytest

import soma_contract
from soma.jepa_ledger import ExecutedTransitionLedger, JEPA_TRANSITION_SCHEMA


def _load_jepa_transition_schema() -> dict:
    text = (
        resources.files("soma_contract")
        .joinpath("schemas/v1.0/jepa_transition.schema.json")
        .read_text("utf-8")
    )
    return json.loads(text)


def test_refuses_unexecuted_and_writes_nothing(tmp_path: Path) -> None:
    ledger_path = tmp_path / "world_model" / "transitions.jsonl"
    ledger = ExecutedTransitionLedger(ledger_path)

    for bad_executed in (False, None, 0, 1, "true"):
        with pytest.raises(
            ValueError,
            match="Refused unexecuted transition: RS-JEPA requires executed=True to prevent optimistic drift",
        ):
            ledger.record(
                "ctx",
                "act",
                "imagined outcome",
                goal="pass tests",
                passed=True,
                verifier_id="cargo_test",
                cost=0.0,
                executed=bad_executed,  # type: ignore[arg-type]
            )

    assert not ledger_path.exists()
    assert not ledger_path.parent.exists()
    assert ledger.read_all() == []
    assert ledger.hindsight_examples() == []
    assert ledger.stats()["total"] == 0


def test_executed_records_validate_against_schema_and_relabel_hindsight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    schema = _load_jepa_transition_schema()
    jsonschema.Draft202012Validator.check_schema(schema)
    validator = jsonschema.Draft202012Validator(schema, format_checker=jsonschema.FormatChecker())

    monkeypatch.setattr("soma.jepa_ledger.now", lambda: "2026-12-07T13:00:00Z")

    ledger_path = tmp_path / "world_model" / "transitions.jsonl"
    ledger = ExecutedTransitionLedger(ledger_path)

    pass_rec = ledger.record(
        "fn add(a: i32, b: i32) -> i32",
        "return a + b;",
        "all 4 unit tests passed",
        goal="implement add",
        passed=True,
        verifier_id="cargo_test@1",
        cost=0.25,
        executed=True,
    )
    fail_rec = ledger.record(
        "fn div(a: i32, b: i32) -> i32",
        "return a / b;",
        "panicked at division by zero",
        goal="safe division",
        passed=False,
        verifier_id="cargo_test@1",
        cost=1.5,
        executed=True,
    )
    explicit_hindsight_rec = ledger.record(
        "fn sort(xs: &mut [i32])",
        "xs.sort_unstable();",
        "sorted unstable in 1.2ms",
        goal="stable sort",
        passed=False,
        verifier_id="bench@1",
        cost=0.8,
        executed=True,
        hindsight_goal="fast unstable sort",
    )

    # Validate returned and persisted records against Draft 2020-12 schema
    persisted = ledger.read_all()
    assert len(persisted) == 3
    for rec in (pass_rec, fail_rec, explicit_hindsight_rec, *persisted):
        assert rec["schema"] == JEPA_TRANSITION_SCHEMA
        assert rec["executed"] is True
        validator.validate(rec)

    # Verify hindsight relabeling behavior
    assert pass_rec["hindsight_goal"] is None
    assert fail_rec["hindsight_goal"] == "panicked at division by zero"
    assert explicit_hindsight_rec["hindsight_goal"] == "fast unstable sort"

    hindsight = ledger.hindsight_examples()
    assert len(hindsight) == 2
    assert [r["goal"] for r in hindsight] == ["safe division", "stable sort"]

    stats = ledger.stats()
    assert stats == {
        "total": 3,
        "passed": 1,
        "failed": 2,
        "hindsight_count": 2,
        "pass_rate": pytest.approx(1.0 / 3.0),
        "total_cost": pytest.approx(2.55),
        "mean_cost": pytest.approx(0.85),
    }


def test_deterministic_blake3_content_hash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("soma.jepa_ledger.now", lambda: "2026-12-07T13:00:00Z")

    ledger_a = ExecutedTransitionLedger(tmp_path / "a" / "world_model" / "transitions.jsonl")
    ledger_b = ExecutedTransitionLedger(tmp_path / "b" / "world_model" / "transitions.jsonl")

    rec_a = ledger_a.record(
        "ctx-1",
        "act-1",
        "out-1",
        goal="goal-1",
        passed=False,
        verifier_id="v1",
        cost=0.5,
        executed=True,
    )
    rec_b = ledger_b.record(
        "ctx-1",
        "act-1",
        "out-1",
        goal="goal-1",
        passed=False,
        verifier_id="v1",
        cost=0.5,
        executed=True,
    )

    assert rec_a["content_hash"].startswith("blake3:")
    assert len(rec_a["content_hash"]) == 7 + 64
    assert rec_a["content_hash"] == rec_b["content_hash"]

    payload_without_hash = {k: v for k, v in rec_a.items() if k != "content_hash"}
    assert rec_a["content_hash"] == soma_contract.content_hash(payload_without_hash)


def test_schema_rejects_unexecuted_or_negative_cost() -> None:
    schema = _load_jepa_transition_schema()
    validator = jsonschema.Draft202012Validator(schema)

    base_doc = {
        "schema": JEPA_TRANSITION_SCHEMA,
        "executed": True,
        "context": "ctx",
        "action": "act",
        "actual_outcome": "out",
        "goal": "goal",
        "hindsight_goal": None,
        "passed": True,
        "verifier_id": "v1",
        "cost": 0.0,
        "ts": "2026-12-07T13:00:00Z",
    }
    validator.validate(base_doc)

    with pytest.raises(jsonschema.ValidationError):
        validator.validate({**base_doc, "executed": False})

    with pytest.raises(jsonschema.ValidationError):
        validator.validate({**base_doc, "cost": -0.1})

    with pytest.raises(jsonschema.ValidationError):
        validator.validate({**base_doc, "ts": "not-a-timestamp"})

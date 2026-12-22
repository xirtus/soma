"""Unit tests for the Tier-1 causal failure wiki (run with the soma venv python)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from failure_wiki import (  # noqa: E402
    WikiImmutableError,
    append_incident,
    append_pattern,
    b3_bytes,
    b3_text,
    compute_wiki_root,
    incident_id_for,
    init_wiki,
    load_wiki,
    pattern_id_for,
    verify_proposal_citations,
    verify_wiki,
)


def _incident(**over):
    doc = {
        "candidate": "fake-wave",
        "candidate_hash": "blake3:" + "a" * 64,
        "task_id": "cascade448:full",
        "step_hash": b3_text("step"),
        "task_cluster": "cascade448",
        "root_cause_tag": "linear_alpha_blend_regression",
        "step_sig": "full448_gate",
        "mechanism": "linear_alpha_merge_cascade",
        "adapter_set": ["sql", "matrix_c99"],
        "alpha_band": [0.65, 0.65],
        "summary": "fake failure",
    }
    doc.update(over)
    return doc


def test_append_verify_and_immutability(tmp_path):
    w = tmp_path / "failure_wiki"
    init_wiki(w, now="2026-01-01T00:00:00Z")
    m0 = (w / "manifest.toml").read_text()
    assert "epoch = 1" in m0

    iid, created = append_incident(w, _incident(), now="2026-01-01T00:01:00Z")
    assert created
    assert iid == incident_id_for("blake3:" + "a" * 64, "cascade448:full", b3_text("step"))
    v = verify_wiki(w)
    assert v["ok"], v["errors"]
    snapshot = load_wiki(w)
    assert snapshot["manifest"]["epoch"] == 2
    assert snapshot["manifest"]["incident_count"] == 1
    assert snapshot["incidents"][0]["knob_fingerprint"]["adapter_set_key"] == "matrix_c99|sql"

    # identical re-append is a no-op, but must not silently rewrite
    iid2, created2 = append_incident(w, _incident(), now="2026-01-01T00:01:00Z")
    assert iid2 == iid and not created2
    assert load_wiki(w)["manifest"]["epoch"] == 2

    # same identity + different body -> hard refuse (append-only)
    with pytest.raises(WikiImmutableError):
        append_incident(w, _incident(summary="different lesson"), now="2026-01-01T00:02:00Z")


def test_manifest_root_and_tamper_detection(tmp_path):
    w = tmp_path / "failure_wiki"
    init_wiki(w)
    append_incident(w, _incident())
    assert compute_wiki_root(w) == load_wiki(w)["manifest"]["root"]
    # tamper with a record
    inc = next((w / "incidents").glob("*.toml"))
    inc.write_text(inc.read_text() + "\n# tampered\n")
    v = verify_wiki(w)
    assert not v["ok"]
    assert any("root" in e for e in v["errors"])


def test_pattern_aggregation_and_citation_gate(tmp_path):
    w = tmp_path / "failure_wiki"
    init_wiki(w)
    iid, _ = append_incident(w, _incident())
    pid = pattern_id_for("cascade448", "linear_alpha_blend_regression", "full448_gate")
    got, created = append_pattern(
        w,
        task_cluster="cascade448",
        root_cause_tag="linear_alpha_blend_regression",
        step_sig="full448_gate",
        incident_ids=[iid],
        summary="test aggregate",
    )
    assert created and got == pid
    root = load_wiki(w)["manifest"]["root"]

    proposal = {
        "wave": 1,
        "task_cluster": "cascade448",
        "task_ids": ["cascade448:full"],
        "wiki_root": root,
        "cited_pattern_ids": [pid],
        "knob_fingerprint": {
            "mechanism": "product_space_ties",
            "adapter_set": ["sql"],
            "alpha_band": [0.65, 0.65],
        },
    }
    okv = verify_proposal_citations(proposal, w)
    assert okv["ok"], okv["reasons"]

    # missing relevant citation
    bad = dict(proposal, cited_pattern_ids=[])
    v = verify_proposal_citations(bad, w)
    assert not v["ok"] and "missing_relevant_pattern_citations" in v["reasons"]
    assert pid in v["missing_relevant"]

    # stale wiki root
    stale = dict(proposal, wiki_root="blake3:" + "0" * 64)
    v = verify_proposal_citations(stale, w)
    assert not v["ok"] and "wiki_root_mismatch" in v["reasons"]

    # unknown citation
    v = verify_proposal_citations(
        dict(proposal, cited_pattern_ids=[pid, "blake3:" + "f" * 64]), w
    )
    assert not v["ok"] and "unknown_pattern_citations" in v["reasons"]


def test_dead_region_structural_exclusion_and_mechanism_escape(tmp_path):
    w = tmp_path / "failure_wiki"
    init_wiki(w)
    iid, _ = append_incident(w, _incident())
    pid, _ = append_pattern(
        w,
        task_cluster="cascade448",
        root_cause_tag="linear_alpha_blend_regression",
        step_sig="full448_gate",
        incident_ids=[iid],
    )
    root = load_wiki(w)["manifest"]["root"]
    base = {
        "task_cluster": "cascade448",
        "wiki_root": root,
        "cited_pattern_ids": [pid],
    }

    # exact same dead region (with an overlapping wider alpha band) -> reject
    dead = dict(
        base,
        knob_fingerprint={
            "mechanism": "linear_alpha_merge_cascade",
            "adapter_set": ["matrix_c99", "sql"],
            "alpha_band": [0.60, 0.70],
        },
    )
    v = verify_proposal_citations(dead, w)
    assert not v["ok"]
    assert "dead_mechanism_adapter_alpha_region" in v["reasons"]
    assert len(v["dead_region_hits"]) == 1

    # same mechanism but non-overlapping alpha band -> allowed (new region)
    other_band = dict(
        base,
        knob_fingerprint={
            "mechanism": "linear_alpha_merge_cascade",
            "adapter_set": ["sql", "matrix_c99"],
            "alpha_band": [0.20, 0.30],
        },
    )
    v = verify_proposal_citations(other_band, w)
    assert v["ok"], v["reasons"]

    # different mechanism, same adapters/band -> allowed ("unless the mechanism changes")
    new_mech = dict(
        base,
        knob_fingerprint={
            "mechanism": "product_space_ties",
            "adapter_set": ["sql", "matrix_c99"],
            "alpha_band": [0.65, 0.65],
        },
    )
    v = verify_proposal_citations(new_mech, w)
    assert v["ok"], v["reasons"]


def test_id_recipes_are_blake3():
    assert b3_text("abc").startswith("blake3:")
    assert len(b3_bytes(b"abc")) == 7 + 64
    assert incident_id_for("candidate", "task", "step").startswith("blake3:")
    assert incident_id_for("candidate", "task", "step") != incident_id_for("candidate", "task", "step2")


def test_empty_wiki_gate_rejects_without_knob(tmp_path):
    w = tmp_path / "failure_wiki"
    init_wiki(w)
    root = load_wiki(w)["manifest"]["root"]
    v = verify_proposal_citations({"wiki_root": root}, w)
    assert not v["ok"]
    assert "missing_knob_fingerprint" in v["reasons"]

# SPDX-License-Identifier: Apache-2.0
"""The contract test vectors (tools/gen_vectors.py). crates/soma-core/tests/contract.rs runs the same files,
so Python and Rust accept and reject exactly the same documents, for the same reason."""
import json
import tomllib
from pathlib import Path

import pytest

import soma_contract as sc

VEC = Path(__file__).parent.parent / "vectors"
CASES = sorted(VEC.glob("*/*.json"))


@pytest.mark.parametrize("path", CASES, ids=lambda p: p.stem)
def test_vector(path):
    v = json.loads(path.read_text())
    if v["expect"] == "version":
        with pytest.raises(sc.ContractError, match="unsupported|unknown"):
            sc.check(v["doc"], allow_draft=v["allow_draft"])
        return
    _, issues = sc.check(v["doc"], allow_draft=v["allow_draft"])
    rules = {r for r, _, _ in issues}
    assert sorted(rules) == v["rules"]
    if v["expect"] == "valid":
        assert issues == []
        sc.validate(v["doc"], allow_draft=v["allow_draft"])
    elif v["expect"] == "schema":
        assert issues and rules == {"schema"}
    else:
        assert v["expect"] in rules, issues
        assert "schema" not in rules


def test_enough_vectors():
    exp = [json.loads(p.read_text())["expect"] for p in CASES]
    assert exp.count("valid") >= 10
    assert sum(e not in ("valid", "version") for e in exp) >= 10
    from soma_contract import rules

    named = {e for e in exp if e not in ("valid", "version", "schema")}
    ids = {"lora-targets", "organ-kind", "organ-weights", "compatible-distinct", "trigger-in-files", "rebase-source", "merge-parents", "base-parent",
           "absorbed-unique", "epoch-receipt-listed", "no-speed-metric", "shard-range", "gate-consistent", "paired-pvalue",
           "paired-gate", "paired-count", "hub-level", "hub-hidden", "reproduce-tolerance", "reproduce-gate"}
    assert named == ids, "every rule has a vector"
    assert rules.RULES.keys() == set(sc.VERSIONS["0.2"])


def test_toml_vectors():
    for p in sorted(VEC.glob("valid/*.toml")):
        sc.validate(tomllib.loads(p.read_text()), allow_draft=True)


def test_organ_example_verifies():
    doc = sc.verify_craft_dir(Path(__file__).parent.parent / "examples" / "struct-layout.craft", allow_draft=True)
    assert doc["kind"] == "organ"
    with pytest.raises(sc.ContractError, match="draft"):
        sc.verify_craft_dir(Path(__file__).parent.parent / "examples" / "struct-layout.craft")


def test_hub_vectors_are_really_signed():
    for name in ("v02-receipt-hub", "v02-receipt-hub-not-reproduced"):
        sc.verify_signature(json.loads((VEC / "valid" / f"{name}.json").read_text())["doc"])


def test_sign_test():
    assert sc.sign_test_p(0, 0) == 1.0
    assert sc.sign_test_p(3, 0) == 0.125
    assert abs(sc.sign_test_p(9, 1) - 11 / 1024) < 1e-15
    assert sc.sign_test_p(0, 7) == 1.0
    p = sc.sign_test_p(1100, 1000)  # big n: no overflow
    assert 0.01 < p < 0.02


def test_v01_schemas_unchanged_by_generator(tmp_path):
    """gen_schemas.py rewrites the v0.1 files; they must come out byte-identical (frozen)."""
    import subprocess
    import sys

    schemas = Path(__file__).parent.parent / "soma_contract" / "schemas"  # the source tree, not an installed copy
    before = {p: p.read_bytes() for p in schemas.rglob("*.json")}
    subprocess.run([sys.executable, str(Path(__file__).parent.parent / "tools" / "gen_schemas.py")], check=True, capture_output=True)
    after = {p: p.read_bytes() for p in schemas.rglob("*.json")}
    assert before == after

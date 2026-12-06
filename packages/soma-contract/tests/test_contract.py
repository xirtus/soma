# SPDX-License-Identifier: Apache-2.0
import json
import shutil
from pathlib import Path

import pytest

import soma_contract as sc

EX = Path(__file__).parent.parent / "examples"
DEMO = EX / "demo.soma"
CRAFT = DEMO / "crafts" / "rust-nostd.craft"


def test_examples_validate_and_link():
    m = sc.load(DEMO / "manifest.toml", "manifest")
    e1 = sc.load(DEMO / "epochs" / "epoch_0001.toml", "epoch")
    e0 = sc.load(DEMO / "epochs" / "epoch_0000.toml", "epoch")
    assert m["active_epoch_hash"] == sc.content_hash(e1)
    assert e1["parent_hash"] == sc.content_hash(e0)
    craft = sc.verify_craft_dir(CRAFT, expect_hash=e1["crafts"][0]["hash"], base_hash=e1["spine"]["hash"])
    r = sc.load(CRAFT / "receipts" / "self.json", "receipt")
    sc.check_receipt_matches(r, subject_hash=sc.content_hash(craft), base_hash=craft["base"]["hash"])
    assert e1["receipts"][0]["hash"] == sc.content_hash(r)
    b = sc.load(EX / "eval_report.baseline.json", "eval_report")
    c = sc.load(EX / "eval_report.candidate.json", "eval_report")
    assert r["results"]["baseline_report"] == sc.content_hash(b)
    assert r["results"]["candidate_report"] == sc.content_hash(c)
    assert c["target"]["crafts"] == [sc.content_hash(craft)]


def test_canonical_json_matches_rfc8785():
    assert sc.canonical_json({"b": 1, "a": [1.0, 0.5, 1e21, 1e-7, 0.00001, -0.0, 100.0, 1.5e300]}) == (
        b'{"a":[1,0.5,1e+21,1e-7,0.00001,0,100,1.5e+300],"b":1}'
    )
    assert sc.canonical_json({"€": "é\n", "a": None, "A": True}) == '{"A":true,"a":null,"€":"é\\n"}'.encode()
    with pytest.raises(sc.ContractError):
        sc.canonical_json({"x": float("nan")})


def test_hash_ignores_signature_and_key_order():
    a = {"schema": "soma.manifest/0.1", "bundle": "x", "active_epoch": 0}
    b = {"active_epoch": 0, "bundle": "x", "schema": "soma.manifest/0.1", "signature": {"alg": "ed25519"}}
    assert sc.content_hash(a) == sc.content_hash(b)


def test_tampered_craft_is_rejected(tmp_path):
    d = tmp_path / "c.craft"
    shutil.copytree(CRAFT, d)
    sc.verify_craft_dir(d)
    (d / "adapters" / "adapters.safetensors").write_bytes(b"\x01" * 64)
    with pytest.raises(sc.ContractError, match="does not match"):
        sc.verify_craft_dir(d)


def test_undeclared_and_unsafe_files_rejected(tmp_path):
    d = tmp_path / "c.craft"
    shutil.copytree(CRAFT, d)
    (d / "extra.txt").write_text("x")
    with pytest.raises(sc.ContractError, match="undeclared"):
        sc.verify_craft_dir(d)
    (d / "extra.txt").unlink()
    text = (d / "craft.toml").read_text().replace("adapters/adapters.safetensors", "adapters/adapters.pkl")
    (d / "craft.toml").write_text(text)
    with pytest.raises(sc.ContractError, match="not allowed"):
        sc.verify_craft_dir(d)


def test_wrong_base_rejected():
    with pytest.raises(sc.ContractError, match="built for base"):
        sc.verify_craft_dir(CRAFT, base_hash=sc.hash_bytes(b"other"))


def test_unknown_fields_and_versions_rejected():
    m = sc.load(DEMO / "manifest.toml")
    with pytest.raises(sc.ContractError):
        sc.validate({**m, "surprise": 1})
    sc.validate({**m, "ext": {"surprise": 1}})
    with pytest.raises(sc.ContractError, match="unsupported"):
        sc.validate({**m, "schema": "soma.manifest/0.3"})


def test_receipt_gate_must_be_consistent():
    craft = sc.load(CRAFT / "craft.toml")
    r = json.loads((CRAFT / "receipts" / "self.json").read_text())
    r["results"]["candidate"]["general_pass_rate"] = 0.5
    with pytest.raises(sc.ContractError, match="own numbers"):
        sc.check_receipt_matches(r, subject_hash=sc.content_hash(craft), base_hash=craft["base"]["hash"])
    with pytest.raises(sc.ContractError, match="different subject"):
        sc.check_receipt_matches(r, subject_hash=sc.hash_bytes(b"x"), base_hash=craft["base"]["hash"])


def test_sign_and_verify():
    doc = sc.load(DEMO / "manifest.toml")
    signed = sc.sign(doc, "11" * 32)
    sc.validate(signed)
    key = sc.verify_signature(signed)
    assert sc.content_hash(signed) == sc.content_hash(doc)
    with pytest.raises(sc.ContractError, match="not trusted"):
        sc.verify_signature(signed, trusted_keys=["ed25519:" + "00" * 32])
    sc.verify_signature(signed, trusted_keys=[key])
    with pytest.raises(sc.ContractError, match="bad signature"):
        sc.verify_signature({**signed, "active_epoch": 7})


def test_gate_rule():
    assert sc.evaluate_gate({"a": 0.5, "b": 0.9}, {"a": 0.6, "b": 0.9}, "a", 0.1, 0.0) == (True, [])
    ok, why = sc.evaluate_gate({"a": 0.5, "b": 0.9}, {"a": 0.6, "b": 0.8}, "a", 0.02, 0.05)
    assert not ok and "b: dropped" in why[0]
    ok, why = sc.evaluate_gate({"a": 0.5, "b": 0.9}, {"a": 0.6}, "a", 0.02, 0.05)
    assert not ok and "missing" in why[0]
    assert not sc.evaluate_gate({"a": 0.5}, {"a": 0.5}, "a", 0.01, 0.0)[0]


def test_base_hash_leaves_out_the_documents_that_describe_the_folder(tmp_path):
    """A2: base.toml states the folder's hash, so it is not part of it; the same for weights.toml (0.3 draft).
    A folder without them hashes as before, so no existing base hash changes."""
    base = tmp_path / "base"
    (base / "sub").mkdir(parents=True)
    (base / "model.safetensors").write_bytes(b"weights")
    (base / "config.json").write_text("{}")
    (base / "sub" / "base.toml").write_text("not at the top level: hashed like any file")
    plain = sc.tree_hash(base)
    assert plain == "blake3:d58952ec8c0bbaba1d83de72761d3facd216af6c4f2e3706c30562b03b590172"  # crates/soma-core/tests/bundle.rs pins the same value
    assert sc.base_hash(base) == plain
    (base / "base.toml").write_text('schema = "soma.base/0.2"')
    (base / "weights.toml").write_text('schema = "soma.weights/0.3"')
    assert sc.base_hash(base) == plain != sc.tree_hash(base)
    (base / "config.json").write_text("{ }")
    assert sc.base_hash(base) != plain

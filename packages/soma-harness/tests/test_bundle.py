# SPDX-License-Identifier: GPL-3.0-or-later
import json
import os
import shutil

import pytest

import soma_contract as sc
from soma import Bundle, BundleError
from soma.util import atomic_write

from conftest import BASE, make_craft


def passing_receipt(craft_dir, base=BASE, passed=True):
    doc = sc.load(craft_dir / "craft.toml")
    return {
        "schema": "soma.receipt/0.1",
        "subject": {"kind": "craft", "name": doc["name"], "version": doc["version"], "hash": sc.content_hash(doc)},
        "base": base,
        "suite": {"id": "t", "version": "0.1.0", "hash": sc.hash_bytes(b"s"), "visibility": "public"},
        "attestation": {"level": "self", "verifier_id": "test"},
        "results": {"primary_metric": "pass_rate", "baseline": {"pass_rate": 0.5}, "candidate": {"pass_rate": 0.6 if passed else 0.5}},
        "gate": {"passed": passed, "policy": {"min_delta": 0.05, "max_regression": 0.0}},
        "issued_at": "2026-12-05T17:00:00Z",
    }


def add(bundle, craft_dir, **kw):
    doc, staged = bundle.stage_craft(craft_dir)
    ref = {"name": doc["name"], "version": doc["version"], "hash": sc.content_hash(doc)}
    cand = bundle.propose(add_crafts=[ref], reason="test")
    return bundle.promote(cand, receipts=[passing_receipt(craft_dir)], staged_crafts=[staged], **kw)


def test_init_creates_valid_epoch_zero(bundle):
    e = bundle.active()
    assert e["epoch"] == 0 and "parent" not in e
    assert bundle.manifest()["active_epoch_hash"] == sc.content_hash(e)
    assert bundle.journal()[0]["action"] == "init"
    with pytest.raises(BundleError):
        Bundle.init(bundle.root, name="t", base=BASE)


def test_promote_then_rollback_then_forward(bundle, craft):
    e1 = add(bundle, craft)
    assert bundle.active()["epoch"] == 1 and e1["parent"] == 0
    assert e1["crafts"][0]["path"] == "crafts/rust-nostd@0.1.0.craft"
    assert bundle.verify()["epoch"] == 1
    assert not list((bundle.root / "staging").glob("*.craft"))
    assert len(list((bundle.root / e1["crafts"][0]["path"] / "receipts").glob("*.json"))) == 1

    assert bundle.rollback()["epoch"] == 0
    assert bundle.active().get("crafts") is None
    assert bundle.epochs() == [0, 1]  # nothing deleted
    assert bundle.rollback(to=1)["epoch"] == 1
    assert [j["action"] for j in bundle.journal()] == ["init", "promote", "rollback", "rollback"]
    with pytest.raises(BundleError, match="already active"):
        bundle.rollback(to=1)


def test_promotion_needs_passing_receipt_for_exact_craft(bundle, craft, tmp_path):
    doc, staged = bundle.stage_craft(craft)
    ref = {"name": doc["name"], "version": doc["version"], "hash": sc.content_hash(doc)}
    cand = bundle.propose(add_crafts=[ref])
    with pytest.raises(BundleError, match="no passing receipt"):
        bundle.promote(cand, staged_crafts=[staged])
    with pytest.raises(BundleError, match="no passing receipt"):
        bundle.promote(cand, receipts=[passing_receipt(craft, passed=False)], staged_crafts=[staged])
    other = make_craft(tmp_path / "o", name="other")
    with pytest.raises(BundleError, match="no passing receipt"):
        bundle.promote(cand, receipts=[passing_receipt(other)], staged_crafts=[staged])
    wrong_base = {**BASE, "hash": sc.hash_bytes(b"x")}
    with pytest.raises(BundleError, match="no passing receipt"):
        bundle.promote(cand, receipts=[passing_receipt(craft, base=wrong_base)], staged_crafts=[staged])
    lying = passing_receipt(craft)
    lying["results"]["candidate"]["pass_rate"] = 0.5
    with pytest.raises(sc.ContractError, match="own numbers"):
        bundle.promote(cand, receipts=[lying], staged_crafts=[staged])
    assert bundle.active()["epoch"] == 0 and bundle.epochs() == [0]


def test_craft_for_another_base_cannot_be_staged(bundle, tmp_path):
    c = make_craft(tmp_path / "x", base={**BASE, "hash": sc.hash_bytes(b"different")})
    with pytest.raises(sc.ContractError, match="built for base"):
        bundle.stage_craft(c)


def test_stale_candidate_is_refused(bundle, craft, tmp_path):
    stale = bundle.propose(reason="stale")
    add(bundle, craft)
    with pytest.raises(BundleError, match="stale"):
        bundle.promote(stale, require_receipt=False)


def test_new_version_replaces_old_and_old_epoch_still_loads(bundle, craft, tmp_path):
    add(bundle, craft)
    v2 = make_craft(tmp_path / "v2", version="0.2.0", payload=b"\x01" * 32)
    e2 = add(bundle, v2)
    assert [c["version"] for c in e2["crafts"]] == ["0.2.0"]
    assert bundle.verify(1)["crafts"][0]["version"] == "0.1.0"
    bundle.rollback()
    assert bundle.verify()["crafts"][0]["version"] == "0.1.0"


def test_tampering_is_detected(bundle, craft):
    e1 = add(bundle, craft)
    w = bundle.root / e1["crafts"][0]["path"] / "adapters" / "adapters.safetensors"
    w.write_bytes(b"\xff" * 32)
    with pytest.raises(sc.ContractError, match="does not match"):
        bundle.verify()
    bundle.rollback()  # epoch 0 has no crafts, still intact
    with pytest.raises(sc.ContractError):
        bundle.rollback(to=1)  # refuses to flip onto a damaged epoch
    assert bundle.active()["epoch"] == 0


def test_edited_epoch_file_is_detected(bundle, craft):
    add(bundle, craft)
    p = bundle.epoch_path(1)
    p.write_text(p.read_text().replace('reason = "test"', 'reason = "edited"'))
    with pytest.raises(BundleError, match="does not match the hash"):
        bundle.active()


def test_crash_before_rename_leaves_old_manifest(bundle, craft, monkeypatch):
    before = (bundle.root / "manifest.toml").read_text()

    real = os.replace

    def boom(src, dst):
        if str(dst).endswith("manifest.toml"):
            raise OSError("power cut")
        return real(src, dst)

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError):
        add(bundle, craft)
    monkeypatch.undo()
    assert (bundle.root / "manifest.toml").read_text() == before
    assert bundle.active()["epoch"] == 0
    assert not list(bundle.root.glob(".manifest*.tmp"))
    # the orphaned epoch_0001 file is harmless: the next promotion takes the next free number
    e = add(bundle, make_craft(bundle.root.parent / "again", version="0.1.1"))
    assert e["epoch"] == 2 and e["parent"] == 0 and bundle.active()["epoch"] == 2


def test_atomic_write_replaces_whole_file(tmp_path):
    p = tmp_path / "f"
    atomic_write(p, "one")
    atomic_write(p, "two")
    assert p.read_text() == "two" and [x.name for x in tmp_path.iterdir()] == ["f"]

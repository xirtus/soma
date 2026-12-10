# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for Wave 37: Zero-Downtime Portable `.soma-pack` Snapshot & Migration."""
from __future__ import annotations

import io
import json
import tarfile
from pathlib import Path

import pytest

import soma_contract as sc
from soma import Bundle
from soma.snapshot import (
    LIVING_DIRS,
    PACK_MANIFEST_NAME,
    SnapshotError,
    export_soma_pack,
    import_soma_pack,
)

from conftest import BASE, make_craft


def _passing_receipt(craft_dir: Path, base: dict = BASE) -> dict:
    doc = sc.load(craft_dir / "craft.toml")
    return {
        "schema": "soma.receipt/0.1",
        "subject": {
            "kind": "craft",
            "name": doc["name"],
            "version": doc["version"],
            "hash": sc.content_hash(doc),
        },
        "base": base,
        "suite": {
            "id": "snapshot-suite",
            "version": "0.1.0",
            "hash": sc.hash_bytes(b"snapshot-suite"),
            "visibility": "public",
        },
        "attestation": {"level": "self", "verifier_id": "test"},
        "results": {
            "primary_metric": "pass_rate",
            "baseline": {"pass_rate": 0.5},
            "candidate": {"pass_rate": 0.75},
        },
        "gate": {"passed": True, "policy": {"min_delta": 0.05, "max_regression": 0.0}},
        "issued_at": "2026-12-06T12:00:00Z",
    }


def _build_rich_bundle(tmp_path: Path) -> Bundle:
    """Create a rich `.soma` bundle with crafts, handbooks, world_model, plasticity, epigenetics, rsi, etc."""
    bundle = Bundle.init(tmp_path / "living.soma", name="living-organism", base=BASE)

    # 1. Stage and promote a craft + handbook into epoch 1.
    craft_src = make_craft(
        tmp_path / "craft_src",
        name="rust-nostd",
        version="0.2.0",
        payload=b"SOMA_LORA_WEIGHTS_" * 128,
    )
    craft_doc, staged_craft = bundle.stage_craft(craft_src)
    craft_ref = {
        "name": craft_doc["name"],
        "version": craft_doc["version"],
        "hash": sc.content_hash(craft_doc),
    }

    hb_dir = bundle.root / "handbooks" / "systems.handbook"
    hb_dir.mkdir(parents=True, exist_ok=True)
    (hb_dir / "01_memory.md").write_text("# Memory Safety\nAlways verify lifetimes.\n", encoding="utf-8")
    (hb_dir / "02_concurrency.md").write_text("# Concurrency\nPrefer message passing.\n", encoding="utf-8")
    hb_ref = {
        "name": "systems",
        "version": "0.1.0",
        "hash": sc.tree_hash(hb_dir),
        "path": "handbooks/systems.handbook",
    }

    cand = bundle.propose(
        add_crafts=[craft_ref],
        add_handbooks=[hb_ref],
        reason="promote craft and systems handbook",
    )
    bundle.promote(cand, receipts=[_passing_receipt(craft_src)], staged_crafts=[staged_craft])

    # 2. Populate identity, skills, experience.
    (bundle.root / "identity" / "persona.json").write_text(
        json.dumps({"name": "soma-alpha", "values": ["rigor", "verification"]}, indent=2) + "\n",
        encoding="utf-8",
    )
    (bundle.root / "skills" / "debugging.md").write_text("# Debugging Skill\nIsolate & bisect.\n", encoding="utf-8")
    (bundle.root / "experience" / "traces.jsonl").write_text(
        json.dumps({"turn": 1, "reward": 0.92, "topic": "rust"}) + "\n",
        encoding="utf-8",
    )

    # 3. Populate world_model, plasticity, epigenetics, rsi ledger.
    (bundle.root / "world_model").mkdir(parents=True, exist_ok=True)
    (bundle.root / "world_model" / "critic_state.json").write_text(
        json.dumps({"version": 3, "calibration_ece": 0.04, "weights": [0.1, 0.2, 0.7]}) + "\n",
        encoding="utf-8",
    )

    (bundle.root / "plasticity").mkdir(parents=True, exist_ok=True)
    (bundle.root / "plasticity" / "relational_graph.json").write_text(
        json.dumps({"nodes": [{"id": "n1", "kind": "concept", "label": "ownership"}], "edges": []}) + "\n",
        encoding="utf-8",
    )
    (bundle.root / "plasticity" / "epistemic_ledger.json").write_text(
        json.dumps({"entries": [{"claim": "no_std works", "confidence": 0.95}]}) + "\n",
        encoding="utf-8",
    )

    (bundle.root / "epigenetics").mkdir(parents=True, exist_ok=True)
    (bundle.root / "epigenetics" / "scaffold.json").write_text(
        json.dumps({"schema": "soma.epigenetics/0.1", "temperature": 0.3, "retry_budget": 2}) + "\n",
        encoding="utf-8",
    )

    (bundle.root / "rsi").mkdir(parents=True, exist_ok=True)
    (bundle.root / "rsi" / "ledger.jsonl").write_text(
        json.dumps({"cycle": 1, "delta_pass_rate": 0.25, "accepted": True}) + "\n"
        + json.dumps({"cycle": 2, "delta_pass_rate": 0.08, "accepted": True}) + "\n",
        encoding="utf-8",
    )

    # 4. Put ephemeral scratch data in staging/ (must be excluded by default).
    (bundle.root / "staging" / "scratch.tmp").write_text("ephemeral staging payload\n", encoding="utf-8")

    return bundle


def _collect_relative_files(root: Path, *, include_staging: bool = False) -> dict[str, bytes]:
    dirs = LIVING_DIRS + (("staging",) if include_staging else ())
    out: dict[str, bytes] = {"manifest.toml": (root / "manifest.toml").read_bytes()}
    for d in dirs:
        sub = root / d
        if not sub.is_dir():
            continue
        for p in sorted(sub.rglob("*")):
            rel = p.relative_to(root)
            if any(part.startswith(".") for part in rel.parts):
                continue
            if p.is_file():
                out[rel.as_posix()] = p.read_bytes()
    return out


def test_export_import_roundtrip_bit_for_bit(tmp_path: Path):
    src_bundle = _build_rich_bundle(tmp_path)
    pack_path = tmp_path / "exports" / "living.soma-pack"

    exp = export_soma_pack(src_bundle, pack_path)
    assert Path(exp["pack_path"]) == pack_path
    assert pack_path.is_file()
    assert exp["spine_hash"] == BASE["hash"]
    assert exp["active_epoch"] == 1
    assert exp["file_count"] > 10
    assert exp["uncompressed_bytes"] > 0
    assert exp["compressed_bytes"] == pack_path.stat().st_size
    assert exp["compression_ratio"] > 0
    assert exp["pack_hash"] == sc.hash_file(pack_path)

    # Inspect embedded PACK_MANIFEST.json directly in the tar.xz archive.
    with tarfile.open(pack_path, mode="r:xz") as tf:
        names = tf.getnames()
        assert PACK_MANIFEST_NAME in names
        assert not any(n.startswith("staging/") for n in names)
        manifest_doc = json.loads(tf.extractfile(PACK_MANIFEST_NAME).read().decode("utf-8"))
        assert manifest_doc["spine_hash"] == BASE["hash"]
        assert manifest_doc["active_epoch"] == 1
        assert manifest_doc["total_archive_bytes"] == exp["uncompressed_bytes"]
        assert len(manifest_doc["files"]) == exp["file_count"]
        assert "world_model/critic_state.json" in manifest_doc["files"]
        assert "plasticity/relational_graph.json" in manifest_doc["files"]
        assert "epigenetics/scaffold.json" in manifest_doc["files"]
        assert "rsi/ledger.jsonl" in manifest_doc["files"]

    # Import into a fresh destination directory and verify bit-for-bit equality.
    dest_dir = tmp_path / "migrated" / "living.soma"
    imp = import_soma_pack(pack_path, dest_dir)
    assert imp == {
        "bundle_dir": str(dest_dir),
        "verified": True,
        "spine_hash": BASE["hash"],
        "active_epoch": 1,
        "file_count": exp["file_count"],
    }

    imported_bundle = Bundle(dest_dir)
    verified = imported_bundle.verify()
    assert verified["epoch"] == 1
    assert verified["spine"]["hash"] == BASE["hash"]

    # Staging file was excluded by default, while staging/ directory still exists cleanly.
    assert (dest_dir / "staging").is_dir()
    assert not (dest_dir / "staging" / "scratch.tmp").exists()

    # Bit-for-bit equality across all living organism state files.
    src_files = _collect_relative_files(src_bundle.root, include_staging=False)
    dst_files = _collect_relative_files(dest_dir, include_staging=False)
    assert set(src_files.keys()) == set(dst_files.keys())
    for rel, content in src_files.items():
        assert dst_files[rel] == content, f"mismatch in {rel}"


def test_export_include_staging_flag(tmp_path: Path):
    src_bundle = _build_rich_bundle(tmp_path)
    pack_path = tmp_path / "with_staging.soma-pack"

    exp = export_soma_pack(src_bundle, pack_path, include_staging=True)
    dest_dir = tmp_path / "dest_staging.soma"
    imp = import_soma_pack(pack_path, dest_dir)

    assert imp["verified"] is True
    assert imp["file_count"] == exp["file_count"]
    assert (dest_dir / "staging" / "scratch.tmp").read_text(encoding="utf-8") == "ephemeral staging payload\n"


def test_export_refuses_corrupted_live_bundle(tmp_path: Path):
    src_bundle = _build_rich_bundle(tmp_path)
    # Tamper with an active craft adapter on disk.
    adapter = src_bundle.root / "crafts" / "rust-nostd@0.2.0.craft" / "adapters" / "adapters.safetensors"
    adapter.write_bytes(b"CORRUPTED_WEIGHTS")

    pack_path = tmp_path / "should_not_exist.soma-pack"
    with pytest.raises(sc.ContractError):
        export_soma_pack(src_bundle, pack_path)
    assert not pack_path.exists()


def test_import_tamper_detection_fails_closed_and_cleans_up(tmp_path: Path):
    src_bundle = _build_rich_bundle(tmp_path)
    good_pack = tmp_path / "good.soma-pack"
    export_soma_pack(src_bundle, good_pack)

    # Rebuild the archive with a single flipped byte in `rsi/ledger.jsonl` while keeping PACK_MANIFEST.json intact.
    tampered_pack = tmp_path / "tampered.soma-pack"
    with tarfile.open(good_pack, mode="r:xz") as src_tf, tarfile.open(tampered_pack, mode="w:xz") as dst_tf:
        for m in src_tf.getmembers():
            raw = src_tf.extractfile(m).read()
            if m.name == "rsi/ledger.jsonl":
                raw = raw + b'{"cycle": 999, "tampered": true}\n'
            info = tarfile.TarInfo(name=m.name)
            info.size = len(raw)
            info.mode = 0o644
            dst_tf.addfile(info, io.BytesIO(raw))

    dest_dir = tmp_path / "clean_dest" / "restored.soma"
    with pytest.raises(SnapshotError, match="BLAKE3 hash mismatch"):
        import_soma_pack(tampered_pack, dest_dir)

    # Must fail closed and leave no partial destination or staging directories behind.
    assert not dest_dir.exists()
    assert not list(dest_dir.parent.glob(".soma-import-*"))


def test_import_tampered_manifest_and_craft_caught_by_bundle_verify(tmp_path: Path):
    """Even if an attacker updates PACK_MANIFEST.json hashes, Bundle.verify() rejects tampered crafts and cleans up."""
    src_bundle = _build_rich_bundle(tmp_path)
    good_pack = tmp_path / "good2.soma-pack"
    export_soma_pack(src_bundle, good_pack)

    target_rel = "crafts/rust-nostd@0.2.0.craft/adapters/adapters.safetensors"
    evil_bytes = b"EVIL_CRAFT_PAYLOAD"
    tampered_pack = tmp_path / "rehashed_tampered.soma-pack"

    with tarfile.open(good_pack, mode="r:xz") as src_tf:
        entries = {m.name: src_tf.extractfile(m).read() for m in src_tf.getmembers()}

    manifest = json.loads(entries[PACK_MANIFEST_NAME].decode("utf-8"))
    entries[target_rel] = evil_bytes
    manifest["files"][target_rel] = {"blake3": sc.hash_bytes(evil_bytes), "size": len(evil_bytes)}
    entries[PACK_MANIFEST_NAME] = json.dumps(manifest).encode("utf-8")

    with tarfile.open(tampered_pack, mode="w:xz") as dst_tf:
        for name, raw in entries.items():
            info = tarfile.TarInfo(name=name)
            info.size = len(raw)
            info.mode = 0o644
            dst_tf.addfile(info, io.BytesIO(raw))

    dest_dir = tmp_path / "rehashed_dest" / "restored.soma"
    with pytest.raises(sc.ContractError):
        import_soma_pack(tampered_pack, dest_dir)

    assert not dest_dir.exists()
    assert not list(dest_dir.parent.glob(".soma-import-*"))


@pytest.mark.parametrize(
    "malicious_name",
    [
        "../../escape.txt",
        "crafts/../../../escape.txt",
        "/etc/passwd",
        "crafts\\..\\..\\escape.txt",
    ],
)
def test_import_blocks_tar_slip_path_traversal(tmp_path: Path, malicious_name: str):
    malicious_pack = tmp_path / "tarslip.soma-pack"
    with tarfile.open(malicious_pack, mode="w:xz") as tf:
        payload = b"pwned"
        info = tarfile.TarInfo(name=malicious_name)
        info.size = len(payload)
        info.mode = 0o644
        tf.addfile(info, io.BytesIO(payload))

    dest_dir = tmp_path / "sandbox" / "target.soma"
    with pytest.raises(PermissionError):
        import_soma_pack(malicious_pack, dest_dir)

    assert not dest_dir.exists()
    assert not (tmp_path / "escape.txt").exists()
    assert not list(dest_dir.parent.glob(".soma-import-*"))


def test_import_blocks_symlink_and_hardlink_attacks(tmp_path: Path):
    # Symlink attack
    sym_pack = tmp_path / "symlink.soma-pack"
    with tarfile.open(sym_pack, mode="w:xz") as tf:
        info = tarfile.TarInfo(name="identity/leak")
        info.type = tarfile.SYMTYPE
        info.linkname = "/etc/passwd"
        tf.addfile(info)

    dest_sym = tmp_path / "sym_sandbox" / "target.soma"
    with pytest.raises(PermissionError, match="symlink/hardlink"):
        import_soma_pack(sym_pack, dest_sym)
    assert not dest_sym.exists()
    assert not list(dest_sym.parent.glob(".soma-import-*"))

    # Hardlink attack
    lnk_pack = tmp_path / "hardlink.soma-pack"
    with tarfile.open(lnk_pack, mode="w:xz") as tf:
        info = tarfile.TarInfo(name="identity/hardleak")
        info.type = tarfile.LNKTYPE
        info.linkname = "/etc/passwd"
        tf.addfile(info)

    dest_lnk = tmp_path / "lnk_sandbox" / "target.soma"
    with pytest.raises(PermissionError, match="symlink/hardlink"):
        import_soma_pack(lnk_pack, dest_lnk)
    assert not dest_lnk.exists()
    assert not list(dest_lnk.parent.glob(".soma-import-*"))

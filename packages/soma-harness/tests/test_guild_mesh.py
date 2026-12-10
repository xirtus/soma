# SPDX-License-Identifier: GPL-3.0-or-later
"""Wave 2C tests: Live Multi-Node Guild & Speculative Market Mesh."""
from __future__ import annotations

import urllib.request
from pathlib import Path

import pytest

import soma_contract as sc
from egm.organs_ecology import build_organ_ecology
from soma import Bundle
from soma.guild import GuildClient, GuildError
from soma.guild_mesh import LocalSignedHub, SovereignGuildMesh
from soma.swarm import SovereignSwarm

SHARED_SPINE = {
    "model_id": "soma/shared-spine-8b",
    "hash": sc.hash_bytes(b"shared-sovereign-spine-wave2c"),
    "quantization": "mlx-4bit",
}


def _mount_organ(bundle: Bundle, organ_craft_dir: Path) -> Path:
    doc, staged = bundle.stage_craft(organ_craft_dir)
    cand = bundle.propose(
        add_crafts=[
            {
                "name": doc["name"],
                "version": doc["version"],
                "hash": sc.content_hash(doc),
                "mount": "on_demand",
            }
        ],
        reason=f"mount {doc['name']} organ",
    )
    bundle.promote(cand, staged_crafts=[staged], require_receipt=False)
    ref = bundle.active()["crafts"][0]
    return bundle.craft_dir(ref)


@pytest.fixture
def guild_mesh_env(tmp_path: Path):
    """Spin up a live Ed25519-signed HTTP hub + 2 sovereign peer bundles sharing one BLAKE3 Spine."""
    organs = build_organ_ecology(
        tmp_path / "ecology",
        base_model_id=SHARED_SPINE["model_id"],
        base_hash=SHARED_SPINE["hash"],
    )

    abi_bundle = Bundle.init(tmp_path / "abi.soma", name="abi", base=SHARED_SPINE)
    kernel_bundle = Bundle.init(tmp_path / "kernel.soma", name="kernel", base=SHARED_SPINE)

    abi_craft_dir = _mount_organ(abi_bundle, organs["struct-layout"])
    kernel_craft_dir = _mount_organ(kernel_bundle, organs["mmio-invariants"])

    swarm = SovereignSwarm(spine_hash=SHARED_SPINE["hash"])
    swarm.register("abi", abi_bundle, domains=["abi", "rust", "c"])
    swarm.register("kernel", kernel_bundle, domains=["kernel", "mmio", "hardware"])

    hub = LocalSignedHub(tmp_path / "hub", hub_id="wave2c-test-hub")
    mesh = SovereignGuildMesh(hub, swarm)

    try:
        yield {
            "tmp_path": tmp_path,
            "organs": organs,
            "abi_bundle": abi_bundle,
            "kernel_bundle": kernel_bundle,
            "abi_craft_dir": abi_craft_dir,
            "kernel_craft_dir": kernel_craft_dir,
            "swarm": swarm,
            "hub": hub,
            "mesh": mesh,
        }
    finally:
        hub.close()


def test_live_hub_serves_signed_metadata_and_craft_endpoints(guild_mesh_env):
    """Verify live HTTP hub serves signed hub/index/revoked JSON and craft files, and rejects untrusted keys."""
    hub: LocalSignedHub = guild_mesh_env["hub"]
    mesh: SovereignGuildMesh = guild_mesh_env["mesh"]
    abi_craft_dir: Path = guild_mesh_env["abi_craft_dir"]

    info = mesh.client.fetch_hub_info()
    assert info["hub"] == "wave2c-test-hub"
    assert info["public_key"] == hub.pub_key

    craft_hash = hub.publish_craft(abi_craft_dir, channel="canary")
    idx = mesh.client.fetch_index()
    assert len(idx["crafts"]) == 1
    assert idx["crafts"][0]["hash"] == craft_hash

    doc = sc.load(abi_craft_dir / "craft.toml", "craft")
    alias_url = f"{hub.url}/v0/crafts/{doc['name']}@{doc['version']}.craft/craft.toml"
    with urllib.request.urlopen(alias_url, timeout=5.0) as resp:
        assert resp.status == 200
        assert doc["name"].encode("utf-8") in resp.read()

    # An unpinned / wrong public key must fail closed on signature verification.
    wrong_key = "ed25519:" + ("00" * 32)
    untrusted_client = GuildClient(hub.url, trusted_keys=[wrong_key])
    with pytest.raises(GuildError, match="signature verification failed"):
        untrusted_client.fetch_index()


def test_publish_and_sync_promotes_verified_egm_organ(guild_mesh_env):
    """Donor abi.soma publishes verified EGM organ -> kernel.soma pulls over HTTP -> passes local gate & promotes."""
    mesh: SovereignGuildMesh = guild_mesh_env["mesh"]
    kernel_bundle: Bundle = guild_mesh_env["kernel_bundle"]
    abi_craft_dir: Path = guild_mesh_env["abi_craft_dir"]

    epoch_before = kernel_bundle.active()["epoch"]
    eval_calls: list[Path] = []

    def passing_local_gate(bundle: Bundle, staged_path: Path) -> tuple[bool, float, float]:
        eval_calls.append(staged_path)
        assert bundle.root == kernel_bundle.root
        # Verify the staged craft is cryptographically intact before scoring
        sc.verify_craft_dir(staged_path, base_hash=SHARED_SPINE["hash"])
        return True, 0.70, 0.95

    res = mesh.publish_and_sync(
        "abi",
        abi_craft_dir,
        "kernel",
        local_eval_fn=passing_local_gate,
        channel="canary",
    )

    assert len(eval_calls) == 1
    assert res["accepted"] is True
    assert res["promoted"] is True
    assert res["epoch"] == epoch_before + 1
    assert res["baseline_score"] == pytest.approx(0.70)
    assert res["candidate_score"] == pytest.approx(0.95)

    active = kernel_bundle.active()
    assert active["epoch"] == epoch_before + 1
    mounted_hashes = {ref["hash"] for ref in active["crafts"]}
    assert res["craft_hash"] in mounted_hashes

    # Soma runtime on kernel was reloaded and sees the newly promoted EGM organ.
    kernel_soma = mesh.swarm.members["kernel"].soma
    assert kernel_soma.epoch["epoch"] == epoch_before + 1
    assert "struct-layout" in {o.name for o in kernel_soma.mounted_organs()}

    # Market ledger recorded the verified trade, and staging/ is clean.
    assert len(mesh.market.ledger) == 1
    assert mesh.market.ledger[0]["craft_hash"] == res["craft_hash"]
    pulled_dir = kernel_bundle.root / "staging" / "pulled"
    assert not list(pulled_dir.glob("*.craft"))


def test_publish_and_sync_rejects_and_discards_regressive_craft(guild_mesh_env):
    """Regressive craft pulled over HTTP is rejected by kernel.soma's local gate and discarded cleanly."""
    mesh: SovereignGuildMesh = guild_mesh_env["mesh"]
    kernel_bundle: Bundle = guild_mesh_env["kernel_bundle"]
    regressive_craft_dir: Path = guild_mesh_env["organs"]["protocol-frame"]

    epoch_before = kernel_bundle.active()["epoch"]
    crafts_before = [ref["hash"] for ref in kernel_bundle.active()["crafts"]]

    def rejecting_local_gate(bundle: Bundle, staged_path: Path) -> tuple[bool, float, float]:
        assert bundle.root == kernel_bundle.root
        assert staged_path.is_dir()
        return False, 0.88, 0.42

    res = mesh.publish_and_sync(
        "abi",
        regressive_craft_dir,
        "kernel",
        local_eval_fn=rejecting_local_gate,
        channel="canary",
    )

    assert res["accepted"] is False
    assert res["promoted"] is False
    assert res["staged_path"] is None
    assert res["epoch"] == epoch_before
    assert res["candidate_score"] < res["baseline_score"]

    # kernel.soma's live epoch and mounted crafts are completely untouched.
    assert kernel_bundle.active()["epoch"] == epoch_before
    assert [ref["hash"] for ref in kernel_bundle.active()["crafts"]] == crafts_before
    assert len(mesh.market.ledger) == 0

    # Both staging/ and staging/pulled/ have zero leftover craft directories.
    staging_root = kernel_bundle.root / "staging"
    leftover_crafts = list(staging_root.rglob("*.craft"))
    assert leftover_crafts == []


def test_revoke_and_audit_mesh_flags_peer_and_blocks_future_pulls(guild_mesh_env):
    """Revoking a craft on the hub flags it on kernel.soma via audit and blocks any future HTTP pulls."""
    mesh: SovereignGuildMesh = guild_mesh_env["mesh"]
    kernel_bundle: Bundle = guild_mesh_env["kernel_bundle"]
    abi_craft_dir: Path = guild_mesh_env["abi_craft_dir"]

    # 1. Publish and promote struct-layout from abi.soma into kernel.soma.
    res = mesh.publish_and_sync(
        "abi",
        abi_craft_dir,
        "kernel",
        local_eval_fn=lambda _b, _p: (True, 0.65, 0.92),
    )
    craft_hash = res["craft_hash"]
    assert res["promoted"] is True

    # 2. Revoke the craft on the live signed hub and audit every peer in the mesh.
    reason = "ABI alignment regression discovered in canary telemetry"
    audit = mesh.revoke_and_audit_mesh(craft_hash, reason=reason)

    assert audit["revoked_hash"] == craft_hash
    assert audit["reason"] == reason
    assert "kernel" in audit["flagged_peers"]
    assert "abi" in audit["flagged_peers"]

    kernel_flags = audit["by_peer"]["kernel"]
    assert len(kernel_flags) == 1
    assert kernel_flags[0]["hash"] == craft_hash
    assert kernel_flags[0]["reason"] == reason

    # Hub's signed revoked.json is verified by GuildClient and lists the craft hash.
    assert craft_hash in mesh.client.fetch_revocations()

    # 3. Future pulls of the revoked craft over HTTP are blocked immediately.
    with pytest.raises(GuildError, match="revoked"):
        mesh.client.pull(craft_hash, kernel_bundle, channel="canary")

# SPDX-License-Identifier: GPL-3.0-or-later
"""Wave 10 tests: Multi-Organism Sovereign Swarm (soma.swarm)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

import soma_contract as sc
from egm.organs_ecology import build_organ_ecology
from soma import Bundle, BundleError
from soma.handbook import handbook_ref
from soma.swarm import (
    BlackboardGraph,
    SovereignSwarm,
    SpecialistMember,
    SpineMismatchError,
)

SHARED_SPINE = {
    "model_id": "soma/shared-spine-8b",
    "hash": sc.hash_bytes(b"shared-sovereign-spine-v1"),
    "quantization": "mlx-4bit",
}

ROGUE_SPINE = {
    "model_id": "soma/other-spine-8b",
    "hash": sc.hash_bytes(b"different-spine-weights-v2"),
    "quantization": "mlx-4bit",
}


def _mount_organ_and_handbook(
    bundle: Bundle,
    *,
    organ_craft_dir: Path,
    handbook_name: str,
    handbook_data: dict,
) -> Path:
    """Promote an organ craft + domain handbook into a bundle (test bootstrap, require_receipt=False)."""
    hb_dir = bundle.root / "handbooks" / f"{handbook_name}.handbook"
    hb_dir.mkdir(parents=True, exist_ok=True)
    (hb_dir / "spec.json").write_text(json.dumps(handbook_data, indent=2) + "\n", encoding="utf-8")
    hb_ref = handbook_ref(handbook_name, "0.1.0", hb_dir, bundle.root)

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
        add_handbooks=[hb_ref],
        reason=f"mount {doc['name']} organ and {handbook_name} handbook",
    )
    bundle.promote(cand, staged_crafts=[staged], require_receipt=False)
    ref = bundle.active()["crafts"][0]
    return bundle.craft_dir(ref)


@pytest.fixture
def swarm_env(tmp_path: Path):
    """Build Wave 3 organ ecology + 3 specialist .soma bundles sharing one BLAKE3 spine."""
    organs = build_organ_ecology(
        tmp_path / "ecology",
        base_model_id=SHARED_SPINE["model_id"],
        base_hash=SHARED_SPINE["hash"],
    )

    abi_bundle = Bundle.init(tmp_path / "abi.soma", name="abi", base=SHARED_SPINE)
    proto_bundle = Bundle.init(tmp_path / "protocol.soma", name="protocol", base=SHARED_SPINE)
    kernel_bundle = Bundle.init(tmp_path / "kernel.soma", name="kernel", base=SHARED_SPINE)

    abi_craft = _mount_organ_and_handbook(
        abi_bundle,
        organ_craft_dir=organs["struct-layout"],
        handbook_name="abi-sysv",
        handbook_data={
            "dma_desc": {
                "repr": "C",
                "fields": ["u64 addr", "u32 len", "u16 flags", "u16 crc16"],
                "sizeof": 16,
                "align": 8,
            }
        },
    )
    proto_craft = _mount_organ_and_handbook(
        proto_bundle,
        organ_craft_dir=organs["protocol-frame"],
        handbook_name="wire-proto",
        handbook_data={
            "tx_frame": {
                "magic": "0x534F4D41",
                "header_bytes": 8,
                "checksum": "crc32",
                "fsm": "header->length->payload->crc->eof",
            }
        },
    )
    kernel_craft = _mount_organ_and_handbook(
        kernel_bundle,
        organ_craft_dir=organs["mmio-invariants"],
        handbook_name="bar0-mmio",
        handbook_data={
            "bar0": {
                "tx_doorbell": "0x1040",
                "access": "volatile_write",
                "fence": "dma_wmb",
            }
        },
    )

    return {
        "tmp_path": tmp_path,
        "organs": organs,
        "bundles": {
            "abi": abi_bundle,
            "protocol": proto_bundle,
            "kernel": kernel_bundle,
        },
        "mounted_crafts": {
            "abi": abi_craft,
            "protocol": proto_craft,
            "kernel": kernel_craft,
        },
    }


def test_spine_deduplication_enforced(swarm_env):
    """Registering bundles with matching spine succeeds; mismatched spine raises SpineMismatchError."""
    swarm = SovereignSwarm(spine_hash=SHARED_SPINE["hash"])
    m_abi = swarm.register("abi", swarm_env["bundles"]["abi"], domains=["abi", "rust", "c"])
    m_proto = swarm.register("protocol", swarm_env["bundles"]["protocol"], domains=["protocol", "network", "wire"])
    m_kernel = swarm.register("kernel", swarm_env["bundles"]["kernel"], domains=["kernel", "mmio", "hardware"])

    assert isinstance(m_abi, SpecialistMember)
    assert isinstance(m_proto, SpecialistMember)
    assert isinstance(m_kernel, SpecialistMember)
    assert set(swarm.members.keys()) == {"abi", "protocol", "kernel"}

    # All three share the exact same deduplicated BLAKE3 spine hash
    for member in swarm.members.values():
        assert member.soma.bundle.active()["spine"]["hash"] == SHARED_SPINE["hash"]

    # Registering a bundle with a different spine hash MUST fail closed
    rogue = Bundle.init(swarm_env["tmp_path"] / "rogue.soma", name="rogue", base=ROGUE_SPINE)
    with pytest.raises((SpineMismatchError, BundleError)):
        swarm.register("rogue", rogue, domains=["abi"])
    assert "rogue" not in swarm.members


def test_route_subtask_domain_and_semantic_embedding(swarm_env):
    """route_subtask routes accurately via domain affinity and embed_prompt cosine similarity."""
    swarm = SovereignSwarm(spine_hash=SHARED_SPINE["hash"])
    swarm.register("abi", swarm_env["bundles"]["abi"], domains=["abi", "rust", "c"])
    swarm.register("protocol", swarm_env["bundles"]["protocol"], domains=["protocol", "network", "wire"])
    swarm.register("kernel", swarm_env["bundles"]["kernel"], domains=["kernel", "mmio", "hardware"])

    # Pure semantic routing (no explicit domains passed) via organ trigger_vec cosine similarity
    assert swarm.route_subtask("Compute repr(C) struct alignment padding and sizeof offsetof").name == "abi"
    assert swarm.route_subtask("Parse wire protocol packet header length payload crc32 checksum eof").name == "protocol"
    assert swarm.route_subtask("Write BAR0 MMIO register with volatile DMA ring barrier and irq ack").name == "kernel"

    # Explicit domain affinity routing
    assert swarm.route_subtask("Fix coupled descriptor bug", domains=["protocol"]).name == "protocol"
    assert swarm.route_subtask("Fix coupled descriptor bug", domains=["kernel"]).name == "kernel"


def test_solve_collaborative_coupled_driver_bug(swarm_env):
    """3-domain driver bug (ABI struct -> wire protocol frame -> MMIO BAR0 DMA write) resolves tension to 0.0."""
    swarm = SovereignSwarm(spine_hash=SHARED_SPINE["hash"])
    assert isinstance(swarm.blackboard, BlackboardGraph)

    def abi_solver(member: SpecialistMember, subtask: dict, ctx: dict) -> dict:
        organ_names = [o.name for o in ctx["mounted_organs"]]
        assert "struct-layout" in organ_names
        assert any("dma_desc" in f for f in ctx["handbook_facts"])
        return {
            "verified": True,
            "struct_name": "dma_desc",
            "sizeof": 16,
            "align": 8,
            "layout_ok": True,
        }

    def protocol_solver(member: SpecialistMember, subtask: dict, ctx: dict) -> dict:
        organ_names = [o.name for o in ctx["mounted_organs"]]
        assert "protocol-frame" in organ_names
        assert any("tx_frame" in f for f in ctx["handbook_facts"])
        # Must receive verified upstream ABI struct layout from the blackboard
        abi_out = ctx["dependency_outputs"]["abi_layout"]
        assert abi_out["verified"] is True
        assert abi_out["sizeof"] == 16
        return {
            "verified": True,
            "magic": "0x534F4D41",
            "payload_bytes": abi_out["sizeof"],
            "frame_bytes": 8 + abi_out["sizeof"] + 4,
            "checksum": "crc32",
        }

    def kernel_solver(member: SpecialistMember, subtask: dict, ctx: dict) -> dict:
        organ_names = [o.name for o in ctx["mounted_organs"]]
        assert "mmio-invariants" in organ_names
        assert any("bar0" in f for f in ctx["handbook_facts"])
        # Must receive verified upstream wire frame from the blackboard
        proto_out = ctx["dependency_outputs"]["wire_frame"]
        assert proto_out["verified"] is True
        assert proto_out["frame_bytes"] == 28
        return {
            "verified": True,
            "register": "bar0+0x1040",
            "access": "volatile_write",
            "dma_bytes": proto_out["frame_bytes"],
            "fence": "dma_wmb",
        }

    swarm.register("abi", swarm_env["bundles"]["abi"], domains=["abi", "rust", "c"], solver_fn=abi_solver)
    swarm.register("protocol", swarm_env["bundles"]["protocol"], domains=["protocol", "network", "wire"], solver_fn=protocol_solver)
    swarm.register("kernel", swarm_env["bundles"]["kernel"], domains=["kernel", "mmio", "hardware"], solver_fn=kernel_solver)

    subtasks = [
        {
            "id": "abi_layout",
            "domain": "abi",
            "node_id": "dma_desc_struct",
            "kind": "struct",
            "prompt": "Verify repr(C) alignment, padding, and sizeof for dma_desc struct",
            "depends_on": [],
        },
        {
            "id": "wire_frame",
            "domain": "protocol",
            "node_id": "tx_wire_frame",
            "kind": "entity",
            "prompt": "Encode tx_frame wire protocol header, payload length, and crc32 checksum",
            "depends_on": ["abi_layout"],
        },
        {
            "id": "mmio_dma_write",
            "domain": "kernel",
            "node_id": "bar0_dma_ring",
            "kind": "register",
            "prompt": "Emit volatile BAR0 MMIO DMA ring write and fence for bar0 tx_doorbell",
            "depends_on": ["wire_frame"],
        },
    ]

    result = swarm.solve_collaborative(subtasks, max_rounds=3)

    assert result["solved_all"] is True
    assert result["rounds_used"] == 3
    assert result["initial_tension"] == pytest.approx(3.0)
    assert result["final_tension"] == 0.0

    # All 3 specialists contributed to their respective domains
    assert result["contributions"] == {
        "abi": ["abi_layout"],
        "protocol": ["wire_frame"],
        "kernel": ["mmio_dma_write"],
    }

    # Outputs reflect end-to-end coupled resolution (16B struct -> 28B wire frame -> 28B BAR0 DMA write)
    assert result["outputs"]["abi_layout"]["sizeof"] == 16
    assert result["outputs"]["wire_frame"]["frame_bytes"] == 28
    assert result["outputs"]["mmio_dma_write"]["dma_bytes"] == 28

    # Blackboard graph has zero residual tension and every node is verified
    assert swarm.blackboard.total_tension() == 0.0
    for nid in ("dma_desc_struct", "tx_wire_frame", "bar0_dma_ring"):
        assert swarm.blackboard.is_resolved(nid)
        assert swarm.blackboard.get_output(nid) is not None


def test_cross_pollinate_verifies_and_stages_sovereignly(swarm_env):
    """cross_pollinate verifies donor craft against shared spine and stages into recipient/staging/."""
    swarm = SovereignSwarm(spine_hash=SHARED_SPINE["hash"])
    swarm.register("abi", swarm_env["bundles"]["abi"], domains=["abi", "rust", "c"])
    swarm.register("kernel", swarm_env["bundles"]["kernel"], domains=["kernel", "mmio", "hardware"])

    kernel_bundle = swarm_env["bundles"]["kernel"]
    before_epoch = kernel_bundle.active()["epoch"]
    before_crafts = [c["name"] for c in kernel_bundle.active().get("crafts", [])]

    donor_craft_dir = swarm_env["mounted_crafts"]["abi"]
    staged_path = swarm.cross_pollinate("abi", "kernel", donor_craft_dir)

    # Staged safely into recipient's staging/ directory and verified against shared spine
    assert staged_path.is_dir()
    assert staged_path.parent == kernel_bundle.root / "staging"
    verified_doc = sc.verify_craft_dir(staged_path, base_hash=SHARED_SPINE["hash"])
    assert verified_doc["name"] == "struct-layout"

    # Local-gate sovereignty preserved: live active epoch is completely untouched
    assert kernel_bundle.active()["epoch"] == before_epoch
    assert [c["name"] for c in kernel_bundle.active().get("crafts", [])] == before_crafts

    # Cross-pollinating a craft built for a mismatched spine MUST fail closed
    rogue_organs = build_organ_ecology(
        swarm_env["tmp_path"] / "rogue_ecology",
        base_model_id=ROGUE_SPINE["model_id"],
        base_hash=ROGUE_SPINE["hash"],
    )
    with pytest.raises(sc.ContractError):
        swarm.cross_pollinate("abi", "kernel", rogue_organs["protocol-frame"])
    assert not list((kernel_bundle.root / "staging").glob("protocol-frame*"))


def test_default_organ_handbook_solver_and_unverified_tension(swarm_env):
    """Default solver resolves via mounted organs + handbooks; unverified outputs preserve tension."""
    swarm = SovereignSwarm(spine_hash=SHARED_SPINE["hash"])
    swarm.register("abi", swarm_env["bundles"]["abi"], domains=["abi", "rust", "c"])
    swarm.register(
        "kernel",
        swarm_env["bundles"]["kernel"],
        domains=["kernel", "mmio", "hardware"],
        solver_fn=lambda m, st, ctx: {"verified": False, "reason": "mmio gate failed"},
    )

    res = swarm.solve_collaborative(
        [
            {
                "id": "abi_check",
                "domain": "abi",
                "node_id": "abi_node",
                "prompt": "Check dma_desc struct layout alignment",
                "depends_on": [],
            },
            {
                "id": "kernel_check",
                "domain": "kernel",
                "node_id": "kernel_node",
                "prompt": "Write bar0 volatile register",
                "depends_on": ["abi_check"],
            },
        ],
        max_rounds=2,
    )

    assert res["solved_all"] is False
    assert res["outputs"]["abi_check"]["verified"] is True
    assert res["outputs"]["kernel_check"]["verified"] is False
    assert res["final_tension"] > 0.0
    assert res["contributions"] == {"abi": ["abi_check"]}

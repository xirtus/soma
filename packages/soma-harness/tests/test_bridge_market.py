# SPDX-License-Identifier: GPL-3.0-or-later
"""Wave 15 tests: Cross-Domain Bridge Crafts & Speculative Sovereign Craft Markets."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

import soma_contract as sc
from egm.organ import calibrate_energy_threshold
from egm.organs_ecology import build_organ_ecology
from soma import Bundle
from soma.bridge_market import BridgeCraftSynthesizer, SpeculativeCraftMarket
from soma.handbook import handbook_ref
from soma.swarm import BlackboardGraph, SovereignSwarm

SHARED_SPINE = {
    "model_id": "soma/shared-spine-8b",
    "hash": sc.hash_bytes(b"shared-sovereign-spine-wave15"),
    "quantization": "mlx-4bit",
}


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na > 0.0 and nb > 0.0 else 0.0


def _mount_organ_and_handbook(
    bundle: Bundle,
    *,
    organ_craft_dir: Path,
    handbook_name: str,
    handbook_data: dict,
) -> Path:
    hb_dir = bundle.root / "handbooks" / f"{handbook_name}.handbook"
    hb_dir.mkdir(parents=True, exist_ok=True)
    (hb_dir / "spec.json").write_text(
        json.dumps(handbook_data, indent=2) + "\n", encoding="utf-8"
    )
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
def market_swarm_env(tmp_path: Path):
    """Build a 3-specialist SovereignSwarm sharing one deduplicated BLAKE3 Spine."""
    organs = build_organ_ecology(
        tmp_path / "ecology",
        base_model_id=SHARED_SPINE["model_id"],
        base_hash=SHARED_SPINE["hash"],
    )

    abi_bundle = Bundle.init(tmp_path / "abi.soma", name="abi", base=SHARED_SPINE)
    proto_bundle = Bundle.init(
        tmp_path / "protocol.soma", name="protocol", base=SHARED_SPINE
    )
    kernel_bundle = Bundle.init(
        tmp_path / "kernel.soma", name="kernel", base=SHARED_SPINE
    )

    abi_craft = _mount_organ_and_handbook(
        abi_bundle,
        organ_craft_dir=organs["struct-layout"],
        handbook_name="abi-sysv",
        handbook_data={"dma_desc": {"repr": "C", "sizeof": 16, "align": 8}},
    )
    proto_craft = _mount_organ_and_handbook(
        proto_bundle,
        organ_craft_dir=organs["protocol-frame"],
        handbook_name="wire-proto",
        handbook_data={"tx_frame": {"magic": "0x534F4D41", "checksum": "crc32"}},
    )
    kernel_craft = _mount_organ_and_handbook(
        kernel_bundle,
        organ_craft_dir=organs["mmio-invariants"],
        handbook_name="bar0-mmio",
        handbook_data={"bar0": {"tx_doorbell": "0x1040", "fence": "dma_wmb"}},
    )

    swarm = SovereignSwarm(spine_hash=SHARED_SPINE["hash"])
    swarm.register("abi", abi_bundle, domains=["abi", "rust", "c"])
    swarm.register("protocol", proto_bundle, domains=["protocol", "network", "wire"])
    swarm.register("kernel", kernel_bundle, domains=["kernel", "mmio", "hardware"])

    return {
        "tmp_path": tmp_path,
        "swarm": swarm,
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


def _build_abi_protocol_boundary_dataset() -> tuple[
    list[tuple[str, str, str, bool]], list[tuple[str, str, str, bool]]
]:
    """Construct coupled ABI <-> protocol boundary observations with a clean train/held-out split."""
    valid_abi_types = [
        "abi_u64_aligned",
        "abi_u32_aligned",
        "abi_u16_aligned",
        "abi_u8_aligned",
    ]
    hazard_abi_types = [
        "abi_packed_u64",
        "abi_unaligned_u32",
        "abi_padded_gap",
        "abi_raw_ptr",
    ]
    proto_targets = [
        "proto_be_header",
        "proto_crc_payload",
        "proto_len_prefix",
        "proto_tlv_body",
    ]
    relations = ["serializes_to", "frames_into", "validates_checksum"]

    # Deterministic 75% train / 25% held-out split where every node & relation appears in train
    train: list[tuple[str, str, str, bool]] = []
    held_out: list[tuple[str, str, str, bool]] = []
    for is_valid, src_group in ((True, valid_abi_types), (False, hazard_abi_types)):
        for i, src in enumerate(src_group):
            for j, rel in enumerate(relations):
                for k, dst in enumerate(proto_targets):
                    obs = (src, rel, dst, is_valid)
                    if (i + j + k) % 4 == 0:
                        held_out.append(obs)
                    else:
                        train.append(obs)
    return train, held_out


def test_detect_boundary_tensions_finds_cross_domain_edges():
    """BridgeCraftSynthesizer detects unresolved cross-domain edges and ignores intra-domain or low-energy edges."""
    bb = BlackboardGraph()
    bb.upsert_node("abi_hdr", "struct", energy=0.9)
    bb.upsert_node("abi_desc", "struct", energy=0.85)
    bb.upsert_node("proto_frame", "entity", energy=0.45)
    bb.upsert_node("mmio_doorbell", "register", energy=0.05)
    bb.upsert_node("proto_resolved", "entity", energy=0.0)
    bb.upsert_node("mmio_resolved", "register", energy=0.1)

    # Intra-domain high-tension edge (must be ignored)
    bb.add_edge("abi_hdr", "abi_desc", "depends_on", weight=1.0)
    # Cross-domain high-tension edge: abi <-> protocol
    bb.add_edge("proto_frame", "abi_desc", "depends_on", weight=1.0)
    # Cross-domain medium-tension edge: protocol <-> mmio (one endpoint >= 0.2)
    bb.add_edge("mmio_doorbell", "proto_frame", "relates_to", weight=0.8)
    # Cross-domain low-tension edge (< 0.2 on both endpoints, must be ignored)
    bb.add_edge("mmio_resolved", "proto_resolved", "verified_by", weight=1.0)

    domain_by_node = {
        "abi_hdr": "abi",
        "abi_desc": "abi",
        "proto_frame": "protocol",
        "proto_resolved": "protocol",
        "mmio_doorbell": "mmio",
        "mmio_resolved": "mmio",
    }

    synth = BridgeCraftSynthesizer()
    tensions = synth.detect_boundary_tensions(bb, domain_by_node, min_energy=0.2)

    assert len(tensions) == 2
    # Highest energy boundary comes first: abi <-> protocol (max_energy=0.85)
    assert tensions[0]["domain_pair"] == ("abi", "protocol")
    assert tensions[0]["src"] == "proto_frame"
    assert tensions[0]["dst"] == "abi_desc"
    assert tensions[0]["max_energy"] == pytest.approx(0.85)

    # Second boundary: mmio <-> protocol (max_energy=0.45)
    assert tensions[1]["domain_pair"] == ("mmio", "protocol")
    assert tensions[1]["max_energy"] == pytest.approx(0.45)


def test_synthesize_bridge_organ_verified_high_auroc_and_sovereign(market_swarm_env):
    """BridgeCraftSynthesizer exports a verified soma.craft/0.2 bridge-abi-protocol organ
    with high held-out AUROC without mutating specialist bundles."""
    swarm: SovereignSwarm = market_swarm_env["swarm"]
    abi_bundle: Bundle = market_swarm_env["bundles"]["abi"]
    proto_bundle: Bundle = market_swarm_env["bundles"]["protocol"]
    tmp_path: Path = market_swarm_env["tmp_path"]

    # Snapshot specialist states before synthesis to prove zero mutation
    abi_epoch_hash_before = sc.content_hash(abi_bundle.active())
    proto_epoch_hash_before = sc.content_hash(proto_bundle.active())
    abi_crafts_before = sorted(p.name for p in (abi_bundle.root / "crafts").iterdir())
    proto_crafts_before = sorted(
        p.name for p in (proto_bundle.root / "crafts").iterdir()
    )
    abi_staging_before = list((abi_bundle.root / "staging").iterdir())
    proto_staging_before = list((proto_bundle.root / "staging").iterdir())

    train_obs, held_out_obs = _build_abi_protocol_boundary_dataset()
    bridge_out = tmp_path / "bridges" / "bridge-abi-protocol.craft"

    synthesizer = BridgeCraftSynthesizer(steps=220, seed=7)
    result = synthesizer.synthesize_bridge_organ(
        swarm,
        "abi",
        "protocol",
        train_obs,
        bridge_out,
        version="0.1.0",
    )

    # 1. Verified soma.craft/0.2 organ pinned to swarm.spine_hash
    assert result["name"] == "bridge-abi-protocol"
    assert result["domains"] == ["abi", "protocol"]
    assert result["spine_hash"] == SHARED_SPINE["hash"]
    assert result["craft_dir"] == bridge_out

    verified_doc = sc.verify_craft_dir(bridge_out, base_hash=SHARED_SPINE["hash"])
    assert verified_doc["schema"] == "soma.craft/0.2"
    assert verified_doc["kind"] == "organ"
    assert verified_doc["name"] == "bridge-abi-protocol"
    assert verified_doc["base"]["hash"] == SHARED_SPINE["hash"]
    assert verified_doc["router"]["domains"] == ["abi", "protocol"]
    assert verified_doc["router"]["trigger_vec"] == "router_trigger.vec"

    # 2. Blended router_trigger.vec is normalized and aligned with both domains
    trigger_path = bridge_out / "router_trigger.vec"
    assert trigger_path.is_file()
    loaded_vec = json.loads(trigger_path.read_text(encoding="utf-8"))
    assert len(loaded_vec) == swarm.dim
    assert math.sqrt(sum(x * x for x in loaded_vec)) == pytest.approx(1.0, abs=1e-5)
    assert _cosine(loaded_vec, swarm.members["abi"].trigger_vec) > 0.2
    assert _cosine(loaded_vec, swarm.members["protocol"].trigger_vec) > 0.2

    # 3. High held-out AUROC on unseen cross-domain boundary tuples
    meta_synth = result["synthesizer"]
    pos_energies = np.array(
        [meta_synth.score_edge(s, r, d) for s, r, d, ok in held_out_obs if ok],
        dtype=np.float64,
    )
    neg_energies = np.array(
        [meta_synth.score_edge(s, r, d) for s, r, d, ok in held_out_obs if not ok],
        dtype=np.float64,
    )
    held_out_cal = calibrate_energy_threshold(pos_energies, neg_energies)
    assert held_out_cal["auroc"] >= 0.95
    assert float(np.mean(pos_energies)) < float(np.mean(neg_energies))

    # 4. Neither specialist bundle was mutated
    assert sc.content_hash(abi_bundle.active()) == abi_epoch_hash_before
    assert sc.content_hash(proto_bundle.active()) == proto_epoch_hash_before
    assert (
        sorted(p.name for p in (abi_bundle.root / "crafts").iterdir())
        == abi_crafts_before
    )
    assert (
        sorted(p.name for p in (proto_bundle.root / "crafts").iterdir())
        == proto_crafts_before
    )
    assert list((abi_bundle.root / "staging").iterdir()) == abi_staging_before
    assert list((proto_bundle.root / "staging").iterdir()) == proto_staging_before


def test_speculative_craft_market_accepts_helpful_and_discards_regressive(
    market_swarm_env,
):
    """SpeculativeCraftMarket accepts a helpful craft into staging + ledger,
    and cleanly discards a regressive craft leaving live bundle & staging spotless."""
    swarm: SovereignSwarm = market_swarm_env["swarm"]
    proto_bundle: Bundle = market_swarm_env["bundles"]["protocol"]
    abi_craft: Path = market_swarm_env["mounted_crafts"]["abi"]
    kernel_craft: Path = market_swarm_env["mounted_crafts"]["kernel"]

    market = SpeculativeCraftMarket(swarm)
    live_epoch_before = sc.content_hash(proto_bundle.active())
    live_crafts_before = list(proto_bundle.active().get("crafts", []))

    # --- Case 1: Regressive craft from kernel -> protocol MUST be rejected & discarded
    def regressive_gate(bundle: Bundle, staged_craft: Path) -> tuple[bool, float, float]:
        assert bundle.root == proto_bundle.root
        assert staged_craft.is_dir()
        assert staged_craft.parent == proto_bundle.root / "staging"
        # Candidate regresses below baseline
        return False, 0.82, 0.64

    rej = market.propose_and_evaluate(
        "kernel",
        "protocol",
        kernel_craft,
        local_eval_fn=regressive_gate,
    )
    assert rej["accepted"] is False
    assert rej["donor"] == "kernel"
    assert rej["recipient"] == "protocol"
    assert rej["baseline_score"] == pytest.approx(0.82)
    assert rej["candidate_score"] == pytest.approx(0.64)
    assert rej["staged_path"] is None
    assert market.ledger == []
    # Staging directory and live bundle are spotless
    assert list((proto_bundle.root / "staging").iterdir()) == []
    assert sc.content_hash(proto_bundle.active()) == live_epoch_before
    assert proto_bundle.active().get("crafts", []) == live_crafts_before
    proto_bundle.verify()

    # --- Case 2: Passing gate with non-improving score (candidate <= baseline) MUST also discard
    def non_improving_gate(
        bundle: Bundle, staged_craft: Path
    ) -> tuple[bool, float, float]:
        return True, 0.82, 0.82

    tie = market.propose_and_evaluate(
        "kernel",
        "protocol",
        kernel_craft,
        local_eval_fn=non_improving_gate,
    )
    assert tie["accepted"] is False
    assert tie["staged_path"] is None
    assert market.ledger == []
    assert list((proto_bundle.root / "staging").iterdir()) == []

    # --- Case 3: Helpful craft from abi -> protocol passes gate and improves score
    def helpful_gate(bundle: Bundle, staged_craft: Path) -> tuple[bool, float, float]:
        assert bundle.root == proto_bundle.root
        doc = sc.verify_craft_dir(staged_craft, base_hash=SHARED_SPINE["hash"])
        assert doc["name"] == "struct-layout"
        return True, 0.82, 0.95

    acc = market.propose_and_evaluate(
        "abi",
        "protocol",
        abi_craft,
        local_eval_fn=helpful_gate,
    )
    assert acc["accepted"] is True
    assert acc["donor"] == "abi"
    assert acc["recipient"] == "protocol"
    assert acc["baseline_score"] == pytest.approx(0.82)
    assert acc["candidate_score"] == pytest.approx(0.95)
    assert acc["staged_path"] is not None
    assert acc["staged_path"].is_dir()
    assert acc["staged_path"].parent == proto_bundle.root / "staging"

    # Recorded in market ledger, while recipient's live epoch stays sovereign until flip
    assert len(market.ledger) == 1
    entry = market.ledger[0]
    assert entry["donor"] == "abi"
    assert entry["recipient"] == "protocol"
    assert entry["craft_name"] == "struct-layout"
    assert entry["score_delta"] == pytest.approx(0.13)
    assert entry["staged_path"] == acc["staged_path"]
    assert sc.content_hash(proto_bundle.active()) == live_epoch_before
    proto_bundle.verify()

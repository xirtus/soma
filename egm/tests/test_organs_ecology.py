"""Tests for Wave 3: Multi-Organ Ecology & Cosine Routing."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import soma_contract as sc

from egm.organ import load_organ_gguf
from egm.organs_ecology import (
    OrganEcology,
    build_organ_ecology,
    embed_prompt,
    mmio_invariant_observations,
    protocol_frame_observations,
)

DUMMY_BASE_HASH = "blake3:" + "c" * 64
BASE_MODEL_ID = "example/soma-base-mlx-4bit"


def test_embed_prompt_is_deterministic_normalized_and_domain_separated():
    v1 = embed_prompt("Compute #[repr(C)] struct alignment and padding bytes", dim=32)
    v2 = embed_prompt("Compute #[repr(C)] struct alignment and padding bytes", dim=32)
    assert v1 == v2
    assert len(v1) == 32
    assert math.isclose(float(np.linalg.norm(v1)), 1.0, rel_tol=1e-6)

    v_proto = embed_prompt("Validate wire protocol frame header length payload crc checksum eof", dim=32)
    v_mmio = embed_prompt("Check BAR0 MMIO volatile register write and PKRU protection key", dim=32)

    # Cross-domain cosine similarities should be very small
    assert float(np.dot(v1, v_proto)) < 0.15
    assert float(np.dot(v1, v_mmio)) < 0.15
    assert float(np.dot(v_proto, v_mmio)) < 0.15


def test_build_organ_ecology_exports_and_verifies_three_crafts(tmp_path: Path):
    crafts = build_organ_ecology(
        tmp_path,
        base_model_id=BASE_MODEL_ID,
        base_hash=DUMMY_BASE_HASH,
    )

    assert set(crafts.keys()) == {"struct-layout", "protocol-frame", "mmio-invariants"}

    expected_dirs = {
        "struct-layout": tmp_path / "struct-layout.craft",
        "protocol-frame": tmp_path / "protocol-frame.craft",
        "mmio-invariants": tmp_path / "mmio-invariants.craft",
    }
    assert crafts == expected_dirs

    for name, craft_dir in crafts.items():
        assert craft_dir.is_dir()
        doc = sc.verify_craft_dir(craft_dir, base_hash=DUMMY_BASE_HASH)
        assert doc["schema"] == "soma.craft/0.2"
        assert doc["kind"] == "organ"
        assert doc["name"] == name
        assert doc["base"]["model_id"] == BASE_MODEL_ID
        assert doc["base"]["hash"] == DUMMY_BASE_HASH
        assert doc["organ"]["architecture"] == "egm"

        # Verify router_trigger.vec exists and is a 32-d unit vector
        tv_rel = doc["router"]["trigger_vec"]
        assert tv_rel == "router_trigger.vec"
        vec = np.asarray(json.loads((craft_dir / tv_rel).read_text(encoding="utf-8")), dtype=np.float64)
        assert vec.shape == (32,)
        assert math.isclose(float(np.linalg.norm(vec)), 1.0, rel_tol=1e-6)

        # Verify GGUF weights load cleanly
        meta, tensors = load_organ_gguf(craft_dir / doc["organ"]["weights"])
        assert meta["general.architecture"] == "egm"
        assert len(tensors) > 0

        if name in ("protocol-frame", "mmio-invariants"):
            assert meta["egm.meta.auroc"] > 0.95
            assert "factor_table" in tensors
            assert "rel_bilinear" in tensors
            assert "rel_w1" in tensors

    # Sanity-check observation sets cover both valid and invalid rules
    for obs in (protocol_frame_observations(), mmio_invariant_observations()):
        assert any(valid for _, _, _, valid in obs)
        assert any(not valid for _, _, _, valid in obs)


def test_organ_ecology_routes_prompts_across_three_domains_with_high_margin(tmp_path: Path):
    crafts = build_organ_ecology(
        tmp_path,
        base_model_id=BASE_MODEL_ID,
        base_hash=DUMMY_BASE_HASH,
    )
    ecology = OrganEcology(tmp_path, base_hash=DUMMY_BASE_HASH)
    assert set(ecology.organs.keys()) == {"struct-layout", "protocol-frame", "mmio-invariants"}

    cases = [
        # ABI / struct prompts -> struct-layout
        (
            "Determine C ABI sizeof, offsetof, alignment, and tail padding for a #[repr(C)] Rust struct with u8, u64, u16 fields.",
            "struct-layout",
        ),
        (
            "Compare #[repr(packed)] vs #[repr(C)] field alignment and padding in a SysV FFI struct layout.",
            "struct-layout",
        ),
        # Wire-protocol / framing prompts -> protocol-frame
        (
            "Parse a binary wire protocol frame: header magic, length field, payload bytes, CRC32 checksum, and EOF marker.",
            "protocol-frame",
        ),
        (
            "Enforce valid TLV packet framing FSM transitions from header to length, payload, crc verification, and eof.",
            "protocol-frame",
        ),
        # BAR0 / MMIO / volatile / PKRU prompts -> mmio-invariants
        (
            "Write a kernel driver helper that performs a volatile MMIO write to BAR0 control register and acknowledges the IRQ.",
            "mmio-invariants",
        ),
        (
            "Verify PKRU protection key enforcement and DMA ring descriptor register access invariants in bare-metal hardware.",
            "mmio-invariants",
        ),
    ]

    for prompt, expected_organ in cases:
        selected, score, craft_dir = ecology.route(prompt)
        ranked = ecology.score_all(prompt)
        runner_up_score = ranked[1][1]
        margin = score - runner_up_score

        assert selected == expected_organ, f"prompt={prompt!r} routed to {selected!r} (ranked={ranked})"
        assert craft_dir == crafts[expected_organ]
        assert score > 0.70, f"expected high cosine similarity, got {score:.4f} for {prompt!r}"
        assert margin > 0.55, (
            f"expected high cosine margin > 0.55, got {margin:.4f} "
            f"(top={score:.4f}, second={runner_up_score:.4f}) for {prompt!r}"
        )

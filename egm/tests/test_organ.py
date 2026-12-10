"""Tests for Phase 1 EGM organ packaging, handbook hard-clamping, and calibration."""
from __future__ import annotations

import json
import math
from pathlib import Path
import struct

import numpy as np
import pytest
import soma_contract as sc

from egm.handbook_clamp import HandbookClamp, clamp_struct_constraints, energy_with_clamps
from egm.model import EGM
from egm.organ import (
    GGUF_MAGIC,
    GGUF_VERSION,
    OrganRuntime,
    calibrate_energy_threshold,
    contrastive_energy_margin,
    contrastive_energy_margin_grad,
    export_organ_craft,
    load_organ_gguf,
    write_organ_gguf,
)
from egm.structs import REPRS, TYPES, layout

DUMMY_BASE_HASH = "blake3:" + "a" * 64


def _make_handbook_dir(tmp_path: Path) -> Path:
    hb = tmp_path / "sysv-abi.handbook"
    hb.mkdir()
    (hb / "abi.json").write_text(
        json.dumps(
            {
                "types": {
                    "u8": {"size": 1, "align": 1},
                    "u16": {"size": 2, "align": 2},
                    "u32": {"size": 4, "align": 4},
                    "u64": {"size": 8, "align": 8},
                    "i128_half": {"size": 8, "align": 8},
                },
                "slots": {
                    "frame_offset": {"min": 0, "max": 64},
                },
            }
        ),
        encoding="utf-8",
    )
    (hb / "reprs.toml").write_text(
        """
[reprs.C]
align_cap = 8
min_align = 1

[reprs.packed]
align_cap = 1
min_align = 1

[reprs."packed(2)"]
align_cap = 2
min_align = 1

[reprs.custom4]
align_cap = 4
min_align = 4
""".strip()
        + "\n",
        encoding="utf-8",
    )
    return hb


# -------------------------------------------------------------------- GGUF v3

def test_gguf_roundtrip_float32_and_float64(tmp_path: Path):
    model = EGM(d=16, seed=42, route=True, dtype=np.float32)
    weights = {k: np.array(v) for k, v in model.p.items()}
    weights["extra_f64"] = np.linspace(-1.5, 2.5, 12, dtype=np.float64).reshape(3, 4)

    gguf_path = tmp_path / "struct_layout.gguf"
    write_organ_gguf(
        gguf_path,
        weights,
        metadata={"egm.d": 16, "egm.route": True, "egm.scale": 0.5, "egm.tag": "test"},
    )

    raw = gguf_path.read_bytes()
    assert raw[:4] == GGUF_MAGIC
    version, tensor_count, _ = struct.unpack_from("<IQQ", raw, 4)
    assert version == GGUF_VERSION
    assert tensor_count == len(weights)

    meta, loaded = load_organ_gguf(gguf_path)
    assert meta["general.architecture"] == "egm"
    assert meta["egm.d"] == 16
    assert meta["egm.route"] is True
    assert math.isclose(meta["egm.scale"], 0.5)
    assert meta["egm.tag"] == "test"

    assert set(loaded.keys()) == set(weights.keys())
    for k, expected in weights.items():
        got = loaded[k]
        assert got.shape == expected.shape
        assert got.dtype == expected.dtype
        assert np.array_equal(got, expected)


def test_gguf_rejects_bad_magic(tmp_path: Path):
    bad = tmp_path / "bad.gguf"
    bad.write_bytes(b"NOPE" + b"\x00" * 32)
    with pytest.raises(ValueError, match="magic"):
        load_organ_gguf(bad)


# ------------------------------------------------------------ Organ craft export

@pytest.mark.parametrize("with_trigger", [False, True])
def test_export_organ_craft_verifies_with_soma_contract(tmp_path: Path, with_trigger: bool):
    model = EGM(d=16, seed=7, route=True, dtype=np.float32)
    weights = {k: np.array(v) for k, v in model.p.items()}
    out_dir = tmp_path / ("struct-layout-tv.craft" if with_trigger else "struct-layout.craft")
    trigger_vec = [0.1, -0.25, 0.75, 0.5] if with_trigger else None

    exported = export_organ_craft(
        weights,
        out_dir,
        name="struct-layout",
        version="0.2.0",
        base_model_id="example/base-model-mlx-4bit",
        base_hash=DUMMY_BASE_HASH,
        organ_name="struct_layout",
        verifier="repr_c_layout",
        trigger_vec=trigger_vec,
        description="Test EGM struct layout organ",
    )
    assert exported == out_dir

    doc = sc.verify_craft_dir(out_dir, base_hash=DUMMY_BASE_HASH)
    assert doc["schema"] == "soma.craft/0.2"
    assert doc["kind"] == "organ"
    assert doc["organ"]["architecture"] == "egm"
    assert doc["organ"]["weights"] == "organ/struct_layout.gguf"

    file_roles = {f["path"]: f["role"] for f in doc["files"]}
    assert file_roles["organ/struct_layout.gguf"] == "weights"
    if with_trigger:
        assert doc["router"]["trigger_vec"] == "router_trigger.vec"
        assert file_roles["router_trigger.vec"] == "router_trigger"
        loaded_vec = json.loads((out_dir / "router_trigger.vec").read_text("utf-8"))
        assert loaded_vec == trigger_vec
    else:
        assert "trigger_vec" not in doc["router"]
        assert "router_trigger.vec" not in file_roles


def test_export_organ_craft_detects_tampering(tmp_path: Path):
    model = EGM(d=8, seed=1, route=True, dtype=np.float32)
    out_dir = export_organ_craft(
        {k: np.array(v) for k, v in model.p.items()},
        tmp_path / "tamper.craft",
        name="struct-layout",
        version="0.1.0",
        base_model_id="example/base",
        base_hash=DUMMY_BASE_HASH,
    )
    gguf_file = out_dir / "organ" / "struct_layout.gguf"
    data = bytearray(gguf_file.read_bytes())
    data[-1] ^= 0xFF
    gguf_file.write_bytes(bytes(data))

    with pytest.raises(sc.ContractError):
        sc.verify_craft_dir(out_dir, base_hash=DUMMY_BASE_HASH)


# ----------------------------------------------------------- Handbook clamping

def test_handbook_clamp_from_dir_and_exact_abi_rules(tmp_path: Path):
    hb_dir = _make_handbook_dir(tmp_path)
    expected_hash = sc.tree_hash(hb_dir)
    hb = HandbookClamp.from_dir(hb_dir, expect_hash=expected_hash)

    assert hb.get("abi.types.u32.align") == 4
    assert hb.get("reprs.reprs.custom4.min_align") == 4
    assert hb.slot_bounds()["frame_offset"] == (0, 64)

    # Verify against ground-truth egm.structs.layout across all reprs
    fields = ["u8", "u32", "u16", "u64", "u8"]
    field_ids = [[t[0] for t in TYPES].index(f) for f in fields]
    for repr_id, repr_name in enumerate(REPRS):
        gt = layout(field_ids, repr_id)
        clamps = clamp_struct_constraints(fields, repr_name, hb)

        assert list(clamps.exact_pads) == gt["pads"]
        assert clamps.exact_tail == gt["tail"]
        assert clamps.exact_align == gt["align"]
        assert clamps.exact_size == gt["size"]

        # Valid candidate gets 0 hard penalty -> finite raw energy preserved
        valid_cand = {"pads": gt["pads"], "tail": gt["tail"], "align": gt["align"], "slots": {"frame_offset": 16}}
        assert energy_with_clamps(1.25, valid_cand, clamps) == pytest.approx(1.25)

        # Invalid field padding -> +inf
        bad_pads = list(gt["pads"])
        bad_pads[1] = (bad_pads[1] + 1) % 8
        assert math.isinf(energy_with_clamps(0.0, {"pads": bad_pads, "tail": gt["tail"], "align": gt["align"]}, clamps))

        # Invalid tail -> +inf
        bad_tail = (gt["tail"] + 1) % 8
        assert math.isinf(energy_with_clamps(0.0, {"pads": gt["pads"], "tail": bad_tail, "align": gt["align"]}, clamps))

        # Invalid alignment -> +inf
        bad_align = 1 if gt["align"] != 1 else 2
        assert math.isinf(energy_with_clamps(0.0, {"pads": gt["pads"], "tail": gt["tail"], "align": bad_align}, clamps))

        # Out-of-bounds slot -> +inf
        bad_slot = {"pads": gt["pads"], "tail": gt["tail"], "align": gt["align"], "slots": {"frame_offset": 128}}
        assert math.isinf(energy_with_clamps(0.0, bad_slot, clamps))


def test_handbook_clamp_custom_repr_and_dict():
    hb = HandbookClamp.from_dict(
        {
            "types": {"u8": {"size": 1, "align": 1}, "u64": {"size": 8, "align": 8}},
            "reprs": {"custom4": {"align_cap": 4, "min_align": 4}},
        }
    )
    clamps = clamp_struct_constraints(["u8", "u64", "u8"], "custom4", hb)
    # off=0 -> u8 (pad=0, off=1) -> u64 capped to align 4 (pad=3, off=12) -> u8 (pad=0, off=13) -> tail=3, align=4
    assert clamps.exact_pads == (0, 3, 0)
    assert clamps.exact_tail == 3
    assert clamps.exact_align == 4
    assert clamps.exact_size == 16


# ----------------------------------------- Contrastive energy & calibration

def test_contrastive_energy_margin_and_grad():
    pos = np.array([0.5, 1.0, 2.0])
    neg = np.array([2.5, 1.2, 1.5])
    # margins: 1 + 0.5 - 2.5 = -1 (0), 1 + 1.0 - 1.2 = 0.8, 1 + 2.0 - 1.5 = 1.5 -> mean = 2.3/3
    loss = contrastive_energy_margin(pos, neg, margin=1.0)
    assert loss == pytest.approx(2.3 / 3.0)

    loss2, d_pos, d_neg = contrastive_energy_margin_grad(pos, neg, margin=1.0)
    assert loss2 == pytest.approx(loss)
    assert np.allclose(d_pos, np.array([0.0, 1.0 / 3.0, 1.0 / 3.0]))
    assert np.allclose(d_neg, -d_pos)

    # Well-separated energies yield zero hinge loss
    assert contrastive_energy_margin(np.array([0.1, 0.2]), np.array([3.0, 4.0]), margin=1.0) == 0.0


def test_calibrate_energy_threshold_separable_and_overlap():
    pos = np.array([0.1, 0.3, 0.5, 0.8])
    neg = np.array([2.2, 3.0, 4.5, np.inf])
    cal = calibrate_energy_threshold(pos, neg)
    assert cal["auroc"] == pytest.approx(1.0)
    assert cal["threshold"] == pytest.approx(1.5)  # midpoint of 0.8 and 2.2
    assert cal["tpr"] == pytest.approx(1.0)
    assert cal["fpr"] == pytest.approx(0.0)
    assert cal["accuracy"] == pytest.approx(1.0)

    # Overlapping distributions should still yield valid AUROC in (0.5, 1.0)
    pos_ov = np.array([0.5, 1.0, 1.5, 2.5])
    neg_ov = np.array([1.2, 2.0, 3.0, 4.0])
    cal_ov = calibrate_energy_threshold(pos_ov, neg_ov)
    assert 0.5 < cal_ov["auroc"] < 1.0
    assert cal_ov["accuracy"] >= 0.75


# --------------------------------------------------- OrganRuntime end-to-end

def test_organ_runtime_settle_struct_end_to_end(tmp_path: Path):
    model = EGM(d=16, seed=123, route=True, dtype=np.float32)
    craft_dir = export_organ_craft(
        {k: np.array(v) for k, v in model.p.items()},
        tmp_path / "struct-layout.craft",
        name="struct-layout",
        version="0.2.0",
        base_model_id="example/base",
        base_hash=DUMMY_BASE_HASH,
        trigger_vec=[0.25, 0.5, -0.5],
    )
    hb_dir = _make_handbook_dir(tmp_path)
    runtime = OrganRuntime(craft_dir, base_hash=DUMMY_BASE_HASH)
    assert runtime.trigger_vec == [0.25, 0.5, -0.5]

    fields = ["u8", "u64", "u16", "u32", "u8"]
    field_ids = [[t[0] for t in TYPES].index(f) for f in fields]

    for repr_id, repr_name in enumerate(REPRS):
        gt = layout(field_ids, repr_id)
        pads, tail, align, energy, satisfied = runtime.settle_struct(
            fields,
            repr_name=repr_name,
            handbook=hb_dir,
        )
        assert pads == gt["pads"]
        assert tail == gt["tail"]
        assert align == gt["align"]
        assert math.isfinite(energy) and energy >= 0.0
        assert satisfied is True

        # Contrastive separation with handbook clamping: valid finite vs invalid +inf
        e_valid = runtime.score_candidate(fields, (pads, tail, align), repr_name=repr_name, handbook=hb_dir)
        bad_pads = list(pads)
        bad_pads[1] = (bad_pads[1] + 1) % 8
        e_invalid = runtime.score_candidate(fields, (bad_pads, tail, align), repr_name=repr_name, handbook=hb_dir)
        assert math.isfinite(e_valid)
        assert math.isinf(e_invalid)
        assert contrastive_energy_margin(e_valid, e_invalid, margin=1.0) == 0.0

    # Empty struct edge case
    pads0, tail0, align0, energy0, sat0 = runtime.settle_struct([], repr_name="C", handbook=hb_dir)
    assert pads0 == []
    assert tail0 == 0
    assert align0 == 1
    assert math.isfinite(energy0)
    assert sat0 is True

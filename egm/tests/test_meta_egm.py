"""Tests for Phase 6: Meta-EGM, Counterfactual Dreaming & MLX Settling Benchmark."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import soma_contract as sc

from egm.handbook_clamp import HandbookClamp, clamp_struct_constraints
from egm.meta_egm import (
    CounterfactualDreamer,
    MetaTopologySynthesizer,
    benchmark_settling_backends,
)
from egm.model import EGM
from egm.organ import (
    OrganRuntime,
    calibrate_energy_threshold,
    export_organ_craft,
    load_organ_gguf,
)

DUMMY_BASE_HASH = "blake3:" + "b" * 64


# ------------------------------------------------------ CounterfactualDreamer


def test_counterfactual_dreamer_produces_diverse_valid_boundary_pairs():
    hb = HandbookClamp()
    dreamer = CounterfactualDreamer(hb, seed=42)

    fields = ["u8", "u64", "u16", "u32", "u8"]
    dreams = dreamer.dream_struct_boundaries(fields, repr_name="C", max_dreams=8)

    assert len(dreams) == 8

    mutations = {d["boundary_delta"]["mutation"] for d in dreams}
    assert {"repr_switch", "adjacent_swap", "field_mutation"}.issubset(mutations)

    # Every dream must be distinct from the original and from each other
    keys = [(tuple(d["fields"]), d["repr"]) for d in dreams]
    assert len(set(keys)) == len(keys)
    assert (tuple(fields), "C") not in keys

    # Verify exact clamped ABI ground truth for positives and strict violations for negatives
    has_nonzero_shift = False
    for d in dreams:
        assert set(d.keys()) >= {"fields", "repr", "positive", "negative", "boundary_delta"}
        clamps = clamp_struct_constraints(d["fields"], d["repr"], hb)
        assert d["positive"]["pads"] == list(clamps.exact_pads)
        assert d["positive"]["tail"] == clamps.exact_tail
        assert d["positive"]["align"] == clamps.exact_align
        assert d["positive"]["size"] == clamps.exact_size
        assert clamps.violation_energy(d["positive"]) == 0.0
        assert math.isinf(clamps.violation_energy(d["negative"]))

        bd = d["boundary_delta"]
        if bd["size_delta"] != 0 or bd["pad_bytes_delta"] != 0 or bd["align_delta"] != 0:
            has_nonzero_shift = True

    assert has_nonzero_shift is True


def test_counterfactual_dreamer_with_organ_runtime(tmp_path: Path):
    model = EGM(d=16, seed=9, route=True, dtype=np.float32)
    craft_dir = export_organ_craft(
        {k: np.array(v) for k, v in model.p.items()},
        tmp_path / "struct-layout.craft",
        name="struct-layout",
        version="0.2.0",
        base_model_id="example/base",
        base_hash=DUMMY_BASE_HASH,
    )
    runtime = OrganRuntime(craft_dir, base_hash=DUMMY_BASE_HASH)
    dreamer = CounterfactualDreamer(runtime, seed=7)

    dreams = dreamer.dream_struct_boundaries(["u8", "u32", "u16"], repr_name="C", max_dreams=6)
    assert len(dreams) == 6
    for d in dreams:
        assert math.isfinite(d["pos_energy"]) and d["pos_energy"] >= 0.0
        assert math.isinf(d["neg_energy"])


# --------------------------------------------------- MetaTopologySynthesizer


def _mmio_pkru_observations() -> list[tuple[str, str, str, bool]]:
    """Unseen systems domain: MMIO register & PKRU capability access rules."""
    return [
        # Valid capability / MMIO transitions
        ("kernel_driver", "mmio_write", "mmio_ctrl", True),
        ("kernel_driver", "mmio_read", "mmio_ctrl", True),
        ("kernel_driver", "mmio_read", "mmio_ro", True),
        ("kernel_driver", "dma_map", "ring_buf", True),
        ("dma_engine", "dma_map", "ring_buf", True),
        ("dma_engine", "mmio_read", "mmio_ro", True),
        ("pkru_owner", "pkru_read", "pkru_secret", True),
        ("pkru_owner", "pkru_write", "pkru_secret", True),
        ("user_app", "mmio_read", "mmio_ro", True),
        ("user_app", "dma_map", "ring_buf", True),
        # Invalid capability / MMIO violations
        ("user_app", "mmio_write", "mmio_ctrl", False),
        ("user_app", "mmio_write", "mmio_ro", False),
        ("user_app", "pkru_read", "pkru_secret", False),
        ("user_app", "pkru_write", "pkru_secret", False),
        ("kernel_driver", "mmio_write", "mmio_ro", False),
        ("dma_engine", "mmio_write", "mmio_ctrl", False),
        ("dma_engine", "pkru_read", "pkru_secret", False),
        ("dma_engine", "pkru_write", "pkru_secret", False),
        ("pkru_owner", "mmio_write", "mmio_ctrl", False),
        ("ring_buf", "mmio_write", "mmio_ctrl", False),
    ]


def test_meta_topology_synthesizer_learns_unseen_domain_and_exports_organ(tmp_path: Path):
    obs = _mmio_pkru_observations()
    synth = MetaTopologySynthesizer(obs, embed_dim=8, hidden_dim=16, margin=2.0, steps=200, seed=42)

    assert synth.calibration["auroc"] > 0.95
    assert synth.calibration["contrastive_margin_loss"] < 0.25

    # Held-out multi-edge valid vs invalid graphs composed from the domain rules
    valid_graphs = [
        [
            ("kernel_driver", "mmio_write", "mmio_ctrl"),
            ("kernel_driver", "dma_map", "ring_buf"),
        ],
        [
            ("pkru_owner", "pkru_read", "pkru_secret"),
            ("pkru_owner", "pkru_write", "pkru_secret"),
        ],
        [
            ("user_app", "mmio_read", "mmio_ro"),
            ("dma_engine", "dma_map", "ring_buf"),
            ("dma_engine", "mmio_read", "mmio_ro"),
        ],
        [
            ("kernel_driver", "mmio_read", "mmio_ctrl"),
            ("kernel_driver", "mmio_read", "mmio_ro"),
            ("user_app", "dma_map", "ring_buf"),
        ],
    ]
    invalid_graphs = [
        [
            ("kernel_driver", "mmio_write", "mmio_ctrl"),
            ("user_app", "mmio_write", "mmio_ctrl"),  # violation
        ],
        [
            ("user_app", "mmio_read", "mmio_ro"),
            ("user_app", "pkru_read", "pkru_secret"),  # violation
        ],
        [
            ("dma_engine", "dma_map", "ring_buf"),
            ("dma_engine", "pkru_write", "pkru_secret"),  # violation
            ("kernel_driver", "mmio_write", "mmio_ro"),  # violation
        ],
        [
            ("pkru_owner", "pkru_read", "pkru_secret"),
            ("pkru_owner", "mmio_write", "mmio_ctrl"),  # violation
        ],
    ]

    valid_energies = []
    for g in valid_graphs:
        res = synth.score_graph(g)
        assert res["valid_prediction"] is True
        assert res["violated_edges"] == []
        assert len(res["per_edge_energies"]) == len(g)
        valid_energies.append(res["total_energy"])

    invalid_energies = []
    expected_violations = [
        [("user_app", "mmio_write", "mmio_ctrl")],
        [("user_app", "pkru_read", "pkru_secret")],
        [("dma_engine", "pkru_write", "pkru_secret"), ("kernel_driver", "mmio_write", "mmio_ro")],
        [("pkru_owner", "mmio_write", "mmio_ctrl")],
    ]
    for g, exp_v in zip(invalid_graphs, expected_violations):
        res = synth.score_graph(g)
        assert res["valid_prediction"] is False
        assert res["violated_edges"] == exp_v
        invalid_energies.append(res["total_energy"])

    heldout_cal = calibrate_energy_threshold(valid_energies, invalid_energies)
    assert heldout_cal["auroc"] > 0.9

    # Unknown node/relation edge is safely flagged as violated
    unseen_res = synth.score_graph([("rogue_actor", "mmio_write", "mmio_ctrl")])
    assert unseen_res["valid_prediction"] is False
    assert unseen_res["violated_edges"] == [("rogue_actor", "mmio_write", "mmio_ctrl")]

    # Export synthesized topology & weights as a verified soma.craft/0.2 organ
    out_dir = tmp_path / "mmio-pkru-organ.craft"
    exported = synth.export_as_organ(
        out_dir,
        name="mmio-pkru-rules",
        version="0.1.0",
        base_model_id="example/base-model-mlx-4bit",
        base_hash=DUMMY_BASE_HASH,
        domains=("systems", "security"),
        keywords=("mmio", "pkru", "capability"),
        trigger_vec=[0.2, -0.4, 0.8],
    )
    assert exported == out_dir

    doc = sc.verify_craft_dir(out_dir, base_hash=DUMMY_BASE_HASH)
    assert doc["schema"] == "soma.craft/0.2"
    assert doc["kind"] == "organ"
    assert doc["organ"]["architecture"] == "egm"

    meta, tensors = load_organ_gguf(out_dir / doc["organ"]["weights"])
    assert json.loads(meta["egm.meta.node_types"]) == synth.node_types
    assert json.loads(meta["egm.meta.relation_types"]) == synth.relation_types
    assert "factor_table" in tensors
    assert "rel_bilinear" in tensors
    assert "rel_w1" in tensors
    assert tensors["factor_table"].shape == (
        len(synth.relation_types),
        len(synth.node_types),
        len(synth.node_types),
    )


# ---------------------------------------------- MLX vs NumPy settling benchmark


def test_benchmark_settling_backends():
    res = benchmark_settling_backends(n_steps=20, dim=64)
    assert set(res.keys()) == {"numpy_ms", "mlx_ms", "speedup", "mlx_available"}
    assert isinstance(res["numpy_ms"], float) and res["numpy_ms"] > 0.0
    assert isinstance(res["mlx_available"], bool)
    if res["mlx_available"]:
        assert isinstance(res["mlx_ms"], float) and res["mlx_ms"] > 0.0
        assert isinstance(res["speedup"], float) and res["speedup"] > 0.0
    else:
        assert res["mlx_ms"] is None
        assert res["speedup"] is None

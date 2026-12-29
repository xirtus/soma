"""Tests for Wave 5: Block-Diffusion + EGM Co-Decoder & Dual-Loop Verifier-Synthesizing RSI."""
from __future__ import annotations

import numpy as np
import pytest

from egm.co_decode import BlockDiffusionEgmDecoder, DualLoopVerifierSynthesizer
from egm.handbook_clamp import HandbookClamp, clamp_struct_constraints
from egm.meta_egm import MetaTopologySynthesizer
from egm.structs import N_TYPES, TYPES

_TYPE_ID = {name: i for i, (name, _, _) in enumerate(TYPES)}


# -------------------------------------------- BlockDiffusionEgmDecoder tests


def test_co_decode_bidirectional_revision_from_late_tail_and_align() -> None:
    """An early slot with deliberately wrong logits is revised by late align/tail/size constraints."""
    decoder = BlockDiffusionEgmDecoder()

    # True target layout under repr(C): ["u64", "u8", "u16"]
    #   u64: off=0, pad=0, size=8
    #   u8 : off=8, pad=0, size=1
    #   u16: off=10, pad=1, size=2 -> end=12, tail=4, align=8, size=16
    # Deliberately corrupt slot 0 in init_logits to strongly prefer "u8" instead of "u64".
    init_logits = np.zeros((3, N_TYPES), dtype=np.float64)
    init_logits[0, _TYPE_ID["u8"]] = 4.5   # wrong early draft!
    init_logits[0, _TYPE_ID["u16"]] = 2.0  # also wrong
    init_logits[1, _TYPE_ID["u8"]] = 5.0
    init_logits[2, _TYPE_ID["u16"]] = 5.0

    known_mask = np.array([False, True, True], dtype=bool)
    observed_layout = {"repr": "C", "align": 8, "tail": 4, "size": 16}

    res = decoder.co_decode_struct_block(
        init_logits,
        known_mask,
        observed_layout,
        handbook=HandbookClamp(),
        steps=16,
    )

    assert res["valid_under_verifier"] is True
    assert res["fields"] == ["u64", "u8", "u16"]
    assert res["paddings"] == [0, 0, 1]
    assert res["tail"] == 4
    assert res["align"] == 8
    assert res["revised_slots"] == [0]
    assert res["final_energy"] < res["initial_energy"]
    assert len(res["history"]) == 16
    assert res["history"][-1]["entropy"] <= res["history"][0]["entropy"] + 1e-6


def test_co_decode_bidirectional_revision_from_late_offset_and_custom_handbook() -> None:
    """Late field offset constraint propagates backward to revise multiple early slots."""
    decoder = BlockDiffusionEgmDecoder()

    # Custom handbook with default C repr rules
    hb = HandbookClamp.from_dict({"reprs": {"C": {"align_cap": 8, "min_align": 1}}})

    # Target: ["u32", "u8", "u32"] -> offsets [0, 4, 8], pads [0, 0, 3], tail=0, align=4, size=12
    # Corrupt slot 0 to "u8" (which would give offsets [0, 1, 4] and size 8 — invalid!)
    init_logits = np.zeros((3, N_TYPES), dtype=np.float64)
    init_logits[0, _TYPE_ID["u8"]] = 3.5   # wrong early slot
    init_logits[0, _TYPE_ID["u32"]] = 1.2  # feasible alternative
    init_logits[1, _TYPE_ID["u8"]] = 5.0
    init_logits[2, _TYPE_ID["u32"]] = 5.0

    known_mask = np.array([False, True, True], dtype=bool)
    observed_layout = {
        "repr": "C",
        "offsets": [None, None, 8],
        "align": 4,
        "tail": 0,
        "size": 12,
    }

    res = decoder.co_decode_struct_block(
        init_logits,
        known_mask,
        observed_layout,
        handbook=hb,
        steps=16,
    )

    assert res["valid_under_verifier"] is True
    assert res["revised_slots"] == [0]
    assert res["final_energy"] < res["initial_energy"]

    # Double-check against exact handbook verifier
    clamps = clamp_struct_constraints(res["fields"], "C", hb)
    assert list(clamps.exact_pads) == res["paddings"]
    assert clamps.exact_tail == res["tail"]
    assert clamps.exact_align == res["align"]
    assert clamps.exact_size == 12
    # Verify offset of slot 2 is indeed 8
    off = 0
    offsets = []
    for sz, p in zip(clamps.sizes, clamps.exact_pads):
        offsets.append(off + p)
        off += p + sz
    assert offsets[2] == 8


def test_decode_block_general_pairwise_and_hard_mask() -> None:
    """General parallel block-diffusion co-decoder reduces energy and respects hard masks."""
    decoder = BlockDiffusionEgmDecoder()

    # 3 slots, 3 values; pairwise factor encourages adjacent slots to agree,
    # while hard_mask clamps slot 2 to value 2.
    init_logits = np.array(
        [
            [3.0, 0.5, 0.0],  # initially prefers 0
            [2.0, 0.5, 0.0],  # initially prefers 0
            [0.0, 0.0, 3.0],  # clamped to 2
        ],
        dtype=np.float64,
    )
    pair = np.zeros((3, 3, 3, 3), dtype=np.float64)
    for i, j in ((0, 1), (1, 0), (1, 2), (2, 1)):
        for u in range(3):
            for v in range(3):
                pair[i, j, u, v] = 0.0 if u == v else 6.0

    hard_mask = np.ones((3, 3), dtype=bool)
    hard_mask[2, :] = False
    hard_mask[2, 2] = True

    res = decoder.decode_block(init_logits, pairwise_energy=pair, hard_mask=hard_mask, steps=16)

    assert res["tokens"] == [2, 2, 2]
    assert res["revised_slots"] == [0, 1]
    assert res["final_energy"] < res["initial_energy"]


# -------------------------------------------- DualLoopVerifierSynthesizer tests


def _mmio_capability_rule(edges: list[tuple[str, str, str]] | tuple[tuple[str, str, str], ...]) -> bool:
    """Ground-truth capability / MMIO access-control policy.

    Nodes:
      - Subjects:  kernel, driver, sandbox
      - Resources: mmio_reg, dma_buf, user_mem
    Relations:
      - reads, writes, maps
    Policy:
      - kernel  -> reads/writes/maps any resource (mmio_reg, dma_buf, user_mem)
      - driver  -> reads/writes/maps mmio_reg or dma_buf
      - sandbox -> reads/writes user_mem; reads dma_buf
      - Passive resources cannot initiate any relation; subjects are not targets.
    """
    resources = {"mmio_reg", "dma_buf", "user_mem"}
    for src, rel, dst in edges:
        if dst not in resources:
            return False
        if src == "kernel":
            if rel not in {"reads", "writes", "maps"}:
                return False
        elif src == "driver":
            if rel in {"reads", "writes", "maps"} and dst in {"mmio_reg", "dma_buf"}:
                continue
            return False
        elif src == "sandbox":
            if rel in {"reads", "writes"} and dst == "user_mem":
                continue
            if rel == "reads" and dst == "dma_buf":
                continue
            return False
        else:
            return False
    return True


def test_synthesize_frontier_tasks_prioritizes_blind_spots() -> None:
    """Frontier synthesizer prioritizes unseen nodes/relations and near-boundary edges."""
    domain_nodes = ["kernel", "driver", "sandbox", "mmio_reg", "dma_buf", "user_mem"]
    domain_rels = ["reads", "writes", "maps"]

    # Train on a tiny subset that omits "sandbox" and "maps" completely
    initial_obs = [
        ("kernel", "reads", "mmio_reg", True),
        ("kernel", "writes", "dma_buf", True),
        ("driver", "reads", "mmio_reg", True),
        ("mmio_reg", "reads", "kernel", False),
        ("dma_buf", "writes", "driver", False),
        ("driver", "writes", "user_mem", False),
    ]
    model = MetaTopologySynthesizer(initial_obs, steps=120, seed=0)

    synth = DualLoopVerifierSynthesizer(steps=120)
    exclude = {(s, r, d) for s, r, d, _ in initial_obs}
    tasks = synth.synthesize_frontier_tasks(
        model,
        domain_nodes,
        domain_rels,
        n_tasks=10,
        seed=0,
        exclude_edges=exclude,
    )

    assert len(tasks) == 10
    # Top tasks should target unseen blind spots ("sandbox" or "maps")
    assert all(t["blind_spot"] for t in tasks[:5])
    assert any(
        ("sandbox" in (e[0], e[2]) or e[1] == "maps")
        for t in tasks[:5]
        for e in t["edges"]
    )


def test_dual_loop_verifier_uses_strictly_disjoint_heldout_edges() -> None:
    """Held-out eval edges exclude training/frontier pools; chance-level models collapse."""
    domain_nodes = ["kernel", "driver", "sandbox", "mmio_reg", "dma_buf", "user_mem"]
    domain_rels = ["reads", "writes", "maps"]

    # Sparse initial observations (only 10 out of 108 domain triples; omits "sandbox" and "maps")
    initial_obs = [
        ("kernel", "reads", "mmio_reg", True),
        ("kernel", "writes", "dma_buf", True),
        ("kernel", "reads", "user_mem", True),
        ("driver", "reads", "mmio_reg", True),
        ("driver", "writes", "dma_buf", True),
        ("mmio_reg", "reads", "kernel", False),
        ("dma_buf", "writes", "driver", False),
        ("user_mem", "reads", "mmio_reg", False),
        ("driver", "reads", "user_mem", False),
        ("kernel", "writes", "driver", False),
    ]

    synth = DualLoopVerifierSynthesizer(
        embed_dim=8,
        hidden_dim=16,
        margin=2.0,
        lr=0.08,
        steps=180,
        l2_reg=1e-3,
    )
    report = synth.run_dual_loop(
        initial_obs,
        domain_nodes,
        domain_rels,
        _mmio_capability_rule,
        rounds=3,
        tasks_per_round=16,
        seed=42,
    )

    assert len(report["rounds"]) == 4  # Round 0 + 3 autonomous rounds
    assert report["total_observations"] > len(initial_obs)
    assert len(report["discovered_observations"]) > 0

    # Held-out edges are strictly disjoint from initial/training/frontier edges.
    initial_edges = {(s, r, d) for s, r, d, _ in initial_obs}
    discovered_edges = {
        (s, r, d) for s, r, d, _ in report["discovered_observations"]
    }
    heldout_edges = set(report["heldout_edges"])
    assert report["train_eval_overlap"] == 0
    assert heldout_edges
    assert heldout_edges.isdisjoint(initial_edges)
    assert heldout_edges.isdisjoint(discovered_edges)

    # Random-acquisition baseline is measured on the same held-out split.
    baseline = report["random_acquisition_baseline"]
    assert 0.0 <= baseline["accuracy"] <= 1.0
    assert 0.0 <= baseline["auroc"] <= 1.0
    assert baseline["n_edges"] == len(report["discovered_observations"])

    # With factor_table memorization unable to see held-out edges, accuracy is
    # honest chance-level and the collapse guard fires.
    assert report["final_heldout_accuracy"] <= 0.5
    assert report["collapsed"] is True


def test_dual_loop_rejects_overlapping_explicit_eval_graphs() -> None:
    domain_nodes = ["kernel", "driver", "sandbox", "mmio_reg", "dma_buf", "user_mem"]
    domain_rels = ["reads", "writes", "maps"]
    initial_obs = [
        ("kernel", "reads", "mmio_reg", True),
        ("mmio_reg", "reads", "kernel", False),
    ]
    synth = DualLoopVerifierSynthesizer(steps=20)
    with pytest.raises(ValueError, match="strictly disjoint"):
        synth.run_dual_loop(
            initial_obs,
            domain_nodes,
            domain_rels,
            _mmio_capability_rule,
            rounds=0,
            eval_graphs=[([("kernel", "reads", "mmio_reg")], True)],
            seed=0,
        )

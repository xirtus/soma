"""Tests for Megawave XXVI-2: MLX Dual-Key Engram Distiller & .lobe Sleep Bridge."""

from __future__ import annotations

import json
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest
from mlx.utils import tree_flatten
from safetensors.numpy import load_file as load_safetensors

from mlx_recover.context_sleep_distill import (
    AnchorDriftError,
    FrozenTeacherAnchor,
    LowRankCraftExpansion,
)
from mlx_recover.engram_distill import (
    LOBE_FORMAT,
    CompositionalEngramDreamer,
    ContrastiveEngramDpoTrainer,
    DualKeyEngram,
    DualKeyEngramAligner,
    EngramPreferenceScorer,
    EngramTrainMetrics,
)
from mlx_recover.scratch_arch import PRESETS, SomaScratchModel
from mlx_recover.sleep_dream_cycle import (
    DynamicCraftSlotAllocator,
    DynamicQlolaSlotManager,
    SleepStageOrchestrator,
    SlotFreezeError,
    apply_slot_logits,
)


def _tiny_model(seed: int = 42) -> SomaScratchModel:
    mx.random.seed(seed)
    model = SomaScratchModel(PRESETS["soma-tiny-test"])
    mx.eval(model.parameters())
    return model


def _pairwise_cosines(vecs: list[mx.array]) -> list[float]:
    arr = np.stack([np.asarray(v.astype(mx.float32), dtype=np.float64) for v in vecs], axis=0)
    norms = np.linalg.norm(arr, axis=-1, keepdims=True) + 1e-12
    normed = arr / norms
    sim = normed @ normed.T
    out: list[float] = []
    n = len(vecs)
    for i in range(n):
        for j in range(i + 1, n):
            out.append(float(sim[i, j]))
    return out


def test_dual_key_alignment_preserves_cosine_ranking_and_symbolic_cues() -> None:
    rng = np.random.default_rng(7)
    d_teacher = 64
    d_student = 32

    # Construct 6 engrams spanning distinct cosine similarity tiers in 64D teacher space.
    base_a = rng.standard_normal(d_teacher)
    base_a /= np.linalg.norm(base_a)
    base_b = rng.standard_normal(d_teacher)
    base_b -= np.dot(base_b, base_a) * base_a
    base_b /= np.linalg.norm(base_b)
    base_c = rng.standard_normal(d_teacher)
    base_c -= np.dot(base_c, base_a) * base_a + np.dot(base_c, base_b) * base_b
    base_c /= np.linalg.norm(base_c)

    raw_vecs = [
        base_a,
        0.92 * base_a + 0.39 * base_b,
        0.60 * base_a + 0.80 * base_b,
        base_b,
        0.25 * base_a + 0.97 * base_c,
        base_c,
    ]
    engrams = [
        DualKeyEngram(
            engram_id=f"eng-{idx}",
            domain="rust_nostd",
            cue_key=f"symbol::cue_{idx}",
            invariant=f"invariant_{idx}",
            winning_action=f"win_{idx}",
            rejected_trap=f"trap_{idx}",
            span_hash=f"blake3-{idx:04d}",
            surprise=0.5,
            latent_key=mx.array(vec.astype(np.float32), dtype=mx.float32),
        )
        for idx, vec in enumerate(raw_vecs)
    ]

    teacher_cos = _pairwise_cosines([e.latent_key for e in engrams if e.latent_key is not None])

    aligner = DualKeyEngramAligner(teacher_dim=d_teacher, student_dim=d_student, seed=13)
    aligned = aligner.align_engram_keys_to_spine(engrams)

    assert len(aligned) == len(engrams)
    for orig, proj in zip(engrams, aligned):
        assert proj.cue_key == orig.cue_key
        assert proj.engram_id == orig.engram_id
        assert proj.latent_key is not None
        assert proj.latent_key.shape == (d_student,)

    student_cos = _pairwise_cosines([e.latent_key for e in aligned if e.latent_key is not None])
    assert np.allclose(teacher_cos, student_cos, atol=1e-5)

    # Verify pairwise ordering (ranking) is 100% preserved across all pairs.
    for i in range(len(teacher_cos)):
        for j in range(i + 1, len(teacher_cos)):
            if abs(teacher_cos[i] - teacher_cos[j]) > 1e-4:
                assert (teacher_cos[i] > teacher_cos[j]) == (student_cos[i] > student_cos[j])

    # Also test explicit Procrustes fit between correlated teacher and student anchors.
    proj_gt = np.linalg.qr(rng.standard_normal((d_teacher, d_student)), mode="reduced")[0]
    latent_z = rng.standard_normal((40, d_student)).astype(np.float32)
    t_mat = (latent_z @ proj_gt.T).astype(np.float32)
    s_mat = latent_z.astype(np.float32)
    aligner_proc = DualKeyEngramAligner(
        teacher_dim=d_teacher, student_dim=d_student, normalize=False
    )
    aligner_proc.fit_procrustes(mx.array(t_mat), mx.array(s_mat))
    recovered = aligner_proc.project(mx.array(t_mat))
    mx.eval(recovered)
    assert np.allclose(np.asarray(recovered), s_mat, atol=5e-3)


def test_contrastive_dpo_trainer_reduces_loss_increases_margin_and_freezes_ref() -> None:
    mx.random.seed(99)
    engrams = [
        DualKeyEngram(
            engram_id="dpo-1",
            domain="sql_planner",
            cue_key="hash_join_skew",
            invariant="Build side must be smaller relation after predicate pushdown",
            winning_action="Build hash table on filtered dimension table",
            rejected_trap="Build hash table on unfiltered fact table",
            span_hash="hash-1",
            surprise=0.85,
            conflict_score=0.4,
            labile=True,
            latent_key=mx.random.normal((64,), dtype=mx.float32),
        ),
        DualKeyEngram(
            engram_id="dpo-2",
            domain="sql_planner",
            cue_key="null_anti_join",
            invariant="NOT IN fails when subquery emits NULL rows",
            winning_action="Rewrite predicate using NOT EXISTS",
            rejected_trap="Keep bare NOT IN over nullable column",
            span_hash="hash-2",
            surprise=0.70,
            conflict_score=0.2,
            labile=False,
            latent_key=mx.random.normal((64,), dtype=mx.float32),
        ),
    ]

    student = EngramPreferenceScorer(feature_dim=64, rank=8, scale=1.0, seed=5)
    trainer = ContrastiveEngramDpoTrainer(
        student_model=student,
        feature_dim=64,
        rank=8,
        beta=1.5,
        lr=8e-2,
        seed=5,
    )

    ref_snapshot_before = [
        (k, np.array(np.asarray(v), copy=True))
        for k, v in sorted(tree_flatten(trainer.ref_model.parameters()), key=lambda x: x[0])
    ]
    ref_fp_before = trainer.ref_fingerprint()

    metrics = trainer.train(engrams, steps=20)
    assert isinstance(metrics, EngramTrainMetrics)
    assert metrics.steps == 20
    assert metrics.used_frozen_anchor is True
    assert metrics.final_loss < metrics.initial_loss
    assert metrics.chosen_margin_gain > 0.1
    assert metrics.final_margin > metrics.initial_margin
    assert metrics.ref_fingerprint_before == ref_fp_before
    assert metrics.ref_fingerprint_after == ref_fp_before

    # Verify frozen reference snapshot parameters remain bit-identical before and after.
    ref_snapshot_after = sorted(
        tree_flatten(trainer.ref_model.parameters()), key=lambda x: x[0]
    )
    assert len(ref_snapshot_before) == len(ref_snapshot_after)
    for (k1, arr1), (k2, arr2) in zip(ref_snapshot_before, ref_snapshot_after):
        assert k1 == k2
        assert np.array_equal(arr1, np.asarray(arr2))

    # Mutating ref_model externally fails closed with AnchorDriftError.
    trainer.ref_model.A = trainer.ref_model.A + 1e-3
    mx.eval(trainer.ref_model.parameters())
    with pytest.raises(AnchorDriftError):
        trainer.assert_ref_immutable()


def test_zpd_weighting_prioritizes_labile_and_high_surprise_engrams() -> None:
    low_engram = DualKeyEngram(
        engram_id="zpd-low",
        domain="kernel",
        cue_key="alpha_barrier_cue",
        invariant="Routine check invariant",
        winning_action="Proceed with standard fast path",
        rejected_trap="Skip validation entirely",
        span_hash="hash-low",
        surprise=0.01,
        conflict_score=0.0,
        labile=False,
    )
    high_engram = DualKeyEngram(
        engram_id="zpd-high",
        domain="kernel",
        cue_key="omega_fence_cue",
        invariant="Critical memory ordering barrier",
        winning_action="Emit SeqCst fence before lock release",
        rejected_trap="Use Relaxed store before lock release",
        span_hash="hash-high",
        surprise=0.90,
        conflict_score=0.5,
        labile=True,
    )

    assert low_engram.zpd_weight() == pytest.approx(0.05)
    assert high_engram.zpd_weight() == pytest.approx(0.90 * 1.5 * 1.5)
    assert high_engram.zpd_weight() > 20.0 * low_engram.zpd_weight()

    # Controlled within-batch experiment: train on [A, B], then swap ZPD priority flags
    # between A and B and verify the labile + high-surprise item achieves a strictly
    # larger chosen-vs-rejected margin.
    from mlx_recover.engram_distill import _encode_engram_pair

    def _margin(model: EngramPreferenceScorer, eng: DualKeyEngram) -> float:
        xc = _encode_engram_pair(eng, eng.winning_action, 64)[None, :]
        xr = _encode_engram_pair(eng, eng.rejected_trap or "", 64)[None, :]
        diff = model(xc) - model(xr)
        mx.eval(diff)
        return float(diff[0].item())

    low_swapped = DualKeyEngram(
        engram_id=low_engram.engram_id,
        domain=low_engram.domain,
        cue_key=low_engram.cue_key,
        invariant=low_engram.invariant,
        winning_action=low_engram.winning_action,
        rejected_trap=low_engram.rejected_trap,
        span_hash=low_engram.span_hash,
        surprise=0.90,
        conflict_score=0.5,
        labile=True,
    )
    high_swapped = DualKeyEngram(
        engram_id=high_engram.engram_id,
        domain=high_engram.domain,
        cue_key=high_engram.cue_key,
        invariant=high_engram.invariant,
        winning_action=high_engram.winning_action,
        rejected_trap=high_engram.rejected_trap,
        span_hash=high_engram.span_hash,
        surprise=0.01,
        conflict_score=0.0,
        labile=False,
    )

    student_1 = EngramPreferenceScorer(feature_dim=64, rank=8, scale=1.0, seed=11)
    trainer_1 = ContrastiveEngramDpoTrainer(
        student_model=student_1, feature_dim=64, rank=8, beta=1.0, lr=2e-2, seed=11
    )
    trainer_1.train([low_engram, high_engram], steps=6)

    student_2 = EngramPreferenceScorer(feature_dim=64, rank=8, scale=1.0, seed=11)
    trainer_2 = ContrastiveEngramDpoTrainer(
        student_model=student_2, feature_dim=64, rank=8, beta=1.0, lr=2e-2, seed=11
    )
    trainer_2.train([low_swapped, high_swapped], steps=6)

    # Item 2 gets larger margin when it is labile + high-surprise than when it is low-ZPD.
    assert _margin(student_1, high_engram) > _margin(student_2, high_swapped)
    # Item 1 gets larger margin when it is labile + high-surprise than when it is low-ZPD.
    assert _margin(student_2, low_swapped) > _margin(student_1, low_engram)


def test_compositional_dreamer_rejects_unverified_and_exports_lobe(tmp_path: Path) -> None:
    teacher_model = _tiny_model(seed=17)
    anchor = FrozenTeacherAnchor(teacher_model)
    anchor_fp = anchor.fingerprint()

    engrams = [
        DualKeyEngram(
            engram_id="e-1",
            domain="rust_nostd",
            cue_key="alloc_zeroed",
            invariant="Zero-initialize DMA ring descriptors before MMIO doorbell",
            winning_action="Use alloc_zeroed and fence(Ordering::Release)",
            rejected_trap="Write uninitialized ring pointer to MMIO",
            span_hash="b3-1",
            surprise=0.88,
            conflict_score=0.3,
            labile=True,
        ),
        DualKeyEngram(
            engram_id="e-2",
            domain="rust_nostd",
            cue_key="irq_critical_section",
            invariant="Disable local IRQs across spinlock acquisition",
            winning_action="Acquire spinlock inside critical_section::with",
            rejected_trap="Lock spinlock directly from IRQ-enabled thread",
            span_hash="b3-2",
            surprise=0.72,
            conflict_score=0.2,
            labile=False,
        ),
        DualKeyEngram(
            engram_id="e-3",
            domain="rust_nostd",
            cue_key="static_lifetime_dma",
            invariant="DMA buffer must outlive active transfer descriptor",
            winning_action="Pin buffer in static pool until completion IRQ",
            rejected_trap="Drop stack buffer immediately after submit",
            span_hash="b3-3",
            surprise=0.60,
            conflict_score=0.1,
            labile=False,
        ),
    ]

    dreamer = CompositionalEngramDreamer(
        teacher_anchor=anchor, feature_dim=64, rank=8, beta=1.0, lr=5e-2, seed=3
    )

    def candidate_fn(_prompt, sampled):
        return (
            "Verified compositional plan: "
            + " AND ".join(f"{e.cue_key}: {e.winning_action}" for e in sampled)
        )

    # 1) Failing verifier must reject and NOT write any .lobe directory.
    out_rejected = tmp_path / "rejected_out"
    res_fail = dreamer.dream_and_export(
        "rust_nostd",
        engrams,
        out_rejected,
        verifier_fn=lambda _prompt, _cand: False,
        candidate_fn=candidate_fn,
        k=2,
        dpo_steps=8,
    )
    assert res_fail["accepted"] is False
    assert res_fail["exported"] is False
    assert res_fail["lobe_dir"] is None
    assert not (out_rejected / "rust_nostd.lobe").exists()

    # 2) Passing verifier exports <domain>.lobe/ with adapter.safetensors + lobe.json.
    out_verified = tmp_path / "verified_out"
    res_ok = dreamer.dream_and_export(
        "rust_nostd",
        engrams,
        out_verified,
        verifier_fn=lambda prompt, cand: "alloc_zeroed" in prompt and "Verified compositional plan" in cand,
        candidate_fn=candidate_fn,
        k=3,
        dpo_steps=12,
    )
    assert res_ok["accepted"] is True
    assert res_ok["exported"] is True
    lobe_dir = out_verified / "rust_nostd.lobe"
    adapter_path = lobe_dir / "adapter.safetensors"
    manifest_path = lobe_dir / "lobe.json"
    assert lobe_dir.is_dir()
    assert adapter_path.is_file()
    assert manifest_path.is_file()

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["format"] == LOBE_FORMAT
    assert manifest["domain"] == "rust_nostd"
    assert manifest["adapter_file"] == "adapter.safetensors"
    assert len(manifest["adapter_sha256"]) == 64
    assert len(manifest["adapter_blake3"]) == 64
    assert set(manifest["engram_ids"]) == {"e-1", "e-2", "e-3"}

    loaded_tensors = load_safetensors(str(adapter_path))
    assert "A" in loaded_tensors and "B" in loaded_tensors
    assert anchor.fingerprint() == anchor_fp

    # Verify DynamicQlolaSlotManager can also load the CompositionalEngramDreamer .lobe cartridge.
    dreamed_slot = DynamicQlolaSlotManager(out_verified).load_slot("rust_nostd")
    assert dreamed_slot.hidden_size == 64
    assert dreamed_slot.rank == 8

    with pytest.raises(ValueError, match="candidate_fn"):
        dreamer.generate_candidate("prompt", engrams[:2])


def test_dynamic_qlola_slot_manager_lobe_and_legacy_craft_compat(tmp_path: Path) -> None:
    slots_dir = tmp_path / "slots"

    # Seed a legacy .craft.safetensors slot via DynamicCraftSlotAllocator.
    legacy_alloc = DynamicCraftSlotAllocator(slots_dir)
    mx.random.seed(23)
    legacy_slot = legacy_alloc.allocate_or_load_slot("legacy_math", d_model=64, vocab_size=256, rank=8)
    legacy_slot.B = mx.random.normal(legacy_slot.B.shape) * 0.2
    mx.eval(legacy_slot.A, legacy_slot.B)
    legacy_path = legacy_alloc.save_slot("legacy_math", legacy_slot)
    assert legacy_path == slots_dir / "legacy_math.craft.safetensors"

    # Also drop a standalone unmanifested legacy .craft file on disk.
    standalone_slot = LowRankCraftExpansion(hidden_size=64, vocab_size=256, rank=8, scale=1.0)
    standalone_slot.B = mx.ones_like(standalone_slot.B) * 0.05
    mx.eval(standalone_slot.A, standalone_slot.B)
    standalone_alloc = DynamicCraftSlotAllocator(tmp_path / "temp_craft")
    standalone_tmp = standalone_alloc.save_slot("orphan_craft", standalone_slot)
    orphan_target = slots_dir / "orphan_craft.craft.safetensors"
    orphan_target.write_bytes(standalone_tmp.read_bytes())

    # Open the same directory with DynamicQlolaSlotManager: emits .lobe by default
    # while seamlessly verifying and loading legacy .craft slots.
    qlola_mgr = DynamicQlolaSlotManager(slots_dir)
    loaded_legacy = qlola_mgr.load_slot("legacy_math")
    loaded_orphan = qlola_mgr.load_slot("orphan_craft")
    assert mx.array_equal(legacy_slot.A, loaded_legacy.A).item()
    assert mx.array_equal(legacy_slot.B, loaded_legacy.B).item()
    assert mx.array_equal(standalone_slot.A, loaded_orphan.A).item()
    assert mx.array_equal(standalone_slot.B, loaded_orphan.B).item()

    # Save a new domain with DynamicQlolaSlotManager -> emits <domain>.lobe/adapter.safetensors + lobe.json.
    new_slot = qlola_mgr.allocate_or_load_slot("rust_lobe", d_model=64, vocab_size=256, rank=8)
    new_slot.B = mx.random.normal(new_slot.B.shape) * 0.15
    mx.eval(new_slot.A, new_slot.B)
    lobe_adapter_path = qlola_mgr.save_slot(
        "rust_lobe", new_slot, engram_ids=["eng-101", "eng-102"]
    )
    assert lobe_adapter_path == slots_dir / "rust_lobe.lobe" / "adapter.safetensors"
    assert lobe_adapter_path.is_file()
    lobe_json_path = slots_dir / "rust_lobe.lobe" / "lobe.json"
    assert lobe_json_path.is_file()

    lobe_meta = json.loads(lobe_json_path.read_text(encoding="utf-8"))
    assert lobe_meta["format"] == LOBE_FORMAT
    assert lobe_meta["engram_ids"] == ["eng-101", "eng-102"]
    assert qlola_mgr.list_domains() == ["legacy_math", "rust_lobe"]
    assert qlola_mgr.verify_older_slots_frozen() is True

    # Reload via a fresh DynamicQlolaSlotManager and compare logits.
    reloaded_mgr = DynamicQlolaSlotManager(slots_dir)
    reloaded_lobe = reloaded_mgr.load_slot("rust_lobe")
    model = _tiny_model(seed=31)
    tokens = mx.array([[4, 8, 12, 16]], dtype=mx.int32)
    l1 = apply_slot_logits(model, new_slot, tokens)
    l2 = apply_slot_logits(model, reloaded_lobe, tokens)
    mx.eval(l1, l2)
    assert mx.array_equal(l1, l2).item()

    # Run SleepStageOrchestrator backed by DynamicQlolaSlotManager -> emits .lobe cartridge.
    batch_path = tmp_path / "sleep_batch.jsonl"
    batch_path.write_text(
        json.dumps(
            {
                "domain": "sql_lobe",
                "context_tokens": [1, 2, 3, 4, 5],
                "query_tokens": [10, 11, 12, 13],
                "anchor_tokens": [20, 21, 22, 23],
                "prompt": "index scan invariant",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    orchestrator = SleepStageOrchestrator(model, reloaded_mgr, rank=8, anchor_beta=0.5)
    sleep_res = orchestrator.run_sleep_cycle(
        "sql_lobe",
        batch_path,
        tokenizer_fn=lambda text: [((b % 125) + 1) for b in str(text).encode("utf-8")][:32] or [1, 2],
        verifier_fn=lambda dream: bool(dream.prompt.strip()),
        regression_eval_fn=lambda _m, _s: 1.0,
        stage1_steps=4,
        stage2_steps=2,
    )
    assert sleep_res["accepted"] is True
    assert Path(sleep_res["slot_path"]) == slots_dir / "sql_lobe.lobe" / "adapter.safetensors"
    assert (slots_dir / "sql_lobe.lobe" / "lobe.json").is_file()

    # Overwriting a frozen .lobe slot fails closed.
    with pytest.raises(SlotFreezeError):
        reloaded_mgr.save_slot("rust_lobe", reloaded_lobe)

    # Tampering with lobe.json digest fails closed during freeze verification.
    tampered_meta = json.loads(lobe_json_path.read_text(encoding="utf-8"))
    tampered_meta["adapter_sha256"] = "0" * 64
    lobe_json_path.write_text(json.dumps(tampered_meta), encoding="utf-8")
    with pytest.raises(SlotFreezeError):
        reloaded_mgr.verify_older_slots_frozen()

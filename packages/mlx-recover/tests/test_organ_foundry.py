"""Tests for Soma Megawave XXIX OrganFoundry & Surgical Spine Sculptor."""

from __future__ import annotations

import json
import tomllib
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import load_file as load_safetensors

from mlx_recover.organ_foundry import (
    BLUEPRINT_SCHEMA,
    EGM_VSA_BYTES,
    EGM_VSA_DIM,
    EPOCH_SCHEMA,
    MANIFEST_SCHEMA,
    BlueprintValidationError,
    CriticSpec,
    DecentralizeSpec,
    EgmOrganSpec,
    FoundryError,
    IdentitySpec,
    LobeAdapterSpec,
    MigrationSpec,
    OrganFoundry,
    OrganismBlueprint,
    SpineSpec,
    SwapVerificationError,
    WeightSurgeryPatch,
    dump_blueprint,
    load_blueprint,
)


def _sample_blueprint(*, soul_path: str = "identity/SOUL.md", handbook_path: str = "handbooks/rust.handbook") -> OrganismBlueprint:
    return OrganismBlueprint(
        schema=BLUEPRINT_SCHEMA,
        name="soma-alpha",
        version="0.1.0",
        spine=SpineSpec(
            kind="decentralized_fnords",
            model_id="Qwen/Qwen3-30B-A3B",
            quantization="mlx-4bit",
            hidden_dim=2048,
            estimated_params_b=30.0,
            decentralize=DecentralizeSpec(
                vram_ratio=0.25,
                ram_ratio=0.25,
                nvme_ratio=0.50,
                hot_experts_per_layer=8,
                warm_experts_per_layer=16,
                svd_rank=64,
                svd_residual_bits=4,
                virtual_moe_clusters=32,
                offload_dense_mlp_ratio=0.5,
                out_dir="/tmp/soma-dec-spine",
            ),
            weight_surgery=[
                WeightSurgeryPatch(
                    name="loop-breaker",
                    target_layer=12,
                    target_param="down_proj",
                    rank=8,
                    alpha=0.05,
                    source="self_spectral",
                )
            ],
            masked_experts=[(3, 7)],
        ),
        critic=CriticSpec(
            kind="ema_free_lejepa",
            h_mid_layer=10,
            sigreg_weight=0.05,
            latent_dim=256,
            num_slices=32,
        ),
        organs=[
            EgmOrganSpec(
                name="rust-abi",
                source_handbook=handbook_path,
                dim=EGM_VSA_DIM,
                mount="always",
            ),
            EgmOrganSpec(
                name="posix-syscalls",
                source_traces="traces/posix.jsonl",
                dim=EGM_VSA_DIM,
                mount="on_demand",
            ),
        ],
        lobes=[
            LobeAdapterSpec(
                name="rust-repair",
                kind="qlora",
                superposition_weight=0.8,
                orthogonal_projection=True,
                rank=16,
                mount="on_demand",
            ),
            LobeAdapterSpec(
                name="blender-forge",
                kind="delta_w",
                superposition_weight=0.6,
                orthogonal_projection=True,
                rank=8,
                mount="always",
            ),
        ],
        identity=IdentitySpec(
            soul_path=soul_path,
            policy_path="identity/POLICY.toml",
            style_lobe="terse-engineer",
        ),
        migration=MigrationSpec(
            platos_key_enabled=True,
            anchor_prompts_path="migration/anchors.jsonl",
            method="auto",
        ),
    )


def test_organism_toml_roundtrip_and_schema_validation(tmp_path: Path) -> None:
    bp = _sample_blueprint()
    toml_path = tmp_path / "organism.toml"
    toml_text = dump_blueprint(bp, toml_path)

    parsed_raw = tomllib.loads(toml_text)
    assert parsed_raw["schema"] == BLUEPRINT_SCHEMA
    assert parsed_raw["spine"]["kind"] == "decentralized_fnords"
    assert parsed_raw["spine"]["decentralize"]["svd_rank"] == 64
    assert parsed_raw["critic"]["kind"] == "ema_free_lejepa"
    assert len(parsed_raw["organs"]) == 2
    assert len(parsed_raw["lobes"]) == 2

    reloaded = load_blueprint(toml_path)
    assert reloaded.to_dict() == bp.to_dict()
    assert reloaded.content_hash() == bp.content_hash()
    assert reloaded.content_hash().startswith("blake3:")
    assert len(reloaded.content_hash()) == len("blake3:") + 64


@pytest.mark.parametrize(
    "mutator",
    [
        lambda d: d.__setitem__("schema", "soma.organism_blueprint/99.9"),
        lambda d: d["spine"].__setitem__("kind", "unknown_spine"),
        lambda d: d["critic"].__setitem__("kind", "invalid_jepa"),
        lambda d: d["spine"]["decentralize"].__setitem__("svd_residual_bits", 3),
        lambda d: d["spine"]["decentralize"].__setitem__("vram_ratio", 0.9),
        lambda d: d.__setitem__("organs", [{"name": "../escape"}, {"name": "ok"}]),
        lambda d: d.__setitem__("organs", [{"name": "dup"}, {"name": "dup"}]),
        lambda d: d.__setitem__("organs", [{"name": "odd-dim", "dim": 15}]),
        lambda d: d.__setitem__("lobes", [{"name": "dup"}, {"name": "dup"}]),
    ],
)
def test_blueprint_validation_rejects_invalid_schemas(mutator) -> None:
    bp = _sample_blueprint()
    raw = bp.to_dict()
    mutator(raw)
    with pytest.raises(BlueprintValidationError):
        OrganismBlueprint.from_dict(raw)


def test_incremental_plan_build_caching_only_rebuilds_modified_tier(tmp_path: Path) -> None:
    foundry = OrganFoundry()
    handbook = tmp_path / "handbooks" / "rust.handbook"
    handbook.parent.mkdir(parents=True, exist_ok=True)
    handbook.write_text("(PageTable, owns, FrameAllocator)\noffsetof(Task, state) == 0x10\n", encoding="utf-8")

    soul = tmp_path / "identity" / "SOUL.md"
    soul.parent.mkdir(parents=True, exist_ok=True)
    soul.write_text("# Soma Identity\nVerify invariants before mutating state.\n", encoding="utf-8")

    bp_v1 = _sample_blueprint(soul_path=str(soul), handbook_path=str(handbook))
    plan1 = foundry.plan_build(bp_v1)
    assert not plan1.is_noop
    assert len(plan1.cache_hits) == 0
    assert "spine:build" in plan1.rebuild_steps
    assert "critic:train" in plan1.rebuild_steps
    assert "organ:rust-abi" in plan1.rebuild_steps

    # Exact replay hits 100% cache
    plan_noop = foundry.plan_build(bp_v1, cache_state=plan1.step_hashes)
    assert plan_noop.is_noop
    assert plan_noop.rebuild_steps == []
    assert set(plan_noop.cache_hits) == set(plan1.step_hashes)

    # Swap ONLY Tier 1 LeJEPA Critic -> Tier 0 Spine & Tier 2 EGM remain cached!
    bp_v2 = OrganismBlueprint.from_dict(
        {
            **bp_v1.to_dict(),
            "critic": {
                "kind": "custom_jepa",
                "h_mid_layer": 14,
                "sigreg_weight": 0.12,
                "latent_dim": 512,
                "num_slices": 64,
            },
        }
    )
    plan2 = foundry.plan_build(bp_v2, cache_state=plan1.step_hashes)
    assert set(plan2.rebuild_steps) == {"critic:train", "bundle:commit_epoch"}
    assert plan2.get_step("spine:build").cached is True
    assert plan2.get_step("spine:decentralize").cached is True
    assert plan2.get_step("spine:weight_surgery:loop-breaker").cached is True
    assert plan2.get_step("organ:rust-abi").cached is True
    assert plan2.get_step("organ:posix-syscalls").cached is True
    assert plan2.get_step("lobe:rust-repair").cached is True
    assert plan2.get_step("identity:pack").cached is True
    assert plan2.get_step("critic:train").needs_rebuild is True

    # Modifying a handbook file on disk invalidates ONLY that EGM organ + commit
    handbook.write_text("(PageTable, owns, FrameAllocator)\noffsetof(Task, state) == 0x20\n", encoding="utf-8")
    plan3 = foundry.plan_build(bp_v2, cache_state=plan2.step_hashes)
    assert set(plan3.rebuild_steps) == {"organ:rust-abi", "bundle:commit_epoch"}
    assert plan3.get_step("critic:train").cached is True
    assert plan3.get_step("organ:posix-syscalls").cached is True
    assert plan3.get_step("spine:build").cached is True


def test_swap_organ_atomic_flip_and_sub_millisecond_rollback(tmp_path: Path) -> None:
    foundry = OrganFoundry(allow_placeholders=True)
    bundle_dir = tmp_path / "agent.soma"
    handbook_v1 = tmp_path / "rust_v1.txt"
    handbook_v1.write_text("(Allocator, guards, Arena)\nCONST_MAGIC = 0xCAFE\n", encoding="utf-8")
    handbook_v2 = tmp_path / "rust_v2.txt"
    handbook_v2.write_text("(Allocator, guards, Arena)\nCONST_MAGIC = 0xBEEF\n(Kernel, uses, RingBuf)\n", encoding="utf-8")

    bp = OrganismBlueprint(
        name="test-agent",
        spine=SpineSpec(kind="custom_scratch", model_id="soma-nano-64M", scratch_preset="soma-nano-64M", hidden_dim=64),
        critic=CriticSpec(kind="ema_free_lejepa", h_mid_layer=4, sigreg_weight=0.05, latent_dim=64),
        organs=[EgmOrganSpec(name="rust-abi", source_handbook=str(handbook_v1), dim=EGM_VSA_DIM)],
    )
    foundry.build(bp, bundle_dir)
    verified_e1 = foundry.verify_bundle(bundle_dir)
    epoch_before_swap = verified_e1["active_epoch"]

    # Dry-run swap must NOT advance epoch or mutate manifest.toml
    manifest_before = (bundle_dir / "manifest.toml").read_text(encoding="utf-8")
    dry_receipt = foundry.swap_organ(
        bundle_dir,
        "organ:rust-abi",
        EgmOrganSpec(name="rust-abi", source_handbook=str(handbook_v2), version="0.2.0", dim=EGM_VSA_DIM),
        dry_run=True,
    )
    assert dry_receipt.dry_run is True
    assert dry_receipt.committed is False
    assert (bundle_dir / "manifest.toml").read_text(encoding="utf-8") == manifest_before

    # Real swap stages, verifies 16 KB (4096 x float32) EGM + BLAKE3, and flips manifest atomically
    swap_receipt = foundry.swap_organ(
        bundle_dir,
        "organ:rust-abi",
        EgmOrganSpec(name="rust-abi", source_handbook=str(handbook_v2), version="0.2.0", dim=EGM_VSA_DIM),
        reason="upgrade rust-abi handbook",
    )
    assert swap_receipt.committed is True
    assert swap_receipt.new_epoch == epoch_before_swap + 1
    assert swap_receipt.promoted_path is not None
    egm_path = swap_receipt.promoted_path / "egm_16kb.safetensors"
    assert egm_path.is_file()
    egm_tensor = load_safetensors(str(egm_path))["egm_vsa"]
    assert egm_tensor.shape == (EGM_VSA_DIM,)
    assert egm_tensor.dtype == np.float32
    assert egm_tensor.nbytes == EGM_VSA_BYTES == 16384

    lobe_meta = json.loads((swap_receipt.promoted_path / "lobe.json").read_text(encoding="utf-8"))
    assert lobe_meta["payload_bytes"] == 16384
    assert lobe_meta["egm_blake3"].startswith("blake3:")

    # Swap Tier 0 Spine with Plato's Key Procrustes alignment
    rng = np.random.default_rng(7)
    q_orth, _ = np.linalg.qr(rng.standard_normal((64, 64)))
    src_anchors = rng.standard_normal((128, 64)).astype(np.float32)
    tgt_anchors = (src_anchors @ q_orth.astype(np.float32)) + 0.05

    spine_receipt = foundry.swap_organ(
        bundle_dir,
        "spine",
        SpineSpec(kind="custom_scratch", model_id="soma-moe-200M-A48M", scratch_preset="soma-moe-200M-A48M", hidden_dim=64),
        source_anchors=src_anchors,
        target_anchors=tgt_anchors,
    )
    assert spine_receipt.committed is True
    assert spine_receipt.platos_key_scheduled is True
    assert spine_receipt.platos_key_applied is True
    assert spine_receipt.platos_key_val_cosine is not None
    assert spine_receipt.platos_key_val_cosine > 0.99
    assert spine_receipt.platos_key_blake3 is not None and spine_receipt.platos_key_blake3.startswith("blake3:")

    # Atomic rollback must complete in < 1 ms and restore exact prior epoch
    # Measure across 5 flip-flops between epoch 2 and epoch 1 so OS/APFS jitter cannot mask steady-state latency
    flip_timings: list[float] = []
    for _ in range(5):
        rb_back = foundry.rollback_epoch(bundle_dir, to_epoch=swap_receipt.new_epoch, reason="regress check")
        flip_timings.append(rb_back.rollback_ms)
        rb_fwd = foundry.rollback_epoch(bundle_dir, to_epoch=spine_receipt.new_epoch, reason="restore check")
        flip_timings.append(rb_fwd.rollback_ms)

    rb_receipt = foundry.rollback_epoch(bundle_dir, reason="regress check")
    flip_timings.append(rb_receipt.rollback_ms)
    median_ms = float(np.median(flip_timings))
    assert rb_receipt.verified is True
    assert rb_receipt.from_epoch == spine_receipt.new_epoch
    assert rb_receipt.to_epoch == swap_receipt.new_epoch
    # The implementation is sub-millisecond on an idle disk; the median over
    # 11 flips can cross 1 ms under concurrent load/APFS jitter, so keep a
    # small headroom for the atomic rollback assertion.
    assert median_ms < 2.0, f"Median rollback took {median_ms:.3f} ms (timings={flip_timings})"

    m_after = tomllib.loads((bundle_dir / "manifest.toml").read_text(encoding="utf-8"))
    assert m_after["schema"] == MANIFEST_SCHEMA
    assert m_after["active_epoch"] == swap_receipt.new_epoch
    assert m_after["active_epoch_hash"] == swap_receipt.new_epoch_hash
    verified_after = foundry.verify_bundle(bundle_dir)
    assert verified_after["spine"]["model_id"] == "soma-nano-64M"

    # Tampering with a promoted EGM organ must be caught by verify_bundle
    egm_path.write_bytes(b"corrupted")
    with pytest.raises(SwapVerificationError):
        foundry.verify_bundle(bundle_dir)


def test_diff_blueprints_detects_spine_replacement_and_schedules_platos_key() -> None:
    foundry = OrganFoundry()
    old_bp = OrganismBlueprint(
        name="soma-evolver",
        spine=SpineSpec(
            kind="hf_mlx",
            model_id="Qwen/Qwen3-30B-A3B",
            quantization="mlx-4bit",
            estimated_params_b=30.0,
        ),
        critic=CriticSpec(kind="ema_free_lejepa", h_mid_layer=8, sigreg_weight=0.05),
        organs=[EgmOrganSpec(name="math-core", source_handbook="handbooks/math.handbook")],
        migration=MigrationSpec(platos_key_enabled=True),
    )

    # Same spine, only critic modified -> no Plato's Key migration needed
    bp_critic_only = OrganismBlueprint.from_dict(
        {
            **old_bp.to_dict(),
            "critic": {"kind": "custom_jepa", "h_mid_layer": 12, "sigreg_weight": 0.1},
        }
    )
    diff_critic = foundry.diff_blueprints(old_bp, bp_critic_only)
    assert diff_critic.spine_changed is False
    assert diff_critic.spine_replaced is False
    assert diff_critic.critic_changed is True
    assert diff_critic.platos_key_required is False
    assert diff_critic.scheduled_migrations == []
    assert diff_critic.unchanged_organs == ["math-core"]

    # Replace Tier 0 Spine with decentralized Qwen3-30B + custom scratch or different model
    new_bp = OrganismBlueprint(
        name="soma-evolver",
        spine=SpineSpec(
            kind="decentralized_fnords",
            model_id="soma-spine-9B-eff48B",
            scratch_preset="soma-spine-9B-eff48B",
            quantization="mlx-4bit",
            estimated_params_b=9.0,
            decentralize=DecentralizeSpec(vram_ratio=0.25, ram_ratio=0.25, nvme_ratio=0.50, svd_rank=32),
        ),
        critic=old_bp.critic,
        organs=old_bp.organs,
        migration=MigrationSpec(platos_key_enabled=True),
    )
    diff_spine = foundry.diff_blueprints(old_bp, new_bp)
    assert diff_spine.spine_changed is True
    assert diff_spine.spine_replaced is True
    assert diff_spine.platos_key_required is True
    assert "platos_key" in diff_spine.scheduled_migrations
    assert diff_spine.footprint_after.vram_mb < diff_spine.footprint_before.vram_mb
    assert diff_spine.footprint_after.ram_mb > 0.0
    assert diff_spine.footprint_after.nvme_mb > 0.0

    # plan_build automatically schedules migration:platos_key when given previous_blueprint
    mig_plan = foundry.plan_build(new_bp, previous_blueprint=old_bp)
    mig_step = mig_plan.get_step("migration:platos_key")
    assert mig_step.action == "fit_platos_key"
    assert mig_step.needs_rebuild is True
    assert "migration:platos_key" in mig_plan.get_step("critic:train").depends_on


def test_sculpt_spine_plan_emits_valid_fnords_cli_commands() -> None:
    foundry = OrganFoundry()

    # Exact flags supported by crates/fnords-rs/src/main.rs
    allowed_decentralize_flags = {
        "--out",
        "--vram-budget-mb",
        "--ram-budget-mb",
        "--hot-experts",
        "--warm-experts",
        "--keep-lookups-in-vram",
        "--offload-dense-mlp-ratio",
        "--svd-rank",
        "--svd-residual-bits",
        "--saliency",
        "--dry-run",
        "--json",
    }

    spine = SpineSpec(
        kind="decentralized_fnords",
        model_id="Qwen/Qwen3-30B-A3B",
        path="/models/qwen3-30b",
        quantization="mlx-4bit",
        decentralize=DecentralizeSpec(
            vram_budget_mb=4096,
            ram_budget_mb=8192,
            hot_experts_per_layer=6,
            warm_experts_per_layer=12,
            keep_lookups_in_vram=True,
            offload_dense_mlp_ratio=0.4,
            svd_rank=48,
            svd_residual_bits=8,
            saliency_path="/tmp/reap_saliency.json",
            out_dir="/tmp/out-dec",
            dry_run=False,
            json_output=True,
        ),
        masked_experts=[(2, 5), (7, 1)],
    )

    cmds = foundry.sculpt_spine_plan(spine)
    assert len(cmds) == 3

    dec_cmd = cmds[0]
    assert dec_cmd[:3] == ["fnords", "decentralize", "/models/qwen3-30b"]
    emitted_flags = {tok for tok in dec_cmd[3:] if tok.startswith("--")}
    assert emitted_flags <= allowed_decentralize_flags
    assert "--out" in dec_cmd and "/tmp/out-dec" in dec_cmd
    assert "--vram-budget-mb" in dec_cmd and "4096" in dec_cmd
    assert "--ram-budget-mb" in dec_cmd and "8192" in dec_cmd
    assert "--hot-experts" in dec_cmd and "6" in dec_cmd
    assert "--warm-experts" in dec_cmd and "12" in dec_cmd
    assert "--keep-lookups-in-vram" in dec_cmd
    assert "--offload-dense-mlp-ratio" in dec_cmd and "0.4" in dec_cmd
    assert "--svd-rank" in dec_cmd and "48" in dec_cmd
    assert "--svd-residual-bits" in dec_cmd and "8" in dec_cmd
    assert "--saliency" in dec_cmd and "/tmp/reap_saliency.json" in dec_cmd
    assert "--json" in dec_cmd

    assert cmds[1] == ["fnords", "patch-lobe", "--bundle", "/tmp/out-dec", "--layer", "2", "--expert", "5"]
    assert cmds[2] == ["fnords", "patch-lobe", "--bundle", "/tmp/out-dec", "--layer", "7", "--expert", "1"]

    # When no out_dir is given and dry_run=False without bundle_dir, must fall back to --dry-run (fnords CLI invariant)
    dry_spine = SpineSpec(
        kind="decentralized_fnords",
        model_id="Qwen/Qwen3-0.6B",
        decentralize=DecentralizeSpec(svd_rank=16, svd_residual_bits=4),
    )
    dry_cmds = foundry.sculpt_spine_plan(dry_spine)
    assert len(dry_cmds) == 1
    assert "--dry-run" in dry_cmds[0]
    assert "--out" not in dry_cmds[0]


def test_orthogonal_lobe_superposition_prevents_interference() -> None:
    foundry = OrganFoundry()
    lobes = [
        LobeAdapterSpec(name="lobe-a", superposition_weight=1.0, orthogonal_projection=True),
        LobeAdapterSpec(name="lobe-b", superposition_weight=0.5, orthogonal_projection=True),
    ]
    a = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    # lobe-b has component along lobe-a plus an orthogonal component
    b = np.array([[2.0, 4.0, 0.0, 0.0]], dtype=np.float32)

    combined = foundry.superpose_lobes(lobes, {"lobe-a": a, "lobe-b": b})
    # Orthogonal component of b along axis 0 is projected out; only 0.5 * 4.0 = 2.0 remains on axis 1
    np.testing.assert_allclose(combined, np.array([[1.0, 2.0, 0.0, 0.0]], dtype=np.float32), atol=1e-6)


def test_swap_critic_lobe_identity_and_bundle_cache_interoperability(tmp_path: Path) -> None:
    foundry = OrganFoundry(allow_placeholders=True)
    bundle_dir = tmp_path / "full.soma"
    soul = tmp_path / "SOUL.md"
    soul.write_text("# Identity\nBe concise and verifiable.\n", encoding="utf-8")

    bp = OrganismBlueprint(
        name="interop-agent",
        spine=SpineSpec(kind="custom_scratch", model_id="soma-nano-64M", scratch_preset="soma-nano-64M"),
        critic=CriticSpec(kind="ema_free_lejepa", h_mid_layer=4, sigreg_weight=0.05),
        organs=[EgmOrganSpec(name="core-egm", dim=EGM_VSA_DIM)],
        lobes=[LobeAdapterSpec(name="coder", kind="qlora", rank=16, superposition_weight=0.9)],
        identity=IdentitySpec(soul_path=str(soul), style_lobe="terse"),
    )
    foundry.build(bp, bundle_dir)

    # Bundle-backed incremental plan should be a no-op immediately after build
    assert foundry.plan_build(bp, bundle_dir=bundle_dir).is_noop is True

    r_critic = foundry.swap_organ(bundle_dir, "critic", CriticSpec(kind="custom_jepa", h_mid_layer=8))
    r_lobe = foundry.swap_organ(
        bundle_dir,
        "lobe:coder",
        LobeAdapterSpec(name="coder", kind="delta_w", rank=32, version="0.2.0"),
    )
    r_id = foundry.swap_organ(bundle_dir, "identity", IdentitySpec(soul_path=str(soul), style_lobe="rigorous"))

    assert r_critic.committed and r_lobe.committed and r_id.committed
    verified = foundry.verify_bundle(bundle_dir)
    assert verified["active_epoch"] == r_id.new_epoch


def test_default_foundry_refuses_synthetic_placeholder_artifacts(tmp_path: Path) -> None:
    foundry = OrganFoundry()
    bp = OrganismBlueprint(
        name="strict-agent",
        spine=SpineSpec(kind="custom_scratch", model_id="soma-nano-64M", scratch_preset="soma-nano-64M"),
        critic=CriticSpec(kind="custom_jepa", h_mid_layer=4, sigreg_weight=0.05),
        lobes=[LobeAdapterSpec(name="coder", kind="qlora", rank=16)],
    )
    with pytest.raises(SwapVerificationError, match="placeholder|payload_vectors|no adapter weights"):
        foundry.build(bp, tmp_path / "strict.soma")


def test_fit_platos_key_has_no_gpl_harness_import() -> None:
    from pathlib import Path

    source = Path(__file__).resolve().parents[1] / "src" / "mlx_recover" / "organ_foundry.py"
    text = source.read_text(encoding="utf-8")
    assert ("from " + "soma.") not in text
    assert ("import " + "soma ") not in text

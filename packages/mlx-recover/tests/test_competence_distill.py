"""Tests for MLX Competence-Boundary Distiller & Metacognitive .lobe Trainer."""

from __future__ import annotations

import json
import tomllib
from pathlib import Path

import numpy as np
import pytest

from mlx_recover.competence_distill import (
    COMPETENCE_ROUTER_SCHEMA,
    EPISTEMIC_VECTOR_SCHEMA,
    METACOG_LOBE_KIND,
    METACOG_LOBE_SCHEMA,
    ORGAN_LABELS,
    CompetenceBoundaryMapper,
    CompetenceProbe,
    MetacogLobeDistiller,
    SymbolicOrganKind,
    SymbolicRouterHeadTrainer,
    UniversalEpistemicProbe,
    format_symbolic_call,
    generate_default_probes,
    verify_epistemic_vector_json,
    verify_metacog_lobe,
    verify_router_weights_json,
)
from mlx_recover.organ_foundry import LOBE_FORMAT


def _make_separable_h_mid(
    organ: SymbolicOrganKind,
    *,
    h_dim: int = 32,
    rng: np.random.Generator,
    scale: float = 2.5,
) -> np.ndarray:
    """Create a class-characteristic hidden state vector ``h_mid`` with Gaussian noise."""
    vec = rng.normal(0.0, 0.25, size=(h_dim,)).astype(np.float32)
    block = h_dim // 6
    start = int(organ) * block
    end = start + block if int(organ) < 5 else h_dim
    vec[start:end] += scale
    return vec


def test_symbolic_organ_kind_matches_rust_enum() -> None:
    assert int(SymbolicOrganKind.SELF_COMPUTE) == 0
    assert int(SymbolicOrganKind.MATH_ORGAN) == 1
    assert int(SymbolicOrganKind.HANDBOOK_ORGAN) == 2
    assert int(SymbolicOrganKind.EGM_CONSTRAINT_ORGAN) == 3
    assert int(SymbolicOrganKind.VERIFIER_ORGAN) == 4
    assert int(SymbolicOrganKind.EXTERNAL_TOOL) == 5

    assert [o.label for o in SymbolicOrganKind] == list(ORGAN_LABELS)
    assert [o.tag for o in SymbolicOrganKind] == ["", "calc", "handbook", "egm", "verify", "tool"]
    assert format_symbolic_call(SymbolicOrganKind.MATH_ORGAN, "0x1000 + 27 * 16") == "<calc>0x1000 + 27 * 16</calc>"
    assert format_symbolic_call(SymbolicOrganKind.SELF_COMPUTE, "Paris") == "Paris"


def test_generate_default_probes_covers_all_six_domains_deterministically() -> None:
    probes_a = generate_default_probes(seed=42, per_domain=6)
    probes_b = generate_default_probes(seed=42, per_domain=6)
    assert probes_a == probes_b
    assert len(probes_a) == 36

    by_domain: dict[SymbolicOrganKind, list[CompetenceProbe]] = {o: [] for o in SymbolicOrganKind}
    for p in probes_a:
        by_domain[p.domain_organ].append(p)
        assert p.prompt.strip()
        assert p.expected_answer.strip()
        if p.domain_organ != SymbolicOrganKind.SELF_COMPUTE:
            assert p.symbolic_query.strip()

    for organ in SymbolicOrganKind:
        assert len(by_domain[organ]) == 6


def test_competence_boundary_mapper_separates_self_from_symbolic_organs() -> None:
    probes = generate_default_probes(seed=42, per_domain=6)
    rng = np.random.default_rng(123)

    # Simulate a small Spine:
    # - Competent on SELF_COMPUTE (correct + low surprise 0.08)
    # - Also happens to get the first 2 MATH_ORGAN probes right with low surprise (must map to SELF_COMPUTE!)
    # - Gets one HANDBOOK_ORGAN probe right by lucky guess, but with high surprise 0.72 (must route to HANDBOOK_ORGAN!)
    # - Fails remaining non-self probes, some with overconfident low surprise, some with high surprise.
    math_seen = 0
    handbook_seen = 0

    def mock_spine(probe: CompetenceProbe) -> tuple[str, np.ndarray, float]:
        nonlocal math_seen, handbook_seen
        if probe.domain_organ == SymbolicOrganKind.SELF_COMPUTE:
            h = _make_separable_h_mid(SymbolicOrganKind.SELF_COMPUTE, rng=rng)
            return probe.expected_answer, h, 0.08

        if probe.domain_organ == SymbolicOrganKind.MATH_ORGAN:
            math_seen += 1
            if math_seen <= 2:
                h = _make_separable_h_mid(SymbolicOrganKind.SELF_COMPUTE, rng=rng)
                return probe.expected_answer, h, 0.12
            h = _make_separable_h_mid(SymbolicOrganKind.MATH_ORGAN, rng=rng)
            return "999999", h, 0.68

        if probe.domain_organ == SymbolicOrganKind.HANDBOOK_ORGAN:
            handbook_seen += 1
            h = _make_separable_h_mid(SymbolicOrganKind.HANDBOOK_ORGAN, rng=rng)
            if handbook_seen == 1:
                # Lucky guess but high surprise -> must still abstain to HANDBOOK_ORGAN
                return probe.expected_answer, h, 0.72
            # Overconfident hallucination (wrong & low surprise)
            return "0xdead0000", h, 0.20

        h = _make_separable_h_mid(probe.domain_organ, rng=rng)
        return f"wrong_guess_{probe.probe_id}", h, 0.75

    mapper = CompetenceBoundaryMapper(surprise_threshold=0.35)
    report = mapper.map_boundary(probes, mock_spine)

    assert report.feature_dim == 32
    assert report.surprise_threshold == pytest.approx(0.35)
    assert report.per_domain[SymbolicOrganKind.SELF_COMPUTE].naked_accuracy == pytest.approx(1.0)
    assert report.per_domain[SymbolicOrganKind.SELF_COMPUTE].routed_to_self == 6
    assert report.per_domain[SymbolicOrganKind.SELF_COMPUTE].routed_to_organ == 0

    # First 2 MATH_ORGAN probes were correct & low-surprise -> routed to SELF_COMPUTE (anti-over-abstention)
    math_stats = report.per_domain[SymbolicOrganKind.MATH_ORGAN]
    assert math_stats.naked_correct == 2
    assert math_stats.routed_to_self == 2
    assert math_stats.routed_to_organ == 4

    # HANDBOOK_ORGAN had 1 lucky high-surprise guess + 5 overconfident wrong guesses -> all 6 routed to HANDBOOK_ORGAN
    hb_stats = report.per_domain[SymbolicOrganKind.HANDBOOK_ORGAN]
    assert hb_stats.naked_correct == 1
    assert hb_stats.routed_to_organ == 6
    assert hb_stats.overconfident_errors == 5
    assert report.overconfidence_error_rate == pytest.approx(5.0 / len(probes))

    # Overall checks
    assert 0.0 < report.overall_naked_accuracy < 0.5
    assert 0.5 < report.abstention_rate < 1.0


def test_competence_boundary_mapper_validates_inputs() -> None:
    mapper = CompetenceBoundaryMapper()
    with pytest.raises(ValueError, match="non-empty"):
        mapper.map_boundary([], lambda p: ("x", np.zeros(4), 0.1))

    probes = generate_default_probes(seed=7, per_domain=1)[:2]

    def bad_dim_spine(p: CompetenceProbe) -> tuple[str, np.ndarray, float]:
        dim = 8 if p.probe_id == probes[0].probe_id else 12
        return p.expected_answer, np.zeros(dim, dtype=np.float32), 0.1

    with pytest.raises(ValueError, match="Inconsistent h_mid dim"):
        mapper.map_boundary(probes, bad_dim_spine)


def test_symbolic_router_head_trainer_heldout_accuracy_and_rust_export(tmp_path: Path) -> None:
    rng = np.random.default_rng(2026)
    h_dim = 48
    n_per_class = 30

    h_list: list[np.ndarray] = []
    s_list: list[float] = []
    y_list: list[int] = []

    for organ in SymbolicOrganKind:
        for _ in range(n_per_class):
            # Give SELF_COMPUTE lower surprise and larger scale to exercise feature scaling fold-back
            h_vec = _make_separable_h_mid(organ, h_dim=h_dim, rng=rng, scale=3.0) * 10.0
            surprise = (
                float(rng.uniform(0.02, 0.22))
                if organ == SymbolicOrganKind.SELF_COMPUTE
                else float(rng.uniform(0.45, 0.95))
            )
            h_list.append(h_vec)
            s_list.append(surprise)
            y_list.append(int(organ))

    h_all = np.stack(h_list, axis=0)
    s_all = np.asarray(s_list, dtype=np.float32)
    y_all = np.asarray(y_list, dtype=np.int64)

    perm = rng.permutation(len(y_all))
    split = int(0.75 * len(y_all))
    tr_idx, te_idx = perm[:split], perm[split:]

    trainer = SymbolicRouterHeadTrainer(
        h_dim=h_dim,
        surprise_threshold=0.35,
        confidence_threshold=0.55,
        l2_reg=1e-3,
        lr=0.08,
        epochs=300,
        seed=42,
    )
    train_res = trainer.train(h_all[tr_idx], s_all[tr_idx], y_all[tr_idx], val_split=0.15)
    assert train_res.train_metrics.accuracy >= 0.95
    assert train_res.val_metrics is not None
    assert train_res.val_metrics.accuracy >= 0.90

    heldout = trainer.evaluate(h_all[te_idx], s_all[te_idx], y_all[te_idx])
    assert heldout.accuracy >= 0.90
    assert heldout.macro_f1 >= 0.90

    export_path = tmp_path / "competence_router.json"
    trainer.export_rust_router_weights(export_path)
    assert export_path.is_file()

    doc = verify_router_weights_json(export_path)
    assert doc["schema"] == COMPETENCE_ROUTER_SCHEMA
    assert doc["input_dim"] == h_dim + 1
    assert doc["num_classes"] == 6
    assert doc["labels"] == list(ORGAN_LABELS)
    assert len(doc["weights"]) == 6
    assert len(doc["weights"][0]) == h_dim + 1
    assert len(doc["bias"]) == 6
    assert doc["surprise_threshold"] == pytest.approx(0.35)
    assert doc["confidence_threshold"] == pytest.approx(0.55)
    assert str(doc["blake3"]).startswith("blake3:")

    # Verify raw Rust-style dot product W @ [h_mid, surprise] + b matches trainer.predict()
    w_raw = np.asarray(doc["weights"], dtype=np.float64)
    b_raw = np.asarray(doc["bias"], dtype=np.float64)
    x_test = np.concatenate([h_all[te_idx], s_all[te_idx, None]], axis=1)
    raw_preds = np.argmax(x_test @ w_raw.T + b_raw[None, :], axis=1)
    np.testing.assert_array_equal(raw_preds, trainer.predict(h_all[te_idx], s_all[te_idx]))

    # Reload via classmethod and verify identical probabilities
    reloaded = SymbolicRouterHeadTrainer.from_rust_weights_json(export_path)
    np.testing.assert_allclose(
        reloaded.predict_proba(h_all[te_idx], s_all[te_idx]),
        trainer.predict_proba(h_all[te_idx], s_all[te_idx]),
        atol=1e-7,
    )

    # Tampering must be caught by BLAKE3 verification
    tampered = dict(doc)
    tampered["surprise_threshold"] = 0.99
    with pytest.raises(ValueError, match="BLAKE3 mismatch"):
        verify_router_weights_json(tampered)


def test_metacog_lobe_distiller_synthesizes_balanced_dpo_and_packages_lobe(tmp_path: Path) -> None:
    probes = generate_default_probes(seed=42, per_domain=4)
    rng = np.random.default_rng(77)
    h_dim = 24

    def spine_eval(probe: CompetenceProbe) -> tuple[str, np.ndarray, float]:
        h = _make_separable_h_mid(probe.domain_organ, h_dim=h_dim, rng=rng, scale=2.8)
        if probe.domain_organ == SymbolicOrganKind.SELF_COMPUTE:
            return probe.expected_answer, h, 0.09
        return "confident_hallucinated_answer", h, 0.81

    mapper = CompetenceBoundaryMapper(surprise_threshold=0.35)
    report = mapper.map_boundary(probes, spine_eval)

    trainer = SymbolicRouterHeadTrainer(surprise_threshold=0.35, confidence_threshold=0.5)
    res = trainer.fit_from_report(report, epochs=250)
    assert res.train_metrics.accuracy >= 0.90

    distiller = MetacogLobeDistiller()
    dpo_pairs = distiller.synthesize_dpo_pairs(report)
    assert len(dpo_pairs) == len(probes)

    abstention_pairs = [p for p in dpo_pairs if p.is_abstention]
    self_pairs = [p for p in dpo_pairs if not p.is_abstention]
    assert len(abstention_pairs) == 20  # 5 symbolic organs * 4 probes each
    assert len(self_pairs) == 4  # 1 SELF_COMPUTE * 4 probes

    # Verify symbolic tag formatting for out-of-boundary pairs
    expected_tags = {
        SymbolicOrganKind.MATH_ORGAN: "<calc>",
        SymbolicOrganKind.HANDBOOK_ORGAN: "<handbook>",
        SymbolicOrganKind.EGM_CONSTRAINT_ORGAN: "<egm>",
        SymbolicOrganKind.VERIFIER_ORGAN: "<verify>",
        SymbolicOrganKind.EXTERNAL_TOOL: "<tool>",
    }
    for pair in abstention_pairs:
        open_tag = expected_tags[pair.target_organ]
        close_tag = open_tag.replace("<", "</")
        assert pair.chosen.startswith(open_tag) and pair.chosen.endswith(close_tag)
        assert pair.rejected == "confident_hallucinated_answer"

    # Verify anti-over-abstention SELF_COMPUTE pairs
    for pair in self_pairs:
        assert pair.target_organ == SymbolicOrganKind.SELF_COMPUTE
        assert not pair.chosen.startswith("<")
        assert pair.rejected.startswith("<tool>") and pair.rejected.endswith("</tool>")

    # Test optional class balancing
    balanced_pairs = distiller.synthesize_dpo_pairs(report, balance_classes=True, seed=42)
    assert sum(1 for p in balanced_pairs if p.is_abstention) == sum(
        1 for p in balanced_pairs if not p.is_abstention
    )

    # Package BLAKE3-verified .lobe directory
    lobe_dir = distiller.package_metacog_lobe(
        tmp_path / "metacog_reflex.lobe",
        router_weights=trainer,
        dpo_pairs=dpo_pairs,
        base_hash="blake3:" + ("a" * 64),
    )

    assert (lobe_dir / "lobe.toml").is_file()
    assert (lobe_dir / "competence_router.json").is_file()
    assert (lobe_dir / "metacog_dpo.jsonl").is_file()

    manifest = verify_metacog_lobe(lobe_dir)
    assert manifest["format"] == LOBE_FORMAT
    assert manifest["schema"] == METACOG_LOBE_SCHEMA
    assert manifest["kind"] == METACOG_LOBE_KIND
    assert manifest["stats"]["num_dpo_pairs"] == len(dpo_pairs)
    assert manifest["stats"]["num_abstention_pairs"] == 20
    assert manifest["stats"]["num_self_compute_pairs"] == 4

    toml_doc = tomllib.loads((lobe_dir / "lobe.toml").read_text(encoding="utf-8"))
    assert toml_doc["files"]["competence_router_blake3"].startswith("blake3:")
    assert toml_doc["files"]["metacog_dpo_blake3"].startswith("blake3:")

    jsonl_rows = [
        json.loads(line)
        for line in (lobe_dir / "metacog_dpo.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(jsonl_rows) == len(dpo_pairs)

    # Tampering with metacog_dpo.jsonl must fail verify_metacog_lobe
    (lobe_dir / "metacog_dpo.jsonl").write_text(
        (lobe_dir / "metacog_dpo.jsonl").read_text(encoding="utf-8") + "\n{}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="BLAKE3 mismatch"):
        verify_metacog_lobe(lobe_dir)


def test_auto_calibrate_threshold_and_package_from_router_path(tmp_path: Path) -> None:
    probes = generate_default_probes(seed=9, per_domain=2)
    rng = np.random.default_rng(9)

    def spine_fn(probe: CompetenceProbe) -> tuple[str, np.ndarray, float]:
        h = _make_separable_h_mid(probe.domain_organ, h_dim=16, rng=rng)
        if probe.domain_organ == SymbolicOrganKind.SELF_COMPUTE:
            return probe.expected_answer, h, 0.15
        return "wrong", h, 0.70

    mapper = CompetenceBoundaryMapper(auto_calibrate_threshold=True)
    report = mapper.map_boundary(probes, spine_fn)
    assert 0.15 <= report.competence_boundary_threshold <= 0.70
    assert report.surprise_threshold == pytest.approx(report.competence_boundary_threshold)

    trainer = SymbolicRouterHeadTrainer(surprise_threshold=report.surprise_threshold)
    trainer.fit_from_report(report, epochs=200)
    router_json = trainer.export_rust_router_weights(tmp_path / "router.json")

    distiller = MetacogLobeDistiller()
    pairs = distiller.synthesize_dpo_pairs(report)
    lobe_dir = distiller.package_metacog_lobe(
        tmp_path / "from_path.lobe",
        router_weights=router_json,
        dpo_pairs=pairs,
        base_hash="blake3:" + ("b" * 64),
    )
    manifest = verify_metacog_lobe(lobe_dir)
    assert manifest["stats"]["num_dpo_pairs"] == len(pairs)


def _make_epistemic_q3_batch(
    rng: np.random.Generator,
    direction: np.ndarray,
    *,
    n_samples: int,
    domain_shift: np.ndarray | None = None,
    sep: float = 2.5,
    noise_std: float = 0.8,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate synthetic ``3L/4`` activations with a universal failure direction."""
    dim = direction.shape[0]
    y_fail = np.array([0, 1] * (n_samples // 2) + ([0] if n_samples % 2 else []), dtype=np.int64)
    rng.shuffle(y_fail)
    x = rng.normal(0.0, noise_std, size=(n_samples, dim))
    if domain_shift is not None:
        x += domain_shift[None, :]
    x += np.where(y_fail[:, None] == 1, sep * direction[None, :], -sep * direction[None, :])
    return x.astype(np.float32), y_fail


def test_universal_epistemic_probe_diff_means_and_ridge_auroc() -> None:
    rng = np.random.default_rng(1337)
    dim = 1024
    total_layers = 28
    layer_q3 = int(0.75 * total_layers) - 1  # Layer 20 (0-indexed 3L/4)

    true_dir = rng.normal(size=(dim,))
    true_dir /= np.linalg.norm(true_dir)

    # Train on domain A, evaluate zero-shot on unseen domain B sharing the 3L/4 failure direction
    shift_a = rng.normal(0.0, 0.3, size=(dim,))
    shift_b = rng.normal(0.0, 0.3, size=(dim,))
    x_train, y_train = _make_epistemic_q3_batch(rng, true_dir, n_samples=120, domain_shift=shift_a)
    x_test, y_test = _make_epistemic_q3_batch(rng, true_dir, n_samples=120, domain_shift=shift_b)

    probe_dm = UniversalEpistemicProbe.fit_diff_means(
        x_train, y_train, layer_index=layer_q3, total_layers=total_layers
    )
    assert probe_dm.layer_index == layer_q3
    assert probe_dm.total_layers == total_layers
    assert probe_dm.dim == dim
    assert probe_dm.threshold == pytest.approx(0.0)
    assert probe_dm.evaluate_auroc(x_train, y_train) >= 0.90
    assert probe_dm.evaluate_auroc(x_test, y_test) >= 0.90

    probe_ridge = UniversalEpistemicProbe.fit_ridge(
        x_train, y_train, layer_index=layer_q3, total_layers=total_layers, lam=300.0
    )
    assert probe_ridge.threshold == pytest.approx(0.5)
    assert probe_ridge.evaluate_auroc(x_train, y_train) >= 0.90
    assert probe_ridge.evaluate_auroc(x_test, y_test) >= 0.90

    # Single-vector score() and predict() consistency
    single_score = probe_ridge.score(x_test[0])
    assert isinstance(single_score, np.ndarray)
    assert single_score.ndim == 0
    assert probe_ridge.predict(x_test[0]) == (float(single_score) > probe_ridge.threshold)


def test_universal_epistemic_probe_platos_key_teleportation_1024_to_2048() -> None:
    rng = np.random.default_rng(2027)
    d_src, d_tgt = 1024, 2048

    # Unknown semi-orthogonal cross-Spine embedding map Q: (1024, 2048) with Q @ Q.T = I_1024
    raw_map = rng.normal(size=(d_src, d_tgt))
    q_orth, _ = np.linalg.qr(raw_map.T)
    q_map = q_orth.T  # shape (1024, 2048)

    # Target Spine has heterogeneous per-channel scale and mean offset
    tgt_scale = rng.uniform(0.5, 2.0, size=(1, d_tgt))
    tgt_offset = rng.normal(0.0, 0.4, size=(1, d_tgt))

    true_dir_src = rng.normal(size=(d_src,))
    true_dir_src /= np.linalg.norm(true_dir_src)

    # 1. Fit source epistemic probes ONLY on 1024-d source Spine labels
    x_src_train, y_src_train = _make_epistemic_q3_batch(rng, true_dir_src, n_samples=140, sep=2.6)
    src_ridge = UniversalEpistemicProbe.fit_ridge(
        x_src_train, y_src_train, layer_index=20, total_layers=28, lam=300.0
    )
    src_dm = UniversalEpistemicProbe.fit_diff_means(
        x_src_train, y_src_train, layer_index=20, total_layers=28
    )

    # 2. Unlabeled token-level anchors (2000 tokens) across source (1024-d) and target (2048-d)
    n_anchors = 2000
    src_anchors = rng.normal(0.0, 1.0, size=(n_anchors, d_src))
    tgt_anchors = (
        src_anchors @ q_map + rng.normal(0.0, 0.25, size=(n_anchors, d_tgt))
    ) * tgt_scale + tgt_offset

    # 3. Held-out 2048-d target Spine evaluation set (ZERO target labels seen during training/teleportation)
    x_tgt_latent, y_tgt_eval = _make_epistemic_q3_batch(rng, true_dir_src, n_samples=160, sep=2.6)
    x_tgt_eval = (
        x_tgt_latent @ q_map + rng.normal(0.0, 0.25, size=(160, d_tgt))
    ) * tgt_scale + tgt_offset

    for src_probe in (src_ridge, src_dm):
        teleported, cos_fidelity = src_probe.teleport_via_platos_key(
            src_anchors,
            tgt_anchors,
            target_layer_index=21,
            target_total_layers=28,
            lam=1000.0,
        )
        assert teleported.layer_index == 21
        assert teleported.total_layers == 28
        assert teleported.dim == d_tgt
        assert cos_fidelity > 0.70
        assert teleported.evaluate_auroc(x_tgt_eval, y_tgt_eval) >= 0.90


def test_universal_epistemic_probe_rust_json_roundtrip_and_blake3(tmp_path: Path) -> None:
    rng = np.random.default_rng(99)
    true_dir = rng.normal(size=(64,))
    true_dir /= np.linalg.norm(true_dir)
    x, y = _make_epistemic_q3_batch(rng, true_dir, n_samples=80, sep=2.2)

    probe = UniversalEpistemicProbe.fit_ridge(
        x, y, layer_index=20, total_layers=28, lam=300.0, threshold=0.5
    )

    out_path = tmp_path / "epistemic_vector.json"
    doc = probe.export_rust_json(out_path)
    assert out_path.is_file()
    assert set(doc.keys()) == {
        "schema",
        "layer_index",
        "total_layers",
        "mean",
        "std",
        "direction",
        "bias",
        "threshold",
        "blake3",
    }
    assert doc["schema"] == EPISTEMIC_VECTOR_SCHEMA
    assert doc["layer_index"] == 20
    assert doc["total_layers"] == 28
    assert len(doc["mean"]) == 64
    assert len(doc["std"]) == 64
    assert len(doc["direction"]) == 64
    assert str(doc["blake3"]).startswith("blake3:")

    verified = verify_epistemic_vector_json(out_path)
    assert verified == doc

    reloaded = UniversalEpistemicProbe.from_rust_json(out_path)
    assert reloaded.layer_index == probe.layer_index
    assert reloaded.total_layers == probe.total_layers
    assert reloaded.bias == pytest.approx(probe.bias)
    assert reloaded.threshold == pytest.approx(probe.threshold)
    np.testing.assert_allclose(reloaded.mean, probe.mean, atol=1e-12)
    np.testing.assert_allclose(reloaded.std, probe.std, atol=1e-12)
    np.testing.assert_allclose(reloaded.direction, probe.direction, atol=1e-12)
    np.testing.assert_allclose(reloaded.score(x), probe.score(x), atol=1e-12)

    # Tampering must be rejected by BLAKE3 verification
    tampered = dict(doc)
    tampered["threshold"] = 0.99
    with pytest.raises(ValueError, match="BLAKE3 mismatch"):
        verify_epistemic_vector_json(tampered)

    tampered_path = tmp_path / "tampered_epistemic_vector.json"
    tampered_path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ValueError, match="BLAKE3 mismatch"):
        UniversalEpistemicProbe.from_rust_json(tampered_path)

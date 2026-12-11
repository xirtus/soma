"""Tests for MLX Competence-Boundary Distiller & Metacognitive .lobe Trainer."""

from __future__ import annotations

import json
import tomllib
from pathlib import Path

import numpy as np
import pytest

from mlx_recover.competence_distill import (
    COMPETENCE_ROUTER_SCHEMA,
    METACOG_LOBE_KIND,
    METACOG_LOBE_SCHEMA,
    ORGAN_LABELS,
    CompetenceBoundaryMapper,
    CompetenceProbe,
    MetacogLobeDistiller,
    SymbolicOrganKind,
    SymbolicRouterHeadTrainer,
    format_symbolic_call,
    generate_default_probes,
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

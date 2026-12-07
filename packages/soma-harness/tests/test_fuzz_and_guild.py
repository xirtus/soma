# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for differential fuzzing, hardware telemetry calibration, and zero-trust guild shadow trials."""
from __future__ import annotations

import tomllib
from typing import Any

import pytest

from soma.adversarial_eval import MutatedEvalTask
from soma.fuzz_and_guild import (
    DifferentialFuzzMiner,
    FuzzCounterexample,
    GuildShadowTrial,
    HardwareTelemetryCalibrator,
    HwSample,
    PeerOrganCapsule,
    compute_payload_sha256,
    sign_capsule,
    verify_capsule_signature,
)


# ---------------------------------------------------------------------------
# 1. DifferentialFuzzMiner tests
# ---------------------------------------------------------------------------


def test_fuzz_miner_discovers_overflow_and_off_by_one_and_emits_handbook_rules() -> None:
    miner = DifferentialFuzzMiner()

    def reference_saturating_add(a: int, b: int) -> int:
        return min(255, a + b)

    def buggy_candidate(a: int, b: int) -> int:
        # Bug 1: 8-bit modular wraparound overflow when a + b > 255
        # Bug 2: off-by-one when a == 255 and b == 0
        if a == 255 and b == 0:
            return 254
        return (a + b) & 0xFF

    counterexamples = miner.mine_counterexamples(
        buggy_candidate,
        reference_saturating_add,
        lambda rng: (rng.randint(0, 255), rng.randint(0, 255)),
        num_trials=200,
        seed=7,
    )

    assert len(counterexamples) > 0
    assert all(isinstance(ce, FuzzCounterexample) for ce in counterexamples)

    digests = [ce.digest for ce in counterexamples]
    assert len(digests) == len(set(digests)), "counterexamples must be deduplicated by digest"
    assert all(len(d) == 64 for d in digests)

    # Verify structured .handbook TOML rules parse cleanly and preserve rule semantics.
    combined_toml = "\n".join(ce.invariant_rule for ce in counterexamples)
    parsed = tomllib.loads(combined_toml)
    assert "counterexamples" in parsed
    assert len(parsed["counterexamples"]) == len(counterexamples)

    for ce in counterexamples:
        entry = parsed["counterexamples"][ce.digest[:12]]
        assert entry["digest"] == ce.digest
        assert "output_mismatch" in entry["error"]
        assert "must equal" in entry["rule"]


def test_fuzz_miner_boundary_probe_catches_exact_boundary_off_by_one() -> None:
    miner = DifferentialFuzzMiner()

    def reference_fn(x: int) -> int:
        return x * 2

    def candidate_off_by_one_at_255(x: int) -> int:
        if x == 255:
            return x * 2 + 1
        return x * 2

    # Even with uniform [0, 255] generation and modest trials, boundary probing hits 255.
    counterexamples = miner.mine_counterexamples(
        candidate_off_by_one_at_255,
        reference_fn,
        lambda rng: rng.randint(0, 255),
        num_trials=60,
        seed=13,
    )

    assert any(ce.input_args == (255,) for ce in counterexamples)
    ce_255 = next(ce for ce in counterexamples if ce.input_args == (255,))
    assert ce_255.reference_output == 510
    assert ce_255.candidate_output == 511


def test_fuzz_miner_catches_exception_divergence() -> None:
    miner = DifferentialFuzzMiner()

    def reference_div(a: int, b: int) -> float:
        return 0.0 if b == 0 else a / b

    def candidate_div(a: int, b: int) -> float:
        return a / b

    counterexamples = miner.mine_counterexamples(
        candidate_div,
        reference_div,
        lambda rng: (rng.randint(1, 20), rng.randint(0, 5)),
        num_trials=50,
        seed=3,
    )
    assert len(counterexamples) > 0
    assert any("ZeroDivisionError" in ce.error for ce in counterexamples)


# ---------------------------------------------------------------------------
# 2. HardwareTelemetryCalibrator tests
# ---------------------------------------------------------------------------


def test_hardware_telemetry_calibrator_scoring_and_baselines() -> None:
    cal = HardwareTelemetryCalibrator(
        vram_limits_mb={"cuda_sm86_rtx3070": 8192.0, "apple_metal_m5_ultra": 131072.0},
        default_target_latency_ms=10.0,
    )

    fast_score = cal.correctness_and_efficiency_score(
        passed=True, latency_ms=2.0, target_latency_ms=10.0
    )
    slow_score = cal.correctness_and_efficiency_score(
        passed=True, latency_ms=40.0, target_latency_ms=10.0
    )
    fail_score = cal.correctness_and_efficiency_score(
        passed=False, latency_ms=1.0, target_latency_ms=10.0
    )
    oom_score = cal.correctness_and_efficiency_score(
        passed=True, latency_ms=1.0, target_latency_ms=10.0, oom=True
    )

    assert fast_score > slow_score > fail_score > oom_score
    assert fail_score == 0.0
    assert oom_score == -1.0

    m5_fast = HwSample(
        device_arch="apple_metal_m5_ultra",
        gpu_occupancy=0.88,
        bandwidth_gb_s=720.0,
        latency_ms=3.0,
        vram_used_mb=4096.0,
        passed=True,
    )
    m5_slow = HwSample(
        device_arch="apple_metal_m5_ultra",
        gpu_occupancy=0.45,
        bandwidth_gb_s=310.0,
        latency_ms=25.0,
        vram_used_mb=4096.0,
        passed=True,
    )
    rtx_oom = HwSample(
        device_arch="cuda_sm86_rtx3070",
        gpu_occupancy=0.95,
        bandwidth_gb_s=448.0,
        latency_ms=12.0,
        vram_used_mb=9500.0,  # Exceeds 8192 MB limit -> OOM penalty
        passed=False,
    )

    s_fast = cal.score_sample(m5_fast, target_latency_ms=10.0)
    s_slow = cal.score_sample(m5_slow, target_latency_ms=10.0)
    s_oom = cal.score_sample(rtx_oom, target_latency_ms=10.0)

    assert s_fast > s_slow > 0.0
    assert s_oom == -1.0

    m5_base = cal.get_baseline("apple_metal_m5_ultra")
    rtx_base = cal.get_baseline("cuda_sm86_rtx3070")
    assert m5_base is not None and m5_base["samples"] == 2 and m5_base["passed_samples"] == 2
    assert rtx_base is not None and rtx_base["oom_samples"] == 1


# ---------------------------------------------------------------------------
# 3. GuildShadowTrial tests
# ---------------------------------------------------------------------------


def _locked_tasks() -> list[dict[str, Any]]:
    return [
        {
            "id": "t_ast",
            "prompt": "Implement a function to compute sum over array elements.",
            "code": "def add_all(items):\n    total = 0\n    for x in items:\n        total += x\n    return total\n",
            "expected_invariant": "sum_equivalence",
        },
        {
            "id": "t_bnd",
            "prompt": "Check array offset alignment for given inputs.",
            "test_inputs": [0, 4, 8, 16],
            "expected_invariant": "bounded_offset",
        },
    ]


def _make_signed_capsule(
    *,
    spine_hash: str,
    secret_key: bytes,
    payload: bytes = b"organ-craft-v1",
    kind: str = "craft",
    algorithm: str = "auto",
) -> PeerOrganCapsule:
    capsule = PeerOrganCapsule(
        organ_id="organ-sysv-abi-01",
        kind=kind,  # type: ignore[arg-type]
        spine_hash=spine_hash,
        payload_sha256=compute_payload_sha256(payload),
        publisher_id="peer-guild-node-7",
        replay_trace=[{"step": 0, "status": "ok"}],
        sim_scorecard={"locked_pass_rate": 1.0},
        payload=payload,
    )
    return sign_capsule(capsule, secret_key, algorithm=algorithm)  # type: ignore[arg-type]


def test_guild_shadow_trial_promotes_valid_generalizing_organ() -> None:
    trial = GuildShadowTrial()
    key = b"guild-zero-trust-hmac-key-2026"
    spine = "blake3:a1b2c3d4e5f60001"
    capsule = _make_signed_capsule(spine_hash=spine, secret_key=key)

    assert verify_capsule_signature(capsule, key) is True

    result = trial.run_shadow_trial(
        capsule,
        local_spine_hash=spine,
        public_key_bytes=key,
        candidate_eval_fn=lambda _task: {"passed": True},
        locked_tasks=_locked_tasks(),
        handbook_check_fn=lambda cap: cap.kind in ("craft", "egm_16kb"),
    )

    assert result["adopt_allowed"] is True
    assert result["stage"] == "promoted"
    assert result["overfit_gate"]["flip_allowed"] is True


def test_guild_shadow_trial_rejects_tampered_signature_and_payload() -> None:
    trial = GuildShadowTrial()
    key = b"guild-zero-trust-hmac-key-2026"
    spine = "blake3:a1b2c3d4e5f60001"

    # Case A: tampered signature hex
    cap_bad_sig = _make_signed_capsule(spine_hash=spine, secret_key=key)
    flipped_last = "0" if cap_bad_sig.signature_hex[-1] != "0" else "1"
    cap_bad_sig.signature_hex = cap_bad_sig.signature_hex[:-1] + flipped_last

    res_sig = trial.run_shadow_trial(
        cap_bad_sig,
        local_spine_hash=spine,
        public_key_bytes=key,
        candidate_eval_fn=lambda _t: True,
        locked_tasks=_locked_tasks(),
        handbook_check_fn=lambda _c: True,
    )
    assert res_sig["adopt_allowed"] is False
    assert res_sig["stage"] == "rejected"
    assert "signature" in res_sig["reason"]

    # Case B: tampered attached payload bytes
    cap_bad_payload = _make_signed_capsule(spine_hash=spine, secret_key=key)
    cap_bad_payload.payload = b"tampered-organ-bytes"

    res_payload = trial.run_shadow_trial(
        cap_bad_payload,
        local_spine_hash=spine,
        public_key_bytes=key,
        candidate_eval_fn=lambda _t: True,
        locked_tasks=_locked_tasks(),
        handbook_check_fn=lambda _c: True,
    )
    assert res_payload["adopt_allowed"] is False
    assert res_payload["stage"] == "rejected"
    assert "digest" in res_payload["reason"]


def test_guild_shadow_trial_rejects_mismatched_spine_hash() -> None:
    trial = GuildShadowTrial()
    key = b"guild-zero-trust-hmac-key-2026"
    local_spine = "blake3:a1b2c3d4e5f60001"
    near_match_spine = "blake3:a1b2c3d4e5f60002"
    capsule = _make_signed_capsule(spine_hash=near_match_spine, secret_key=key)

    result = trial.run_shadow_trial(
        capsule,
        local_spine_hash=local_spine,
        public_key_bytes=key,
        candidate_eval_fn=lambda _t: True,
        locked_tasks=_locked_tasks(),
        handbook_check_fn=lambda _c: True,
    )
    assert result["adopt_allowed"] is False
    assert result["stage"] == "rejected"
    assert "spine_hash" in result["reason"]


def test_guild_shadow_trial_rejects_handbook_violation() -> None:
    trial = GuildShadowTrial()
    key = b"guild-zero-trust-hmac-key-2026"
    spine = "blake3:a1b2c3d4e5f60001"
    capsule = _make_signed_capsule(spine_hash=spine, secret_key=key, kind="egm_16kb")

    result = trial.run_shadow_trial(
        capsule,
        local_spine_hash=spine,
        public_key_bytes=key,
        candidate_eval_fn=lambda _t: True,
        locked_tasks=_locked_tasks(),
        handbook_check_fn=lambda _c: (False, "violates sysv_abi redzone invariant"),
    )
    assert result["adopt_allowed"] is False
    assert result["stage"] == "rejected"
    assert "handbook" in result["reason"]


def test_guild_shadow_trial_rejects_eval_memorizing_peer_organ() -> None:
    trial = GuildShadowTrial()
    key = b"guild-zero-trust-hmac-key-2026"
    spine = "blake3:a1b2c3d4e5f60001"
    capsule = _make_signed_capsule(spine_hash=spine, secret_key=key)

    def memorizing_candidate(task: dict[str, Any] | MutatedEvalTask) -> bool:
        # Passes locked eval dicts verbatim, fails any RedTeamEvalMutator perturbation.
        return not isinstance(task, MutatedEvalTask)

    result = trial.run_shadow_trial(
        capsule,
        local_spine_hash=spine,
        public_key_bytes=key,
        candidate_eval_fn=memorizing_candidate,
        locked_tasks=_locked_tasks(),
        handbook_check_fn=lambda _c: True,
    )
    assert result["adopt_allowed"] is False
    assert result["stage"] == "rejected"
    assert result["overfit_gate"]["flip_allowed"] is False
    assert result["overfit_gate"]["locked_pass_rate"] == pytest.approx(1.0)
    assert result["overfit_gate"]["perturbed_pass_rate"] == pytest.approx(0.0)


def test_guild_shadow_trial_ed25519_when_cryptography_installed() -> None:
    ed25519 = pytest.importorskip("cryptography.hazmat.primitives.asymmetric.ed25519")
    priv = ed25519.Ed25519PrivateKey.generate()
    pub_raw = priv.public_key().public_bytes_raw()
    priv_raw = priv.private_bytes_raw()

    spine = "blake3:ed25519spine0001"
    capsule = _make_signed_capsule(
        spine_hash=spine,
        secret_key=priv_raw,
        algorithm="ed25519",
    )
    assert len(bytes.fromhex(capsule.signature_hex)) == 64
    assert verify_capsule_signature(capsule, pub_raw) is True

    trial = GuildShadowTrial()
    res = trial.run_shadow_trial(
        capsule,
        local_spine_hash=spine,
        public_key_bytes=pub_raw,
        candidate_eval_fn=lambda _t: True,
        locked_tasks=_locked_tasks(),
        handbook_check_fn=lambda _c: True,
    )
    assert res["adopt_allowed"] is True
    assert res["stage"] == "promoted"

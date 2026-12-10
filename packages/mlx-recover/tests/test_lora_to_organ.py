"""Tests for Megawave XV-1 post-LoRA capsule transpiler (`mlx_recover.lora_to_organ`)."""

from __future__ import annotations

import hashlib
import json
import tomllib
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

from mlx_recover.lora_to_organ import (
    CAPSULE_SCHEMA,
    EGM_VSA_BYTES,
    EGM_VSA_DIM,
    compile_fast_weight_snapshot,
    extract_facts_and_rules,
    extract_steering_vectors,
    query_vsa_object,
    recall_from_fast_weight_snapshot,
    transmute_lora_to_capsule,
)


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 1e-12:
        return 0.0
    return float(np.dot(a.astype(np.float64), b.astype(np.float64)) / denom)


def test_extract_facts_and_rules_mines_abi_registers_and_packs_16kb_egm(tmp_path: Path) -> None:
    examples = [
        "CR3 = 0x1000\n"
        "offsetof(Task, pid) == 16\n"
        "sizeof(Task) == 64\n"
        "invariant: CR3 & 0xFFF == 0",
        {
            "text": "(Kernel, owns, PageTable)\nPageTable maps_to PhysicalFrame",
            "code": "let bar0: u64 = 0xFE000000;",
        },
        # Duplicate fact should be deduplicated cleanly.
        "CR3 == 0x1000",
    ]

    res = extract_facts_and_rules(examples, out_dir=tmp_path)

    assert res.egm_path is not None and res.egm_path.exists()
    assert res.handbook_path is not None and res.handbook_path.exists()
    assert res.egm_bytes == EGM_VSA_BYTES == 16384

    # Verify exact 16 KB float32 tensor in egm_16kb.safetensors.
    tensors = load_file(str(res.egm_path))
    assert "egm.vsa_superposition" in tensors
    vsa = tensors["egm.vsa_superposition"]
    assert vsa.shape == (EGM_VSA_DIM,)
    assert vsa.dtype == np.float32
    assert vsa.nbytes == 16384
    assert np.isclose(np.linalg.norm(vsa), 1.0, atol=1e-4)

    # Verify mined triples and VSA holographic recall above distractor noise.
    triple_tuples = {t.as_tuple() for t in res.triples}
    assert ("CR3", "equals", "0x1000") in triple_tuples
    assert ("Task.pid", "offsetof", "16") in triple_tuples
    assert ("Task", "sizeof", "64") in triple_tuples
    assert ("Kernel", "owns", "PageTable") in triple_tuples
    assert ("PageTable", "maps_to", "PhysicalFrame") in triple_tuples
    assert ("bar0", "equals", "0xFE000000") in triple_tuples

    hit_cr3 = query_vsa_object(vsa, "CR3", "equals", "0x1000")
    miss_cr3 = query_vsa_object(vsa, "CR3", "equals", "0xDEAD")
    assert hit_cr3 > 0.20
    assert hit_cr3 > miss_cr3 + 0.15

    hit_abi = query_vsa_object(vsa, "Task.pid", "offsetof", "16")
    miss_abi = query_vsa_object(vsa, "Task.pid", "offsetof", "999")
    assert hit_abi > 0.20
    assert hit_abi > miss_abi + 0.15

    # Verify valid TOML .handbook FSM rules.
    hb_doc = tomllib.loads(res.handbook_path.read_text(encoding="utf-8"))
    assert hb_doc["handbook"]["schema"] == "soma.handbook_fsm/0.1"
    assert hb_doc["handbook"]["vsa_bytes"] == 16384
    assert hb_doc["fsm"]["deterministic"] is True
    assert "S_VERIFIED" in hb_doc["fsm"]["states"]
    assert "S_REJECTED" in hb_doc["fsm"]["states"]

    rule_symbols = {(r["kind"], r["symbol"], r["expected"]) for r in hb_doc["rules"]}
    assert ("register_assign", "CR3", "0x1000") in rule_symbols
    assert ("abi_offset", "offsetof(Task, pid)", "16") in rule_symbols
    assert ("abi_size", "sizeof(Task)", "64") in rule_symbols
    assert ("bit_invariant", "CR3 & 0xFFF", "0") in rule_symbols

    # Verify determinism and elementwise binding mode.
    res_repeat = extract_facts_and_rules(examples)
    assert np.array_equal(res.vsa_vector, res_repeat.vsa_vector)

    res_elem = extract_facts_and_rules(examples, binding_mode="elementwise")
    assert res_elem.vsa_vector.nbytes == 16384
    assert query_vsa_object(
        res_elem.vsa_vector, "CR3", "equals", "0x1000", binding_mode="elementwise"
    ) > 0.20


def test_extract_steering_vectors_recovers_low_rank_shift_under_32kb(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    n_samples = 64
    d_model = 1024
    true_rank = 4

    h_mid_base = rng.normal(0.0, 1.0, size=(n_samples, d_model)).astype(np.float32)

    # Construct an orthonormal rank-4 behavioral LoRA shift + tiny residual noise.
    raw_basis = rng.normal(0.0, 1.0, size=(true_rank, d_model))
    q_basis, _ = np.linalg.qr(raw_basis.T)
    true_dirs = q_basis.T  # (4, 1024)
    coeffs = rng.normal(0.0, 4.0, size=(n_samples, true_rank)) * np.array([4.0, 3.0, 2.0, 1.5])
    noise = rng.normal(0.0, 0.02, size=(n_samples, d_model))
    delta_h = (coeffs @ true_dirs + noise).astype(np.float32)
    h_mid_lora = h_mid_base + delta_h

    res = extract_steering_vectors(
        h_mid_base,
        h_mid_lora,
        k=8,
        variance_threshold=0.99,
        out_dir=tmp_path,
    )

    assert res.steering_path is not None and res.steering_path.exists()
    assert res.file_bytes is not None
    assert res.file_bytes <= 32 * 1024
    assert res.rank == true_rank
    assert res.cumulative_variance_ratio > 0.95

    loaded = load_file(str(res.steering_path))
    assert set(loaded.keys()) == {"steering.basis", "steering.weights"}
    basis = loaded["steering.basis"]
    weights = loaded["steering.weights"]
    assert basis.dtype == np.float32
    assert weights.dtype == np.float32
    assert basis.shape == (res.rank, d_model)
    assert weights.shape == (res.rank,)

    # Verify projected reconstruction captures > 95% of behavioral delta energy.
    delta_f64 = (h_mid_lora - h_mid_base).astype(np.float64)
    basis_f64 = basis.astype(np.float64)
    reconstructed = (delta_f64 @ basis_f64.T) @ basis_f64
    recovered_energy_ratio = float(
        np.sum(reconstructed ** 2) / np.sum(delta_f64 ** 2)
    )
    assert recovered_energy_ratio > 0.95

    # Explicit fixed-k without threshold returns exact min(k, N, d) directions.
    res_fixed = extract_steering_vectors(h_mid_base, h_mid_lora, k=8)
    assert res_fixed.basis.shape == (8, d_model)
    assert res_fixed.cumulative_variance_ratio > 0.95


def test_compile_fast_weight_snapshot_recalls_verified_associations(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    d_state = 128
    num_pairs = 16

    # Generate mutually orthogonal keys + distinct value vectors to model separated representations.
    q_keys, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(d_state, d_state)))
    keys = q_keys[:, :num_pairs].T.astype(np.float32)
    values = rng.normal(0.0, 1.0, size=(num_pairs, d_state)).astype(np.float32)

    res = compile_fast_weight_snapshot(
        keys,
        values,
        out_dir=tmp_path,
        beta=0.01,
        eta=1.0,
    )

    assert res.snapshot_path is not None and res.snapshot_path.exists()
    loaded = load_file(str(res.snapshot_path))
    assert set(loaded.keys()) == {"snapshot.state_matrix"}
    s_skill = loaded["snapshot.state_matrix"]
    assert s_skill.shape == (d_state, d_state)
    assert s_skill.dtype == np.float32

    recalled = recall_from_fast_weight_snapshot(s_skill, keys)
    cosines = [_cosine(recalled[i], values[i]) for i in range(num_pairs)]
    assert min(cosines) > 0.90
    assert float(np.mean(cosines)) > 0.99

    # Also verify non-orthogonal random unit keys in d=128 with list-of-pairs input.
    rand_keys = rng.normal(0.0, 1.0, size=(8, d_state)).astype(np.float32)
    rand_vals = rng.normal(0.0, 1.0, size=(8, d_state)).astype(np.float32)
    pairs = list(zip(rand_keys, rand_vals))
    res_rand = compile_fast_weight_snapshot(pairs, beta=0.01, eta=1.0)
    recalled_rand = recall_from_fast_weight_snapshot(res_rand.state_matrix, rand_keys)
    rand_cosines = [_cosine(recalled_rand[i], rand_vals[i]) for i in range(8)]
    assert float(np.mean(rand_cosines)) > 0.90


def test_transmute_lora_to_capsule_emits_all_artifacts_and_high_compression(
    tmp_path: Path,
) -> None:
    rng = np.random.default_rng(7)
    examples = [
        "CR3 = 0x1000\n"
        "offsetof(Task, pid) == 16\n"
        "alignof(PageTable) == 4096\n"
        "invariant: CR3 & 0xFFF == 0",
        "(Task, owns, FileTable)\nFileTable requires SpinLock",
    ]

    # Low-rank steering shift (d = 1024, rank = 4).
    h_base = rng.normal(0.0, 1.0, size=(32, 1024)).astype(np.float32)
    dirs = np.linalg.qr(rng.normal(0.0, 1.0, size=(1024, 4)))[0].T
    shift = (rng.normal(0.0, 3.0, size=(32, 4)) @ dirs).astype(np.float32)
    h_lora = h_base + shift

    # Fast-weight skill state (d_state = 64).
    q_keys, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(64, 64)))
    fw_keys = q_keys[:, :8].T.astype(np.float32)
    fw_vals = rng.normal(0.0, 1.0, size=(8, 64)).astype(np.float32)

    lora_50mb_bytes = 50 * 1024 * 1024
    capsule_dir = tmp_path / "kernel-abi.capsule"

    report = transmute_lora_to_capsule(
        capsule_dir,
        verified_examples=examples,
        h_mid_base=h_base,
        h_mid_lora=h_lora,
        fast_weight_pairs=(fw_keys, fw_vals),
        capsule_name="kernel-abi",
        lora_size_bytes=lora_50mb_bytes,
        steering_k=8,
        steering_variance_threshold=0.99,
    )

    assert report.schema == CAPSULE_SCHEMA == "soma.capsule/0.1"
    assert report.egm_16kb_bytes == 16384
    assert report.steering_bytes <= 32 * 1024
    assert report.compression_ratio_vs_lora > 100.0
    assert report.steering_explained_variance_ratio > 0.95

    expected_files = [
        report.egm_16kb_path,
        report.handbook_fsm_path,
        report.steering_vectors_path,
        report.fast_weight_snapshot_path,
        report.capsule_json_path,
    ]
    for path in expected_files:
        assert path.exists(), f"Missing capsule artifact: {path}"

    manifest = json.loads(report.capsule_json_path.read_text(encoding="utf-8"))
    assert manifest["schema"] == "soma.capsule/0.1"
    assert manifest["spine_agnostic"] is True
    assert manifest["egm_16kb_bytes"] == 16384
    assert manifest["lora_size_bytes"] == lora_50mb_bytes
    assert manifest["compression_ratio_vs_lora"] > 100.0
    assert set(manifest["artifacts"].keys()) == {
        "egm_16kb",
        "handbook_fsm",
        "steering_vectors",
        "fast_weight_snapshot",
    }

    # Verify SHA-256 and BLAKE2b digests match the actual files on disk.
    for key, entry in manifest["artifacts"].items():
        artifact_path = capsule_dir / entry["path"]
        raw = artifact_path.read_bytes()
        assert entry["bytes"] == len(raw)
        assert entry["sha256"] == hashlib.sha256(raw).hexdigest()
        assert entry["blake2b"] == hashlib.blake2b(raw, digest_size=32).hexdigest()
        assert report.digests[key]["sha256"] == entry["sha256"]
        assert report.digests[key]["blake2b"] == entry["blake2b"]

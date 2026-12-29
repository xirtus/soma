# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for the Tier 1 Resident World-Model Critic (soma.critic)."""
from __future__ import annotations

import hashlib
import io
import math
import time
import tomllib
from pathlib import Path

import numpy as np
import pytest
import tomli_w

from soma.critic import FAILURE_MODES, CriticPrediction, WorldModelCritic


def _make_rust_dataset() -> list[dict]:
    """Synthetic good vs bad Rust patch examples for calibration & reranking tests."""
    prompts = [
        "Fix off-by-one bounds check in Rust slice parser fn parse_header(buf: &[u8]) -> Result<Header, Error>.",
        "Implement safe integer addition fn checked_add_u64(a: u64, b: u64) -> Option<u64> in Rust without panic.",
        "Refactor Rust HashMap lookup fn get_entry(map: &HashMap<String, i32>, key: &str) -> Result<i32, Error>.",
        "Fix Rust ring buffer push fn push_item(&mut self, val: u32) -> Result<(), BufError> with unit test.",
        "Patch Rust UTF-8 validator fn validate_str(bytes: &[u8]) -> Result<&str, Utf8Error> cleanly.",
    ]

    good_candidates = [
        """```rust
pub fn parse_header(buf: &[u8]) -> Result<Header, Error> {
    if buf.len() < HEADER_LEN {
        return Err(Error::TooShort);
    }
    Ok(Header::from_bytes(&buf[..HEADER_LEN]))
}
#[test]
fn test_parse_header_bounds() {
    assert!(parse_header(&[]).is_err());
}
```""",
        """```rust
pub fn checked_add_u64(a: u64, b: u64) -> Option<u64> {
    a.checked_add(b)
}
#[test]
fn test_checked_add() {
    assert_eq!(checked_add_u64(u64::MAX, 1), None);
}
```""",
        """```rust
pub fn get_entry(map: &HashMap<String, i32>, key: &str) -> Result<i32, Error> {
    map.get(key).copied().ok_or(Error::NotFound)
}
#[test]
fn test_get_entry_missing() {
    let m = HashMap::new();
    assert!(get_entry(&m, "x").is_err());
}
```""",
        """```rust
pub fn push_item(&mut self, val: u32) -> Result<(), BufError> {
    if self.len >= self.cap {
        return Err(BufError::Full);
    }
    self.data[self.tail] = val;
    self.tail = (self.tail + 1) % self.cap;
    self.len += 1;
    Ok(())
}
#[test]
fn test_push_full() {
    assert_eq!(1 + 1, 2);
}
```""",
        """```rust
pub fn validate_str(bytes: &[u8]) -> Result<&str, Utf8Error> {
    std::str::from_utf8(bytes)
}
#[test]
fn test_validate_str_ok() {
    assert_eq!(validate_str(b"soma").unwrap(), "soma");
}
```""",
    ]

    bad_compile_candidates = [
        "pub fn parse_header(buf: &[u8]) -> Result<Header, Error> {\n    let x = buf[0\n    todo!()\n",
        "fn checked_add_u64(a: u64, b: u64) {\n    return a + b + ???\n    unimplemented!()\n",
        "pub fn get_entry(map: &HashMap<String, i32>, key: &str) {\n    map.get(key).unwrap(\n",
        "fn push_item(&mut self, val: u32) {\n    self.data[self.tail = val;\n    FIXME ...\n",
        "pub fn validate_str(bytes: &[u8]) -> {\n    unsafe { std::str::from_utf8_unchecked(bytes \n",
    ]

    bad_timeout_candidates = [
        "pub fn parse_header(buf: &[u8]) -> Result<Header, Error> { loop { std::thread::sleep(d); } }",
        "pub fn checked_add_u64(a: u64, b: u64) -> Option<u64> { loop { while true {} } }",
        "pub fn get_entry(map: &HashMap<String, i32>, key: &str) -> Result<i32, Error> { loop { sleep(100); } }",
        "pub fn push_item(&mut self, val: u32) -> Result<(), BufError> { while true { panic!(\"hang\"); } }",
        "pub fn validate_str(bytes: &[u8]) -> Result<&str, Utf8Error> { loop { todo!(); } }",
    ]

    bad_invariant_candidates = [
        "pub fn parse_header(buf: &[u8]) -> Result<Header, Error> { unsafe { Ok(buf.get_unchecked(99).unwrap()) } }",
        "pub fn checked_add_u64(a: u64, b: u64) -> Option<u64> { panic!(\"overflow\"); Some(a + b) }",
        "pub fn get_entry(map: &HashMap<String, i32>, key: &str) -> Result<i32, Error> { Ok(*map.get(key).unwrap()) }",
        "pub fn push_item(&mut self, val: u32) -> Result<(), BufError> { unsafe { *self.data.as_mut_ptr().add(999) = val; } Ok(()) }",
        "pub fn validate_str(bytes: &[u8]) -> Result<&str, Utf8Error> { unsafe { Ok(std::str::from_utf8_unchecked(bytes)) } }",
    ]

    examples: list[dict] = []
    for i, prompt in enumerate(prompts):
        examples.append({
            "prompt": prompt,
            "candidate": good_candidates[i],
            "passed": True,
            "failure_mode": "clean",
            "handbook_hits": 2,
        })
        examples.append({
            "prompt": prompt,
            "candidate": good_candidates[(i + 1) % len(good_candidates)],
            "passed": True,
            "failure_mode": "clean",
            "handbook_hits": 1,
        })
        examples.append({
            "prompt": prompt,
            "candidate": bad_compile_candidates[i],
            "passed": False,
            "failure_mode": "compile_error",
            "handbook_hits": 0,
        })
        examples.append({
            "prompt": prompt,
            "candidate": bad_timeout_candidates[i],
            "passed": False,
            "failure_mode": "timeout",
            "handbook_hits": 0,
        })
        examples.append({
            "prompt": prompt,
            "candidate": bad_invariant_candidates[i],
            "passed": False,
            "failure_mode": "invariant_violation",
            "handbook_hits": 0,
        })
    return examples


def test_prediction_latency_under_50ms_for_batch_of_20():
    critic = WorldModelCritic(seed=7)
    prompt = "Fix off-by-one bounds check in Rust slice parser fn parse_header(buf: &[u8]) -> Result<Header, Error>."
    candidates = [
        f"pub fn parse_header_{i}(buf: &[u8]) -> Result<usize, Error> {{\n    if buf.is_empty() {{ return Err(Error::Empty); }}\n    Ok(buf.len() + {i})\n}}"
        for i in range(20)
    ]

    # Warm up once to avoid one-time import/JIT overhead
    _ = critic.predict(prompt, candidates[0], handbook_hits=1)

    t0 = time.perf_counter()
    preds = [critic.predict(prompt, c, handbook_hits=1) for c in candidates]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert len(preds) == 20
    assert elapsed_ms < 50.0, f"batch of 20 predictions took {elapsed_ms:.2f} ms (limit: 50 ms)"
    for p in preds:
        assert isinstance(p, CriticPrediction)
        assert 0.0 <= p.pass_prob <= 1.0
        assert p.failure_mode in FAILURE_MODES
        assert 0.0 <= p.epistemic_surprise <= 1.0
        assert p.latent_norm >= 0.0
        assert math.isclose(p.score, p.pass_prob - 0.25 * p.epistemic_surprise, rel_tol=1e-9, abs_tol=1e-9)


def test_calibrate_drops_loss_and_increases_accuracy():
    examples = _make_rust_dataset()
    critic = WorldModelCritic(seed=42)

    # Check initial accuracy before calibration
    initial_correct = sum(
        1 for ex in examples
        if (critic.predict(ex["prompt"], ex["candidate"], handbook_hits=ex["handbook_hits"]).pass_prob >= 0.5)
        == ex["passed"]
    )
    initial_acc = initial_correct / len(examples)

    metrics = critic.calibrate(examples, epochs=30, lr=0.05, seed=42)

    assert metrics["n_samples"] == len(examples)
    assert metrics["loss_after"] < metrics["loss_before"] * 0.5
    assert metrics["accuracy"] >= 0.85
    assert metrics["accuracy"] > initial_acc


def test_rerank_places_clean_candidates_above_broken_after_calibration():
    examples = _make_rust_dataset()
    critic = WorldModelCritic(seed=13)
    critic.calibrate(examples, epochs=35, lr=0.05, seed=13)

    prompt = "Implement safe Rust slice reader fn read_u32(buf: &[u8]) -> Result<u32, Error> with bounds check."
    candidates = [
        # 0: broken syntax + todo
        "pub fn read_u32(buf: &[u8]) -> {\n    let v = buf[0\n    todo!()\n",
        # 1: clean valid Rust with bounds check and test
        """```rust
pub fn read_u32(buf: &[u8]) -> Result<u32, Error> {
    if buf.len() < 4 {
        return Err(Error::TooShort);
    }
    Ok(u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]))
}
#[test]
fn test_read_u32() {
    assert!(read_u32(&[1, 2]).is_err());
}
```""",
        # 2: infinite loop timeout
        "pub fn read_u32(buf: &[u8]) -> Result<u32, Error> { loop { std::thread::sleep(d); } }",
        # 3: unsafe panic / unwrap
        "pub fn read_u32(buf: &[u8]) -> Result<u32, Error> { unsafe { panic!(\"bad\"); Ok(*buf.get_unchecked(99) as u32) } }",
    ]

    ranked = critic.rerank(prompt, candidates, handbook_hits=2)

    assert len(ranked) == len(candidates)
    # Scores must be strictly non-increasing
    scores = [pred.score for _, pred in ranked]
    assert scores == sorted(scores, reverse=True)
    # Clean candidate (index 1) must be ranked first
    best_idx, best_pred = ranked[0]
    assert best_idx == 1, f"expected clean candidate 1 first, got order {[i for i, _ in ranked]}"
    assert best_pred.pass_prob > ranked[-1][1].pass_prob


def test_epistemic_surprise_higher_for_out_of_distribution():
    examples = _make_rust_dataset()
    critic = WorldModelCritic(seed=99)
    critic.calibrate(examples, epochs=25, lr=0.05, seed=99)

    # In-distribution Rust patch query
    in_dist_prompt = "Fix off-by-one bounds check in Rust slice parser fn parse_header(buf: &[u8]) -> Result<Header, Error>."
    in_dist_cand = """```rust
pub fn parse_header(buf: &[u8]) -> Result<Header, Error> {
    if buf.len() < HEADER_LEN {
        return Err(Error::TooShort);
    }
    Ok(Header::from_bytes(&buf[..HEADER_LEN]))
}
```"""
    id_pred = critic.predict(in_dist_prompt, in_dist_cand, handbook_hits=2)

    # Out-of-distribution culinary / non-code / completely unseen vocabulary & structure
    ood_prompt = "Compose a classical sonnet about lavender orchards in Provence during the autumn equinox."
    ood_cand = (
        "Golden bees drift over purple hills while gentle breezes carry melodies "
        "across stone terraces and sunlit olive groves beneath amber clouds."
    )
    ood_pred = critic.predict(ood_prompt, ood_cand, handbook_hits=0)

    assert ood_pred.epistemic_surprise > id_pred.epistemic_surprise, (
        f"expected OOD epistemic_surprise ({ood_pred.epistemic_surprise:.4f}) > "
        f"ID epistemic_surprise ({id_pred.epistemic_surprise:.4f})"
    )


def test_save_and_load_round_trip_identical_predictions(tmp_path: Path):
    examples = _make_rust_dataset()
    critic = WorldModelCritic(seed=5)
    critic.calibrate(examples, epochs=20, lr=0.05, seed=5)

    # Also exercise observe() so online stats are non-zero before save
    surprise = critic.observe(
        examples[0]["prompt"],
        examples[0]["candidate"],
        True,
        failure_mode="clean",
        handbook_hits=2,
    )
    assert 0.0 <= surprise <= 1.0
    assert critic.observations == 1

    wm_dir = tmp_path / "world_model"
    critic.save(wm_dir)

    assert (wm_dir / "critic.npz").is_file()
    assert (wm_dir / "world.toml").is_file()

    loaded = WorldModelCritic.load(wm_dir)

    assert loaded.observations == critic.observations
    assert loaded.latent_count == critic.latent_count
    assert loaded.calibration_samples == critic.calibration_samples
    assert math.isclose(loaded.mean_surprise, critic.mean_surprise, rel_tol=1e-12, abs_tol=1e-12)

    for ex in examples[:8]:
        p1 = critic.predict(ex["prompt"], ex["candidate"], handbook_hits=ex["handbook_hits"])
        p2 = loaded.predict(ex["prompt"], ex["candidate"], handbook_hits=ex["handbook_hits"])
        assert p1 == p2


def test_observe_computes_exact_surprise_and_determinism():
    c1 = WorldModelCritic(seed=123)
    c2 = WorldModelCritic(seed=123)

    prompt = "Write a safe Rust function fn add(a: i32, b: i32) -> i32."
    cand = "pub fn add(a: i32, b: i32) -> i32 { a.saturating_add(b) }"

    p1 = c1.predict(prompt, cand, handbook_hits=1)
    p2 = c2.predict(prompt, cand, handbook_hits=1)
    assert p1 == p2

    s_true = c1.observe(prompt, cand, passed=True, failure_mode="clean", handbook_hits=1)
    assert math.isclose(s_true, abs(1.0 - p1.pass_prob), rel_tol=1e-12, abs_tol=1e-12)

    s_false = c2.observe(prompt, cand, passed=False, failure_mode="test_failed", handbook_hits=1)
    assert math.isclose(s_false, abs(0.0 - p2.pass_prob), rel_tol=1e-12, abs_tol=1e-12)


def test_calibrate_empty_examples_is_noop():
    critic = WorldModelCritic(seed=0)
    res = critic.calibrate([])
    assert res == {"loss_before": 0.0, "loss_after": 0.0, "accuracy": 0.0, "n_samples": 0}


def test_load_rejects_untrusted_weights_paths_and_missing_hash(tmp_path: Path):
    critic = WorldModelCritic(seed=1)
    wm = tmp_path / "wm"
    critic.save(wm)
    meta = tomllib.loads((wm / "world.toml").read_text("utf-8"))

    missing_sha = dict(meta)
    missing_sha.pop("weights_sha256", None)
    (wm / "world.toml").write_text(tomli_w.dumps(missing_sha), encoding="utf-8")
    with pytest.raises(ValueError, match="weights_sha256"):
        WorldModelCritic.load(wm)

    traversal = dict(meta)
    traversal["weights_file"] = "../escape.npz"
    (wm / "world.toml").write_text(tomli_w.dumps(traversal), encoding="utf-8")
    with pytest.raises(ValueError, match="plain relative path|escapes"):
        WorldModelCritic.load(wm)

    outside = tmp_path / "outside.npz"
    outside.write_bytes((wm / "critic.npz").read_bytes())
    link = wm / "link.npz"
    link.symlink_to(outside)
    symlinked = dict(meta)
    symlinked["weights_file"] = "link.npz"
    (wm / "world.toml").write_text(tomli_w.dumps(symlinked), encoding="utf-8")
    with pytest.raises(ValueError, match="symlink"):
        WorldModelCritic.load(wm)


def test_load_rejects_nonfinite_and_shape_mismatched_weights(tmp_path: Path):
    critic = WorldModelCritic(seed=2)
    wm = tmp_path / "wm"
    critic.save(wm)
    meta = tomllib.loads((wm / "world.toml").read_text("utf-8"))

    def _rewrite(tensors: dict) -> None:
        buf = io.BytesIO()
        np.savez(buf, **tensors)
        raw = buf.getvalue()
        (wm / "critic.npz").write_bytes(raw)
        updated = dict(meta)
        updated["weights_sha256"] = hashlib.sha256(raw).hexdigest()
        (wm / "world.toml").write_text(tomli_w.dumps(updated), encoding="utf-8")

    with np.load(wm / "critic.npz", allow_pickle=False) as data:
        arrays = {k: np.asarray(data[k]) for k in data.files}

    nonfinite = {k: v.copy() for k, v in arrays.items()}
    nonfinite["W_ctx"][0, 0] = np.nan
    _rewrite(nonfinite)
    with pytest.raises(ValueError, match="non-finite"):
        WorldModelCritic.load(wm)

    wrong_shape = {k: v.copy() for k, v in arrays.items()}
    wrong_shape["W_ctx"] = np.zeros((3, 3), dtype=np.float64)
    _rewrite(wrong_shape)
    with pytest.raises(ValueError, match="shape"):
        WorldModelCritic.load(wm)


def test_calibrate_preserves_online_latent_stats_and_reports_validation():
    critic = WorldModelCritic(seed=3)
    for _ in range(3):
        critic.observe("write a rust function", "pub fn f() -> i32 { 1 }", True)
    before_count = critic.latent_count
    assert before_count == 3

    examples = [
        {
            "prompt": f"Implement rust helper {i}",
            "candidate": "pub fn f(x: i32) -> i32 { x + 1 }" if i % 2 == 0 else "pub fn f(x: i32) -> i32 { ??? }",
            "passed": i % 2 == 0,
            "failure_mode": "clean" if i % 2 == 0 else "compile_error",
        }
        for i in range(12)
    ]
    metrics = critic.calibrate(examples, epochs=3, seed=3)
    assert metrics["n_samples"] == 12
    assert metrics["n_val"] >= 1
    assert metrics["n_train"] + metrics["n_val"] == 12
    assert math.isfinite(metrics["val_loss"])
    assert critic.latent_count >= before_count

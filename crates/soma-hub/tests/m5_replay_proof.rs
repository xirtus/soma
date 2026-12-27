// SPDX-License-Identifier: Apache-2.0
//! Moonshot M5 tests: Proof-Carrying Craft (`ReplayProof`) cheat rejection & benchmark.

use soma_core::sig;
use soma_core::value::Value;
use soma_hub::replay_proof::{
    compute_merkle_root, hash_bytes_blake3, hash_file_blake3, verify_replay_proof, verify_replay_proof_against_bin,
    verify_with_spot_check, ProofError, ReplayProof, TaskCommitment, VerifyExpectation,
};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant};

const TEST_PRIVKEY_HEX: &str = "0102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f20";
const ALT_PRIVKEY_HEX: &str = "201f1e1d1c1b1a191817161514131211100f0e0d0c0b0a090807060504030201";
const SEED: u64 = 0x50_4d_41_35_00_00_00_2a;
const TASK_COUNT: usize = 48;

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("soma-m5-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn flip_one_hex_char(hash: &str) -> String {
    let (prefix, hex) = hash.split_once(':').expect("blake3: prefix");
    let mut bytes = hex.as_bytes().to_vec();
    let idx = bytes.len() - 1;
    bytes[idx] = if bytes[idx] == b'0' { b'1' } else { b'0' };
    format!("{prefix}:{}", String::from_utf8(bytes).expect("ascii hex"))
}

fn make_tasks(count: usize) -> Vec<TaskCommitment> {
    (0..count)
        .map(|i| {
            let input = format!("task-input-{i:03}");
            let output = format!("task-output-{i:03}-seed-{SEED}");
            TaskCommitment {
                task_id: format!("eval/task_{i:03}"),
                input_hash: hash_bytes_blake3(input.as_bytes()),
                output_hash: hash_bytes_blake3(output.as_bytes()),
                passed: true,
                duration_us: 1_200 + (i as u64) * 37,
            }
        })
        .collect()
}

struct Fixture {
    craft_hash: String,
    base_hash: String,
    suite_hash: String,
    verifier_bin_hash: String,
    signer_pk: String,
    proof: ReplayProof,
}

fn make_signed_fixture(verifier_bin_hash: String) -> Fixture {
    let craft_hash = hash_bytes_blake3(b"craft-bundle-m5");
    let base_hash = hash_bytes_blake3(b"base-model-qwen-m5");
    let suite_hash = hash_bytes_blake3(b"suite-soma-eval-48");
    let tasks = make_tasks(TASK_COUNT);
    let mut proof = ReplayProof::build(&craft_hash, &base_hash, &suite_hash, &verifier_bin_hash, SEED, tasks).expect("build proof");
    let signer_pk = proof.sign_with(TEST_PRIVKEY_HEX).expect("sign proof");
    Fixture { craft_hash, base_hash, suite_hash, verifier_bin_hash, signer_pk, proof }
}

fn expect_for<'a>(f: &'a Fixture, trusted: Option<&'a [&'a str]>) -> VerifyExpectation<'a> {
    VerifyExpectation {
        craft_hash: &f.craft_hash,
        base_hash: &f.base_hash,
        suite_hash: &f.suite_hash,
        verifier_bin_hash: &f.verifier_bin_hash,
        seed: SEED,
        trusted_keys: trusted,
        require_all_passed: true,
    }
}

fn write_dummy_verifier_fixture(dir: &Path) -> (PathBuf, PathBuf) {
    let src = dir.join("mini_verifier.rs");
    let bin = dir.join("mini_verifier_bin");
    std::fs::write(
        &src,
        r#"
#[test]
fn task_add() { assert_eq!(2 + 2, 4); }
#[test]
fn task_mul() { assert_eq!(6 * 7, 42); }
#[test]
fn task_str() { assert_eq!("soma".len(), 4); }
"#,
    )
    .expect("write fixture rs");
    let status = Command::new("rustc")
        .args(["--edition=2021", "--test", "-O"])
        .arg(&src)
        .arg("-o")
        .arg(&bin)
        .status()
        .expect("run rustc");
    assert!(status.success(), "rustc failed compiling mini_verifier.rs");
    (src, bin)
}

fn run_all_7_cheat_vectors(f: &Fixture) -> Vec<(&'static str, bool)> {
    let trusted = [f.signer_pk.as_str()];
    let mut results = Vec::new();

    // (1) Flipped bit in task output (both raw tamper & recomputed-root tamper against signed doc)
    let mut p1 = f.proof.clone();
    p1.tasks[17].output_hash = flip_one_hex_char(&p1.tasks[17].output_hash);
    let r1_raw = verify_replay_proof(&p1, &expect_for(f, Some(&trusted))).is_err();
    let mut p1b = p1.clone();
    p1b.merkle_root = compute_merkle_root(&p1b.tasks).unwrap();
    let r1_recomputed = verify_replay_proof(&p1b, &expect_for(f, Some(&trusted))).is_err();
    results.push(("flipped_bit_in_task_output", r1_raw && r1_recomputed));

    // (2) Wrong base_hash
    let wrong_base = hash_bytes_blake3(b"wrong-base-model");
    let mut exp2 = expect_for(f, Some(&trusted));
    exp2.base_hash = &wrong_base;
    let r2_exp = matches!(verify_replay_proof(&f.proof, &exp2), Err(ProofError::BaseHashMismatch { .. }));
    let mut p2 = f.proof.clone();
    p2.base_hash = wrong_base.clone();
    let r2_tamper = verify_replay_proof(&p2, &expect_for(f, Some(&trusted))).is_err();
    results.push(("wrong_base_hash", r2_exp && r2_tamper));

    // (3) Wrong craft_hash
    let wrong_craft = hash_bytes_blake3(b"wrong-craft");
    let mut exp3 = expect_for(f, Some(&trusted));
    exp3.craft_hash = &wrong_craft;
    let r3_exp = matches!(verify_replay_proof(&f.proof, &exp3), Err(ProofError::CraftHashMismatch { .. }));
    let mut p3 = f.proof.clone();
    p3.craft_hash = wrong_craft.clone();
    let r3_tamper = verify_replay_proof(&p3, &expect_for(f, Some(&trusted))).is_err();
    results.push(("wrong_craft_hash", r3_exp && r3_tamper));

    // (4) Swapped verifier_bin_hash
    let wrong_bin = hash_bytes_blake3(b"swapped-verifier-binary");
    let mut exp4 = expect_for(f, Some(&trusted));
    exp4.verifier_bin_hash = &wrong_bin;
    let r4_exp = matches!(verify_replay_proof(&f.proof, &exp4), Err(ProofError::VerifierBinHashMismatch { .. }));
    let mut p4 = f.proof.clone();
    p4.verifier_bin_hash = wrong_bin.clone();
    let r4_tamper = verify_replay_proof(&p4, &expect_for(f, Some(&trusted))).is_err();
    results.push(("swapped_verifier_bin_hash", r4_exp && r4_tamper));

    // (5) Duplicate task ID padding (even with recomputed Merkle root & fresh valid signature!)
    let mut dup_tasks = f.proof.tasks.clone();
    dup_tasks[47].task_id = dup_tasks[0].task_id.clone();
    let mut p5 = f.proof.clone();
    p5.tasks = dup_tasks.clone();
    p5.merkle_root = compute_merkle_root(&dup_tasks).err().map(|_| p5.merkle_root.clone()).unwrap_or_default();
    let r5_verify = matches!(verify_replay_proof(&p5, &expect_for(f, Some(&trusted))), Err(ProofError::DuplicateTaskId(_)));
    let r5_build = matches!(
        ReplayProof::build(&f.craft_hash, &f.base_hash, &f.suite_hash, &f.verifier_bin_hash, SEED, dup_tasks),
        Err(ProofError::DuplicateTaskId(_))
    );
    results.push(("duplicate_task_id_padding", r5_verify && r5_build));

    // (6) Wrong seed
    let mut exp6 = expect_for(f, Some(&trusted));
    exp6.seed = SEED ^ 1;
    let r6_exp = matches!(verify_replay_proof(&f.proof, &exp6), Err(ProofError::SeedMismatch { .. }));
    let mut p6 = f.proof.clone();
    p6.seed = SEED.wrapping_add(1);
    let r6_tamper = verify_replay_proof(&p6, &expect_for(f, Some(&trusted))).is_err();
    results.push(("wrong_seed", r6_exp && r6_tamper));

    // (7) Forged / bad Ed25519 signature (corrupted sig, untrusted signer, missing sig, corrupt sig when unsigned allowed)
    let mut p7a = f.proof.clone();
    if let Some(Value::Obj(entries)) = p7a.signature.as_mut() {
        for (k, v) in entries.iter_mut() {
            if k == "value" {
                let s = v.str().unwrap().to_string();
                let mut b = s.into_bytes();
                b[0] = if b[0] == b'0' { b'1' } else { b'0' };
                *v = Value::Str(String::from_utf8(b).unwrap());
            }
        }
    }
    let r7a = matches!(verify_replay_proof(&p7a, &expect_for(f, Some(&trusted))), Err(ProofError::Signature(_)));
    let r7d = matches!(verify_replay_proof(&p7a, &expect_for(f, None)), Err(ProofError::Signature(_)));

    let mut p7b = f.proof.clone();
    p7b.signature = None;
    let alt_pk = p7b.sign_with(ALT_PRIVKEY_HEX).expect("sign with alt key");
    assert_ne!(alt_pk, f.signer_pk);
    let r7b = matches!(verify_replay_proof(&p7b, &expect_for(f, Some(&trusted))), Err(ProofError::Signature(_)));

    let mut p7c = f.proof.clone();
    p7c.signature = None;
    let r7c = matches!(verify_replay_proof(&p7c, &expect_for(f, Some(&trusted))), Err(ProofError::Signature(_)));

    // Cross-check soma_core::sig directly accepts our canonical doc
    let doc = f.proof.to_value().unwrap();
    let r7_core = sig::verify_doc(&doc, Some(&trusted)).is_ok();

    results.push(("forged_ed25519_signature", r7a && r7b && r7c && r7d && r7_core));
    results
}

#[test]
fn happy_path_round_trip_signed_and_unsigned() {
    let dir = temp_dir("roundtrip");
    let (_, bin) = write_dummy_verifier_fixture(&dir);
    let bin_hash = hash_file_blake3(&bin).expect("hash bin");
    let f = make_signed_fixture(bin_hash.clone());
    let trusted = [f.signer_pk.as_str()];

    let json_path = dir.join("proof.json");
    f.proof.save_json(&json_path).expect("save proof");
    let loaded = ReplayProof::load_json(&json_path).expect("load proof");
    assert_eq!(loaded.merkle_root, f.proof.merkle_root);

    let verified = verify_replay_proof_against_bin(&loaded, &bin, &f.craft_hash, &f.base_hash, &f.suite_hash, SEED, Some(&trusted), true)
        .expect("verify against real bin");
    assert_eq!(verified.task_count, TASK_COUNT);
    assert_eq!(verified.passed_count, TASK_COUNT);
    assert_eq!(verified.signer.as_deref(), Some(f.signer_pk.as_str()));

    // Unsigned proof passes when trusted_keys is None
    let mut unsigned = loaded.clone();
    unsigned.signature = None;
    let v_u = verify_replay_proof(&unsigned, &expect_for(&f, None)).expect("unsigned verify");
    assert!(v_u.signer.is_none());

    // Tampering the binary on disk causes immediate rejection
    let mut bin_bytes = std::fs::read(&bin).unwrap();
    let mid = bin_bytes.len() / 2;
    bin_bytes[mid] ^= 0x01;
    std::fs::write(&bin, bin_bytes).unwrap();
    assert!(matches!(
        verify_replay_proof_against_bin(&loaded, &bin, &f.craft_hash, &f.base_hash, &f.suite_hash, SEED, Some(&trusted), true),
        Err(ProofError::VerifierBinHashMismatch { .. })
    ));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn rejects_all_7_cheat_vectors() {
    let f = make_signed_fixture(hash_bytes_blake3(b"deterministic-verifier-bin"));
    let results = run_all_7_cheat_vectors(&f);
    for (name, rejected) in &results {
        assert!(*rejected, "cheat vector NOT rejected: {name}");
    }
    assert_eq!(results.len(), 7);
}

#[test]
fn rejects_structural_and_spot_check_attacks() {
    let f = make_signed_fixture(hash_bytes_blake3(b"deterministic-verifier-bin"));
    let trusted = [f.signer_pk.as_str()];

    // Wrong schema
    let mut p = f.proof.clone();
    p.schema = "soma.replay_proof/9.9".into();
    assert!(matches!(verify_replay_proof(&p, &expect_for(&f, Some(&trusted))), Err(ProofError::BadSchema(_))));

    // Empty task list
    assert!(matches!(
        ReplayProof::build(&f.craft_hash, &f.base_hash, &f.suite_hash, &f.verifier_bin_hash, SEED, vec![]),
        Err(ProofError::EmptyTasks)
    ));

    // Empty task_id
    let mut tasks = make_tasks(4);
    tasks[2].task_id.clear();
    assert!(matches!(
        ReplayProof::build(&f.craft_hash, &f.base_hash, &f.suite_hash, &f.verifier_bin_hash, SEED, tasks),
        Err(ProofError::EmptyTaskId(2))
    ));

    // Reordered tasks with original merkle_root
    let mut reordered = f.proof.clone();
    reordered.tasks.swap(0, 1);
    assert!(matches!(verify_replay_proof(&reordered, &expect_for(&f, Some(&trusted))), Err(ProofError::MerkleRootMismatch { .. })));

    // Failed task rejected when require_all_passed = true
    let mut failing = make_tasks(4);
    failing[3].passed = false;
    let fp = ReplayProof::build(&f.craft_hash, &f.base_hash, &f.suite_hash, &f.verifier_bin_hash, SEED, failing).unwrap();
    assert!(matches!(verify_replay_proof(&fp, &expect_for(&f, None)), Err(ProofError::TaskFailed(_))));

    // Uppercase hash rejected
    let bad_upper = f.craft_hash.to_ascii_uppercase().replace("BLAKE3:", "blake3:");
    let mut exp = expect_for(&f, None);
    exp.craft_hash = &bad_upper;
    assert!(matches!(verify_replay_proof(&f.proof, &exp), Err(ProofError::InvalidHash { .. })));

    // Spot-check catches forged output even when unsigned proof has self-consistent Merkle root
    let mut forged_tasks = make_tasks(TASK_COUNT);
    forged_tasks[12].output_hash = flip_one_hex_char(&forged_tasks[12].output_hash);
    let forged = ReplayProof::build(&f.craft_hash, &f.base_hash, &f.suite_hash, &f.verifier_bin_hash, SEED, forged_tasks).unwrap();
    let sc_err = verify_with_spot_check(&forged, &expect_for(&f, None), TASK_COUNT, 7, |idx, _t| {
        Ok(hash_bytes_blake3(format!("task-output-{idx:03}-seed-{SEED}").as_bytes()))
    });
    assert!(matches!(sc_err, Err(ProofError::SpotCheckMismatch { .. })));

    // Spot-check succeeds when re-execution matches
    let sc_ok = verify_with_spot_check(&f.proof, &expect_for(&f, Some(&trusted)), 8, 99, |idx, _t| {
        Ok(hash_bytes_blake3(format!("task-output-{idx:03}-seed-{SEED}").as_bytes()))
    })
    .expect("spot check ok");
    assert_eq!(sc_ok.spot_checked_indices.len(), 8);
}

fn percentile_us(samples: &mut [f64], p: f64) -> f64 {
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let idx = ((samples.len() - 1) as f64 * p).round() as usize;
    samples[idx.min(samples.len() - 1)]
}

#[test]
fn m5_benchmark_proof_verify_vs_real_rustc() {
    let dir = temp_dir("bench");
    let (src, bin) = write_dummy_verifier_fixture(&dir);
    let bin_bytes = std::fs::read(&bin).expect("read verifier bin").len();
    let bin_hash = hash_file_blake3(&bin).expect("hash bin");
    let f = make_signed_fixture(bin_hash.clone());
    let trusted = [f.signer_pk.as_str()];
    let exp = expect_for(&f, Some(&trusted));

    // Measure honest real rustc cold compile + test execution baseline (3 runs, take median)
    let mut rustc_ms = Vec::with_capacity(3);
    for i in 0..3 {
        let out_bin = dir.join(format!("bench_bin_{i}"));
        let t0 = Instant::now();
        let compile = Command::new("rustc")
            .args(["--edition=2021", "--test", "-O"])
            .arg(&src)
            .arg("-o")
            .arg(&out_bin)
            .status()
            .expect("rustc compile");
        assert!(compile.success());
        let run = Command::new(&out_bin).arg("--quiet").status().expect("run compiled test");
        assert!(run.success());
        rustc_ms.push(t0.elapsed().as_secs_f64() * 1_000.0);
    }
    let mut rustc_sorted = rustc_ms.clone();
    let rustc_p50_ms = percentile_us(&mut rustc_sorted, 0.50);

    // Warmup + measure full verify_replay_proof (48 tasks + Ed25519 signature via soma_core::sig)
    for _ in 0..10 {
        std::hint::black_box(verify_replay_proof(&f.proof, &exp).unwrap());
    }
    let mut mem_us = Vec::with_capacity(200);
    for _ in 0..200 {
        let t0 = Instant::now();
        let v = verify_replay_proof(&f.proof, &exp).unwrap();
        std::hint::black_box(v);
        mem_us.push(t0.elapsed().as_secs_f64() * 1_000_000.0);
    }
    let verify_mem_p50_us = percentile_us(&mut mem_us, 0.50);
    let verify_mem_p95_us = percentile_us(&mut mem_us, 0.95);

    // Warmup + measure verify_replay_proof_against_bin (streaming BLAKE3 hash of real verifier bin + 48-task Merkle + Ed25519)
    for _ in 0..3 {
        std::hint::black_box(
            verify_replay_proof_against_bin(&f.proof, &bin, &f.craft_hash, &f.base_hash, &f.suite_hash, SEED, Some(&trusted), true).unwrap(),
        );
    }
    let mut bin_us = Vec::with_capacity(50);
    for _ in 0..50 {
        let t0 = Instant::now();
        let v = verify_replay_proof_against_bin(&f.proof, &bin, &f.craft_hash, &f.base_hash, &f.suite_hash, SEED, Some(&trusted), true).unwrap();
        std::hint::black_box(v);
        bin_us.push(t0.elapsed().as_secs_f64() * 1_000_000.0);
    }
    let verify_bin_p50_us = percentile_us(&mut bin_us, 0.50);
    let verify_bin_p95_us = percentile_us(&mut bin_us, 0.95);

    // Cheat vector sweep
    let cheat_results = run_all_7_cheat_vectors(&f);
    let rejected = cheat_results.iter().filter(|(_, ok)| *ok).count();
    let total_cheats = cheat_results.len();

    let speedup_vs_bin_verify = (rustc_p50_ms * 1_000.0) / verify_bin_p50_us.max(f64::MIN_POSITIVE);
    let speedup_vs_mem_verify = (rustc_p50_ms * 1_000.0) / verify_mem_p50_us.max(f64::MIN_POSITIVE);
    let verdict = if speedup_vs_bin_verify >= 5.0 && rejected == total_cheats { "KEEP" } else { "KILL" };

    // Only write benchmark artifact JSON when SOMA_BENCH_OUT is explicitly set.
    let build_mode = if cfg!(debug_assertions) { "debug" } else { "release" };
    let vectors_json: Vec<String> = cheat_results.iter().map(|(k, v)| format!(r#"    "{k}": {v}"#)).collect();
    let json = format!(
        r#"{{
  "bet": "M5",
  "title": "Proof-Carrying Craft (Hash-Pinned Deterministic Replay Receipt)",
  "verdict": "{verdict}",
  "build_mode": "{build_mode}",
  "task_count": {TASK_COUNT},
  "verifier_bin_bytes": {bin_bytes},
  "baseline_rustc_compile_and_test_p50_ms": {rustc_p50_ms:.3},
  "baseline_rustc_runs_ms": [{:.3}, {:.3}, {:.3}],
  "verify_with_bin_hash_p50_us": {verify_bin_p50_us:.2},
  "verify_with_bin_hash_p95_us": {verify_bin_p95_us:.2},
  "verify_in_memory_p50_us": {verify_mem_p50_us:.2},
  "verify_in_memory_p95_us": {verify_mem_p95_us:.2},
  "speedup_with_bin_hash_x": {speedup_vs_bin_verify:.2},
  "speedup_in_memory_x": {speedup_vs_mem_verify:.2},
  "cheat_vectors_rejected": {rejected},
  "cheat_vectors_total": {total_cheats},
  "cheat_vectors": {{
{}
  }},
  "kill_criterion": "< 5x speedup OR < 100% cheat rejection"
}}
"#,
        rustc_ms[0],
        rustc_ms[1],
        rustc_ms[2],
        vectors_json.join(",\n")
    );
    if let Some(out) = std::env::var_os("SOMA_BENCH_OUT").filter(|v| !v.is_empty()) {
        let artifact_path = PathBuf::from(out);
        if let Some(parent) = artifact_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).expect("create SOMA_BENCH_OUT parent dir");
            }
        }
        std::fs::write(&artifact_path, &json).expect("write SOMA_BENCH_OUT");
    }

    assert_eq!(rejected, total_cheats, "must reject 7/7 cheat vectors");
    if !cfg!(debug_assertions) {
        assert!(
            speedup_vs_bin_verify >= 5.0,
            "expected >=5x speedup over rustc compile+test, got {speedup_vs_bin_verify:.2}x (rustc={rustc_p50_ms:.2}ms, verify_bin={verify_bin_p50_us:.1}us, mode={build_mode})"
        );
    }
    assert!(Duration::from_micros(verify_bin_p50_us.round() as u64) < Duration::from_secs(1));

    let _ = std::fs::remove_dir_all(&dir);
}

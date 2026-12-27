// SPDX-License-Identifier: Apache-2.0
//! Proof-Carrying Craft: hash-pinned deterministic replay receipts (`ReplayProof`).
//!
//! Instead of re-running an entire eval suite from scratch to trust a submitted
//! `.craft`, a deterministic verifier can emit a compact `soma.replay_proof/0.1`
//! receipt that cryptographically commits to:
//!
//! - `craft_hash` — canonical content hash of the craft being evaluated
//! - `base_hash` — pinned base model hash
//! - `suite_hash` — pinned eval suite definition hash
//! - `verifier_bin_hash` — BLAKE3-256 hash of the pre-compiled deterministic verifier executable
//! - `seed` — deterministic evaluation seed (`u64`)
//! - ordered per-task commitments `(task_id, input_hash, output_hash, passed, duration_us)`
//! - `merkle_root` — domain-separated BLAKE3-256 Merkle root over all task commitments
//! - optional Ed25519 `signature` using [`soma_core::sig`]
//!
//! [`verify_replay_proof`] checks every invariant fail-closed and detects
//! tampered outputs, wrong craft/base/suite/seed/verifier pins, empty or
//! duplicate task IDs, and forged/untrusted Ed25519 signatures.
//! [`verify_with_spot_check`] adds deterministic subset replay against a
//! caller-provided task re-executor.

use soma_core::blake3::Hasher;
use soma_core::bundle::hash_string;
use soma_core::sig;
use soma_core::value::{parse_json, Value};
use std::collections::BTreeSet;
use std::fmt;
use std::io::Read;
use std::path::Path;

/// Frozen schema identifier for deterministic replay receipts.
pub const SCHEMA: &str = "soma.replay_proof/0.1";

const LEAF_DOMAIN: &[u8] = b"soma-replay-leaf-v0.1\0";
const NODE_DOMAIN: &[u8] = b"soma-replay-node-v0.1\0";
const SPOT_DOMAIN: &[u8] = b"soma-replay-spot-v0.1\0";

/// Cryptographic commitment to a single deterministic evaluation task.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TaskCommitment {
    pub task_id: String,
    pub input_hash: String,
    pub output_hash: String,
    pub passed: bool,
    pub duration_us: u64,
}

/// Hash-pinned deterministic replay receipt for a craft evaluation.
#[derive(Clone, Debug, PartialEq)]
pub struct ReplayProof {
    pub schema: String,
    pub craft_hash: String,
    pub base_hash: String,
    pub suite_hash: String,
    pub verifier_bin_hash: String,
    pub seed: u64,
    pub tasks: Vec<TaskCommitment>,
    pub merkle_root: String,
    pub signature: Option<Value>,
}

/// Expected pins and trust policy enforced by [`verify_replay_proof`].
#[derive(Clone, Debug)]
pub struct VerifyExpectation<'a> {
    pub craft_hash: &'a str,
    pub base_hash: &'a str,
    pub suite_hash: &'a str,
    pub verifier_bin_hash: &'a str,
    pub seed: u64,
    /// When `Some`, the proof must carry a valid Ed25519 signature by one of
    /// these `ed25519:<64 lowercase hex>` public keys. When `None`, an
    /// unsigned proof is accepted, but any present signature is still verified.
    pub trusted_keys: Option<&'a [&'a str]>,
    pub require_all_passed: bool,
}

/// Summary returned after all proof invariants pass.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VerifiedReplay {
    pub merkle_root: String,
    pub task_count: usize,
    pub passed_count: usize,
    pub total_duration_us: u64,
    pub signer: Option<String>,
    pub spot_checked_indices: Vec<usize>,
}

/// Fail-closed verification and format errors.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProofError {
    BadSchema(String),
    InvalidHash { field: &'static str, value: String },
    CraftHashMismatch { expected: String, got: String },
    BaseHashMismatch { expected: String, got: String },
    SuiteHashMismatch { expected: String, got: String },
    VerifierBinHashMismatch { expected: String, got: String },
    SeedMismatch { expected: u64, got: u64 },
    EmptyTasks,
    EmptyTaskId(usize),
    DuplicateTaskId(String),
    MerkleRootMismatch { expected: String, got: String },
    TaskFailed(String),
    Signature(String),
    SpotCheckMismatch { task_id: String, expected: String, got: String },
    Format(String),
}

impl fmt::Display for ProofError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ProofError::BadSchema(s) => write!(f, "bad replay proof schema: {s}"),
            ProofError::InvalidHash { field, value } => write!(f, "invalid blake3 hash for {field}: {value}"),
            ProofError::CraftHashMismatch { expected, got } => write!(f, "craft_hash mismatch: expected {expected}, got {got}"),
            ProofError::BaseHashMismatch { expected, got } => write!(f, "base_hash mismatch: expected {expected}, got {got}"),
            ProofError::SuiteHashMismatch { expected, got } => write!(f, "suite_hash mismatch: expected {expected}, got {got}"),
            ProofError::VerifierBinHashMismatch { expected, got } => {
                write!(f, "verifier_bin_hash mismatch: expected {expected}, got {got}")
            }
            ProofError::SeedMismatch { expected, got } => write!(f, "seed mismatch: expected {expected}, got {got}"),
            ProofError::EmptyTasks => write!(f, "replay proof contains no tasks"),
            ProofError::EmptyTaskId(i) => write!(f, "task at index {i} has empty task_id"),
            ProofError::DuplicateTaskId(id) => write!(f, "duplicate task_id in replay proof: {id}"),
            ProofError::MerkleRootMismatch { expected, got } => {
                write!(f, "merkle_root mismatch: expected {expected}, got {got}")
            }
            ProofError::TaskFailed(id) => write!(f, "task failed: {id}"),
            ProofError::Signature(msg) => write!(f, "signature verification failed: {msg}"),
            ProofError::SpotCheckMismatch { task_id, expected, got } => {
                write!(f, "spot-check output mismatch for {task_id}: expected {expected}, got {got}")
            }
            ProofError::Format(msg) => write!(f, "replay proof format error: {msg}"),
        }
    }
}

impl std::error::Error for ProofError {}

/// Constant-time equality comparison for digests and hash strings.
fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

/// Returns the canonical `blake3:<64 lowercase hex>` digest of `bytes`.
pub fn hash_bytes_blake3(bytes: &[u8]) -> String {
    soma_core::bundle::hash_bytes(bytes)
}

/// Streams `path` in 64 KiB chunks and returns its `blake3:<64 lowercase hex>` digest.
/// Rejects symlinks and non-regular files (FIFOs, devices, directories).
pub fn hash_file_blake3(path: &Path) -> Result<String, ProofError> {
    let meta = std::fs::symlink_metadata(path)
        .map_err(|e| ProofError::Format(format!("{}: {e}", path.display())))?;
    if meta.file_type().is_symlink() || !meta.file_type().is_file() {
        return Err(ProofError::Format(format!(
            "{}: verifier binary must be a regular non-symlink file",
            path.display()
        )));
    }
    let mut file = std::fs::File::open(path).map_err(|e| ProofError::Format(format!("{}: {e}", path.display())))?;
    let mut hasher = Hasher::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = file.read(&mut buf).map_err(|e| ProofError::Format(format!("{}: {e}", path.display())))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hash_string(&hasher.finalize()))
}

/// Parses a strict lowercase `blake3:<64 hex>` string into raw 32 bytes.
pub fn parse_digest(field: &'static str, hash: &str) -> Result<[u8; 32], ProofError> {
    let hex = hash.strip_prefix("blake3:").ok_or_else(|| ProofError::InvalidHash { field, value: hash.to_string() })?;
    if hex.len() != 64 || !hex.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
        return Err(ProofError::InvalidHash { field, value: hash.to_string() });
    }
    sig::unhex::<32>(hex).ok_or_else(|| ProofError::InvalidHash { field, value: hash.to_string() })
}

/// Computes the domain-separated BLAKE3-256 leaf commitment for task `index`.
pub fn task_leaf_hash(index: usize, task: &TaskCommitment) -> Result<[u8; 32], ProofError> {
    if task.task_id.is_empty() {
        return Err(ProofError::EmptyTaskId(index));
    }
    let input = parse_digest("task.input_hash", &task.input_hash)?;
    let output = parse_digest("task.output_hash", &task.output_hash)?;
    let mut h = Hasher::new();
    h.update(LEAF_DOMAIN);
    h.update(&(index as u64).to_le_bytes());
    h.update(&(task.task_id.len() as u64).to_le_bytes());
    h.update(task.task_id.as_bytes());
    h.update(&input);
    h.update(&output);
    h.update(&[u8::from(task.passed)]);
    h.update(&task.duration_us.to_le_bytes());
    Ok(h.finalize())
}

/// Computes the binary domain-separated Merkle root over ordered task commitments.
///
/// Rejects empty lists, empty task IDs, duplicate task IDs, and malformed hashes.
/// Odd trailing nodes are promoted without duplication (avoiding CVE-2012-2459).
pub fn compute_merkle_root(tasks: &[TaskCommitment]) -> Result<String, ProofError> {
    if tasks.is_empty() {
        return Err(ProofError::EmptyTasks);
    }
    let mut seen: BTreeSet<&str> = BTreeSet::new();
    let mut level: Vec<[u8; 32]> = Vec::with_capacity(tasks.len());
    for (idx, task) in tasks.iter().enumerate() {
        if task.task_id.is_empty() {
            return Err(ProofError::EmptyTaskId(idx));
        }
        if !seen.insert(task.task_id.as_str()) {
            return Err(ProofError::DuplicateTaskId(task.task_id.clone()));
        }
        level.push(task_leaf_hash(idx, task)?);
    }
    while level.len() > 1 {
        let mut next: Vec<[u8; 32]> = Vec::with_capacity(level.len().div_ceil(2));
        let mut chunks = level.chunks_exact(2);
        for pair in &mut chunks {
            let mut h = Hasher::new();
            h.update(NODE_DOMAIN);
            h.update(&pair[0]);
            h.update(&pair[1]);
            next.push(h.finalize());
        }
        if let [odd] = chunks.remainder() {
            next.push(*odd);
        }
        level = next;
    }
    Ok(hash_string(&level[0]))
}

impl ReplayProof {
    /// Builds a validated unsigned replay proof and computes its Merkle root.
    pub fn build(
        craft_hash: impl Into<String>,
        base_hash: impl Into<String>,
        suite_hash: impl Into<String>,
        verifier_bin_hash: impl Into<String>,
        seed: u64,
        tasks: Vec<TaskCommitment>,
    ) -> Result<Self, ProofError> {
        let craft_hash = craft_hash.into();
        let base_hash = base_hash.into();
        let suite_hash = suite_hash.into();
        let verifier_bin_hash = verifier_bin_hash.into();
        parse_digest("craft_hash", &craft_hash)?;
        parse_digest("base_hash", &base_hash)?;
        parse_digest("suite_hash", &suite_hash)?;
        parse_digest("verifier_bin_hash", &verifier_bin_hash)?;
        let merkle_root = compute_merkle_root(&tasks)?;
        Ok(Self {
            schema: SCHEMA.to_string(),
            craft_hash,
            base_hash,
            suite_hash,
            verifier_bin_hash,
            seed,
            tasks,
            merkle_root,
            signature: None,
        })
    }

    /// Signs the canonical replay proof document with a 64-hex-digit Ed25519 private key
    /// via [`soma_core::sig::sign_doc`] and stores the resulting `[signature]` table.
    pub fn sign_with(&mut self, private_key_hex: &str) -> Result<String, ProofError> {
        let doc = self.to_value()?;
        let signed = sig::sign_doc(&doc, private_key_hex).map_err(ProofError::Signature)?;
        let sig_val = signed.get("signature").cloned().ok_or_else(|| ProofError::Signature("missing signature after signing".into()))?;
        let signer = sig_val.get("public_key").and_then(|v| v.str()).ok_or_else(|| ProofError::Signature("missing public_key".into()))?.to_string();
        self.signature = Some(sig_val);
        Ok(signer)
    }

    /// Encodes the proof as a canonical [`soma_core::value::Value`] document.
    pub fn to_value(&self) -> Result<Value, ProofError> {
        let tasks_arr = Value::Arr(
            self.tasks
                .iter()
                .map(|t| {
                    let dur = i64::try_from(t.duration_us)
                        .map_err(|_| ProofError::Format(format!("duration_us exceeds i64::MAX for {}", t.task_id)))?;
                    Ok(crate::obj(vec![
                        ("task_id", crate::s(t.task_id.clone())),
                        ("input_hash", crate::s(t.input_hash.clone())),
                        ("output_hash", crate::s(t.output_hash.clone())),
                        ("passed", Value::Bool(t.passed)),
                        ("duration_us", Value::Int(dur)),
                    ]))
                })
                .collect::<Result<Vec<_>, ProofError>>()?,
        );
        let passed_count = self.tasks.iter().filter(|t| t.passed).count() as i64;
        let mut fields = vec![
            ("schema", crate::s(self.schema.clone())),
            ("craft_hash", crate::s(self.craft_hash.clone())),
            ("base_hash", crate::s(self.base_hash.clone())),
            ("suite_hash", crate::s(self.suite_hash.clone())),
            ("verifier_bin_hash", crate::s(self.verifier_bin_hash.clone())),
            ("seed", crate::s(self.seed.to_string())),
            ("merkle_root", crate::s(self.merkle_root.clone())),
            ("task_count", Value::Int(self.tasks.len() as i64)),
            ("passed_count", Value::Int(passed_count)),
            ("tasks", tasks_arr),
        ];
        if let Some(sig_val) = &self.signature {
            fields.push(("signature", sig_val.clone()));
        }
        Ok(crate::obj(fields))
    }

    /// Parses a proof from a [`soma_core::value::Value`] document (fail-closed).
    pub fn from_value(doc: &Value) -> Result<Self, ProofError> {
        let Value::Obj(_) = doc else {
            return Err(ProofError::Format("replay proof must be a JSON object".into()));
        };
        let schema = req_str(doc, "schema")?;
        if schema != SCHEMA {
            return Err(ProofError::BadSchema(schema));
        }
        let craft_hash = req_str(doc, "craft_hash")?;
        let base_hash = req_str(doc, "base_hash")?;
        let suite_hash = req_str(doc, "suite_hash")?;
        let verifier_bin_hash = req_str(doc, "verifier_bin_hash")?;
        let merkle_root = req_str(doc, "merkle_root")?;
        let seed = match doc.get("seed") {
            Some(Value::Str(s)) => s.parse::<u64>().map_err(|_| ProofError::Format(format!("invalid seed: {s}")))?,
            Some(Value::Int(i)) if *i >= 0 => *i as u64,
            _ => return Err(ProofError::Format("missing or invalid seed".into())),
        };
        let tasks_val = doc.get("tasks").and_then(|v| v.arr()).ok_or_else(|| ProofError::Format("missing or invalid tasks array".into()))?;
        let mut tasks = Vec::with_capacity(tasks_val.len());
        for (i, item) in tasks_val.iter().enumerate() {
            let Value::Obj(_) = item else {
                return Err(ProofError::Format(format!("tasks[{i}] must be an object")));
            };
            let task_id = req_str(item, "task_id")?;
            let input_hash = req_str(item, "input_hash")?;
            let output_hash = req_str(item, "output_hash")?;
            let passed = item.get("passed").and_then(|v| v.bool()).ok_or_else(|| ProofError::Format(format!("tasks[{i}].passed must be bool")))?;
            let duration_us = match item.get("duration_us").and_then(|v| v.int()) {
                Some(d) if d >= 0 => d as u64,
                _ => return Err(ProofError::Format(format!("tasks[{i}].duration_us must be non-negative int"))),
            };
            tasks.push(TaskCommitment { task_id, input_hash, output_hash, passed, duration_us });
        }
        let signature = doc.get("signature").cloned();
        let expected_passed = tasks.iter().filter(|t| t.passed).count() as i64;
        if let Some(tc) = doc.get("task_count").and_then(|v| v.int()) {
            if tc != tasks.len() as i64 {
                return Err(ProofError::Format(format!(
                    "task_count ({tc}) does not match tasks.len() ({})",
                    tasks.len()
                )));
            }
        }
        if let Some(pc) = doc.get("passed_count").and_then(|v| v.int()) {
            if pc != expected_passed {
                return Err(ProofError::Format(format!(
                    "passed_count ({pc}) does not match actual passed tasks ({expected_passed})"
                )));
            }
        }
        Ok(Self { schema, craft_hash, base_hash, suite_hash, verifier_bin_hash, seed, tasks, merkle_root, signature })
    }

    /// Serializes to canonical RFC 8785 JSON.
    pub fn to_canonical_json(&self) -> Result<String, ProofError> {
        self.to_value()?.canonical().map_err(ProofError::Format)
    }

    /// Deserializes from JSON (strict fail-closed).
    pub fn from_json(text: &str) -> Result<Self, ProofError> {
        let doc = parse_json(text).map_err(ProofError::Format)?;
        Self::from_value(&doc)
    }

    /// Atomically writes canonical JSON to `path`.
    pub fn save_json(&self, path: &Path) -> Result<(), ProofError> {
        let val = self.to_value()?;
        crate::write_json(path, &val).map_err(ProofError::Format)
    }

    /// Reads and parses a replay proof JSON file from disk.
    pub fn load_json(path: &Path) -> Result<Self, ProofError> {
        let val = crate::read_json(path).map_err(ProofError::Format)?;
        Self::from_value(&val)
    }
}

fn req_str(doc: &Value, key: &str) -> Result<String, ProofError> {
    doc.get(key).and_then(|v| v.str()).map(|s| s.to_string()).ok_or_else(|| ProofError::Format(format!("missing or invalid field {key}")))
}

/// Checks every cryptographic and structural invariant of `proof` fail-closed.
pub fn verify_replay_proof(proof: &ReplayProof, expected: &VerifyExpectation<'_>) -> Result<VerifiedReplay, ProofError> {
    if proof.schema != SCHEMA {
        return Err(ProofError::BadSchema(proof.schema.clone()));
    }

    let exp_craft = parse_digest("expected.craft_hash", expected.craft_hash)?;
    let got_craft = parse_digest("craft_hash", &proof.craft_hash)?;
    if !ct_eq(&exp_craft, &got_craft) {
        return Err(ProofError::CraftHashMismatch { expected: expected.craft_hash.to_string(), got: proof.craft_hash.clone() });
    }

    let exp_base = parse_digest("expected.base_hash", expected.base_hash)?;
    let got_base = parse_digest("base_hash", &proof.base_hash)?;
    if !ct_eq(&exp_base, &got_base) {
        return Err(ProofError::BaseHashMismatch { expected: expected.base_hash.to_string(), got: proof.base_hash.clone() });
    }

    let exp_suite = parse_digest("expected.suite_hash", expected.suite_hash)?;
    let got_suite = parse_digest("suite_hash", &proof.suite_hash)?;
    if !ct_eq(&exp_suite, &got_suite) {
        return Err(ProofError::SuiteHashMismatch { expected: expected.suite_hash.to_string(), got: proof.suite_hash.clone() });
    }

    let exp_bin = parse_digest("expected.verifier_bin_hash", expected.verifier_bin_hash)?;
    let got_bin = parse_digest("verifier_bin_hash", &proof.verifier_bin_hash)?;
    if !ct_eq(&exp_bin, &got_bin) {
        return Err(ProofError::VerifierBinHashMismatch { expected: expected.verifier_bin_hash.to_string(), got: proof.verifier_bin_hash.clone() });
    }

    if proof.seed != expected.seed {
        return Err(ProofError::SeedMismatch { expected: expected.seed, got: proof.seed });
    }

    let declared_root = parse_digest("merkle_root", &proof.merkle_root)?;
    let recomputed_root_str = compute_merkle_root(&proof.tasks)?;
    let recomputed_root = parse_digest("recomputed_merkle_root", &recomputed_root_str)?;
    if !ct_eq(&declared_root, &recomputed_root) {
        return Err(ProofError::MerkleRootMismatch { expected: recomputed_root_str, got: proof.merkle_root.clone() });
    }

    let mut passed_count = 0usize;
    let mut total_duration_us = 0u64;
    for task in &proof.tasks {
        if task.passed {
            passed_count += 1;
        } else if expected.require_all_passed {
            return Err(ProofError::TaskFailed(task.task_id.clone()));
        }
        total_duration_us = total_duration_us.saturating_add(task.duration_us);
    }

    let signer = match (expected.trusted_keys, &proof.signature) {
        (Some(trusted), _) => {
            let doc = proof.to_value()?;
            Some(sig::verify_doc(&doc, Some(trusted)).map_err(ProofError::Signature)?)
        }
        (None, Some(_)) => {
            let doc = proof.to_value()?;
            Some(sig::verify_doc(&doc, None).map_err(ProofError::Signature)?)
        }
        (None, None) => None,
    };

    Ok(VerifiedReplay {
        merkle_root: recomputed_root_str,
        task_count: proof.tasks.len(),
        passed_count,
        total_duration_us,
        signer,
        spot_checked_indices: Vec::new(),
    })
}

/// Verifies `proof` while hashing the actual verifier executable on disk.
pub fn verify_replay_proof_against_bin(
    proof: &ReplayProof,
    verifier_bin_path: &Path,
    expected_craft_hash: &str,
    expected_base_hash: &str,
    expected_suite_hash: &str,
    expected_seed: u64,
    trusted_keys: Option<&[&str]>,
    require_all_passed: bool,
) -> Result<VerifiedReplay, ProofError> {
    let bin_hash = hash_file_blake3(verifier_bin_path)?;
    let expected = VerifyExpectation {
        craft_hash: expected_craft_hash,
        base_hash: expected_base_hash,
        suite_hash: expected_suite_hash,
        verifier_bin_hash: &bin_hash,
        seed: expected_seed,
        trusted_keys,
        require_all_passed,
    };
    verify_replay_proof(proof, &expected)
}

/// Deterministically selects `sample_count` unique task indices (sorted) seeded
/// by `BLAKE3(SPOT_DOMAIN || merkle_root || seed || nonce)`.
pub fn select_spot_check_indices(proof: &ReplayProof, sample_count: usize, nonce: u64) -> Vec<usize> {
    let n = proof.tasks.len();
    let k = sample_count.min(n);
    if k == 0 {
        return Vec::new();
    }
    if k == n {
        return (0..n).collect();
    }
    let mut pool: Vec<usize> = (0..n).collect();
    let mut chosen = Vec::with_capacity(k);
    for round in 0..k {
        let mut h = Hasher::new();
        h.update(SPOT_DOMAIN);
        h.update(proof.merkle_root.as_bytes());
        h.update(&proof.seed.to_le_bytes());
        h.update(&nonce.to_le_bytes());
        h.update(&(round as u64).to_le_bytes());
        let digest = h.finalize();
        let rand = u64::from_le_bytes(digest[..8].try_into().expect("8-byte slice"));
        let idx = round + (rand as usize % (n - round));
        pool.swap(round, idx);
        chosen.push(pool[round]);
    }
    chosen.sort_unstable();
    chosen
}

/// Runs full [`verify_replay_proof`] verification, then deterministically
/// spot-checks `sample_count` tasks via `replay_task(index, task) -> output_hash`.
pub fn verify_with_spot_check<F>(
    proof: &ReplayProof,
    expected: &VerifyExpectation<'_>,
    sample_count: usize,
    nonce: u64,
    mut replay_task: F,
) -> Result<VerifiedReplay, ProofError>
where
    F: FnMut(usize, &TaskCommitment) -> Result<String, ProofError>,
{
    let mut verified = verify_replay_proof(proof, expected)?;
    let indices = select_spot_check_indices(proof, sample_count, nonce);
    for &idx in &indices {
        let task = &proof.tasks[idx];
        let replayed_hash = replay_task(idx, task)?;
        let exp = parse_digest("task.output_hash", &task.output_hash)?;
        let got = parse_digest("spot_check.output_hash", &replayed_hash)?;
        if !ct_eq(&exp, &got) {
            return Err(ProofError::SpotCheckMismatch {
                task_id: task.task_id.clone(),
                expected: task.output_hash.clone(),
                got: replayed_hash,
            });
        }
    }
    verified.spot_checked_indices = indices;
    Ok(verified)
}

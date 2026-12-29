// SPDX-License-Identifier: Apache-2.0
//! Cross-spine knowledge capsules, stigmergic tension tickets, and replay
//! witness quorum verification (`no_std` + `alloc`, zero external dependencies).
//!
//! Canonical wire and BLAKE3 content-hash schemas shared across heterogeneous
//! compute spines (e.g., Apple Silicon unified memory and discrete 8 GiB CUDA
//! nodes) with deterministic fixed-point arithmetic and length-prefixed
//! framing.

use crate::blake3::hash;
use crate::bundle::{hash_string, is_hash};
use crate::sig;
use alloc::collections::BTreeSet;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

/// Schema identifier for `soma.capsule/0.1` documents.
pub const CAPSULE_SCHEMA: &str = "soma.capsule/0.1";

/// Schema identifier for `soma.tension_ticket/0.1` documents.
pub const TENSION_TICKET_SCHEMA: &str = "soma.tension_ticket/0.1";

/// Schema identifier for `soma.witness/0.1` documents.
pub const WITNESS_SCHEMA: &str = "soma.witness/0.1";

/// Cryptographically bound verification trace showing that a knowledge capsule
/// passed a bounded evaluation suite on a deterministic input.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TraceProof {
    pub input_hash: String,
    pub trace_hash: String,
    pub verdict_passed: bool,
    pub suite_id: String,
}

/// Spine-agnostic cross-node knowledge currency transferred between nodes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifiedKnowledgeCapsule {
    pub schema: String,
    pub capsule_id: String,
    pub source_arch: String,
    pub egm_16kb_hash: String,
    pub handbook_rules: Vec<String>,
    pub verified_traces: Vec<TraceProof>,
    pub publisher_key: String,
    pub signature_hex: String,
}

impl VerifiedKnowledgeCapsule {
    /// Deterministic BLAKE3 content hash over all canonical fields (excluding
    /// `signature_hex`), formatted as `"blake3:<64-hex>"` via
    /// [`crate::bundle::hash_string`].
    pub fn content_hash(&self) -> String {
        let mut buf = Vec::new();
        push_str(&mut buf, "soma.capsule.content_hash/0.1");
        push_str(&mut buf, &self.schema);
        push_str(&mut buf, &self.capsule_id);
        push_str(&mut buf, &self.source_arch);
        push_str(&mut buf, &self.egm_16kb_hash);
        push_str_slice(&mut buf, &self.handbook_rules);

        buf.extend_from_slice(&(self.verified_traces.len() as u64).to_le_bytes());
        for trace in &self.verified_traces {
            push_str(&mut buf, &trace.input_hash);
            push_str(&mut buf, &trace.trace_hash);
            buf.push(u8::from(trace.verdict_passed));
            push_str(&mut buf, &trace.suite_id);
        }

        push_str(&mut buf, &self.publisher_key);

        let digest = hash(&buf);
        hash_string(&digest)
    }

    /// Fail-closed validation of capsule schema, identifier, digests, trace
    /// proofs, publisher key, and Ed25519 signature.
    pub fn validate(&self) -> Result<(), String> {
        self.validate_with_trusted(&[])
    }

    /// Like [`Self::validate`], also requiring `publisher_key` to be one of
    /// `trusted_keys` when that list is non-empty.
    pub fn validate_with_trusted(&self, trusted_keys: &[&str]) -> Result<(), String> {
        if self.schema != CAPSULE_SCHEMA {
            return Err(format!(
                "invalid capsule: schema {:?} does not match expected {CAPSULE_SCHEMA:?}",
                self.schema
            ));
        }
        if self.capsule_id.trim().is_empty() {
            return Err("invalid capsule: capsule_id must be non-empty".into());
        }
        if !is_hash(&self.egm_16kb_hash) {
            return Err(format!(
                "invalid capsule: egm_16kb_hash {:?} must be a blake3:<64 lowercase hex> digest",
                self.egm_16kb_hash
            ));
        }
        if self.verified_traces.is_empty() {
            return Err("invalid capsule: at least one passing TraceProof is required".into());
        }
        for (i, trace) in self.verified_traces.iter().enumerate() {
            if !is_hash(&trace.input_hash) {
                return Err(format!("invalid capsule: verified_traces[{i}].input_hash must be a blake3:<64 lowercase hex> digest"));
            }
            if !is_hash(&trace.trace_hash) {
                return Err(format!("invalid capsule: verified_traces[{i}].trace_hash must be a blake3:<64 lowercase hex> digest"));
            }
            if trace.suite_id.trim().is_empty() {
                return Err(format!("invalid capsule: verified_traces[{i}].suite_id must be non-empty"));
            }
        }
        if !self.verified_traces.iter().any(|t| t.verdict_passed) {
            return Err("invalid capsule: at least one passing TraceProof is required".into());
        }
        let key = parse_public_key(&self.publisher_key)
            .ok_or_else(|| "invalid capsule: publisher_key must be ed25519:<64 lowercase hex>".to_string())?;
        if !trusted_keys.is_empty() {
            let canonical = format!("ed25519:{}", sig::hex(&key));
            if !trusted_keys.iter().any(|t| *t == self.publisher_key || *t == canonical) {
                return Err(format!("invalid capsule: publisher {} is not trusted", self.publisher_key));
            }
        }
        let signature: [u8; 64] = sig::unhex_lower(&self.signature_hex)
            .ok_or_else(|| "invalid capsule: signature_hex must be 128 lowercase hex digits".to_string())?;
        let content_hash = self.content_hash();
        let digest_hex = content_hash.strip_prefix("blake3:");
        let raw_digest = digest_hex.and_then(sig::unhex_lower::<32>);
        let valid = sig::verify(&key, content_hash.as_bytes(), &signature)
            || digest_hex.is_some_and(|hex| sig::verify(&key, hex.as_bytes(), &signature))
            || raw_digest.is_some_and(|digest| sig::verify(&key, &digest, &signature));
        if !valid {
            return Err("invalid capsule: signature does not verify".into());
        }
        Ok(())
    }
}

fn parse_public_key(key: &str) -> Option<[u8; 32]> {
    if let Some(hex) = key.strip_prefix("ed25519:") {
        sig::unhex_lower::<32>(hex)
    } else {
        sig::unhex_lower::<32>(key)
    }
}

/// Stigmergic tension ticket posted when a node detects an unresolved failure
/// or high-energy subgraph that another node may claim and settle with a
/// [`VerifiedKnowledgeCapsule`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensionTicket {
    pub schema: String,
    pub ticket_id: String,
    pub domain: String,
    pub subgraph_hash: String,
    pub failure_hash: String,
    /// Fixed-point milli-units for deterministic hashing across architectures.
    pub tension_energy_milli: u32,
    pub required_organ_tags: Vec<String>,
    pub claimed_by: Option<String>,
    pub settled_capsule_hash: Option<String>,
}

impl TensionTicket {
    /// Deterministic BLAKE3 digest over `(schema, domain, subgraph_hash,
    /// failure_hash, tension_energy_milli, required_organ_tags)`.
    pub fn ticket_hash(&self) -> String {
        let mut buf = Vec::new();
        push_str(&mut buf, "soma.tension_ticket.hash/0.1");
        push_str(&mut buf, &self.schema);
        push_str(&mut buf, &self.domain);
        push_str(&mut buf, &self.subgraph_hash);
        push_str(&mut buf, &self.failure_hash);
        buf.extend_from_slice(&self.tension_energy_milli.to_le_bytes());
        push_str_slice(&mut buf, &self.required_organ_tags);

        let digest = hash(&buf);
        hash_string(&digest)
    }

    /// Returns `true` when the ticket is neither claimed nor settled.
    pub fn is_open(&self) -> bool {
        self.claimed_by.is_none() && self.settled_capsule_hash.is_none()
    }
}

/// Quorum-gated promotion stage for a [`VerifiedKnowledgeCapsule`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum PromotionStage {
    Canary,
    Beta,
    Stable,
}

/// Independent deterministic replay attestation (`schema = "soma.witness/0.1"`)
/// emitted by an auditor node after re-running a capsule in a bounded sandbox.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReplayWitness {
    pub capsule_hash: String,
    pub auditor_id: String,
    pub hardware_profile: String,
    pub sandbox_kind: String,
    /// Reproduced pass rate in basis points (`0..=10000`).
    pub reproduced_pass_bps: u32,
    pub receipt_hash: String,
    pub signature_hex: String,
}

impl ReplayWitness {
    /// Deterministic BLAKE3 digest over the canonical witness attestation
    /// fields (excluding `signature_hex`), prefixed with `soma.witness/0.1`.
    pub fn witness_hash(&self) -> String {
        let mut buf = Vec::new();
        push_str(&mut buf, WITNESS_SCHEMA);
        push_str(&mut buf, &self.capsule_hash);
        push_str(&mut buf, &self.auditor_id);
        push_str(&mut buf, &self.hardware_profile);
        push_str(&mut buf, &self.sandbox_kind);
        buf.extend_from_slice(&self.reproduced_pass_bps.to_le_bytes());
        push_str(&mut buf, &self.receipt_hash);

        let digest = hash(&buf);
        hash_string(&digest)
    }
}

/// Evaluates the [`PromotionStage`] of `capsule_hash` from independent replay
/// witnesses by counting **distinct** trusted Ed25519 auditor keys whose
/// `capsule_hash` matches, signature verifies over `witness_hash()`, and
/// `reproduced_pass_bps` is within `0..=10000` and at least `min_pass_bps`:
/// - `0` distinct auditors -> [`PromotionStage::Canary`]
/// - `1..=2` distinct auditors -> [`PromotionStage::Beta`]
/// - `>= 3` distinct auditors -> [`PromotionStage::Stable`]
pub fn evaluate_quorum_stage(
    witnesses: &[ReplayWitness],
    capsule_hash: &str,
    min_pass_bps: u32,
) -> PromotionStage {
    evaluate_quorum_stage_trusted(witnesses, capsule_hash, min_pass_bps, &[])
}

/// Like [`evaluate_quorum_stage`], also requiring each auditor key to appear in
/// `trusted_auditors` when that list is non-empty.
pub fn evaluate_quorum_stage_trusted(
    witnesses: &[ReplayWitness],
    capsule_hash: &str,
    min_pass_bps: u32,
    trusted_auditors: &[&str],
) -> PromotionStage {
    if !is_hash(capsule_hash) {
        return PromotionStage::Canary;
    }
    let trusted: Vec<[u8; 32]> = trusted_auditors.iter().filter_map(|k| parse_public_key(k)).collect();
    let mut distinct_auditors: BTreeSet<[u8; 32]> = BTreeSet::new();
    for witness in witnesses {
        if witness.capsule_hash != capsule_hash
            || witness.reproduced_pass_bps > 10_000
            || witness.reproduced_pass_bps < min_pass_bps
            || !is_hash(&witness.receipt_hash)
        {
            continue;
        }
        let Some(key) = parse_public_key(&witness.auditor_id) else {
            continue;
        };
        if !trusted_auditors.is_empty() && !trusted.contains(&key) {
            continue;
        }
        let Some(signature) = sig::unhex_lower::<64>(&witness.signature_hex) else {
            continue;
        };
        let hash = witness.witness_hash();
        let digest_hex = hash.strip_prefix("blake3:");
        let raw_digest = digest_hex.and_then(sig::unhex_lower::<32>);
        let valid = sig::verify(&key, hash.as_bytes(), &signature)
            || digest_hex.is_some_and(|hex| sig::verify(&key, hex.as_bytes(), &signature))
            || raw_digest.is_some_and(|digest| sig::verify(&key, &digest, &signature));
        if valid {
            distinct_auditors.insert(key);
        }
    }

    match distinct_auditors.len() {
        0 => PromotionStage::Canary,
        1 | 2 => PromotionStage::Beta,
        _ => PromotionStage::Stable,
    }
}

fn push_str(buf: &mut Vec<u8>, s: &str) {
    let bytes = s.as_bytes();
    buf.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
    buf.extend_from_slice(bytes);
}

fn push_str_slice(buf: &mut Vec<u8>, items: &[String]) {
    buf.extend_from_slice(&(items.len() as u64).to_le_bytes());
    for item in items {
        push_str(buf, item);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    fn sample_digest(tag: &[u8]) -> String {
        hash_string(&hash(tag))
    }

    fn sample_capsule() -> VerifiedKnowledgeCapsule {
        VerifiedKnowledgeCapsule {
            schema: CAPSULE_SCHEMA.into(),
            capsule_id: "cap-abi-layout-001".into(),
            source_arch: "apple-m5-ultra".into(),
            egm_16kb_hash: sample_digest(b"egm-16kb-payload"),
            handbook_rules: vec![
                "align repr(C) structs to max field alignment".into(),
                "insert explicit tail padding".into(),
            ],
            verified_traces: vec![TraceProof {
                input_hash: sample_digest(b"input-01"),
                trace_hash: sample_digest(b"trace-01"),
                verdict_passed: true,
                suite_id: "repr_c_layout_v1".into(),
            }],
            publisher_key: "ed25519:pub_m5_ultra_01".into(),
            signature_hex: "aa".repeat(64),
        }
    }

    fn sample_ticket() -> TensionTicket {
        TensionTicket {
            schema: TENSION_TICKET_SCHEMA.into(),
            ticket_id: "ticket-001".into(),
            domain: "systems.abi".into(),
            subgraph_hash: sample_digest(b"subgraph-abi"),
            failure_hash: sample_digest(b"failure-padding"),
            tension_energy_milli: 8750,
            required_organ_tags: vec!["repr-c".into(), "cuda-sm75".into()],
            claimed_by: None,
            settled_capsule_hash: None,
        }
    }

    fn sample_witness(capsule_hash: &str, auditor_id: &str, pass_bps: u32) -> ReplayWitness {
        ReplayWitness {
            capsule_hash: capsule_hash.into(),
            auditor_id: auditor_id.into(),
            hardware_profile: "nvidia-rtx-2080-8gb".into(),
            sandbox_kind: "wasm".into(),
            reproduced_pass_bps: pass_bps,
            receipt_hash: sample_digest(auditor_id.as_bytes()),
            signature_hex: "bb".repeat(64),
        }
    }

    #[cfg(feature = "sign")]
    fn signed_witness(capsule_hash: &str, label: &str, pass_bps: u32) -> ReplayWitness {
        use crate::sig;
        let seed = crate::blake3::hash(label.as_bytes());
        let mut private = [0u8; 32];
        private.copy_from_slice(&seed);
        let public = sig::public_key(&private);
        let mut witness = ReplayWitness {
            capsule_hash: capsule_hash.into(),
            auditor_id: format!("ed25519:{}", sig::hex(&public)),
            hardware_profile: "nvidia-rtx-2080-8gb".into(),
            sandbox_kind: "wasm".into(),
            reproduced_pass_bps: pass_bps,
            receipt_hash: sample_digest(label.as_bytes()),
            signature_hex: String::new(),
        };
        let message = witness.witness_hash();
        witness.signature_hex = sig::hex(&sig::sign(&private, message.as_bytes()));
        witness
    }

    #[test]
    fn capsule_content_hash_is_deterministic_and_excludes_signature() {
        let mut a = sample_capsule();
        let mut b = sample_capsule();
        b.signature_hex = "ff".repeat(64);

        let h_a = a.content_hash();
        let h_b = b.content_hash();
        assert!(h_a.starts_with("blake3:"));
        assert_eq!(h_a.len(), 7 + 64);
        assert_eq!(h_a, h_b);

        // Mutating any canonical field must change the content hash.
        a.source_arch = "cuda-sm75-8gb".into();
        assert_ne!(a.content_hash(), h_b);

        // Mutating TraceProof verdict_passed must change the content hash.
        let mut c = sample_capsule();
        c.verified_traces[0].verdict_passed = false;
        assert_ne!(c.content_hash(), h_b);
    }

    #[test]
    fn capsule_validate_fail_closed_checks() {
        // The sample has a placeholder signature, so it must fail closed.
        assert!(sample_capsule().validate().is_err());

        let mut bad_schema = sample_capsule();
        bad_schema.schema = "soma.capsule/0.2".into();
        assert!(bad_schema.validate().is_err());

        let mut empty_id = sample_capsule();
        empty_id.capsule_id = "   ".into();
        assert!(empty_id.validate().is_err());

        let mut bad_prefix = sample_capsule();
        bad_prefix.egm_16kb_hash = "sha256:0000".into();
        assert!(bad_prefix.validate().is_err());

        let mut empty_digest = sample_capsule();
        empty_digest.egm_16kb_hash = "blake3:".into();
        assert!(empty_digest.validate().is_err());

        let mut no_traces = sample_capsule();
        no_traces.verified_traces.clear();
        assert!(no_traces.validate().is_err());

        let mut only_failing_trace = sample_capsule();
        only_failing_trace.verified_traces[0].verdict_passed = false;
        assert!(only_failing_trace.validate().is_err());

        let mut malformed_digest = sample_capsule();
        malformed_digest.egm_16kb_hash = "blake3:nothex".into();
        assert!(malformed_digest.validate().is_err());

        let mut bad_trace_digest = sample_capsule();
        bad_trace_digest.verified_traces[0].trace_hash = "blake3:short".into();
        assert!(bad_trace_digest.validate().is_err());
    }

    #[cfg(feature = "sign")]
    #[test]
    fn capsule_validate_accepts_signed_capsule_and_enforces_trust() {
        use crate::sig;
        let mut capsule = sample_capsule();
        let private = [7u8; 32];
        let public = sig::public_key(&private);
        capsule.publisher_key = format!("ed25519:{}", sig::hex(&public));
        let message = capsule.content_hash();
        capsule.signature_hex = sig::hex(&sig::sign(&private, message.as_bytes()));
        assert!(capsule.validate().is_ok());
        assert!(capsule.validate_with_trusted(&[capsule.publisher_key.as_str()]).is_ok());
        assert!(capsule.validate_with_trusted(&["ed25519:0000000000000000000000000000000000000000000000000000000000000000"]).is_err());

        let mut tampered = capsule.clone();
        tampered.source_arch = "other-arch".into();
        assert!(tampered.validate().is_err());

        let mut bad_signature = capsule.clone();
        bad_signature.signature_hex = "00".repeat(64);
        assert!(bad_signature.validate().is_err());
    }

    #[test]
    fn tension_ticket_fixed_point_hash_and_open_state() {
        let mut t1 = sample_ticket();
        let mut t2 = sample_ticket();

        // ticket_id, claimed_by, and settled_capsule_hash do not alter ticket_hash.
        t2.ticket_id = "ticket-999".into();
        t2.claimed_by = Some("node-nvidia-8gb".into());
        assert_eq!(t1.ticket_hash(), t2.ticket_hash());
        assert!(t1.is_open());
        assert!(!t2.is_open());

        // Settled ticket is also closed.
        t1.settled_capsule_hash = Some(sample_digest(b"settled-capsule"));
        assert!(!t1.is_open());

        // Changing fixed-point milli-energy or organ tags changes ticket_hash.
        let base_hash = sample_ticket().ticket_hash();
        let mut t_energy = sample_ticket();
        t_energy.tension_energy_milli = 8751;
        assert_ne!(t_energy.ticket_hash(), base_hash);

        let mut t_tags = sample_ticket();
        t_tags.required_organ_tags.push("wasm-sandbox".into());
        assert_ne!(t_tags.ticket_hash(), base_hash);
    }

    #[test]
    fn witness_hash_is_deterministic_and_excludes_signature() {
        let cap_hash = sample_capsule().content_hash();
        let mut w1 = sample_witness(&cap_hash, "auditor-alpha", 9500);
        let mut w2 = sample_witness(&cap_hash, "auditor-alpha", 9500);
        w2.signature_hex = "00".repeat(64);

        assert_eq!(w1.witness_hash(), w2.witness_hash());

        w1.sandbox_kind = "qemu".into();
        assert_ne!(w1.witness_hash(), w2.witness_hash());
    }

    #[test]
    fn quorum_rejects_unsigned_or_unverifiable_witnesses() {
        let cap_hash = sample_capsule().content_hash();
        let witnesses = vec![
            sample_witness(&cap_hash, "auditor-1", 9500),
            sample_witness(&cap_hash, "auditor-2", 9600),
            sample_witness(&cap_hash, "auditor-3", 9700),
        ];
        assert_eq!(evaluate_quorum_stage(&witnesses, &cap_hash, 9000), PromotionStage::Canary);
    }

    #[cfg(feature = "sign")]
    #[test]
    fn quorum_stage_requires_three_distinct_auditors_and_rejects_sybil_spam() {
        let cap_hash = sample_capsule().content_hash();
        let other_hash = sample_digest(b"different-capsule");

        // 0 qualifying witnesses -> Canary.
        assert_eq!(evaluate_quorum_stage(&[], &cap_hash, 9000), PromotionStage::Canary);

        // Sybil spam: 5 signed witnesses from the exact same auditor_id -> still only 1 distinct -> Beta.
        let sybil_spam = vec![
            signed_witness(&cap_hash, "sybil-node", 9500),
            signed_witness(&cap_hash, "sybil-node", 9600),
            signed_witness(&cap_hash, "sybil-node", 9700),
            signed_witness(&cap_hash, "sybil-node", 9800),
            signed_witness(&cap_hash, "sybil-node", 10000),
        ];
        assert_eq!(
            evaluate_quorum_stage(&sybil_spam, &cap_hash, 9000),
            PromotionStage::Beta
        );

        // 2 distinct passing auditors + 1 below threshold + 1 mismatched capsule + 1 out-of-range -> Beta.
        let two_auditors = vec![
            signed_witness(&cap_hash, "auditor-1", 9000),
            signed_witness(&cap_hash, "auditor-2", 9500),
            signed_witness(&cap_hash, "auditor-3-low", 8999),
            signed_witness(&other_hash, "auditor-4-wrong-cap", 10000),
            signed_witness(&cap_hash, "auditor-5-overflow", 10001),
        ];
        assert_eq!(
            evaluate_quorum_stage(&two_auditors, &cap_hash, 9000),
            PromotionStage::Beta
        );

        // 3 distinct passing auditors -> Stable.
        let mut three_auditors = two_auditors;
        three_auditors.push(signed_witness(&cap_hash, "auditor-3", 9200));
        assert_eq!(
            evaluate_quorum_stage(&three_auditors, &cap_hash, 9000),
            PromotionStage::Stable
        );

        // Trusted auditor pinning: only listed keys count.
        let trusted = [three_auditors[0].auditor_id.as_str(), three_auditors[1].auditor_id.as_str()];
        assert_eq!(
            evaluate_quorum_stage_trusted(&three_auditors, &cap_hash, 9000, &trusted),
            PromotionStage::Beta
        );
    }
}

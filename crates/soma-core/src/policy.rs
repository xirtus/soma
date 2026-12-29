// SPDX-License-Identifier: Apache-2.0
//! Deterministic promotion policy gate and curiosity ticket verification
//! (`#![no_std]` + `alloc`, zero external dependencies).
//!
//! Enforces fail-closed checks over curiosity tickets, candidate capsule
//! metadata, source domain allowlists, mutation scopes, and simulation verdicts
//! before routing a candidate to [`ApprovalTier::AutoPromote`],
//! [`ApprovalTier::StageAndNotify`], or [`ApprovalTier::RequireHumanSignoff`].

use crate::blake3::hash;
use crate::bundle::{hash_string, is_hash};
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

const DEFAULT_ALLOWED_DOMAINS: [&str; 6] = [
    "github.com",
    "docs.rs",
    "arxiv.org",
    "rust-lang.org",
    "wiki.osdev.org",
    "developer.apple.com",
];

/// Origin classification for a curiosity-driven foraging ticket.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SourceTier {
    Tier1JepaSurprise,
    Tier2EgmUnsettled,
    Tier3TensionSpike,
}

/// Verification mechanism bound to a curiosity ticket or candidate capsule.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VerifierKind {
    CargoTest,
    QemuProbe,
    FormalInvariant,
    SubjectiveText,
}

/// Target state boundary modified by a candidate capsule.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MutationScope {
    Egm16Kb,
    CraftCapsule,
    CrossDomainRules,
    HandbookAxioms,
    SoulMd,
    Tier0Spine,
}

/// Deterministic routing decision emitted by [`PolicyGate::evaluate`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ApprovalTier {
    AutoPromote,
    StageAndNotify,
    RequireHumanSignoff,
}

/// Content-addressed curiosity signal requesting bounded foraging and replay.
#[derive(Debug, Clone, PartialEq)]
pub struct CuriosityTicket {
    pub ticket_id: String,
    pub source_tier: SourceTier,
    pub surprise_score: f32,
    pub subgraph_hash: String,
    pub failure_signature: String,
    pub epoch_id: String,
    pub domain_tags: Vec<String>,
    pub verifier_kind: VerifierKind,
}

impl CuriosityTicket {
    /// Computes the deterministic BLAKE3 ticket identifier over
    /// `(subgraph_hash, failure_signature, epoch_id)` using length-prefixed
    /// framing, formatted as `"blake3:<64-hex>"`.
    pub fn compute_id(subgraph_hash: &str, failure_signature: &str, epoch_id: &str) -> String {
        let mut buf = Vec::new();
        push_str(&mut buf, "soma.curiosity_ticket.id/0.1");
        push_str(&mut buf, subgraph_hash);
        push_str(&mut buf, failure_signature);
        push_str(&mut buf, epoch_id);
        hash_string(&hash(&buf))
    }

    /// Constructs a [`CuriosityTicket`] with its `ticket_id` bound via
    /// [`CuriosityTicket::compute_id`].
    pub fn new(
        source_tier: SourceTier,
        surprise_score: f32,
        subgraph_hash: String,
        failure_signature: String,
        epoch_id: String,
        domain_tags: Vec<String>,
        verifier_kind: VerifierKind,
    ) -> Self {
        let ticket_id = Self::compute_id(&subgraph_hash, &failure_signature, &epoch_id);
        Self {
            ticket_id,
            source_tier,
            surprise_score,
            subgraph_hash,
            failure_signature,
            epoch_id,
            domain_tags,
            verifier_kind,
        }
    }
}

/// Metadata describing a candidate capsule submitted for promotion gating.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CapsuleMetadata {
    pub capsule_hash: String,
    pub source_domain: String,
    pub mutation_scope: MutationScope,
    pub verifier_kind: VerifierKind,
    pub verifier_passed: bool,
    pub compute_minutes: u32,
    pub sanitization_clean: bool,
}

/// Locked-split simulation verdict for a candidate capsule.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SimVerdict {
    pub locked_split_delta_bps: i32,
    pub max_regression_bps: u32,
    pub passed: bool,
}

/// Outcome of [`PolicyGate::evaluate`] with an explanatory reason.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PolicyDecision {
    pub tier: ApprovalTier,
    pub reason: String,
}

/// Subject binding for a simulation verdict: it may only be consumed for the
/// exact ticket and candidate capsule it was produced for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SimBinding<'a> {
    pub ticket_id: &'a str,
    pub capsule_hash: &'a str,
}

/// Fail-closed policy gate governing curiosity-driven promotions.
#[derive(Debug, Clone, PartialEq)]
pub struct PolicyGate {
    pub allowed_domains: Vec<String>,
    pub max_auto_compute_minutes: u32,
    pub min_surprise_for_forage: f32,
}

impl Default for PolicyGate {
    fn default() -> Self {
        Self {
            allowed_domains: DEFAULT_ALLOWED_DOMAINS
                .iter()
                .map(|d| String::from(*d))
                .collect(),
            max_auto_compute_minutes: 15,
            min_surprise_for_forage: 0.25,
        }
    }
}

impl PolicyGate {
    /// Creates a [`PolicyGate`] with default allowlisted domains, compute
    /// budget (`15` minutes), and forage surprise threshold (`0.25`).
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns `true` when `ticket.surprise_score` is finite and meets or
    /// exceeds `min_surprise_for_forage`.
    pub fn should_forage(&self, ticket: &CuriosityTicket) -> bool {
        ticket.surprise_score.is_finite() && ticket.surprise_score >= self.min_surprise_for_forage
    }

    /// Checks whether `domain` is an exact lowercase host match or strict
    /// subdomain match (e.g. `raw.github.com` matches `github.com`, while
    /// `evil-github.com` is rejected).
    pub fn is_domain_allowed(&self, domain: &str) -> bool {
        let host = domain.to_ascii_lowercase();
        if !is_valid_host(&host) {
            return false;
        }

        self.allowed_domains.iter().any(|entry| {
            let allowed = entry.to_ascii_lowercase();
            if !is_valid_host(&allowed) {
                return false;
            }
            if host == allowed {
                return true;
            }
            host.len() > allowed.len()
                && host.ends_with(&allowed)
                && host.as_bytes()[host.len() - allowed.len() - 1] == b'.'
        })
    }

    /// Evaluates `ticket`, `candidate`, and `sim_report` under fail-closed
    /// deterministic rules.
    pub fn evaluate(
        &self,
        ticket: &CuriosityTicket,
        candidate: &CapsuleMetadata,
        sim_report: &SimVerdict,
    ) -> PolicyDecision {
        let expected_id = CuriosityTicket::compute_id(
            &ticket.subgraph_hash,
            &ticket.failure_signature,
            &ticket.epoch_id,
        );
        if ticket.ticket_id != expected_id {
            return signoff("ticket_id mismatch against canonical BLAKE3 digest");
        }
        if !is_hash(&ticket.subgraph_hash) {
            return signoff("ticket subgraph_hash must be a blake3:<64 lowercase hex> digest");
        }
        if !is_hash(&candidate.capsule_hash) {
            return signoff("candidate capsule_hash must be a blake3:<64 lowercase hex> digest");
        }
        if candidate.verifier_kind != ticket.verifier_kind {
            return signoff("candidate verifier_kind does not match the ticket");
        }

        if !candidate.sanitization_clean {
            return signoff("candidate failed deterministic sanitization check");
        }

        if candidate.verifier_kind == VerifierKind::SubjectiveText
            || ticket.verifier_kind == VerifierKind::SubjectiveText
        {
            return signoff("SubjectiveText verifier requires human signoff");
        }

        if !candidate.verifier_passed {
            return signoff("deterministic verifier did not pass");
        }

        if matches!(
            candidate.mutation_scope,
            MutationScope::HandbookAxioms | MutationScope::SoulMd | MutationScope::Tier0Spine
        ) {
            return signoff(format!(
                "restricted mutation scope {:?} requires human signoff",
                candidate.mutation_scope
            ));
        }

        if !self.is_domain_allowed(&candidate.source_domain) {
            return signoff(format!(
                "source domain {:?} is not in the allowlist",
                candidate.source_domain
            ));
        }

        if !sim_report.passed
            || sim_report.max_regression_bps > 0
            || sim_report.locked_split_delta_bps < 0
        {
            return signoff(format!(
                "simulation verdict failed or regressed (passed={}, delta_bps={}, max_regression_bps={})",
                sim_report.passed,
                sim_report.locked_split_delta_bps,
                sim_report.max_regression_bps
            ));
        }

        match candidate.mutation_scope {
            MutationScope::CrossDomainRules => PolicyDecision {
                tier: ApprovalTier::StageAndNotify,
                reason: String::from(
                    "CrossDomainRules staged for review despite passing deterministic checks",
                ),
            },
            MutationScope::Egm16Kb | MutationScope::CraftCapsule => {
                if candidate.compute_minutes > self.max_auto_compute_minutes {
                    PolicyDecision {
                        tier: ApprovalTier::StageAndNotify,
                        reason: format!(
                            "compute_minutes ({}) exceeds max_auto_compute_minutes ({})",
                            candidate.compute_minutes, self.max_auto_compute_minutes
                        ),
                    }
                } else {
                    PolicyDecision {
                        tier: ApprovalTier::AutoPromote,
                        reason: String::from(
                            "all deterministic checks, allowlist, compute bound, and zero-regression verdict satisfied",
                        ),
                    }
                }
            }
            MutationScope::HandbookAxioms | MutationScope::SoulMd | MutationScope::Tier0Spine => {
                signoff("restricted mutation scope requires human signoff")
            }
        }
    }

    /// Evaluates a simulation verdict only when it is bound to the ticket and
    /// candidate capsule; an unbound or mismatched verdict requires signoff.
    pub fn evaluate_bound(
        &self,
        ticket: &CuriosityTicket,
        candidate: &CapsuleMetadata,
        sim_report: &SimVerdict,
        binding: &SimBinding<'_>,
    ) -> PolicyDecision {
        if binding.ticket_id != ticket.ticket_id || binding.capsule_hash != candidate.capsule_hash {
            return signoff("simulation verdict is not bound to this ticket and capsule");
        }
        self.evaluate(ticket, candidate, sim_report)
    }
}

fn signoff(reason: impl Into<String>) -> PolicyDecision {
    PolicyDecision {
        tier: ApprovalTier::RequireHumanSignoff,
        reason: reason.into(),
    }
}

fn is_valid_host(host: &str) -> bool {
    if host.is_empty() || host.starts_with('.') || host.ends_with('.') || host.contains("..") {
        return false;
    }
    host.bytes()
        .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'.' || b == b'-')
}

fn push_str(buf: &mut Vec<u8>, s: &str) {
    let bytes = s.as_bytes();
    buf.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
    buf.extend_from_slice(bytes);
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    fn sample_ticket() -> CuriosityTicket {
        CuriosityTicket::new(
            SourceTier::Tier1JepaSurprise,
            0.72,
            hash_string(&hash(b"subgraph-001")),
            String::from("panic:alignment-mismatch"),
            String::from("epoch-0042"),
            vec![String::from("rust"), String::from("abi")],
            VerifierKind::CargoTest,
        )
    }

    fn sample_candidate() -> CapsuleMetadata {
        CapsuleMetadata {
            capsule_hash: hash_string(&hash(b"capsule-001")),
            source_domain: String::from("docs.rs"),
            mutation_scope: MutationScope::Egm16Kb,
            verifier_kind: VerifierKind::CargoTest,
            verifier_passed: true,
            compute_minutes: 5,
            sanitization_clean: true,
        }
    }

    fn sample_sim_ok() -> SimVerdict {
        SimVerdict {
            locked_split_delta_bps: 12,
            max_regression_bps: 0,
            passed: true,
        }
    }

    #[test]
    fn auto_promote_happy_path() {
        let gate = PolicyGate::default();
        let ticket = sample_ticket();
        let candidate = sample_candidate();
        let sim = SimVerdict {
            locked_split_delta_bps: 0,
            max_regression_bps: 0,
            passed: true,
        };

        let decision = gate.evaluate(&ticket, &candidate, &sim);
        assert_eq!(decision.tier, ApprovalTier::AutoPromote);

        // Subdomain match on allowlisted domain and CraftCapsule scope also auto-promote.
        let mut craft_candidate = sample_candidate();
        craft_candidate.source_domain = String::from("API.DOCS.RS");
        craft_candidate.mutation_scope = MutationScope::CraftCapsule;
        craft_candidate.compute_minutes = 15;
        assert_eq!(
            gate.evaluate(&ticket, &craft_candidate, &sample_sim_ok()).tier,
            ApprovalTier::AutoPromote
        );
    }

    #[test]
    fn stage_and_notify_for_compute_budget_and_cross_domain_rules() {
        let gate = PolicyGate::default();
        let ticket = sample_ticket();
        let sim = sample_sim_ok();

        let mut high_compute = sample_candidate();
        high_compute.compute_minutes = 20;
        assert_eq!(
            gate.evaluate(&ticket, &high_compute, &sim).tier,
            ApprovalTier::StageAndNotify
        );

        let mut cross_domain = sample_candidate();
        cross_domain.mutation_scope = MutationScope::CrossDomainRules;
        cross_domain.compute_minutes = 5;
        assert_eq!(
            gate.evaluate(&ticket, &cross_domain, &sim).tier,
            ApprovalTier::StageAndNotify
        );
    }

    #[test]
    fn require_human_signoff_fail_closed_cases() {
        let gate = PolicyGate::default();
        let ticket = sample_ticket();
        let sim = sample_sim_ok();

        // SubjectiveText on candidate or ticket.
        let mut subj_candidate = sample_candidate();
        subj_candidate.verifier_kind = VerifierKind::SubjectiveText;
        assert_eq!(
            gate.evaluate(&ticket, &subj_candidate, &sim).tier,
            ApprovalTier::RequireHumanSignoff
        );

        let mut subj_ticket = sample_ticket();
        subj_ticket.verifier_kind = VerifierKind::SubjectiveText;
        assert_eq!(
            gate.evaluate(&subj_ticket, &sample_candidate(), &sim).tier,
            ApprovalTier::RequireHumanSignoff
        );

        // Restricted mutation scopes.
        for scope in [
            MutationScope::HandbookAxioms,
            MutationScope::SoulMd,
            MutationScope::Tier0Spine,
        ] {
            let mut c = sample_candidate();
            c.mutation_scope = scope;
            assert_eq!(
                gate.evaluate(&ticket, &c, &sim).tier,
                ApprovalTier::RequireHumanSignoff
            );
        }

        // Domain spoofing rejected; exact and strict subdomains allowed.
        assert!(gate.is_domain_allowed("github.com"));
        assert!(gate.is_domain_allowed("raw.github.com"));
        assert!(!gate.is_domain_allowed("evil-github.com"));
        assert!(!gate.is_domain_allowed(".github.com"));
        assert!(!gate.is_domain_allowed("github.com.evil.org"));

        let mut spoofed = sample_candidate();
        spoofed.source_domain = String::from("evil-github.com");
        assert_eq!(
            gate.evaluate(&ticket, &spoofed, &sim).tier,
            ApprovalTier::RequireHumanSignoff
        );

        // Tampered ticket_id.
        let mut tampered = sample_ticket();
        tampered.ticket_id = hash_string(&hash(b"tampered"));
        assert_eq!(
            gate.evaluate(&tampered, &sample_candidate(), &sim).tier,
            ApprovalTier::RequireHumanSignoff
        );

        // Failed sanitization.
        let mut dirty = sample_candidate();
        dirty.sanitization_clean = false;
        assert_eq!(
            gate.evaluate(&ticket, &dirty, &sim).tier,
            ApprovalTier::RequireHumanSignoff
        );

        // SIM regression.
        let regressed = SimVerdict {
            locked_split_delta_bps: 5,
            max_regression_bps: 10,
            passed: true,
        };
        assert_eq!(
            gate.evaluate(&ticket, &sample_candidate(), &regressed).tier,
            ApprovalTier::RequireHumanSignoff
        );

        let negative_delta = SimVerdict {
            locked_split_delta_bps: -1,
            max_regression_bps: 0,
            passed: true,
        };
        assert_eq!(
            gate.evaluate(&ticket, &sample_candidate(), &negative_delta).tier,
            ApprovalTier::RequireHumanSignoff
        );

        let sim_failed = SimVerdict {
            locked_split_delta_bps: 5,
            max_regression_bps: 0,
            passed: false,
        };
        assert_eq!(
            gate.evaluate(&ticket, &sample_candidate(), &sim_failed).tier,
            ApprovalTier::RequireHumanSignoff
        );

        // Non-passing verifier and invalid capsule hash prefix.
        let mut failed_verifier = sample_candidate();
        failed_verifier.verifier_passed = false;
        assert_eq!(
            gate.evaluate(&ticket, &failed_verifier, &sim).tier,
            ApprovalTier::RequireHumanSignoff
        );

        let mut bad_hash = sample_candidate();
        bad_hash.capsule_hash = String::from("sha256:1234");
        assert_eq!(
            gate.evaluate(&ticket, &bad_hash, &sim).tier,
            ApprovalTier::RequireHumanSignoff
        );

        // Short blake3 digest is rejected too.
        let mut short_hash = sample_candidate();
        short_hash.capsule_hash = String::from("blake3:abcd");
        assert_eq!(
            gate.evaluate(&ticket, &short_hash, &sim).tier,
            ApprovalTier::RequireHumanSignoff
        );
    }

    #[test]
    fn verifier_kind_must_match_and_bound_verdicts_are_enforced() {
        let gate = PolicyGate::default();
        let ticket = sample_ticket();
        let candidate = sample_candidate();
        let sim = sample_sim_ok();

        let mut wrong_verifier = sample_candidate();
        wrong_verifier.verifier_kind = VerifierKind::FormalInvariant;
        assert_eq!(
            gate.evaluate(&ticket, &wrong_verifier, &sim).tier,
            ApprovalTier::RequireHumanSignoff
        );

        let binding = SimBinding { ticket_id: &ticket.ticket_id, capsule_hash: &candidate.capsule_hash };
        assert_eq!(gate.evaluate_bound(&ticket, &candidate, &sim, &binding).tier, ApprovalTier::AutoPromote);

        let wrong_ticket = SimBinding { ticket_id: "another-ticket", capsule_hash: &candidate.capsule_hash };
        assert_eq!(
            gate.evaluate_bound(&ticket, &candidate, &sim, &wrong_ticket).tier,
            ApprovalTier::RequireHumanSignoff
        );

        let wrong_capsule = SimBinding { ticket_id: &ticket.ticket_id, capsule_hash: "blake3:0000000000000000000000000000000000000000000000000000000000000000" };
        assert_eq!(
            gate.evaluate_bound(&ticket, &candidate, &sim, &wrong_capsule).tier,
            ApprovalTier::RequireHumanSignoff
        );
    }
}

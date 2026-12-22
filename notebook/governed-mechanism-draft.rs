// SPDX-License-Identifier: Apache-2.0
//! DRAFT — proposed `crates/soma-core/src/governed.rs`.
//! Formalises the v2 closing test: every mechanism declares its rule,
//! where it is written, who can inspect it, its byte/compute ceiling,
//! and the BLAKE3 receipt that proves it ran. No declaration, no merge.
//!
//! Grounded in existing soma-core: `policy.rs` (deterministic
//! `PolicyGate`, `ApprovalTier`, `MutationScope`), `handbook.rs`
//! (epoch-pinned tree hash), `lineage.rs` (BLAKE3 Merkle root),
//! `strata_pager.rs` (expert demand-paging — note: paging, not lineage
//! lifecycle; lineage strata belong in `lineage.rs` or a new module).

#![allow(dead_code)]

/// Who may inspect a mechanism's rule and receipts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Inspectability {
    /// Anyone with the bundle (default for governance).
    Public,
    /// The owning mind + operator; receipts still hashed publicly.
    OwnerAndOperator,
    /// Interior thought only. Never valid for actions in shared space.
    PrivateInterior,
}

/// Hard resource ceiling. Exceeding it is a deterministic refusal,
/// computed in Rust — never self-reported by a model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Budget {
    pub max_bytes_written_per_epoch: u64,
    pub max_compute_units_per_epoch: u64,
    pub max_resident_bytes: u64,
    /// Curiosity/sleep work additionally binds to SleepGate
    /// thermal/idle envelopes; zero means "idle only".
    pub max_thermal_milliwatts: u32,
}

/// Objective refusal reasons. Closed enum on purpose: a model cannot
/// invent `InvariantRisk` to dodge hard tasks. Semantic concerns route
/// to `ApprovalTier::RequireHumanSignoff` in `policy.rs`, they do not
/// become refusals.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Refusal {
    BudgetExceeded { budget: Budget, requested_bytes: u64 },
    ProvenanceHashMismatch,
    SchemaInvalid,
    QuarantineGateFailed,
    MutationScopeNotPermitted,
    ThermalEnvelopeExceeded,
    ReceiptMissing,
}

/// Receipt proving a governed action ran. Hash-chained into soma-hub;
/// immutable even when the acting mind forgets the episode.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Receipt {
    pub mechanism_id: &'static str,
    pub rule_version_hash: [u8; 32], // BLAKE3 of policy/handbook text
    pub input_hash: [u8; 32],
    pub output_hash: [u8; 32],
    pub bytes_written: u64,
    pub compute_units: u64,
    pub prev_receipt_hash: [u8; 32],
}

/// The five-part test as a trait. Implementing it is the price of merge.
pub trait GovernedMechanism {
    /// 1. What is the rule? Stable ID + versioned rule text hash.
    const MECHANISM_ID: &'static str;
    fn rule_version_hash(&self) -> [u8; 32];

    /// 2. Where is it written? Path in bundle/repo, epoch-pinned.
    fn rule_location(&self) -> &'static str;

    /// 3. Who can inspect it?
    fn inspectability(&self) -> Inspectability;

    /// 4. What does it cost? Declared ceiling, enforced deterministically.
    fn budget(&self) -> Budget;

    /// 5. What receipt proves it ran? Produced on every execution,
    ///    including refusals (a refusal without a receipt did not happen).
    fn execute(&mut self, input_hash: [u8; 32]) -> Result<Receipt, Refusal>;
}

/// Sovereign operator fork: the operator may rotate keys and move
/// forward under new law on their own hardware, but the old-law lineage
/// is preserved intact and auditable — a sibling, never an overwrite.
/// The fork event itself is receipted under both rule versions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SovereignFork {
    pub parent_lineage_root: [u8; 32],
    pub old_rule_version_hash: [u8; 32],
    pub new_rule_version_hash: [u8; 32],
    pub operator_key_fingerprint: [u8; 32],
}

/// Inheritance is pull-only. A retiring lineage publishes cartridges to
/// soma-hub with provenance; heirs query and pull through their own
/// `policy.rs` quarantine gate. Push inheritance is not representable
/// in this schema — toxic inheritance has no encoding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InheritanceOffer {
    pub cartridge_hash: [u8; 32],
    pub provenance_receipt_hash: [u8; 32],
    pub offered_by_lineage_root: [u8; 32],
    // Deliberately no `heir` field: the receiver chooses, not the sender.
}

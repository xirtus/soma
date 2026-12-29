// SPDX-License-Identifier: Apache-2.0
//! Stigmergic Tension Router & Quorum Witness Engine (`soma-hub v2`).
//!
//! Provides two decentralized primitives built on [`soma_core::capsule`]:
//! - [`StigmergicTensionBoard`]: Ant-colony work routing where heterogeneous peers
//!   (e.g., Apple M5 Ultra threads or spare RTX 2080 nodes) atomically claim open
//!   or lease-expired [`TensionTicket`]s weighted by cached `.craft` organ affinity,
//!   with zero central orchestrator.
//! - [`QuorumWitnessTracker`]: Deterministic replay proof-of-improvement ledger
//!   requiring independent multi-auditor quorum before promoting a
//!   [`VerifiedKnowledgeCapsule`] from `Canary` -> `Beta` -> `Stable`.

use std::collections::{HashMap, HashSet};

use anyhow::{anyhow, bail};
use soma_core::capsule::{
    evaluate_quorum_stage, PromotionStage, ReplayWitness, TensionTicket, VerifiedKnowledgeCapsule,
};

/// Maximum valid basis-point score (`100.00%`).
const MAX_PASS_BPS: u32 = 10_000;

/// Lease-tracked slot on a [`StigmergicTensionBoard`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TicketSlot {
    pub ticket: TensionTicket,
    pub claimed_at_ms: Option<u64>,
    pub lease_ms: u64,
}

impl TicketSlot {
    /// Returns `true` when the ticket is unsettled and either unclaimed or past its
    /// deterministic lease deadline at `now_ms`.
    #[inline]
    pub fn is_claimable_at(&self, now_ms: u64) -> bool {
        if self.ticket.settled_capsule_hash.is_some() {
            return false;
        }
        if self.ticket.claimed_by.is_none() {
            return true;
        }
        match self.claimed_at_ms {
            Some(claimed_at) => now_ms >= claimed_at.saturating_add(self.lease_ms),
            None => false,
        }
    }
}

/// Decentralized ant-colony tension routing board with bounded lease recovery.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct StigmergicTensionBoard {
    pub tickets: HashMap<String, TicketSlot>,
}

impl StigmergicTensionBoard {
    /// Create an empty [`StigmergicTensionBoard`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Register a BLAKE3-addressed [`TensionTicket`] onto the board and return its
    /// deterministic `ticket_hash()` key.
    ///
    /// Re-emitting an identical ticket hash preserves any existing slot state
    /// (idempotent decentralized gossip).
    pub fn emit_ticket(&mut self, ticket: TensionTicket) -> String {
        let key = ticket.ticket_hash();
        self.tickets.entry(key.clone()).or_insert(TicketSlot {
            ticket,
            claimed_at_ms: None,
            lease_ms: 0,
        });
        key
    }

    /// Sum `tension_energy_milli` across all unsettled tickets on the board.
    pub fn total_open_tension(&self) -> u64 {
        self.tickets
            .values()
            .filter(|slot| slot.ticket.settled_capsule_hash.is_none())
            .fold(0_u64, |acc, slot| {
                acc.saturating_add(u64::from(slot.ticket.tension_energy_milli))
            })
    }

    /// Score every open or lease-expired ticket by
    /// `score = tension_energy_milli * (1 + tag_overlap_count)`
    /// against `cached_organ_tags`, atomically claim the highest-scoring ticket for
    /// `agent_id` with a bounded `lease_ms`, and return a copy of the claimed ticket.
    ///
    /// Ties are broken deterministically by higher organ tag overlap, higher
    /// `tension_energy_milli`, and finally lexicographically smaller ticket hash.
    pub fn claim_highest_tension(
        &mut self,
        agent_id: &str,
        cached_organ_tags: &[&str],
        now_ms: u64,
        lease_ms: u64,
    ) -> Option<TensionTicket> {
        if agent_id.trim().is_empty() {
            return None;
        }

        let cached: HashSet<&str> = cached_organ_tags.iter().copied().collect();
        let mut best_key: Option<String> = None;
        let mut best_rank: Option<(u64, u64, u32)> = None;

        for (key, slot) in &self.tickets {
            if !slot.is_claimable_at(now_ms) {
                continue;
            }

            let overlap = count_unique_tag_overlap(&slot.ticket.required_organ_tags, &cached);
            let energy = slot.ticket.tension_energy_milli;
            let score = u64::from(energy).saturating_mul(1_u64.saturating_add(overlap));
            let rank = (score, overlap, energy);

            let should_replace = match (&best_rank, &best_key) {
                (None, _) => true,
                (Some(prev_rank), Some(prev_key)) => {
                    rank > *prev_rank || (rank == *prev_rank && key < prev_key)
                }
                (Some(_), None) => true,
            };

            if should_replace {
                best_rank = Some(rank);
                best_key = Some(key.clone());
            }
        }

        let chosen_key = best_key?;
        let slot = self.tickets.get_mut(&chosen_key)?;
        slot.ticket.claimed_by = Some(agent_id.to_owned());
        slot.claimed_at_ms = Some(now_ms);
        slot.lease_ms = lease_ms;
        Some(slot.ticket.clone())
    }

    /// Mark `ticket_id` (either its BLAKE3 `ticket_hash()` key or its `ticket.ticket_id`)
    /// settled with `capsule_hash`, collapsing its `tension_energy_milli` to `0` and
    /// returning the remaining [`Self::total_open_tension`].
    pub fn settle_ticket(&mut self, ticket_id: &str, capsule_hash: &str) -> anyhow::Result<u64> {
        if capsule_hash.trim().is_empty() {
            bail!("capsule_hash must be non-empty");
        }

        let target_key = if self.tickets.contains_key(ticket_id) {
            ticket_id.to_owned()
        } else if !ticket_id.trim().is_empty() {
            let mut matches = self
                .tickets
                .iter()
                .filter(|(_, slot)| slot.ticket.ticket_id == ticket_id)
                .map(|(k, _)| k.clone());
            let first = matches
                .next()
                .ok_or_else(|| anyhow!("unknown tension ticket: {ticket_id}"))?;
            if matches.next().is_some() {
                bail!("ambiguous ticket_id {ticket_id}; pass the BLAKE3 ticket_hash instead");
            }
            first
        } else {
            bail!("unknown tension ticket: {ticket_id}");
        };

        let slot = self
            .tickets
            .get_mut(&target_key)
            .ok_or_else(|| anyhow!("unknown tension ticket: {ticket_id}"))?;

        if let Some(existing) = &slot.ticket.settled_capsule_hash {
            bail!("ticket {target_key} already settled by capsule {existing}");
        }

        slot.ticket.settled_capsule_hash = Some(capsule_hash.to_owned());
        slot.ticket.tension_energy_milli = 0;
        slot.claimed_at_ms = None;
        slot.lease_ms = 0;

        Ok(self.total_open_tension())
    }
}

/// Count unique required organ tags present in `cached`.
fn count_unique_tag_overlap(required_tags: &[String], cached: &HashSet<&str>) -> u64 {
    let mut seen: HashSet<&str> = HashSet::with_capacity(required_tags.len());
    let mut count = 0_u64;
    for tag in required_tags {
        let s = tag.as_str();
        if seen.insert(s) && cached.contains(s) {
            count = count.saturating_add(1);
        }
    }
    count
}

/// Deterministic replay proof-of-improvement quorum tracker for `soma-hub v2`.
///
/// Capsules enter at [`PromotionStage::Canary`], advance to [`PromotionStage::Beta`]
/// on 1-2 independent qualifying witnesses, and reach [`PromotionStage::Stable`]
/// once at least 3 distinct auditors deterministically reproduce the receipt at or
/// above `min_pass_bps`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct QuorumWitnessTracker {
    pub capsules: HashMap<String, VerifiedKnowledgeCapsule>,
    pub witnesses: HashMap<String, Vec<ReplayWitness>>,
}

impl QuorumWitnessTracker {
    /// Create an empty [`QuorumWitnessTracker`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Validate `capsule` fail-closed and index it by `capsule.content_hash()`.
    pub fn submit_capsule(&mut self, capsule: VerifiedKnowledgeCapsule) -> anyhow::Result<String> {
        capsule.validate().map_err(|err| anyhow!(err))?;
        let hash = capsule.content_hash();
        self.capsules.entry(hash.clone()).or_insert(capsule);
        self.witnesses.entry(hash.clone()).or_default();
        Ok(hash)
    }

    /// Verify the target capsule exists, reject duplicate submissions from the same
    /// `auditor_id` (anti-Sybil), record the witness, and return the updated
    /// [`PromotionStage`].
    pub fn submit_witness(
        &mut self,
        witness: ReplayWitness,
        min_pass_bps: u32,
    ) -> anyhow::Result<PromotionStage> {
        if !self.capsules.contains_key(&witness.capsule_hash) {
            bail!("unknown capsule hash: {}", witness.capsule_hash);
        }

        let auditor = witness.auditor_id.trim();
        if auditor.is_empty() {
            bail!("witness auditor_id must be non-empty");
        }
        if witness.reproduced_pass_bps > MAX_PASS_BPS {
            bail!(
                "reproduced_pass_bps {} exceeds maximum {}",
                witness.reproduced_pass_bps,
                MAX_PASS_BPS
            );
        }

        let capsule_hash = witness.capsule_hash.clone();
        let list = self.witnesses.entry(capsule_hash.clone()).or_default();
        if list
            .iter()
            .any(|existing| existing.auditor_id.trim() == auditor)
        {
            bail!(
                "duplicate replay witness from auditor {:?} for capsule {}",
                witness.auditor_id,
                capsule_hash
            );
        }

        list.push(witness);
        Ok(evaluate_quorum_stage(list, &capsule_hash, min_pass_bps))
    }

    /// Compute the current [`PromotionStage`] for `capsule_hash` at threshold
    /// `min_pass_bps`.
    pub fn stage_of(&self, capsule_hash: &str, min_pass_bps: u32) -> PromotionStage {
        match self.witnesses.get(capsule_hash) {
            Some(list) => evaluate_quorum_stage(list, capsule_hash, min_pass_bps),
            None => PromotionStage::Canary,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use soma_core::blake3::hash;
    use soma_core::bundle::hash_string;
    use soma_core::capsule::{CAPSULE_SCHEMA, TENSION_TICKET_SCHEMA, TraceProof};
    use soma_core::sig;

    fn digest(label: &[u8]) -> String {
        hash_string(&hash(label))
    }

    fn fixture_key(label: &str) -> [u8; 32] {
        hash(format!("stigmergy-test-key-{label}").as_bytes())
    }

    fn fixture_public_key_id(label: &str) -> (String, [u8; 32]) {
        let private = fixture_key(label);
        let public = sig::public_key(&private);
        (format!("ed25519:{}", sig::hex(&public)), private)
    }

    fn make_ticket(
        id: &str,
        domain: &str,
        energy_milli: u32,
        tags: &[&str],
    ) -> TensionTicket {
        TensionTicket {
            schema: TENSION_TICKET_SCHEMA.into(),
            ticket_id: id.into(),
            domain: domain.into(),
            subgraph_hash: digest(format!("subgraph-{id}").as_bytes()),
            failure_hash: digest(format!("failure-{id}").as_bytes()),
            tension_energy_milli: energy_milli,
            required_organ_tags: tags.iter().map(|t| (*t).to_owned()).collect(),
            claimed_by: None,
            settled_capsule_hash: None,
        }
    }

    fn make_capsule(id: &str) -> VerifiedKnowledgeCapsule {
        let (publisher_key, private) = fixture_public_key_id("publisher-m5-ultra");
        let mut capsule = VerifiedKnowledgeCapsule {
            schema: CAPSULE_SCHEMA.into(),
            capsule_id: id.into(),
            source_arch: "apple-m5-ultra".into(),
            egm_16kb_hash: digest(format!("egm-{id}").as_bytes()),
            handbook_rules: vec!["never dereference unaligned mmio register".into()],
            verified_traces: vec![TraceProof {
                input_hash: digest(b"input-mmio"),
                trace_hash: digest(b"trace-mmio"),
                verdict_passed: true,
                suite_id: "mmio_deterministic_v1".into(),
            }],
            publisher_key,
            signature_hex: String::new(),
        };
        capsule.signature_hex = sig::hex(&sig::sign(
            &private,
            capsule.content_hash().as_bytes(),
        ));
        capsule
    }

    fn make_witness(capsule_hash: &str, auditor_label: &str, pass_bps: u32) -> ReplayWitness {
        let (auditor_id, private) = fixture_public_key_id(&format!("auditor-{auditor_label}"));
        let mut witness = ReplayWitness {
            capsule_hash: capsule_hash.into(),
            auditor_id,
            hardware_profile: "nvidia-rtx-2080-8gb".into(),
            sandbox_kind: "wasm".into(),
            reproduced_pass_bps: pass_bps,
            receipt_hash: digest(format!("receipt-{auditor_label}-{pass_bps}").as_bytes()),
            signature_hex: String::new(),
        };
        witness.signature_hex = sig::hex(&sig::sign(&private, witness.witness_hash().as_bytes()));
        witness
    }

    #[test]
    fn stigmergic_board_routes_mmio_by_organ_affinity_and_settles() {
        let mut board = StigmergicTensionBoard::new();

        // Emit a higher-base-energy unrelated ticket and an mmio/rust ticket.
        // For an agent with ["mmio", "rust"]:
        // - unrelated scores 1200 * (1 + 0) = 1200
        // - mmio/rust scores 1000 * (1 + 2) = 3000
        let unrelated = make_ticket("t-cuda", "cuda.ptx", 1200, &["cuda", "ptx"]);
        let mmio = make_ticket("t-mmio", "kernel.mmio", 1000, &["mmio", "rust"]);

        let unrelated_key = board.emit_ticket(unrelated);
        let mmio_key = board.emit_ticket(mmio);
        assert!(mmio_key.starts_with("blake3:"));
        assert_eq!(board.total_open_tension(), 2200);

        // Agent with cached ["mmio", "rust"] organs pulls the mmio ticket over the
        // higher-energy unrelated ticket.
        let claimed = board
            .claim_highest_tension("m5-ultra-thread-0", &["mmio", "rust"], 1_000, 500)
            .expect("mmio ticket should be claimed");
        assert_eq!(claimed.ticket_id, "t-mmio");
        assert_eq!(claimed.claimed_by.as_deref(), Some("m5-ultra-thread-0"));

        // An unrelated agent calling before lease expiry gets the remaining open ticket,
        // NOT the actively leased mmio ticket.
        let other_claimed = board
            .claim_highest_tension("rtx-2080-peer-1", &["python", "sql"], 1_200, 500)
            .expect("unrelated open ticket should be claimed");
        assert_eq!(other_claimed.ticket_id, "t-cuda");

        // Before lease expiry (t = 1499 < 1000 + 500), no open/expired tickets remain.
        assert!(board
            .claim_highest_tension("m5-ultra-thread-1", &["mmio", "rust"], 1_499, 500)
            .is_none());

        // Once leases expire (t = 1500 >= 1000 + 500), the mmio agent reclaims the
        // mmio ticket over the unrelated agent's ticket.
        let reclaimed = board
            .claim_highest_tension("m5-ultra-thread-1", &["mmio", "rust"], 1_500, 500)
            .expect("expired mmio lease should be reclaimable");
        assert_eq!(reclaimed.ticket_id, "t-mmio");
        assert_eq!(reclaimed.claimed_by.as_deref(), Some("m5-ultra-thread-1"));

        // Settling both tickets collapses total_open_tension() cleanly to 0.
        let remaining_after_mmio = board
            .settle_ticket(&mmio_key, &digest(b"capsule-mmio"))
            .expect("settle mmio");
        assert_eq!(remaining_after_mmio, 1200);

        let remaining_after_all = board
            .settle_ticket(&unrelated_key, &digest(b"capsule-cuda"))
            .expect("settle cuda");
        assert_eq!(remaining_after_all, 0);
        assert_eq!(board.total_open_tension(), 0);
    }

    #[test]
    fn stigmergic_board_prioritizes_organ_matching_agent_over_unrelated_on_single_ticket() {
        let mut board = StigmergicTensionBoard::new();
        let mmio = make_ticket("t-mmio-only", "kernel.mmio", 900, &["mmio"]);
        let key = board.emit_ticket(mmio);

        // Two tickets with equal base energy: one matches ["mmio", "rust"], one does not.
        let sql = make_ticket("t-sql", "db.sql", 900, &["sql"]);
        let _sql_key = board.emit_ticket(sql);

        // Unrelated agent with ["cuda"] sees score 900 on both (tie broken deterministically),
        // whereas ["mmio", "rust"] agent scores 1800 on mmio vs 900 on sql and always pulls mmio.
        let mmio_claim = board
            .claim_highest_tension("m5-mmio-worker", &["mmio", "rust"], 100, 1_000)
            .expect("should claim mmio");
        assert_eq!(mmio_claim.ticket_id, "t-mmio-only");

        let remaining = board
            .settle_ticket(&key, &digest(b"cap-mmio-only"))
            .expect("settle mmio");
        assert_eq!(remaining, 900);
    }

    #[test]
    fn quorum_tracker_requires_three_distinct_auditors_and_rejects_duplicate_spam() {
        let mut tracker = QuorumWitnessTracker::new();
        let capsule = make_capsule("cap-mmio-001");
        let cap_hash = tracker
            .submit_capsule(capsule)
            .expect("valid capsule should index");
        assert_eq!(tracker.stage_of(&cap_hash, 9_000), PromotionStage::Canary);

        // First independent auditor -> Beta.
        let stage_1 = tracker
            .submit_witness(make_witness(&cap_hash, "peer-rtx2080-a", 9_500), 9_000)
            .expect("first auditor accepted");
        assert_eq!(stage_1, PromotionStage::Beta);

        // Duplicate replay spam from the same auditor must be rejected (anti-Sybil).
        let dup_err = tracker
            .submit_witness(make_witness(&cap_hash, "peer-rtx2080-a", 10_000), 9_000)
            .expect_err("duplicate auditor must be rejected");
        assert!(dup_err.to_string().contains("duplicate replay witness"));
        assert_eq!(tracker.stage_of(&cap_hash, 9_000), PromotionStage::Beta);

        // Second independent auditor -> still Beta.
        let stage_2 = tracker
            .submit_witness(make_witness(&cap_hash, "peer-m5-b", 9_200), 9_000)
            .expect("second auditor accepted");
        assert_eq!(stage_2, PromotionStage::Beta);

        // An auditor below min_pass_bps does not advance stage to Stable.
        let stage_low = tracker
            .submit_witness(make_witness(&cap_hash, "peer-low-score", 8_999), 9_000)
            .expect("low-score witness recorded without advancing quorum");
        assert_eq!(stage_low, PromotionStage::Beta);

        // Third distinct qualifying auditor -> Stable!
        let stage_3 = tracker
            .submit_witness(make_witness(&cap_hash, "peer-epyc-c", 9_800), 9_000)
            .expect("third qualifying auditor promotes to Stable");
        assert_eq!(stage_3, PromotionStage::Stable);
        assert_eq!(tracker.stage_of(&cap_hash, 9_000), PromotionStage::Stable);
    }

    #[test]
    fn quorum_tracker_rejects_unknown_capsule_and_invalid_capsule() {
        let mut tracker = QuorumWitnessTracker::new();

        let mut bad_capsule = make_capsule("cap-bad");
        bad_capsule.verified_traces.clear();
        assert!(tracker.submit_capsule(bad_capsule).is_err());

        let unknown_hash = digest(b"nonexistent-capsule");
        assert_eq!(
            tracker.stage_of(&unknown_hash, 9_000),
            PromotionStage::Canary
        );
        assert!(tracker
            .submit_witness(make_witness(&unknown_hash, "auditor-1", 9_500), 9_000)
            .is_err());
    }
}

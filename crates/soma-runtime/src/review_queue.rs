// SPDX-License-Identifier: Apache-2.0
//! Bounded ReviewQueue and staging pipeline for autonomous curiosity foraging.
//!
//! Routes candidate capsules evaluated by [`soma_core::policy::PolicyGate`] into:
//! - Immediate atomic epoch promotion (`AutoPromote`)
//! - Ready-for-review staging (`StageAndNotify` -> `.soma/staging/ready/<dir>/`)
//! - Human signoff staging (`RequireHumanSignoff` -> `.soma/staging/pending_approval/<dir>/`)
//!
//! Enforces fail-closed BLAKE3 integrity verification of `capsule.json`,
//! immutable `epochs/epoch_NNNN.toml` creation, atomic `write-temp -> rename`
//! flips of `manifest.toml`, `REPORT.md` logging, and negative refutation
//! recording in `sim_refutations.jsonl`.

use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};
use soma_core::blake3;
use soma_core::bundle::{content_hash, hash_bytes, hash_string};
use soma_core::host::now;
use soma_core::policy::{
    ApprovalTier, CapsuleMetadata, CuriosityTicket, MutationScope, PolicyDecision, PolicyGate,
    SimVerdict, SourceTier, VerifierKind,
};
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use toml::Value as TomlValue;

/// Provenance and sanitization telemetry persisted alongside a staged capsule.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StagedProvenance {
    pub source_urls: Vec<String>,
    pub sandbox_log: String,
    pub sanitization_clean: bool,
    pub stripped_lines: usize,
    pub blast_radius: String,
}

/// Summary record returned by [`ReviewQueue::list_staged`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StagedCandidateSummary {
    pub capsule_hash: String,
    pub queue: String,
    pub source_urls: Vec<String>,
    pub surprise_score: f32,
    pub sim_delta_bps: i32,
    pub blast_radius: String,
    pub verifier_passed: bool,
    pub reason: String,
}

/// Result returned by [`ReviewQueue::route_candidate`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RouteOutcome {
    pub decision: PolicyDecision,
    pub promoted_epoch: Option<String>,
    pub staged_dir: Option<PathBuf>,
}

/// JSON record appended to `.soma/sim_refutations.jsonl` when a staged candidate
/// is rejected so `AutoTensionMiner` avoids re-foraging the same pattern.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SimRefutationRecord {
    pub ts: String,
    pub capsule_hash: String,
    pub ticket_id: String,
    pub subgraph_hash: String,
    pub failure_signature: String,
    pub base_epoch_id: String,
    pub source_domain: String,
    pub source_urls: Vec<String>,
    pub mutation_scope: String,
    pub surprise_score: f32,
    pub sim_delta_bps: i32,
    pub queue: String,
    pub rejection_reason: String,
}

/// Internal serialized representation stored in `sim_verdict.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct StoredSimVerdict {
    pub capsule_hash: String,
    pub ticket_id: String,
    pub source_tier: String,
    pub surprise_score: f32,
    pub subgraph_hash: String,
    pub failure_signature: String,
    pub base_epoch_id: String,
    pub domain_tags: Vec<String>,
    pub source_domain: String,
    pub mutation_scope: String,
    pub verifier_kind: String,
    pub verifier_passed: bool,
    pub compute_minutes: u32,
    pub locked_split_delta_bps: i32,
    pub max_regression_bps: u32,
    pub passed: bool,
    pub decision_tier: String,
    pub reason: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum QueueKind {
    PendingApproval,
    Ready,
}

impl QueueKind {
    fn as_str(self) -> &'static str {
        match self {
            Self::PendingApproval => "pending_approval",
            Self::Ready => "ready",
        }
    }
}

struct StagedLocator {
    queue: QueueKind,
    dir_name: String,
    dir_path: PathBuf,
    verdict: StoredSimVerdict,
}

struct PromotionContext<'a> {
    capsule_hash: &'a str,
    capsule_bytes: &'a [u8],
    ticket_id: &'a str,
    source_tier: &'a str,
    surprise_score: f32,
    source_domain: &'a str,
    mutation_scope: &'a str,
    verifier_kind: &'a str,
    verifier_passed: bool,
    sim_delta_bps: i32,
    max_regression_bps: u32,
    source_urls: &'a [String],
    blast_radius: &'a str,
    approval_mode: &'a str,
    reason: &'a str,
    staged_dir: Option<&'a Path>,
}

/// Manages `.soma/staging/` queues, atomic epoch promotion, and refutation logging.
#[derive(Debug, Clone)]
pub struct ReviewQueue {
    bundle_root: PathBuf,
}

impl ReviewQueue {
    /// Construct a [`ReviewQueue`] rooted at a `.soma` bundle directory.
    pub fn new(bundle_root: impl Into<PathBuf>) -> Self {
        Self {
            bundle_root: bundle_root.into(),
        }
    }

    /// Return the `.soma` bundle root path.
    pub fn bundle_root(&self) -> &Path {
        &self.bundle_root
    }

    fn staging_root(&self) -> PathBuf {
        self.bundle_root.join("staging")
    }

    fn queue_dir(&self, queue: QueueKind) -> PathBuf {
        self.staging_root().join(queue.as_str())
    }

    /// Evaluate `ticket`, `meta`, and `sim` through `gate` and deterministically
    /// either promote atomically or stage into `ready/` or `pending_approval/`.
    #[allow(clippy::too_many_arguments)]
    pub fn route_candidate(
        &self,
        gate: &PolicyGate,
        ticket: &CuriosityTicket,
        meta: &CapsuleMetadata,
        sim: &SimVerdict,
        capsule_json: &str,
        provenance: &StagedProvenance,
        diff_summary: &str,
    ) -> Result<RouteOutcome> {
        let decision = gate.evaluate(ticket, meta, sim);

        match decision.tier {
            ApprovalTier::AutoPromote => {
                verify_capsule_digest(&meta.capsule_hash, capsule_json.as_bytes())?;
                let ctx = PromotionContext {
                    capsule_hash: &meta.capsule_hash,
                    capsule_bytes: capsule_json.as_bytes(),
                    ticket_id: &ticket.ticket_id,
                    source_tier: source_tier_str(ticket.source_tier),
                    surprise_score: ticket.surprise_score,
                    source_domain: &meta.source_domain,
                    mutation_scope: mutation_scope_str(meta.mutation_scope),
                    verifier_kind: verifier_kind_str(meta.verifier_kind),
                    verifier_passed: meta.verifier_passed,
                    sim_delta_bps: sim.locked_split_delta_bps,
                    max_regression_bps: sim.max_regression_bps,
                    source_urls: &provenance.source_urls,
                    blast_radius: &provenance.blast_radius,
                    approval_mode: "AutoPromote",
                    reason: &decision.reason,
                    staged_dir: None,
                };
                let epoch_id = self.promote_epoch_atomic(&ctx)?;
                Ok(RouteOutcome {
                    decision,
                    promoted_epoch: Some(epoch_id),
                    staged_dir: None,
                })
            }
            ApprovalTier::StageAndNotify => {
                let dir = self.stage_to_queue(
                    QueueKind::Ready,
                    ticket,
                    meta,
                    sim,
                    &decision,
                    capsule_json,
                    provenance,
                    diff_summary,
                )?;
                Ok(RouteOutcome {
                    decision,
                    promoted_epoch: None,
                    staged_dir: Some(dir),
                })
            }
            ApprovalTier::RequireHumanSignoff => {
                let dir = self.stage_to_queue(
                    QueueKind::PendingApproval,
                    ticket,
                    meta,
                    sim,
                    &decision,
                    capsule_json,
                    provenance,
                    diff_summary,
                )?;
                Ok(RouteOutcome {
                    decision,
                    promoted_epoch: None,
                    staged_dir: Some(dir),
                })
            }
        }
    }

    /// List all candidates currently staged in `pending_approval/` and `ready/`.
    pub fn list_staged(&self) -> Result<Vec<StagedCandidateSummary>> {
        let mut summaries = Vec::new();
        for queue in [QueueKind::PendingApproval, QueueKind::Ready] {
            let qdir = self.queue_dir(queue);
            if !qdir.exists() {
                continue;
            }
            for entry in fs::read_dir(&qdir)
                .with_context(|| format!("failed to read staging queue {}", qdir.display()))?
            {
                let entry = entry?;
                let file_name = entry.file_name();
                let name = file_name.to_string_lossy();
                if name.starts_with('.') || !entry.file_type()?.is_dir() {
                    continue;
                }
                let cand_dir = entry.path();
                let verdict = read_stored_verdict(&cand_dir)?;
                let prov = read_provenance(&cand_dir)?;
                summaries.push(StagedCandidateSummary {
                    capsule_hash: verdict.capsule_hash,
                    queue: queue.as_str().to_string(),
                    source_urls: prov.source_urls,
                    surprise_score: verdict.surprise_score,
                    sim_delta_bps: verdict.locked_split_delta_bps,
                    blast_radius: prov.blast_radius,
                    verifier_passed: verdict.verifier_passed,
                    reason: verdict.reason,
                });
            }
        }

        summaries.sort_by(|a, b| {
            a.queue
                .cmp(&b.queue)
                .then_with(|| a.capsule_hash.cmp(&b.capsule_hash))
        });
        Ok(summaries)
    }

    /// Return a formatted inspection report containing diff summary, verdict,
    /// integrity check status, and provenance for `capsule_id`.
    pub fn inspect_staged(&self, capsule_id: &str) -> Result<String> {
        let loc = self.locate_staged(capsule_id)?;
        let prov = read_provenance(&loc.dir_path)?;
        let diff_path = loc.dir_path.join("diff_summary.md");
        let diff = fs::read_to_string(&diff_path)
            .with_context(|| format!("failed to read {}", diff_path.display()))?;
        let capsule_path = loc.dir_path.join("capsule.json");
        let capsule_bytes = fs::read(&capsule_path)
            .with_context(|| format!("failed to read {}", capsule_path.display()))?;
        let actual_hash = hash_bytes(&capsule_bytes);
        let integrity = if actual_hash == loc.verdict.capsule_hash
            && check_dir_hash_binding(&loc.dir_name, &actual_hash).is_ok()
        {
            format!("VERIFIED ({actual_hash})")
        } else {
            format!(
                "MISMATCH (expected={}, actual={actual_hash})",
                loc.verdict.capsule_hash
            )
        };

        let urls = if prov.source_urls.is_empty() {
            "(none)".to_string()
        } else {
            prov.source_urls.join(", ")
        };

        Ok(format!(
            "=== Staged Capsule Inspection ===\n\
             Queue:              {}\n\
             Staged Dir:         {}\n\
             Capsule Hash:       {}\n\
             BLAKE3 Integrity:   {}\n\
             Decision Tier:      {}\n\
             Decision Reason:    {}\n\
             Ticket ID:          {}\n\
             Source Tier:        {}\n\
             Surprise Score:     {:.4}\n\
             Subgraph Hash:      {}\n\
             Failure Signature:  {}\n\
             Base Epoch:         {}\n\
             Mutation Scope:     {}\n\
             Verifier:           {} (passed={}, compute_minutes={})\n\
             SIM Verdict:        passed={} delta_bps={} max_regression_bps={}\n\
             Source Domain:      {}\n\
             Source URLs:        {}\n\
             Sanitization Clean: {} (stripped_lines={})\n\
             Blast Radius:       {}\n\
             \n--- Sandbox Log ---\n{}\n\
             \n--- Diff Summary ---\n{}\n",
            loc.queue.as_str(),
            loc.dir_path.display(),
            loc.verdict.capsule_hash,
            integrity,
            loc.verdict.decision_tier,
            loc.verdict.reason,
            loc.verdict.ticket_id,
            loc.verdict.source_tier,
            loc.verdict.surprise_score,
            loc.verdict.subgraph_hash,
            loc.verdict.failure_signature,
            loc.verdict.base_epoch_id,
            loc.verdict.mutation_scope,
            loc.verdict.verifier_kind,
            loc.verdict.verifier_passed,
            loc.verdict.compute_minutes,
            loc.verdict.passed,
            loc.verdict.locked_split_delta_bps,
            loc.verdict.max_regression_bps,
            loc.verdict.source_domain,
            urls,
            prov.sanitization_clean,
            prov.stripped_lines,
            prov.blast_radius,
            prov.sandbox_log.trim_end(),
            diff.trim_end(),
        ))
    }

    /// Locate a staged candidate, verify BLAKE3 integrity of `capsule.json`
    /// fail-closed, atomically promote a new immutable `epochs/epoch_NNNN.toml`,
    /// flip `manifest.toml` via `write-temp -> rename`, log to `REPORT.md`,
    /// remove the staged directory, and return the new `epoch_id`.
    pub fn approve_staged(&self, capsule_id: &str) -> Result<String> {
        let loc = self.locate_staged(capsule_id)?;
        let capsule_path = loc.dir_path.join("capsule.json");
        let capsule_bytes = fs::read(&capsule_path)
            .with_context(|| format!("failed to read {}", capsule_path.display()))?;

        verify_capsule_digest(&loc.verdict.capsule_hash, &capsule_bytes)?;
        check_dir_hash_binding(&loc.dir_name, &loc.verdict.capsule_hash)?;

        let prov = read_provenance(&loc.dir_path)?;
        let ctx = PromotionContext {
            capsule_hash: &loc.verdict.capsule_hash,
            capsule_bytes: &capsule_bytes,
            ticket_id: &loc.verdict.ticket_id,
            source_tier: &loc.verdict.source_tier,
            surprise_score: loc.verdict.surprise_score,
            source_domain: &loc.verdict.source_domain,
            mutation_scope: &loc.verdict.mutation_scope,
            verifier_kind: &loc.verdict.verifier_kind,
            verifier_passed: loc.verdict.verifier_passed,
            sim_delta_bps: loc.verdict.locked_split_delta_bps,
            max_regression_bps: loc.verdict.max_regression_bps,
            source_urls: &prov.source_urls,
            blast_radius: &prov.blast_radius,
            approval_mode: "HumanApproved",
            reason: &loc.verdict.reason,
            staged_dir: Some(&loc.dir_path),
        };

        let epoch_id = self.promote_epoch_atomic(&ctx)?;
        fs::remove_dir_all(&loc.dir_path).with_context(|| {
            format!(
                "promoted {epoch_id} but failed to remove staged dir {}",
                loc.dir_path.display()
            )
        })?;
        Ok(epoch_id)
    }

    /// Append a negative refutation trace line to `.soma/sim_refutations.jsonl`
    /// and remove the staged candidate directory.
    pub fn reject_staged(&self, capsule_id: &str, reason: &str) -> Result<()> {
        let trimmed_reason = reason.trim();
        if trimmed_reason.is_empty() {
            bail!("rejection reason must be non-empty");
        }
        let loc = self.locate_staged(capsule_id)?;
        let prov = read_provenance(&loc.dir_path)?;

        let record = SimRefutationRecord {
            ts: now(),
            capsule_hash: loc.verdict.capsule_hash,
            ticket_id: loc.verdict.ticket_id,
            subgraph_hash: loc.verdict.subgraph_hash,
            failure_signature: loc.verdict.failure_signature,
            base_epoch_id: loc.verdict.base_epoch_id,
            source_domain: loc.verdict.source_domain,
            source_urls: prov.source_urls,
            mutation_scope: loc.verdict.mutation_scope,
            surprise_score: loc.verdict.surprise_score,
            sim_delta_bps: loc.verdict.locked_split_delta_bps,
            queue: loc.queue.as_str().to_string(),
            rejection_reason: trimmed_reason.to_string(),
        };

        let mut line = serde_json::to_string(&record)
            .context("failed to serialize sim refutation record")?;
        line.push('\n');

        let refutations_path = self.bundle_root.join("sim_refutations.jsonl");
        append_durable(&refutations_path, line.as_bytes())?;

        fs::remove_dir_all(&loc.dir_path).with_context(|| {
            format!(
                "failed to remove rejected staged dir {}",
                loc.dir_path.display()
            )
        })?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn stage_to_queue(
        &self,
        queue: QueueKind,
        ticket: &CuriosityTicket,
        meta: &CapsuleMetadata,
        sim: &SimVerdict,
        decision: &PolicyDecision,
        capsule_json: &str,
        provenance: &StagedProvenance,
        diff_summary: &str,
    ) -> Result<PathBuf> {
        let dir_name = sanitized_dir_name(&meta.capsule_hash)?;
        let qdir = self.queue_dir(queue);
        fs::create_dir_all(&qdir)
            .with_context(|| format!("failed to create queue dir {}", qdir.display()))?;

        let target_dir = qdir.join(&dir_name);
        if target_dir.exists() {
            bail!(
                "candidate {} is already staged at {}",
                meta.capsule_hash,
                target_dir.display()
            );
        }

        let tmp_dir = qdir.join(format!(".tmp_{dir_name}_{}", soma_core::host::new_id()));
        fs::create_dir_all(&tmp_dir)
            .with_context(|| format!("failed to create temp staging dir {}", tmp_dir.display()))?;

        let write_result = (|| -> Result<()> {
            let stored = StoredSimVerdict {
                capsule_hash: meta.capsule_hash.clone(),
                ticket_id: ticket.ticket_id.clone(),
                source_tier: source_tier_str(ticket.source_tier).to_string(),
                surprise_score: ticket.surprise_score,
                subgraph_hash: ticket.subgraph_hash.clone(),
                failure_signature: ticket.failure_signature.clone(),
                base_epoch_id: ticket.epoch_id.clone(),
                domain_tags: ticket.domain_tags.clone(),
                source_domain: meta.source_domain.clone(),
                mutation_scope: mutation_scope_str(meta.mutation_scope).to_string(),
                verifier_kind: verifier_kind_str(meta.verifier_kind).to_string(),
                verifier_passed: meta.verifier_passed,
                compute_minutes: meta.compute_minutes,
                locked_split_delta_bps: sim.locked_split_delta_bps,
                max_regression_bps: sim.max_regression_bps,
                passed: sim.passed,
                decision_tier: approval_tier_str(decision.tier).to_string(),
                reason: decision.reason.clone(),
            };

            let verdict_bytes = serde_json::to_vec_pretty(&stored)?;
            let prov_bytes = serde_json::to_vec_pretty(provenance)?;

            write_synced_file(&tmp_dir.join("capsule.json"), capsule_json.as_bytes())?;
            write_synced_file(&tmp_dir.join("sim_verdict.json"), &verdict_bytes)?;
            write_synced_file(&tmp_dir.join("provenance.json"), &prov_bytes)?;
            write_synced_file(&tmp_dir.join("diff_summary.md"), diff_summary.as_bytes())?;

            fs::rename(&tmp_dir, &target_dir).with_context(|| {
                format!(
                    "failed to atomically move {} to {}",
                    tmp_dir.display(),
                    target_dir.display()
                )
            })?;
            Ok(())
        })();

        if let Err(err) = write_result {
            let _ = fs::remove_dir_all(&tmp_dir);
            return Err(err);
        }

        Ok(target_dir)
    }

    fn locate_staged(&self, capsule_id: &str) -> Result<StagedLocator> {
        let query = capsule_id.trim();
        if query.is_empty()
            || query.contains('/')
            || query.contains('\\')
            || query.contains("..")
            || query.contains('\0')
        {
            bail!("invalid staged capsule identifier: {capsule_id:?}");
        }

        let query_norm = query.replace(':', "_");
        let query_hex = query
            .strip_prefix("blake3:")
            .or_else(|| query.strip_prefix("blake3_"))
            .unwrap_or(query);

        let mut exact_matches = Vec::new();
        let mut prefix_matches = Vec::new();

        for queue in [QueueKind::PendingApproval, QueueKind::Ready] {
            let qdir = self.queue_dir(queue);
            if !qdir.exists() {
                continue;
            }
            for entry in fs::read_dir(&qdir)
                .with_context(|| format!("failed to read queue {}", qdir.display()))?
            {
                let entry = entry?;
                let dir_name = entry.file_name().to_string_lossy().to_string();
                if dir_name.starts_with('.') || !entry.file_type()?.is_dir() {
                    continue;
                }
                let dir_path = entry.path();
                let verdict = read_stored_verdict(&dir_path)?;
                let stored_hex = verdict
                    .capsule_hash
                    .strip_prefix("blake3:")
                    .unwrap_or(&verdict.capsule_hash);

                let is_exact = dir_name == query
                    || dir_name == query_norm
                    || verdict.capsule_hash == query
                    || stored_hex == query_hex;

                if is_exact {
                    exact_matches.push(StagedLocator {
                        queue,
                        dir_name,
                        dir_path,
                        verdict,
                    });
                } else if query_hex.len() >= 6 && stored_hex.starts_with(query_hex) {
                    prefix_matches.push(StagedLocator {
                        queue,
                        dir_name,
                        dir_path,
                        verdict,
                    });
                }
            }
        }

        if exact_matches.len() == 1 {
            return Ok(exact_matches.remove(0));
        }
        if exact_matches.len() > 1 {
            bail!("ambiguous staged capsule identifier {capsule_id:?}");
        }
        if prefix_matches.len() == 1 {
            return Ok(prefix_matches.remove(0));
        }
        if prefix_matches.len() > 1 {
            bail!("ambiguous staged capsule prefix {capsule_id:?}");
        }
        bail!("staged capsule {capsule_id:?} not found in pending_approval or ready queues")
    }

    fn promote_epoch_atomic(&self, ctx: &PromotionContext<'_>) -> Result<String> {
        verify_capsule_digest(ctx.capsule_hash, ctx.capsule_bytes)?;

        self.with_bundle_lock(|| {
            let epochs_dir = self.bundle_root.join("epochs");
            fs::create_dir_all(&epochs_dir)
                .with_context(|| format!("failed to create {}", epochs_dir.display()))?;

            let manifest_path = self.bundle_root.join("manifest.toml");
            let manifest_doc: Option<TomlValue> = if manifest_path.is_file() {
                let raw = fs::read_to_string(&manifest_path)
                    .with_context(|| format!("failed to read {}", manifest_path.display()))?;
                Some(
                    toml::from_str(&raw)
                        .with_context(|| format!("failed to parse {}", manifest_path.display()))?,
                )
            } else {
                None
            };

            let bundle_name = manifest_doc
                .as_ref()
                .and_then(|d| d.get("bundle"))
                .and_then(|v| v.as_str())
                .unwrap_or("soma")
                .to_string();

            let active_num = manifest_doc
                .as_ref()
                .and_then(extract_active_epoch_num);

            let max_existing = find_max_epoch_num(&epochs_dir)?;
            let next_num = match (active_num, max_existing) {
                (Some(a), Some(m)) => a.max(m) + 1,
                (Some(a), None) => a + 1,
                (None, Some(m)) => m + 1,
                (None, None) => 1,
            };

            let parent_info = active_num
                .or(max_existing)
                .map(|p| load_parent_epoch_info(&epochs_dir, p, manifest_doc.as_ref()))
                .transpose()?;

            let ts = now();
            let epoch_id = format!("epoch_{next_num:04}");
            let epoch_path = epochs_dir.join(format!("{epoch_id}.toml"));
            if epoch_path.exists() {
                bail!(
                    "refusing to overwrite existing immutable epoch {}",
                    epoch_path.display()
                );
            }

            // Persist the verified capsule payload into the bundle before the epoch
            // references it (and before approve_staged deletes the staging dir).
            let capsule_rel_path = self.install_capsule_artifact(ctx)?;

            let epoch_toml = build_epoch_toml(
                next_num,
                parent_info.as_ref(),
                &ts,
                ctx,
                &capsule_rel_path,
            )?;

            let epoch_hash = compute_epoch_doc_hash(&epoch_toml);

            // 1. Atomically create immutable epochs/epoch_NNNN.toml via write-temp -> rename.
            atomic_write_new(&epoch_path, epoch_toml.as_bytes())?;

            // 2. Atomically flip manifest.toml via write-temp -> rename (< 1 ms rollback preserved).
            let manifest_toml = build_manifest_toml(
                &bundle_name,
                next_num,
                &epoch_hash,
                parent_info.as_ref().map(|p| p.epoch_num),
                &ts,
            )?;
            atomic_write_replace(&manifest_path, manifest_toml.as_bytes())?;

            // 3. Append journal line (best-effort durable audit compatible with soma-core::epoch).
            let journal_path = epochs_dir.join("journal.jsonl");
            let journal_line = serde_json::json!({
                "ts": ts,
                "action": "promote",
                "to": next_num,
                "from": parent_info.as_ref().map(|p| p.epoch_num),
                "reason": format!("{} {}", ctx.approval_mode, ctx.capsule_hash),
            });
            let mut jbytes = serde_json::to_string(&journal_line)?;
            jbytes.push('\n');
            append_durable(&journal_path, jbytes.as_bytes())?;

            // 4. Append structured entry to REPORT.md.
            self.append_report_entry(&epoch_id, parent_info.as_ref(), &ts, ctx)?;

            Ok(epoch_id)
        })
    }

    /// Copy the approved capsule payload (plus staged verdict metadata if present)
    /// into `<bundle_root>/capsules/<sanitized_hash>/`, verifying the capsule
    /// digest fail-closed. Returns the bundle-relative directory path.
    fn install_capsule_artifact(&self, ctx: &PromotionContext<'_>) -> Result<String> {
        let dir_name = sanitized_dir_name(ctx.capsule_hash)?;
        let rel_path = format!("capsules/{dir_name}");
        let target_dir = self.bundle_root.join(&rel_path);
        if target_dir.exists() {
            let existing = fs::read(target_dir.join("capsule.json")).with_context(|| {
                format!(
                    "capsule artifact {} exists but capsule.json is unreadable",
                    target_dir.display()
                )
            })?;
            verify_capsule_digest(ctx.capsule_hash, &existing)?;
            return Ok(rel_path);
        }

        let capsules_root = self.bundle_root.join("capsules");
        fs::create_dir_all(&capsules_root).with_context(|| {
            format!("failed to create capsule store {}", capsules_root.display())
        })?;
        let tmp_dir = capsules_root.join(format!(
            ".tmp_{dir_name}_{}",
            soma_core::host::new_id()
        ));
        fs::create_dir_all(&tmp_dir)
            .with_context(|| format!("failed to create {}", tmp_dir.display()))?;

        let install_result = (|| -> Result<()> {
            write_synced_file(&tmp_dir.join("capsule.json"), ctx.capsule_bytes)?;
            if let Some(staged_dir) = ctx.staged_dir {
                for name in ["sim_verdict.json", "provenance.json", "diff_summary.md"] {
                    let src = staged_dir.join(name);
                    if !src.is_file() {
                        continue;
                    }
                    let meta = fs::metadata(&src)?;
                    if meta.len() > 16 * 1024 * 1024 {
                        bail!("staged file {} exceeds 16 MiB", src.display());
                    }
                    let bytes = fs::read(&src)
                        .with_context(|| format!("failed to read {}", src.display()))?;
                    write_synced_file(&tmp_dir.join(name), &bytes)?;
                }
            }
            fs::rename(&tmp_dir, &target_dir).with_context(|| {
                format!(
                    "failed to atomically install capsule artifact {} -> {}",
                    tmp_dir.display(),
                    target_dir.display()
                )
            })?;
            Ok(())
        })();
        if let Err(err) = install_result {
            let _ = fs::remove_dir_all(&tmp_dir);
            return Err(err);
        }
        Ok(rel_path)
    }

    fn append_report_entry(
        &self,
        epoch_id: &str,
        parent: Option<&ParentEpochInfo>,
        ts: &str,
        ctx: &PromotionContext<'_>,
    ) -> Result<()> {
        let report_path = self.bundle_root.join("REPORT.md");
        let needs_header = !report_path.exists()
            || fs::metadata(&report_path)
                .map(|m| m.len() == 0)
                .unwrap_or(true);

        let parent_str = parent
            .map(|p| format!("epoch_{:04}", p.epoch_num))
            .unwrap_or_else(|| "none".to_string());
        let urls_str = if ctx.source_urls.is_empty() {
            "none".to_string()
        } else {
            ctx.source_urls.join(", ")
        };

        let mut buf = String::new();
        if needs_header {
            buf.push_str("# SOMA Autonomous Foraging & Promotion Report\n\n");
        }
        buf.push_str(&format!(
            "## {epoch_id} ({})\n\
             - **Timestamp:** `{ts}`\n\
             - **Parent Epoch:** `{parent_str}`\n\
             - **Capsule Hash:** `{}`\n\
             - **Ticket ID:** `{}` (`{}` | surprise={:.3})\n\
             - **Mutation Scope:** `{}`\n\
             - **Verifier:** `{}` (passed=`{}`)\n\
             - **SIM Verdict:** `delta_bps={}`, `max_regression_bps={}`\n\
             - **Source Domain:** `{}` | **URLs:** {}\n\
             - **Blast Radius:** {}\n\
             - **Reason:** {}\n\n",
            ctx.approval_mode,
            ctx.capsule_hash,
            ctx.ticket_id,
            ctx.source_tier,
            ctx.surprise_score,
            ctx.mutation_scope,
            ctx.verifier_kind,
            ctx.verifier_passed,
            ctx.sim_delta_bps,
            ctx.max_regression_bps,
            ctx.source_domain,
            urls_str,
            ctx.blast_radius,
            ctx.reason,
        ));

        append_durable(&report_path, buf.as_bytes())
    }

    fn with_bundle_lock<T>(&self, f: impl FnOnce() -> Result<T>) -> Result<T> {
        fs::create_dir_all(&self.bundle_root)
            .with_context(|| format!("failed to create bundle root {}", self.bundle_root.display()))?;
        let lock_path = self.bundle_root.join(".lock");
        let lock_file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&lock_path)
            .with_context(|| format!("failed to open bundle lock {}", lock_path.display()))?;
        match lock_file.lock() {
            Ok(()) => {
                let res = f();
                let _ = lock_file.unlock();
                res
            }
            Err(e) if e.kind() == std::io::ErrorKind::Unsupported => f(),
            Err(e) => Err(e).context("failed to acquire bundle .lock"),
        }
    }
}

struct ParentEpochInfo {
    epoch_num: u64,
    epoch_hash: String,
    spine_model_id: String,
    spine_hash: String,
    spine_quantization: Option<String>,
    crafts: Option<TomlValue>,
    handbooks: Option<TomlValue>,
    scores: Option<TomlValue>,
    capsules: Option<TomlValue>,
    ext: Option<TomlValue>,
}

fn extract_active_epoch_num(manifest: &TomlValue) -> Option<u64> {
    if let Some(val) = manifest.get("active").and_then(|a| a.get("epoch")) {
        return parse_epoch_val(val);
    }
    if let Some(val) = manifest.get("active_epoch") {
        return parse_epoch_val(val);
    }
    None
}

fn parse_epoch_val(val: &TomlValue) -> Option<u64> {
    if let Some(n) = val.as_integer() {
        return u64::try_from(n).ok();
    }
    if let Some(s) = val.as_str() {
        let trimmed = s.trim().strip_suffix(".toml").unwrap_or(s.trim());
        let digits = trimmed.strip_prefix("epoch_").unwrap_or(trimmed);
        return digits.parse::<u64>().ok();
    }
    None
}

fn find_max_epoch_num(epochs_dir: &Path) -> Result<Option<u64>> {
    if !epochs_dir.exists() {
        return Ok(None);
    }
    let mut max_num: Option<u64> = None;
    for entry in fs::read_dir(epochs_dir)
        .with_context(|| format!("failed to read {}", epochs_dir.display()))?
    {
        let entry = entry?;
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if let Some(digits) = name
            .strip_prefix("epoch_")
            .and_then(|s| s.strip_suffix(".toml"))
        {
            if digits.len() >= 4 && digits.bytes().all(|c| c.is_ascii_digit()) {
                if let Ok(n) = digits.parse::<u64>() {
                    max_num = Some(max_num.map_or(n, |cur| cur.max(n)));
                }
            }
        }
    }
    Ok(max_num)
}

fn load_parent_epoch_info(
    epochs_dir: &Path,
    parent_num: u64,
    manifest_doc: Option<&TomlValue>,
) -> Result<ParentEpochInfo> {
    let parent_file = epochs_dir.join(format!("epoch_{parent_num:04}.toml"));
    let mut spine_model_id = "soma/spine".to_string();
    let mut spine_hash = format!("blake3:{:064x}", 0u8);
    let mut spine_quantization = None;
    let mut crafts = None;
    let mut handbooks = None;
    let mut scores = None;
    let mut capsules = None;
    let mut ext = None;
    let mut epoch_hash = manifest_doc
        .and_then(|d| d.get("active_epoch_hash"))
        .and_then(|v| v.as_str())
        .map(String::from);

    if parent_file.is_file() {
        let raw = fs::read_to_string(&parent_file)
            .with_context(|| format!("failed to read {}", parent_file.display()))?;
        epoch_hash = Some(compute_epoch_doc_hash(&raw));

        if let Ok(doc) = toml::from_str::<TomlValue>(&raw) {
            if let Some(spine) = doc.get("spine") {
                if let Some(id) = spine.get("model_id").and_then(|v| v.as_str()) {
                    spine_model_id = id.to_string();
                }
                if let Some(h) = spine.get("hash").and_then(|v| v.as_str()) {
                    spine_hash = h.to_string();
                }
                if let Some(q) = spine.get("quantization").and_then(|v| v.as_str()) {
                    spine_quantization = Some(q.to_string());
                }
            } else if let Some(h) = doc.get("spine_hash").and_then(|v| v.as_str()) {
                spine_hash = h.to_string();
            }
            crafts = doc.get("crafts").cloned();
            handbooks = doc.get("handbooks").cloned();
            scores = doc.get("scores").cloned();
            ext = doc.get("ext").cloned();
            capsules = doc
                .get("ext")
                .and_then(|e| e.get("capsules"))
                .cloned()
                .or_else(|| doc.get("capsules").cloned());
        }
    }

    Ok(ParentEpochInfo {
        epoch_num: parent_num,
        epoch_hash: epoch_hash.unwrap_or_else(|| format!("blake3:{:064x}", 0u8)),
        spine_model_id,
        spine_hash,
        spine_quantization,
        crafts,
        handbooks,
        scores,
        capsules,
        ext,
    })
}

fn compute_epoch_doc_hash(raw_toml: &str) -> String {
    if let Ok(val) = soma_core::toml::parse(raw_toml) {
        if let Ok(h) = content_hash(&val) {
            return h;
        }
    }
    hash_bytes(raw_toml.as_bytes())
}

fn build_epoch_toml(
    epoch_num: u64,
    parent: Option<&ParentEpochInfo>,
    ts: &str,
    ctx: &PromotionContext<'_>,
    capsule_rel_path: &str,
) -> Result<String> {
    let mut root = toml::map::Map::new();
    root.insert(
        "schema".into(),
        TomlValue::String("soma.epoch/0.1".to_string()),
    );
    root.insert(
        "epoch".into(),
        TomlValue::Integer(i64::try_from(epoch_num).context("epoch number overflow")?),
    );

    if let Some(p) = parent {
        root.insert(
            "parent".into(),
            TomlValue::Integer(i64::try_from(p.epoch_num).context("parent epoch overflow")?),
        );
        root.insert(
            "parent_hash".into(),
            TomlValue::String(p.epoch_hash.clone()),
        );
    }

    root.insert("created_at".into(), TomlValue::String(ts.to_string()));
    root.insert(
        "reason".into(),
        TomlValue::String(format!(
            "{}: {} ({})",
            ctx.approval_mode, ctx.capsule_hash, ctx.mutation_scope
        )),
    );

    let mut spine = toml::map::Map::new();
    if let Some(p) = parent {
        spine.insert(
            "model_id".into(),
            TomlValue::String(p.spine_model_id.clone()),
        );
        spine.insert("hash".into(), TomlValue::String(p.spine_hash.clone()));
        if let Some(q) = &p.spine_quantization {
            spine.insert("quantization".into(), TomlValue::String(q.clone()));
        }
        if let Some(crafts) = &p.crafts {
            root.insert("crafts".into(), crafts.clone());
        }
        if let Some(handbooks) = &p.handbooks {
            root.insert("handbooks".into(), handbooks.clone());
        }
        if let Some(scores) = &p.scores {
            root.insert("scores".into(), scores.clone());
        }
    } else {
        spine.insert(
            "model_id".into(),
            TomlValue::String("soma/spine".to_string()),
        );
        spine.insert(
            "hash".into(),
            TomlValue::String(format!("blake3:{:064x}", 0u8)),
        );
    }
    root.insert("spine".into(), TomlValue::Table(spine));

    // Carry forward installed capsule references and register the newly promoted
    // capsule payload under the schema-allowed `ext` table so epochs are
    // self-describing and contract-valid.
    let mut ext_table = parent
        .and_then(|p| p.ext.as_ref())
        .and_then(|v| v.as_table())
        .cloned()
        .unwrap_or_default();
    let mut capsules: Vec<TomlValue> = parent
        .and_then(|p| p.capsules.as_ref())
        .or_else(|| ext_table.get("capsules"))
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();
    let already_registered = capsules.iter().any(|entry| {
        entry.get("hash").and_then(|v| v.as_str()) == Some(ctx.capsule_hash)
    });
    if !already_registered {
        let mut capsule_entry = toml::map::Map::new();
        capsule_entry.insert(
            "hash".into(),
            TomlValue::String(ctx.capsule_hash.to_string()),
        );
        capsule_entry.insert(
            "path".into(),
            TomlValue::String(capsule_rel_path.to_string()),
        );
        capsule_entry.insert(
            "artifact".into(),
            TomlValue::String("capsule.json".to_string()),
        );
        capsule_entry.insert(
            "mutation_scope".into(),
            TomlValue::String(ctx.mutation_scope.to_string()),
        );
        capsules.push(TomlValue::Table(capsule_entry));
    }
    ext_table.insert("capsules".into(), TomlValue::Array(capsules));
    root.insert("ext".into(), TomlValue::Table(ext_table));

    toml::to_string_pretty(&TomlValue::Table(root)).context("failed to serialize epoch TOML")
}

fn build_manifest_toml(
    bundle_name: &str,
    active_epoch: u64,
    active_epoch_hash: &str,
    previous_epoch: Option<u64>,
    ts: &str,
) -> Result<String> {
    let mut root = toml::map::Map::new();
    root.insert(
        "schema".into(),
        TomlValue::String("soma.manifest/0.1".to_string()),
    );
    root.insert("bundle".into(), TomlValue::String(bundle_name.to_string()));
    root.insert(
        "active_epoch".into(),
        TomlValue::Integer(i64::try_from(active_epoch).context("active_epoch overflow")?),
    );
    root.insert(
        "active_epoch_hash".into(),
        TomlValue::String(active_epoch_hash.to_string()),
    );
    if let Some(prev) = previous_epoch {
        root.insert(
            "previous_epoch".into(),
            TomlValue::Integer(i64::try_from(prev).context("previous_epoch overflow")?),
        );
    }
    root.insert("updated_at".into(), TomlValue::String(ts.to_string()));

    toml::to_string_pretty(&TomlValue::Table(root)).context("failed to serialize manifest TOML")
}

fn verify_capsule_digest(expected_hash: &str, capsule_bytes: &[u8]) -> Result<()> {
    let Some(hex) = expected_hash.strip_prefix("blake3:") else {
        bail!(
            "fail-closed integrity check: capsule_hash {expected_hash:?} missing blake3: prefix"
        );
    };
    if hex.len() != 64 || !hex.bytes().all(|c| matches!(c, b'0'..=b'9' | b'a'..=b'f')) {
        bail!("fail-closed integrity check: malformed blake3 digest {expected_hash:?}");
    }
    let actual_hash = hash_string(&blake3::hash(capsule_bytes));
    if actual_hash != expected_hash {
        bail!(
            "fail-closed BLAKE3 integrity mismatch on capsule.json: expected {expected_hash}, computed {actual_hash}"
        );
    }
    Ok(())
}

fn check_dir_hash_binding(dir_name: &str, expected_hash: &str) -> Result<()> {
    let expected_dir = sanitized_dir_name(expected_hash)?;
    if dir_name != expected_dir {
        bail!(
            "fail-closed directory binding mismatch: dir={dir_name:?} does not match expected={expected_dir:?}"
        );
    }
    Ok(())
}

fn sanitized_dir_name(capsule_hash: &str) -> Result<String> {
    let trimmed = capsule_hash.trim();
    if trimmed.is_empty() {
        bail!("capsule_hash cannot be empty");
    }
    let replaced = trimmed.replace(':', "_");
    if replaced.len() > 128
        || replaced.starts_with('.')
        || replaced.contains("..")
        || !replaced
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
    {
        bail!("capsule_hash {capsule_hash:?} cannot be mapped to a bounded directory name");
    }
    Ok(replaced)
}

fn read_stored_verdict(dir: &Path) -> Result<StoredSimVerdict> {
    let path = dir.join("sim_verdict.json");
    let raw = fs::read(&path).with_context(|| format!("failed to read {}", path.display()))?;
    serde_json::from_slice(&raw).with_context(|| format!("failed to parse {}", path.display()))
}

fn read_provenance(dir: &Path) -> Result<StagedProvenance> {
    let path = dir.join("provenance.json");
    let raw = fs::read(&path).with_context(|| format!("failed to read {}", path.display()))?;
    serde_json::from_slice(&raw).with_context(|| format!("failed to parse {}", path.display()))
}

fn write_synced_file(path: &Path, bytes: &[u8]) -> Result<()> {
    let mut f = File::create(path)
        .with_context(|| format!("failed to create {}", path.display()))?;
    f.write_all(bytes)
        .with_context(|| format!("failed to write {}", path.display()))?;
    f.sync_all()
        .with_context(|| format!("failed to sync {}", path.display()))?;
    Ok(())
}

fn atomic_write_new(path: &Path, bytes: &[u8]) -> Result<()> {
    if path.exists() {
        bail!("destination {} already exists", path.display());
    }
    atomic_write_replace(path, bytes)
}

fn atomic_write_replace(path: &Path, bytes: &[u8]) -> Result<()> {
    let parent = path
        .parent()
        .ok_or_else(|| anyhow!("path {} has no parent directory", path.display()))?;
    fs::create_dir_all(parent)
        .with_context(|| format!("failed to create {}", parent.display()))?;
    let name = path
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| anyhow!("path {} has invalid file name", path.display()))?;
    let tmp = parent.join(format!(".{name}.{}.tmp", soma_core::host::new_id()));
    let write_res = (|| -> Result<()> {
        write_synced_file(&tmp, bytes)?;
        fs::rename(&tmp, path).with_context(|| {
            format!(
                "failed to atomically rename {} -> {}",
                tmp.display(),
                path.display()
            )
        })?;
        Ok(())
    })();
    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp);
        return Err(err);
    }
    if let Ok(dir_handle) = File::open(parent) {
        let _ = dir_handle.sync_all();
    }
    Ok(())
}

fn append_durable(path: &Path, bytes: &[u8]) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .with_context(|| format!("failed to create {}", parent.display()))?;
    }
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .with_context(|| format!("failed to open {} for append", path.display()))?;
    let locked = match file.lock() {
        Ok(()) => true,
        Err(e) if e.kind() == std::io::ErrorKind::Unsupported => false,
        Err(e) => return Err(e).with_context(|| format!("failed to lock {}", path.display())),
    };
    let write_res = file
        .write_all(bytes)
        .and_then(|_| file.sync_all())
        .with_context(|| format!("failed to append {}", path.display()));
    if locked {
        let _ = file.unlock();
    }
    write_res?;
    Ok(())
}

fn source_tier_str(tier: SourceTier) -> &'static str {
    match tier {
        SourceTier::Tier1JepaSurprise => "Tier1JepaSurprise",
        SourceTier::Tier2EgmUnsettled => "Tier2EgmUnsettled",
        SourceTier::Tier3TensionSpike => "Tier3TensionSpike",
    }
}

fn verifier_kind_str(kind: VerifierKind) -> &'static str {
    match kind {
        VerifierKind::CargoTest => "CargoTest",
        VerifierKind::QemuProbe => "QemuProbe",
        VerifierKind::FormalInvariant => "FormalInvariant",
        VerifierKind::SubjectiveText => "SubjectiveText",
    }
}

fn mutation_scope_str(scope: MutationScope) -> &'static str {
    match scope {
        MutationScope::Egm16Kb => "Egm16Kb",
        MutationScope::CraftCapsule => "CraftCapsule",
        MutationScope::CrossDomainRules => "CrossDomainRules",
        MutationScope::HandbookAxioms => "HandbookAxioms",
        MutationScope::SoulMd => "SoulMd",
        MutationScope::Tier0Spine => "Tier0Spine",
    }
}

fn approval_tier_str(tier: ApprovalTier) -> &'static str {
    match tier {
        ApprovalTier::AutoPromote => "AutoPromote",
        ApprovalTier::StageAndNotify => "StageAndNotify",
        ApprovalTier::RequireHumanSignoff => "RequireHumanSignoff",
    }
}

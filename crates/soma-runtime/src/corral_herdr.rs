// SPDX-License-Identifier: Apache-2.0
//! Herdr Agent Lifecycle Telemetry, Corral P1-P4 Priority Queue, OS-Level Atomic
//! Epoch Lock, Single-Pass Cross-Model Review, and ADR-to-`.handbook` Crystallizer.
//!
//! Coordinates multi-agent execution without race conditions or unbounded loops:
//! - [`HerdrRegistry`]: Tracks live agent lifecycle states and emits deterministic
//!   JSON snapshots for Vegavis and `bb` workspace plugins.
//! - [`CorralPriorityQueue`]: Strictly orders [`CuriosityTicket`]s and
//!   `pending_approval/` capsules by `(priority ASC, surprise_score DESC, id ASC)`.
//! - [`EpochFileLock`]: Exclusive OS-level `manifest.lock` using `create_new(true)`,
//!   configurable stale-lock expiry, and deterministic `Drop` cleanup.
//! - [`CrossModelReviewer`]: Single-pass deduplicated review across two distinct
//!   model spines (`kimi-k3.1` + `soma-spine-9b`), rejecting self-review and
//!   marking orthogonal agreement with `consensus: true`.
//! - [`ingest_adrs_to_handbook`]: Parses `<adr_dir>/*.md` architectural invariants
//!   into BLAKE3-verified `.handbook` TOML rule tables.

use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};
use soma_core::blake3;
use soma_core::bundle::hash_string;
use soma_core::policy::CuriosityTicket;
use std::collections::{BTreeMap, HashSet};
use std::fs::{self, OpenOptions};
use std::io::{ErrorKind, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use crate::review_queue::{ReviewQueue, StagedCandidateSummary};

static LOCK_TOKEN_SEQ: AtomicU64 = AtomicU64::new(1);

// ---------------------------------------------------------------------------
// 1. Herdr Agent Lifecycle Telemetry
// ---------------------------------------------------------------------------

/// Bounded lifecycle state of an autonomous Herdr agent.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AgentLifecycleState {
    Running,
    Foraging,
    Verifying,
    BlockedOnReview,
    Crystallized,
    Idle,
    Done,
}

impl AgentLifecycleState {
    /// All lifecycle variants in canonical declaration order.
    pub const ALL: [AgentLifecycleState; 7] = [
        Self::Running,
        Self::Foraging,
        Self::Verifying,
        Self::BlockedOnReview,
        Self::Crystallized,
        Self::Idle,
        Self::Done,
    ];

    /// Canonical `snake_case` state name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Running => "running",
            Self::Foraging => "foraging",
            Self::Verifying => "verifying",
            Self::BlockedOnReview => "blocked_on_review",
            Self::Crystallized => "crystallized",
            Self::Idle => "idle",
            Self::Done => "done",
        }
    }
}

/// Telemetry record for a single agent registered in [`HerdrRegistry`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentStatusEntry {
    pub agent_id: String,
    pub role: String,
    pub state: AgentLifecycleState,
    pub current_task: Option<String>,
    pub updated_at_ms: u64,
}

/// Deterministic JSON snapshot payload consumed by Vegavis & `bb` workspace plugins.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HerdrSnapshot {
    pub schema: String,
    pub total_agents: usize,
    pub counts_by_state: BTreeMap<AgentLifecycleState, usize>,
    pub agents: Vec<AgentStatusEntry>,
}

/// Registry tracking live Herdr agent lifecycle states keyed deterministically by `agent_id`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct HerdrRegistry {
    entries: BTreeMap<String, AgentStatusEntry>,
}

impl HerdrRegistry {
    /// Create an empty [`HerdrRegistry`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Insert or update telemetry for `agent_id`, returning the previous entry if present.
    pub fn upsert(
        &mut self,
        agent_id: impl Into<String>,
        role: impl Into<String>,
        state: AgentLifecycleState,
        current_task: Option<String>,
        updated_at_ms: u64,
    ) -> Option<AgentStatusEntry> {
        let agent_id = agent_id.into();
        let entry = AgentStatusEntry {
            agent_id: agent_id.clone(),
            role: role.into(),
            state,
            current_task,
            updated_at_ms,
        };
        self.entries.insert(agent_id, entry)
    }

    /// Retrieve telemetry for a specific `agent_id`.
    pub fn get(&self, agent_id: &str) -> Option<&AgentStatusEntry> {
        self.entries.get(agent_id)
    }

    /// Remove an agent entry from the registry.
    pub fn remove(&mut self, agent_id: &str) -> Option<AgentStatusEntry> {
        self.entries.remove(agent_id)
    }

    /// Number of tracked agents.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` when no agents are registered.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Count how many tracked agents currently occupy `state`.
    pub fn count_by_state(&self, state: AgentLifecycleState) -> usize {
        self.entries
            .values()
            .filter(|entry| entry.state == state)
            .count()
    }

    /// Return deterministic counts for every [`AgentLifecycleState`] variant.
    pub fn counts_by_state(&self) -> BTreeMap<AgentLifecycleState, usize> {
        let mut counts = BTreeMap::new();
        for state in AgentLifecycleState::ALL {
            counts.insert(state, 0);
        }
        for entry in self.entries.values() {
            *counts.entry(entry.state).or_insert(0) += 1;
        }
        counts
    }

    /// Build a structured [`HerdrSnapshot`] ordered by `agent_id`.
    pub fn to_snapshot(&self) -> HerdrSnapshot {
        HerdrSnapshot {
            schema: "soma.herdr_snapshot/0.1".to_string(),
            total_agents: self.entries.len(),
            counts_by_state: self.counts_by_state(),
            agents: self.entries.values().cloned().collect(),
        }
    }

    /// Render a deterministic pretty-printed JSON snapshot for Vegavis & `bb` plugins.
    pub fn to_json_snapshot(&self) -> Result<String> {
        serde_json::to_string_pretty(&self.to_snapshot())
            .context("failed to serialize HerdrRegistry JSON snapshot")
    }
}

// ---------------------------------------------------------------------------
// 2. Corral P1-P4 Priority Queue
// ---------------------------------------------------------------------------

/// Strictly ordered priority tier for Corral work items (`P1Critical` highest urgency).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum TicketPriority {
    P1Critical = 1,
    P2High = 2,
    P3Normal = 3,
    P4Background = 4,
}

impl TicketPriority {
    /// Numeric priority tier (`1..=4`).
    pub const fn as_u8(self) -> u8 {
        self as u8
    }
}

/// Payload carried inside a [`PrioritizedItem`].
#[derive(Debug, Clone, PartialEq)]
pub enum CorralPayload {
    CuriosityTicket(CuriosityTicket),
    PendingApprovalCapsule {
        capsule_hash: String,
        staged_dir: Option<PathBuf>,
        sim_delta_bps: i32,
        blast_radius: String,
        verifier_passed: bool,
        reason: String,
    },
}

/// Work item scheduled in [`CorralPriorityQueue`].
#[derive(Debug, Clone, PartialEq)]
pub struct PrioritizedItem {
    pub id: String,
    pub priority: TicketPriority,
    pub surprise_score: f32,
    pub payload: CorralPayload,
}

impl PrioritizedItem {
    /// Wrap a [`CuriosityTicket`] with an explicit [`TicketPriority`].
    pub fn from_ticket(priority: TicketPriority, ticket: CuriosityTicket) -> Self {
        Self {
            id: ticket.ticket_id.clone(),
            priority,
            surprise_score: ticket.surprise_score,
            payload: CorralPayload::CuriosityTicket(ticket),
        }
    }

    /// Wrap a `pending_approval/` capsule summary into a [`PrioritizedItem`].
    #[allow(clippy::too_many_arguments)]
    pub fn from_pending_approval(
        priority: TicketPriority,
        capsule_hash: impl Into<String>,
        surprise_score: f32,
        staged_dir: Option<PathBuf>,
        sim_delta_bps: i32,
        blast_radius: impl Into<String>,
        verifier_passed: bool,
        reason: impl Into<String>,
    ) -> Self {
        let capsule_hash = capsule_hash.into();
        Self {
            id: capsule_hash.clone(),
            priority,
            surprise_score,
            payload: CorralPayload::PendingApprovalCapsule {
                capsule_hash,
                staged_dir,
                sim_delta_bps,
                blast_radius: blast_radius.into(),
                verifier_passed,
                reason: reason.into(),
            },
        }
    }
}

#[inline]
fn normalized_surprise(score: f32) -> f32 {
    if score.is_nan() {
        f32::NEG_INFINITY
    } else {
        score
    }
}

fn compare_corral_items(a: &PrioritizedItem, b: &PrioritizedItem) -> std::cmp::Ordering {
    a.priority
        .cmp(&b.priority)
        .then_with(|| {
            normalized_surprise(b.surprise_score).total_cmp(&normalized_surprise(a.surprise_score))
        })
        .then_with(|| a.id.cmp(&b.id))
}

/// Priority queue ranking [`CuriosityTicket`]s and `pending_approval/` capsules
/// strictly by `(priority ASC, surprise_score DESC, id ASC)`.
#[derive(Debug, Clone, Default)]
pub struct CorralPriorityQueue {
    items: Vec<PrioritizedItem>,
}

impl CorralPriorityQueue {
    /// Create an empty [`CorralPriorityQueue`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Push a [`PrioritizedItem`] and maintain strict `(priority ASC, surprise_score DESC, id ASC)` order.
    pub fn push(&mut self, item: PrioritizedItem) {
        self.items.push(item);
        self.items.sort_by(compare_corral_items);
    }

    /// Push a [`CuriosityTicket`] at `priority`.
    pub fn push_ticket(&mut self, priority: TicketPriority, ticket: CuriosityTicket) {
        self.push(PrioritizedItem::from_ticket(priority, ticket));
    }

    /// Push a `pending_approval/` candidate capsule at `priority`.
    #[allow(clippy::too_many_arguments)]
    pub fn push_pending_approval(
        &mut self,
        priority: TicketPriority,
        capsule_hash: impl Into<String>,
        surprise_score: f32,
        staged_dir: Option<PathBuf>,
        sim_delta_bps: i32,
        blast_radius: impl Into<String>,
        verifier_passed: bool,
        reason: impl Into<String>,
    ) {
        self.push(PrioritizedItem::from_pending_approval(
            priority,
            capsule_hash,
            surprise_score,
            staged_dir,
            sim_delta_bps,
            blast_radius,
            verifier_passed,
            reason,
        ));
    }

    /// Scan `queue.list_staged()` and enqueue all `pending_approval/` capsules.
    ///
    /// Regressions (`sim_delta_bps < 0` or `!verifier_passed`) automatically surface
    /// as [`TicketPriority::P1Critical`]; clean pending approvals use `default_priority`.
    pub fn ingest_pending_approvals(
        &mut self,
        queue: &ReviewQueue,
        default_priority: TicketPriority,
    ) -> Result<usize> {
        let staged = queue.list_staged()?;
        let pending_dir = queue.bundle_root().join("staging").join("pending_approval");
        let mut count = 0usize;
        for summary in staged {
            if summary.queue != "pending_approval" {
                continue;
            }
            let priority = classify_pending_priority(&summary, default_priority);
            let staged_dir = resolve_pending_dir(&pending_dir, &summary.capsule_hash);
            self.push_pending_approval(
                priority,
                summary.capsule_hash,
                summary.surprise_score,
                staged_dir,
                summary.sim_delta_bps,
                summary.blast_radius,
                summary.verifier_passed,
                summary.reason,
            );
            count += 1;
        }
        Ok(count)
    }

    /// Pop the highest-urgency item (`priority ASC, surprise_score DESC, id ASC`).
    pub fn pop(&mut self) -> Option<PrioritizedItem> {
        if self.items.is_empty() {
            None
        } else {
            Some(self.items.remove(0))
        }
    }

    /// Peek at the highest-urgency item without removing it.
    pub fn peek(&self) -> Option<&PrioritizedItem> {
        self.items.first()
    }

    /// Borrow all items in strict dispatch order.
    pub fn as_slice(&self) -> &[PrioritizedItem] {
        &self.items
    }

    /// Drain all items in strict dispatch order.
    pub fn drain_ranked(&mut self) -> Vec<PrioritizedItem> {
        std::mem::take(&mut self.items)
    }

    /// Number of queued items.
    pub fn len(&self) -> usize {
        self.items.len()
    }

    /// Returns `true` when the queue has no items.
    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }
}

fn classify_pending_priority(
    summary: &StagedCandidateSummary,
    default_priority: TicketPriority,
) -> TicketPriority {
    if summary.sim_delta_bps < 0 || !summary.verifier_passed {
        TicketPriority::P1Critical
    } else {
        default_priority
    }
}

fn resolve_pending_dir(pending_root: &Path, capsule_hash: &str) -> Option<PathBuf> {
    let trimmed = capsule_hash.trim();
    if trimmed.is_empty() {
        return None;
    }
    // Match only the exact sanitized binding directory produced by ReviewQueue:
    // a substring/prefix collision must never resolve to another staged capsule.
    let expected: String = trimmed.replace(':', "_");
    if expected.len() > 128
        || expected.starts_with('.')
        || expected.contains("..")
        || expected.contains('/')
        || expected.contains('\\')
        || expected.contains('\0')
        || !expected
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
    {
        return None;
    }
    let entries = fs::read_dir(pending_root).ok()?;
    for entry in entries.flatten() {
        if entry.file_type().map(|t| t.is_dir()).unwrap_or(false)
            && entry.file_name().to_str() == Some(expected.as_str())
        {
            return Some(entry.path());
        }
    }
    None
}

// ---------------------------------------------------------------------------
// 3. OS-Level Atomic Epoch Lock
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct LockRecord {
    pid: u32,
    acquired_at_ms: u64,
    token: String,
    holder: String,
}

/// Exclusive OS-level lockfile at `<bundle_root>/manifest.lock` protecting
/// concurrent `manifest.toml` epoch flips.
///
/// Uses `OpenOptions::new().write(true).create_new(true)` (`O_CREAT | O_EXCL`),
/// persists PID + acquisition timestamp, supports configurable stale-lock expiry,
/// and releases automatically on [`Drop`].
#[derive(Debug)]
pub struct EpochFileLock {
    lock_path: PathBuf,
    record: LockRecord,
}

impl EpochFileLock {
    /// Acquire `<bundle_root>/manifest.lock` with stale-lock expiration threshold `stale_after`.
    pub fn acquire(bundle_root: impl AsRef<Path>, stale_after: Duration) -> Result<Self> {
        Self::acquire_with_holder(
            bundle_root,
            format!("pid:{}", std::process::id()),
            stale_after,
        )
    }

    /// Acquire `<bundle_root>/manifest.lock` tagged with an explicit `holder` agent identifier.
    pub fn acquire_with_holder(
        bundle_root: impl AsRef<Path>,
        holder: impl Into<String>,
        stale_after: Duration,
    ) -> Result<Self> {
        Self::acquire_internal(
            bundle_root.as_ref(),
            holder.into(),
            stale_after,
            current_epoch_ms(),
        )
    }

    /// Acquire `<bundle_root>/manifest.lock` using an explicit `now_ms` clock for deterministic tests.
    pub fn acquire_at(
        bundle_root: impl AsRef<Path>,
        holder: impl Into<String>,
        stale_after: Duration,
        now_ms: u64,
    ) -> Result<Self> {
        Self::acquire_internal(bundle_root.as_ref(), holder.into(), stale_after, now_ms)
    }

    fn acquire_internal(
        bundle_root: &Path,
        holder: String,
        stale_after: Duration,
        now_ms: u64,
    ) -> Result<Self> {
        fs::create_dir_all(bundle_root).with_context(|| {
            format!(
                "failed to create bundle directory {} for manifest.lock",
                bundle_root.display()
            )
        })?;
        let lock_path = bundle_root.join("manifest.lock");
        let stale_ms = u64::try_from(stale_after.as_millis()).unwrap_or(u64::MAX);

        // Serialize all manifest.lock state transitions under the same bundle
        // `.lock` writer lock used by ReviewQueue / CraftPager. This closes the
        // TOCTOU window where two processes could both observe a stale lock and
        // one could unlink the other's freshly created lockfile.
        with_bundle_guard_lock(bundle_root, || {
            for attempt in 0..2 {
                let pid = std::process::id();
                let seq = LOCK_TOKEN_SEQ.fetch_add(1, Ordering::Relaxed);
                let record = LockRecord {
                    pid,
                    acquired_at_ms: now_ms,
                    token: format!("{pid}-{now_ms}-{seq}"),
                    holder: holder.clone(),
                };

                match OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .open(&lock_path)
                {
                    Ok(mut file) => {
                        let payload = serde_json::to_string(&record)
                            .context("failed to serialize manifest.lock metadata")?;
                        if let Err(err) =
                            file.write_all(payload.as_bytes()).and_then(|_| file.sync_all())
                        {
                            let _ = fs::remove_file(&lock_path);
                            return Err(err).with_context(|| {
                                format!("failed to write lock metadata to {}", lock_path.display())
                            });
                        }
                        return Ok(Self { lock_path, record });
                    }
                    Err(err) if err.kind() == ErrorKind::AlreadyExists => {
                        if attempt == 0 && is_lock_stale(&lock_path, stale_ms, now_ms)? {
                            match fs::remove_file(&lock_path) {
                                Ok(()) => continue,
                                Err(rem_err) if rem_err.kind() == ErrorKind::NotFound => continue,
                                Err(rem_err) => {
                                    return Err(rem_err).with_context(|| {
                                        format!(
                                            "failed to reclaim stale lockfile {}",
                                            lock_path.display()
                                        )
                                    });
                                }
                            }
                        }
                        let held_info = read_lock_description(&lock_path);
                        bail!(
                            "manifest.lock at {} is held by another live agent ({})",
                            lock_path.display(),
                            held_info
                        );
                    }
                    Err(err) => {
                        return Err(err).with_context(|| {
                            format!("failed to acquire lockfile {}", lock_path.display())
                        });
                    }
                }
            }

            bail!(
                "manifest.lock at {} could not be acquired after stale-lock check",
                lock_path.display()
            )
        })
    }

    /// Path to the underlying `manifest.lock` file.
    pub fn lock_path(&self) -> &Path {
        &self.lock_path
    }

    /// PID recorded in this lock.
    pub fn pid(&self) -> u32 {
        self.record.pid
    }

    /// Acquisition timestamp (`ms` since UNIX epoch) recorded in this lock.
    pub fn acquired_at_ms(&self) -> u64 {
        self.record.acquired_at_ms
    }

    /// Holder identifier recorded in this lock.
    pub fn holder(&self) -> &str {
        &self.record.holder
    }
}

impl Drop for EpochFileLock {
    fn drop(&mut self) {
        let Some(root) = self.lock_path.parent() else {
            return;
        };
        let _ = with_bundle_guard_lock(root, || {
            if let Ok(raw) = fs::read_to_string(&self.lock_path) {
                if let Ok(existing) = serde_json::from_str::<LockRecord>(&raw) {
                    if existing.token == self.record.token {
                        let _ = fs::remove_file(&self.lock_path);
                    }
                }
            }
            Ok(())
        });
    }
}

/// Run `f` while holding the advisory bundle writer lock (`<root>/.lock`), matching
/// `ReviewQueue::with_bundle_lock`. Falls back to unlocked execution on filesystems
/// that do not support advisory locks.
fn with_bundle_guard_lock<T>(bundle_root: &Path, f: impl FnOnce() -> Result<T>) -> Result<T> {
    let lock_path = bundle_root.join(".lock");
    let guard = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&lock_path)
        .with_context(|| format!("failed to open bundle lock {}", lock_path.display()))?;
    match guard.lock() {
        Ok(()) => {
            let res = f();
            let _ = guard.unlock();
            res
        }
        Err(err) if err.kind() == ErrorKind::Unsupported => f(),
        Err(err) => Err(err).context("failed to acquire bundle .lock"),
    }
}

fn is_lock_stale(lock_path: &Path, stale_ms: u64, now_ms: u64) -> Result<bool> {
    if stale_ms == 0 {
        return Ok(false);
    }
    let raw = match fs::read_to_string(lock_path) {
        Ok(content) => content,
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(true),
        Err(_) => return Ok(false),
    };
    if let Ok(existing) = serde_json::from_str::<LockRecord>(&raw) {
        return Ok(now_ms.saturating_sub(existing.acquired_at_ms) >= stale_ms);
    }
    // Empty or partially written lockfile: fall back to filesystem mtime if available.
    if let Ok(meta) = fs::metadata(lock_path) {
        if let Ok(modified) = meta.modified() {
            if let Ok(elapsed) = modified.elapsed() {
                let elapsed_ms = u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX);
                return Ok(elapsed_ms >= stale_ms);
            }
        }
    }
    Ok(false)
}

fn read_lock_description(lock_path: &Path) -> String {
    match fs::read_to_string(lock_path)
        .ok()
        .and_then(|raw| serde_json::from_str::<LockRecord>(&raw).ok())
    {
        Some(rec) => format!(
            "pid={}, holder={}, acquired_at_ms={}",
            rec.pid, rec.holder, rec.acquired_at_ms
        ),
        None => "unreadable or initializing lockfile".to_string(),
    }
}

fn current_epoch_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
        .unwrap_or(0)
}

// ---------------------------------------------------------------------------
// 4. Single-Pass Deduplicated Cross-Model Review
// ---------------------------------------------------------------------------

/// Severity level for a [`ReviewFinding`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReviewSeverity {
    Error,
    Warning,
    Info,
}

/// Structured code or policy review finding produced during cross-model review.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReviewFinding {
    pub file_path: String,
    pub line: u32,
    pub rule_id: String,
    pub severity: ReviewSeverity,
    pub message: String,
    pub reviewer_spine: String,
    pub consensus: bool,
}

impl ReviewFinding {
    /// Construct an initial non-consensus finding from a single reviewer spine.
    pub fn new(
        file_path: impl Into<String>,
        line: u32,
        rule_id: impl Into<String>,
        severity: ReviewSeverity,
        message: impl Into<String>,
        reviewer_spine: impl Into<String>,
    ) -> Self {
        Self {
            file_path: file_path.into(),
            line,
            rule_id: rule_id.into(),
            severity,
            message: message.into(),
            reviewer_spine: reviewer_spine.into(),
            consensus: false,
        }
    }

    fn dedup_key(&self) -> (String, u32, String) {
        (
            self.file_path.clone(),
            self.line,
            self.rule_id.clone(),
        )
    }
}

/// Summary output emitted by [`CrossModelReviewer::review_single_pass`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CrossModelReviewReport {
    pub reviewer_a: String,
    pub reviewer_b: String,
    pub findings: Vec<ReviewFinding>,
    pub total_input_findings: usize,
    pub deduplicated_count: usize,
    pub consensus_count: usize,
}

/// Single-pass cross-model reviewer enforcing orthogonal spine separation and
/// deterministic deduplication by `(file_path, line, rule_id)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CrossModelReviewer {
    reviewer_a: String,
    reviewer_b: String,
}

impl CrossModelReviewer {
    /// Construct a [`CrossModelReviewer`] for two orthogonal model spines.
    ///
    /// Rejects empty spine identifiers and same-spine self-review (`reviewer_a == reviewer_b`).
    pub fn new(reviewer_a: impl Into<String>, reviewer_b: impl Into<String>) -> Result<Self> {
        let a = reviewer_a.into();
        let b = reviewer_b.into();
        let a_trimmed = a.trim();
        let b_trimmed = b.trim();
        if a_trimmed.is_empty() || b_trimmed.is_empty() {
            bail!("cross-model reviewer requires two non-empty model spine names");
        }
        if a_trimmed.eq_ignore_ascii_case(b_trimmed) {
            bail!(
                "same-spine self-review is forbidden: reviewer_a ({a_trimmed:?}) == reviewer_b ({b_trimmed:?})"
            );
        }
        Ok(Self {
            reviewer_a: a_trimmed.to_string(),
            reviewer_b: b_trimmed.to_string(),
        })
    }

    /// Name of the primary reviewer spine.
    pub fn reviewer_a(&self) -> &str {
        &self.reviewer_a
    }

    /// Name of the orthogonal reviewer spine.
    pub fn reviewer_b(&self) -> &str {
        &self.reviewer_b
    }

    /// Perform single-pass deduplication across `findings_a` and `findings_b`
    /// keyed by `(file_path, line, rule_id)`, setting `consensus = true` when
    /// both orthogonal spines flag the same key.
    pub fn review_single_pass(
        &self,
        findings_a: &[ReviewFinding],
        findings_b: &[ReviewFinding],
    ) -> Result<CrossModelReviewReport> {
        let total_input_findings = findings_a.len() + findings_b.len();
        let map_a = collapse_single_spine(findings_a, &self.reviewer_a)?;
        let map_b = collapse_single_spine(findings_b, &self.reviewer_b)?;

        let mut merged: BTreeMap<(String, u32, String), ReviewFinding> = BTreeMap::new();

        for (key, finding_a) in map_a {
            merged.insert(key, finding_a);
        }

        for (key, finding_b) in map_b {
            if let Some(existing) = merged.get_mut(&key) {
                existing.consensus = true;
                if finding_b.severity < existing.severity {
                    existing.severity = finding_b.severity;
                }
                if !existing.message.contains(&finding_b.message) && !finding_b.message.is_empty() {
                    existing.message = format!("{} | {}", existing.message, finding_b.message);
                }
                existing.reviewer_spine = format!("{}+{}", self.reviewer_a, self.reviewer_b);
            } else {
                merged.insert(key, finding_b);
            }
        }

        let findings: Vec<ReviewFinding> = merged.into_values().collect();
        let deduplicated_count = findings.len();
        let consensus_count = findings.iter().filter(|f| f.consensus).count();

        Ok(CrossModelReviewReport {
            reviewer_a: self.reviewer_a.clone(),
            reviewer_b: self.reviewer_b.clone(),
            findings,
            total_input_findings,
            deduplicated_count,
            consensus_count,
        })
    }
}

fn collapse_single_spine(
    findings: &[ReviewFinding],
    expected_spine: &str,
) -> Result<BTreeMap<(String, u32, String), ReviewFinding>> {
    let mut collapsed: BTreeMap<(String, u32, String), ReviewFinding> = BTreeMap::new();
    for item in findings {
        if !item.reviewer_spine.trim().is_empty()
            && !item
                .reviewer_spine
                .trim()
                .eq_ignore_ascii_case(expected_spine)
        {
            bail!(
                "finding spine {:?} does not match expected reviewer spine {:?}",
                item.reviewer_spine,
                expected_spine
            );
        }
        let mut normalized = item.clone();
        normalized.reviewer_spine = expected_spine.to_string();
        normalized.consensus = false;
        let key = normalized.dedup_key();
        match collapsed.get_mut(&key) {
            Some(prev) => {
                if normalized.severity < prev.severity {
                    prev.severity = normalized.severity;
                    prev.message = normalized.message;
                }
            }
            None => {
                collapsed.insert(key, normalized);
            }
        }
    }
    Ok(collapsed)
}

// ---------------------------------------------------------------------------
// 5. ADR-to-.handbook Auto-Crystallizer
// ---------------------------------------------------------------------------

/// Structured invariant extracted from an Architecture Decision Record (`*.md`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdrInvariant {
    pub adr_file: String,
    pub rule_id: String,
    pub severity: String,
    pub text: String,
}

/// Deterministic output produced by [`ingest_adrs_to_handbook`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdrHandbookCrystallization {
    pub invariants: Vec<AdrInvariant>,
    pub blake3_digest: String,
    pub toml: String,
}

#[derive(Serialize)]
struct HandbookTomlDoc<'a> {
    schema: &'static str,
    digest: &'a str,
    rule_count: usize,
    rules: &'a [AdrInvariant],
}

/// Scan `<adr_dir>/*.md` for architectural invariant lines (`MUST`, `NEVER`,
/// `INVARIANT:`, `Decision:`), compute a canonical BLAKE3 digest via
/// [`soma_core::blake3::hash`], and render a deterministic `.handbook` TOML rule table.
pub fn ingest_adrs_to_handbook(adr_dir: impl AsRef<Path>) -> Result<AdrHandbookCrystallization> {
    let adr_dir = adr_dir.as_ref();
    if !adr_dir.exists() {
        bail!("ADR directory does not exist: {}", adr_dir.display());
    }

    let mut md_files: Vec<(String, PathBuf)> = Vec::new();
    for entry in fs::read_dir(adr_dir)
        .with_context(|| format!("failed to read ADR directory {}", adr_dir.display()))?
    {
        let entry = entry?;
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let is_md = path
            .extension()
            .and_then(|ext| ext.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("md"));
        if !is_md {
            continue;
        }
        let file_name = entry.file_name().to_string_lossy().into_owned();
        md_files.push((file_name, path));
    }

    md_files.sort_by(|a, b| a.0.cmp(&b.0));

    let mut invariants = Vec::new();
    for (file_name, path) in md_files {
        let contents = fs::read_to_string(&path)
            .with_context(|| format!("failed to read ADR markdown {}", path.display()))?;
        extract_adr_invariants(&file_name, &contents, &mut invariants);
    }

    let blake3_digest = compute_invariants_digest(&invariants);
    let doc = HandbookTomlDoc {
        schema: "soma.adr_handbook/0.1",
        digest: &blake3_digest,
        rule_count: invariants.len(),
        rules: &invariants,
    };
    let toml = toml::to_string_pretty(&doc)
        .map_err(|err| anyhow!("failed to render .handbook TOML: {err}"))?;

    Ok(AdrHandbookCrystallization {
        invariants,
        blake3_digest,
        toml,
    })
}

fn extract_adr_invariants(file_name: &str, contents: &str, out: &mut Vec<AdrInvariant>) {
    let stem = file_name.strip_suffix(".md").unwrap_or(file_name);
    let slug = slugify(stem);
    let mut seq = 0usize;
    let mut in_fence = false;
    let mut seen_texts = HashSet::new();

    for raw_line in contents.lines() {
        let trimmed = raw_line.trim();
        if trimmed.starts_with("```") {
            in_fence = !in_fence;
            continue;
        }
        if in_fence || trimmed.is_empty() {
            continue;
        }

        let cleaned = strip_markdown_prefix(trimmed);
        if cleaned.is_empty() {
            continue;
        }

        if let Some(severity) = classify_invariant_line(cleaned) {
            if !seen_texts.insert(cleaned.to_string()) {
                continue;
            }
            seq += 1;
            out.push(AdrInvariant {
                adr_file: file_name.to_string(),
                rule_id: format!("{slug}-{seq:03}"),
                severity: severity.to_string(),
                text: cleaned.to_string(),
            });
        }
    }
}

fn strip_markdown_prefix(line: &str) -> &str {
    let mut s = line.trim();
    loop {
        if let Some(rest) = s.strip_prefix('#') {
            s = rest.trim_start_matches('#').trim_start();
            continue;
        }
        if let Some(rest) = s
            .strip_prefix("- ")
            .or_else(|| s.strip_prefix("* "))
            .or_else(|| s.strip_prefix("> "))
        {
            s = rest.trim_start();
            continue;
        }
        break;
    }
    s
}

fn classify_invariant_line(line: &str) -> Option<&'static str> {
    let has_never = contains_token_word(line, "NEVER");
    let has_must_not = contains_phrase_words(line, "MUST NOT");
    let has_must = contains_token_word(line, "MUST");
    let has_invariant = line.contains("INVARIANT:");
    let has_decision = line.contains("Decision:");

    if has_never || has_must_not {
        Some("hard_forbid")
    } else if has_invariant {
        Some("invariant")
    } else if has_must {
        Some("must")
    } else if has_decision {
        Some("decision")
    } else {
        None
    }
}

fn contains_phrase_words(haystack: &str, phrase: &str) -> bool {
    let mut start = 0;
    while let Some(pos) = haystack[start..].find(phrase) {
        let abs = start + pos;
        let end = abs + phrase.len();
        if has_word_boundaries(haystack, abs, end) {
            return true;
        }
        start = abs + 1;
    }
    false
}

fn contains_token_word(haystack: &str, token: &str) -> bool {
    contains_phrase_words(haystack, token)
}

fn has_word_boundaries(haystack: &str, start: usize, end: usize) -> bool {
    let before_ok = haystack[..start]
        .chars()
        .next_back()
        .is_none_or(|c| !c.is_ascii_alphanumeric() && c != '_');
    let after_ok = haystack[end..]
        .chars()
        .next()
        .is_none_or(|c| !c.is_ascii_alphanumeric() && c != '_');
    before_ok && after_ok
}

fn slugify(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut last_dash = false;
    for ch in input.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            last_dash = false;
        } else if !last_dash && !out.is_empty() {
            out.push('-');
            last_dash = true;
        }
    }
    while out.ends_with('-') {
        out.pop();
    }
    if out.is_empty() {
        "adr".to_string()
    } else {
        out
    }
}

fn compute_invariants_digest(invariants: &[AdrInvariant]) -> String {
    let mut buf = Vec::new();
    push_framed_str(&mut buf, "soma.adr_handbook.digest/0.1");
    buf.extend_from_slice(&(invariants.len() as u64).to_le_bytes());
    for inv in invariants {
        push_framed_str(&mut buf, &inv.adr_file);
        push_framed_str(&mut buf, &inv.rule_id);
        push_framed_str(&mut buf, &inv.severity);
        push_framed_str(&mut buf, &inv.text);
    }
    hash_string(&blake3::hash(&buf))
}

fn push_framed_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

// ---------------------------------------------------------------------------
// 6. Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use soma_core::policy::{SourceTier, VerifierKind};
    use tempfile::TempDir;

    fn make_ticket(sig: &str, surprise_score: f32) -> CuriosityTicket {
        CuriosityTicket::new(
            SourceTier::Tier1JepaSurprise,
            surprise_score,
            "blake3:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef".into(),
            sig.into(),
            "epoch_0001".into(),
            vec!["rust".into()],
            VerifierKind::CargoTest,
        )
    }

    #[test]
    fn herdr_registry_snapshot_and_counts_across_all_states() {
        let mut reg = HerdrRegistry::new();
        assert!(reg.is_empty());

        reg.upsert("agent-01", "forager", AgentLifecycleState::Running, Some("scan-docs".into()), 100);
        reg.upsert("agent-02", "forager", AgentLifecycleState::Foraging, Some("fetch-crate".into()), 101);
        reg.upsert("agent-03", "verifier", AgentLifecycleState::Verifying, Some("cargo-test".into()), 102);
        reg.upsert("agent-04", "reviewer", AgentLifecycleState::BlockedOnReview, Some("pending-01".into()), 103);
        reg.upsert("agent-05", "distiller", AgentLifecycleState::Crystallized, Some("handbook".into()), 104);
        reg.upsert("agent-06", "standby", AgentLifecycleState::Idle, None, 105);
        reg.upsert("agent-07", "worker", AgentLifecycleState::Done, Some("epoch-flip".into()), 106);

        // Upsert updates existing agent cleanly without duplicating.
        let prev = reg.upsert("agent-01", "forager", AgentLifecycleState::Verifying, Some("verify-patch".into()), 200);
        assert!(prev.is_some());
        assert_eq!(reg.len(), 7);
        assert_eq!(reg.count_by_state(AgentLifecycleState::Running), 0);
        assert_eq!(reg.count_by_state(AgentLifecycleState::Verifying), 2);
        assert_eq!(reg.count_by_state(AgentLifecycleState::Foraging), 1);
        assert_eq!(reg.count_by_state(AgentLifecycleState::BlockedOnReview), 1);
        assert_eq!(reg.count_by_state(AgentLifecycleState::Crystallized), 1);
        assert_eq!(reg.count_by_state(AgentLifecycleState::Idle), 1);
        assert_eq!(reg.count_by_state(AgentLifecycleState::Done), 1);

        let json_str = reg.to_json_snapshot().expect("JSON snapshot must succeed");
        let parsed: serde_json::Value = serde_json::from_str(&json_str).expect("valid JSON");
        assert_eq!(parsed["schema"], "soma.herdr_snapshot/0.1");
        assert_eq!(parsed["total_agents"], 7);
        assert_eq!(parsed["counts_by_state"]["blocked_on_review"], 1);
        assert_eq!(parsed["counts_by_state"]["verifying"], 2);
        assert_eq!(parsed["counts_by_state"]["crystallized"], 1);
        assert_eq!(parsed["agents"][0]["agent_id"], "agent-01");
        assert_eq!(parsed["agents"][0]["state"], "verifying");
    }

    #[test]
    fn corral_priority_queue_surfaces_p1_ahead_of_p2_p3_p4_and_ties_deterministically() {
        let mut q = CorralPriorityQueue::new();

        // Insert out of order: P4 high-surprise first, then P3, P2, P1, and pending_approval capsules.
        q.push_ticket(TicketPriority::P4Background, make_ticket("p4-curiosity", 0.99));
        q.push_ticket(TicketPriority::P3Normal, make_ticket("p3-normal", 0.85));
        q.push_pending_approval(
            TicketPriority::P2High,
            "capsule-p2-high",
            0.70,
            None,
            12,
            "local",
            true,
            "human signoff",
        );
        q.push_ticket(TicketPriority::P1Critical, make_ticket("p1-low-surprise", 0.15));
        q.push_pending_approval(
            TicketPriority::P1Critical,
            "capsule-p1-regression",
            0.92,
            None,
            -45,
            "core",
            false,
            "locked-split regression",
        );

        let mut popped_ids = Vec::new();
        while let Some(item) = q.pop() {
            popped_ids.push((item.priority, item.id));
        }

        assert_eq!(popped_ids.len(), 5);
        assert_eq!(popped_ids[0].0, TicketPriority::P1Critical);
        assert_eq!(popped_ids[0].1, "capsule-p1-regression");
        assert_eq!(popped_ids[1].0, TicketPriority::P1Critical);
        assert_eq!(popped_ids[2].0, TicketPriority::P2High);
        assert_eq!(popped_ids[2].1, "capsule-p2-high");
        assert_eq!(popped_ids[3].0, TicketPriority::P3Normal);
        assert_eq!(popped_ids[4].0, TicketPriority::P4Background);
    }

    #[test]
    fn epoch_file_lock_blocks_concurrent_acquirer_and_releases_on_drop() {
        let tmp = TempDir::new().expect("tempdir");
        let lock_path = tmp.path().join("manifest.lock");

        let lock1 = EpochFileLock::acquire_at(
            tmp.path(),
            "agent-alpha",
            Duration::from_secs(30),
            1_000,
        )
        .expect("initial lock acquisition must succeed");
        assert!(lock_path.exists());
        assert_eq!(lock1.pid(), std::process::id());
        assert_eq!(lock1.acquired_at_ms(), 1_000);

        let second_attempt = EpochFileLock::acquire_at(
            tmp.path(),
            "agent-beta",
            Duration::from_secs(30),
            1_500,
        );
        assert!(
            second_attempt.is_err(),
            "second concurrent acquirer must be blocked while lock is held"
        );

        drop(lock1);
        assert!(
            !lock_path.exists(),
            "manifest.lock must be removed immediately upon Drop"
        );

        let lock2 = EpochFileLock::acquire_at(
            tmp.path(),
            "agent-beta",
            Duration::from_secs(30),
            1_501,
        )
        .expect("lock acquisition must succeed immediately after Drop");
        assert_eq!(lock2.holder(), "agent-beta");
        drop(lock2);

        // Verify stale-lock expiry recovers a crashed/abandoned lockfile.
        let lock_stale = EpochFileLock::acquire_at(
            tmp.path(),
            "crashed-agent",
            Duration::from_secs(30),
            10_000,
        )
        .expect("acquire stale candidate");
        std::mem::forget(lock_stale);
        assert!(lock_path.exists());

        let recovered = EpochFileLock::acquire_at(
            tmp.path(),
            "recovery-agent",
            Duration::from_millis(500),
            11_000,
        )
        .expect("stale lock past expiry must be reclaimed");
        assert_eq!(recovered.holder(), "recovery-agent");
    }

    #[test]
    fn cross_model_reviewer_rejects_same_spine_and_deduplicates_with_consensus() {
        let self_review = CrossModelReviewer::new("kimi-k3.1", "kimi-k3.1");
        assert!(
            self_review.is_err(),
            "same-spine self-review must be rejected"
        );

        let reviewer = CrossModelReviewer::new("kimi-k3.1", "soma-spine-9b")
            .expect("distinct spines must be accepted");

        let findings_a = vec![
            ReviewFinding::new(
                "crates/soma-runtime/src/pager.rs",
                42,
                "EPOCH_LOCK_REQUIRED",
                ReviewSeverity::Warning,
                "Acquire manifest.lock before flip",
                "kimi-k3.1",
            ),
            // Duplicate within the same spine must collapse without consensus.
            ReviewFinding::new(
                "crates/soma-runtime/src/pager.rs",
                42,
                "EPOCH_LOCK_REQUIRED",
                ReviewSeverity::Error,
                "Must hold manifest.lock before flip",
                "kimi-k3.1",
            ),
            ReviewFinding::new(
                "crates/soma-runtime/src/clamp.rs",
                88,
                "CLAMP_NAN_GUARD",
                ReviewSeverity::Warning,
                "Guard NaN logits",
                "kimi-k3.1",
            ),
        ];

        let findings_b = vec![
            ReviewFinding::new(
                "crates/soma-runtime/src/pager.rs",
                42,
                "EPOCH_LOCK_REQUIRED",
                ReviewSeverity::Error,
                "Missing OS lockfile guard",
                "soma-spine-9b",
            ),
            ReviewFinding::new(
                "crates/soma-runtime/src/review_queue.rs",
                19,
                "BLAKE3_VERIFY",
                ReviewSeverity::Info,
                "Verify digest before routing",
                "soma-spine-9b",
            ),
        ];

        let report = reviewer
            .review_single_pass(&findings_a, &findings_b)
            .expect("single-pass cross-model review must succeed");

        assert_eq!(report.total_input_findings, 5);
        assert_eq!(report.deduplicated_count, 3);
        assert_eq!(report.consensus_count, 1);

        let consensus_item = report
            .findings
            .iter()
            .find(|f| f.rule_id == "EPOCH_LOCK_REQUIRED")
            .expect("consensus item present");
        assert!(consensus_item.consensus);
        assert_eq!(consensus_item.severity, ReviewSeverity::Error);
        assert_eq!(consensus_item.reviewer_spine, "kimi-k3.1+soma-spine-9b");

        let clamp_item = report
            .findings
            .iter()
            .find(|f| f.rule_id == "CLAMP_NAN_GUARD")
            .expect("single-spine item present");
        assert!(!clamp_item.consensus);
    }

    #[test]
    fn ingest_adrs_to_handbook_parses_md_files_into_deterministic_blake3_toml() {
        let tmp = TempDir::new().expect("tempdir");
        let adr_dir = tmp.path().join("docs").join("adr");
        fs::create_dir_all(&adr_dir).expect("create adr dir");

        fs::write(
            adr_dir.join("0001-epoch-locking.md"),
            r#"# ADR 0001: Atomic Epoch Locking

Context: Multiple Herdr agents operate concurrently.

## Decision: Every manifest.toml flip uses EpochFileLock.
- Agents MUST flush lock metadata before returning.
- Agents NEVER overwrite manifest.toml directly without atomic rename.
INVARIANT: Lockfiles carry PID and millisecond timestamp.
- Normal descriptive bullet without marker keywords.
"#,
        )
        .expect("write adr 1");

        fs::write(
            adr_dir.join("0002-cross-model-review.md"),
            r#"# ADR 0002: Single-Pass Review

- Reviewers MUST NOT review their own model spine outputs.
- Notes: nevermind lowercase words like mustard should not match.
"#,
        )
        .expect("write adr 2");

        // Non-markdown files must be ignored.
        fs::write(adr_dir.join("README.txt"), "MUST ignore non-markdown files\n")
            .expect("write txt");

        let first = ingest_adrs_to_handbook(&adr_dir).expect("ingest first");
        let second = ingest_adrs_to_handbook(&adr_dir).expect("ingest second");

        assert_eq!(first, second, "ingestion must be deterministic");
        assert!(first.blake3_digest.starts_with("blake3:"));
        assert_eq!(first.blake3_digest.len(), 7 + 64);
        assert_eq!(first.invariants.len(), 5);

        assert_eq!(first.invariants[0].adr_file, "0001-epoch-locking.md");
        assert_eq!(first.invariants[0].severity, "decision");
        assert_eq!(first.invariants[1].severity, "must");
        assert_eq!(first.invariants[2].severity, "hard_forbid");
        assert_eq!(first.invariants[3].severity, "invariant");
        assert_eq!(first.invariants[4].adr_file, "0002-cross-model-review.md");
        assert_eq!(first.invariants[4].severity, "hard_forbid");

        let parsed: toml::Value =
            toml::from_str(&first.toml).expect("rendered .handbook TOML must parse");
        assert_eq!(parsed["schema"].as_str(), Some("soma.adr_handbook/0.1"));
        assert_eq!(parsed["digest"].as_str(), Some(first.blake3_digest.as_str()));
        assert_eq!(parsed["rule_count"].as_integer(), Some(5));
        assert_eq!(parsed["rules"].as_array().map(Vec::len), Some(5));
    }
}

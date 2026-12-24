// SPDX-License-Identifier: Apache-2.0
//! Direct pure-Rust integration with `soma-core` for inspecting, verifying,
//! and atomically rolling back real `.soma` bundle directories.

use soma_core::bundle;
use soma_core::epoch;
use soma_core::host;
use std::path::Path;

#[derive(Debug, Clone)]
pub struct CraftView {
    pub name: String,
    pub version: String,
    pub kind: String,
    pub mount: String,
    pub hash_short: String,
    pub receipt_count: usize,
    pub receipts_ok: usize,
}

#[derive(Debug, Clone)]
pub struct HandbookView {
    pub name: String,
    pub dir: String,
}

#[derive(Debug, Clone)]
pub struct EpochView {
    pub n: u64,
    pub parent: Option<u64>,
    pub created_at: String,
    pub reason: String,
    pub craft_count: usize,
    pub handbook_count: usize,
    pub chain_ok: bool,
    pub problem: String,
    pub is_live: bool,
    pub hash_short: String,
}

#[derive(Debug, Clone)]
pub struct JournalView {
    pub ts: String,
    pub action: String,
    pub to: u64,
    pub from: Option<u64>,
    pub reason: String,
}

#[derive(Debug, Clone)]
pub struct BundleSnapshot {
    pub name: String,
    pub active_epoch: u64,
    pub previous_epoch: Option<u64>,
    pub epoch_hash_short: String,
    pub spine_model: String,
    pub spine_quant: String,
    pub verified: bool,
    pub verify_error: Option<String>,
    pub crafts: Vec<CraftView>,
    pub handbooks: Vec<HandbookView>,
    pub epochs: Vec<EpochView>,
    pub journal: Vec<JournalView>,
}

fn short_hash(h: &str) -> String {
    let bare = h.strip_prefix("blake3:").unwrap_or(h);
    if bare.len() > 12 {
        format!("{}…", &bare[..12])
    } else {
        bare.to_string()
    }
}

/// Inspect and verify a `.soma` bundle directory via `soma-core`.
pub fn inspect_bundle(path: &str) -> Result<BundleSnapshot, String> {
    let trimmed = path.trim();
    if trimmed.is_empty() {
        return Err("bundle path is empty".to_string());
    }
    let root = Path::new(trimmed);
    if !root.is_dir() {
        return Err(format!("not a directory: {}", root.display()));
    }
    let dir = host::Dir::new(root);

    let history = epoch::history(&dir)?;
    let journal_entries = epoch::journal(&dir).unwrap_or_default();

    let epochs: Vec<EpochView> = history
        .epochs
        .iter()
        .rev()
        .map(|e| EpochView {
            n: e.n,
            parent: e.parent,
            created_at: e.created_at.clone(),
            reason: e.reason.clone(),
            craft_count: e.crafts.len(),
            handbook_count: e.handbooks.len(),
            chain_ok: e.chain_ok,
            problem: e.problem.clone(),
            is_live: e.n == history.live,
            hash_short: short_hash(&e.hash),
        })
        .collect();

    let journal: Vec<JournalView> = journal_entries
        .iter()
        .rev()
        .take(20)
        .map(|j| JournalView {
            ts: j.ts.clone(),
            action: j.action.clone(),
            to: j.to,
            from: j.from,
            reason: j.reason.clone(),
        })
        .collect();

    match bundle::open(&dir) {
        Ok(b) => {
            let crafts = b
                .crafts
                .iter()
                .map(|c| {
                    let receipts_ok = c.receipts.iter().filter(|r| r.verified.is_ok()).count();
                    CraftView {
                        name: c.name.clone(),
                        version: c.version.clone(),
                        kind: c.kind.clone(),
                        mount: c.mount.clone(),
                        hash_short: short_hash(&c.hash),
                        receipt_count: c.receipts.len(),
                        receipts_ok,
                    }
                })
                .collect();
            let handbooks = b
                .handbooks
                .iter()
                .map(|(name, d)| HandbookView {
                    name: name.clone(),
                    dir: d.clone(),
                })
                .collect();
            Ok(BundleSnapshot {
                name: b.name,
                active_epoch: b.epoch,
                previous_epoch: b.previous_epoch,
                epoch_hash_short: short_hash(&b.epoch_hash),
                spine_model: b.spine.model_id,
                spine_quant: b.spine.quantization,
                verified: true,
                verify_error: None,
                crafts,
                handbooks,
                epochs,
                journal,
            })
        }
        Err(err) => Ok(BundleSnapshot {
            name: root
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("bundle")
                .to_string(),
            active_epoch: history.live,
            previous_epoch: history.previous,
            epoch_hash_short: String::new(),
            spine_model: String::new(),
            spine_quant: String::new(),
            verified: false,
            verify_error: Some(err),
            crafts: Vec::new(),
            handbooks: Vec::new(),
            epochs,
            journal,
        }),
    }
}

/// Atomically roll back to the previous verified epoch using `soma_core::epoch::rollback`.
pub fn rollback_bundle(path: &str, reason: &str) -> Result<BundleSnapshot, String> {
    let trimmed = path.trim();
    if trimmed.is_empty() {
        return Err("bundle path is empty".to_string());
    }
    let dir = host::Dir::new(trimmed);
    let ts = host::now();
    epoch::rollback(&dir, &ts, reason)?;
    inspect_bundle(trimmed)
}

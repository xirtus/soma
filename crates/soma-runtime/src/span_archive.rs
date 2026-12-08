// SPDX-License-Identifier: Apache-2.0
//! Pure-Rust BLAKE3 Verbatim Span Archive, EGM-to-Sleep Batch Packer, and
//! Post-Sleep Synaptic Reset.
//!
//! Eliminates `arXiv:2610.05076` self-writing collapse by keeping raw verbatim
//! ground-truth spans on disk outside the live prompt (`<bundle_root>/spans/`),
//! verifying BLAKE3 integrity on every retrieval, and gating sleep replay via:
//! 1. [`SleepGate`] proactive-interference exclusion (dropping evicted stale facts).
//! 2. Ground-truth provenance gating (rejecting `is_ground_truth == false` nodes).
//! 3. [`RrrRenormalizer`] selectionist pruning and synaptic energy renormalization.
//! 4. Atomic `sleep_consolidation_batch.jsonl` emission for offline sleep distillation.
//! 5. Sub-millisecond [`post_sleep_synaptic_reset`] zeroing fast wake buffers & KV occupancy.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};
use soma_core::blake3;
use soma_core::bundle::hash_string;

use crate::continuum_memory::{
    ContinuumMemorySystem, EvictionBoundaryMicroSleep, MemoryClockBand, MemoryTrace,
    RrrRenormalizer, SleepGate,
};

/// Monotonic sequence counter for unique temp filenames during atomic writes.
static ATOMIC_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Metadata record persisted in `<bundle_root>/spans/index.jsonl` for each
/// verbatim ground-truth span stored in [`SpanArchive`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpanRecord {
    pub span_hash: String,
    pub domain: String,
    pub entity: String,
    pub attribute: String,
    pub byte_len: usize,
    pub source_origin: String,
    pub span_file: String,
}

/// Content-addressed BLAKE3 verbatim span store rooted at `<bundle_root>/spans/`.
///
/// Raw ground-truth bytes are persisted atomically (`write-temp -> rename`) to
/// `<spans_dir>/<hex>.span` and indexed in `<spans_dir>/index.jsonl`. Every read
/// re-verifies the BLAKE3 digest and fails closed on corruption or tampering.
#[derive(Debug, Clone)]
pub struct SpanArchive {
    bundle_root: PathBuf,
    spans_dir: PathBuf,
    index_path: PathBuf,
    records: BTreeMap<String, SpanRecord>,
}

impl SpanArchive {
    /// Open or initialize a [`SpanArchive`] under `<bundle_root>/spans/`.
    pub fn open(bundle_root: impl AsRef<Path>) -> Result<Self> {
        let bundle_root = bundle_root.as_ref().to_path_buf();
        let spans_dir = bundle_root.join("spans");
        let index_path = spans_dir.join("index.jsonl");
        fs::create_dir_all(&spans_dir).with_context(|| {
            format!("failed to create spans directory {}", spans_dir.display())
        })?;

        let mut records = BTreeMap::new();
        if index_path.exists() {
            let file = OpenOptions::new()
                .read(true)
                .open(&index_path)
                .with_context(|| format!("failed to open {}", index_path.display()))?;
            let reader = BufReader::new(file);
            for (line_idx, line_res) in reader.lines().enumerate() {
                let line = line_res.with_context(|| {
                    format!(
                        "failed to read line {} of {}",
                        line_idx + 1,
                        index_path.display()
                    )
                })?;
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let rec: SpanRecord = serde_json::from_str(trimmed).with_context(|| {
                    format!(
                        "failed to parse SpanRecord at line {} of {}",
                        line_idx + 1,
                        index_path.display()
                    )
                })?;
                records.insert(rec.span_hash.clone(), rec);
            }
        }

        Ok(Self {
            bundle_root,
            spans_dir,
            index_path,
            records,
        })
    }

    /// Return the bundle root path.
    pub fn bundle_root(&self) -> &Path {
        &self.bundle_root
    }

    /// Return the `<bundle_root>/spans/` directory path.
    pub fn spans_dir(&self) -> &Path {
        &self.spans_dir
    }

    /// Return the `<bundle_root>/spans/index.jsonl` path.
    pub fn index_path(&self) -> &Path {
        &self.index_path
    }

    /// Resolve the on-disk `.span` path for a validated `blake3:<hex>` identifier.
    pub fn span_path(&self, span_hash: &str) -> Result<PathBuf> {
        let hex = hex_from_span_hash(span_hash)?;
        Ok(self.spans_dir.join(format!("{hex}.span")))
    }

    /// Look up cached index metadata for `span_hash`.
    pub fn get_record(&self, span_hash: &str) -> Option<&SpanRecord> {
        self.records.get(span_hash)
    }

    /// Number of indexed span records.
    pub fn len(&self) -> usize {
        self.records.len()
    }

    /// Whether the archive index contains zero records.
    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    /// Store raw ground-truth span bytes atomically under `<spans_dir>/<hex>.span`
    /// and append metadata to `<spans_dir>/index.jsonl`.
    pub fn put_verbatim_span(
        &mut self,
        domain: &str,
        entity: &str,
        attribute: &str,
        raw_bytes: &[u8],
        source_origin: &str,
    ) -> Result<SpanRecord> {
        let span_hash = hash_string(&blake3::hash(raw_bytes));
        let hex = hex_from_span_hash(&span_hash)?;
        let span_file = format!("{hex}.span");
        let dest = self.spans_dir.join(&span_file);

        atomic_write_bytes(&dest, raw_bytes)?;

        let record = SpanRecord {
            span_hash: span_hash.clone(),
            domain: domain.to_string(),
            entity: entity.to_string(),
            attribute: attribute.to_string(),
            byte_len: raw_bytes.len(),
            source_origin: source_origin.to_string(),
            span_file,
        };

        let mut line = serde_json::to_string(&record)
            .context("failed to serialize SpanRecord metadata")?;
        line.push('\n');

        let mut idx_file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.index_path)
            .with_context(|| format!("failed to open {}", self.index_path.display()))?;
        idx_file
            .write_all(line.as_bytes())
            .with_context(|| format!("failed to append to {}", self.index_path.display()))?;
        idx_file
            .sync_all()
            .with_context(|| format!("failed to sync {}", self.index_path.display()))?;

        self.records.insert(span_hash, record.clone());
        Ok(record)
    }

    /// Read `<spans_dir>/<hex>.span` and re-verify its BLAKE3 digest.
    ///
    /// Fails closed if the file is missing, unreadable, malformed, or tampered.
    pub fn get_verbatim_span(&self, span_hash: &str) -> Result<Vec<u8>> {
        let hex = hex_from_span_hash(span_hash)?;
        let path = self.spans_dir.join(format!("{hex}.span"));
        let bytes = fs::read(&path)
            .with_context(|| format!("failed to read verbatim span {}", path.display()))?;
        let actual_hash = hash_string(&blake3::hash(&bytes));
        if actual_hash != span_hash {
            bail!(
                "BLAKE3 integrity verification failed for {}: expected {}, computed {}",
                path.display(),
                span_hash,
                actual_hash
            );
        }
        Ok(bytes)
    }

    /// Read and BLAKE3-verify a span, decoding it as strict UTF-8 text.
    pub fn get_verbatim_text(&self, span_hash: &str) -> Result<String> {
        let bytes = self.get_verbatim_span(span_hash)?;
        String::from_utf8(bytes)
            .with_context(|| format!("verbatim span {span_hash} is not valid UTF-8"))
    }
}

/// Candidate EGM node linked to an off-prompt verbatim span in [`SpanArchive`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LinkedEgmNode {
    pub node_id: String,
    pub domain: String,
    pub entity: String,
    pub attribute: String,
    pub value: String,
    pub span_hash: String,
    pub resonance_hits: u32,
    pub verified_coactivations: u32,
    pub energy: f32,
    pub is_ground_truth: bool,
}

/// Verified sleep-replay row written to `sleep_consolidation_batch.jsonl`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SleepConsolidationItem {
    pub node_id: String,
    pub domain: String,
    pub entity: String,
    pub attribute: String,
    pub value: String,
    pub span_hash: String,
    pub verbatim_text: String,
    pub resonance_hits: u32,
    pub energy: f32,
}

/// Telemetry emitted by [`EgmSleepBatchPacker::pack_sleep_batch`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SleepPackReport {
    pub batch_path: PathBuf,
    pub items_packed: usize,
    pub tombstoned_excluded: usize,
    pub unverified_synthetic_excluded: usize,
    pub pruned_by_rrr: usize,
    pub batch_blake3: String,
}

/// Packs verified high-resonance ground-truth EGM nodes into an atomic
/// `sleep_consolidation_batch.jsonl` file ready for offline sleep distillation.
#[derive(Debug, Clone, Default)]
pub struct EgmSleepBatchPacker;

impl EgmSleepBatchPacker {
    /// Construct a new [`EgmSleepBatchPacker`].
    pub fn new() -> Self {
        Self
    }

    /// Filter `linked_nodes` through [`SleepGate`] tombstones, ground-truth
    /// provenance checks, and [`RrrRenormalizer`] selectionist consolidation,
    /// verify each surviving node's verbatim span via [`SpanArchive`], and
    /// atomically write `out_jsonl`.
    pub fn pack_sleep_batch(
        &self,
        archive: &SpanArchive,
        sleep_gate: &SleepGate,
        renormalizer: &RrrRenormalizer,
        linked_nodes: &[LinkedEgmNode],
        out_jsonl: &Path,
    ) -> Result<SleepPackReport> {
        let tombstoned_triples: BTreeSet<(&str, &str, &str)> = sleep_gate
            .eviction_history()
            .iter()
            .map(|ev| {
                (
                    ev.entity.as_str(),
                    ev.attribute.as_str(),
                    ev.evicted_value.as_str(),
                )
            })
            .collect();

        let mut tombstoned_excluded = 0usize;
        let mut unverified_synthetic_excluded = 0usize;
        let mut candidates: Vec<&LinkedEgmNode> = Vec::with_capacity(linked_nodes.len());
        let mut traces: Vec<MemoryTrace> = Vec::with_capacity(linked_nodes.len());

        for node in linked_nodes {
            let is_tombstoned = match sleep_gate.get_fact(&node.entity, &node.attribute) {
                Some(active) => active.value != node.value,
                None => tombstoned_triples.contains(&(
                    node.entity.as_str(),
                    node.attribute.as_str(),
                    node.value.as_str(),
                )),
            };
            if is_tombstoned {
                tombstoned_excluded += 1;
                continue;
            }

            if !node.is_ground_truth {
                unverified_synthetic_excluded += 1;
                continue;
            }

            let trace_idx = candidates.len();
            candidates.push(node);
            traces.push(MemoryTrace {
                id: trace_idx.to_string(),
                energy: node.energy,
                resonance_hits: node.resonance_hits,
                verified_coactivations: node.verified_coactivations,
                weight_vec: Vec::new(),
            });
        }

        let rrr_report = renormalizer.consolidate(&mut traces);

        let mut payload = Vec::new();
        for trace in &traces {
            let idx: usize = trace
                .id
                .parse()
                .with_context(|| format!("internal trace index '{}' is invalid", trace.id))?;
            let node = candidates
                .get(idx)
                .copied()
                .ok_or_else(|| anyhow!("missing candidate node at index {idx}"))?;

            let verbatim_text = archive.get_verbatim_text(&node.span_hash).with_context(|| {
                format!(
                    "failed to retrieve verified verbatim span for node '{}'",
                    node.node_id
                )
            })?;

            let item = SleepConsolidationItem {
                node_id: node.node_id.clone(),
                domain: node.domain.clone(),
                entity: node.entity.clone(),
                attribute: node.attribute.clone(),
                value: node.value.clone(),
                span_hash: node.span_hash.clone(),
                verbatim_text,
                resonance_hits: node.resonance_hits,
                energy: trace.energy,
            };

            let line = serde_json::to_string(&item).with_context(|| {
                format!("failed to serialize SleepConsolidationItem '{}'", node.node_id)
            })?;
            payload.extend_from_slice(line.as_bytes());
            payload.push(b'\n');
        }

        let batch_blake3 = hash_string(&blake3::hash(&payload));
        atomic_write_bytes(out_jsonl, &payload)?;

        Ok(SleepPackReport {
            batch_path: out_jsonl.to_path_buf(),
            items_packed: traces.len(),
            tombstoned_excluded,
            unverified_synthetic_excluded,
            pruned_by_rrr: rrr_report.pruned_count,
            batch_blake3,
        })
    }
}

/// Telemetry returned by [`post_sleep_synaptic_reset`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SynapticResetReport {
    pub fast_bands_zeroed: usize,
    pub kv_tokens_cleared: usize,
    pub reset_us: u64,
}

/// Atomically reset fast wake buffers (`Fast` and `Mid` continuum bands) and
/// active KV occupancy in `micro_sleep` after sleep consolidation passes
/// validation, while preserving consolidated `Slow` and `Sleep` bands.
pub fn post_sleep_synaptic_reset(
    continuum: &mut ContinuumMemorySystem,
    micro_sleep: &mut EvictionBoundaryMicroSleep,
) -> SynapticResetReport {
    let started = Instant::now();

    zero_wake_band(&mut continuum.fast);
    zero_wake_band(&mut continuum.mid);
    let fast_bands_zeroed = 2usize;

    let kv_tokens_cleared = micro_sleep.kv_len.max(micro_sleep.kv_span.len());
    micro_sleep.kv_len = 0;
    micro_sleep.kv_span.clear();
    if kv_tokens_cleared > 0 {
        micro_sleep.total_tokens_evicted = micro_sleep
            .total_tokens_evicted
            .saturating_add(kv_tokens_cleared);
    }

    let reset_us = started.elapsed().as_micros() as u64;
    SynapticResetReport {
        fast_bands_zeroed,
        kv_tokens_cleared,
        reset_us,
    }
}

fn zero_wake_band(band: &mut MemoryClockBand) {
    band.fast_weights.fill(0.0);
    band.residual_vk.fill(0.0);
    band.residual_kk.fill(0.0);
    band.residual_key_acc.fill(0.0);
    band.residual_surprise_acc = 0.0;
    band.residual_steps = 0;
    band.last_write_rate = 0.0;
    band.last_erase_rate = 0.0;
}

fn hex_from_span_hash(span_hash: &str) -> Result<&str> {
    let hex = span_hash
        .strip_prefix("blake3:")
        .ok_or_else(|| anyhow!("span hash '{span_hash}' must start with 'blake3:'"))?;
    if hex.len() != 64
        || !hex
            .bytes()
            .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
    {
        bail!("span hash '{span_hash}' has invalid 64-char lowercase hex digest");
    }
    Ok(hex)
}

fn atomic_write_bytes(dest: &Path, bytes: &[u8]) -> Result<()> {
    let parent = dest
        .parent()
        .ok_or_else(|| anyhow!("destination {} has no parent directory", dest.display()))?;
    fs::create_dir_all(parent)
        .with_context(|| format!("failed to create directory {}", parent.display()))?;

    let file_name = dest
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| anyhow!("destination {} has invalid file name", dest.display()))?;
    let seq = ATOMIC_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_path = parent.join(format!(".{file_name}.{}.{seq}.tmp", std::process::id()));

    let write_res = (|| -> Result<()> {
        let mut tmp_file = OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&tmp_path)
            .with_context(|| format!("failed to create temp file {}", tmp_path.display()))?;
        tmp_file
            .write_all(bytes)
            .with_context(|| format!("failed to write temp file {}", tmp_path.display()))?;
        tmp_file
            .sync_all()
            .with_context(|| format!("failed to sync temp file {}", tmp_path.display()))?;
        drop(tmp_file);
        fs::rename(&tmp_path, dest).with_context(|| {
            format!(
                "failed to atomically rename {} -> {}",
                tmp_path.display(),
                dest.display()
            )
        })?;
        Ok(())
    })();

    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::continuum_memory::TemporalFact;
    use tempfile::TempDir;

    #[test]
    fn test_span_archive_stores_retrieves_and_fails_closed_on_tampering() {
        let temp = TempDir::new().unwrap();
        let mut archive = SpanArchive::open(temp.path()).unwrap();

        let verbatim = b"fn verify_epoch_hash(digest: &[u8; 32]) -> bool { digest.len() == 32 }";
        let record = archive
            .put_verbatim_span(
                "rust",
                "EpochVerifier",
                "implementation",
                verbatim,
                "src/epoch.rs:L12",
            )
            .unwrap();

        assert!(record.span_hash.starts_with("blake3:"));
        assert_eq!(record.byte_len, verbatim.len());
        assert!(archive.span_path(&record.span_hash).unwrap().exists());
        assert!(archive.index_path().exists());

        let loaded = archive.get_verbatim_span(&record.span_hash).unwrap();
        assert_eq!(loaded, verbatim);

        // Re-open archive from disk to confirm index persistence.
        let reopened = SpanArchive::open(temp.path()).unwrap();
        assert_eq!(reopened.len(), 1);
        assert_eq!(reopened.get_record(&record.span_hash), Some(&record));

        // Reject malformed or path-traversal span hashes.
        assert!(reopened.get_verbatim_span("blake3:../../etc/passwd").is_err());
        assert!(reopened.get_verbatim_span("deadbeef").is_err());

        // Tamper with the stored .span file on disk and verify fail-closed rejection.
        let span_file = reopened.span_path(&record.span_hash).unwrap();
        let mut tampered = fs::read(&span_file).unwrap();
        tampered[0] ^= 0xff;
        fs::write(&span_file, &tampered).unwrap();

        let err = reopened
            .get_verbatim_span(&record.span_hash)
            .expect_err("tampered span must fail BLAKE3 verification");
        assert!(err.to_string().contains("BLAKE3 integrity verification failed"));
    }

    #[test]
    fn test_egm_sleep_batch_packer_filters_and_packs_verified_spans() {
        let temp = TempDir::new().unwrap();
        let mut archive = SpanArchive::open(temp.path()).unwrap();

        let span_stale = archive
            .put_verbatim_span("ops", "Gateway", "port", b"port = 8080 (legacy)", "cfg_v1")
            .unwrap();
        let span_synth = archive
            .put_verbatim_span("ops", "Gateway", "tls", b"synthetic unverified guess", "synth")
            .unwrap();
        let span_weak = archive
            .put_verbatim_span("ops", "Gateway", "note", b"single unverified hit", "trace_1")
            .unwrap();
        let span_valid = archive
            .put_verbatim_span(
                "ops",
                "Gateway",
                "port",
                b"port = 9443 (verified TLS)",
                "cfg_v2",
            )
            .unwrap();

        let mut sleep_gate = SleepGate::new();
        assert!(sleep_gate
            .ingest_fact(TemporalFact::new("Gateway", "port", "8080", 1, 0.7, false))
            .is_none());
        let eviction = sleep_gate
            .ingest_fact(TemporalFact::new("Gateway", "port", "9443", 2, 0.99, true))
            .expect("newer verified fact must evict stale 8080 value");
        assert_eq!(eviction.evicted_value, "8080");

        let renormalizer = RrrRenormalizer::new(2, 1.0, 0.35);

        let nodes = vec![
            LinkedEgmNode {
                node_id: "node_stale".to_string(),
                domain: "ops".to_string(),
                entity: "Gateway".to_string(),
                attribute: "port".to_string(),
                value: "8080".to_string(),
                span_hash: span_stale.span_hash.clone(),
                resonance_hits: 10,
                verified_coactivations: 5,
                energy: 0.9,
                is_ground_truth: true,
            },
            LinkedEgmNode {
                node_id: "node_synthetic".to_string(),
                domain: "ops".to_string(),
                entity: "Gateway".to_string(),
                attribute: "tls".to_string(),
                value: "enabled".to_string(),
                span_hash: span_synth.span_hash.clone(),
                resonance_hits: 8,
                verified_coactivations: 4,
                energy: 0.8,
                is_ground_truth: false,
            },
            LinkedEgmNode {
                node_id: "node_weak".to_string(),
                domain: "ops".to_string(),
                entity: "Gateway".to_string(),
                attribute: "note".to_string(),
                value: "transient".to_string(),
                span_hash: span_weak.span_hash.clone(),
                resonance_hits: 1,
                verified_coactivations: 0,
                energy: 0.2,
                is_ground_truth: true,
            },
            LinkedEgmNode {
                node_id: "node_verified".to_string(),
                domain: "ops".to_string(),
                entity: "Gateway".to_string(),
                attribute: "port".to_string(),
                value: "9443".to_string(),
                span_hash: span_valid.span_hash.clone(),
                resonance_hits: 5,
                verified_coactivations: 3,
                energy: 0.6,
                is_ground_truth: true,
            },
        ];

        let out_jsonl = temp.path().join("sleep_consolidation_batch.jsonl");
        let packer = EgmSleepBatchPacker::new();
        let report = packer
            .pack_sleep_batch(&archive, &sleep_gate, &renormalizer, &nodes, &out_jsonl)
            .unwrap();

        assert_eq!(report.batch_path, out_jsonl);
        assert_eq!(report.items_packed, 1);
        assert_eq!(report.tombstoned_excluded, 1);
        assert_eq!(report.unverified_synthetic_excluded, 1);
        assert_eq!(report.pruned_by_rrr, 1);

        let raw_batch = fs::read(&out_jsonl).unwrap();
        assert_eq!(report.batch_blake3, hash_string(&blake3::hash(&raw_batch)));

        let lines: Vec<&str> = std::str::from_utf8(&raw_batch).unwrap().lines().collect();
        assert_eq!(lines.len(), 1);

        let item: SleepConsolidationItem = serde_json::from_str(lines[0]).unwrap();
        assert_eq!(item.node_id, "node_verified");
        assert_eq!(item.value, "9443");
        assert_eq!(item.span_hash, span_valid.span_hash);
        assert_eq!(item.verbatim_text, "port = 9443 (verified TLS)");
        assert_eq!(item.resonance_hits, 5);
        assert!((item.energy - 1.0).abs() < 1e-5);

        // Tampering with the surviving ground-truth span on disk must fail closed.
        let valid_path = archive.span_path(&span_valid.span_hash).unwrap();
        fs::write(&valid_path, b"corrupted payload").unwrap();
        assert!(packer
            .pack_sleep_batch(&archive, &sleep_gate, &renormalizer, &nodes, &out_jsonl)
            .is_err());
    }

    #[test]
    fn test_post_sleep_synaptic_reset_zeroes_fast_wake_buffers_under_1ms() {
        let dim = 8;
        let mut cms = ContinuumMemorySystem::new(dim);
        let mut micro_sleep = EvictionBoundaryMicroSleep::new(32, 2);

        let k = vec![1.0, 0.0, 0.0, 0.0, 0.5, -0.5, 0.25, 0.0];
        let v = vec![0.2, 0.8, -0.4, 0.1, 0.3, 0.6, -0.2, 0.7];

        // Advance beyond Slow boundary (256) and leave residual/KV wake state active.
        for _ in 0..260 {
            cms.step_observe(&k, &v, 0.9);
        }
        for _ in 0..10 {
            micro_sleep.observe_kv_token(k.clone(), v.clone(), 0.85, &mut cms);
        }

        assert!(cms.fast.fast_weights.iter().any(|&w| w.abs() > 1e-6));
        assert!(cms.mid.fast_weights.iter().any(|&w| w.abs() > 1e-6));
        assert!(cms.mid.residual_steps > 0);
        assert!(cms.slow.fast_weights.iter().any(|&w| w.abs() > 1e-6));
        assert_eq!(micro_sleep.kv_len, 10);
        assert_eq!(micro_sleep.kv_span.len(), 10);

        let slow_snapshot = cms.slow.fast_weights.clone();

        let report = post_sleep_synaptic_reset(&mut cms, &mut micro_sleep);

        assert_eq!(report.fast_bands_zeroed, 2);
        assert_eq!(report.kv_tokens_cleared, 10);
        assert!(
            report.reset_us < 1_000,
            "post_sleep_synaptic_reset took {} us (expected < 1000 us)",
            report.reset_us
        );

        assert!(cms.fast.fast_weights.iter().all(|&w| w == 0.0));
        assert!(cms.fast.residual_vk.iter().all(|&w| w == 0.0));
        assert!(cms.fast.residual_kk.iter().all(|&w| w == 0.0));
        assert!(cms.fast.residual_key_acc.iter().all(|&w| w == 0.0));
        assert_eq!(cms.fast.residual_steps, 0);

        assert!(cms.mid.fast_weights.iter().all(|&w| w == 0.0));
        assert!(cms.mid.residual_vk.iter().all(|&w| w == 0.0));
        assert!(cms.mid.residual_kk.iter().all(|&w| w == 0.0));
        assert!(cms.mid.residual_key_acc.iter().all(|&w| w == 0.0));
        assert_eq!(cms.mid.residual_steps, 0);

        assert_eq!(cms.slow.fast_weights, slow_snapshot);
        assert_eq!(micro_sleep.kv_len, 0);
        assert!(micro_sleep.kv_span.is_empty());
    }
}

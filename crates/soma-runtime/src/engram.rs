// SPDX-License-Identifier: Apache-2.0
//! Pure-Rust Contrastive Engram Engine and `.lobe` Cartridge Exporter.
//!
//! Provides:
//! - [`EngramLifecycle`] and [`EngramRecord`]: structured epistemic engram
//!   records with bounded `[0.0, 1.0]` surprise, conflict tracking, streak
//!   counters, and BLAKE3 hex identifiers.
//! - [`BlockSparseHrrPacker`]: 16-block × 256-dim (`4096 × f32`, exact
//!   `16,384`-byte payload) block-sparse Holographic Reduced Representation
//!   (HRR) packer with deterministic BLAKE3-seeded hypervectors, circular
//!   convolution binding (`bind_256`), correlation unbinding (`unbind_256`),
//!   contrastive trap subtraction, iterative orthogonal cleanup, and atomic
//!   `.safetensors` serialization (`"egm_engram_bank"`).
//! - [`EngramBank`]: deduplicating ingest/merge store, labile reconsolidation
//!   patching, verified pass graduation to `Crystallized`, ZPD priority batch
//!   sampling, and `<domain>.lobe` cartridge export (`egm.safetensors` +
//!   `lobe.json`).

use safetensors::tensor::TensorView;
use safetensors::Dtype;
use serde::{Deserialize, Serialize};
use soma_core::blake3;
use std::collections::HashMap;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

/// Number of sparse HRR blocks in a packed engram bank.
pub const NUM_BLOCKS: usize = 16;

/// Dimensionality of each sparse HRR block.
pub const BLOCK_DIM: usize = 256;

/// Total `f32` element count (`16 × 256 = 4096`).
pub const ENGRAM_DIM: usize = NUM_BLOCKS * BLOCK_DIM;

/// Exact byte size of the `4096 × f32` tensor payload (`16,384` bytes).
pub const ENGRAM_PAYLOAD_BYTES: usize = ENGRAM_DIM * std::mem::size_of::<f32>();

/// Default contrastive subtraction coefficient for `rejected_trap`.
pub const DEFAULT_CONTRASTIVE_ALPHA: f32 = 0.35;

/// Default number of iterative orthogonal cleanup passes per block.
pub const DEFAULT_CLEANUP_ITERS: usize = 4;

/// Default multiplicative surprise decay per verified pass.
pub const DEFAULT_SURPRISE_DECAY: f32 = 0.5;

/// Default priority multiplier applied to `Labile` engrams in ZPD sampling.
pub const DEFAULT_LABILE_BOOST: f32 = 2.0;

/// Canonical tensor name stored inside `egm.safetensors`.
pub const EGM_ENGRAM_TENSOR_NAME: &str = "egm_engram_bank";

/// Format identifier written into `lobe.json`.
pub const LOBE_FORMAT_VERSION: &str = "soma.lobe/1.0";

static ATOMIC_SEQ: AtomicU64 = AtomicU64::new(0);

/// Lifecycle state of an engram in [`EngramBank`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum EngramLifecycle {
    #[default]
    Active,
    Labile,
    Crystallized,
    Archived,
}

/// Epistemic engram record tracking cue/invariant binding, contrastive actions,
/// surprise/conflict scores, and reconsolidation lifecycle.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EngramRecord {
    pub engram_id: String,
    pub domain: String,
    pub cue_key: String,
    pub invariant: String,
    pub winning_action: String,
    pub rejected_trap: Option<String>,
    pub span_hash: String,
    pub surprise: f32,
    pub conflict_score: f32,
    pub pass_streak: u32,
    pub fail_count: u32,
    pub merge_count: u32,
    pub lifecycle: EngramLifecycle,
    pub version: u64,
}

impl EngramRecord {
    /// Construct an [`EngramRecord`] with a deterministic BLAKE3 hex
    /// identifier derived from `(domain, cue_key, invariant)` and bounded
    /// `surprise` in `[0.0, 1.0]`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        domain: impl Into<String>,
        cue_key: impl Into<String>,
        invariant: impl Into<String>,
        winning_action: impl Into<String>,
        rejected_trap: Option<String>,
        span_hash: impl Into<String>,
        surprise: f32,
        conflict_score: f32,
    ) -> Self {
        let domain = domain.into();
        let cue_key = cue_key.into();
        let invariant = invariant.into();
        let engram_id = compute_engram_id(&domain, &cue_key, &invariant);
        Self {
            engram_id,
            domain,
            cue_key,
            invariant,
            winning_action: winning_action.into(),
            rejected_trap,
            span_hash: span_hash.into(),
            surprise: clamp_unit(surprise),
            conflict_score: sanitize_nonneg(conflict_score),
            pass_streak: 0,
            fail_count: 0,
            merge_count: 0,
            lifecycle: EngramLifecycle::Active,
            version: 1,
        }
    }
}

/// Compute lowercase 64-character BLAKE3 hex digest for arbitrary bytes.
pub fn blake3_hex(bytes: &[u8]) -> String {
    let digest = blake3::hash(bytes);
    let mut out = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

/// Deterministically compute the BLAKE3 hex `engram_id` for `(domain, cue_key, invariant)`.
pub fn compute_engram_id(domain: &str, cue_key: &str, invariant: &str) -> String {
    let mut buf = Vec::with_capacity(16 + domain.len() + cue_key.len() + invariant.len() + 12);
    buf.extend_from_slice(b"soma.engram/1.0:");
    for part in [domain, cue_key, invariant] {
        buf.extend_from_slice(&(part.len() as u32).to_le_bytes());
        buf.extend_from_slice(part.as_bytes());
    }
    blake3_hex(&buf)
}

#[inline]
fn clamp_unit(val: f32) -> f32 {
    if val.is_finite() {
        val.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

#[inline]
fn sanitize_nonneg(val: f32) -> f32 {
    if val.is_finite() {
        val.max(0.0)
    } else {
        0.0
    }
}

/// 16-block × 256-dim (`4096 × f32`) block-sparse HRR contrastive packer and
/// `16,384`-byte `.safetensors` writer.
#[derive(Debug, Clone)]
pub struct BlockSparseHrrPacker {
    pub alpha: f32,
    pub cleanup_iters: usize,
}

impl Default for BlockSparseHrrPacker {
    fn default() -> Self {
        Self {
            alpha: DEFAULT_CONTRASTIVE_ALPHA,
            cleanup_iters: DEFAULT_CLEANUP_ITERS,
        }
    }
}

impl BlockSparseHrrPacker {
    /// Create a packer with default `alpha = 0.35` and `cleanup_iters = 4`.
    pub fn new() -> Self {
        Self::default()
    }

    /// Create a packer with a custom contrastive subtraction weight `alpha`.
    pub fn with_alpha(alpha: f32) -> Self {
        Self {
            alpha: sanitize_nonneg(alpha),
            cleanup_iters: DEFAULT_CLEANUP_ITERS,
        }
    }

    /// Deterministically select the block index in `[0, 16)` via `blake3(cue_key) % 16`.
    pub fn block_for_cue(cue_key: &str) -> usize {
        let digest = blake3::hash(cue_key.as_bytes());
        (digest[0] as usize) % NUM_BLOCKS
    }

    /// Generate a deterministic BLAKE3-seeded unit-norm 256-dim hypervector for `token`.
    pub fn token_vec(token: &str) -> [f32; BLOCK_DIM] {
        let mut raw = [0.0_f64; BLOCK_DIM];
        let token_bytes = token.as_bytes();
        // 32 hashes × 8 u32 lanes = 256 dimensions.
        for chunk_idx in 0..(BLOCK_DIM / 8) {
            let mut input = Vec::with_capacity(14 + token_bytes.len());
            input.extend_from_slice(b"soma.hrr/256:");
            input.extend_from_slice(&(chunk_idx as u32).to_le_bytes());
            input.extend_from_slice(token_bytes);
            let digest = blake3::hash(&input);
            for lane in 0..8 {
                let off = lane * 4;
                let word = u32::from_le_bytes([
                    digest[off],
                    digest[off + 1],
                    digest[off + 2],
                    digest[off + 3],
                ]);
                // Symmetric zero-mean projection in (-1.0, 1.0).
                let v = ((word as f64 + 0.5) / (u32::MAX as f64 + 1.0)) * 2.0 - 1.0;
                raw[chunk_idx * 8 + lane] = v;
            }
        }
        normalize_f64_to_f32(&raw)
    }

    /// Circular convolution binding (`a ⊛ b`) over 256 dimensions.
    pub fn bind_256(a: &[f32; BLOCK_DIM], b: &[f32; BLOCK_DIM]) -> [f32; BLOCK_DIM] {
        let mut acc = [0.0_f64; BLOCK_DIM];
        for i in 0..BLOCK_DIM {
            let ai = a[i] as f64;
            if ai == 0.0 {
                continue;
            }
            for j in 0..BLOCK_DIM {
                let k = (i + j) & (BLOCK_DIM - 1);
                acc[k] += ai * (b[j] as f64);
            }
        }
        let mut out = [0.0_f32; BLOCK_DIM];
        for (dst, &src) in out.iter_mut().zip(acc.iter()) {
            *dst = src as f32;
        }
        out
    }

    /// Circular correlation unbinding (`key ★ bound`), approximate inverse of
    /// [`Self::bind_256`].
    pub fn unbind_256(bound: &[f32; BLOCK_DIM], key: &[f32; BLOCK_DIM]) -> [f32; BLOCK_DIM] {
        let mut acc = [0.0_f64; BLOCK_DIM];
        for j in 0..BLOCK_DIM {
            let mut sum = 0.0_f64;
            for i in 0..BLOCK_DIM {
                let k = (i + j) & (BLOCK_DIM - 1);
                sum += (key[i] as f64) * (bound[k] as f64);
            }
            acc[j] = sum;
        }
        let mut out = [0.0_f32; BLOCK_DIM];
        for (dst, &src) in out.iter_mut().zip(acc.iter()) {
            *dst = src as f32;
        }
        out
    }

    /// Pack non-archived [`EngramRecord`] entries into a `4096 × f32` block-sparse
    /// HRR bank using contrastive trap subtraction and iterative orthogonal cleanup.
    pub fn pack_with_cleanup(&self, records: &[EngramRecord]) -> [f32; ENGRAM_DIM] {
        let mut by_block: [Vec<BlockItem>; NUM_BLOCKS] = std::array::from_fn(|_| Vec::new());

        for rec in records {
            if rec.lifecycle == EngramLifecycle::Archived {
                continue;
            }
            let block_idx = Self::block_for_cue(&rec.cue_key);
            let cue_vec = Self::token_vec(&rec.cue_key);
            let inv_vec = Self::token_vec(&rec.invariant);
            let win_vec = Self::token_vec(&rec.winning_action);

            let pos_raw = Self::bind_256(&cue_vec, &Self::bind_256(&inv_vec, &win_vec));
            let pos = normalize_f32_to_f64(&pos_raw);

            let neg = rec.rejected_trap.as_ref().map(|trap| {
                let trap_vec = Self::token_vec(trap);
                let neg_raw = Self::bind_256(&cue_vec, &Self::bind_256(&inv_vec, &trap_vec));
                (trap == &rec.winning_action, normalize_f32_to_f64(&neg_raw))
            });

            let weight = 1.0_f64 + 0.5_f64 * (clamp_unit(rec.surprise) as f64);
            by_block[block_idx].push(BlockItem { pos, neg, weight });
        }

        let alpha = self.alpha as f64;
        let mut packed = [0.0_f32; ENGRAM_DIM];

        for (block_idx, items) in by_block.iter().enumerate() {
            if items.is_empty() {
                continue;
            }
            let mut acc = [0.0_f64; BLOCK_DIM];

            // Phase 1: Incremental orthogonalized residual accumulation against
            // already-packed block superposition to minimize cross-talk.
            for item in items {
                let mut delta = [0.0_f64; BLOCK_DIM];
                for d in 0..BLOCK_DIM {
                    delta[d] = item.weight * item.pos[d];
                    if let Some((_, ref neg_vec)) = item.neg {
                        delta[d] -= alpha * item.weight * neg_vec[d];
                    }
                }

                let acc_norm_sq = dot_f64(&acc, &acc);
                if acc_norm_sq > 1.0e-12 {
                    let proj = dot_f64(&delta, &acc) / acc_norm_sq;
                    for d in 0..BLOCK_DIM {
                        delta[d] -= proj * acc[d];
                    }
                }

                for d in 0..BLOCK_DIM {
                    acc[d] += delta[d];
                }
            }

            // Phase 2: Iterative projection cleanup to sharpen positive targets
            // and suppress contrastive traps under shared-block superposition.
            let step = 0.5_f64;
            for _ in 0..self.cleanup_iters {
                for item in items {
                    match item.neg {
                        Some((false, ref neg_vec)) => {
                            let cur_pos = dot_f64(&acc, &item.pos);
                            let err_pos = item.weight - cur_pos;
                            for d in 0..BLOCK_DIM {
                                acc[d] += step * err_pos * item.pos[d];
                            }

                            let cur_neg = dot_f64(&acc, neg_vec);
                            let err_neg = (-alpha * item.weight) - cur_neg;
                            for d in 0..BLOCK_DIM {
                                acc[d] += step * err_neg * neg_vec[d];
                            }
                        }
                        Some((true, _)) => {
                            let target = item.weight * (1.0 - alpha);
                            let cur_pos = dot_f64(&acc, &item.pos);
                            let err_pos = target - cur_pos;
                            for d in 0..BLOCK_DIM {
                                acc[d] += step * err_pos * item.pos[d];
                            }
                        }
                        None => {
                            let cur_pos = dot_f64(&acc, &item.pos);
                            let err_pos = item.weight - cur_pos;
                            for d in 0..BLOCK_DIM {
                                acc[d] += step * err_pos * item.pos[d];
                            }
                        }
                    }
                }
            }

            // Phase 3: Normalize per-block energy to unit L2 norm.
            let norm_sq = dot_f64(&acc, &acc);
            if norm_sq > 1.0e-12 && norm_sq.is_finite() {
                let inv_norm = 1.0 / norm_sq.sqrt();
                let base = block_idx * BLOCK_DIM;
                for d in 0..BLOCK_DIM {
                    packed[base + d] = (acc[d] * inv_norm) as f32;
                }
            }
        }

        packed
    }

    /// Query a packed `4096 × f32` bank for `(cue_key, invariant, candidate)` by
    /// correlation-unbinding `cue_key` and `invariant` from the target block and
    /// returning cosine similarity against `token_vec(candidate)`.
    pub fn score_candidate(
        packed: &[f32; ENGRAM_DIM],
        cue_key: &str,
        invariant: &str,
        candidate: &str,
    ) -> f32 {
        let block_idx = Self::block_for_cue(cue_key);
        let base = block_idx * BLOCK_DIM;
        let mut block = [0.0_f32; BLOCK_DIM];
        block.copy_from_slice(&packed[base..base + BLOCK_DIM]);

        let cue_vec = Self::token_vec(cue_key);
        let inv_vec = Self::token_vec(invariant);
        let cand_vec = Self::token_vec(candidate);

        let unbound_cue = Self::unbind_256(&block, &cue_vec);
        let unbound_action = Self::unbind_256(&unbound_cue, &inv_vec);
        cosine_similarity_256(&unbound_action, &cand_vec)
    }

    /// Serialize `packed` (`4096 × f32`, exact `16,384` bytes payload) under tensor
    /// key `"egm_engram_bank"` (`Dtype::F32`, shape `[4096]`), write atomically via
    /// temp file + sync + rename, and return the BLAKE3 hex digest of the file.
    pub fn write_egm_safetensors(
        packed: &[f32; ENGRAM_DIM],
        out_path: &Path,
    ) -> Result<String, String> {
        let mut payload = Vec::with_capacity(ENGRAM_PAYLOAD_BYTES);
        for &val in packed.iter() {
            payload.extend_from_slice(&val.to_le_bytes());
        }
        if payload.len() != ENGRAM_PAYLOAD_BYTES {
            return Err(format!(
                "egm payload size mismatch: expected {ENGRAM_PAYLOAD_BYTES}, got {}",
                payload.len()
            ));
        }

        let view = TensorView::new(Dtype::F32, vec![ENGRAM_DIM], &payload)
            .map_err(|e| format!("failed to construct TensorView: {e}"))?;

        let mut metadata = HashMap::new();
        metadata.insert("schema".to_string(), "soma.egm_engram/1.0".to_string());
        metadata.insert("dim".to_string(), ENGRAM_DIM.to_string());
        metadata.insert("bytes".to_string(), ENGRAM_PAYLOAD_BYTES.to_string());
        metadata.insert("blocks".to_string(), NUM_BLOCKS.to_string());
        metadata.insert("block_dim".to_string(), BLOCK_DIM.to_string());

        let serialized = safetensors::serialize([(EGM_ENGRAM_TENSOR_NAME, view)], &Some(metadata))
            .map_err(|e| format!("failed to serialize egm safetensors: {e}"))?;

        atomic_write_bytes(out_path, &serialized)?;
        Ok(blake3_hex(&serialized))
    }
}

struct BlockItem {
    pos: [f64; BLOCK_DIM],
    neg: Option<(bool, [f64; BLOCK_DIM])>,
    weight: f64,
}

/// Summary of an individual engram inside `lobe.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LobeEngramSummary {
    pub engram_id: String,
    pub cue_key: String,
    pub invariant: String,
    pub winning_action: String,
    pub has_rejected_trap: bool,
    pub surprise: f32,
    pub conflict_score: f32,
    pub pass_streak: u32,
    pub fail_count: u32,
    pub merge_count: u32,
    pub lifecycle: EngramLifecycle,
    pub version: u64,
}

/// JSON manifest written to `<domain>.lobe/lobe.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LobeManifest {
    pub format: String,
    pub domain: String,
    pub engram_count: usize,
    pub contrastive_count: usize,
    pub egm_blake3: String,
    pub engrams: Vec<LobeEngramSummary>,
}

/// Result returned by [`EngramBank::export_lobe_cartridge`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LobeExportSummary {
    pub domain: String,
    pub lobe_dir: PathBuf,
    pub egm_path: PathBuf,
    pub manifest_path: PathBuf,
    pub engram_count: usize,
    pub contrastive_count: usize,
    pub egm_blake3: String,
    pub tensor_payload_bytes: usize,
}

/// In-memory epistemic engram store supporting skeleton deduplication, labile
/// reconsolidation, verified graduation, ZPD sampling, and `.lobe` export.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct EngramBank {
    records: Vec<EngramRecord>,
    by_id: HashMap<String, usize>,
    by_skeleton: HashMap<(String, String, String), usize>,
}

impl EngramBank {
    /// Construct an empty [`EngramBank`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of distinct engram records in the bank.
    pub fn len(&self) -> usize {
        self.records.len()
    }

    /// Return `true` when the bank holds no engram records.
    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    /// Look up an engram by `engram_id`.
    pub fn get(&self, engram_id: &str) -> Option<&EngramRecord> {
        self.by_id.get(engram_id).map(|&idx| &self.records[idx])
    }

    /// Return a slice of all stored [`EngramRecord`] entries.
    pub fn records(&self) -> &[EngramRecord] {
        &self.records
    }

    /// Ingest a record or merge it into an existing record sharing the same
    /// `(domain, cue_key, invariant)` skeleton.
    ///
    /// On merge, increments `merge_count`, updates `winning_action` /
    /// `rejected_trap` when the incoming record is newer (`version`) or carries
    /// higher `surprise`, and bumps `version`. Returns the canonical `engram_id`.
    pub fn ingest_or_merge(&mut self, mut record: EngramRecord) -> String {
        record.surprise = clamp_unit(record.surprise);
        record.conflict_score = sanitize_nonneg(record.conflict_score);

        let skeleton = (
            record.domain.clone(),
            record.cue_key.clone(),
            record.invariant.clone(),
        );

        if let Some(&idx) = self.by_skeleton.get(&skeleton) {
            let existing = &mut self.records[idx];
            existing.merge_count = existing.merge_count.saturating_add(1);

            let newer_or_higher_surprise =
                record.version > existing.version || record.surprise > existing.surprise;
            if newer_or_higher_surprise {
                if existing.winning_action != record.winning_action
                    && record.rejected_trap.is_none()
                    && existing.rejected_trap.is_none()
                {
                    existing.rejected_trap = Some(existing.winning_action.clone());
                }
                existing.winning_action = record.winning_action;
                if let Some(trap) = record.rejected_trap {
                    existing.rejected_trap = Some(trap);
                }
                if !record.span_hash.is_empty() {
                    existing.span_hash = record.span_hash;
                }
                if record.version > existing.version {
                    existing.surprise = record.surprise;
                } else {
                    existing.surprise = existing.surprise.max(record.surprise);
                }
            } else if existing.rejected_trap.is_none() && record.rejected_trap.is_some() {
                existing.rejected_trap = record.rejected_trap;
            }

            existing.conflict_score = existing.conflict_score.max(record.conflict_score);
            existing.version = existing.version.max(record.version).saturating_add(1);
            return existing.engram_id.clone();
        }

        if record.engram_id.is_empty() {
            record.engram_id =
                compute_engram_id(&record.domain, &record.cue_key, &record.invariant);
        }
        if record.version == 0 {
            record.version = 1;
        }
        let id = record.engram_id.clone();
        let idx = self.records.len();
        self.records.push(record);
        self.by_id.insert(id.clone(), idx);
        self.by_skeleton.insert(skeleton, idx);
        id
    }

    /// Transition an engram to [`EngramLifecycle::Labile`], increment `fail_count`,
    /// reset `pass_streak = 0`, demote the previous `winning_action` to
    /// `rejected_trap`, and install `repair_action`.
    pub fn mark_labile_and_patch(
        &mut self,
        engram_id: &str,
        repair_action: &str,
        new_surprise: f32,
    ) -> bool {
        let Some(&idx) = self.by_id.get(engram_id) else {
            return false;
        };
        let rec = &mut self.records[idx];
        rec.lifecycle = EngramLifecycle::Labile;
        rec.fail_count = rec.fail_count.saturating_add(1);
        rec.pass_streak = 0;
        let old_action = std::mem::replace(&mut rec.winning_action, repair_action.to_string());
        rec.rejected_trap = Some(old_action);
        rec.surprise = clamp_unit(new_surprise);
        rec.version = rec.version.saturating_add(1);
        true
    }

    /// Record a verified pass: increment `pass_streak`, decay `surprise`, and
    /// graduate to [`EngramLifecycle::Crystallized`] when
    /// `pass_streak >= required_streak && surprise <= max_surprise_to_graduate`.
    pub fn record_verified_pass(
        &mut self,
        engram_id: &str,
        max_surprise_to_graduate: f32,
        required_streak: u32,
    ) -> Option<EngramLifecycle> {
        let &idx = self.by_id.get(engram_id)?;
        let rec = &mut self.records[idx];
        rec.pass_streak = rec.pass_streak.saturating_add(1);
        rec.surprise = clamp_unit(rec.surprise * DEFAULT_SURPRISE_DECAY);

        let max_surprise = clamp_unit(max_surprise_to_graduate);
        if rec.lifecycle != EngramLifecycle::Archived
            && rec.pass_streak >= required_streak
            && rec.surprise <= max_surprise
        {
            rec.lifecycle = EngramLifecycle::Crystallized;
        }
        rec.version = rec.version.saturating_add(1);
        Some(rec.lifecycle)
    }

    /// Rank non-archived, non-crystallized engrams descending by Zone of Proximal
    /// Development (ZPD) priority: `surprise * (1.0 + conflict_score) * labile_boost`.
    pub fn sample_zpd_batch(&self, max_items: usize) -> Vec<&EngramRecord> {
        if max_items == 0 {
            return Vec::new();
        }
        let mut ranked: Vec<(f32, &EngramRecord)> = self
            .records
            .iter()
            .filter(|rec| {
                !matches!(
                    rec.lifecycle,
                    EngramLifecycle::Archived | EngramLifecycle::Crystallized
                )
            })
            .map(|rec| {
                let labile_boost = if rec.lifecycle == EngramLifecycle::Labile {
                    DEFAULT_LABILE_BOOST
                } else {
                    1.0
                };
                let priority =
                    clamp_unit(rec.surprise) * (1.0 + sanitize_nonneg(rec.conflict_score)) * labile_boost;
                (priority, rec)
            })
            .collect();

        ranked.sort_by(|a, b| {
            b.0.total_cmp(&a.0)
                .then_with(|| a.1.engram_id.cmp(&b.1.engram_id))
        });
        ranked.truncate(max_items);
        ranked.into_iter().map(|(_, rec)| rec).collect()
    }

    /// Export all non-archived engrams belonging to `domain` into
    /// `<out_root>/<domain>.lobe/egm.safetensors` (`16,384`-byte payload) and
    /// `<out_root>/<domain>.lobe/lobe.json` (`format = "soma.lobe/1.0"`).
    pub fn export_lobe_cartridge(
        &self,
        domain: &str,
        out_root: &Path,
    ) -> Result<LobeExportSummary, String> {
        let clean_domain = domain.trim();
        if clean_domain.is_empty()
            || clean_domain.contains('/')
            || clean_domain.contains('\\')
            || clean_domain.contains("..")
        {
            return Err(format!("invalid lobe domain name: {domain:?}"));
        }

        let domain_records: Vec<EngramRecord> = self
            .records
            .iter()
            .filter(|r| r.domain == clean_domain && r.lifecycle != EngramLifecycle::Archived)
            .cloned()
            .collect();

        let packer = BlockSparseHrrPacker::default();
        let packed = packer.pack_with_cleanup(&domain_records);

        let lobe_dir = out_root.join(format!("{clean_domain}.lobe"));
        fs::create_dir_all(&lobe_dir).map_err(|e| {
            format!(
                "failed to create lobe directory {}: {e}",
                lobe_dir.display()
            )
        })?;

        let egm_path = lobe_dir.join("egm.safetensors");
        let egm_blake3 = BlockSparseHrrPacker::write_egm_safetensors(&packed, &egm_path)?;

        let contrastive_count = domain_records
            .iter()
            .filter(|r| r.rejected_trap.is_some())
            .count();

        let engrams: Vec<LobeEngramSummary> = domain_records
            .iter()
            .map(|r| LobeEngramSummary {
                engram_id: r.engram_id.clone(),
                cue_key: r.cue_key.clone(),
                invariant: r.invariant.clone(),
                winning_action: r.winning_action.clone(),
                has_rejected_trap: r.rejected_trap.is_some(),
                surprise: r.surprise,
                conflict_score: r.conflict_score,
                pass_streak: r.pass_streak,
                fail_count: r.fail_count,
                merge_count: r.merge_count,
                lifecycle: r.lifecycle,
                version: r.version,
            })
            .collect();

        let manifest = LobeManifest {
            format: LOBE_FORMAT_VERSION.to_string(),
            domain: clean_domain.to_string(),
            engram_count: domain_records.len(),
            contrastive_count,
            egm_blake3: egm_blake3.clone(),
            engrams,
        };

        let manifest_json = serde_json::to_vec_pretty(&manifest)
            .map_err(|e| format!("failed to serialize lobe.json: {e}"))?;
        let manifest_path = lobe_dir.join("lobe.json");
        atomic_write_bytes(&manifest_path, &manifest_json)?;

        Ok(LobeExportSummary {
            domain: clean_domain.to_string(),
            lobe_dir,
            egm_path,
            manifest_path,
            engram_count: domain_records.len(),
            contrastive_count,
            egm_blake3,
            tensor_payload_bytes: ENGRAM_PAYLOAD_BYTES,
        })
    }
}

#[inline]
fn dot_f64(a: &[f64; BLOCK_DIM], b: &[f64; BLOCK_DIM]) -> f64 {
    let mut sum = 0.0_f64;
    for i in 0..BLOCK_DIM {
        sum += a[i] * b[i];
    }
    sum
}

fn normalize_f64_to_f32(raw: &[f64; BLOCK_DIM]) -> [f32; BLOCK_DIM] {
    let norm_sq: f64 = raw.iter().map(|&x| x * x).sum();
    let mut out = [0.0_f32; BLOCK_DIM];
    if norm_sq > 1.0e-12 && norm_sq.is_finite() {
        let inv = 1.0 / norm_sq.sqrt();
        for (dst, &src) in out.iter_mut().zip(raw.iter()) {
            *dst = (src * inv) as f32;
        }
    } else {
        out[0] = 1.0;
    }
    out
}

fn normalize_f32_to_f64(raw: &[f32; BLOCK_DIM]) -> [f64; BLOCK_DIM] {
    let norm_sq: f64 = raw.iter().map(|&x| (x as f64) * (x as f64)).sum();
    let mut out = [0.0_f64; BLOCK_DIM];
    if norm_sq > 1.0e-12 && norm_sq.is_finite() {
        let inv = 1.0 / norm_sq.sqrt();
        for (dst, &src) in out.iter_mut().zip(raw.iter()) {
            *dst = (src as f64) * inv;
        }
    } else {
        out[0] = 1.0;
    }
    out
}

#[inline]
fn cosine_similarity_256(a: &[f32; BLOCK_DIM], b: &[f32; BLOCK_DIM]) -> f32 {
    let mut dot = 0.0_f64;
    let mut na = 0.0_f64;
    let mut nb = 0.0_f64;
    for i in 0..BLOCK_DIM {
        let x = a[i] as f64;
        let y = b[i] as f64;
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    let denom = na.sqrt() * nb.sqrt();
    if denom <= 1.0e-12 || !denom.is_finite() {
        0.0
    } else {
        (dot / denom) as f32
    }
}

fn atomic_write_bytes(dest: &Path, bytes: &[u8]) -> Result<(), String> {
    if let Some(parent) = dest.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| {
                format!("failed to create parent directory {}: {e}", parent.display())
            })?;
        }
    }

    let file_name = dest
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("artifact");
    let seq = ATOMIC_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_path = dest.with_file_name(format!(".{file_name}.tmp.{}.{seq}", std::process::id()));

    let write_res = (|| -> Result<(), String> {
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)
            .map_err(|e| format!("failed to create temp file {}: {e}", tmp_path.display()))?;
        file.write_all(bytes)
            .map_err(|e| format!("failed to write temp file {}: {e}", tmp_path.display()))?;
        file.sync_all()
            .map_err(|e| format!("failed to sync temp file {}: {e}", tmp_path.display()))?;
        fs::rename(&tmp_path, dest)
            .map_err(|e| format!("failed to rename {} -> {}: {e}", tmp_path.display(), dest.display()))?;
        Ok(())
    })();

    if write_res.is_err() {
        let _ = fs::remove_file(&tmp_path);
    }
    write_res
}

#[cfg(test)]
mod tests {
    use super::*;
    use safetensors::SafeTensors;
    use tempfile::TempDir;

    #[test]
    fn contrastive_binding_scores_winner_above_trap_and_distractor() {
        let packer = BlockSparseHrrPacker::default();
        let records = vec![
            EngramRecord::new(
                "rust",
                "borrow_split_mut",
                "disjoint field borrows satisfy borrowck",
                "split_at_mut_fields",
                Some("clone_entire_struct".to_string()),
                "span:001",
                0.7,
                0.3,
            ),
            EngramRecord::new(
                "rust",
                "pin_projection",
                "structural field pin requires projection guard",
                "pin_project_lite",
                Some("mem_transmute_ref".to_string()),
                "span:002",
                0.6,
                0.2,
            ),
        ];

        let packed = packer.pack_with_cleanup(&records);

        let win_score = BlockSparseHrrPacker::score_candidate(
            &packed,
            "borrow_split_mut",
            "disjoint field borrows satisfy borrowck",
            "split_at_mut_fields",
        );
        let trap_score = BlockSparseHrrPacker::score_candidate(
            &packed,
            "borrow_split_mut",
            "disjoint field borrows satisfy borrowck",
            "clone_entire_struct",
        );
        let distractor_score = BlockSparseHrrPacker::score_candidate(
            &packed,
            "borrow_split_mut",
            "disjoint field borrows satisfy borrowck",
            "unrelated_random_distractor_action",
        );

        assert!(
            win_score > distractor_score,
            "expected winning_action ({win_score}) > distractor ({distractor_score})"
        );
        assert!(
            win_score > trap_score,
            "expected winning_action ({win_score}) > rejected_trap ({trap_score})"
        );
        assert!(
            distractor_score > trap_score,
            "expected contrastive suppression to push trap ({trap_score}) below distractor ({distractor_score})"
        );

        // Verify second engram also resolves cleanly.
        let win_2 = BlockSparseHrrPacker::score_candidate(
            &packed,
            "pin_projection",
            "structural field pin requires projection guard",
            "pin_project_lite",
        );
        let trap_2 = BlockSparseHrrPacker::score_candidate(
            &packed,
            "pin_projection",
            "structural field pin requires projection guard",
            "mem_transmute_ref",
        );
        assert!(win_2 > trap_2, "win_2 ({win_2}) must exceed trap_2 ({trap_2})");
    }

    #[test]
    fn lobe_export_writes_exact_16384_byte_safetensors_and_valid_manifest() {
        let dir = TempDir::new().unwrap();
        let mut bank = EngramBank::new();

        bank.ingest_or_merge(EngramRecord::new(
            "kernel",
            "page_fault_handler",
            "fault handler must not allocate with interrupts disabled",
            "preallocate_slab_frame",
            Some("kmalloc_gfp_kernel".to_string()),
            "span:kf1",
            0.85,
            0.5,
        ));
        bank.ingest_or_merge(EngramRecord::new(
            "kernel",
            "spinlock_order",
            "acquire outer lock before inner queue lock",
            "canonical_lock_hierarchy",
            None,
            "span:kf2",
            0.4,
            0.1,
        ));
        // Different domain should not be included in "kernel.lobe".
        bank.ingest_or_merge(EngramRecord::new(
            "sql",
            "join_predicate",
            "push filter before outer join",
            "rewrite_where_subquery",
            None,
            "span:sq1",
            0.3,
            0.0,
        ));

        let summary = bank.export_lobe_cartridge("kernel", dir.path()).unwrap();
        assert_eq!(summary.domain, "kernel");
        assert_eq!(summary.engram_count, 2);
        assert_eq!(summary.contrastive_count, 1);
        assert_eq!(summary.tensor_payload_bytes, 16_384);
        assert!(summary.egm_path.ends_with("kernel.lobe/egm.safetensors"));
        assert!(summary.manifest_path.ends_with("kernel.lobe/lobe.json"));

        // Verify valid safetensors header and exact 16,384-byte tensor payload.
        let raw_bytes = fs::read(&summary.egm_path).unwrap();
        assert_eq!(blake3_hex(&raw_bytes), summary.egm_blake3);
        let st = SafeTensors::deserialize(&raw_bytes).unwrap();
        let names: Vec<&str> = st.names().into_iter().map(|s| s.as_str()).collect();
        assert_eq!(names, vec![EGM_ENGRAM_TENSOR_NAME]);
        let tensor = st.tensor(EGM_ENGRAM_TENSOR_NAME).unwrap();
        assert_eq!(tensor.dtype(), Dtype::F32);
        assert_eq!(tensor.shape(), &[4096]);
        assert_eq!(tensor.data().len(), 16_384);

        // Verify lobe.json contents.
        let manifest_bytes = fs::read(&summary.manifest_path).unwrap();
        let manifest: LobeManifest = serde_json::from_slice(&manifest_bytes).unwrap();
        assert_eq!(manifest.format, "soma.lobe/1.0");
        assert_eq!(manifest.domain, "kernel");
        assert_eq!(manifest.engram_count, 2);
        assert_eq!(manifest.contrastive_count, 1);
        assert_eq!(manifest.egm_blake3, summary.egm_blake3);
        assert_eq!(manifest.engrams.len(), 2);
    }

    #[test]
    fn skeleton_deduplication_merges_and_increments_merge_count() {
        let mut bank = EngramBank::new();

        let r1 = EngramRecord::new(
            "math",
            "modular_inverse",
            "gcd(a, m) == 1 required",
            "extended_euclid",
            None,
            "span:m1",
            0.4,
            0.2,
        );
        let id1 = bank.ingest_or_merge(r1);
        assert_eq!(bank.len(), 1);
        assert_eq!(bank.get(&id1).unwrap().merge_count, 0);
        assert_eq!(bank.get(&id1).unwrap().version, 1);

        // Ingest another record sharing (domain, cue_key, invariant) with higher surprise.
        let r2 = EngramRecord::new(
            "math",
            "modular_inverse",
            "gcd(a, m) == 1 required",
            "fermat_little_when_prime",
            Some("naive_div_mod".to_string()),
            "span:m2",
            0.8,
            0.5,
        );
        let id2 = bank.ingest_or_merge(r2);

        assert_eq!(id1, id2);
        assert_eq!(bank.len(), 1);
        let merged = bank.get(&id1).unwrap();
        assert_eq!(merged.merge_count, 1);
        assert_eq!(merged.version, 2);
        assert_eq!(merged.winning_action, "fermat_little_when_prime");
        assert_eq!(merged.rejected_trap.as_deref(), Some("naive_div_mod"));
        assert!((merged.surprise - 0.8).abs() < 1e-6);
        assert!((merged.conflict_score - 0.5).abs() < 1e-6);

        // Third merge bumps merge_count again without duplicating.
        let r3 = EngramRecord::new(
            "math",
            "modular_inverse",
            "gcd(a, m) == 1 required",
            "stale_action",
            None,
            "span:m3",
            0.2,
            0.1,
        );
        let id3 = bank.ingest_or_merge(r3);
        assert_eq!(id3, id1);
        assert_eq!(bank.len(), 1);
        let merged2 = bank.get(&id1).unwrap();
        assert_eq!(merged2.merge_count, 2);
        assert_eq!(merged2.version, 3);
        // Lower surprise and same version must not overwrite the winning action.
        assert_eq!(merged2.winning_action, "fermat_little_when_prime");
    }

    #[test]
    fn labile_reconsolidation_and_graduation_to_crystallized() {
        let mut bank = EngramBank::new();
        let id = bank.ingest_or_merge(EngramRecord::new(
            "compiler",
            "ssa_phi_placement",
            "insert phi at iterated dominance frontier",
            "naive_all_blocks_phi",
            None,
            "span:c1",
            0.3,
            0.1,
        ));

        assert!(bank.mark_labile_and_patch(&id, "cytron_idf_phi", 0.9));
        let labile = bank.get(&id).unwrap();
        assert_eq!(labile.lifecycle, EngramLifecycle::Labile);
        assert_eq!(labile.fail_count, 1);
        assert_eq!(labile.pass_streak, 0);
        assert_eq!(labile.winning_action, "cytron_idf_phi");
        assert_eq!(labile.rejected_trap.as_deref(), Some("naive_all_blocks_phi"));
        assert!((labile.surprise - 0.9).abs() < 1e-6);

        // Pass 1: surprise decays 0.9 -> 0.45, streak = 1 (< 3).
        let state_1 = bank.record_verified_pass(&id, 0.2, 3).unwrap();
        assert_eq!(state_1, EngramLifecycle::Labile);

        // Pass 2: surprise decays 0.45 -> 0.225, streak = 2 (< 3).
        let state_2 = bank.record_verified_pass(&id, 0.2, 3).unwrap();
        assert_eq!(state_2, EngramLifecycle::Labile);

        // Pass 3: surprise decays 0.225 -> 0.1125 (<= 0.2), streak = 3 (>= 3) -> Crystallized.
        let state_3 = bank.record_verified_pass(&id, 0.2, 3).unwrap();
        assert_eq!(state_3, EngramLifecycle::Crystallized);
        assert_eq!(bank.get(&id).unwrap().pass_streak, 3);
    }

    #[test]
    fn zpd_priority_orders_labile_high_surprise_first_and_excludes_crystallized() {
        let mut bank = EngramBank::new();

        let id_active_low = bank.ingest_or_merge(EngramRecord::new(
            "d",
            "k_low",
            "inv_low",
            "act_low",
            None,
            "s1",
            0.2,
            0.1,
        ));
        let id_active_high = bank.ingest_or_merge(EngramRecord::new(
            "d",
            "k_high",
            "inv_high",
            "act_high",
            None,
            "s2",
            0.8,
            0.2,
        ));
        let id_labile = bank.ingest_or_merge(EngramRecord::new(
            "d",
            "k_labile",
            "inv_labile",
            "act_old",
            None,
            "s3",
            0.5,
            0.4,
        ));
        assert!(bank.mark_labile_and_patch(&id_labile, "act_repaired", 0.85));

        let id_cryst = bank.ingest_or_merge(EngramRecord::new(
            "d",
            "k_cryst",
            "inv_cryst",
            "act_cryst",
            None,
            "s4",
            0.1,
            0.0,
        ));
        assert_eq!(
            bank.record_verified_pass(&id_cryst, 0.5, 1),
            Some(EngramLifecycle::Crystallized)
        );

        let mut archived = EngramRecord::new(
            "d",
            "k_arch",
            "inv_arch",
            "act_arch",
            None,
            "s5",
            0.99,
            0.99,
        );
        archived.lifecycle = EngramLifecycle::Archived;
        bank.ingest_or_merge(archived);

        let batch = bank.sample_zpd_batch(10);
        let ids: Vec<&str> = batch.iter().map(|r| r.engram_id.as_str()).collect();
        assert_eq!(
            ids,
            vec![
                id_labile.as_str(),
                id_active_high.as_str(),
                id_active_low.as_str()
            ]
        );
    }
}

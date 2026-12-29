// SPDX-License-Identifier: Apache-2.0
//! Pure-Rust System-2 -> System-1 Distillation Factory, `16 KB` Domain Organ
//! Auto-Router, and `soma-distill` Campaign Orchestrator.
//!
//! Zero Python, zero FFI:
//! 1. [`DomainOrganEntry`] & [`DomainOrganRouter`]: registers default or custom
//!    `16384`-byte (`4096 x f32`) `.egm.safetensors` cartridges
//!    (`egm_rust_unsafe`, `egm_blender_mesh`, `egm_gamedev_ecs`), routes tasks in
//!    `< 100 us`, and composes multiple cartridges via normalized VSA shader-pass
//!    superposition ([`DomainOrganRouter::compose_shader_passes`]).
//! 2. [`pack_16kb_egm_safetensors`]: deterministically binds invariant lines into
//!    a unit-normalized `4096 x f32` vector using `soma_core::blake3::hash`,
//!    serializes `"egm.vsa_superposition"` (`Dtype::F32`, shape `[4096]`, exact
//!    `16384` bytes payload) via `safetensors::serialize`, and writes atomically
//!    via temp + rename.
//! 3. [`System2ToSystem1Distiller`]: ingests `verified_wins.jsonl` (from
//!    `system2_search.rs`) and optional `teacher_absorptions.jsonl` (rejecting
//!    any row with `verified_by_reality == false`), emitting
//!    `<organ_name>.egm.safetensors`, `capsule.json` (`soma.capsule/0.1`), and
//!    `distill_70_30.jsonl` (`70% Causal / 30% MDLM` rows for offline MLX
//!    `BicameralMdlmTrainer`).
//! 4. [`run_distill_campaign`]: one-command factory executing Harvest (JSONL or
//!    [`GitDiffInvariantMiner`]) -> [`skeletonize_trace`] ->
//!    [`RealityVerifierRegistry`] fail-closed gate -> `16 KB` EGM
//!    crystallization, guarded by [`EpochFileLock`] when `bundle_lock_dir` is
//!    supplied.

use std::collections::{BTreeSet, HashMap};
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use safetensors::tensor::TensorView;
use safetensors::{Dtype, SafeTensors};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use soma_core::blake3;
use soma_core::bundle::hash_string;
use soma_core::capsule::{TraceProof, VerifiedKnowledgeCapsule, CAPSULE_SCHEMA};

use crate::corral_herdr::EpochFileLock;
use crate::distill_harvester::{
    decision_ledger_to_pairs, skeletonize_trace, GitDiffInvariantMiner,
};
use crate::reality_verifiers::RealityVerifierRegistry;

/// Number of `f32` elements in a `16 KB` EGM holographic superposition cartridge.
pub const EGM_16KB_FLOATS: usize = 4096;

/// Exact tensor payload byte length (`4096 * 4 = 16384` bytes).
pub const EGM_16KB_BYTES: usize = EGM_16KB_FLOATS * std::mem::size_of::<f32>();

/// Canonical tensor key stored inside `.egm.safetensors`.
pub const EGM_TENSOR_KEY: &str = "egm.vsa_superposition";

/// Schema identifier stored in `.egm.safetensors` metadata.
pub const EGM_VSA_SCHEMA: &str = "soma.egm_vsa/0.1";

/// Schema identifier for `70% Causal / 30% MDLM` training rows.
pub const DISTILL_ROW_SCHEMA: &str = "soma.distill_70_30/0.1";

/// Schema identifier for [`DistillCampaignReport`].
pub const DISTILL_CAMPAIGN_SCHEMA: &str = "soma.distill_campaign/0.1";

/// Target downstream student spine identifier.
pub const TARGET_DISTILL_SPINE: &str = "Soma-Spine-9B";

/// Causal loss weight in `distill_70_30.jsonl`.
pub const CAUSAL_LOSS_WEIGHT: f32 = 0.70;

/// Masked diffusion (MDLM) loss weight in `distill_70_30.jsonl`.
pub const MDLM_LOSS_WEIGHT: f32 = 0.30;

/// Fraction of repair lines masked in counterfactual MDLM training rows.
pub const MDLM_MASK_RATIO: f32 = 0.35;

const DEFAULT_LOCK_STALE_SECS: u64 = 300;
const DEFAULT_GIT_HARVEST_LIMIT: usize = 50;

static ATOMIC_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

// ---------------------------------------------------------------------------
// 1. Modular 16 KB Domain Organ Auto-Router
// ---------------------------------------------------------------------------

/// Descriptor for a modular `16 KB` (`4096 x f32`) `.egm.safetensors` cartridge.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DomainOrganEntry {
    pub organ_name: String,
    pub domain: String,
    pub keywords: Vec<String>,
    pub path: PathBuf,
    pub blake3_hash: String,
}

#[derive(Debug, Clone)]
struct CompiledKeyword {
    text: String,
    weight: f32,
    is_word: bool,
}

/// Sub-100us auto-router and shader-pass compositor for `16 KB` domain cartridges.
#[derive(Debug, Clone)]
pub struct DomainOrganRouter {
    entries: Vec<DomainOrganEntry>,
    compiled_keywords: Vec<Vec<CompiledKeyword>>,
    index_by_name: HashMap<String, usize>,
}

impl Default for DomainOrganRouter {
    fn default() -> Self {
        Self::new()
    }
}

impl DomainOrganRouter {
    /// Construct a router preloaded with the default `egm_rust_unsafe`,
    /// `egm_blender_mesh`, and `egm_gamedev_ecs` descriptors.
    pub fn new() -> Self {
        let mut router = Self::empty();
        for (organ_name, domain, kws) in default_organ_specs() {
            let keywords: Vec<String> = kws.iter().map(|s| (*s).to_string()).collect();
            let seed_digest = hash_string(&blake3::hash(
                format!("soma.domain_organ.seed/0.1::{organ_name}::{domain}").as_bytes(),
            ));
            router.register(DomainOrganEntry {
                organ_name: organ_name.to_string(),
                domain: domain.to_string(),
                keywords,
                path: PathBuf::from(format!("{organ_name}.egm.safetensors")),
                blake3_hash: seed_digest,
            });
        }
        router
    }

    /// Construct an empty router without default descriptors.
    pub fn empty() -> Self {
        Self {
            entries: Vec::new(),
            compiled_keywords: Vec::new(),
            index_by_name: HashMap::new(),
        }
    }

    /// Register or update a [`DomainOrganEntry`] and precompile its keyword table.
    pub fn register(&mut self, mut entry: DomainOrganEntry) {
        let mut seen = BTreeSet::new();
        let mut normalized_kws = Vec::with_capacity(entry.keywords.len());
        for kw in entry.keywords {
            let norm = kw.trim().to_ascii_lowercase();
            if !norm.is_empty() && seen.insert(norm.clone()) {
                normalized_kws.push(norm);
            }
        }
        entry.keywords = normalized_kws;
        if entry.blake3_hash.is_empty() {
            entry.blake3_hash = hash_string(&blake3::hash(
                format!("{}|{}|{}", entry.organ_name, entry.domain, entry.path.display()).as_bytes(),
            ));
        }

        let compiled = compile_keywords(&entry.keywords);
        if let Some(&idx) = self.index_by_name.get(&entry.organ_name) {
            self.entries[idx] = entry;
            self.compiled_keywords[idx] = compiled;
        } else {
            let idx = self.entries.len();
            self.index_by_name.insert(entry.organ_name.clone(), idx);
            self.entries.push(entry);
            self.compiled_keywords.push(compiled);
        }
    }

    /// Validate an on-disk `16384`-byte `.egm.safetensors` file and register it.
    pub fn register_from_file(
        &mut self,
        organ_name: &str,
        egm_path: &Path,
        domain: Option<&str>,
        keywords: &[String],
    ) -> Result<&DomainOrganEntry> {
        let raw = fs::read(egm_path)
            .with_context(|| format!("failed to read EGM cartridge {}", egm_path.display()))?;
        let st = SafeTensors::deserialize(&raw)
            .with_context(|| format!("invalid safetensors header in {}", egm_path.display()))?;
        let tensor = st.tensor(EGM_TENSOR_KEY).with_context(|| {
            format!(
                "EGM cartridge {} missing tensor {:?}",
                egm_path.display(),
                EGM_TENSOR_KEY
            )
        })?;
        if tensor.dtype() != Dtype::F32
            || tensor.shape() != [EGM_16KB_FLOATS]
            || tensor.data().len() != EGM_16KB_BYTES
        {
            bail!(
                "EGM cartridge {} invalid shape/dtype/bytes: {:?} {:?} {} bytes",
                egm_path.display(),
                tensor.shape(),
                tensor.dtype(),
                tensor.data().len()
            );
        }

        let blake3_hash = hash_string(&blake3::hash(&raw));
        let existing = self.get(organ_name).cloned();
        let resolved_domain = domain
            .filter(|d| !d.trim().is_empty())
            .map(|d| d.trim().to_string())
            .or_else(|| existing.as_ref().map(|e| e.domain.clone()))
            .unwrap_or_else(|| organ_name.to_string());
        let resolved_keywords = if !keywords.is_empty() {
            keywords.to_vec()
        } else if let Some(prev) = existing {
            prev.keywords
        } else {
            vec![organ_name.to_string()]
        };

        self.register(DomainOrganEntry {
            organ_name: organ_name.to_string(),
            domain: resolved_domain,
            keywords: resolved_keywords,
            path: egm_path.to_path_buf(),
            blake3_hash,
        });

        Ok(self
            .get(organ_name)
            .expect("registered organ must exist in router"))
    }

    /// Discover and register all `*.egm.safetensors` files under `organ_dir`.
    pub fn load_directory(&mut self, organ_dir: &Path) -> Result<Vec<DomainOrganEntry>> {
        if !organ_dir.is_dir() {
            return Ok(Vec::new());
        }
        let mut paths = Vec::new();
        collect_egm_files(organ_dir, &mut paths)?;
        paths.sort();

        let mut loaded = Vec::with_capacity(paths.len());
        for egm_path in paths {
            let Some(file_name) = egm_path.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            let Some(organ_name) = file_name.strip_suffix(".egm.safetensors") else {
                continue;
            };
            let domain = egm_path
                .parent()
                .map(|p| p.join("capsule.json"))
                .filter(|p| p.is_file())
                .and_then(|p| fs::read_to_string(p).ok())
                .and_then(|raw| serde_json::from_str::<Value>(&raw).ok())
                .and_then(|val| {
                    val.get("domain")
                        .and_then(Value::as_str)
                        .map(ToString::to_string)
                });
            let entry = self
                .register_from_file(organ_name, &egm_path, domain.as_deref(), &[])?
                .clone();
            loaded.push(entry);
        }
        Ok(loaded)
    }

    /// Look up a registered organ descriptor by `organ_name`.
    pub fn get(&self, organ_name: &str) -> Option<&DomainOrganEntry> {
        self.index_by_name
            .get(organ_name)
            .and_then(|&idx| self.entries.get(idx))
    }

    /// Return all registered organ descriptors in registration order.
    pub fn entries(&self) -> &[DomainOrganEntry] {
        &self.entries
    }

    /// Auto-select up to `top_k` domain organs for `prompt` in `< 100 us`.
    pub fn route_for_task(&self, prompt: &str, top_k: usize) -> Vec<&DomainOrganEntry> {
        self.route_with_scores(prompt, top_k)
            .into_iter()
            .map(|(entry, _)| entry)
            .collect()
    }

    /// Score and return up to `top_k` matching `(entry, score)` pairs for `prompt`.
    pub fn route_with_scores(&self, prompt: &str, top_k: usize) -> Vec<(&DomainOrganEntry, f32)> {
        if top_k == 0 || prompt.is_empty() || self.entries.is_empty() {
            return Vec::new();
        }

        let prompt_lower = prompt.to_ascii_lowercase();
        let prompt_bytes = prompt_lower.as_bytes();
        let mut scored: Vec<(f32, usize, usize)> = Vec::with_capacity(self.entries.len());

        for (idx, kws) in self.compiled_keywords.iter().enumerate() {
            let mut score = 0.0_f32;
            let mut hits = 0usize;
            for kw in kws {
                if let Some(pos) = prompt_lower.find(&kw.text) {
                    let bonus = if kw.is_word
                        && has_word_match(prompt_bytes, kw.text.as_bytes(), pos)
                    {
                        1.5_f32
                    } else {
                        1.0_f32
                    };
                    score += kw.weight * bonus;
                    hits += 1;
                }
            }
            if hits > 0 {
                scored.push((score, hits, idx));
            }
        }

        scored.sort_by(|a, b| {
            b.0.total_cmp(&a.0)
                .then_with(|| b.1.cmp(&a.1))
                .then_with(|| self.entries[a.2].organ_name.cmp(&self.entries[b.2].organ_name))
        });
        scored.truncate(top_k);
        scored
            .into_iter()
            .map(|(score, _, idx)| (&self.entries[idx], score))
            .collect()
    }

    /// Compute the normalized superposition of multiple `4096 x f32` cartridges
    /// so `BicameralGovernor` can compose domain organs like shader passes.
    pub fn compose_shader_passes(vectors: &[Vec<f32>]) -> Vec<f32> {
        let mut acc = vec![0.0_f64; EGM_16KB_FLOATS];
        for vec in vectors {
            for (slot, &val) in acc.iter_mut().zip(vec.iter()) {
                if val.is_finite() {
                    *slot += val as f64;
                }
            }
        }
        l2_normalize_f64_to_f32(&acc)
    }

    /// Load `"egm.vsa_superposition"` (`4096 x f32`) from a `.egm.safetensors` file.
    pub fn load_egm_vector(path: &Path) -> Result<Vec<f32>> {
        let raw = fs::read(path)
            .with_context(|| format!("failed to read EGM vector {}", path.display()))?;
        let st = SafeTensors::deserialize(&raw)
            .with_context(|| format!("invalid safetensors header in {}", path.display()))?;
        let tensor = st.tensor(EGM_TENSOR_KEY).with_context(|| {
            format!("missing tensor {:?} in {}", EGM_TENSOR_KEY, path.display())
        })?;
        if tensor.dtype() != Dtype::F32
            || tensor.shape() != [EGM_16KB_FLOATS]
            || tensor.data().len() != EGM_16KB_BYTES
        {
            bail!(
                "invalid EGM tensor in {}: shape={:?}, dtype={:?}, bytes={}",
                path.display(),
                tensor.shape(),
                tensor.dtype(),
                tensor.data().len()
            );
        }
        let mut out = Vec::with_capacity(EGM_16KB_FLOATS);
        for chunk in tensor.data().chunks_exact(4) {
            out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        Ok(out)
    }
}

fn default_organ_specs() -> [(&'static str, &'static str, &'static [&'static str]); 3] {
    [
        (
            "egm_rust_unsafe",
            "rust_systems",
            &[
                "rust",
                "mmio",
                "unsafe",
                "repr(c)",
                "read_volatile",
                "write_volatile",
                "raw pointer",
                "ptr::",
                "*mut",
                "*const",
                "dma",
                "syscall",
                "abi",
                "sizeof",
                "alignof",
                "offsetof",
                "no_std",
                "cargo",
                "rustc",
                "ffi",
                "extern \"c\"",
                "volatile",
            ],
        ),
        (
            "egm_blender_mesh",
            "blender_mesh",
            &[
                "blender",
                "bpy",
                "bmesh",
                "bm.verts",
                "bm.edges",
                "bm.faces",
                "bmesh.new",
                "extrude",
                "bevel",
                "recalc_face_normals",
                "normal_update",
                "to_mesh",
                "from_mesh",
                "uv_layers",
                "mesh",
                "polygon",
                "vertex",
                "subsurf",
                "modifier",
                "manifold",
            ],
        ),
        (
            "egm_gamedev_ecs",
            "gamedev_ecs",
            &[
                "ecs",
                "entity",
                "component",
                "system",
                "60-fps",
                "60 fps",
                "60fps",
                "16.6ms",
                "16.67ms",
                "frame budget",
                "frame_time",
                "delta_time",
                "fixed_timestep",
                "game loop",
                "tick",
                "archetype",
                "sparse set",
                "bevy",
                "aabb",
                "collision",
                "physics",
                "shader",
            ],
        ),
    ]
}

fn compile_keywords(keywords: &[String]) -> Vec<CompiledKeyword> {
    keywords
        .iter()
        .map(|kw| {
            let weight = 1.0_f32 + (0.1_f32 * kw.len() as f32).min(1.5_f32);
            let is_word = kw
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-');
            CompiledKeyword {
                text: kw.clone(),
                weight,
                is_word,
            }
        })
        .collect()
}

#[inline]
fn is_ident_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn has_word_match(haystack: &[u8], needle: &[u8], first_pos: usize) -> bool {
    if needle.is_empty() || first_pos + needle.len() > haystack.len() {
        return false;
    }
    let mut start = first_pos;
    while start + needle.len() <= haystack.len() {
        if &haystack[start..start + needle.len()] == needle {
            let left_ok = start == 0 || !is_ident_byte(haystack[start - 1]);
            let right_ok =
                start + needle.len() == haystack.len() || !is_ident_byte(haystack[start + needle.len()]);
            if left_ok && right_ok {
                return true;
            }
        }
        let next = start + 1;
        if let Some(rel) = find_subslice(&haystack[next..], needle) {
            start = next + rel;
        } else {
            break;
        }
    }
    false
}

#[inline]
fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() {
        return Some(0);
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn collect_egm_files(dir: &Path, out: &mut Vec<PathBuf>) -> Result<()> {
    for entry in fs::read_dir(dir)
        .with_context(|| format!("failed to read directory {}", dir.display()))?
    {
        let entry = entry?;
        let path = entry.path();
        if path.is_dir() {
            collect_egm_files(&path, out)?;
        } else if path
            .file_name()
            .and_then(|s| s.to_str())
            .is_some_and(|name| name.ends_with(".egm.safetensors"))
        {
            out.push(path);
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// 2. Exact 16384-Byte .egm.safetensors Writer
// ---------------------------------------------------------------------------

/// Deterministically encode extracted invariant lines into a unit-normalized
/// `4096 x f32` holographic VSA superposition vector using `soma_core::blake3::hash`.
pub fn encode_invariants_to_vsa(invariant_lines: &[String]) -> Vec<f32> {
    let mut seen = BTreeSet::new();
    let mut unique_lines = Vec::new();
    for line in invariant_lines {
        let trimmed = line.trim();
        if !trimmed.is_empty() && seen.insert(trimmed.to_string()) {
            unique_lines.push(trimmed.to_string());
        }
    }
    if unique_lines.is_empty() {
        unique_lines.push("soma.egm_vsa/0.1::empty".to_string());
    }

    let mut acc = vec![0.0_f64; EGM_16KB_FLOATS];
    let blocks = EGM_16KB_FLOATS / 256; // 16 * 32 bytes * 8 bits = 4096 lanes

    for line in &unique_lines {
        let line_bytes = line.as_bytes();
        for block_idx in 0..blocks {
            let mut input = Vec::with_capacity(line_bytes.len() + 8);
            input.extend_from_slice(b"egm:");
            input.extend_from_slice(&(block_idx as u32).to_le_bytes());
            input.extend_from_slice(line_bytes);
            let digest = blake3::hash(&input);
            let base = block_idx * 256;
            for (byte_idx, &byte) in digest.iter().enumerate() {
                for bit_idx in 0..8 {
                    let lane = base + byte_idx * 8 + bit_idx;
                    let sign = if ((byte >> bit_idx) & 1) == 1 {
                        1.0_f64
                    } else {
                        -1.0_f64
                    };
                    acc[lane] += sign;
                }
            }
        }
    }

    l2_normalize_f64_to_f32(&acc)
}

fn l2_normalize_f64_to_f32(acc: &[f64]) -> Vec<f32> {
    let norm_sq: f64 = acc.iter().map(|&v| v * v).sum();
    let norm = norm_sq.sqrt();
    if norm > 0.0 && norm.is_finite() {
        acc.iter().map(|&v| (v / norm) as f32).collect()
    } else {
        vec![0.0_f32; EGM_16KB_FLOATS]
    }
}

/// Bind `invariant_lines` into a unit-normalized `4096 x f32` vector, serialize
/// `"egm.vsa_superposition"` (`Dtype::F32`, `[4096]`, exact `16384` bytes payload)
/// via `safetensors::serialize`, write atomically via temp + rename, and return
/// `(out_path, blake3_hash)`.
pub fn pack_16kb_egm_safetensors(
    invariant_lines: &[String],
    out_path: &Path,
) -> Result<(PathBuf, String)> {
    let organ_name = out_path
        .file_name()
        .and_then(|s| s.to_str())
        .and_then(|n| n.strip_suffix(".egm.safetensors"))
        .unwrap_or("egm_organ");
    pack_16kb_egm_safetensors_with_metadata(invariant_lines, out_path, organ_name, organ_name, 0)
}

/// Same as [`pack_16kb_egm_safetensors`] with explicit cartridge metadata headers.
pub fn pack_16kb_egm_safetensors_with_metadata(
    invariant_lines: &[String],
    out_path: &Path,
    organ_name: &str,
    domain: &str,
    record_count: usize,
) -> Result<(PathBuf, String)> {
    let vsa_vec = encode_invariants_to_vsa(invariant_lines);
    if vsa_vec.len() != EGM_16KB_FLOATS {
        bail!(
            "EGM vector length mismatch: expected {EGM_16KB_FLOATS}, got {}",
            vsa_vec.len()
        );
    }

    let mut payload_bytes = Vec::with_capacity(EGM_16KB_BYTES);
    for &val in &vsa_vec {
        payload_bytes.extend_from_slice(&val.to_le_bytes());
    }
    if payload_bytes.len() != EGM_16KB_BYTES {
        bail!(
            "EGM byte length mismatch: expected {EGM_16KB_BYTES}, got {}",
            payload_bytes.len()
        );
    }

    let view = TensorView::new(Dtype::F32, vec![EGM_16KB_FLOATS], &payload_bytes)
        .context("failed to construct safetensors TensorView")?;

    let mut metadata = HashMap::new();
    metadata.insert("schema".to_string(), EGM_VSA_SCHEMA.to_string());
    metadata.insert("organ_name".to_string(), organ_name.to_string());
    metadata.insert("domain".to_string(), domain.to_string());
    metadata.insert("dim".to_string(), EGM_16KB_FLOATS.to_string());
    metadata.insert("bytes".to_string(), EGM_16KB_BYTES.to_string());
    metadata.insert(
        "invariant_count".to_string(),
        invariant_lines.iter().filter(|l| !l.trim().is_empty()).count().to_string(),
    );
    metadata.insert("record_count".to_string(), record_count.to_string());

    let serialized = safetensors::serialize([(EGM_TENSOR_KEY, view)], &Some(metadata))
        .context("failed to serialize 16 KB EGM safetensors payload")?;

    atomic_write_bytes(out_path, &serialized)?;
    let blake3_hash = hash_string(&blake3::hash(&serialized));
    Ok((out_path.to_path_buf(), blake3_hash))
}

fn atomic_write_bytes(dest: &Path, bytes: &[u8]) -> Result<()> {
    if let Some(parent) = dest.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).with_context(|| {
                format!("failed to create parent directory {}", parent.display())
            })?;
        }
    }
    let file_name = dest
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("artifact");
    let seq = ATOMIC_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_path = dest.with_file_name(format!(".{file_name}.tmp.{}.{seq}", std::process::id()));

    let write_res = (|| -> Result<()> {
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)
            .with_context(|| format!("failed to create temp file {}", tmp_path.display()))?;
        file.write_all(bytes)
            .with_context(|| format!("failed to write temp file {}", tmp_path.display()))?;
        file.sync_all()
            .with_context(|| format!("failed to fsync temp file {}", tmp_path.display()))?;
        fs::rename(&tmp_path, dest).with_context(|| {
            format!(
                "failed to atomically rename {} -> {}",
                tmp_path.display(),
                dest.display()
            )
        })?;
        Ok(())
    })();

    if write_res.is_err() {
        let _ = fs::remove_file(&tmp_path);
    }
    write_res
}

// ---------------------------------------------------------------------------
// 3. System-2 -> System-1 Recursive Self-Distiller
// ---------------------------------------------------------------------------

/// Normalized verified trajectory consumed by [`System2ToSystem1Distiller`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VerifiedTrajectoryRecord {
    pub task_id: String,
    pub source_kind: String,
    pub prompt: String,
    pub verified_fix: String,
    pub failed_attempts: Vec<String>,
    pub domain: String,
    pub verifier_log: String,
    pub invariants: Vec<String>,
}

/// Output summary emitted by [`System2ToSystem1Distiller::distill`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DistillResult {
    pub organ_name: String,
    pub domain: String,
    pub out_dir: PathBuf,
    pub egm_path: PathBuf,
    pub egm_tensor_bytes: usize,
    pub egm_file_bytes: usize,
    pub egm_blake3_hash: String,
    pub capsule_path: PathBuf,
    pub capsule_content_hash: String,
    pub distill_jsonl_path: PathBuf,
    pub record_count: usize,
    pub distill_row_count: usize,
    pub invariant_count: usize,
}

/// System-2 -> System-1 recursive self-distiller packing verified trajectories
/// into a `16 KB` `.egm.safetensors` cartridge, `capsule.json` (`soma.capsule/0.1`),
/// and `distill_70_30.jsonl` (`70% Causal / 30% MDLM`).
#[derive(Debug, Clone, Default)]
pub struct System2ToSystem1Distiller;

impl System2ToSystem1Distiller {
    /// Construct a new [`System2ToSystem1Distiller`].
    pub fn new() -> Self {
        Self
    }

    /// Read `verified_wins.jsonl` emitted by `system2_search.rs`, rejecting any
    /// row marked `verified_by_reality == false`.
    pub fn ingest_verified_wins(path: &Path) -> Result<Vec<VerifiedTrajectoryRecord>> {
        let rows = read_jsonl_values(path)?;
        let mut records = Vec::new();
        for (idx, row) in rows.into_iter().enumerate() {
            if row.get("verified_by_reality").and_then(Value::as_bool) == Some(false) {
                continue;
            }
            let verified_fix = first_non_empty_str(
                &row,
                &["verified_fix", "fix", "completion", "code", "solution"],
            );
            if verified_fix.is_empty() {
                continue;
            }
            let prompt_hash = first_non_empty_str(&row, &["prompt_hash"]);
            let short_hash = if !prompt_hash.is_empty() {
                prompt_hash.clone()
            } else {
                let h = hash_string(&blake3::hash(verified_fix.as_bytes()));
                h.strip_prefix("blake3:").unwrap_or(&h)[..16].to_string()
            };
            let mut prompt = first_non_empty_str(&row, &["prompt", "task", "instruction"]);
            if prompt.is_empty() {
                let prob = row
                    .get("winning_pass_prob")
                    .and_then(Value::as_f64)
                    .unwrap_or(1.0);
                prompt = format!(
                    "System-2 verified repair for prompt_hash={short_hash} (winning_pass_prob={prob:.4})"
                );
            }
            let failed_attempts = extract_failed_attempts(&row);
            let task_id = first_non_empty_str(&row, &["task_id", "id"]);
            let task_id = if task_id.is_empty() {
                format!("sys2-{short_hash}-{idx}")
            } else {
                task_id
            };
            let domain = first_non_empty_str(&row, &["domain"]);
            let domain = if domain.is_empty() {
                "system2_refinery".to_string()
            } else {
                domain
            };
            let verifier_log = first_non_empty_str(&row, &["verifier_log"]);
            let verifier_log = if verifier_log.is_empty() {
                let prob = row
                    .get("winning_pass_prob")
                    .and_then(Value::as_f64)
                    .unwrap_or(1.0);
                format!("verified_by_system2 pass_prob={prob:.4}")
            } else {
                verifier_log
            };
            let invariants = extract_row_triples_as_lines(&row);

            records.push(VerifiedTrajectoryRecord {
                task_id,
                source_kind: "system2_win".to_string(),
                prompt,
                verified_fix,
                failed_attempts,
                domain,
                verifier_log,
                invariants,
            });
        }
        Ok(records)
    }

    /// Read `teacher_absorptions.jsonl`, rejecting any row where
    /// `verified_by_reality == false` (or is not `true`).
    pub fn ingest_teacher_absorptions(path: &Path) -> Result<Vec<VerifiedTrajectoryRecord>> {
        let rows = read_jsonl_values(path)?;
        let mut records = Vec::new();
        for (idx, row) in rows.into_iter().enumerate() {
            if row.get("verified_by_reality").and_then(Value::as_bool) != Some(true) {
                continue;
            }
            let sample = row.get("distill_sample").unwrap_or(&row);
            let mut prompt = first_non_empty_str(&row, &["prompt", "task", "instruction"]);
            if prompt.is_empty() {
                prompt = first_non_empty_str(sample, &["prompt", "task", "instruction"]);
            }
            let mut completion = first_non_empty_str(
                &row,
                &["completion", "teacher_fix", "verified_fix", "fix", "code"],
            );
            if completion.is_empty() {
                completion = first_non_empty_str(
                    sample,
                    &["completion", "teacher_fix", "verified_fix", "fix", "code"],
                );
            }
            if prompt.is_empty() || completion.is_empty() {
                let (msg_prompt, msg_comp) = extract_from_messages(&row)
                    .or_else(|| extract_from_messages(sample))
                    .unwrap_or_default();
                if prompt.is_empty() {
                    prompt = msg_prompt;
                }
                if completion.is_empty() {
                    completion = msg_comp;
                }
            }
            if prompt.is_empty() || completion.is_empty() {
                continue;
            }

            let mut failed_attempts = extract_failed_attempts(&row);
            if failed_attempts.is_empty() {
                failed_attempts = extract_failed_attempts(sample);
            }
            let task_id = first_non_empty_str(&row, &["task_id", "id"]);
            let task_id = if task_id.is_empty() {
                format!("teacher-{idx}")
            } else {
                task_id
            };
            let domain = first_non_empty_str(&row, &["domain"]);
            let domain = if domain.is_empty() {
                "teacher_absorption".to_string()
            } else {
                domain
            };
            let verifier_log = first_non_empty_str(&row, &["verifier_log"]);
            let verifier_log = if verifier_log.is_empty() {
                "verified_by_reality".to_string()
            } else {
                verifier_log
            };
            let mut invariants = extract_row_triples_as_lines(&row);
            if invariants.is_empty() {
                invariants = extract_row_triples_as_lines(sample);
            }

            records.push(VerifiedTrajectoryRecord {
                task_id,
                source_kind: "teacher_absorption".to_string(),
                prompt,
                verified_fix: completion,
                failed_attempts,
                domain,
                verifier_log,
                invariants,
            });
        }
        Ok(records)
    }

    /// Crystallize verified records into `<out_dir>/<organ_name>.egm.safetensors`,
    /// `<out_dir>/capsule.json` (`soma.capsule/0.1`), and
    /// `<out_dir>/distill_70_30.jsonl`.
    pub fn distill(
        &self,
        organ_name: &str,
        out_dir: &Path,
        verified_wins_path: Option<&Path>,
        teacher_absorptions_path: Option<&Path>,
        extra_records: &[VerifiedTrajectoryRecord],
        domain: Option<&str>,
    ) -> Result<DistillResult> {
        let clean_organ = sanitize_organ_name(organ_name);
        fs::create_dir_all(out_dir)
            .with_context(|| format!("failed to create output directory {}", out_dir.display()))?;

        let mut collected = extra_records.to_vec();
        if let Some(wins_path) = verified_wins_path {
            if wins_path.is_file() {
                collected.extend(Self::ingest_verified_wins(wins_path)?);
            }
        }
        if let Some(teacher_path) = teacher_absorptions_path {
            if teacher_path.is_file() {
                collected.extend(Self::ingest_teacher_absorptions(teacher_path)?);
            }
        }
        if collected.is_empty() {
            bail!("no verified records available to distill");
        }

        let resolved_domain = domain
            .filter(|d| !d.trim().is_empty())
            .map(|d| d.trim().to_string())
            .unwrap_or_else(|| {
                let d = collected[0].domain.trim();
                if d.is_empty() {
                    clean_organ.clone()
                } else {
                    d.to_string()
                }
            });

        let mut all_invariants = Vec::new();
        let mut seen_invariants = BTreeSet::new();
        let mut per_record_invariants = Vec::with_capacity(collected.len());

        for rec in &collected {
            let rec_dom = if rec.domain.trim().is_empty() {
                resolved_domain.as_str()
            } else {
                rec.domain.as_str()
            };
            let invs = extract_invariant_lines(
                &rec.prompt,
                &rec.verified_fix,
                rec_dom,
                &rec.task_id,
                &rec.invariants,
            );
            for inv in &invs {
                if seen_invariants.insert(inv.clone()) {
                    all_invariants.push(inv.clone());
                }
            }
            per_record_invariants.push(invs);
        }

        // 1. Pack exact 16384-byte <organ_name>.egm.safetensors
        let egm_path = out_dir.join(format!("{clean_organ}.egm.safetensors"));
        let (_, egm_blake3_hash) = pack_16kb_egm_safetensors_with_metadata(
            &all_invariants,
            &egm_path,
            &clean_organ,
            &resolved_domain,
            collected.len(),
        )?;
        let egm_file_bytes = fs::metadata(&egm_path)?.len() as usize;

        // 2. Write distill_70_30.jsonl (70% Causal / 30% MDLM)
        let distill_jsonl_path = out_dir.join("distill_70_30.jsonl");
        let capsule_path = out_dir.join("capsule.json");

        let mut dedup_keys = BTreeSet::new();
        let mut jsonl_buf = String::new();
        let mut distill_row_count = 0usize;

        for (rec, invs) in collected.iter().zip(per_record_invariants.iter()) {
            let prompt_digest = hash_string(&blake3::hash(rec.prompt.trim().as_bytes()));
            let fix_digest = hash_string(&blake3::hash(rec.verified_fix.trim().as_bytes()));
            if !dedup_keys.insert((prompt_digest.clone(), fix_digest.clone())) {
                continue;
            }

            let repair = build_mdlm_repair_payload(
                &rec.prompt,
                &rec.failed_attempts,
                &rec.verified_fix,
            );
            let user_content = if let Some(first_failed) = rec.failed_attempts.first() {
                format!(
                    "{}\n\nCounterfactual failed attempt to repair:\n{}",
                    rec.prompt, first_failed
                )
            } else {
                rec.prompt.clone()
            };
            let rec_domain = if rec.domain.trim().is_empty() {
                resolved_domain.as_str()
            } else {
                rec.domain.as_str()
            };

            let row_core = serde_json::json!({
                "schema": DISTILL_ROW_SCHEMA,
                "organ_name": clean_organ,
                "domain": rec_domain,
                "source_kind": rec.source_kind,
                "task_id": rec.task_id,
                "prompt_digest": prompt_digest,
                "completion_digest": fix_digest,
                "prompt": rec.prompt,
                "completion": rec.verified_fix,
                "failed_attempts": rec.failed_attempts,
                "counterfactual_repair": repair,
                "messages": [
                    {"role": "user", "content": user_content},
                    {"role": "assistant", "content": rec.verified_fix}
                ],
                "objective": {
                    "mode": "bicameral_70_30",
                    "causal_weight": CAUSAL_LOSS_WEIGHT,
                    "mdlm_weight": MDLM_LOSS_WEIGHT,
                    "mask_ratio": MDLM_MASK_RATIO
                },
                "causal_weight": CAUSAL_LOSS_WEIGHT,
                "mdlm_weight": MDLM_LOSS_WEIGHT,
                "target_spine": TARGET_DISTILL_SPINE,
                "verified_by_reality": true,
                "verifier_log": rec.verifier_log,
                "invariants": invs,
                "egm_16kb_path": egm_path.display().to_string(),
                "egm_16kb_blake3": egm_blake3_hash,
                "capsule_path": capsule_path.display().to_string()
            });
            let row_bytes = serde_json::to_vec(&row_core)?;
            let row_digest = hash_string(&blake3::hash(&row_bytes));
            let mut row_obj = row_core;
            if let Some(map) = row_obj.as_object_mut() {
                map.insert("digest".to_string(), Value::String(row_digest));
            }
            jsonl_buf.push_str(&serde_json::to_string(&row_obj)?);
            jsonl_buf.push('\n');
            distill_row_count += 1;
        }

        atomic_write_bytes(&distill_jsonl_path, jsonl_buf.as_bytes())?;
        let distill_jsonl_blake3 = hash_string(&blake3::hash(jsonl_buf.as_bytes()));

        // 3. Emit spine-agnostic capsule.json (soma.capsule/0.1)
        let mut knowledge_traces: Vec<TraceProof> = Vec::with_capacity(collected.len());
        let verified_traces: Vec<Value> = collected
            .iter()
            .map(|rec| {
                let input_hash = hash_string(&blake3::hash(rec.prompt.as_bytes()));
                let trace_hash = hash_string(&blake3::hash(rec.verified_fix.as_bytes()));
                let suite_id = format!("distill:{}", clean_organ);
                knowledge_traces.push(TraceProof {
                    input_hash: input_hash.clone(),
                    trace_hash: trace_hash.clone(),
                    verdict_passed: true,
                    suite_id: suite_id.clone(),
                });
                serde_json::json!({
                    "task_id": rec.task_id,
                    "source_kind": rec.source_kind,
                    "domain": if rec.domain.trim().is_empty() { resolved_domain.as_str() } else { rec.domain.as_str() },
                    "input_hash": input_hash,
                    "trace_hash": trace_hash,
                    "verdict_passed": true,
                    "suite_id": suite_id,
                    "failed_attempt_count": rec.failed_attempts.len(),
                    "verifier_log": rec.verifier_log,
                })
            })
            .collect();

        let egm_file_name = egm_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("organ.egm.safetensors")
            .to_string();

        let signing_key = distill_publisher_signing_key()?;
        let publisher_key = format!(
            "ed25519:{}",
            soma_core::sig::hex(&soma_core::sig::public_key(&signing_key))
        );
        let publisher_key_signed = publisher_key.clone();
        let capsule_core = serde_json::json!({
            "schema": CAPSULE_SCHEMA,
            "capsule_id": format!("distill-{clean_organ}"),
            "organ_name": clean_organ,
            "domain": resolved_domain,
            "spine_agnostic": true,
            "source_arch": "spine-agnostic",
            "source_spine_name": "Soma-System2-Distiller",
            "source_dim": EGM_16KB_FLOATS,
            "target_spine": TARGET_DISTILL_SPINE,
            "egm_16kb_bytes": EGM_16KB_BYTES,
            "egm_16kb_file_bytes": egm_file_bytes,
            "egm_16kb_hash": egm_blake3_hash,
            "handbook_rules": all_invariants,
            "verified_traces": verified_traces,
            "distill_row_count": distill_row_count,
            "publisher_key": publisher_key,
            "artifacts": {
                "egm_16kb": {
                    "path": egm_file_name,
                    "tensor_key": EGM_TENSOR_KEY,
                    "tensor_bytes": EGM_16KB_BYTES,
                    "blake3": egm_blake3_hash,
                },
                "distill_70_30": {
                    "path": "distill_70_30.jsonl",
                    "rows": distill_row_count,
                    "blake3": distill_jsonl_blake3,
                }
            }
        });
        let capsule_canonical = serde_json::to_vec(&capsule_core)?;
        let capsule_content_hash = hash_string(&blake3::hash(&capsule_canonical));
        // Sign the soma-core canonical capsule content hash so the emitted
        // capsule verifies via `VerifiedKnowledgeCapsule::validate()` /
        // `validate_with_trusted()`.
        let knowledge_capsule = VerifiedKnowledgeCapsule {
            schema: CAPSULE_SCHEMA.to_string(),
            capsule_id: format!("distill-{clean_organ}"),
            source_arch: "spine-agnostic".to_string(),
            egm_16kb_hash: egm_blake3_hash.clone(),
            handbook_rules: all_invariants.clone(),
            verified_traces: knowledge_traces,
            publisher_key: publisher_key_signed.clone(),
            signature_hex: String::new(),
        };
        let knowledge_content_hash = knowledge_capsule.content_hash();
        let signature = soma_core::sig::sign(&signing_key, knowledge_content_hash.as_bytes());
        let signature_hex = soma_core::sig::hex(&signature);
        let mut capsule_manifest = capsule_core;
        if let Some(map) = capsule_manifest.as_object_mut() {
            map.insert(
                "content_hash".to_string(),
                Value::String(capsule_content_hash.clone()),
            );
            map.insert(
                "knowledge_content_hash".to_string(),
                Value::String(knowledge_content_hash),
            );
            map.insert(
                "signature_alg".to_string(),
                Value::String("ed25519".to_string()),
            );
            map.insert(
                "signature_hex".to_string(),
                Value::String(signature_hex),
            );
        }
        let mut capsule_pretty = serde_json::to_string_pretty(&capsule_manifest)?;
        capsule_pretty.push('\n');
        atomic_write_bytes(&capsule_path, capsule_pretty.as_bytes())?;

        Ok(DistillResult {
            organ_name: clean_organ,
            domain: resolved_domain,
            out_dir: out_dir.to_path_buf(),
            egm_path,
            egm_tensor_bytes: EGM_16KB_BYTES,
            egm_file_bytes,
            egm_blake3_hash,
            capsule_path,
            capsule_content_hash,
            distill_jsonl_path,
            record_count: collected.len(),
            distill_row_count,
            invariant_count: all_invariants.len(),
        })
    }
}

// ---------------------------------------------------------------------------
// 4. One-Command Distillation Factory
// ---------------------------------------------------------------------------

/// Rejection record emitted when a harvested candidate fails Reality verification.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RejectedCandidate {
    pub task_id: String,
    pub reason: String,
}

/// Structured report returned by [`run_distill_campaign`] and printed by `soma-distill`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DistillCampaignReport {
    pub schema: String,
    pub organ_name: String,
    pub verifier: String,
    pub source_path: PathBuf,
    pub out_dir: PathBuf,
    pub lock_acquired: bool,
    pub harvested_count: usize,
    pub passing_count: usize,
    pub rejected_count: usize,
    pub crystallized: bool,
    pub egm_path: Option<PathBuf>,
    pub egm_tensor_bytes: usize,
    pub egm_blake3_hash: Option<String>,
    pub capsule_path: Option<PathBuf>,
    pub capsule_content_hash: Option<String>,
    pub distill_jsonl_path: Option<PathBuf>,
    pub distill_rows: usize,
    pub invariant_count: usize,
    pub rejected_reasons: Vec<RejectedCandidate>,
    pub elapsed_ms: f64,
}

#[derive(Debug, Clone)]
struct RawCandidateTrace {
    task_id: String,
    source_kind: String,
    prompt: String,
    code: String,
    failed_attempts: Vec<String>,
    domain: String,
    invariants: Vec<String>,
}

/// Run the full pure-Rust distillation factory:
///
/// 1. Acquires [`EpochFileLock`] if `bundle_lock_dir` is provided.
/// 2. Harvests candidates from a JSONL file or directory (JSONL files + Git
///    `fix:` commits via [`GitDiffInvariantMiner`]).
/// 3. Skeletonizes each candidate via [`skeletonize_trace`].
/// 4. Verifies every candidate through [`RealityVerifierRegistry::with_defaults`]
///    (discarding failing traces fail-closed!).
/// 5. Crystallizes passing traces into `<organ_name>.egm.safetensors`,
///    `capsule.json`, and `distill_70_30.jsonl` via
///    [`System2ToSystem1Distiller`].
pub fn run_distill_campaign(
    source_path: &Path,
    verifier_name: &str,
    organ_name: &str,
    out_dir: &Path,
    bundle_lock_dir: Option<&Path>,
) -> Result<DistillCampaignReport> {
    let start = Instant::now();
    if !source_path.exists() {
        bail!("distill source path does not exist: {}", source_path.display());
    }

    let _lock_guard = match bundle_lock_dir {
        Some(lock_dir) => Some(EpochFileLock::acquire_with_holder(
            lock_dir,
            "soma-distill",
            Duration::from_secs(DEFAULT_LOCK_STALE_SECS),
        )?),
        None => None,
    };
    let lock_acquired = _lock_guard.is_some();

    let registry = RealityVerifierRegistry::with_defaults();
    let blender_spec = serde_json::json!({ "require_blender_imports": true });
    let verify_spec = (verifier_name == "blender-bmesh").then_some(&blender_spec);
    let candidates = harvest_candidates(source_path)?;
    let harvested_count = candidates.len();

    let mut passing_records = Vec::new();
    let mut rejected_reasons = Vec::new();

    for cand in candidates {
        if cand.code.trim().is_empty() {
            rejected_reasons.push(RejectedCandidate {
                task_id: cand.task_id,
                reason: "empty candidate source".to_string(),
            });
            continue;
        }

        let (skeleton, _) = skeletonize_trace(&cand.code);
        let skeleton_candidate = if skeleton.trim().is_empty() {
            cand.code.clone()
        } else {
            skeleton
        };
        // Verify the exact artifact that will be persisted. If skeletonization
        // broke verification, fall back to the original candidate only when that
        // original artifact itself passes reality verification.
        let mut clean_fix = skeleton_candidate;
        let mut verification = registry.verify(verifier_name, &clean_fix, verify_spec)?;
        if !verification.passed && clean_fix != cand.code {
            let original_verification = registry.verify(verifier_name, &cand.code, verify_spec)?;
            if original_verification.passed {
                clean_fix = cand.code.clone();
                verification = original_verification;
            }
        }
        if !verification.passed {
            rejected_reasons.push(RejectedCandidate {
                task_id: cand.task_id,
                reason: if verification.error_trace.is_empty() {
                    format!("failed {verifier_name} reality verification")
                } else {
                    verification.error_trace
                },
            });
            continue;
        }
        let domain = if cand.domain.trim().is_empty() {
            verifier_name.to_string()
        } else {
            cand.domain
        };
        let verifier_log = if verification.error_trace.is_empty() {
            format!("{verifier_name} verified (score={:.2})", verification.score)
        } else {
            verification.error_trace
        };

        passing_records.push(VerifiedTrajectoryRecord {
            task_id: cand.task_id,
            source_kind: cand.source_kind,
            prompt: cand.prompt,
            verified_fix: clean_fix,
            failed_attempts: cand.failed_attempts,
            domain,
            verifier_log,
            invariants: cand.invariants,
        });
    }

    let clean_organ = sanitize_organ_name(organ_name);
    if passing_records.is_empty() {
        return Ok(DistillCampaignReport {
            schema: DISTILL_CAMPAIGN_SCHEMA.to_string(),
            organ_name: clean_organ,
            verifier: verifier_name.to_string(),
            source_path: source_path.to_path_buf(),
            out_dir: out_dir.to_path_buf(),
            lock_acquired,
            harvested_count,
            passing_count: 0,
            rejected_count: rejected_reasons.len(),
            crystallized: false,
            egm_path: None,
            egm_tensor_bytes: 0,
            egm_blake3_hash: None,
            capsule_path: None,
            capsule_content_hash: None,
            distill_jsonl_path: None,
            distill_rows: 0,
            invariant_count: 0,
            rejected_reasons,
            elapsed_ms: elapsed_ms_rounded(start),
        });
    }

    let distiller = System2ToSystem1Distiller::new();
    let res = distiller.distill(
        &clean_organ,
        out_dir,
        None,
        None,
        &passing_records,
        Some(verifier_name),
    )?;

    Ok(DistillCampaignReport {
        schema: DISTILL_CAMPAIGN_SCHEMA.to_string(),
        organ_name: res.organ_name,
        verifier: verifier_name.to_string(),
        source_path: source_path.to_path_buf(),
        out_dir: res.out_dir,
        lock_acquired,
        harvested_count,
        passing_count: passing_records.len(),
        rejected_count: rejected_reasons.len(),
        crystallized: true,
        egm_path: Some(res.egm_path),
        egm_tensor_bytes: res.egm_tensor_bytes,
        egm_blake3_hash: Some(res.egm_blake3_hash),
        capsule_path: Some(res.capsule_path),
        capsule_content_hash: Some(res.capsule_content_hash),
        distill_jsonl_path: Some(res.distill_jsonl_path),
        distill_rows: res.distill_row_count,
        invariant_count: res.invariant_count,
        rejected_reasons,
        elapsed_ms: elapsed_ms_rounded(start),
    })
}

fn harvest_candidates(source_path: &Path) -> Result<Vec<RawCandidateTrace>> {
    if source_path.is_file() {
        if is_decision_ledger_transcript_path(source_path) {
            return harvest_transcript_file(source_path);
        }
        return harvest_jsonl_file(source_path);
    }

    let mut traces = Vec::new();
    let mut jsonl_files = Vec::new();
    let mut transcript_files = Vec::new();
    collect_harvest_files(source_path, &mut jsonl_files, &mut transcript_files)?;
    jsonl_files.sort();
    transcript_files.sort();
    for file in jsonl_files {
        traces.extend(harvest_jsonl_file(&file)?);
    }
    for file in transcript_files {
        traces.extend(harvest_transcript_file(&file)?);
    }

    let git_pairs = GitDiffInvariantMiner::mine_fix_commits(source_path, DEFAULT_GIT_HARVEST_LIMIT)?;
    for pair in git_pairs {
        let prompt = if pair.error_trace.trim().is_empty() {
            format!("Git fix commit {}", pair.pair_id)
        } else {
            pair.error_trace.clone()
        };
        let code = if pair.verified_fix.trim().is_empty() {
            pair.skeleton_fix.clone()
        } else {
            pair.verified_fix.clone()
        };
        let failed = if pair.broken_state.trim().is_empty() {
            Vec::new()
        } else {
            vec![pair.broken_state]
        };
        traces.push(RawCandidateTrace {
            task_id: pair.pair_id,
            source_kind: pair.source_kind,
            prompt,
            code,
            failed_attempts: failed,
            domain: pair.domain,
            invariants: Vec::new(),
        });
    }

    Ok(traces)
}

fn is_decision_ledger_transcript_path(path: &Path) -> bool {
    path.extension()
        .and_then(|s| s.to_str())
        .is_some_and(|ext| matches!(ext.to_ascii_lowercase().as_str(), "log" | "md" | "txt"))
}

fn collect_harvest_files(
    dir: &Path,
    jsonl_out: &mut Vec<PathBuf>,
    transcript_out: &mut Vec<PathBuf>,
) -> Result<()> {
    for entry in fs::read_dir(dir)
        .with_context(|| format!("failed to read directory {}", dir.display()))?
    {
        let entry = entry?;
        let path = entry.path();
        if path.is_dir() {
            let dir_name = path.file_name().and_then(|s| s.to_str());
            if matches!(dir_name, Some(".git") | Some("target")) {
                continue;
            }
            collect_harvest_files(&path, jsonl_out, transcript_out)?;
        } else if path.extension().and_then(|s| s.to_str()) == Some("jsonl") {
            jsonl_out.push(path);
        } else if is_decision_ledger_transcript_path(&path) {
            transcript_out.push(path);
        }
    }
    Ok(())
}

fn harvest_transcript_file(path: &Path) -> Result<Vec<RawCandidateTrace>> {
    let bytes = fs::read(path)
        .with_context(|| format!("failed to read transcript file {}", path.display()))?;
    let content = String::from_utf8_lossy(&bytes);
    if !content.contains("<trace>") && !content.contains("<repair>") {
        return Ok(Vec::new());
    }

    let pairs = decision_ledger_to_pairs(&content, "");
    let mut out = Vec::with_capacity(pairs.len());
    for pair in pairs {
        let task_id = pair.pair_id.clone();
        let prompt = if pair.error_trace.trim().is_empty() {
            format!("Distill decision ledger {task_id}")
        } else {
            pair.error_trace.clone()
        };
        let code = strip_markdown_code_fence(&pair.verified_fix);
        let failed_attempts = if pair.broken_state.trim().is_empty() {
            Vec::new()
        } else {
            vec![pair.broken_state.clone()]
        };
        let invariants = extract_ledger_invariants(
            &pair.error_trace,
            &pair.broken_state,
            &pair.source_kind,
        );

        out.push(RawCandidateTrace {
            task_id,
            source_kind: pair.source_kind,
            prompt,
            code,
            failed_attempts,
            domain: pair.domain,
            invariants,
        });
    }
    Ok(out)
}

fn extract_ledger_invariants(
    error_trace: &str,
    broken_state: &str,
    source_kind: &str,
) -> Vec<String> {
    let mut invariants = Vec::new();
    let mut seen = BTreeSet::new();

    if let Some(after_constraints) = error_trace.split("constraints:").nth(1) {
        let block = after_constraints
            .split("\nverify_cmd:")
            .next()
            .unwrap_or(after_constraints);
        for raw_line in block.lines() {
            let mut trimmed = raw_line.trim();
            for prefix in ["- ", "* ", "• "] {
                if let Some(rest) = trimmed.strip_prefix(prefix) {
                    trimmed = rest.trim();
                    break;
                }
            }
            if !trimmed.is_empty() {
                let entry = format!("constraint: {trimmed}");
                if seen.insert(entry.clone()) {
                    invariants.push(entry);
                }
            }
        }
    }

    if source_kind == "decision_repair" && !broken_state.trim().is_empty() {
        let compact: String = broken_state.split_whitespace().collect::<Vec<_>>().join(" ");
        if !compact.is_empty() {
            let entry = format!("root_cause: {compact}");
            if seen.insert(entry.clone()) {
                invariants.push(entry);
            }
        }
    }

    invariants
}

fn strip_markdown_code_fence(raw: &str) -> String {
    let trimmed = raw.trim();
    if let Some(rest) = trimmed.strip_prefix("```") {
        if let Some(nl_idx) = rest.find('\n') {
            let body = &rest[nl_idx + 1..];
            if let Some(stripped) = body.trim_end().strip_suffix("```") {
                return stripped.trim().to_string();
            }
        }
    }
    trimmed.to_string()
}

fn harvest_jsonl_file(path: &Path) -> Result<Vec<RawCandidateTrace>> {
    let rows = read_jsonl_values(path)?;
    let mut out = Vec::with_capacity(rows.len());
    for (idx, row) in rows.into_iter().enumerate() {
        let mut task_id = first_non_empty_str(&row, &["task_id", "id", "pair_id"]);
        if task_id.is_empty() {
            task_id = format!("trace-{idx:04}");
        }
        let mut prompt = first_non_empty_str(
            &row,
            &["prompt", "task", "instruction", "commit_message", "error_trace"],
        );
        let mut code = first_non_empty_str(
            &row,
            &[
                "code",
                "script",
                "verified_fix",
                "fix",
                "completion",
                "teacher_fix",
                "solution",
            ],
        );
        if prompt.is_empty() || code.is_empty() {
            if let Some((mp, mc)) = extract_from_messages(&row) {
                if prompt.is_empty() {
                    prompt = mp;
                }
                if code.is_empty() {
                    code = mc;
                }
            }
        }
        if prompt.is_empty() {
            prompt = format!("Distill verified trajectory {task_id}");
        }
        let source_kind = first_non_empty_str(&row, &["source_kind"]);
        let source_kind = if source_kind.is_empty() {
            "harvested_trace".to_string()
        } else {
            source_kind
        };

        out.push(RawCandidateTrace {
            task_id,
            source_kind,
            prompt,
            code,
            failed_attempts: extract_failed_attempts(&row),
            domain: first_non_empty_str(&row, &["domain"]),
            invariants: extract_row_triples_as_lines(&row),
        });
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Helpers: JSONL parsing, invariant extraction, MDLM masking
// ---------------------------------------------------------------------------

fn read_jsonl_values(path: &Path) -> Result<Vec<Value>> {
    let file = File::open(path)
        .with_context(|| format!("failed to open JSONL file {}", path.display()))?;
    let reader = BufReader::new(file);
    let mut rows = Vec::new();
    for (line_idx, line_res) in reader.lines().enumerate() {
        let line = line_res
            .with_context(|| format!("failed reading {} line {}", path.display(), line_idx + 1))?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let val: Value = serde_json::from_str(trimmed).with_context(|| {
            format!(
                "invalid JSON on {} line {}",
                path.display(),
                line_idx + 1
            )
        })?;
        if val.is_object() {
            rows.push(val);
        }
    }
    Ok(rows)
}

fn first_non_empty_str(row: &Value, keys: &[&str]) -> String {
    for &key in keys {
        if let Some(val) = row.get(key).and_then(Value::as_str) {
            let trimmed = val.trim();
            if !trimmed.is_empty() {
                return trimmed.to_string();
            }
        }
    }
    String::new()
}

fn extract_from_messages(row: &Value) -> Option<(String, String)> {
    let msgs = row.get("messages")?.as_array()?;
    let mut user = String::new();
    let mut assistant = String::new();
    for msg in msgs {
        let Some(role) = msg.get("role").and_then(Value::as_str) else {
            continue;
        };
        let content = msg
            .get("content")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim();
        if role == "user" && user.is_empty() && !content.is_empty() {
            user = content.to_string();
        } else if role == "assistant" && !content.is_empty() {
            assistant = content.to_string();
        }
    }
    Some((user, assistant))
}

fn extract_failed_attempts(row: &Value) -> Vec<String> {
    if let Some(arr) = row.get("failed_attempts").and_then(Value::as_array) {
        let items: Vec<String> = arr
            .iter()
            .filter_map(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string)
            .collect();
        if !items.is_empty() {
            return items;
        }
    }
    for key in ["student_failed_attempt", "broken", "broken_state"] {
        if let Some(s) = row.get(key).and_then(Value::as_str) {
            let trimmed = s.trim();
            if !trimmed.is_empty() {
                return vec![trimmed.to_string()];
            }
        }
    }
    Vec::new()
}

fn extract_row_triples_as_lines(row: &Value) -> Vec<String> {
    let mut out = Vec::new();
    if let Some(arr) = row.get("triples").and_then(Value::as_array) {
        for item in arr {
            if let Some(triple) = item.as_array() {
                if triple.len() == 3 {
                    let s = triple[0].as_str().unwrap_or("").trim();
                    let r = triple[1].as_str().unwrap_or("").trim();
                    let o = triple[2].as_str().unwrap_or("").trim();
                    if !s.is_empty() && !r.is_empty() && !o.is_empty() {
                        out.push(format!("{s} {r} {o}"));
                    }
                }
            }
        }
    }
    out
}

fn extract_invariant_lines(
    prompt: &str,
    code: &str,
    domain: &str,
    task_id: &str,
    explicit_invariants: &[String],
) -> Vec<String> {
    let mut out = Vec::new();
    let mut seen = BTreeSet::new();
    let mut push_unique = |line: String| {
        let trimmed = line.trim().to_string();
        if !trimmed.is_empty() && seen.insert(trimmed.clone()) {
            out.push(trimmed);
        }
    };

    for inv in explicit_invariants {
        push_unique(inv.clone());
    }

    let domain_slug = sanitize_slug(domain, "general");
    for source in [prompt, code] {
        for line in source.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Some(fn_name) = parse_py_def_name(trimmed) {
                push_unique(format!("{fn_name} defined_in {domain_slug}"));
            }
            if let Some(fn_name) = parse_rust_fn_name(trimmed) {
                push_unique(format!("{fn_name} defined_in {domain_slug}"));
            }
            if trimmed.contains("#[repr(") {
                push_unique(trimmed.to_string());
            }
            if trimmed.contains("sizeof(") || trimmed.contains("alignof(") {
                push_unique(trimmed.to_string());
            }
            if let Some(cond) = parse_assertion_cond(trimmed) {
                push_unique(format!("{cond} invariant_holds true"));
            }
            if trimmed.contains("read_volatile")
                || trimmed.contains("write_volatile")
                || trimmed.contains("bmesh.")
                || trimmed.contains("bpy.")
                || trimmed.contains("frame_time")
            {
                push_unique(trimmed.to_string());
            }
        }
    }

    drop(push_unique);
    if out.is_empty() {
        let anchor = sanitize_slug(task_id, "verified_trace");
        out.push(format!("{domain_slug} distills_verified_trace {anchor}"));
    }

    out
}

fn parse_py_def_name(line: &str) -> Option<&str> {
    let rest = line
        .strip_prefix("async def ")
        .or_else(|| line.strip_prefix("def "))?;
    let name = rest.split('(').next()?.trim();
    if !name.is_empty() && name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
        Some(name)
    } else {
        None
    }
}

fn parse_rust_fn_name(line: &str) -> Option<&str> {
    let idx = line.find("fn ")?;
    let prefix = line[..idx].trim();
    if !prefix.is_empty()
        && !prefix.starts_with("pub")
        && prefix != "async"
        && prefix != "const"
        && prefix != "unsafe"
        && !prefix.ends_with("unsafe")
    {
        return None;
    }
    let after = line[idx + 3..].trim_start();
    let end = after
        .find(|c: char| c == '(' || c == '<' || c.is_whitespace())
        .unwrap_or(after.len());
    let name = &after[..end];
    if !name.is_empty() && name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
        Some(name)
    } else {
        None
    }
}

fn parse_assertion_cond(line: &str) -> Option<String> {
    for prefix in ["debug_assert!", "static_assert", "assert!", "assert"] {
        if let Some(rest) = line.strip_prefix(prefix) {
            let trimmed = rest.trim();
            if prefix == "assert"
                && !trimmed.is_empty()
                && !trimmed.starts_with('(')
                && !rest.starts_with(' ')
            {
                continue;
            }
            let inner = trimmed
                .trim_end_matches(';')
                .trim()
                .trim_start_matches('(')
                .trim_end_matches(')')
                .trim();
            if !inner.is_empty() {
                let normalized: String = inner.split_whitespace().collect::<Vec<_>>().join(" ");
                return Some(normalized.chars().take(120).collect());
            }
        }
    }
    None
}

fn build_mdlm_repair_payload(
    prompt: &str,
    failed_attempts: &[String],
    verified_fix: &str,
) -> Value {
    let broken = failed_attempts.first().map(String::as_str).unwrap_or("");
    let fix_lines: Vec<&str> = verified_fix
        .lines()
        .filter(|ln| !ln.trim().is_empty())
        .collect();
    let mask_count = if fix_lines.is_empty() {
        0
    } else {
        ((fix_lines.len() as f32) * MDLM_MASK_RATIO).round().max(1.0) as usize
    };
    let mut masked_indices = BTreeSet::new();
    if mask_count > 0 {
        for i in 0..mask_count {
            let idx = (i * fix_lines.len()) / mask_count;
            if idx < fix_lines.len() {
                masked_indices.insert(idx);
            }
        }
    }
    let masked_canvas: Vec<&str> = fix_lines
        .iter()
        .enumerate()
        .map(|(idx, &ln)| {
            if masked_indices.contains(&idx) {
                "<MASK>"
            } else {
                ln
            }
        })
        .collect();
    let indices_vec: Vec<usize> = masked_indices.into_iter().collect();

    serde_json::json!({
        "prompt": prompt,
        "broken": broken,
        "repaired": verified_fix,
        "masked_line_indices": indices_vec,
        "masked_repair_canvas": masked_canvas.join("\n"),
    })
}

/// Resolve the publisher Ed25519 private key from `SOMA_PUBLISHER_KEY` (32-byte
/// hex, optional `ed25519:` prefix). Falls back to a deterministic built-in dev
/// key only when the env var is unset; rejects malformed configured keys loudly.
fn distill_publisher_signing_key() -> Result<[u8; 32]> {
    match std::env::var("SOMA_PUBLISHER_KEY") {
        Ok(raw) => {
            let trimmed = raw.trim();
            let hex = trimmed.strip_prefix("ed25519:").unwrap_or(trimmed);
            soma_core::sig::unhex::<32>(hex).ok_or_else(|| {
                anyhow::anyhow!(
                    "SOMA_PUBLISHER_KEY must be 64 hex chars (optional `ed25519:` prefix)"
                )
            })
        }
        Err(std::env::VarError::NotPresent) => {
            Ok(blake3::hash(b"soma.distill.publisher.dev.v1"))
        }
        Err(err) => Err(anyhow::anyhow!("failed to read SOMA_PUBLISHER_KEY: {err}")),
    }
}

fn sanitize_organ_name(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.trim().to_ascii_lowercase().chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            out.push(ch);
        } else if ch == '-' || ch == ' ' || ch == '.' {
            out.push('_');
        }
    }
    let trimmed = out.trim_matches('_').to_string();
    if trimmed.is_empty() {
        "egm_organ".to_string()
    } else {
        trimmed
    }
}

fn sanitize_slug(raw: &str, fallback: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.trim().to_ascii_lowercase().chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' || ch == '-' || ch == '.' {
            out.push(ch);
        } else if ch.is_whitespace() {
            out.push('_');
        }
    }
    let trimmed = out.trim_matches('_').to_string();
    if trimmed.is_empty() {
        fallback.to_string()
    } else {
        trimmed
    }
}

fn elapsed_ms_rounded(start: Instant) -> f64 {
    let ms = start.elapsed().as_secs_f64() * 1000.0;
    (ms * 1000.0).round() / 1000.0
}

// ---------------------------------------------------------------------------
// 5. Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::process::Command;

    #[test]
    fn domain_organ_router_routes_expected_domains_under_100_us() {
        let router = DomainOrganRouter::new();

        let rust_prompt =
            "Implement a Rust MMIO DMA ring buffer with #[repr(C)] and ptr::read_volatile.";
        let rust_routes = router.route_for_task(rust_prompt, 2);
        assert!(!rust_routes.is_empty());
        assert_eq!(rust_routes[0].organ_name, "egm_rust_unsafe");

        let blender_prompt =
            "Use bpy and bmesh.new() to extrude bm.faces and recalc_face_normals on a mesh.";
        let blender_routes = router.route_for_task(blender_prompt, 2);
        assert!(!blender_routes.is_empty());
        assert_eq!(blender_routes[0].organ_name, "egm_blender_mesh");

        let ecs_prompt =
            "Optimize the 60-FPS ECS entity component system tick loop within a 16.6ms frame budget.";
        let ecs_routes = router.route_for_task(ecs_prompt, 2);
        assert!(!ecs_routes.is_empty());
        assert_eq!(ecs_routes[0].organ_name, "egm_gamedev_ecs");

        // Warm-path average latency check (< 100 us per query).
        let combo_prompt =
            "Build a Rust MMIO telemetry reader with read_volatile feeding a 60-FPS ECS tick system.";
        let iters = 500u32;
        let t0 = Instant::now();
        for _ in 0..iters {
            let routes = router.route_for_task(combo_prompt, 2);
            assert_eq!(routes.len(), 2);
        }
        let avg_us = t0.elapsed().as_secs_f64() * 1_000_000.0 / (iters as f64);
        assert!(
            avg_us < 100.0,
            "route_for_task exceeded 100 us budget: {avg_us:.2} us"
        );

        // Multi-cartridge shader pass superposition returns unit-normalized 4096 x f32.
        let tmp = tempfile::tempdir().expect("tempdir creation should succeed");
        let (p_rust, h_rust) = pack_16kb_egm_safetensors(
            &["MmioRing aligned_to 4096".to_string()],
            &tmp.path().join("egm_rust_unsafe.egm.safetensors"),
        )
        .expect("pack rust cartridge");
        let (p_ecs, h_ecs) = pack_16kb_egm_safetensors(
            &["FrameLoop budget_fps 60".to_string()],
            &tmp.path().join("egm_gamedev_ecs.egm.safetensors"),
        )
        .expect("pack ecs cartridge");
        assert!(h_rust.starts_with("blake3:"));
        assert!(h_ecs.starts_with("blake3:"));

        let v_rust = DomainOrganRouter::load_egm_vector(&p_rust).expect("load rust vector");
        let v_ecs = DomainOrganRouter::load_egm_vector(&p_ecs).expect("load ecs vector");
        let composed = DomainOrganRouter::compose_shader_passes(&[v_rust, v_ecs]);
        assert_eq!(composed.len(), EGM_16KB_FLOATS);
        let norm: f64 = composed
            .iter()
            .map(|&x| (x as f64) * (x as f64))
            .sum::<f64>()
            .sqrt();
        assert!(
            (norm - 1.0).abs() < 1e-4,
            "composed vector must be unit-normalized, got norm={norm}"
        );
    }

    #[test]
    fn distiller_emits_16kb_egm_capsule_and_70_30_jsonl_rejecting_unverified() {
        let tmp = tempfile::tempdir().expect("tempdir creation should succeed");
        let wins_path = tmp.path().join("verified_wins.jsonl");
        let teacher_path = tmp.path().join("teacher_absorptions.jsonl");
        let out_dir = tmp.path().join("distilled_rust");

        let wins_lines = [
            serde_json::json!({
                "prompt_hash": "0123456789abcdef",
                "prompt": "Define #[repr(C)] DmaDesc with sizeof(DmaDesc) == 16 and alignof(DmaDesc) == 8.",
                "failed_attempts": ["struct DmaDesc { addr: u64 }"],
                "verified_fix": "#[repr(C)]\npub struct DmaDesc { pub addr: u64, pub len: u64 }\nsizeof(DmaDesc) == 16\nalignof(DmaDesc) == 8\n",
                "candidates_generated": 12,
                "candidates_pruned_early": 8,
                "candidates_verified": 2,
                "winning_pass_prob": 0.94,
                "latency_us": 4200,
                "domain": "rust_systems"
            }),
            serde_json::json!({
                "prompt_hash": "deadbeef00001111",
                "failed_attempts": ["broken_ignored"],
                "verified_fix": "pub fn ignored_unverified() {}",
                "verified_by_reality": false
            }),
        ];
        let wins_payload = wins_lines
            .iter()
            .map(|v| serde_json::to_string(v).unwrap())
            .collect::<Vec<_>>()
            .join("\n")
            + "\n";
        fs::write(&wins_path, wins_payload).expect("write verified_wins.jsonl");

        let teacher_lines = [
            serde_json::json!({
                "schema": "soma.teacher_absorption/0.1",
                "task_id": "teacher-mmio-01",
                "domain": "rust_systems",
                "teacher_id": "kimi-k3.1-local",
                "verified_by_reality": true,
                "verifier_log": "rustc passed",
                "prompt": "Implement read_mmio_u32 using core::ptr::read_volatile.",
                "completion": "pub fn read_mmio_u32(addr: *const u32) -> u32 {\n    unsafe { core::ptr::read_volatile(addr) }\n}\n",
                "student_failed_attempt": "pub fn read_mmio_u32(addr: *const u32) -> u32 { 0 }",
                "triples": [["read_mmio_u32", "uses", "read_volatile"]]
            }),
            serde_json::json!({
                "schema": "soma.teacher_absorption/0.1",
                "task_id": "teacher-rejected-02",
                "domain": "rust_systems",
                "verified_by_reality": false,
                "prompt": "Broken teacher candidate",
                "completion": "fn bad() { compile_error!(\"fail\"); }"
            }),
        ];
        let teacher_payload = teacher_lines
            .iter()
            .map(|v| serde_json::to_string(v).unwrap())
            .collect::<Vec<_>>()
            .join("\n")
            + "\n";
        fs::write(&teacher_path, teacher_payload).expect("write teacher_absorptions.jsonl");

        let distiller = System2ToSystem1Distiller::new();
        let res = distiller
            .distill(
                "egm_rust_unsafe",
                &out_dir,
                Some(&wins_path),
                Some(&teacher_path),
                &[],
                None,
            )
            .expect("distill should succeed");

        assert_eq!(res.organ_name, "egm_rust_unsafe");
        assert_eq!(res.record_count, 2);
        assert_eq!(res.distill_row_count, 2);
        assert_eq!(res.egm_tensor_bytes, 16384);

        // 1. Exact 16384-byte tensor inside .egm.safetensors
        let raw_egm = fs::read(&res.egm_path).expect("read egm.safetensors");
        let st = SafeTensors::deserialize(&raw_egm).expect("deserialize safetensors");
        let tensor = st
            .tensor(EGM_TENSOR_KEY)
            .expect("tensor egm.vsa_superposition must exist");
        assert_eq!(tensor.dtype(), Dtype::F32);
        assert_eq!(tensor.shape(), &[4096]);
        assert_eq!(tensor.data().len(), 16384);

        // 2. capsule.json (soma.capsule/0.1)
        let capsule_raw = fs::read_to_string(&res.capsule_path).expect("read capsule.json");
        let capsule: Value = serde_json::from_str(&capsule_raw).expect("parse capsule.json");
        assert_eq!(
            capsule.get("schema").and_then(Value::as_str),
            Some("soma.capsule/0.1")
        );
        assert_eq!(
            capsule.get("egm_16kb_bytes").and_then(Value::as_u64),
            Some(16384)
        );
        assert_eq!(
            capsule
                .get("verified_traces")
                .and_then(Value::as_array)
                .map(Vec::len),
            Some(2)
        );

        // 3. distill_70_30.jsonl (70% Causal / 30% MDLM)
        let rows = read_jsonl_values(&res.distill_jsonl_path).expect("read distill_70_30.jsonl");
        assert_eq!(rows.len(), 2);
        for row in &rows {
            assert_eq!(
                row.get("schema").and_then(Value::as_str),
                Some(DISTILL_ROW_SCHEMA)
            );
            assert_eq!(
                row.get("verified_by_reality").and_then(Value::as_bool),
                Some(true)
            );
            let causal_w = row.get("causal_weight").and_then(Value::as_f64).unwrap();
            let mdlm_w = row.get("mdlm_weight").and_then(Value::as_f64).unwrap();
            assert!((causal_w - 0.70).abs() < 1e-5);
            assert!((mdlm_w - 0.30).abs() < 1e-5);
            let canvas = row
                .get("counterfactual_repair")
                .and_then(|v| v.get("masked_repair_canvas"))
                .and_then(Value::as_str)
                .unwrap();
            assert!(canvas.contains("<MASK>"));
        }
    }

    #[test]
    fn run_distill_campaign_blender_bmesh_filters_failures_and_crystallizes_passes() {
        let tmp = tempfile::tempdir().expect("tempdir creation should succeed");
        let traces_jsonl = tmp.path().join("blender_traces.jsonl");
        let out_dir = tmp.path().join("blender_out");
        let bundle_dir = tmp.path().join("bundle_lock");

        let valid_script_1 = "\
import bpy
import bmesh
Sure! Let me build a triangle mesh.
def build_tri_mesh():
    bm = bmesh.new()
    v1 = bm.verts.new((0.0, 0.0, 0.0))
    v2 = bm.verts.new((1.0, 0.0, 0.0))
    v3 = bm.verts.new((0.0, 1.0, 0.0))
    bm.faces.new((v1, v2, v3))
    bm.normal_update()
    mesh = bpy.data.meshes.new('TriMesh')
    bm.to_mesh(mesh)
    bm.free()
    assert mesh.vert_count == 3
    return mesh
";
        let valid_script_2 = "\
import bmesh
bm = bmesh.new()
bmesh.ops.create_cube(bm, size=2.0)
bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
assert len(bm.verts) == 8
bm.free()
";
        let failing_blocked = "\
import subprocess
import bmesh
bm = bmesh.new()
bm.free()
";
        let failing_non_blender = "x = 42\nassert x == 42\n";

        let rows = [
            serde_json::json!({
                "task_id": "blend-ok-1",
                "prompt": "Build a 3-vertex triangle mesh using bpy and bmesh.",
                "code": valid_script_1,
                "failed_attempts": ["bm = bmesh.new(); bm.faces.new([])"]
            }),
            serde_json::json!({
                "task_id": "blend-bad-blocked",
                "prompt": "Blocked subprocess import.",
                "code": failing_blocked
            }),
            serde_json::json!({
                "task_id": "blend-bad-domain",
                "prompt": "Unrelated script.",
                "code": failing_non_blender
            }),
            serde_json::json!({
                "task_id": "blend-ok-2",
                "prompt": "Create a 2.0m bmesh cube.",
                "code": valid_script_2
            }),
        ];
        let payload = rows
            .iter()
            .map(|r| serde_json::to_string(r).unwrap())
            .collect::<Vec<_>>()
            .join("\n")
            + "\n";
        fs::write(&traces_jsonl, payload).expect("write blender_traces.jsonl");

        let report = run_distill_campaign(
            &traces_jsonl,
            "blender-bmesh",
            "egm_blender_mesh",
            &out_dir,
            Some(&bundle_dir),
        )
        .expect("run_distill_campaign should succeed");

        assert!(report.lock_acquired);
        assert!(!bundle_dir.join("manifest.lock").exists());
        assert!(report.crystallized);
        assert_eq!(report.organ_name, "egm_blender_mesh");
        assert_eq!(report.harvested_count, 4);
        assert_eq!(report.passing_count, 2);
        assert_eq!(report.rejected_count, 2);
        assert_eq!(report.egm_tensor_bytes, 16384);
        assert_eq!(report.distill_rows, 2);

        let egm_path = report.egm_path.expect("egm_path must be emitted");
        assert!(egm_path.is_file());
        let vec = DomainOrganRouter::load_egm_vector(&egm_path).expect("load 16 KB vector");
        assert_eq!(vec.len(), 4096);

        let capsule_path = report.capsule_path.expect("capsule_path must be emitted");
        let capsule: Value =
            serde_json::from_str(&fs::read_to_string(capsule_path).unwrap()).unwrap();
        assert_eq!(
            capsule.get("schema").and_then(Value::as_str),
            Some("soma.capsule/0.1")
        );

        let distill_rows =
            read_jsonl_values(&report.distill_jsonl_path.expect("distill_jsonl_path")).unwrap();
        let kept_ids: BTreeSet<&str> = distill_rows
            .iter()
            .filter_map(|r| r.get("task_id").and_then(Value::as_str))
            .collect();
        assert_eq!(kept_ids, BTreeSet::from(["blend-ok-1", "blend-ok-2"]));
    }

    #[test]
    fn run_distill_campaign_harvests_git_fix_commits() {
        let tmp = tempfile::tempdir().expect("tempdir creation should succeed");
        let repo = tmp.path().join("rust_repo");
        fs::create_dir_all(&repo).unwrap();

        let run_git = |args: &[&str]| {
            let status = Command::new("git")
                .arg("-C")
                .arg(&repo)
                .args(args)
                .status()
                .expect("git command should run");
            assert!(status.success(), "git {:?} failed", args);
        };

        run_git(&["init"]);
        run_git(&["config", "user.email", "soma@example.com"]);
        run_git(&["config", "user.name", "Soma Test"]);

        let rs_file = repo.join("mmio.rs");
        fs::write(&rs_file, "pub fn read_reg() -> u32 { 0 }\n").unwrap();
        run_git(&["add", "mmio.rs"]);
        run_git(&["commit", "-m", "chore: initial stub"]);

        fs::write(
            &rs_file,
            "#[repr(C)]\npub struct RegBlock { pub val: u32 }\npub fn read_reg(ptr: *const u32) -> u32 { unsafe { core::ptr::read_volatile(ptr) } }\n",
        )
        .unwrap();
        run_git(&["add", "mmio.rs"]);
        run_git(&["commit", "-m", "fix: use repr(C) and volatile MMIO read"]);

        let out_dir = tmp.path().join("rust_git_out");
        let report = run_distill_campaign(
            &repo,
            "cargo",
            "egm_rust_unsafe",
            &out_dir,
            None,
        )
        .expect("git distill campaign should succeed");

        assert!(report.crystallized);
        assert_eq!(report.passing_count, 1);
        assert_eq!(report.egm_tensor_bytes, 16384);
    }

    #[test]
    fn run_distill_campaign_fail_closed_when_all_traces_fail() {
        let tmp = tempfile::tempdir().expect("tempdir creation should succeed");
        let bad_jsonl = tmp.path().join("all_bad.jsonl");
        let out_dir = tmp.path().join("empty_out");

        let bad_row = serde_json::json!({
            "task_id": "bad-tick-01",
            "prompt": "sleep in tick",
            "code": "import time\ndef tick(dt):\n    time.sleep(1.0)\n"
        });
        fs::write(&bad_jsonl, format!("{bad_row}\n")).expect("write bad jsonl");

        let report = run_distill_campaign(
            &bad_jsonl,
            "game-tick",
            "egm_gamedev_ecs",
            &out_dir,
            None,
        )
        .expect("campaign should return fail-closed report");

        assert!(!report.crystallized);
        assert_eq!(report.passing_count, 0);
        assert_eq!(report.rejected_count, 1);
        assert!(!out_dir.join("egm_gamedev_ecs.egm.safetensors").exists());
        assert!(!out_dir.join("capsule.json").exists());
        assert!(!out_dir.join("distill_70_30.jsonl").exists());
    }

    #[test]
    fn domain_organ_router_registers_custom_and_loads_directory() {
        let tmp = tempfile::tempdir().expect("tempdir creation should succeed");
        let mut router = DomainOrganRouter::new();

        router.register(DomainOrganEntry {
            organ_name: "egm_vulkan_shader".to_string(),
            domain: "vulkan_compute".to_string(),
            keywords: vec![
                "vulkan".to_string(),
                "spirv".to_string(),
                "compute_shader".to_string(),
            ],
            path: tmp.path().join("egm_vulkan_shader.egm.safetensors"),
            blake3_hash: String::new(),
        });

        let custom_routes = router.route_for_task("Bind Vulkan spirv compute_shader pass", 1);
        assert_eq!(custom_routes.len(), 1);
        assert_eq!(custom_routes[0].organ_name, "egm_vulkan_shader");

        let egm_file = tmp.path().join("egm_custom_disk.egm.safetensors");
        let (_, disk_hash) = pack_16kb_egm_safetensors(
            &["CustomKernel bound_to 16kb".to_string()],
            &egm_file,
        )
        .expect("pack custom disk organ");

        let mut fresh_router = DomainOrganRouter::empty();
        let loaded = fresh_router
            .load_directory(tmp.path())
            .expect("load_directory should succeed");
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].organ_name, "egm_custom_disk");
        assert_eq!(loaded[0].blake3_hash, disk_hash);
    }

    #[test]
    fn run_distill_campaign_harvests_decision_ledger_log_and_crystallizes() {
        let tmp = tempfile::tempdir().expect("tempdir creation should succeed");
        let log_path = tmp.path().join("session.log");
        let out_dir = tmp.path().join("ledger_out");

        let session_log = "\
[session] starting autonomous repair loop
<trace>
  <goal>Read hardware status register with deterministic C ABI layout</goal>
  <constraints>
    #[repr(C)] ABI layout required on register struct
    must use core::ptr::read_volatile
  </constraints>
  <hypotheses>
    1. Non-volatile deref allows compiler caching
    2. Missing #[repr(C)] permits field reordering
  </hypotheses>
  <plan>Define #[repr(C)] struct and read via read_volatile</plan>
  <verify_cmd>rustc --crate-type lib --emit=metadata</verify_cmd>
</trace>
<repair>
  <error_signature>ABI invariant violation: missing #[repr(C)] attribute</error_signature>
  <root_cause>Plain pointer dereference on non-repr(C) struct</root_cause>
  <delta>
#[repr(C)]
pub struct RegBlock {
    pub val: u32,
}

pub unsafe fn read_reg(ptr: *const RegBlock) -> u32 {
    core::ptr::read_volatile(&(*ptr).val)
}
  </delta>
</repair>
";
        fs::write(&log_path, session_log).expect("write session.log");

        let report = run_distill_campaign(
            &log_path,
            "cargo",
            "egm_rust_systems",
            &out_dir,
            None,
        )
        .expect("run_distill_campaign on .log decision ledger should succeed");

        assert!(report.crystallized);
        assert_eq!(report.harvested_count, 1);
        assert_eq!(report.passing_count, 1);
        assert_eq!(report.rejected_count, 0);
        assert_eq!(report.egm_tensor_bytes, 16384);
        assert_eq!(report.distill_rows, 1);

        let egm_path = report.egm_path.expect("egm_path must be emitted");
        assert!(egm_path.is_file());
        let vec = DomainOrganRouter::load_egm_vector(&egm_path).expect("load 16 KB vector");
        assert_eq!(vec.len(), 4096);

        let distill_path = report
            .distill_jsonl_path
            .expect("distill_70_30.jsonl must be emitted");
        assert!(distill_path.is_file());
        let rows = read_jsonl_values(&distill_path).expect("parse distill_70_30.jsonl");
        assert_eq!(rows.len(), 1);
        let row = &rows[0];
        assert_eq!(
            row.get("source_kind").and_then(Value::as_str),
            Some("decision_repair")
        );
        let invariants: Vec<&str> = row
            .get("invariants")
            .and_then(Value::as_array)
            .expect("invariants array")
            .iter()
            .filter_map(Value::as_str)
            .collect();
        assert!(invariants
            .iter()
            .any(|inv| inv.contains("#[repr(C)] ABI layout required")));
        assert!(invariants
            .iter()
            .any(|inv| inv.contains("Plain pointer dereference on non-repr(C) struct")));
    }
}

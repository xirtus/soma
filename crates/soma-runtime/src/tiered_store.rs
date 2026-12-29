// SPDX-License-Identifier: Apache-2.0
//! Tiered Weight Store & Qwen4-Style Static Lookup / Strata Demand Pager.
//!
//! Mounts a decentralized model bundle produced by `fnords decentralize`
//! (`decentralize.toml`, `vram_spine/`, `ram_offload/`, `nvme_lobes/`):
//!
//! - **Tier 0 (`VramSpine`)**: Active attention, GDN/QSA, norms, routers,
//!   shared experts, and hot experts mapped zero-copy from `spine.safetensors`.
//! - **Tier 1 (`RamOffload`)**: Host RAM zero-copy `mmap` backing for static
//!   factual tables (`embed_tokens`, Qwen4-style Per-Layer N-gram / PLE /
//!   Engram tables) and warm experts with O(1) deterministic BLAKE3 n-gram
//!   row lookup (`lookup_ngram_row`).
//! - **Tier 2 (`NvmeLobe`)**: Cold `.lobe` expert/MLP cartridges paged on
//!   demand through `soma_core::strata_pager::{TinyLfuExpertCache,
//!   plan_coalesced_reads, schedule_expert_centric_prefill}` with 4 KiB
//!   sequential DMA read coalescing and bounded memory slots.

use anyhow::{anyhow, bail, Context as _, Result};
use memmap2::Mmap;
use safetensors::SafeTensors;
use serde::{Deserialize, Serialize};
use soma_core::blake3;
use soma_core::strata_pager::{
    plan_coalesced_reads, schedule_expert_centric_prefill, ExpertBlockRequest, ExpertKey,
    ExpertPrefillGroup, TinyLfuExpertCache, TokenExpertRoute, DEFAULT_MAX_GAP_BYTES, PAGE_BYTES,
};
use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use crate::pager::{
    blake3_file_prefixed, normalize_blake3_hash, resolve_bundle_rel_path,
};

/// Expected schema version for `decentralize.toml`.
pub const DECENTRALIZED_SCHEMA: &str = "soma.decentralized/0.1";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemoryTier {
    VramSpine,
    RamOffload,
    NvmeLobe,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OffloadBlockEntry {
    pub name: String,
    pub layer_index: Option<usize>,
    pub expert_id: Option<usize>,
    pub dtype: String,
    pub shape: Vec<usize>,
    pub offset_bytes: u64,
    pub len_bytes: u64,
    pub aligned_len_bytes: u64,
    pub blake3: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OffloadShardIndex {
    pub schema: String,
    pub tier: MemoryTier,
    pub backing_file: String,
    pub page_bytes: u64,
    pub total_payload_bytes: u64,
    pub total_file_bytes: u64,
    pub backing_blake3: String,
    pub entries: Vec<OffloadBlockEntry>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LobeRef {
    pub name: String,
    pub layer_index: Option<usize>,
    pub lobe_dir: String,
    pub offsets_file: String,
    pub backing_file: String,
    pub backing_blake3: String,
    pub payload_bytes: u64,
    pub block_count: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DecentralizedManifest {
    pub schema: String,
    pub source_model: String,
    pub total_bytes: u64,
    pub vram_spine_bytes: u64,
    pub ram_offload_bytes: u64,
    pub nvme_lobe_bytes: u64,
    pub vram_spine_file: String,
    pub vram_spine_blake3: String,
    pub ram_index_file: Option<String>,
    pub ram_backing_file: Option<String>,
    pub ram_backing_blake3: Option<String>,
    pub nvme_lobes: Vec<LobeRef>,
}

/// Runtime telemetry for VRAM/RAM/NVMe paging efficiency.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TieredStoreTelemetry {
    pub vram_spine_bytes: u64,
    pub ram_offload_bytes: u64,
    pub nvme_lobe_bytes: u64,
    pub ram_lookup_hits: u64,
    pub nvme_cache_hits: u64,
    pub nvme_cache_misses: u64,
    pub coalesced_dma_bursts: u64,
    pub bytes_paged_from_nvme: u64,
    pub cached_nvme_slots: usize,
    pub cache_capacity_slots: usize,
    /// Number of token/layer steps served purely by the Tier-0 VRAM SVD core (zero offload I/O).
    pub fast_spine_skips: u64,
    /// Number of high-surprise steps that escalated to fetch an offloaded residual.
    pub residual_escalations: u64,
    /// Cumulative offload bytes avoided via surprise-gated fast-spine skipping.
    pub bandwidth_saved_bytes: u64,
}

struct NvmeLobeHandle {
    backing_path: PathBuf,
    entries_by_expert: HashMap<u32, Vec<OffloadBlockEntry>>,
}

/// Resolved payload for one `(layer, expert_id)` from either Tier-1 RAM or Tier-2 NVMe.
#[derive(Debug, Clone)]
pub struct PagedExpertBundle {
    pub layer: u16,
    pub expert_id: u32,
    pub source_tier: MemoryTier,
    /// `(tensor_or_block_name, exact_payload_bytes)`
    pub tensors: Vec<(String, Vec<u8>)>,
}

/// Pure-Rust 3-tier weight store mounting a `fnords decentralize` bundle.
pub struct TieredWeightStore {
    bundle_dir: PathBuf,
    manifest: DecentralizedManifest,
    spine_mmap: Mmap,
    spine_tensor_names: Vec<String>,
    ram_mmap: Option<Mmap>,
    ram_by_name: HashMap<String, OffloadBlockEntry>,
    ram_by_layer_expert: HashMap<(u16, u32), Vec<OffloadBlockEntry>>,
    nvme_lobes_by_layer: HashMap<u16, NvmeLobeHandle>,
    /// Bounded W-TinyLFU cache controlling which Tier-2 cold experts stay resident.
    expert_cache: TinyLfuExpertCache,
    /// Resident payload bytes for currently admitted Tier-2 experts.
    cached_payloads: HashMap<ExpertKey, Vec<(String, Vec<u8>)>>,
    telemetry: TieredStoreTelemetry,
}

impl TieredWeightStore {
    /// Open and validate a decentralized bundle directory produced by `fnords decentralize`.
    pub fn open(bundle_dir: &Path, nvme_cache_slots: usize) -> Result<Self> {
        let manifest_path = bundle_dir.join("decentralize.toml");
        let raw = fs::read_to_string(&manifest_path)
            .with_context(|| format!("failed to read {}", manifest_path.display()))?;
        let manifest: DecentralizedManifest = toml::from_str(&raw)
            .with_context(|| format!("invalid TOML in {}", manifest_path.display()))?;
        if manifest.schema != DECENTRALIZED_SCHEMA {
            bail!(
                "unsupported decentralized schema {:?} (expected {DECENTRALIZED_SCHEMA:?})",
                manifest.schema
            );
        }

        // 1. Mount Tier 0 VRAM Spine zero-copy (path contained + BLAKE3 verified).
        let spine_path = resolve_bundle_rel_path(bundle_dir, &manifest.vram_spine_file)?;
        let spine_file = File::open(&spine_path)
            .with_context(|| format!("open spine {}", spine_path.display()))?;
        let spine_mmap = unsafe { Mmap::map(&spine_file) }
            .with_context(|| format!("mmap spine {}", spine_path.display()))?;
        verify_slice_blake3(
            &spine_mmap[..],
            &manifest.vram_spine_blake3,
            "VRAM spine",
        )?;
        let st = SafeTensors::deserialize(&spine_mmap)
            .with_context(|| format!("invalid safetensors in {}", spine_path.display()))?;
        let mut spine_tensor_names: Vec<String> = st.names().into_iter().cloned().collect();
        spine_tensor_names.sort();

        // 2. Mount Tier 1 Host RAM offload zero-copy (if present).
        let mut ram_mmap = None;
        let mut ram_by_name = HashMap::new();
        let mut ram_by_layer_expert: HashMap<(u16, u32), Vec<OffloadBlockEntry>> = HashMap::new();

        if let (Some(idx_rel), Some(bin_rel)) =
            (&manifest.ram_index_file, &manifest.ram_backing_file)
        {
            let idx_path = resolve_bundle_rel_path(bundle_dir, idx_rel)?;
            let bin_path = resolve_bundle_rel_path(bundle_dir, bin_rel)?;
            let idx: OffloadShardIndex = serde_json::from_slice(
                &fs::read(&idx_path)
                    .with_context(|| format!("read ram index {}", idx_path.display()))?,
            )?;
            let bin_file =
                File::open(&bin_path).with_context(|| format!("open {}", bin_path.display()))?;
            let mmap = unsafe { Mmap::map(&bin_file) }
                .with_context(|| format!("mmap {}", bin_path.display()))?;
            if !idx.backing_blake3.trim().is_empty() {
                verify_slice_blake3(&mmap[..], &idx.backing_blake3, "RAM index backing")?;
            }
            if let Some(want) = manifest.ram_backing_blake3.as_deref() {
                verify_slice_blake3(&mmap[..], want, "RAM manifest backing")?;
            }

            for entry in idx.entries {
                if entry.offset_bytes % PAGE_BYTES != 0 {
                    bail!(
                        "RAM offload block {} is not 4 KiB-aligned (offset={})",
                        entry.name,
                        entry.offset_bytes
                    );
                }
                let end = entry
                    .offset_bytes
                    .checked_add(entry.len_bytes)
                    .ok_or_else(|| anyhow!("RAM offload block {} offset overflow", entry.name))?;
                if end > mmap.len() as u64 {
                    bail!(
                        "RAM offload block {} slice {}..{} exceeds backing length {}",
                        entry.name,
                        entry.offset_bytes,
                        end,
                        mmap.len()
                    );
                }
                let start_usize = usize::try_from(entry.offset_bytes)
                    .map_err(|_| anyhow!("RAM offload block {} offset overflow", entry.name))?;
                let end_usize = usize::try_from(end)
                    .map_err(|_| anyhow!("RAM offload block {} end overflow", entry.name))?;
                verify_slice_blake3(
                    &mmap[start_usize..end_usize],
                    &entry.blake3,
                    &format!("RAM block {}", entry.name),
                )?;
                if let (Some(l), Some(e)) = (entry.layer_index, entry.expert_id) {
                    ram_by_layer_expert
                        .entry((l as u16, e as u32))
                        .or_default()
                        .push(entry.clone());
                }
                ram_by_name.insert(entry.name.clone(), entry);
            }
            ram_mmap = Some(mmap);
        }

        // 3. Index Tier 2 NVMe .lobe cartridges (lazy disk I/O — cold weights stay on SSD!).
        let mut nvme_lobes_by_layer: HashMap<u16, NvmeLobeHandle> = HashMap::new();
        for lobe_ref in &manifest.nvme_lobes {
            let offsets_path = resolve_bundle_rel_path(bundle_dir, &lobe_ref.offsets_file)?;
            let backing_path = resolve_bundle_rel_path(bundle_dir, &lobe_ref.backing_file)?;
            let idx: OffloadShardIndex = serde_json::from_slice(
                &fs::read(&offsets_path)
                    .with_context(|| format!("read lobe offsets {}", offsets_path.display()))?,
            )?;
            let backing_len = fs::metadata(&backing_path)
                .with_context(|| format!("stat lobe backing {}", backing_path.display()))?
                .len();
            let actual_hash = blake3_file_prefixed(&backing_path)?;
            let expected_hash = normalize_blake3_hash(&lobe_ref.backing_blake3)?;
            if actual_hash != expected_hash {
                bail!(
                    "BLAKE3 mismatch on NVMe lobe {}: expected {}, got {}",
                    backing_path.display(),
                    expected_hash,
                    actual_hash
                );
            }
            if !idx.backing_blake3.trim().is_empty() {
                let expected_idx_hash = normalize_blake3_hash(&idx.backing_blake3)?;
                if actual_hash != expected_idx_hash {
                    bail!(
                        "BLAKE3 mismatch on NVMe index {} vs {}: expected {}, got {}",
                        offsets_path.display(),
                        backing_path.display(),
                        expected_idx_hash,
                        actual_hash
                    );
                }
            }

            let mut backing_file = File::open(&backing_path)
                .with_context(|| format!("open lobe backing {}", backing_path.display()))?;
            let mut entries_by_expert: HashMap<u32, Vec<OffloadBlockEntry>> = HashMap::new();
            for entry in idx.entries {
                if entry.offset_bytes % PAGE_BYTES != 0 {
                    bail!(
                        "NVMe .lobe block {} is not 4 KiB-aligned (offset={})",
                        entry.name,
                        entry.offset_bytes
                    );
                }
                let end = entry
                    .offset_bytes
                    .checked_add(entry.len_bytes)
                    .ok_or_else(|| anyhow!("NVMe .lobe block {} offset overflow", entry.name))?;
                if end > backing_len {
                    bail!(
                        "NVMe .lobe block {} slice {}..{} exceeds backing length {}",
                        entry.name,
                        entry.offset_bytes,
                        end,
                        backing_len
                    );
                }
                backing_file.seek(SeekFrom::Start(entry.offset_bytes))?;
                verify_stream_blake3(
                    &mut backing_file,
                    entry.len_bytes,
                    &entry.blake3,
                    &format!("NVMe block {}", entry.name),
                )?;
                let eid = entry.expert_id.unwrap_or(0) as u32;
                entries_by_expert.entry(eid).or_default().push(entry);
            }

            if let Some(layer) = lobe_ref.layer_index {
                nvme_lobes_by_layer.insert(
                    layer as u16,
                    NvmeLobeHandle {
                        backing_path,
                        entries_by_expert,
                    },
                );
            }
        }

        let telemetry = TieredStoreTelemetry {
            vram_spine_bytes: manifest.vram_spine_bytes,
            ram_offload_bytes: manifest.ram_offload_bytes,
            nvme_lobe_bytes: manifest.nvme_lobe_bytes,
            cache_capacity_slots: nvme_cache_slots,
            ..Default::default()
        };

        Ok(Self {
            bundle_dir: bundle_dir.to_path_buf(),
            manifest,
            spine_mmap,
            spine_tensor_names,
            ram_mmap,
            ram_by_name,
            ram_by_layer_expert,
            nvme_lobes_by_layer,
            expert_cache: TinyLfuExpertCache::new(nvme_cache_slots),
            cached_payloads: HashMap::new(),
            telemetry,
        })
    }

    pub fn bundle_dir(&self) -> &Path {
        &self.bundle_dir
    }

    pub fn manifest(&self) -> &DecentralizedManifest {
        &self.manifest
    }

    pub fn spine_tensor_names(&self) -> &[String] {
        &self.spine_tensor_names
    }

    pub fn spine_bytes(&self) -> &[u8] {
        &self.spine_mmap
    }

    pub fn telemetry(&self) -> TieredStoreTelemetry {
        let mut t = self.telemetry.clone();
        t.cached_nvme_slots = self.cached_payloads.len();
        t
    }

    /// Zero-copy O(1) lookup of a single row from a Tier-1 Host RAM table
    /// (e.g., `model.embed_tokens.weight` or Qwen4 `per_layer_embed` table).
    pub fn lookup_ram_table_row(&mut self, table_name: &str, row_idx: usize) -> Result<&[u8]> {
        let entry = self
            .ram_by_name
            .get(table_name)
            .ok_or_else(|| anyhow!("Tier-1 RAM table {table_name:?} not found"))?;
        let mmap = self
            .ram_mmap
            .as_ref()
            .ok_or_else(|| anyhow!("Tier-1 RAM backing file not mounted"))?;
        if entry.shape.is_empty() || entry.shape[0] == 0 {
            bail!("RAM table {table_name:?} has empty shape {:?}", entry.shape);
        }
        let num_rows = entry.shape[0];
        if row_idx >= num_rows {
            bail!("row_idx {row_idx} out of bounds for table {table_name:?} ({num_rows} rows)");
        }
        let row_bytes = (entry.len_bytes as usize) / num_rows;
        let base = entry.offset_bytes as usize;
        let start = base + row_idx * row_bytes;
        let end = start + row_bytes;
        if end > mmap.len() {
            bail!("RAM table slice {start}..{end} exceeds mmap len {}", mmap.len());
        }
        self.telemetry.ram_lookup_hits += 1;
        Ok(&mmap[start..end])
    }

    /// Qwen4-style deterministic Per-Layer N-gram / Engram table lookup in Host RAM.
    ///
    /// Deterministically hashes `token_ngram` with BLAKE3 modulo `num_rows` and
    /// returns `(row_idx, zero_copy_row_bytes)` directly from Tier-1 Host RAM
    /// without touching GPU VRAM.
    pub fn lookup_ngram_engram_row(
        &mut self,
        table_name: &str,
        token_ngram: &[u32],
    ) -> Result<(usize, &[u8])> {
        let num_rows = {
            let entry = self
                .ram_by_name
                .get(table_name)
                .ok_or_else(|| anyhow!("Tier-1 RAM table {table_name:?} not found"))?;
            if entry.shape.is_empty() || entry.shape[0] == 0 {
                bail!("RAM table {table_name:?} has empty shape");
            }
            entry.shape[0]
        };
        let row_idx = hash_ngram_to_row(token_ngram, num_rows);
        let bytes = self.lookup_ram_table_row(table_name, row_idx)?;
        Ok((row_idx, bytes))
    }

    /// Group a batch of token-to-expert routing decisions by `(layer, expert_id)`
    /// via `soma_core::strata_pager::schedule_expert_centric_prefill`, so each
    /// offloaded expert is fetched once per layer per batch.
    pub fn schedule_prefill(&self, routes: &[TokenExpertRoute]) -> Vec<ExpertPrefillGroup> {
        schedule_expert_centric_prefill(routes)
    }

    /// Fetch one or more offloaded experts for `layer`.
    ///
    /// - Warm experts in Tier-1 Host RAM are returned directly from `mmap`.
    /// - Cold experts in Tier-2 NVMe `.lobe` cartridges are checked in the
    ///   W-TinyLFU cache; misses are coalesced into minimal 4 KiB-aligned
    ///   sequential DMA bursts via `plan_coalesced_reads`, read from disk,
    ///   verified against BLAKE3 (always fail-closed), and admitted into the
    ///   bounded W-TinyLFU cache.
    pub fn fetch_experts_for_layer(
        &mut self,
        layer: u16,
        expert_ids: &[u32],
        _verify_blake3: bool,
    ) -> Result<Vec<PagedExpertBundle>> {
        let mut results: HashMap<u32, PagedExpertBundle> = HashMap::new();
        let mut nvme_misses: Vec<u32> = Vec::new();
        let mut nvme_miss_set: HashSet<u32> = HashSet::new();

        for &eid in expert_ids {
            if results.contains_key(&eid) {
                continue;
            }
            // 1. Check Tier-1 Host RAM warm experts.
            if let (Some(mmap), Some(entries)) = (
                self.ram_mmap.as_ref(),
                self.ram_by_layer_expert.get(&(layer, eid)),
            ) {
                let mut tensors = Vec::with_capacity(entries.len());
                for e in entries {
                    let start = usize::try_from(e.offset_bytes)
                        .map_err(|_| anyhow!("RAM block {} offset overflow", e.name))?;
                    let len = usize::try_from(e.len_bytes)
                        .map_err(|_| anyhow!("RAM block {} length overflow", e.name))?;
                    let end = start
                        .checked_add(len)
                        .ok_or_else(|| anyhow!("RAM block {} range overflow", e.name))?;
                    if end > mmap.len() {
                        bail!(
                            "RAM block {} slice {}..{} exceeds mmap length {}",
                            e.name,
                            start,
                            end,
                            mmap.len()
                        );
                    }
                    let slice = &mmap[start..end];
                    verify_slice_blake3(
                        slice,
                        &e.blake3,
                        &format!("RAM block {}", e.name),
                    )?;
                    tensors.push((e.name.clone(), slice.to_vec()));
                }
                self.telemetry.ram_lookup_hits += 1;
                results.insert(
                    eid,
                    PagedExpertBundle {
                        layer,
                        expert_id: eid,
                        source_tier: MemoryTier::RamOffload,
                        tensors,
                    },
                );
                continue;
            }

            // 2. Check Tier-2 W-TinyLFU resident cache.
            let key = ExpertKey::new(layer, eid);
            if self.expert_cache.access(layer, eid) {
                if let Some(tensors) = self.cached_payloads.get(&key) {
                    self.telemetry.nvme_cache_hits += 1;
                    results.insert(
                        eid,
                        PagedExpertBundle {
                            layer,
                            expert_id: eid,
                            source_tier: MemoryTier::NvmeLobe,
                            tensors: tensors.clone(),
                        },
                    );
                    continue;
                }
            }

            // 3. Queue Tier-2 NVMe miss for coalesced 4 KiB DMA read.
            if nvme_miss_set.insert(eid) {
                nvme_misses.push(eid);
            }
        }

        // Satisfy all Tier-2 misses for this layer in coalesced 4 KiB bursts.
        if !nvme_misses.is_empty() {
            let lobe = self.nvme_lobes_by_layer.get(&layer).ok_or_else(|| {
                anyhow!("no Tier-2 NVMe .lobe cartridge mounted for layer {layer}")
            })?;

            let mut requests: Vec<ExpertBlockRequest> = Vec::new();
            for &eid in &nvme_misses {
                let entries = lobe.entries_by_expert.get(&eid).ok_or_else(|| {
                    anyhow!("expert {eid} not found in Tier-2 .lobe for layer {layer}")
                })?;
                for e in entries {
                    requests.push(ExpertBlockRequest {
                        offset_bytes: e.offset_bytes,
                        len_bytes: e.len_bytes,
                        expert_id: eid,
                    });
                }
            }

            let coalesced = plan_coalesced_reads(&requests, DEFAULT_MAX_GAP_BYTES);
            let mut file = File::open(&lobe.backing_path)
                .with_context(|| format!("open NVMe lobe {}", lobe.backing_path.display()))?;

            // Read each coalesced 4 KiB-aligned burst in a single sequential I/O.
            let mut fetched_by_expert: HashMap<u32, Vec<(String, Vec<u8>)>> = HashMap::new();
            for burst in &coalesced {
                let burst_len = usize::try_from(burst.len_bytes)
                    .map_err(|_| anyhow!("NVMe burst length overflow"))?;
                let burst_end = burst
                    .offset_bytes
                    .checked_add(burst.len_bytes)
                    .ok_or_else(|| anyhow!("NVMe burst range overflow"))?;
                let mut buf = vec![0u8; burst_len];
                file.seek(SeekFrom::Start(burst.offset_bytes))?;
                file.read_exact(&mut buf)?;
                self.telemetry.coalesced_dma_bursts += 1;
                self.telemetry.bytes_paged_from_nvme += burst.len_bytes;

                for &eid in &burst.expert_ids {
                    if let Some(entries) = lobe.entries_by_expert.get(&eid) {
                        for e in entries {
                            let e_end = e
                                .offset_bytes
                                .checked_add(e.len_bytes)
                                .ok_or_else(|| anyhow!("NVMe block {} range overflow", e.name))?;
                            if e.offset_bytes >= burst.offset_bytes && e_end <= burst_end {
                                let rel = usize::try_from(e.offset_bytes - burst.offset_bytes)
                                    .map_err(|_| anyhow!("NVMe block {} offset overflow", e.name))?;
                                let len = usize::try_from(e.len_bytes)
                                    .map_err(|_| anyhow!("NVMe block {} len overflow", e.name))?;
                                let end = rel.checked_add(len).ok_or_else(|| {
                                    anyhow!("NVMe block {} slice overflow", e.name)
                                })?;
                                let slice = buf.get(rel..end).ok_or_else(|| {
                                    anyhow!(
                                        "NVMe block {} slice {rel}..{end} outside burst of {}",
                                        e.name,
                                        buf.len()
                                    )
                                })?;
                                verify_slice_blake3(
                                    slice,
                                    &e.blake3,
                                    &format!("NVMe block {}", e.name),
                                )?;
                                fetched_by_expert
                                    .entry(eid)
                                    .or_default()
                                    .push((e.name.clone(), slice.to_vec()));
                            }
                        }
                    }
                }
            }

            for eid in nvme_misses {
                self.telemetry.nvme_cache_misses += 1;
                let tensors = fetched_by_expert.remove(&eid).unwrap_or_default();
                let key = ExpertKey::new(layer, eid);
                let admit = self.expert_cache.admit(layer, eid);
                if let Some(evicted) = admit.evicted {
                    self.cached_payloads.remove(&evicted);
                }
                if admit.admitted {
                    self.cached_payloads.insert(key, tensors.clone());
                }
                results.insert(
                    eid,
                    PagedExpertBundle {
                        layer,
                        expert_id: eid,
                        source_tier: MemoryTier::NvmeLobe,
                        tensors,
                    },
                );
            }
        }

        // Return in caller's requested order without an extra clone of each bundle.
        let mut out = Vec::with_capacity(expert_ids.len());
        for &eid in expert_ids {
            if let Some(bundle) = results.remove(&eid) {
                out.push(bundle);
            } else if let Some(existing) = out.iter().find(|b| b.expert_id == eid) {
                out.push(existing.clone());
            }
        }
        Ok(out)
    }

    /// Surprise-gated SVD residual fetch (Self-Speculative Fast-Spine mode).
    ///
    /// When `logit_lens_surprise < surprise_threshold`, skips fetching the offloaded
    /// residual completely (returning `Ok(None)`) and records the saved memory bandwidth
    /// in telemetry so Tier 0 runs purely in VRAM.
    ///
    /// When `logit_lens_surprise >= surprise_threshold`, fetches the residual from
    /// Tier-1 Host RAM, dequantizing `Q8_ROW` on the fly to `Vec<f32>` if quantized.
    pub fn fetch_svd_residual_gated(
        &mut self,
        residual_name: &str,
        logit_lens_surprise: f32,
        surprise_threshold: f32,
    ) -> Result<Option<Vec<f32>>> {
        let entry = self
            .ram_by_name
            .get(residual_name)
            .ok_or_else(|| anyhow!("offloaded SVD residual {residual_name:?} not found"))?
            .clone();

        let mmap = self
            .ram_mmap
            .as_ref()
            .ok_or_else(|| anyhow!("Tier-1 RAM backing file not mounted"))?;
        let start = usize::try_from(entry.offset_bytes)
            .map_err(|_| anyhow!("SVD residual {residual_name:?} offset overflow"))?;
        let len = usize::try_from(entry.len_bytes)
            .map_err(|_| anyhow!("SVD residual {residual_name:?} length overflow"))?;
        let end = start
            .checked_add(len)
            .ok_or_else(|| anyhow!("SVD residual {residual_name:?} range overflow"))?;
        if end > mmap.len() {
            bail!(
                "SVD residual {residual_name:?} slice {start}..{end} exceeds mmap length {}",
                mmap.len()
            );
        }
        let raw = &mmap[start..end];
        verify_slice_blake3(
            raw,
            &entry.blake3,
            &format!("RAM residual {residual_name}"),
        )?;

        if logit_lens_surprise < surprise_threshold {
            self.telemetry.fast_spine_skips += 1;
            self.telemetry.bandwidth_saved_bytes += entry.len_bytes;
            return Ok(None);
        }

        self.telemetry.residual_escalations += 1;
        self.telemetry.ram_lookup_hits += 1;

        if entry.dtype == "Q4_GROUP64" {
            if entry.shape.len() != 2 {
                bail!("Q4_GROUP64 residual must be 2D, got {:?}", entry.shape);
            }
            let rows = entry.shape[0];
            let cols = entry.shape[1];
            let total = rows
                .checked_mul(cols)
                .ok_or_else(|| anyhow!("Q4_GROUP64 residual shape overflow"))?;
            let group_size = 64usize;
            let num_groups = (total + group_size - 1) / group_size;
            let scales_bytes = num_groups
                .checked_mul(2)
                .ok_or_else(|| anyhow!("Q4_GROUP64 scales overflow"))?;
            let packed_len = (total + 1) / 2;
            let expected_len = scales_bytes
                .checked_add(packed_len)
                .ok_or_else(|| anyhow!("Q4_GROUP64 total length overflow"))?;
            if raw.len() != expected_len {
                bail!(
                    "corrupt Q4_GROUP64 residual length {} for [{rows}, {cols}]",
                    raw.len()
                );
            }
            let mut scales = Vec::with_capacity(num_groups);
            for g in 0..num_groups {
                scales.push(f16_le_to_f32(raw[2 * g], raw[2 * g + 1]));
            }
            let packed = &raw[scales_bytes..];
            let mut out = vec![0.0f32; total];
            for i in 0..total {
                let byte = packed[i / 2];
                let nib = if i % 2 == 0 { byte & 0x0F } else { (byte >> 4) & 0x0F };
                let q = (nib as i8) - 8;
                out[i] = (q as f32) * scales[i / group_size];
            }
            Ok(Some(out))
        } else if entry.dtype == "Q8_ROW" {
            if entry.shape.len() != 2 {
                bail!("Q8_ROW residual must be 2D, got {:?}", entry.shape);
            }
            let rows = entry.shape[0];
            let cols = entry.shape[1];
            let total = rows
                .checked_mul(cols)
                .ok_or_else(|| anyhow!("Q8_ROW residual shape overflow"))?;
            let scales_bytes = rows
                .checked_mul(4)
                .ok_or_else(|| anyhow!("Q8_ROW scales overflow"))?;
            let expected_len = scales_bytes
                .checked_add(total)
                .ok_or_else(|| anyhow!("Q8_ROW total length overflow"))?;
            if raw.len() != expected_len {
                bail!("corrupt Q8_ROW residual length {} for [{rows}, {cols}]", raw.len());
            }
            let mut out = vec![0.0f32; total];
            for r in 0..rows {
                let s = f32::from_le_bytes(raw[r * 4..(r + 1) * 4].try_into().unwrap());
                let q_row = &raw[scales_bytes + r * cols..scales_bytes + (r + 1) * cols];
                let dst = &mut out[r * cols..(r + 1) * cols];
                for (d, &qb) in dst.iter_mut().zip(q_row.iter()) {
                    *d = (qb as i8 as f32) * s;
                }
            }
            Ok(Some(out))
        } else if entry.dtype == "F32" {
            let out: Vec<f32> = raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            Ok(Some(out))
        } else {
            bail!("unsupported residual dtype {} for direct f32 decode", entry.dtype);
        }
    }
}

/// Hardware-elastic deployment profile automatically chosen from host VRAM/RAM.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DeviceProfile {
    /// <= 12 GiB VRAM/unified: Tier 0 VRAM, Tier 1 RAM mmap, Tier 2 NVMe (16 W-TinyLFU slots).
    EdgeLaptop,
    /// 16–48 GiB Apple Silicon / unified: Tier 0 + Tier 1 pinned, Tier 2 NVMe (128 slots).
    UnifiedWorkstation,
    /// >= 64 GiB VRAM / multi-GPU: promote all Tier-2 slots into resident cache (zero disk paging).
    HighVramServer,
}

/// Hardware budget passed to [`TieredWeightStore::open_auto_profile`].
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct HardwareBudget {
    pub vram_mb: u64,
    pub ram_mb: u64,
}

impl TieredWeightStore {
    /// Open a decentralized bundle and automatically size its W-TinyLFU cache &
    /// residency profile for the host's hardware budget ("one bundle, any device").
    pub fn open_auto_profile(
        bundle_dir: &Path,
        budget: HardwareBudget,
    ) -> Result<(Self, DeviceProfile)> {
        let manifest_path = bundle_dir.join("decentralize.toml");
        let manifest: DecentralizedManifest = toml::from_str(&fs::read_to_string(&manifest_path)?)?;
        let total_blocks: usize = manifest.nvme_lobes.iter().map(|l| l.block_count).sum();
        let total_mb = manifest.total_bytes / (1024 * 1024);

        let (profile, slots) = if budget.vram_mb >= total_mb.saturating_add(4096)
            || budget.vram_mb >= 65_536
        {
            (DeviceProfile::HighVramServer, total_blocks.max(64))
        } else if budget.vram_mb >= 16_384 || budget.ram_mb >= 24_576 {
            (DeviceProfile::UnifiedWorkstation, 128)
        } else {
            (DeviceProfile::EdgeLaptop, 16)
        };

        let store = Self::open(bundle_dir, slots)?;
        Ok((store, profile))
    }
}

/// Self-Speculative Fast-Spine tracker: drafts tokens purely on Tier-0 VRAM SVD
/// core and escalates only high-surprise tokens to batch-verify against Tier-1/2
/// Q4/Q8 residuals.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FastSpineSpeculator {
    pub surprise_threshold: f32,
    pub draft_window: usize,
    pub total_tokens: u64,
    pub fast_spine_accepted: u64,
    pub residual_verified: u64,
}

impl Default for FastSpineSpeculator {
    fn default() -> Self {
        Self::new(0.35, 8)
    }
}

impl FastSpineSpeculator {
    pub fn new(surprise_threshold: f32, draft_window: usize) -> Self {
        Self {
            surprise_threshold,
            draft_window: draft_window.max(1),
            total_tokens: 0,
            fast_spine_accepted: 0,
            residual_verified: 0,
        }
    }

    /// Evaluate a draft window of per-token Logit-Lens surprises and return the
    /// indices within the window that require exact Tier-1/2 residual verification.
    pub fn select_tokens_for_verification(&mut self, draft_surprises: &[f32]) -> Vec<usize> {
        let mut need_verify = Vec::new();
        for (idx, &s) in draft_surprises.iter().enumerate() {
            self.total_tokens += 1;
            if s >= self.surprise_threshold {
                self.residual_verified += 1;
                need_verify.push(idx);
            } else {
                self.fast_spine_accepted += 1;
            }
        }
        need_verify
    }

    /// Fraction of tokens served purely on Tier-0 VRAM with zero offload I/O.
    pub fn fast_spine_ratio(&self) -> f64 {
        if self.total_tokens == 0 {
            0.0
        } else {
            self.fast_spine_accepted as f64 / self.total_tokens as f64
        }
    }
}

/// Wire protocol payload for Zebra (`zebra serve`) tiered-spine & epistemic-gate execution.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ZebraTieredRequest {
    pub spine_mode: String,
    pub surprise_threshold: f32,
    pub abstain_on_ungrounded: bool,
    pub residual_store: String,
    pub crafts: Vec<ZebraCraftMount>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ZebraCraftMount {
    pub id: String,
    pub scale: f32,
}

/// Pure-Rust IEEE-754 binary16 (`f16`) little-endian decoder (no external dep).
fn f16_le_to_f32(lo: u8, hi: u8) -> f32 {
    let bits = u16::from_le_bytes([lo, hi]);
    let sign = ((bits >> 15) as u32) << 31;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let frac = (bits & 0x03FF) as u32;
    let f32_bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let mut e = 127 - 14;
            let mut f = frac;
            while (f & 0x0400) == 0 {
                f <<= 1;
                e -= 1;
            }
            f &= 0x03FF;
            sign | (e << 23) | (f << 13)
        }
    } else if exp == 31 {
        sign | (0xFF << 23) | (frac << 13)
    } else {
        sign | ((exp + (127 - 15)) << 23) | (frac << 13)
    };
    f32::from_bits(f32_bits)
}

/// Centroid-key router for dense SwiGLU MLPs converted into Virtual Micro-Experts.
#[derive(Debug, Clone, Default)]
pub struct VirtualExpertRouter {
    /// `(expert_id, unit_normalized_router_key)`
    keys: Vec<(u32, Vec<f32>)>,
}

impl VirtualExpertRouter {
    pub fn new(keys: Vec<(u32, Vec<f32>)>) -> Self {
        Self { keys }
    }

    /// Score all virtual micro-experts against `hidden_state` by dot product and
    /// return the top-`top_k` `(expert_id, score)` sorted descending.
    pub fn route_top_k(&self, hidden_state: &[f32], top_k: usize) -> Vec<(u32, f32)> {
        let mut scored: Vec<(u32, f32)> = self
            .keys
            .iter()
            .map(|(eid, key)| {
                let dot: f32 = key
                    .iter()
                    .zip(hidden_state.iter())
                    .map(|(&k, &h)| k * h)
                    .sum();
                (*eid, dot)
            })
            .collect();
        scored.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.0.cmp(&b.0))
        });
        scored.truncate(top_k);
        scored
    }
}

fn verify_stream_blake3(
    reader: &mut impl Read,
    len_bytes: u64,
    expected: &str,
    label: &str,
) -> Result<()> {
    let want = normalize_blake3_hash(expected)
        .with_context(|| format!("invalid BLAKE3 hash for {label}"))?;
    let mut hasher = blake3::Hasher::new();
    let mut remaining = len_bytes;
    let mut buf = [0u8; 64 * 1024];
    while remaining > 0 {
        let take = (remaining.min(buf.len() as u64)) as usize;
        let n = reader
            .read(&mut buf[..take])
            .with_context(|| format!("failed to read {label}"))?;
        if n == 0 {
            bail!("unexpected EOF while hashing {label} ({remaining} bytes remaining)");
        }
        hasher.update(&buf[..n]);
        remaining -= n as u64;
    }
    let digest = hasher.finalize();
    let mut got = String::with_capacity(7 + 64);
    got.push_str("blake3:");
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut got, "{b:02x}");
    }
    if got != want {
        bail!("BLAKE3 mismatch on {label}: expected {want}, got {got}");
    }
    Ok(())
}

fn verify_slice_blake3(slice: &[u8], expected: &str, label: &str) -> Result<()> {
    let want = normalize_blake3_hash(expected)
        .with_context(|| format!("invalid BLAKE3 hash for {label}"))?;
    let got = blake3_prefixed(slice);
    if got != want {
        bail!("BLAKE3 mismatch on {label}: expected {want}, got {got}");
    }
    Ok(())
}

fn blake3_prefixed(bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    let digest = blake3::hash(bytes);
    let mut s = String::with_capacity(7 + 64);
    s.push_str("blake3:");
    for b in digest {
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

/// Deterministic BLAKE3 n-gram hash -> `[0, num_rows)` matching Qwen4 PLE/Engram lookup semantics.
pub fn hash_ngram_to_row(token_ngram: &[u32], num_rows: usize) -> usize {
    if num_rows <= 1 {
        return 0;
    }
    let mut bytes = Vec::with_capacity(token_ngram.len() * 4);
    for &t in token_ngram {
        bytes.extend_from_slice(&t.to_le_bytes());
    }
    let digest = blake3::hash(&bytes);
    let h = u64::from_le_bytes(digest[..8].try_into().unwrap());
    (h % num_rows as u64) as usize
}

#[cfg(test)]
mod tests {
    use super::*;
    use safetensors::tensor::{Dtype, TensorView};
    use std::io::Write;
    use tempfile::tempdir;

    fn write_aligned(f: &mut File, cursor: &mut u64, payload: &[u8]) -> (u64, u64, String) {
        let off = *cursor;
        let len = payload.len() as u64;
        let aligned = ((len + PAGE_BYTES - 1) / PAGE_BYTES).max(1) * PAGE_BYTES;
        f.write_all(payload).unwrap();
        let pad = (aligned - len) as usize;
        if pad > 0 {
            f.write_all(&vec![0u8; pad]).unwrap();
        }
        *cursor += aligned;
        (off, aligned, blake3_prefixed(payload))
    }

    #[test]
    fn tiered_store_ram_ngram_lookup_and_coalesced_nvme_paging() {
        let dir = tempdir().unwrap();
        let root = dir.path();
        fs::create_dir_all(root.join("vram_spine")).unwrap();
        fs::create_dir_all(root.join("ram_offload")).unwrap();
        fs::create_dir_all(root.join("nvme_lobes/layer_000.lobe")).unwrap();

        // Tier 0 VRAM spine
        let attn = vec![9u8; 32];
        let spine_path = root.join("vram_spine/spine.safetensors");
        safetensors::serialize_to_file(
            vec![(
                "model.layers.0.self_attn.q_proj.weight".to_string(),
                TensorView::new(Dtype::U8, vec![4, 8], &attn).unwrap(),
            )],
            &None,
            &spine_path,
        )
        .unwrap();
        let spine_hash = blake3_prefixed(&fs::read(&spine_path).unwrap());

        // Tier 1 Host RAM: 8-row Qwen4 PLE n-gram table (each row = 4 bytes) + warm expert 0
        let mut ram_file = File::create(root.join("ram_offload/ram_tables.bin")).unwrap();
        let mut ram_cur = 0u64;
        let mut ple_bytes = Vec::new();
        for row in 0..8u8 {
            ple_bytes.extend([row, row + 10, row + 20, row + 30]);
        }
        let (ple_off, ple_al, ple_hash) = write_aligned(&mut ram_file, &mut ram_cur, &ple_bytes);
        let warm_exp0 = vec![77u8; 16];
        let (w0_off, w0_al, w0_hash) = write_aligned(&mut ram_file, &mut ram_cur, &warm_exp0);
        drop(ram_file);
        let ram_backing_hash =
            blake3_prefixed(&fs::read(root.join("ram_offload/ram_tables.bin")).unwrap());

        let ram_idx = OffloadShardIndex {
            schema: DECENTRALIZED_SCHEMA.to_string(),
            tier: MemoryTier::RamOffload,
            backing_file: "ram_tables.bin".to_string(),
            page_bytes: PAGE_BYTES,
            total_payload_bytes: (ple_bytes.len() + warm_exp0.len()) as u64,
            total_file_bytes: ram_cur,
            backing_blake3: ram_backing_hash.clone(),
            entries: vec![
                OffloadBlockEntry {
                    name: "model.layers.0.per_layer_embed.ngram.weight".to_string(),
                    layer_index: Some(0),
                    expert_id: None,
                    dtype: "U8".to_string(),
                    shape: vec![8, 4],
                    offset_bytes: ple_off,
                    len_bytes: ple_bytes.len() as u64,
                    aligned_len_bytes: ple_al,
                    blake3: ple_hash,
                },
                OffloadBlockEntry {
                    name: "model.layers.0.switch_mlp.up_proj.weight#expert_0".to_string(),
                    layer_index: Some(0),
                    expert_id: Some(0),
                    dtype: "U8".to_string(),
                    shape: vec![1, 4, 4],
                    offset_bytes: w0_off,
                    len_bytes: warm_exp0.len() as u64,
                    aligned_len_bytes: w0_al,
                    blake3: w0_hash,
                },
            ],
        };
        fs::write(
            root.join("ram_offload/ram_index.json"),
            serde_json::to_vec_pretty(&ram_idx).unwrap(),
        )
        .unwrap();

        // Tier 2 NVMe .lobe: cold experts 1 and 2 on adjacent 4 KiB pages (should coalesce into 1 burst!)
        let mut nvme_file =
            File::create(root.join("nvme_lobes/layer_000.lobe/blocks.bin")).unwrap();
        let mut nvme_cur = 0u64;
        let cold1 = vec![11u8; 32];
        let cold2 = vec![22u8; 32];
        let (c1_off, c1_al, c1_hash) = write_aligned(&mut nvme_file, &mut nvme_cur, &cold1);
        let (c2_off, c2_al, c2_hash) = write_aligned(&mut nvme_file, &mut nvme_cur, &cold2);
        drop(nvme_file);
        let nvme_backing_hash =
            blake3_prefixed(&fs::read(root.join("nvme_lobes/layer_000.lobe/blocks.bin")).unwrap());

        let nvme_idx = OffloadShardIndex {
            schema: DECENTRALIZED_SCHEMA.to_string(),
            tier: MemoryTier::NvmeLobe,
            backing_file: "blocks.bin".to_string(),
            page_bytes: PAGE_BYTES,
            total_payload_bytes: 64,
            total_file_bytes: nvme_cur,
            backing_blake3: nvme_backing_hash.clone(),
            entries: vec![
                OffloadBlockEntry {
                    name: "model.layers.0.switch_mlp.up_proj.weight#expert_1".to_string(),
                    layer_index: Some(0),
                    expert_id: Some(1),
                    dtype: "U8".to_string(),
                    shape: vec![1, 4, 8],
                    offset_bytes: c1_off,
                    len_bytes: 32,
                    aligned_len_bytes: c1_al,
                    blake3: c1_hash,
                },
                OffloadBlockEntry {
                    name: "model.layers.0.switch_mlp.up_proj.weight#expert_2".to_string(),
                    layer_index: Some(0),
                    expert_id: Some(2),
                    dtype: "U8".to_string(),
                    shape: vec![1, 4, 8],
                    offset_bytes: c2_off,
                    len_bytes: 32,
                    aligned_len_bytes: c2_al,
                    blake3: c2_hash,
                },
            ],
        };
        fs::write(
            root.join("nvme_lobes/layer_000.lobe/offsets.json"),
            serde_json::to_vec_pretty(&nvme_idx).unwrap(),
        )
        .unwrap();

        let manifest = DecentralizedManifest {
            schema: DECENTRALIZED_SCHEMA.to_string(),
            source_model: "synthetic-qwen4".to_string(),
            total_bytes: 32 + 32 + 16 + 64,
            vram_spine_bytes: 32,
            ram_offload_bytes: 48,
            nvme_lobe_bytes: 64,
            vram_spine_file: "vram_spine/spine.safetensors".to_string(),
            vram_spine_blake3: spine_hash,
            ram_index_file: Some("ram_offload/ram_index.json".to_string()),
            ram_backing_file: Some("ram_offload/ram_tables.bin".to_string()),
            ram_backing_blake3: Some(ram_backing_hash),
            nvme_lobes: vec![LobeRef {
                name: "layer_000".to_string(),
                layer_index: Some(0),
                lobe_dir: "nvme_lobes/layer_000.lobe".to_string(),
                offsets_file: "nvme_lobes/layer_000.lobe/offsets.json".to_string(),
                backing_file: "nvme_lobes/layer_000.lobe/blocks.bin".to_string(),
                backing_blake3: nvme_backing_hash,
                payload_bytes: 64,
                block_count: 2,
            }],
        };
        fs::write(
            root.join("decentralize.toml"),
            toml::to_string_pretty(&manifest).unwrap(),
        )
        .unwrap();

        // Mount store with 4 cache slots.
        let mut store = TieredWeightStore::open(root, 4).unwrap();
        assert_eq!(store.spine_tensor_names().len(), 1);

        // 1. Deterministic Qwen4 n-gram lookup in Host RAM (zero VRAM!).
        let (row_idx, row_bytes) = store
            .lookup_ngram_engram_row("model.layers.0.per_layer_embed.ngram.weight", &[101, 202, 303])
            .unwrap();
        assert_eq!(row_bytes, &[row_idx as u8, row_idx as u8 + 10, row_idx as u8 + 20, row_idx as u8 + 30]);

        // 2. Fetch warm expert 0 (RAM) + cold experts 1 & 2 (NVMe, coalesced into 1 DMA burst!).
        let batch = store.fetch_experts_for_layer(0, &[0, 1, 2], true).unwrap();
        assert_eq!(batch.len(), 3);
        assert_eq!(batch[0].source_tier, MemoryTier::RamOffload);
        assert_eq!(batch[0].tensors[0].1, warm_exp0);
        assert_eq!(batch[1].source_tier, MemoryTier::NvmeLobe);
        assert_eq!(batch[1].tensors[0].1, cold1);
        assert_eq!(batch[2].source_tier, MemoryTier::NvmeLobe);
        assert_eq!(batch[2].tensors[0].1, cold2);

        let tel = store.telemetry();
        assert_eq!(tel.coalesced_dma_bursts, 1, "adjacent 4 KiB cold experts must coalesce into 1 burst");
        assert_eq!(tel.nvme_cache_misses, 2);

        // 3. Second fetch of cold experts 1 & 2 hits W-TinyLFU cache (zero additional NVMe I/O!).
        let _batch2 = store.fetch_experts_for_layer(0, &[1, 2], true).unwrap();
        let tel2 = store.telemetry();
        assert_eq!(tel2.nvme_cache_hits, 2);
        assert_eq!(tel2.coalesced_dma_bursts, 1);
    }

    #[test]
    fn tiered_store_rejects_path_traversal_and_hash_mismatch() {
        let dir = tempdir().unwrap();
        let root = dir.path();

        let base_manifest = |spine_file: &str, spine_hash: &str| DecentralizedManifest {
            schema: DECENTRALIZED_SCHEMA.to_string(),
            source_model: "test".to_string(),
            total_bytes: 0,
            vram_spine_bytes: 0,
            ram_offload_bytes: 0,
            nvme_lobe_bytes: 0,
            vram_spine_file: spine_file.to_string(),
            vram_spine_blake3: spine_hash.to_string(),
            ram_index_file: Some("ram_index.json".to_string()),
            ram_backing_file: Some("ram.bin".to_string()),
            ram_backing_blake3: Some(spine_hash.to_string()),
            nvme_lobes: Vec::new(),
        };

        // Traversal path must fail closed before reading any host file.
        fs::write(
            root.join("decentralize.toml"),
            toml::to_string_pretty(&base_manifest(
                "../escape.safetensors",
                &format!("blake3:{}", "0".repeat(64)),
            ))
            .unwrap(),
        )
        .unwrap();
        let err = match TieredWeightStore::open(root, 1) {
            Ok(_) => panic!("traversal manifest must be rejected"),
            Err(err) => format!("{err:#}"),
        };
        assert!(err.contains("escapes bundle root"), "unexpected error: {err}");

        // Valid path but mismatched manifest BLAKE3 digest must fail closed.
        let spine_path = root.join("spine.safetensors");
        safetensors::serialize_to_file(
            vec![(
                "w".to_string(),
                TensorView::new(Dtype::U8, vec![4], &[1u8, 2, 3, 4]).unwrap(),
            )],
            &None,
            &spine_path,
        )
        .unwrap();
        fs::write(
            root.join("decentralize.toml"),
            toml::to_string_pretty(&base_manifest(
                "spine.safetensors",
                &format!("blake3:{}", "0".repeat(64)),
            ))
            .unwrap(),
        )
        .unwrap();
        let err = match TieredWeightStore::open(root, 1) {
            Ok(_) => panic!("hash mismatch must be rejected"),
            Err(err) => format!("{err:#}"),
        };
        assert!(err.to_lowercase().contains("mismatch"), "unexpected error: {err}");
    }

    #[test]
    fn virtual_expert_router_selects_highest_alignment_cluster() {
        let router = VirtualExpertRouter::new(vec![
            (0, vec![1.0, 0.0, 0.0, 0.0]),
            (1, vec![0.0, 1.0, 0.0, 0.0]),
            (2, vec![0.0, 0.0, 1.0, 0.0]),
        ]);
        let top = router.route_top_k(&[0.1, 0.95, 0.3, 0.0], 2);
        assert_eq!(top.len(), 2);
        assert_eq!(top[0].0, 1);
        assert_eq!(top[1].0, 2);
    }

    #[test]
    fn fast_spine_speculator_skips_low_surprise_tokens_and_verifies_spikes() {
        let mut spec = FastSpineSpeculator::new(0.35, 8);
        let surprises = [0.05, 0.12, 0.08, 0.61, 0.10, 0.04, 0.72, 0.09];
        let to_verify = spec.select_tokens_for_verification(&surprises);
        assert_eq!(to_verify, vec![3, 6]);
        assert!((spec.fast_spine_ratio() - 0.75).abs() < 1e-6);
    }
}

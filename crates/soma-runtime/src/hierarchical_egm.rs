// SPDX-License-Identifier: Apache-2.0
//! Hierarchical Two-Level Semantic Paging + Cross-Organ Multi-Hop Message Passing.
//!
//! Scales beyond a single `16 KB` flat EGM (`4096 x f32`) to an entire OS kernel
//! or multi-repo workspace by splitting routing and payload storage into two tiers:
//! - Tier 2 pinned [`RootDirectoryEgm`]: a permanent `16 KB` (`4096 x f32`)
//!   directory mapping high-level domains/modules to content-addressed Leaf EGMs
//!   on disk/NVMe in `< 50 us`.
//! - Bounded LRU-cached [`LeafEgmEntry`] organs on disk with BLAKE3 integrity
//!   verification (failing closed on any payload or digest tampering) and
//!   cross-organ `linked_leaf_id` hopping via [`HierarchicalEgmPager::multi_hop_query`].

use crate::clamp::{EgmOrganDispatcher, DEFAULT_EGM_DIM};
use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};
use soma_core::blake3;
use soma_core::bundle::hash_string;
use std::collections::{HashMap, HashSet, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};

/// Fact tuple stored inside a Leaf EGM:
/// `(fact_key, key_vec, target_tokens, linked_leaf_id)`.
pub type LeafFact = (String, Vec<f32>, Vec<u32>, Option<String>);

/// Content-addressed Leaf EGM loaded into the bounded resident cache.
#[derive(Clone, Debug, PartialEq)]
pub struct LeafEgmEntry {
    pub leaf_id: String,
    pub domain: String,
    pub content_hash: String,
    pub path: PathBuf,
    pub domain_vec: Vec<f32>,
    pub facts: Vec<LeafFact>,
}

impl LeafEgmEntry {
    /// Materialize a `16 KB` (`4096 x f32`) [`EgmOrganDispatcher`] bound with all
    /// facts in this leaf.
    pub fn to_dispatcher(&self) -> EgmOrganDispatcher {
        let mut dispatcher = EgmOrganDispatcher::new(DEFAULT_EGM_DIM);
        for (key, key_vec, target_tokens, _) in &self.facts {
            dispatcher.bind_fact(key, key_vec, target_tokens.clone());
        }
        dispatcher
    }
}

/// Content-addressed descriptor stored in [`RootDirectoryEgm`] for an on-disk leaf.
#[derive(Clone, Debug, PartialEq)]
pub struct RootLeafDescriptor {
    pub leaf_id: String,
    pub domain: String,
    pub content_hash: String,
    pub path: PathBuf,
    pub unit_domain_vec: Vec<f32>,
}

/// Permanent `16 KB` (`4096 x f32`) Root Directory pinned in Tier 2 mapping
/// high-level domains/modules to content-addressed Leaf EGM descriptors on disk.
#[derive(Clone, Debug)]
pub struct RootDirectoryEgm {
    pub dim: usize,
    pub bundle: Vec<f32>,
    pub descriptors: Vec<RootLeafDescriptor>,
    index: HashMap<String, usize>,
}

impl Default for RootDirectoryEgm {
    fn default() -> Self {
        Self::new()
    }
}

impl RootDirectoryEgm {
    /// Allocate a zeroed `16 KB` (`4096 x f32`) pinned Root Directory EGM.
    pub fn new() -> Self {
        Self {
            dim: DEFAULT_EGM_DIM,
            bundle: vec![0.0_f32; DEFAULT_EGM_DIM],
            descriptors: Vec::new(),
            index: HashMap::new(),
        }
    }

    /// Number of registered Leaf EGM descriptors.
    pub fn len(&self) -> usize {
        self.descriptors.len()
    }

    /// Return `true` when no Leaf EGM descriptors are registered.
    pub fn is_empty(&self) -> bool {
        self.descriptors.is_empty()
    }

    /// Byte size of the pinned holographic root bundle (`16384` bytes = `16 KB`).
    pub fn bundle_bytes(&self) -> usize {
        self.bundle.len() * std::mem::size_of::<f32>()
    }

    /// Lookup a registered leaf descriptor by `leaf_id`.
    pub fn get(&self, leaf_id: &str) -> Option<&RootLeafDescriptor> {
        self.index.get(leaf_id).map(|&idx| &self.descriptors[idx])
    }

    /// Register or atomically update a Leaf EGM descriptor in the pinned `16 KB`
    /// Root Directory bundle.
    pub fn register_leaf(
        &mut self,
        leaf_id: impl Into<String>,
        domain: impl Into<String>,
        content_hash: impl Into<String>,
        path: impl Into<PathBuf>,
        domain_vec: &[f32],
    ) {
        let leaf_id = leaf_id.into();
        let domain = domain.into();
        let content_hash = content_hash.into();
        let path = path.into();
        let unit_domain_vec = project_unit_f32(domain_vec, self.dim);

        if let Some(&idx) = self.index.get(&leaf_id) {
            let old_vec = &self.descriptors[idx].unit_domain_vec;
            for ((slot, &old), &new) in self
                .bundle
                .iter_mut()
                .zip(old_vec.iter())
                .zip(unit_domain_vec.iter())
            {
                *slot = (*slot - old) + new;
            }
            self.descriptors[idx] = RootLeafDescriptor {
                leaf_id,
                domain,
                content_hash,
                path,
                unit_domain_vec,
            };
        } else {
            for (slot, &val) in self.bundle.iter_mut().zip(unit_domain_vec.iter()) {
                *slot += val;
            }
            let idx = self.descriptors.len();
            self.index.insert(leaf_id.clone(), idx);
            self.descriptors.push(RootLeafDescriptor {
                leaf_id,
                domain,
                content_hash,
                path,
                unit_domain_vec,
            });
        }
    }

    /// Dot-product projection of `query_vec` against the pinned `16 KB` root bundle.
    pub fn bundle_energy(&self, query_vec: &[f32]) -> f32 {
        if self.dim == 0 || query_vec.is_empty() || self.bundle.len() != self.dim {
            return 0.0;
        }
        let unit_q = project_unit_f32(query_vec, self.dim);
        dot_f32_unrolled(&unit_q, &self.bundle)
    }

    /// Rank Leaf EGM IDs by cosine similarity against `query_vec` in `< 50 us`.
    pub fn route_query(&self, query_vec: &[f32], top_k: usize) -> Vec<(&str, f32)> {
        if top_k == 0 || self.dim == 0 || query_vec.is_empty() || self.descriptors.is_empty() {
            return Vec::new();
        }
        let unit_q = project_unit_f32(query_vec, self.dim);
        let q_norm_sq = dot_f32_unrolled(&unit_q, &unit_q);
        if q_norm_sq <= 0.0 || !q_norm_sq.is_finite() {
            return Vec::new();
        }

        let mut scored: Vec<(&str, f32)> = Vec::with_capacity(self.descriptors.len());
        for desc in &self.descriptors {
            let sim = dot_f32_unrolled(&unit_q, &desc.unit_domain_vec);
            if sim.is_finite() {
                scored.push((desc.leaf_id.as_str(), sim));
            }
        }

        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(b.0)));
        scored.truncate(top_k);
        scored
    }
}

/// Result of a multi-hop semantic paging and cross-organ dispatch query.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MultiHopResult {
    pub hops: Vec<String>,
    pub settled_boosts: Vec<(u32, f32)>,
    pub boundary_clamps: Vec<u32>,
    pub leaf_cache_hits: u64,
    pub leaf_cache_misses: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct LeafPayload {
    leaf_id: String,
    domain: String,
    domain_vec: Vec<f32>,
    facts: Vec<LeafFact>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct LeafDiskEnvelope {
    content_hash: String,
    payload: LeafPayload,
}

#[derive(Clone, Debug)]
struct CachedLeaf {
    entry: LeafEgmEntry,
    dispatcher: EgmOrganDispatcher,
}

/// Two-level semantic pager combining a pinned `16 KB` [`RootDirectoryEgm`],
/// a bounded LRU leaf cache, and BLAKE3-verified on-disk Leaf EGMs.
#[derive(Debug)]
pub struct HierarchicalEgmPager {
    pub root: RootDirectoryEgm,
    max_resident_leaves: usize,
    leaves_dir: PathBuf,
    cache: HashMap<String, CachedLeaf>,
    lru_order: VecDeque<String>,
    total_cache_hits: u64,
    total_cache_misses: u64,
    total_evictions: u64,
}

impl HierarchicalEgmPager {
    /// Construct a [`HierarchicalEgmPager`] backed by `leaves_dir` with a
    /// bounded resident leaf capacity of `max_resident_leaves`.
    pub fn new(leaves_dir: impl Into<PathBuf>, max_resident_leaves: usize) -> Result<Self> {
        if max_resident_leaves == 0 {
            bail!("max_resident_leaves must be at least 1");
        }
        let leaves_dir = leaves_dir.into();
        fs::create_dir_all(&leaves_dir).with_context(|| {
            format!("failed to create leaves directory {}", leaves_dir.display())
        })?;
        Ok(Self {
            root: RootDirectoryEgm::new(),
            max_resident_leaves,
            leaves_dir,
            cache: HashMap::with_capacity(max_resident_leaves),
            lru_order: VecDeque::with_capacity(max_resident_leaves),
            total_cache_hits: 0,
            total_cache_misses: 0,
            total_evictions: 0,
        })
    }

    /// Maximum number of Leaf EGMs allowed in the resident LRU cache.
    pub fn max_resident_leaves(&self) -> usize {
        self.max_resident_leaves
    }

    /// Directory on disk/NVMe storing content-addressed Leaf EGM files.
    pub fn leaves_dir(&self) -> &Path {
        &self.leaves_dir
    }

    /// Cumulative leaf cache hit count.
    pub fn cache_hits(&self) -> u64 {
        self.total_cache_hits
    }

    /// Cumulative leaf cache miss count.
    pub fn cache_misses(&self) -> u64 {
        self.total_cache_misses
    }

    /// Cumulative LRU leaf eviction count.
    pub fn evictions(&self) -> u64 {
        self.total_evictions
    }

    /// Current number of resident Leaf EGMs in the LRU cache.
    pub fn resident_count(&self) -> usize {
        self.cache.len()
    }

    /// Return `true` if `leaf_id` is currently resident in the LRU cache.
    pub fn is_resident(&self, leaf_id: &str) -> bool {
        self.cache.contains_key(leaf_id)
    }

    /// Resident leaf IDs ordered from least-recently-used to most-recently-used.
    pub fn resident_leaf_ids(&self) -> Vec<&str> {
        self.lru_order.iter().map(String::as_str).collect()
    }

    /// Serialize a Leaf EGM to disk atomically with BLAKE3 integrity metadata
    /// and register it in the pinned [`RootDirectoryEgm`].
    pub fn write_leaf(
        &mut self,
        leaf_id: &str,
        domain: &str,
        domain_vec: Vec<f32>,
        facts: Vec<LeafFact>,
    ) -> Result<String> {
        validate_leaf_id(leaf_id)?;
        if domain.is_empty() {
            bail!("leaf domain must not be empty");
        }
        if domain_vec.is_empty() {
            bail!("leaf '{leaf_id}' domain_vec must not be empty");
        }

        let payload = LeafPayload {
            leaf_id: leaf_id.to_string(),
            domain: domain.to_string(),
            domain_vec: domain_vec.clone(),
            facts,
        };
        let payload_bytes =
            serde_json::to_vec(&payload).context("failed to serialize LeafPayload")?;
        let content_hash = hash_string(&blake3::hash(&payload_bytes));

        let envelope = LeafDiskEnvelope {
            content_hash: content_hash.clone(),
            payload,
        };
        let envelope_bytes =
            serde_json::to_vec(&envelope).context("failed to serialize LeafDiskEnvelope")?;

        let leaf_path = self.leaves_dir.join(format!("{leaf_id}.egm.json"));
        let tmp_path = self.leaves_dir.join(format!(".{leaf_id}.egm.json.tmp"));
        fs::write(&tmp_path, &envelope_bytes)
            .with_context(|| format!("failed to write staged leaf {}", tmp_path.display()))?;
        fs::rename(&tmp_path, &leaf_path)
            .with_context(|| format!("failed to commit leaf {}", leaf_path.display()))?;

        // Invalidate any stale resident copy so the next read verifies the new disk payload.
        if self.cache.remove(leaf_id).is_some() {
            self.lru_order.retain(|id| id != leaf_id);
        }

        self.root
            .register_leaf(leaf_id, domain, &content_hash, &leaf_path, &domain_vec);

        Ok(content_hash)
    }

    /// Load a Leaf EGM by ID: serves from the bounded LRU cache on hit, or
    /// reads from disk on miss, verifying BLAKE3 integrity before admission.
    pub fn load_leaf(&mut self, leaf_id: &str) -> Result<&LeafEgmEntry> {
        if self.cache.contains_key(leaf_id) {
            self.touch_lru(leaf_id);
            self.total_cache_hits += 1;
        } else {
            let desc = self
                .root
                .get(leaf_id)
                .cloned()
                .ok_or_else(|| anyhow!("leaf '{leaf_id}' is not registered in RootDirectoryEgm"))?;

            let bytes = fs::read(&desc.path)
                .with_context(|| format!("failed to read leaf {}", desc.path.display()))?;
            let envelope: LeafDiskEnvelope = serde_json::from_slice(&bytes)
                .with_context(|| format!("corrupt leaf envelope in {}", desc.path.display()))?;

            if envelope.payload.leaf_id != leaf_id {
                bail!(
                    "leaf ID mismatch in {}: expected '{leaf_id}', found '{}'",
                    desc.path.display(),
                    envelope.payload.leaf_id
                );
            }
            if envelope.payload.domain != desc.domain {
                bail!(
                    "leaf domain mismatch for '{leaf_id}': expected '{}', found '{}'",
                    desc.domain,
                    envelope.payload.domain
                );
            }

            let canonical_payload = serde_json::to_vec(&envelope.payload)
                .context("failed to canonicalize loaded LeafPayload")?;
            let actual_hash = hash_string(&blake3::hash(&canonical_payload));

            if actual_hash != envelope.content_hash {
                bail!(
                    "BLAKE3 tamper detected in {}: envelope hash {} != computed {}",
                    desc.path.display(),
                    envelope.content_hash,
                    actual_hash
                );
            }
            if actual_hash != desc.content_hash {
                bail!(
                    "BLAKE3 root mismatch for '{leaf_id}': pinned root hash {} != computed {}",
                    desc.content_hash,
                    actual_hash
                );
            }

            let entry = LeafEgmEntry {
                leaf_id: envelope.payload.leaf_id,
                domain: envelope.payload.domain,
                content_hash: actual_hash,
                path: desc.path,
                domain_vec: envelope.payload.domain_vec,
                facts: envelope.payload.facts,
            };
            let dispatcher = entry.to_dispatcher();

            self.total_cache_misses += 1;
            self.admit_lru(
                leaf_id.to_string(),
                CachedLeaf {
                    entry,
                    dispatcher,
                },
            );
        }

        self.cache
            .get(leaf_id)
            .map(|c| &c.entry)
            .ok_or_else(|| anyhow!("resident leaf '{leaf_id}' missing after admission"))
    }

    /// Perform two-level semantic routing via the pinned [`RootDirectoryEgm`]
    /// followed by bounded cross-organ multi-hop settling across linked leaves.
    pub fn multi_hop_query(
        &mut self,
        query_vec: &[f32],
        max_hops: usize,
        threshold: f32,
    ) -> Result<MultiHopResult> {
        let hits_before = self.total_cache_hits;
        let misses_before = self.total_cache_misses;

        if max_hops == 0 || query_vec.is_empty() || self.root.is_empty() {
            return Ok(MultiHopResult::default());
        }

        let Some((first_id, _)) = self.root.route_query(query_vec, 1).into_iter().next() else {
            return Ok(MultiHopResult::default());
        };
        let mut next_leaf_id = Some(first_id.to_string());
        let mut incoming_signal: Option<f32> = None;

        let mut hops = Vec::new();
        let mut visited = HashSet::new();
        let mut settled_boosts: Vec<(u32, f32)> = Vec::new();
        let mut boundary_clamps: Vec<u32> = Vec::new();

        while let Some(leaf_id) = next_leaf_id.take() {
            if hops.len() >= max_hops || !visited.insert(leaf_id.clone()) {
                break;
            }

            let _ = self.load_leaf(&leaf_id)?;
            let cached = self
                .cache
                .get(&leaf_id)
                .ok_or_else(|| anyhow!("leaf '{leaf_id}' missing from resident cache"))?;

            hops.push(leaf_id);

            let (hop_boosts, clamped_tokens, winning_link) = match incoming_signal {
                None => settle_primary_leaf(&cached.entry, &cached.dispatcher, query_vec, threshold),
                Some(prev_sim) => settle_linked_leaf(
                    &cached.entry,
                    &cached.dispatcher,
                    query_vec,
                    threshold,
                    prev_sim,
                ),
            };

            for (tok, bonus) in hop_boosts {
                accumulate_boost(&mut settled_boosts, tok, bonus);
            }
            boundary_clamps.extend(clamped_tokens);

            if let Some((linked_id, win_sim)) = winning_link {
                next_leaf_id = Some(linked_id);
                incoming_signal = Some(win_sim);
            }
        }

        settled_boosts.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        boundary_clamps.sort_unstable();
        boundary_clamps.dedup();

        Ok(MultiHopResult {
            hops,
            settled_boosts,
            boundary_clamps,
            leaf_cache_hits: self.total_cache_hits - hits_before,
            leaf_cache_misses: self.total_cache_misses - misses_before,
        })
    }

    fn touch_lru(&mut self, leaf_id: &str) {
        if let Some(pos) = self.lru_order.iter().position(|id| id == leaf_id) {
            if let Some(id) = self.lru_order.remove(pos) {
                self.lru_order.push_back(id);
            }
        }
    }

    fn admit_lru(&mut self, leaf_id: String, cached: CachedLeaf) {
        if self.cache.contains_key(&leaf_id) {
            self.cache.insert(leaf_id.clone(), cached);
            self.touch_lru(&leaf_id);
            return;
        }
        while self.cache.len() >= self.max_resident_leaves {
            if let Some(evicted_id) = self.lru_order.pop_front() {
                self.cache.remove(&evicted_id);
                self.total_evictions += 1;
            } else {
                break;
            }
        }
        self.cache.insert(leaf_id.clone(), cached);
        self.lru_order.push_back(leaf_id);
    }
}

fn settle_primary_leaf(
    entry: &LeafEgmEntry,
    dispatcher: &EgmOrganDispatcher,
    query_vec: &[f32],
    threshold: f32,
) -> (Vec<(u32, f32)>, Vec<u32>, Option<(String, f32)>) {
    let boosts = dispatcher.query_boosts(query_vec, threshold, 1.0);
    let winning = best_matching_fact(&entry.facts, query_vec, threshold, dispatcher.dim);
    let winning_link = winning.and_then(|(idx, sim)| {
        entry.facts[idx]
            .3
            .as_ref()
            .map(|linked| (linked.clone(), sim))
    });
    (boosts, Vec::new(), winning_link)
}

fn settle_linked_leaf(
    entry: &LeafEgmEntry,
    dispatcher: &EgmOrganDispatcher,
    query_vec: &[f32],
    threshold: f32,
    prev_sim: f32,
) -> (Vec<(u32, f32)>, Vec<u32>, Option<(String, f32)>) {
    // 1. Direct match against query_vec in the hopped leaf.
    let direct_boosts = dispatcher.query_boosts(query_vec, threshold, 1.0);
    if !direct_boosts.is_empty() {
        let clamped: Vec<u32> = direct_boosts.iter().map(|&(tok, _)| tok).collect();
        let winning_link = best_matching_fact(&entry.facts, query_vec, threshold, dispatcher.dim)
            .and_then(|(idx, sim)| {
                entry.facts[idx]
                    .3
                    .as_ref()
                    .map(|linked| (linked.clone(), sim))
            });
        return (direct_boosts, clamped, winning_link);
    }

    // 2. Boundary activation using the target organ's domain_vec scaled by incoming signal.
    let domain_boosts = dispatcher.query_boosts(&entry.domain_vec, threshold, prev_sim);
    if !domain_boosts.is_empty() {
        let clamped: Vec<u32> = domain_boosts.iter().map(|&(tok, _)| tok).collect();
        let winning_link =
            best_matching_fact(&entry.facts, &entry.domain_vec, threshold, dispatcher.dim).and_then(
                |(idx, sim)| {
                    entry.facts[idx]
                        .3
                        .as_ref()
                        .map(|linked| (linked.clone(), sim * prev_sim))
                },
            );
        return (domain_boosts, clamped, winning_link);
    }

    // 3. Fallback boundary clamp/boost when the linked leaf lives in an orthogonal subspace.
    let mut fallback_boosts = Vec::new();
    let mut clamped = Vec::new();
    let mut first_link = None;
    for (_, _, target_tokens, linked) in &entry.facts {
        for &tok in target_tokens {
            accumulate_boost(&mut fallback_boosts, tok, prev_sim);
            clamped.push(tok);
        }
        if first_link.is_none() {
            if let Some(id) = linked {
                first_link = Some((id.clone(), prev_sim));
            }
        }
    }
    (fallback_boosts, clamped, first_link)
}

fn best_matching_fact(
    facts: &[LeafFact],
    query_vec: &[f32],
    threshold: f32,
    dim: usize,
) -> Option<(usize, f32)> {
    if facts.is_empty() || query_vec.is_empty() || dim == 0 {
        return None;
    }
    let unit_q = project_unit_f32(query_vec, dim);
    let q_norm_sq = dot_f32_unrolled(&unit_q, &unit_q);
    if q_norm_sq <= 0.0 || !q_norm_sq.is_finite() {
        return None;
    }

    let mut best: Option<(usize, f32)> = None;
    for (idx, (_key, fact_vec, _tokens, _linked)) in facts.iter().enumerate() {
        let unit_f = project_unit_f32(fact_vec, dim);
        let sim = dot_f32_unrolled(&unit_q, &unit_f);
        if sim >= threshold && sim.is_finite() {
            match best {
                Some((_, best_sim)) if sim <= best_sim => {}
                _ => best = Some((idx, sim)),
            }
        }
    }
    best
}

fn accumulate_boost(boosts: &mut Vec<(u32, f32)>, token_id: u32, delta: f32) {
    if let Some(existing) = boosts.iter_mut().find(|(id, _)| *id == token_id) {
        existing.1 += delta;
    } else {
        boosts.push((token_id, delta));
    }
}

fn validate_leaf_id(leaf_id: &str) -> Result<()> {
    if leaf_id.is_empty() {
        bail!("leaf_id must not be empty");
    }
    if leaf_id.contains('/')
        || leaf_id.contains('\\')
        || leaf_id.contains("..")
        || leaf_id.contains('\0')
    {
        bail!("invalid leaf_id '{leaf_id}': path separators and '..' are disallowed");
    }
    Ok(())
}

fn project_unit_f32(src: &[f32], dim: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; dim];
    if dim == 0 || src.is_empty() {
        return out;
    }
    let copy_len = src.len().min(dim);
    out[..copy_len].copy_from_slice(&src[..copy_len]);
    if src.len() > dim {
        for (i, &val) in src[dim..].iter().enumerate() {
            out[i % dim] += val;
        }
    }
    let norm_sq = dot_f32_unrolled(&out, &out) as f64;
    let norm = norm_sq.sqrt();
    if norm > 0.0 && norm.is_finite() {
        let inv = (1.0 / norm) as f32;
        for v in &mut out {
            *v *= inv;
        }
    }
    out
}

#[inline]
fn dot_f32_unrolled(a: &[f32], b: &[f32]) -> f32 {
    let len = a.len().min(b.len());
    let a = &a[..len];
    let b = &b[..len];

    let mut acc0 = 0.0_f32;
    let mut acc1 = 0.0_f32;
    let mut acc2 = 0.0_f32;
    let mut acc3 = 0.0_f32;
    let mut acc4 = 0.0_f32;
    let mut acc5 = 0.0_f32;
    let mut acc6 = 0.0_f32;
    let mut acc7 = 0.0_f32;

    let mut chunks_a = a.chunks_exact(8);
    let mut chunks_b = b.chunks_exact(8);
    for (ca, cb) in chunks_a.by_ref().zip(chunks_b.by_ref()) {
        acc0 += ca[0] * cb[0];
        acc1 += ca[1] * cb[1];
        acc2 += ca[2] * cb[2];
        acc3 += ca[3] * cb[3];
        acc4 += ca[4] * cb[4];
        acc5 += ca[5] * cb[5];
        acc6 += ca[6] * cb[6];
        acc7 += ca[7] * cb[7];
    }

    let mut rem_sum = 0.0_f32;
    for (&x, &y) in chunks_a.remainder().iter().zip(chunks_b.remainder().iter()) {
        rem_sum += x * y;
    }

    ((acc0 + acc1) + (acc2 + acc3)) + ((acc4 + acc5) + (acc6 + acc7)) + rem_sum
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;
    use tempfile::tempdir;

    fn basis_vec(slot: usize, scale: f32) -> Vec<f32> {
        let mut v = vec![0.0_f32; DEFAULT_EGM_DIM];
        v[slot % DEFAULT_EGM_DIM] = scale;
        v
    }

    #[test]
    fn two_level_semantic_paging_lru_eviction_and_blake3_tamper_rejection() {
        let dir = tempdir().expect("create tempdir");
        let mut pager = HierarchicalEgmPager::new(dir.path(), 2).expect("create pager");

        let domains = [
            ("mmio_regs", "hardware_mmio", 0usize, 10u32),
            ("virtio_driver", "device_driver", 64, 20),
            ("elf_loader", "binary_loader", 128, 30),
            ("page_table", "virtual_memory", 192, 40),
            ("net_stack", "tcp_ip", 256, 50),
            ("syscall_abi", "kernel_abi", 320, 60),
        ];

        let mut expected_hashes = HashMap::new();
        for &(leaf_id, domain, slot, tok) in &domains {
            let dv = basis_vec(slot, 1.0);
            let fv = basis_vec(slot + 1, 1.0);
            let hash = pager
                .write_leaf(
                    leaf_id,
                    domain,
                    dv,
                    vec![(format!("{leaf_id}_fact"), fv, vec![tok], None)],
                )
                .expect("write leaf");
            assert!(hash.starts_with("blake3:"));
            expected_hashes.insert(leaf_id.to_string(), hash);
        }

        assert_eq!(pager.root.len(), 6);
        assert_eq!(pager.root.bundle_bytes(), 16 * 1024);
        assert_eq!(pager.resident_count(), 0);

        // Tier 2 RootDirectoryEgm routing must rank accurately and run sub-50us in release.
        let query = basis_vec(128, 1.0);
        assert!(pager.root.bundle_energy(&query) > 0.5);
        let t0 = Instant::now();
        let ranked = pager.root.route_query(&query, 3);
        let elapsed = t0.elapsed();
        assert_eq!(ranked[0].0, "elf_loader");
        assert!((ranked[0].1 - 1.0).abs() < 1e-5);
        assert!(
            elapsed.as_micros() < 500,
            "route_query took {:?} (expected < 50 us in release; fast in debug)",
            elapsed
        );

        // Page in leaf 1 and leaf 2 -> 2 misses, both resident.
        assert_eq!(pager.load_leaf("mmio_regs").unwrap().domain, "hardware_mmio");
        assert_eq!(
            pager.load_leaf("virtio_driver").unwrap().domain,
            "device_driver"
        );
        assert_eq!(pager.cache_misses(), 2);
        assert_eq!(pager.cache_hits(), 0);
        assert_eq!(pager.resident_count(), 2);

        // Touch leaf 1 -> hit, making "virtio_driver" the LRU victim.
        assert_eq!(
            pager.load_leaf("mmio_regs").unwrap().content_hash,
            expected_hashes["mmio_regs"]
        );
        assert_eq!(pager.cache_hits(), 1);
        assert_eq!(pager.resident_leaf_ids(), vec!["virtio_driver", "mmio_regs"]);

        // Loading leaf 3 evicts "virtio_driver" (bounded capacity = 2).
        assert_eq!(
            pager.load_leaf("elf_loader").unwrap().domain,
            "binary_loader"
        );
        assert_eq!(pager.cache_misses(), 3);
        assert_eq!(pager.evictions(), 1);
        assert_eq!(pager.resident_count(), 2);
        assert!(!pager.is_resident("virtio_driver"));
        assert!(pager.is_resident("mmio_regs"));
        assert!(pager.is_resident("elf_loader"));

        // Page through the remaining 3 leaves; resident count stays bounded at 2.
        for leaf_id in ["page_table", "net_stack", "syscall_abi"] {
            let entry = pager.load_leaf(leaf_id).expect("load remaining leaf");
            assert_eq!(entry.leaf_id, leaf_id);
            assert_eq!(pager.resident_count(), 2);
        }
        assert_eq!(pager.cache_misses(), 6);
        assert_eq!(pager.evictions(), 4);

        // Case 1: Tamper with payload bytes on an evicted leaf ("mmio_regs") -> fail closed.
        assert!(!pager.is_resident("mmio_regs"));
        let mmio_path = dir.path().join("mmio_regs.egm.json");
        let original_json = fs::read_to_string(&mmio_path).unwrap();
        let tampered_payload = original_json.replace("hardware_mmio", "tampered_mmio");
        assert_ne!(original_json, tampered_payload);
        fs::write(&mmio_path, tampered_payload).unwrap();
        let err = pager
            .load_leaf("mmio_regs")
            .expect_err("tampered payload must fail BLAKE3 verification");
        let msg = format!("{err:#}");
        assert!(
            msg.contains("domain mismatch") || msg.contains("BLAKE3"),
            "unexpected tamper error: {msg}"
        );

        // Case 2: Tamper with an evicted leaf ("elf_loader") by modifying a fact AND
        // forging the envelope's self-reported content_hash -> fail closed against pinned root!
        let elf_path = dir.path().join("elf_loader.egm.json");
        let elf_bytes = fs::read(&elf_path).unwrap();
        let mut elf_env: LeafDiskEnvelope = serde_json::from_slice(&elf_bytes).unwrap();
        elf_env.payload.facts[0].2.push(9999);
        let forged_payload_bytes = serde_json::to_vec(&elf_env.payload).unwrap();
        elf_env.content_hash = hash_string(&blake3::hash(&forged_payload_bytes));
        fs::write(&elf_path, serde_json::to_vec(&elf_env).unwrap()).unwrap();
        let err2 = pager
            .load_leaf("elf_loader")
            .expect_err("forged envelope hash must fail against pinned root hash");
        assert!(
            format!("{err2:#}").contains("BLAKE3 root mismatch"),
            "unexpected root mismatch error: {err2:#}"
        );

        // Case 3: Corrupt non-JSON bytes on an evicted leaf ("virtio_driver") -> fail closed.
        let virtio_path = dir.path().join("virtio_driver.egm.json");
        fs::write(&virtio_path, b"\x00\xffcorrupt_egm_bytes").unwrap();
        assert!(pager.load_leaf("virtio_driver").is_err());
    }

    #[test]
    fn two_hop_cross_organ_message_passing() {
        let dir = tempdir().expect("create tempdir");
        let mut pager = HierarchicalEgmPager::new(dir.path(), 4).expect("create pager");

        // Leaf A: struct_layout (with a fact linked to Leaf B: device_driver).
        let mut leaf_a_domain = basis_vec(10, 1.0);
        leaf_a_domain[11] = 0.25;

        let mut struct_layout_fact_vec = basis_vec(10, 1.0);
        struct_layout_fact_vec[11] = 0.25;

        let unrelated_a_vec = basis_vec(500, 1.0);

        pager
            .write_leaf(
                "struct_layout",
                "kernel_abi",
                leaf_a_domain,
                vec![
                    (
                        "virtio_ring_desc_layout".to_string(),
                        struct_layout_fact_vec.clone(),
                        vec![101, 102],
                        Some("device_driver".to_string()),
                    ),
                    (
                        "elf_phdr_layout".to_string(),
                        unrelated_a_vec,
                        vec![199],
                        None,
                    ),
                ],
            )
            .expect("write Leaf A");

        // Leaf B: device_driver (orthogonal to Leaf A's query, activated via boundary hop).
        let leaf_b_domain = basis_vec(200, 1.0);
        let leaf_b_boundary_fact = basis_vec(200, 1.0);
        let leaf_b_unused_fact = basis_vec(700, 1.0);

        pager
            .write_leaf(
                "device_driver",
                "virtio_blk",
                leaf_b_domain,
                vec![
                    (
                        "virtio_mmio_barrier".to_string(),
                        leaf_b_boundary_fact,
                        vec![201, 202],
                        None,
                    ),
                    (
                        "pci_msi_unused".to_string(),
                        leaf_b_unused_fact,
                        vec![299],
                        None,
                    ),
                ],
            )
            .expect("write Leaf B");

        // Unrelated Leaf C to ensure root routing selects Leaf A.
        pager
            .write_leaf(
                "net_stack",
                "tcp_ip",
                basis_vec(900, 1.0),
                vec![("tcp_syn".to_string(), basis_vec(900, 1.0), vec![901], None)],
            )
            .expect("write Leaf C");

        // Cold query for struct_layout automatically pages in Leaf A, settles it,
        // follows linked_leaf_id -> Leaf B, and clamps/boosts Leaf B's boundary variables.
        let result = pager
            .multi_hop_query(&struct_layout_fact_vec, 4, 0.85)
            .expect("multi_hop_query cold");

        assert_eq!(result.hops, vec!["struct_layout", "device_driver"]);
        assert_eq!(result.leaf_cache_misses, 2);
        assert_eq!(result.leaf_cache_hits, 0);
        assert_eq!(result.boundary_clamps, vec![201, 202]);

        let boost_tokens: Vec<u32> = result.settled_boosts.iter().map(|&(t, _)| t).collect();
        for expected_tok in [101u32, 102, 201, 202] {
            assert!(
                boost_tokens.contains(&expected_tok),
                "missing expected settled boost token {expected_tok} in {:?}",
                result.settled_boosts
            );
        }
        assert!(!boost_tokens.contains(&199));
        assert!(!boost_tokens.contains(&299));
        assert!(!boost_tokens.contains(&901));

        // Second dispatch hits both resident leaves with zero disk misses.
        let warm = pager
            .multi_hop_query(&struct_layout_fact_vec, 4, 0.85)
            .expect("multi_hop_query warm");
        assert_eq!(warm.hops, vec!["struct_layout", "device_driver"]);
        assert_eq!(warm.leaf_cache_hits, 2);
        assert_eq!(warm.leaf_cache_misses, 0);
        assert_eq!(warm.boundary_clamps, vec![201, 202]);
    }

    #[test]
    fn multi_hop_bounds_cycles_and_max_hops() {
        let dir = tempdir().expect("create tempdir");
        let mut pager = HierarchicalEgmPager::new(dir.path(), 4).expect("create pager");

        let vec_a = basis_vec(5, 1.0);
        let vec_b = basis_vec(6, 1.0);

        pager
            .write_leaf(
                "leaf_a",
                "dom_a",
                vec_a.clone(),
                vec![("fact_a".into(), vec_a.clone(), vec![1], Some("leaf_b".into()))],
            )
            .unwrap();
        pager
            .write_leaf(
                "leaf_b",
                "dom_b",
                vec_b.clone(),
                vec![("fact_b".into(), vec_b, vec![2], Some("leaf_a".into()))],
            )
            .unwrap();

        let res = pager.multi_hop_query(&vec_a, 8, 0.8).unwrap();
        assert_eq!(res.hops, vec!["leaf_a", "leaf_b"]);
        assert_eq!(res.boundary_clamps, vec![2]);

        let limited = pager.multi_hop_query(&vec_a, 1, 0.8).unwrap();
        assert_eq!(limited.hops, vec!["leaf_a"]);
        assert!(limited.boundary_clamps.is_empty());
    }
}

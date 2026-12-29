// SPDX-License-Identifier: Apache-2.0
//! Swarm-in-One-Spine Batcher & Attention-Over-Organs Router.
//!
//! Enables multiple virtual agents (Planner, Coder, Fuzzer, Verifier) to execute
//! concurrently through a single pinned [`SpineBackend`] and a shared read-only
//! base KV prefix while maintaining:
//! - Live per-token-block softmax blending across near-orthogonal `.craft` organs
//!   ([`OrganRouter`], [`BlendedOrganSelection`]).
//! - Hardware-agnostic CPU reference execution with an LRU organ arena
//!   ([`ReferenceSpineBackend`]).
//! - Isolated per-agent Tier 3 [`HomeostaticTrustRegion`] fast-weight slots that
//!   merge into [`SharedTier3`] strictly on verifier pass ([`SwarmBatcher`]).

use std::collections::{HashMap, VecDeque};

use anyhow::{bail, Context, Result};
use soma_core::backend::{BackendError, CraftHandle, DeviceProfile, SpineBackend};
use soma_core::blake3;
use soma_core::bundle::hash_bytes;

use crate::homeostasis::{HomeostaticStepReport, HomeostaticTrustRegion, TrustRegionConfig};

/// Maximum absolute cosine similarity allowed between near-orthogonal organ triggers.
pub const DEFAULT_ORTHOGONALITY_COS_LIMIT: f32 = 0.15;
/// Default number of transformer layers simulated by [`ReferenceSpineBackend`].
pub const DEFAULT_SPINE_LAYERS: usize = 32;
/// Default residual hidden dimension simulated by [`ReferenceSpineBackend`].
pub const DEFAULT_HIDDEN_DIM: usize = 64;
/// Default vocabulary size simulated by [`ReferenceSpineBackend`].
pub const DEFAULT_VOCAB_SIZE: usize = 128;

/// Compute cosine similarity between two subspace trigger vectors.
///
/// Returns `0.0` if slices are empty, differ in length, or contain zero/non-finite norms.
#[inline]
pub fn subspace_orthogonality_cosine(a: &[f32], b: &[f32]) -> f32 {
    if a.is_empty() || a.len() != b.len() {
        return 0.0;
    }

    let mut dot = 0.0_f32;
    let mut norm_a_sq = 0.0_f32;
    let mut norm_b_sq = 0.0_f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += x * y;
        norm_a_sq += x * x;
        norm_b_sq += y * y;
    }

    let denom = norm_a_sq.sqrt() * norm_b_sq.sqrt();
    if !denom.is_finite() || denom <= 1.0e-12 {
        return 0.0;
    }
    let cos = dot / denom;
    if cos.is_finite() {
        cos.clamp(-1.0, 1.0)
    } else {
        0.0
    }
}

/// Return `true` when `|cos(a, b)| < 0.15`, guarding against destructive weight interference.
#[inline]
pub fn is_near_orthogonal(a: &[f32], b: &[f32]) -> bool {
    subspace_orthogonality_cosine(a, b).abs() < DEFAULT_ORTHOGONALITY_COS_LIMIT
}

/// Resident Tier-2 `.craft` organ metadata registered with [`OrganRouter`].
#[derive(Debug, Clone, PartialEq)]
pub struct ResidentOrgan {
    pub craft_hash: String,
    pub handle: CraftHandle,
    pub trigger_vec: Vec<f32>,
    /// Pairwise orthogonality margin in `[0.0, 1.0]` (`1.0 - max_abs_cos`).
    pub orthogonality_score: f32,
}

/// Result of [`OrganRouter::select_blended`] with normalized blend weights and
/// pairwise subspace orthogonality diagnostics.
#[derive(Debug, Clone, PartialEq)]
pub struct BlendedOrganSelection {
    pub selections: Vec<(CraftHandle, f32)>,
    pub max_pairwise_abs_cosine: f32,
    pub near_orthogonal: bool,
}

/// Sub-50-microsecond Attention-Over-Organs router for live `.craft` composition.
#[derive(Debug, Clone, Default)]
pub struct OrganRouter {
    organs: Vec<ResidentOrgan>,
}

impl OrganRouter {
    /// Construct an empty [`OrganRouter`].
    pub fn new() -> Self {
        Self { organs: Vec::new() }
    }

    /// Construct an [`OrganRouter`] from pre-built [`ResidentOrgan`] entries.
    pub fn with_organs(organs: Vec<ResidentOrgan>) -> Self {
        Self { organs }
    }

    /// Return all resident organs tracked by this router.
    pub fn organs(&self) -> &[ResidentOrgan] {
        &self.organs
    }

    /// Number of resident organs tracked by this router.
    pub fn len(&self) -> usize {
        self.organs.len()
    }

    /// Return `true` when no organs are registered.
    pub fn is_empty(&self) -> bool {
        self.organs.is_empty()
    }

    /// Register a resident organ, computing its orthogonality margin against existing organs.
    ///
    /// Returns the computed `orthogonality_score = 1.0 - max |cos(trigger, existing)|`.
    pub fn register_organ(
        &mut self,
        craft_hash: impl Into<String>,
        handle: CraftHandle,
        trigger_vec: Vec<f32>,
    ) -> f32 {
        let mut max_abs_cos = 0.0_f32;
        for existing in &self.organs {
            let abs_cos = subspace_orthogonality_cosine(&trigger_vec, &existing.trigger_vec).abs();
            if abs_cos > max_abs_cos {
                max_abs_cos = abs_cos;
            }
        }
        let orthogonality_score = (1.0 - max_abs_cos).clamp(0.0, 1.0);
        self.organs.push(ResidentOrgan {
            craft_hash: craft_hash.into(),
            handle,
            trigger_vec,
            orthogonality_score,
        });
        orthogonality_score
    }

    /// Push a pre-constructed [`ResidentOrgan`] entry directly.
    pub fn push_resident(&mut self, organ: ResidentOrgan) {
        self.organs.push(organ);
    }

    /// Project `h_mid` against all resident `trigger_vec` keys and return the top-`k`
    /// `(CraftHandle, weight)` pairs normalized via temperature-scaled softmax.
    ///
    /// Runs in bounded `O(N * D + K log K)` time with a single small score buffer.
    pub fn select_top_k_blended(
        &self,
        h_mid: &[f32],
        top_k: usize,
        temperature: f32,
    ) -> Vec<(CraftHandle, f32)> {
        if self.organs.is_empty() || top_k == 0 || h_mid.is_empty() {
            return Vec::new();
        }

        let temp = if temperature.is_finite() && temperature > 1.0e-6 {
            temperature
        } else {
            1.0
        };

        let mut h_norm_sq = 0.0_f32;
        for &x in h_mid {
            h_norm_sq += x * x;
        }
        let h_norm = h_norm_sq.sqrt();
        if !h_norm.is_finite() || h_norm <= 1.0e-12 {
            return Vec::new();
        }

        let mut scored: Vec<(usize, f32)> = Vec::with_capacity(self.organs.len());
        for (idx, organ) in self.organs.iter().enumerate() {
            if organ.trigger_vec.len() != h_mid.len() {
                continue;
            }
            let mut dot = 0.0_f32;
            let mut t_norm_sq = 0.0_f32;
            for (&h, &t) in h_mid.iter().zip(organ.trigger_vec.iter()) {
                dot += h * t;
                t_norm_sq += t * t;
            }
            let denom = h_norm * t_norm_sq.sqrt();
            let score = if denom.is_finite() && denom > 1.0e-12 {
                (dot / denom).clamp(-1.0, 1.0)
            } else {
                0.0
            };
            scored.push((idx, score));
        }

        if scored.is_empty() {
            return Vec::new();
        }

        let k = top_k.min(scored.len());
        if k < scored.len() {
            scored.select_nth_unstable_by(k - 1, |a, b| {
                b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
            });
            scored.truncate(k);
        }
        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let max_score = scored[0].1;
        let mut weights = Vec::with_capacity(k);
        let mut sum_exp = 0.0_f32;
        for &(idx, score) in &scored {
            let e = ((score - max_score) / temp).exp();
            sum_exp += e;
            weights.push((idx, e));
        }

        if !sum_exp.is_finite() || sum_exp <= 0.0 {
            let uniform = 1.0 / (k as f32);
            return scored
                .into_iter()
                .map(|(idx, _)| (self.organs[idx].handle, uniform))
                .collect();
        }

        weights
            .into_iter()
            .map(|(idx, e)| (self.organs[idx].handle, e / sum_exp))
            .collect()
    }

    /// Select top-`k` blended organs and evaluate pairwise trigger orthogonality
    /// across the selected subset.
    pub fn select_blended(
        &self,
        h_mid: &[f32],
        top_k: usize,
        temperature: f32,
    ) -> BlendedOrganSelection {
        let selections = self.select_top_k_blended(h_mid, top_k, temperature);
        let mut selected_indices = Vec::with_capacity(selections.len());
        for &(handle, _) in &selections {
            if let Some(pos) = self.organs.iter().position(|o| o.handle == handle) {
                selected_indices.push(pos);
            }
        }

        let mut max_pairwise_abs_cosine = 0.0_f32;
        for i in 0..selected_indices.len() {
            for j in (i + 1)..selected_indices.len() {
                let a = &self.organs[selected_indices[i]].trigger_vec;
                let b = &self.organs[selected_indices[j]].trigger_vec;
                let abs_cos = subspace_orthogonality_cosine(a, b).abs();
                if abs_cos > max_pairwise_abs_cosine {
                    max_pairwise_abs_cosine = abs_cos;
                }
            }
        }

        BlendedOrganSelection {
            selections,
            max_pairwise_abs_cosine,
            near_orthogonal: max_pairwise_abs_cosine < DEFAULT_ORTHOGONALITY_COS_LIMIT,
        }
    }
}

#[derive(Debug, Clone)]
struct ResidentCraftSlot {
    handle: CraftHandle,
    payload_hash: [u8; 32],
    delta_bias: Vec<f32>,
    byte_len: usize,
}

/// Deterministic pure-Rust reference CPU [`SpineBackend`] with a bounded LRU
/// organ arena (`max_slots`), deterministic residual projections, craft deltas,
/// and bitset + EGM logit clamping.
#[derive(Debug, Clone)]
pub struct ReferenceSpineBackend {
    profile: DeviceProfile,
    num_layers: usize,
    hidden_dim: usize,
    vocab_size: usize,
    max_slots: usize,
    arena_capacity_bytes: usize,
    used_bytes: usize,
    next_slot_id: u32,
    evictions: u64,
    forward_calls: u64,
    slots: HashMap<u32, ResidentCraftSlot>,
    hash_to_slot: HashMap<[u8; 32], u32>,
    lru_order: VecDeque<u32>,
}

impl ReferenceSpineBackend {
    /// Construct a [`ReferenceSpineBackend`] with explicit dimensions and LRU slot budget.
    pub fn new(
        profile: DeviceProfile,
        hidden_dim: usize,
        vocab_size: usize,
        num_layers: usize,
        max_slots: usize,
    ) -> Self {
        let arena_capacity_bytes = profile.organ_arena_mb.saturating_mul(1024 * 1024);
        Self {
            profile,
            num_layers: num_layers.max(1),
            hidden_dim: hidden_dim.max(1),
            vocab_size: vocab_size.max(1),
            max_slots,
            arena_capacity_bytes,
            used_bytes: 0,
            next_slot_id: 0,
            evictions: 0,
            forward_calls: 0,
            slots: HashMap::new(),
            hash_to_slot: HashMap::new(),
            lru_order: VecDeque::new(),
        }
    }

    /// Construct a [`ReferenceSpineBackend`] sized directly from `profile`.
    pub fn with_profile(profile: DeviceProfile) -> Self {
        let slots = profile.organ_arena_slots.max(1);
        Self::new(
            profile,
            DEFAULT_HIDDEN_DIM,
            DEFAULT_VOCAB_SIZE,
            DEFAULT_SPINE_LAYERS,
            slots,
        )
    }

    pub fn hidden_dim(&self) -> usize {
        self.hidden_dim
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    pub fn num_layers(&self) -> usize {
        self.num_layers
    }

    pub fn max_slots(&self) -> usize {
        self.max_slots
    }

    pub fn resident_count(&self) -> usize {
        self.slots.len()
    }

    pub fn used_bytes(&self) -> usize {
        self.used_bytes
    }

    pub fn eviction_count(&self) -> u64 {
        self.evictions
    }

    pub fn forward_call_count(&self) -> u64 {
        self.forward_calls
    }

    /// Return `true` if `handle` is currently resident in the LRU organ arena.
    pub fn is_resident(&self, handle: CraftHandle) -> bool {
        self.slots
            .get(&handle.slot_id)
            .is_some_and(|slot| slot.handle == handle)
    }

    /// Snapshot the current LRU-to-MRU slot ID order (front is least recently used).
    pub fn lru_order_slots(&self) -> Vec<u32> {
        self.lru_order.iter().copied().collect()
    }

    fn touch_lru(&mut self, slot_id: u32) {
        if let Some(pos) = self.lru_order.iter().position(|&id| id == slot_id) {
            self.lru_order.remove(pos);
        }
        self.lru_order.push_back(slot_id);
    }

    fn evict_lru_one(&mut self) -> bool {
        let Some(victim_id) = self.lru_order.pop_front() else {
            return false;
        };
        if let Some(slot) = self.slots.remove(&victim_id) {
            self.hash_to_slot.remove(&slot.payload_hash);
            self.used_bytes = self.used_bytes.saturating_sub(slot.byte_len);
            self.evictions += 1;
            true
        } else {
            false
        }
    }
}

impl SpineBackend for ReferenceSpineBackend {
    type Tensor = Vec<f32>;

    fn profile(&self) -> &DeviceProfile {
        &self.profile
    }

    fn forward_with_tap(
        &mut self,
        tokens: &[u32],
        tap_layer: usize,
        active_crafts: &[CraftHandle],
        fast_weight_delta: Option<&Self::Tensor>,
    ) -> std::result::Result<(Self::Tensor, Self::Tensor), BackendError> {
        if tap_layer >= self.num_layers {
            return Err(BackendError::InvalidLayer(tap_layer));
        }

        // Deterministic frozen Spine residual projection over tokens + tap_layer.
        let mut h_mid = deterministic_spine_hidden(tokens, tap_layer, self.hidden_dim);

        // Apply active Tier-2 `.craft` deltas and touch their LRU positions.
        if !active_crafts.is_empty() {
            let scale = 1.0 / (active_crafts.len() as f32);
            for &handle in active_crafts {
                let Some(slot) = self.slots.get(&handle.slot_id) else {
                    return Err(BackendError::InvalidCraft(format!(
                        "craft slot {} is not resident",
                        handle.slot_id
                    )));
                };
                if slot.handle != handle {
                    return Err(BackendError::InvalidCraft(format!(
                        "craft handle mismatch for slot {}",
                        handle.slot_id
                    )));
                }
                for (h, &d) in h_mid.iter_mut().zip(slot.delta_bias.iter()) {
                    *h += d * scale;
                }
            }
            for &handle in active_crafts {
                self.touch_lru(handle.slot_id);
            }
        }

        // Apply optional Tier-3 fast-weight delta (supports both `hidden_dim` vector
        // and `hidden_dim x hidden_dim` matrix forms).
        if let Some(fw) = fast_weight_delta {
            if fw.len() == self.hidden_dim {
                for (h, &d) in h_mid.iter_mut().zip(fw.iter()) {
                    *h += d;
                }
            } else if fw.len() == self.hidden_dim.saturating_mul(self.hidden_dim) {
                let mut delta = vec![0.0_f32; self.hidden_dim];
                for (row_idx, out) in delta.iter_mut().enumerate() {
                    let row = &fw[row_idx * self.hidden_dim..(row_idx + 1) * self.hidden_dim];
                    let mut acc = 0.0_f32;
                    for (&w, &x) in row.iter().zip(h_mid.iter()) {
                        acc += w * x;
                    }
                    *out = acc;
                }
                for (h, d) in h_mid.iter_mut().zip(delta) {
                    *h += d;
                }
            } else {
                return Err(BackendError::ShapeMismatch {
                    expected: self.hidden_dim,
                    got: fw.len(),
                });
            }
        }

        let logits = deterministic_vocab_projection(&h_mid, self.vocab_size);
        self.forward_calls += 1;
        Ok((logits, h_mid))
    }

    fn apply_logit_clamps(
        &self,
        logits: &mut Self::Tensor,
        allowed_token_bitset: &[u64],
        egm_bias: Option<&Self::Tensor>,
    ) -> std::result::Result<(), BackendError> {
        if let Some(bias) = egm_bias {
            if bias.len() != logits.len() {
                return Err(BackendError::ShapeMismatch {
                    expected: logits.len(),
                    got: bias.len(),
                });
            }
            for (l, &b) in logits.iter_mut().zip(bias.iter()) {
                *l += b;
            }
        }

        for (idx, val) in logits.iter_mut().enumerate() {
            let word = idx / 64;
            let bit = idx % 64;
            let allowed = allowed_token_bitset
                .get(word)
                .is_some_and(|w| ((w >> bit) & 1) == 1);
            if !allowed {
                *val = f32::NEG_INFINITY;
            }
        }
        Ok(())
    }

    fn page_craft(&mut self, craft_bytes: &[u8]) -> std::result::Result<CraftHandle, BackendError> {
        if craft_bytes.is_empty() {
            return Err(BackendError::InvalidCraft(String::from(
                "empty craft payload",
            )));
        }
        if self.max_slots == 0 || craft_bytes.len() > self.arena_capacity_bytes {
            return Err(BackendError::OutOfVram {
                requested_bytes: craft_bytes.len(),
                available_bytes: self.arena_capacity_bytes,
            });
        }

        let payload_hash = blake3::hash(craft_bytes);
        if let Some(&existing_slot) = self.hash_to_slot.get(&payload_hash) {
            if let Some(slot) = self.slots.get(&existing_slot) {
                let handle = slot.handle;
                self.touch_lru(existing_slot);
                return Ok(handle);
            }
        }

        while self.slots.len() >= self.max_slots
            || self.used_bytes + craft_bytes.len() > self.arena_capacity_bytes
        {
            if !self.evict_lru_one() {
                return Err(BackendError::OutOfVram {
                    requested_bytes: craft_bytes.len(),
                    available_bytes: self.arena_capacity_bytes.saturating_sub(self.used_bytes),
                });
            }
        }

        let mut hash_prefix = [0_u8; 8];
        hash_prefix.copy_from_slice(&payload_hash[..8]);

        let slot_id = self.next_slot_id;
        self.next_slot_id += 1;

        let handle = CraftHandle {
            slot_id,
            hash_prefix,
            byte_len: craft_bytes.len(),
        };
        let delta_bias = derive_craft_delta(&payload_hash, craft_bytes, self.hidden_dim);

        self.used_bytes += craft_bytes.len();
        self.hash_to_slot.insert(payload_hash, slot_id);
        self.slots.insert(
            slot_id,
            ResidentCraftSlot {
                handle,
                payload_hash,
                delta_bias,
                byte_len: craft_bytes.len(),
            },
        );
        self.lru_order.push_back(slot_id);

        Ok(handle)
    }

    fn evict_craft(&mut self, handle: CraftHandle) -> std::result::Result<(), BackendError> {
        let matches = self
            .slots
            .get(&handle.slot_id)
            .is_some_and(|slot| slot.handle == handle);
        if !matches {
            return Ok(());
        }
        if let Some(slot) = self.slots.remove(&handle.slot_id) {
            self.hash_to_slot.remove(&slot.payload_hash);
            self.used_bytes = self.used_bytes.saturating_sub(slot.byte_len);
            if let Some(pos) = self.lru_order.iter().position(|&id| id == handle.slot_id) {
                self.lru_order.remove(pos);
            }
        }
        Ok(())
    }
}

/// Shared organism Tier-3 [`HomeostaticTrustRegion`] updated only after verifier approval.
#[derive(Debug, Clone, PartialEq)]
pub struct SharedTier3 {
    pub trust_region: HomeostaticTrustRegion,
    pub committed_updates: u64,
    pub rejected_updates: u64,
}

impl SharedTier3 {
    /// Construct a fresh zero-baseline [`SharedTier3`] for dimension `dim`.
    pub fn new(dim: usize, config: TrustRegionConfig) -> Self {
        Self {
            trust_region: HomeostaticTrustRegion::with_dim(dim, config),
            committed_updates: 0,
            rejected_updates: 0,
        }
    }
}

/// Per-agent execution slot sharing the pinned Spine and read-only prefix KV cache.
#[derive(Debug, Clone, PartialEq)]
pub struct VirtualAgentSlot {
    pub agent_id: u32,
    pub role: String,
    pub tail_tokens: Vec<u32>,
    pub organ_handles: Vec<CraftHandle>,
    pub egm_id: u32,
    pub fast_weights: HomeostaticTrustRegion,
    pub allowed_token_bitset: Vec<u64>,
    pub egm_bias: Option<Vec<f32>>,
}

impl VirtualAgentSlot {
    /// Construct a virtual agent slot with an isolated zero-baseline Tier-3 slot.
    pub fn new(
        agent_id: u32,
        role: impl Into<String>,
        tail_tokens: Vec<u32>,
        organ_handles: Vec<CraftHandle>,
        egm_id: u32,
        dim: usize,
        trust_config: TrustRegionConfig,
    ) -> Self {
        Self {
            agent_id,
            role: role.into(),
            tail_tokens,
            organ_handles,
            egm_id,
            fast_weights: HomeostaticTrustRegion::with_dim(dim, trust_config),
            allowed_token_bitset: Vec::new(),
            egm_bias: None,
        }
    }
}

/// Output produced by [`SwarmBatcher::dispatch_batch`] for one virtual agent.
#[derive(Debug, Clone, PartialEq)]
pub struct AgentStepOutput {
    pub agent_id: u32,
    pub role: String,
    pub egm_id: u32,
    pub logits: Vec<f32>,
    pub hidden_tap: Vec<f32>,
    pub selected_token: u32,
    pub active_crafts: Vec<CraftHandle>,
    pub fast_weight_frob_norm: f32,
}

/// Swarm-in-One-Spine coordinator multiplexing multiple virtual agents over a single
/// pinned [`SpineBackend`] and an immutable shared base KV prefix.
#[derive(Debug, Clone)]
pub struct SwarmBatcher<B: SpineBackend<Tensor = Vec<f32>> = ReferenceSpineBackend> {
    backend: B,
    shared_prefix_tokens: Vec<u32>,
    shared_prefix_hash: String,
    shared_tier3: SharedTier3,
    agents: Vec<VirtualAgentSlot>,
    dim: usize,
    scratch_tokens: Vec<u32>,
}

impl<B: SpineBackend<Tensor = Vec<f32>>> SwarmBatcher<B> {
    /// Create a [`SwarmBatcher`] pinned to a single `backend` instance and an
    /// immutable `shared_prefix_tokens` KV prefix.
    pub fn new(
        backend: B,
        shared_prefix_tokens: Vec<u32>,
        dim: usize,
        trust_config: TrustRegionConfig,
    ) -> Self {
        let shared_prefix_hash = hash_token_slice(&shared_prefix_tokens);
        let scratch_cap = shared_prefix_tokens.len() + 64;
        Self {
            backend,
            shared_prefix_tokens,
            shared_prefix_hash,
            shared_tier3: SharedTier3::new(dim, trust_config),
            agents: Vec::new(),
            dim,
            scratch_tokens: Vec::with_capacity(scratch_cap),
        }
    }

    /// Number of Spine instances owned by this batcher (always `1`).
    pub fn spine_instance_count(&self) -> usize {
        1
    }

    /// Immutable reference to the shared read-only prefix token slice.
    pub fn shared_prefix_tokens(&self) -> &[u32] {
        &self.shared_prefix_tokens
    }

    /// BLAKE3 hash of the shared read-only prefix token slice.
    pub fn shared_prefix_hash(&self) -> &str {
        &self.shared_prefix_hash
    }

    /// Immutable reference to the shared organism Tier-3 state.
    pub fn shared_tier3(&self) -> &SharedTier3 {
        &self.shared_tier3
    }

    /// Immutable reference to the pinned [`SpineBackend`].
    pub fn backend(&self) -> &B {
        &self.backend
    }

    /// Mutable reference to the pinned [`SpineBackend`].
    pub fn backend_mut(&mut self) -> &mut B {
        &mut self.backend
    }

    /// Registered virtual agent slots.
    pub fn agents(&self) -> &[VirtualAgentSlot] {
        &self.agents
    }

    /// Look up a virtual agent slot by `agent_id`.
    pub fn agent(&self, agent_id: u32) -> Option<&VirtualAgentSlot> {
        self.agents.iter().find(|a| a.agent_id == agent_id)
    }

    /// Mutably look up a virtual agent slot by `agent_id`.
    pub fn agent_mut(&mut self, agent_id: u32) -> Option<&mut VirtualAgentSlot> {
        self.agents.iter_mut().find(|a| a.agent_id == agent_id)
    }

    /// Register a virtual agent slot in the swarm batch.
    pub fn register_agent(&mut self, slot: VirtualAgentSlot) -> Result<()> {
        if self.agents.iter().any(|a| a.agent_id == slot.agent_id) {
            bail!("duplicate virtual agent_id {}", slot.agent_id);
        }
        if slot.fast_weights.cortex.dim != self.dim {
            bail!(
                "agent {} fast-weight dim {} does not match batcher dim {}",
                slot.agent_id,
                slot.fast_weights.cortex.dim,
                self.dim
            );
        }
        self.agents.push(slot);
        Ok(())
    }

    /// Apply a bounded surprise update strictly to `agent_id`'s isolated Tier-3 slot,
    /// leaving [`SharedTier3`] and all sibling agents untouched.
    pub fn update_agent_fast_weights(
        &mut self,
        agent_id: u32,
        key: &[f32],
        value: &[f32],
        surprise: f32,
    ) -> Option<HomeostaticStepReport> {
        let slot = self.agents.iter_mut().find(|a| a.agent_id == agent_id)?;
        Some(slot.fast_weights.bounded_update(key, value, surprise))
    }

    /// Dispatch all registered virtual agents in a single batch through the one pinned
    /// [`SpineBackend`], combining the shared read-only prefix with each agent's tail
    /// tokens, `.craft` handles, and isolated Tier-3 fast weights.
    pub fn dispatch_batch(&mut self, tap_layer: usize) -> Result<Vec<AgentStepOutput>> {
        let mut outputs = Vec::with_capacity(self.agents.len());
        let prefix_len = self.shared_prefix_tokens.len();

        for idx in 0..self.agents.len() {
            self.scratch_tokens.clear();
            self.scratch_tokens
                .reserve(prefix_len + self.agents[idx].tail_tokens.len());
            self.scratch_tokens
                .extend_from_slice(&self.shared_prefix_tokens);
            self.scratch_tokens
                .extend_from_slice(&self.agents[idx].tail_tokens);

            let probe = deterministic_spine_hidden(&self.scratch_tokens, tap_layer, self.dim);
            let modulated = self.agents[idx].fast_weights.cortex.modulate(&probe);
            let fw_delta: Vec<f32> = modulated
                .iter()
                .zip(probe.iter())
                .map(|(&m, &p)| m - p)
                .collect();

            let (mut logits, hidden_tap) = self
                .backend
                .forward_with_tap(
                    &self.scratch_tokens,
                    tap_layer,
                    &self.agents[idx].organ_handles,
                    Some(&fw_delta),
                )
                .with_context(|| {
                    format!(
                        "spine forward_with_tap failed for agent {} ({})",
                        self.agents[idx].agent_id, self.agents[idx].role
                    )
                })?;

            let default_bitset;
            let bitset = if self.agents[idx].allowed_token_bitset.is_empty() {
                default_bitset = all_allowed_bitset(logits.len());
                &default_bitset
            } else {
                &self.agents[idx].allowed_token_bitset
            };

            self.backend
                .apply_logit_clamps(&mut logits, bitset, self.agents[idx].egm_bias.as_ref())
                .with_context(|| {
                    format!(
                        "logit clamp failed for agent {} ({})",
                        self.agents[idx].agent_id, self.agents[idx].role
                    )
                })?;

            let selected_token = argmax_finite_logit(&logits);
            let slot = &self.agents[idx];
            outputs.push(AgentStepOutput {
                agent_id: slot.agent_id,
                role: slot.role.clone(),
                egm_id: slot.egm_id,
                logits,
                hidden_tap,
                selected_token,
                active_crafts: slot.organ_handles.clone(),
                fast_weight_frob_norm: slot.fast_weights.frob_norm_from_baseline(),
            });
        }

        Ok(outputs)
    }

    /// Merge an agent's surprise signal into the organism's [`SharedTier3`] state
    /// ONLY when `verifier_passed == true`. Otherwise reset that agent's isolated
    /// fast-weight slot back to the Epoch baseline without mutating [`SharedTier3`].
    pub fn commit_verified_agent(
        &mut self,
        agent_id: u32,
        key: &[f32],
        value: &[f32],
        surprise: f32,
        verifier_passed: bool,
    ) -> bool {
        let Some(slot) = self.agents.iter_mut().find(|a| a.agent_id == agent_id) else {
            return false;
        };

        if !verifier_passed {
            slot.fast_weights.reset_to_epoch_baseline();
            self.shared_tier3.rejected_updates += 1;
            return false;
        }

        let report = self
            .shared_tier3
            .trust_region
            .bounded_update(key, value, surprise);
        if report.applied {
            // The verified update is committed to the canonical SharedTier3
            // state only; do NOT apply the same delta a second time to the
            // per-agent slot (double-application). The agent slot retains
            // whatever isolated adaptation it already had.
            self.shared_tier3.committed_updates += 1;
            true
        } else {
            false
        }
    }
}

fn hash_token_slice(tokens: &[u32]) -> String {
    let mut bytes = Vec::with_capacity(tokens.len() * 4);
    for &t in tokens {
        bytes.extend_from_slice(&t.to_le_bytes());
    }
    hash_bytes(&bytes)
}

fn deterministic_spine_hidden(tokens: &[u32], tap_layer: usize, hidden_dim: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; hidden_dim];
    if hidden_dim == 0 {
        return out;
    }

    let layer_phase = (tap_layer as f32 + 1.0) * 0.37;
    if tokens.is_empty() {
        for (d, val) in out.iter_mut().enumerate() {
            *val = ((d as f32 + 1.0) * layer_phase).sin() * 0.25;
        }
        return out;
    }

    let inv_len = 1.0 / (tokens.len() as f32);
    for (pos, &tok) in tokens.iter().enumerate() {
        let mix = splitmix64(((tok as u64) << 32) ^ (pos as u64) ^ ((tap_layer as u64) << 16));
        for (d, val) in out.iter_mut().enumerate() {
            let phase = (((mix.wrapping_add((d as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)))
                & 0xffff) as f32)
                / 65535.0;
            let angle = phase * std::f32::consts::TAU + layer_phase;
            *val += angle.sin() * inv_len;
        }
    }
    out
}

fn deterministic_vocab_projection(hidden: &[f32], vocab_size: usize) -> Vec<f32> {
    let mut logits = Vec::with_capacity(vocab_size);
    let dim = hidden.len().max(1);
    for v in 0..vocab_size {
        let mut acc = 0.0_f32;
        for (d, &h) in hidden.iter().enumerate() {
            let w_bits = splitmix64(((v as u64) << 24) ^ (d as u64));
            let w = (((w_bits & 0xffff) as f32) / 32767.5) - 1.0;
            acc += h * w;
        }
        logits.push(acc / (dim as f32).sqrt());
    }
    logits
}

fn derive_craft_delta(payload_hash: &[u8; 32], craft_bytes: &[u8], hidden_dim: usize) -> Vec<f32> {
    let mut delta = Vec::with_capacity(hidden_dim);
    let mut seed = u64::from_le_bytes(payload_hash[..8].try_into().unwrap_or([0; 8]));
    seed ^= craft_bytes.len() as u64;
    for d in 0..hidden_dim {
        let mixed = splitmix64(seed.wrapping_add((d as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9)));
        let unit = (((mixed & 0xffff) as f32) / 32767.5) - 1.0;
        delta.push(unit * 0.25);
    }
    delta
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

fn all_allowed_bitset(vocab_size: usize) -> Vec<u64> {
    let words = vocab_size.div_ceil(64);
    let mut bitset = vec![u64::MAX; words];
    let rem = vocab_size % 64;
    if rem != 0 {
        if let Some(last) = bitset.last_mut() {
            *last = (1_u64 << rem) - 1;
        }
    }
    bitset
}

fn argmax_finite_logit(logits: &[f32]) -> u32 {
    let mut best_idx = 0_u32;
    let mut best_val = f32::NEG_INFINITY;
    for (idx, &val) in logits.iter().enumerate() {
        if val.is_finite() && val > best_val {
            best_val = val;
            best_idx = idx as u32;
        }
    }
    best_idx
}

#[cfg(test)]
mod tests {
    use std::time::Instant;

    use soma_core::backend::ComputeArch;

    use super::*;

    fn make_basis_vec(dim: usize, hot_idx: usize) -> Vec<f32> {
        let mut v = vec![0.0_f32; dim];
        v[hot_idx] = 1.0;
        v
    }

    #[test]
    fn four_concurrent_virtual_agents_share_one_spine_and_prefix_with_isolated_tier3() {
        let dim = 16;
        let vocab = 32;
        let layers = 8;
        let profile = DeviceProfile::auto_plan(ComputeArch::AppleMetalUnified, 16_384);
        let mut backend = ReferenceSpineBackend::new(profile, dim, vocab, layers, 8);

        let craft_planner = backend.page_craft(b"craft:planner:v1").unwrap();
        let craft_coder = backend.page_craft(b"craft:coder:v1").unwrap();
        let craft_fuzzer = backend.page_craft(b"craft:fuzzer:v1").unwrap();
        let craft_verifier = backend.page_craft(b"craft:verifier:v1").unwrap();

        let shared_prefix = vec![101, 202, 303, 404];
        let expected_prefix_hash = hash_token_slice(&shared_prefix);
        let trust_cfg = TrustRegionConfig::default();

        let mut batcher = SwarmBatcher::new(backend, shared_prefix.clone(), dim, trust_cfg);
        assert_eq!(batcher.spine_instance_count(), 1);
        assert_eq!(batcher.shared_prefix_tokens(), shared_prefix.as_slice());
        assert_eq!(batcher.shared_prefix_hash(), expected_prefix_hash);

        let agents = [
            (1_u32, "Planner", vec![10, 11], craft_planner, 1001_u32),
            (2_u32, "Coder", vec![20, 21], craft_coder, 1002_u32),
            (3_u32, "Fuzzer", vec![30, 31], craft_fuzzer, 1003_u32),
            (4_u32, "Verifier", vec![40, 41], craft_verifier, 1004_u32),
        ];
        for (id, role, tail, craft, egm_id) in agents {
            batcher
                .register_agent(VirtualAgentSlot::new(
                    id,
                    role,
                    tail,
                    vec![craft],
                    egm_id,
                    dim,
                    trust_cfg,
                ))
                .unwrap();
        }

        // Mutate only Coder's (id=2) isolated Tier 3 fast weights; siblings and SharedTier3 stay at baseline.
        let key = vec![0.25_f32; dim];
        let value = vec![0.75_f32; dim];
        let report = batcher
            .update_agent_fast_weights(2, &key, &value, 0.9)
            .expect("coder slot must exist");
        assert!(report.applied);
        assert!(batcher.agent(2).unwrap().fast_weights.frob_norm_from_baseline() > 0.0);
        assert_eq!(
            batcher.agent(1).unwrap().fast_weights.frob_norm_from_baseline(),
            0.0
        );
        assert_eq!(
            batcher.agent(3).unwrap().fast_weights.frob_norm_from_baseline(),
            0.0
        );
        assert_eq!(
            batcher.agent(4).unwrap().fast_weights.frob_norm_from_baseline(),
            0.0
        );
        assert_eq!(
            batcher
                .shared_tier3()
                .trust_region
                .frob_norm_from_baseline(),
            0.0
        );

        let outputs = batcher.dispatch_batch(3).unwrap();
        assert_eq!(outputs.len(), 4);
        assert_eq!(batcher.backend().forward_call_count(), 4);
        assert_eq!(batcher.shared_prefix_tokens(), shared_prefix.as_slice());
        assert_eq!(batcher.shared_prefix_hash(), expected_prefix_hash);

        let handles: Vec<CraftHandle> = outputs.iter().map(|o| o.active_crafts[0]).collect();
        assert_eq!(
            handles,
            vec![craft_planner, craft_coder, craft_fuzzer, craft_verifier]
        );
        assert!(outputs[1].fast_weight_frob_norm > 0.0);
        assert_eq!(outputs[0].fast_weight_frob_norm, 0.0);
        assert_eq!(outputs[2].fast_weight_frob_norm, 0.0);
        assert_eq!(outputs[3].fast_weight_frob_norm, 0.0);
        assert_ne!(outputs[0].hidden_tap, outputs[1].hidden_tap);
    }

    #[test]
    fn commit_verified_agent_merges_only_verified_updates_and_resets_unverified_drift() {
        let dim = 12;
        let profile = DeviceProfile::auto_plan(ComputeArch::CpuFallback, 8192);
        let backend = ReferenceSpineBackend::new(profile, dim, 32, 8, 4);
        let trust_cfg = TrustRegionConfig::default();

        let mut batcher = SwarmBatcher::new(backend, vec![1, 2, 3], dim, trust_cfg);
        batcher
            .register_agent(VirtualAgentSlot::new(
                10,
                "Coder",
                vec![5],
                vec![],
                1,
                dim,
                trust_cfg,
            ))
            .unwrap();
        batcher
            .register_agent(VirtualAgentSlot::new(
                20,
                "Fuzzer",
                vec![6],
                vec![],
                2,
                dim,
                trust_cfg,
            ))
            .unwrap();

        let key = vec![0.4_f32; dim];
        let value = vec![0.8_f32; dim];

        // Unverified Fuzzer drift must NOT leak into SharedTier3 and must reset Fuzzer's slot.
        let drift = batcher
            .update_agent_fast_weights(20, &key, &value, 0.95)
            .unwrap();
        assert!(drift.applied);
        assert!(batcher.agent(20).unwrap().fast_weights.frob_norm_from_baseline() > 0.0);

        let rejected = batcher.commit_verified_agent(20, &key, &value, 0.95, false);
        assert!(!rejected);
        assert_eq!(batcher.shared_tier3().rejected_updates, 1);
        assert_eq!(batcher.shared_tier3().committed_updates, 0);
        assert_eq!(
            batcher
                .shared_tier3()
                .trust_region
                .frob_norm_from_baseline(),
            0.0
        );
        assert_eq!(
            batcher
                .agent(20)
                .unwrap()
                .fast_weights
                .frob_norm_from_baseline(),
            0.0
        );

        // Verified Coder update MUST merge into SharedTier3.
        let accepted = batcher.commit_verified_agent(10, &key, &value, 0.95, true);
        assert!(accepted);
        assert_eq!(batcher.shared_tier3().committed_updates, 1);
        assert!(
            batcher
                .shared_tier3()
                .trust_region
                .frob_norm_from_baseline()
                > 0.0
        );
    }

    #[test]
    fn organ_router_select_top_k_blended_is_fast_and_normalized() {
        let dim = 64;
        let mut router = OrganRouter::new();

        for i in 0..8 {
            let handle = CraftHandle {
                slot_id: i as u32,
                hash_prefix: [i as u8; 8],
                byte_len: 1024,
            };
            let score = router.register_organ(
                format!("blake3:organ-{i}"),
                handle,
                make_basis_vec(dim, i * 4),
            );
            assert!(score > 0.85, "orthogonal basis triggers must score > 0.85");
        }

        let mut h_mid = vec![0.0_f32; dim];
        h_mid[0] = 0.9;
        h_mid[4] = 0.7;
        h_mid[8] = 0.4;

        // Warm-up one call before timing.
        let _ = router.select_top_k_blended(&h_mid, 3, 0.5);

        let start = Instant::now();
        let blended = router.select_top_k_blended(&h_mid, 3, 0.5);
        let elapsed_us = start.elapsed().as_micros();

        assert!(
            elapsed_us < 100,
            "select_top_k_blended took {elapsed_us} us, expected < 100 us"
        );
        assert_eq!(blended.len(), 3);
        let sum: f32 = blended.iter().map(|&(_, w)| w).sum();
        assert!((sum - 1.0).abs() < 1.0e-5, "weights must sum to 1.0, got {sum}");
        assert!(blended[0].1 >= blended[1].1 && blended[1].1 >= blended[2].1);
        assert_eq!(blended[0].0.slot_id, 0);
        assert_eq!(blended[1].0.slot_id, 1);
        assert_eq!(blended[2].0.slot_id, 2);

        let full = router.select_blended(&h_mid, 3, 0.5);
        assert!(full.near_orthogonal);
        assert!(full.max_pairwise_abs_cosine < DEFAULT_ORTHOGONALITY_COS_LIMIT);
    }

    #[test]
    fn subspace_orthogonality_cosine_guards_against_interference() {
        let a = make_basis_vec(16, 0);
        let b = make_basis_vec(16, 1);
        assert_eq!(subspace_orthogonality_cosine(&a, &b), 0.0);
        assert!(is_near_orthogonal(&a, &b));

        let overlapping = vec![1.0, 0.5, 0.0, 0.0];
        let target = vec![1.0, 0.0, 0.0, 0.0];
        let cos = subspace_orthogonality_cosine(&overlapping, &target);
        assert!(cos.abs() >= DEFAULT_ORTHOGONALITY_COS_LIMIT);
        assert!(!is_near_orthogonal(&overlapping, &target));
    }

    #[test]
    fn reference_spine_backend_lru_eviction_and_logit_clamps() {
        let profile = DeviceProfile::auto_plan(ComputeArch::CudaSm75Turing, 8192);
        let mut backend = ReferenceSpineBackend::new(profile, 8, 16, 4, 2);

        let h0 = backend.page_craft(b"organ-0").unwrap();
        let h1 = backend.page_craft(b"organ-1").unwrap();
        assert_eq!(backend.resident_count(), 2);

        // Touch h0 so h1 becomes the LRU victim.
        let (mut logits, _) = backend.forward_with_tap(&[1, 2], 1, &[h0], None).unwrap();
        assert_eq!(logits.len(), 16);

        let h2 = backend.page_craft(b"organ-2").unwrap();
        assert_eq!(backend.eviction_count(), 1);
        assert!(backend.is_resident(h0));
        assert!(!backend.is_resident(h1));
        assert!(backend.is_resident(h2));

        // Only tokens 2 and 5 allowed; token 5 boosted by EGM bias.
        let bitset = vec![(1_u64 << 2) | (1_u64 << 5)];
        let mut egm_bias = vec![0.0_f32; 16];
        egm_bias[5] = 12.5;
        backend
            .apply_logit_clamps(&mut logits, &bitset, Some(&egm_bias))
            .unwrap();
        assert!(logits[2].is_finite());
        assert!(logits[5].is_finite());
        assert_eq!(logits[0], f32::NEG_INFINITY);
        assert_eq!(argmax_finite_logit(&logits), 5);

        backend.evict_craft(h2).unwrap();
        assert!(!backend.is_resident(h2));
    }
}

// SPDX-License-Identifier: Apache-2.0
//! Zero-LoRA Residual Steering (`SteeringSkill`, `SteeringInjector`) and
//! Fast-Weight Snapshot Pager (`FastWeightSnapshot`, `FastWeightSnapshotPager`).
//!
//! Pure Rust implementation with zero extra crate dependencies:
//! - [`SteeringSkill`]: rank-`r` residual steering organ (`steering.basis` and
//!   `steering.weights`) serialized/loaded zero-copy via `memmap2` + `safetensors`.
//! - [`SteeringInjector`]: keeps 20+ resident skills isolated with zero weight
//!   matrix collisions and injects norm-bounded blended steering deltas directly
//!   into `h_mid` without LoRA `B @ A` matrix multiplications.
//! - [`FastWeightSnapshot`] & [`FastWeightSnapshotPager`]: zero-copy mmap loader
//!   and bounded LRU pager for frozen Gated DeltaNet-2 / Titans skill matrices
//!   (`snapshot.state_matrix`) that swap directly into [`TitansFastWeightCortex`].

use std::collections::{HashMap, VecDeque};
use std::fs::{self, File};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use anyhow::{anyhow, bail, Context, Result};
use memmap2::Mmap;
use safetensors::tensor::TensorView;
use safetensors::{Dtype, SafeTensors};

use crate::plasticity::TitansFastWeightCortex;

/// Tensor name exported by `lora_to_organ.py` for the rank-`r` steering basis `[rank, dim]`.
pub const TENSOR_STEERING_BASIS: &str = "steering.basis";
/// Tensor name exported by `lora_to_organ.py` for the per-direction steering weights `[rank]`.
pub const TENSOR_STEERING_WEIGHTS: &str = "steering.weights";
/// Tensor name exported for frozen fast-weight skill state matrices `[dim, dim]`.
pub const TENSOR_SNAPSHOT_STATE_MATRIX: &str = "snapshot.state_matrix";

const STACK_DIM_CAP: usize = 2048;
static TMP_FILE_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Rank-`r` zero-LoRA residual steering skill organ.
///
/// Stores an orthonormal or learned steering basis `V` (`rank x dim`, row-major)
/// and scalar direction weights `w` (`rank`). During live injection, the linear
/// direction `u = sum_k w_k * v_k` is collapsed once on registration so token-loop
/// steering requires zero `B @ A` matrix multiplications.
#[derive(Debug, Clone, PartialEq)]
pub struct SteeringSkill {
    pub skill_id: String,
    pub dim: usize,
    pub rank: usize,
    /// Row-major `rank * dim` steering basis vectors (`v_{k}` at row `k`).
    pub basis: Vec<f32>,
    /// Per-basis-vector weights (`rank`).
    pub weights: Vec<f32>,
}

impl SteeringSkill {
    /// Construct and validate a [`SteeringSkill`] from raw row-major `basis` (`rank * dim`)
    /// and `weights` (`rank`).
    pub fn new(
        skill_id: impl Into<String>,
        dim: usize,
        rank: usize,
        basis: Vec<f32>,
        weights: Vec<f32>,
    ) -> Result<Self> {
        let skill = Self {
            skill_id: skill_id.into(),
            dim,
            rank,
            basis,
            weights,
        };
        skill.validate()?;
        Ok(skill)
    }

    /// Validate dimensions, buffer lengths, and finite numeric invariants.
    pub fn validate(&self) -> Result<()> {
        if self.skill_id.is_empty() {
            bail!("skill_id must not be empty");
        }
        if self.dim == 0 || self.rank == 0 {
            bail!(
                "steering skill '{}' dimensions must be positive: dim={}, rank={}",
                self.skill_id,
                self.dim,
                self.rank
            );
        }
        let expected_basis = self
            .rank
            .checked_mul(self.dim)
            .context("rank * dim overflow")?;
        if self.basis.len() != expected_basis {
            bail!(
                "steering skill '{}' basis length mismatch: expected {}, got {}",
                self.skill_id,
                expected_basis,
                self.basis.len()
            );
        }
        if self.weights.len() != self.rank {
            bail!(
                "steering skill '{}' weights length mismatch: expected {}, got {}",
                self.skill_id,
                self.rank,
                self.weights.len()
            );
        }
        if self.basis.iter().any(|v| !v.is_finite()) {
            bail!(
                "steering skill '{}' basis contains non-finite values",
                self.skill_id
            );
        }
        if self.weights.iter().any(|v| !v.is_finite()) {
            bail!(
                "steering skill '{}' weights contain non-finite values",
                self.skill_id
            );
        }
        Ok(())
    }

    /// Collapse the rank-`r` basis into a single `dim`-length residual direction:
    /// `u = sum_{k=0..rank} weights[k] * basis[k, :]`.
    pub fn collapse_direction(&self) -> Vec<f32> {
        let mut out = vec![0.0_f32; self.dim];
        for (k, &w_k) in self.weights.iter().enumerate() {
            if w_k == 0.0 || !w_k.is_finite() {
                continue;
            }
            let row = &self.basis[k * self.dim..(k + 1) * self.dim];
            for (dst, &v) in out.iter_mut().zip(row.iter()) {
                *dst += w_k * v;
            }
        }
        out
    }

    /// Atomically serialize this skill to `.safetensors` matching `lora_to_organ.py`'s
    /// `steering.basis` (`[rank, dim]`) and `steering.weights` (`[rank]`) layout.
    pub fn save_safetensors(&self, path: &Path) -> Result<()> {
        self.validate()?;
        let basis_bytes = f32_slice_to_le_bytes(&self.basis);
        let weights_bytes = f32_slice_to_le_bytes(&self.weights);

        let views = vec![
            (
                TENSOR_STEERING_BASIS,
                TensorView::new(Dtype::F32, vec![self.rank, self.dim], &basis_bytes)?,
            ),
            (
                TENSOR_STEERING_WEIGHTS,
                TensorView::new(Dtype::F32, vec![self.rank], &weights_bytes)?,
            ),
        ];

        let mut metadata = HashMap::new();
        metadata.insert("format".to_string(), "soma.steering_organ.v1".to_string());
        metadata.insert("skill_id".to_string(), self.skill_id.clone());
        metadata.insert("dim".to_string(), self.dim.to_string());
        metadata.insert("rank".to_string(), self.rank.to_string());

        let serialized = safetensors::serialize(views, &Some(metadata))
            .context("failed to serialize steering skill to safetensors")?;
        atomic_write_bytes(path, &serialized, "steering")
    }

    /// Zero-copy memory-map and deserialize a steering skill from `.safetensors`.
    ///
    /// Expects `steering.basis` (`[rank, dim]`) and `steering.weights` (`[rank]`,
    /// or `[rank, 1]`).
    pub fn load_safetensors_mmap(path: &Path, skill_id: &str) -> Result<Self> {
        if skill_id.is_empty() {
            bail!("skill_id must not be empty");
        }
        let file = File::open(path)
            .with_context(|| format!("failed to open steering file {}", path.display()))?;
        // Memory-map immutable exported tensor payload for zero-copy safetensors parsing.
        let mmap = unsafe { Mmap::map(&file) }
            .with_context(|| format!("failed to mmap steering file {}", path.display()))?;
        let st = SafeTensors::deserialize(&mmap)
            .with_context(|| format!("invalid safetensors payload in {}", path.display()))?;

        let basis_view = st.tensor(TENSOR_STEERING_BASIS).with_context(|| {
            format!(
                "missing tensor '{TENSOR_STEERING_BASIS}' in {}",
                path.display()
            )
        })?;
        let weights_view = st.tensor(TENSOR_STEERING_WEIGHTS).with_context(|| {
            format!(
                "missing tensor '{TENSOR_STEERING_WEIGHTS}' in {}",
                path.display()
            )
        })?;

        let basis_shape = basis_view.shape();
        if basis_shape.len() != 2 {
            bail!(
                "'{TENSOR_STEERING_BASIS}' must be 2D [rank, dim], got {:?}",
                basis_shape
            );
        }
        let rank = basis_shape[0];
        let dim = basis_shape[1];

        let weights_shape = weights_view.shape();
        let weights_shape_valid =
            weights_shape == [rank] || (weights_shape.len() == 2 && weights_shape == [rank, 1]);
        if !weights_shape_valid {
            bail!(
                "'{TENSOR_STEERING_WEIGHTS}' shape mismatch: expected [{rank}], got {:?}",
                weights_shape
            );
        }

        let basis = tensor_view_to_f32(TENSOR_STEERING_BASIS, &basis_view)?;
        let weights = tensor_view_to_f32(TENSOR_STEERING_WEIGHTS, &weights_view)?;

        Self::new(skill_id, dim, rank, basis, weights)
    }
}

#[derive(Debug, Clone)]
struct ResidentSteeringSkill {
    skill: SteeringSkill,
    /// Pre-collapsed `sum_k w_{s,k} * v_{s,k}` vector of length `dim`.
    collapsed: Vec<f32>,
}

/// Multi-skill zero-LoRA residual stream steering injector.
///
/// Holds 20+ resident [`SteeringSkill`]s simultaneously in isolated slots keyed by
/// `skill_id` (zero weight-matrix interference) and injects norm-bounded linear blends
/// directly into `h_mid` with zero matrix multiplications.
#[derive(Debug, Clone)]
pub struct SteeringInjector {
    dim: usize,
    skills: HashMap<String, ResidentSteeringSkill>,
}

impl SteeringInjector {
    /// Create an empty [`SteeringInjector`] for hidden residual dimension `dim`.
    pub fn new(dim: usize) -> Self {
        Self {
            dim,
            skills: HashMap::new(),
        }
    }

    /// Return the configured hidden residual dimension.
    #[inline]
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Return the number of resident steering skills.
    #[inline]
    pub fn len(&self) -> usize {
        self.skills.len()
    }

    /// Return `true` if no steering skills are registered.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.skills.is_empty()
    }

    /// Return `true` if `skill_id` is currently resident.
    #[inline]
    pub fn contains(&self, skill_id: &str) -> bool {
        self.skills.contains_key(skill_id)
    }

    /// Return a reference to a resident [`SteeringSkill`], if present.
    pub fn get_skill(&self, skill_id: &str) -> Option<&SteeringSkill> {
        self.skills.get(skill_id).map(|entry| &entry.skill)
    }

    /// Register (or replace) a [`SteeringSkill`] in its isolated slot and pre-collapse
    /// its rank-`r` basis direction.
    pub fn register_skill(&mut self, skill: SteeringSkill) -> Result<()> {
        skill.validate()?;
        if self.dim == 0 {
            bail!("SteeringInjector dim must be positive");
        }
        if skill.dim != self.dim {
            bail!(
                "steering skill '{}' dim mismatch: injector expects {}, got {}",
                skill.skill_id,
                self.dim,
                skill.dim
            );
        }
        let collapsed = skill.collapse_direction();
        let key = skill.skill_id.clone();
        self.skills
            .insert(key, ResidentSteeringSkill { skill, collapsed });
        Ok(())
    }

    /// Load a [`SteeringSkill`] zero-copy via `memmap2` + `safetensors` and register it.
    pub fn load_skill_mmap(&mut self, path: &Path, skill_id: &str) -> Result<()> {
        let skill = SteeringSkill::load_safetensors_mmap(path, skill_id)?;
        self.register_skill(skill)
    }

    /// Remove and return a resident skill by `skill_id`.
    pub fn unregister_skill(&mut self, skill_id: &str) -> Option<SteeringSkill> {
        self.skills.remove(skill_id).map(|entry| entry.skill)
    }

    /// Project and inject weighted steering directions directly into `h_mid`:
    /// `h_mid += clamp_norm(sum_s alpha_s * sum_k w_{s,k} * v_{s,k}, max_delta_norm)`.
    ///
    /// Performs zero LoRA `B @ A` matmuls and zero heap allocations for `dim <= 2048`.
    /// Returns the actual L2 norm of the applied steering delta.
    pub fn inject_blended(
        &self,
        h_mid: &mut [f32],
        active_skills: &[(&str, f32)],
        max_delta_norm: f32,
    ) -> f32 {
        let dim = self.dim;
        if dim == 0
            || h_mid.len() != dim
            || active_skills.is_empty()
            || !max_delta_norm.is_finite()
            || max_delta_norm <= 0.0
        {
            return 0.0;
        }

        let mut stack_buf = [0.0_f32; STACK_DIM_CAP];
        let mut heap_buf = if dim > STACK_DIM_CAP {
            vec![0.0_f32; dim]
        } else {
            Vec::new()
        };
        let delta: &mut [f32] = if dim <= STACK_DIM_CAP {
            &mut stack_buf[..dim]
        } else {
            &mut heap_buf[..dim]
        };

        let mut any_applied = false;
        for &(skill_id, alpha) in active_skills {
            if !alpha.is_finite() || alpha == 0.0 {
                continue;
            }
            let Some(resident) = self.skills.get(skill_id) else {
                continue;
            };
            let u = &resident.collapsed;
            if u.len() != dim {
                continue;
            }
            any_applied = true;
            let mut j = 0;
            while j + 4 <= dim {
                delta[j] += alpha * u[j];
                delta[j + 1] += alpha * u[j + 1];
                delta[j + 2] += alpha * u[j + 2];
                delta[j + 3] += alpha * u[j + 3];
                j += 4;
            }
            while j < dim {
                delta[j] += alpha * u[j];
                j += 1;
            }
        }

        if !any_applied {
            return 0.0;
        }

        let mut norm_sq = 0.0_f64;
        for &v in delta.iter() {
            if v.is_finite() {
                let vf = v as f64;
                norm_sq += vf * vf;
            }
        }
        let norm = norm_sq.sqrt();
        if norm == 0.0 || !norm.is_finite() {
            return 0.0;
        }

        let max_norm_f64 = max_delta_norm as f64;
        if norm > max_norm_f64 {
            let scale = ((max_norm_f64 * (1.0 - 1e-6)) / norm) as f32;
            let mut applied_sq = 0.0_f64;
            let mut j = 0;
            while j < dim {
                let adj = if delta[j].is_finite() {
                    delta[j] * scale
                } else {
                    0.0
                };
                h_mid[j] += adj;
                let af = adj as f64;
                applied_sq += af * af;
                j += 1;
            }
            applied_sq.sqrt() as f32
        } else {
            let mut j = 0;
            while j < dim {
                let adj = if delta[j].is_finite() { delta[j] } else { 0.0 };
                h_mid[j] += adj;
                j += 1;
            }
            norm as f32
        }
    }
}

/// Frozen Gated DeltaNet-2 / Titans associative fast-weight skill state `S_skill` (`dim x dim`).
///
/// Swaps instantaneously into [`TitansFastWeightCortex`] with zero gradient steps and
/// zero extra FLOPs per token.
#[derive(Debug, Clone, PartialEq)]
pub struct FastWeightSnapshot {
    pub skill_id: String,
    pub dim: usize,
    /// Row-major `dim * dim` frozen associative state matrix `S_skill`.
    pub state_matrix: Vec<f32>,
}

impl FastWeightSnapshot {
    /// Construct and validate a [`FastWeightSnapshot`] for hidden dimension `dim`.
    pub fn new(skill_id: impl Into<String>, dim: usize, state_matrix: Vec<f32>) -> Result<Self> {
        let snapshot = Self {
            skill_id: skill_id.into(),
            dim,
            state_matrix,
        };
        snapshot.validate()?;
        Ok(snapshot)
    }

    /// Construct a zero-initialized [`FastWeightSnapshot`] for hidden dimension `dim`.
    pub fn zeroed(skill_id: impl Into<String>, dim: usize) -> Result<Self> {
        let len = dim.checked_mul(dim).context("dim * dim overflow")?;
        Self::new(skill_id, dim, vec![0.0_f32; len])
    }

    /// Validate `skill_id`, matrix shape (`dim * dim`), and finite entries.
    pub fn validate(&self) -> Result<()> {
        if self.skill_id.is_empty() {
            bail!("snapshot skill_id must not be empty");
        }
        if self.dim == 0 {
            bail!("snapshot '{}' dim must be positive", self.skill_id);
        }
        let expected = self
            .dim
            .checked_mul(self.dim)
            .context("dim * dim overflow")?;
        if self.state_matrix.len() != expected {
            bail!(
                "snapshot '{}' state_matrix length mismatch: expected {}, got {}",
                self.skill_id,
                expected,
                self.state_matrix.len()
            );
        }
        if self.state_matrix.iter().any(|v| !v.is_finite()) {
            bail!(
                "snapshot '{}' state_matrix contains non-finite values",
                self.skill_id
            );
        }
        Ok(())
    }

    /// Atomically serialize this snapshot to `.safetensors` under `snapshot.state_matrix`
    /// (`[dim, dim]`, `F32`).
    pub fn save_safetensors(&self, path: &Path) -> Result<()> {
        self.validate()?;
        let state_bytes = f32_slice_to_le_bytes(&self.state_matrix);
        let views = vec![(
            TENSOR_SNAPSHOT_STATE_MATRIX,
            TensorView::new(Dtype::F32, vec![self.dim, self.dim], &state_bytes)?,
        )];

        let mut metadata = HashMap::new();
        metadata.insert(
            "format".to_string(),
            "soma.fast_weight_snapshot.v1".to_string(),
        );
        metadata.insert("skill_id".to_string(), self.skill_id.clone());
        metadata.insert("dim".to_string(), self.dim.to_string());

        let serialized = safetensors::serialize(views, &Some(metadata))
            .context("failed to serialize fast-weight snapshot to safetensors")?;
        atomic_write_bytes(path, &serialized, "fast_weight_snapshot")
    }

    /// Zero-copy memory-map and deserialize a [`FastWeightSnapshot`] from
    /// `fast_weight_snapshot.safetensors` (`snapshot.state_matrix`).
    pub fn load_safetensors_mmap(path: &Path, skill_id: &str) -> Result<Self> {
        if skill_id.is_empty() {
            bail!("skill_id must not be empty");
        }
        let file = File::open(path)
            .with_context(|| format!("failed to open fast-weight snapshot {}", path.display()))?;
        // Memory-map immutable snapshot file for zero-copy safetensors header/data access.
        let mmap = unsafe { Mmap::map(&file) }
            .with_context(|| format!("failed to mmap fast-weight snapshot {}", path.display()))?;
        let st = SafeTensors::deserialize(&mmap)
            .with_context(|| format!("invalid safetensors payload in {}", path.display()))?;

        let state_view = st.tensor(TENSOR_SNAPSHOT_STATE_MATRIX).with_context(|| {
            format!(
                "missing tensor '{TENSOR_SNAPSHOT_STATE_MATRIX}' in {}",
                path.display()
            )
        })?;
        let shape = state_view.shape();
        if shape.len() != 2 || shape[0] != shape[1] {
            bail!(
                "'{TENSOR_SNAPSHOT_STATE_MATRIX}' must be square 2D [dim, dim], got {:?}",
                shape
            );
        }
        let dim = shape[0];
        let state_matrix = tensor_view_to_f32(TENSOR_SNAPSHOT_STATE_MATRIX, &state_view)?;
        Self::new(skill_id, dim, state_matrix)
    }

    /// Instantaneously initialize `cortex.fast_weights` from `S_skill` with zero
    /// gradient steps and zero extra per-token FLOPs. Returns swap latency in microseconds.
    pub fn apply_to_cortex(&self, cortex: &mut TitansFastWeightCortex) -> Result<u64> {
        if cortex.dim != self.dim {
            bail!(
                "cortex dim mismatch for snapshot '{}': cortex has {}, snapshot has {}",
                self.skill_id,
                cortex.dim,
                self.dim
            );
        }
        let expected = self
            .dim
            .checked_mul(self.dim)
            .context("dim * dim overflow")?;
        if self.state_matrix.len() != expected {
            bail!(
                "snapshot '{}' buffer length mismatch: expected {}, got {}",
                self.skill_id,
                expected,
                self.state_matrix.len()
            );
        }
        if cortex.fast_weights.len() != expected {
            bail!(
                "cortex fast_weights length mismatch: expected {}, got {}",
                expected,
                cortex.fast_weights.len()
            );
        }
        if cortex.momentum.len() != expected {
            cortex.momentum.resize(expected, 0.0_f32);
        }

        let t0 = Instant::now();
        cortex.fast_weights.copy_from_slice(&self.state_matrix);
        // Zero `momentum` via write_bytes (IEEE-754 +0.0_f32 is all-zero bits) so debug
        // builds lower directly to memset in sub-100us latency.
        unsafe {
            std::ptr::write_bytes(cortex.momentum.as_mut_ptr(), 0, expected);
        }
        cortex.updates_applied = 0;
        Ok(t0.elapsed().as_micros() as u64)
    }
}

/// Bounded LRU pager for [`FastWeightSnapshot`] states keyed by `skill_id`.
///
/// Enables hot-swapping frozen Gated DeltaNet-2 / Titans skill matrices into a live
/// [`TitansFastWeightCortex`] in `< 100 us` without re-training or extra per-token compute.
#[derive(Debug, Clone)]
pub struct FastWeightSnapshotPager {
    dim: usize,
    max_cached: usize,
    entries: HashMap<String, FastWeightSnapshot>,
    lru_order: VecDeque<String>,
    active_skill_id: Option<String>,
}

impl FastWeightSnapshotPager {
    /// Create a bounded [`FastWeightSnapshotPager`] for dimension `dim` with capacity
    /// `max_cached` snapshots (clamped to at least `1`).
    pub fn new(dim: usize, max_cached: usize) -> Self {
        Self {
            dim,
            max_cached: max_cached.max(1),
            entries: HashMap::new(),
            lru_order: VecDeque::new(),
            active_skill_id: None,
        }
    }

    /// Return the configured hidden dimension.
    #[inline]
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Return the maximum number of cached snapshots before LRU eviction.
    #[inline]
    pub fn max_cached(&self) -> usize {
        self.max_cached
    }

    /// Return the number of snapshots currently resident in the pager.
    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Return `true` if no snapshots are cached.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Return `true` if `skill_id` is cached in the pager.
    #[inline]
    pub fn contains(&self, skill_id: &str) -> bool {
        self.entries.contains_key(skill_id)
    }

    /// Return the `skill_id` most recently swapped into a cortex, if any.
    #[inline]
    pub fn active_skill(&self) -> Option<&str> {
        self.active_skill_id.as_deref()
    }

    /// Borrow a cached [`FastWeightSnapshot`] without mutating LRU recency.
    pub fn snapshot(&self, skill_id: &str) -> Option<&FastWeightSnapshot> {
        self.entries.get(skill_id)
    }

    /// Register or refresh a [`FastWeightSnapshot`] in the bounded LRU cache.
    pub fn register_snapshot(&mut self, snapshot: FastWeightSnapshot) -> Result<()> {
        snapshot.validate()?;
        if self.dim == 0 {
            bail!("FastWeightSnapshotPager dim must be positive");
        }
        if snapshot.dim != self.dim {
            bail!(
                "snapshot '{}' dim mismatch: pager expects {}, got {}",
                snapshot.skill_id,
                self.dim,
                snapshot.dim
            );
        }

        let key = snapshot.skill_id.clone();
        if self.entries.contains_key(&key) {
            self.entries.insert(key.clone(), snapshot);
            self.touch_lru(&key);
            return Ok(());
        }

        while self.entries.len() >= self.max_cached {
            let Some(victim) = self.lru_order.pop_front() else {
                break;
            };
            self.entries.remove(&victim);
            if self.active_skill_id.as_deref() == Some(victim.as_str()) {
                self.active_skill_id = None;
            }
        }

        self.entries.insert(key.clone(), snapshot);
        self.lru_order.push_back(key);
        Ok(())
    }

    /// Load a snapshot zero-copy from `path` via `memmap2` + `safetensors` if not already
    /// cached, insert it into the LRU cache, and return a reference to it.
    pub fn load_safetensors_mmap(
        &mut self,
        path: &Path,
        skill_id: &str,
    ) -> Result<&FastWeightSnapshot> {
        if self.entries.contains_key(skill_id) {
            self.touch_lru(skill_id);
            return self
                .entries
                .get(skill_id)
                .context("snapshot vanished from cache");
        }
        let snapshot = FastWeightSnapshot::load_safetensors_mmap(path, skill_id)?;
        self.register_snapshot(snapshot)?;
        self.entries
            .get(skill_id)
            .context("snapshot missing immediately after registration")
    }

    /// Swap a cached skill snapshot instantaneously into `cortex`, returning swap latency
    /// in microseconds.
    pub fn swap_to_skill(
        &mut self,
        skill_id: &str,
        cortex: &mut TitansFastWeightCortex,
    ) -> Result<u64> {
        if !self.entries.contains_key(skill_id) {
            bail!("fast-weight snapshot '{}' is not cached in pager", skill_id);
        }
        self.touch_lru(skill_id);
        let snapshot = self
            .entries
            .get(skill_id)
            .context("snapshot missing from pager")?;
        let latency_us = snapshot.apply_to_cortex(cortex)?;
        self.active_skill_id = Some(skill_id.to_string());
        Ok(latency_us)
    }

    /// Ensure `skill_id` is loaded from `path` (using cached mmap snapshot on hit) and
    /// immediately swap it into `cortex`, returning swap latency in microseconds.
    pub fn swap_from_path_mmap(
        &mut self,
        path: &Path,
        skill_id: &str,
        cortex: &mut TitansFastWeightCortex,
    ) -> Result<u64> {
        self.load_safetensors_mmap(path, skill_id)?;
        self.swap_to_skill(skill_id, cortex)
    }

    /// Evict a specific `skill_id` from the cache, returning it if present.
    pub fn evict(&mut self, skill_id: &str) -> Option<FastWeightSnapshot> {
        if let Some(pos) = self.lru_order.iter().position(|k| k == skill_id) {
            self.lru_order.remove(pos);
        }
        if self.active_skill_id.as_deref() == Some(skill_id) {
            self.active_skill_id = None;
        }
        self.entries.remove(skill_id)
    }

    fn touch_lru(&mut self, key: &str) {
        if let Some(pos) = self.lru_order.iter().position(|k| k == key) {
            self.lru_order.remove(pos);
        }
        self.lru_order.push_back(key.to_string());
    }
}

fn f32_slice_to_le_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len().saturating_mul(4));
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn tensor_view_to_f32(name: &str, view: &TensorView<'_>) -> Result<Vec<f32>> {
    match view.dtype() {
        Dtype::F32 => {
            let bytes = view.data();
            if bytes.len() % 4 != 0 {
                bail!(
                    "tensor '{name}' F32 byte length {} not divisible by 4",
                    bytes.len()
                );
            }
            let mut out = Vec::with_capacity(bytes.len() / 4);
            for chunk in bytes.chunks_exact(4) {
                out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
            }
            Ok(out)
        }
        Dtype::BF16 => {
            let bytes = view.data();
            if bytes.len() % 2 != 0 {
                bail!(
                    "tensor '{name}' BF16 byte length {} not divisible by 2",
                    bytes.len()
                );
            }
            let mut out = Vec::with_capacity(bytes.len() / 2);
            for chunk in bytes.chunks_exact(2) {
                let bits = (u16::from_le_bytes([chunk[0], chunk[1]]) as u32) << 16;
                out.push(f32::from_bits(bits));
            }
            Ok(out)
        }
        other => Err(anyhow!(
            "tensor '{name}' has unsupported dtype {other:?}; expected F32 or BF16"
        )),
    }
}

fn atomic_write_bytes(path: &Path, bytes: &[u8], fallback_stem: &str) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).with_context(|| {
                format!("failed to create parent directory {}", parent.display())
            })?;
        }
    }
    let seq = TMP_FILE_COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp_name = format!(
        ".{}.tmp.{}.{}",
        path.file_name()
            .and_then(|s| s.to_str())
            .unwrap_or(fallback_stem),
        std::process::id(),
        seq
    );
    let tmp_path = path.with_file_name(tmp_name);
    fs::write(&tmp_path, bytes)
        .with_context(|| format!("failed to write temp file {}", tmp_path.display()))?;
    fs::rename(&tmp_path, path).with_context(|| {
        format!(
            "failed to atomically rename {} -> {}",
            tmp_path.display(),
            path.display()
        )
    })?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;
    use tempfile::TempDir;

    fn l2_norm(xs: &[f32]) -> f32 {
        xs.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt() as f32
    }

    fn make_deterministic_skill(skill_idx: usize, dim: usize, rank: usize) -> SteeringSkill {
        let mut basis = vec![0.0_f32; rank * dim];
        for k in 0..rank {
            for j in 0..dim {
                let phase = ((skill_idx * 37 + k * 19 + j * 13 + 7) % 101) as f32 / 101.0 - 0.5;
                basis[k * dim + j] = phase * 0.25;
            }
        }
        let mut weights = vec![0.0_f32; rank];
        for (k, w) in weights.iter_mut().enumerate() {
            *w = ((skill_idx * 11 + k * 7 + 3) % 23) as f32 / 23.0 - 0.35;
        }
        SteeringSkill::new(format!("skill_{skill_idx:02}"), dim, rank, basis, weights).unwrap()
    }

    #[test]
    fn steering_skill_safetensors_mmap_bit_exact_roundtrip() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("organs/skill_alpha.safetensors");
        let skill = make_deterministic_skill(3, 1024, 8);

        skill.save_safetensors(&path).unwrap();
        let loaded = SteeringSkill::load_safetensors_mmap(&path, "skill_03").unwrap();

        assert_eq!(loaded.skill_id, skill.skill_id);
        assert_eq!(loaded.dim, 1024);
        assert_eq!(loaded.rank, 8);
        assert_eq!(loaded.weights.len(), 8);
        assert_eq!(loaded.basis.len(), 8 * 1024);

        for (a, b) in skill.basis.iter().zip(loaded.basis.iter()) {
            assert_eq!(a.to_bits(), b.to_bits(), "basis bit-exact mismatch");
        }
        for (a, b) in skill.weights.iter().zip(loaded.weights.iter()) {
            assert_eq!(a.to_bits(), b.to_bits(), "weights bit-exact mismatch");
        }
    }

    #[test]
    fn steering_injector_blends_20_skills_sub_200us_bounded_and_collision_free() {
        let dim = 1024;
        let rank = 8;
        let mut injector = SteeringInjector::new(dim);

        let dir = TempDir::new().unwrap();
        let mut ids = Vec::with_capacity(20);
        for s in 0..20 {
            let skill = make_deterministic_skill(s, dim, rank);
            let p = dir.path().join(format!("skill_{s:02}.safetensors"));
            skill.save_safetensors(&p).unwrap();
            injector.load_skill_mmap(&p, &skill.skill_id).unwrap();
            ids.push(skill.skill_id);
        }
        assert_eq!(injector.len(), 20);

        // Verify zero collisions: replacing one skill does not alter any other skill's output.
        let mut h_before = vec![0.0_f32; dim];
        let norm_s1_before = injector.inject_blended(&mut h_before, &[("skill_01", 1.0)], 100.0);
        assert!(norm_s1_before > 0.0);

        let replacement = make_deterministic_skill(99, dim, rank);
        let replacement = SteeringSkill::new(
            "skill_00",
            dim,
            rank,
            replacement.basis,
            replacement.weights,
        )
        .unwrap();
        injector.register_skill(replacement).unwrap();

        let mut h_after = vec![0.0_f32; dim];
        let norm_s1_after = injector.inject_blended(&mut h_after, &[("skill_01", 1.0)], 100.0);
        assert_eq!(norm_s1_before.to_bits(), norm_s1_after.to_bits());
        assert_eq!(h_before, h_after);

        // Verify mathematical exactness against explicit sum_s alpha_s * sum_k w_{s,k} * v_{s,k}
        // with norm clamping enforced.
        let active: Vec<(&str, f32)> = ids
            .iter()
            .enumerate()
            .map(|(i, id)| (id.as_str(), 0.5 + (i as f32) * 0.1))
            .collect();

        let mut expected_delta = vec![0.0_f32; dim];
        for &(id, alpha) in &active {
            let sk = injector.get_skill(id).unwrap();
            for k in 0..sk.rank {
                let w = sk.weights[k];
                let row = &sk.basis[k * dim..(k + 1) * dim];
                for j in 0..dim {
                    expected_delta[j] += alpha * w * row[j];
                }
            }
        }
        let raw_norm = l2_norm(&expected_delta);
        let max_delta_norm = 1.25_f32;
        assert!(
            raw_norm > max_delta_norm,
            "test expects raw blend norm ({raw_norm}) > max_delta_norm ({max_delta_norm})"
        );

        let base_h: Vec<f32> = (0..dim).map(|i| ((i % 17) as f32 - 8.0) * 0.05).collect();
        let mut h_clamped = base_h.clone();
        let applied_norm = injector.inject_blended(&mut h_clamped, &active, max_delta_norm);
        let actual_delta: Vec<f32> = h_clamped
            .iter()
            .zip(base_h.iter())
            .map(|(&a, &b)| a - b)
            .collect();
        let actual_l2 = l2_norm(&actual_delta);

        assert!(
            actual_l2 <= max_delta_norm && actual_l2 > max_delta_norm * 0.99,
            "clamped delta norm {actual_l2} outside expected bound [0.99*{max_delta_norm}, {max_delta_norm}]"
        );
        assert!(
            (applied_norm - actual_l2).abs() < 1e-4,
            "returned norm {applied_norm} mismatched measured L2 {actual_l2}"
        );

        // Latency benchmark across 200 warm calls for 20 simultaneous skills at dim=1024.
        let mut bench_h = base_h.clone();
        let _ = injector.inject_blended(&mut bench_h, &active, max_delta_norm);

        let iters = 200u32;
        let t0 = Instant::now();
        for _ in 0..iters {
            bench_h.copy_from_slice(&base_h);
            let n = injector.inject_blended(&mut bench_h, &active, max_delta_norm);
            std::hint::black_box(n);
        }
        let avg_us = t0.elapsed().as_secs_f64() * 1_000_000.0 / (iters as f64);
        assert!(
            avg_us < 200.0,
            "inject_blended across 20 skills (dim=1024) averaged {avg_us:.2} us (expected < 200 us)"
        );
    }

    #[test]
    fn fast_weight_snapshot_mmap_roundtrip_and_sub_200us_cortex_swap() {
        let dim = 1024;
        let mut source_cortex = TitansFastWeightCortex::new(dim);
        source_cortex.surprise_threshold = 0.05;

        // Train a deterministic associative mapping in `source_cortex`.
        let key: Vec<f32> = (0..dim).map(|i| ((i % 29) as f32 - 14.0) * 0.02).collect();
        let val: Vec<f32> = (0..dim).map(|i| ((i % 19) as f32 - 9.0) * 0.03).collect();
        assert!(source_cortex.update_from_surprise(&key, &val, 0.9));
        assert!(source_cortex.update_from_surprise(&key, &val, 0.8));

        let probe: Vec<f32> = (0..dim).map(|i| ((i % 23) as f32 - 11.0) * 0.04).collect();
        let expected_modulated = source_cortex.modulate(&probe);

        let snapshot = FastWeightSnapshot::new(
            "coder_skill",
            dim,
            source_cortex.fast_weights.clone(),
        )
        .unwrap();

        let dir = TempDir::new().unwrap();
        let snap_path = dir.path().join("fast_weight_snapshot.safetensors");
        snapshot.save_safetensors(&snap_path).unwrap();

        let mut pager = FastWeightSnapshotPager::new(dim, 4);
        let mut target_cortex = TitansFastWeightCortex::new(dim);
        // Seed non-zero stale weights & momentum in target_cortex to verify full atomic replacement.
        target_cortex.fast_weights.fill(3.25);
        target_cortex.momentum.fill(-1.75);
        target_cortex.updates_applied = 42;

        // Warm once to fault in mmap pages, then measure repeated swap latency.
        let _ = pager
            .swap_from_path_mmap(&snap_path, "coder_skill", &mut target_cortex)
            .unwrap();

        // Measure the steady-state swap budget with a median across 20 swaps;
        // a single scheduler/APFS spike under a full-workspace test run can
        // exceed 200 us even when the hot path is within budget.
        let mut swap_us = Vec::with_capacity(20);
        for _ in 0..20 {
            let latency_us = pager.swap_to_skill("coder_skill", &mut target_cortex).unwrap();
            swap_us.push(latency_us);
        }
        swap_us.sort_unstable();
        let median_swap_us = swap_us[swap_us.len() / 2];
        assert!(
            median_swap_us < 200,
            "FastWeightSnapshot median swap latency {median_swap_us} us exceeded 200 us budget (samples={swap_us:?})"
        );
        assert_eq!(pager.active_skill(), Some("coder_skill"));
        assert_eq!(target_cortex.updates_applied, 0);
        assert!(target_cortex.momentum.iter().all(|&m| m == 0.0));

        // Bit-exact matrix match and identical associative modulation.
        for (a, b) in source_cortex
            .fast_weights
            .iter()
            .zip(target_cortex.fast_weights.iter())
        {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        let actual_modulated = target_cortex.modulate(&probe);
        assert_eq!(actual_modulated, expected_modulated);
    }

    #[test]
    fn fast_weight_snapshot_pager_evicts_lru_and_rejects_dim_mismatch() {
        let dim = 16;
        let mut pager = FastWeightSnapshotPager::new(dim, 2);

        let s1 = FastWeightSnapshot::new("s1", dim, vec![1.0; dim * dim]).unwrap();
        let s2 = FastWeightSnapshot::new("s2", dim, vec![2.0; dim * dim]).unwrap();
        let s3 = FastWeightSnapshot::new("s3", dim, vec![3.0; dim * dim]).unwrap();

        pager.register_snapshot(s1).unwrap();
        pager.register_snapshot(s2).unwrap();

        // Touch s1 so s2 becomes least-recently-used.
        let mut cortex = TitansFastWeightCortex::new(dim);
        pager.swap_to_skill("s1", &mut cortex).unwrap();
        assert_eq!(cortex.fast_weights[0], 1.0);

        pager.register_snapshot(s3).unwrap();
        assert!(pager.contains("s1"));
        assert!(!pager.contains("s2"));
        assert!(pager.contains("s3"));

        let wrong_dim = FastWeightSnapshot::new("bad", 8, vec![0.0; 64]).unwrap();
        assert!(pager.register_snapshot(wrong_dim).is_err());

        let mut wrong_cortex = TitansFastWeightCortex::new(8);
        assert!(pager.swap_to_skill("s1", &mut wrong_cortex).is_err());
    }
}

// SPDX-License-Identifier: Apache-2.0
//! Tier 3 Online Plasticity: `TitansFastWeightCortex`, `RelationalGraph`, and
//! append-only `surprise_replay.jsonl` emission.
//!
//! Pure Rust implementation designed for deterministic, bounded-latency
//! mid-session adaptation and post-KV relational tension tracking.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::ops::{Deref, DerefMut};
use std::path::Path;
use std::sync::{Arc, LazyLock, Mutex};

use anyhow::Context;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

const ZERO_CACHE_MAX_LEN: usize = 16 * 1024 * 1024;
const ZERO_CACHE_MAX_ENTRIES: usize = 8;

/// Copy-on-write shared `f32` matrix buffer (`O(1)` snapshot swap, wire-identical to `Vec<f32>`).
///
/// Reading and slice operations stay zero-overhead via `Deref<Target = [f32]>`; any mutation
/// through `DerefMut` triggers `Arc::make_mut` so cached snapshots and shared zero buffers
/// remain strictly immutable.
#[derive(Debug, Clone, PartialEq)]
pub struct CowF32Buffer(Arc<Vec<f32>>);

impl CowF32Buffer {
    /// Wrap an owned `Vec<f32>` without copying.
    #[inline]
    pub fn from_vec(v: Vec<f32>) -> Self {
        Self(Arc::new(v))
    }

    /// Return a zero-initialized shared buffer of length `len` in `O(1)` for cached sizes.
    pub fn zeroed_shared(len: usize) -> Self {
        if len == 0 {
            return Self(Arc::new(Vec::new()));
        }
        if len > ZERO_CACHE_MAX_LEN {
            return Self(Arc::new(vec![0.0_f32; len]));
        }
        static ZERO_CACHE: LazyLock<Mutex<HashMap<usize, Arc<Vec<f32>>>>> =
            LazyLock::new(|| Mutex::new(HashMap::new()));
        let mut cache = ZERO_CACHE.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(buf) = cache.get(&len) {
            return Self(Arc::clone(buf));
        }
        let buf = Arc::new(vec![0.0_f32; len]);
        if cache.len() >= ZERO_CACHE_MAX_ENTRIES {
            if let Some(&evict_key) = cache.keys().next() {
                cache.remove(&evict_key);
            }
        }
        cache.insert(len, Arc::clone(&buf));
        Self(buf)
    }

    /// Share this buffer in `O(1)` via an atomic reference-count increment.
    #[inline]
    pub fn share(&self) -> Self {
        Self(Arc::clone(&self.0))
    }
}

impl Deref for CowF32Buffer {
    type Target = [f32];
    #[inline]
    fn deref(&self) -> &[f32] {
        self.0.as_slice()
    }
}

impl DerefMut for CowF32Buffer {
    #[inline]
    fn deref_mut(&mut self) -> &mut [f32] {
        Arc::make_mut(&mut self.0).as_mut_slice()
    }
}

impl<'a> IntoIterator for &'a CowF32Buffer {
    type Item = &'a f32;
    type IntoIter = std::slice::Iter<'a, f32>;
    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.0.iter()
    }
}

impl<'a> IntoIterator for &'a mut CowF32Buffer {
    type Item = &'a mut f32;
    type IntoIter = std::slice::IterMut<'a, f32>;
    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        Arc::make_mut(&mut self.0).iter_mut()
    }
}

impl From<Vec<f32>> for CowF32Buffer {
    #[inline]
    fn from(v: Vec<f32>) -> Self {
        Self::from_vec(v)
    }
}

impl PartialEq<Vec<f32>> for CowF32Buffer {
    #[inline]
    fn eq(&self, other: &Vec<f32>) -> bool {
        self.0.as_slice() == other.as_slice()
    }
}

impl PartialEq<[f32]> for CowF32Buffer {
    #[inline]
    fn eq(&self, other: &[f32]) -> bool {
        self.0.as_slice() == other
    }
}

impl Serialize for CowF32Buffer {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.0.as_slice().serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for CowF32Buffer {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        Vec::<f32>::deserialize(deserializer).map(Self::from_vec)
    }
}

/// Default surprise threshold gating Titans fast-weight updates.
pub const DEFAULT_SURPRISE_THRESHOLD: f32 = 0.35;
/// Default momentum decay factor (`eta`).
pub const DEFAULT_ETA: f32 = 0.85;
/// Default fast-weight update step size (`theta`).
pub const DEFAULT_THETA: f32 = 0.15;
/// Default weight decay factor (`alpha_decay`).
pub const DEFAULT_ALPHA_DECAY: f32 = 0.02;
/// Maximum Frobenius norm of the momentum buffer after any update.
pub const MAX_MOMENTUM_FROB_NORM: f32 = 64.0;

/// Titans-style surprise-gated associative fast-weight cortex for residual-stream modulation.
///
/// Maintains a `dim x dim` fast-weight matrix `M` and momentum buffer `S`.
/// Modulation applies `h_mid + M @ h_mid` with a single output allocation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TitansFastWeightCortex {
    pub dim: usize,
    pub fast_weights: CowF32Buffer,
    pub momentum: CowF32Buffer,
    pub eta: f32,
    pub theta: f32,
    pub alpha_decay: f32,
    pub surprise_threshold: f32,
    pub updates_applied: u64,
}

impl TitansFastWeightCortex {
    /// Construct a zero-initialized `TitansFastWeightCortex` for hidden dimension `dim`.
    pub fn new(dim: usize) -> Self {
        let len = dim.saturating_mul(dim);
        Self {
            dim,
            fast_weights: CowF32Buffer::zeroed_shared(len),
            momentum: CowF32Buffer::zeroed_shared(len),
            eta: DEFAULT_ETA,
            theta: DEFAULT_THETA,
            alpha_decay: DEFAULT_ALPHA_DECAY,
            surprise_threshold: DEFAULT_SURPRISE_THRESHOLD,
            updates_applied: 0,
        }
    }

    /// Apply residual-stream fast-weight modulation: `h_mid + fast_weights @ h_mid`.
    ///
    /// Performs zero heap allocations beyond the returned output vector.
    /// If `h_mid.len() != self.dim`, returns an unmodified copy of `h_mid`.
    #[inline]
    pub fn modulate(&self, h_mid: &[f32]) -> Vec<f32> {
        if self.dim == 0
            || h_mid.len() != self.dim
            || self.fast_weights.len() != self.dim.saturating_mul(self.dim)
        {
            return h_mid.to_vec();
        }

        let dim = self.dim;
        let mut out = Vec::with_capacity(dim);
        for (i, &h_i) in h_mid.iter().enumerate() {
            let row = &self.fast_weights[i * dim..(i + 1) * dim];
            let mut acc = 0.0_f32;
            for (&w, &x) in row.iter().zip(h_mid.iter()) {
                acc += w * x;
            }
            out.push(h_i + acc);
        }
        out
    }

    /// Apply a surprise-gated Titans associative update when `surprise >= self.surprise_threshold`.
    ///
    /// Computes the outer-product gradient `grad = (M @ k - v) ⊗ k` and updates:
    /// - `S_t = eta * S_{t-1} - theta * grad`
    /// - `M_t = (1 - alpha_decay) * M_{t-1} + S_t`
    ///
    /// Returns `true` if the update was applied, or `false` if gated out or dimensions mismatch.
    pub fn update_from_surprise(&mut self, key: &[f32], value: &[f32], surprise: f32) -> bool {
        if !surprise.is_finite()
            || surprise < self.surprise_threshold
            || self.dim == 0
            || key.len() != self.dim
            || value.len() != self.dim
        {
            return false;
        }
        if !self.surprise_threshold.is_finite()
            || !self.eta.is_finite()
            || !self.theta.is_finite()
            || self.theta < 0.0
            || !self.alpha_decay.is_finite()
            || !(0.0..=1.0).contains(&self.alpha_decay)
        {
            return false;
        }

        let dim = self.dim;
        let expected_len = dim.saturating_mul(dim);
        if self.fast_weights.len() != expected_len || self.momentum.len() != expected_len {
            return false;
        }
        if key.iter().any(|v| !v.is_finite())
            || value.iter().any(|v| !v.is_finite())
            || self.fast_weights.iter().any(|v| !v.is_finite())
            || self.momentum.iter().any(|v| !v.is_finite())
        {
            return false;
        }

        let retain = 1.0_f32 - self.alpha_decay;
        // Atomic update: compute the new momentum/weights into scratch buffers and
        // commit only if every value stays finite (clean rollback on divergence).
        let mut new_s = self.momentum.to_vec();
        for (i, &v_i) in value.iter().enumerate() {
            let row_start = i * dim;
            let row_end = row_start + dim;

            let mut mk_i = 0.0_f32;
            for (&m_ij, &k_j) in self.fast_weights[row_start..row_end].iter().zip(key.iter()) {
                mk_i += m_ij * k_j;
            }
            let err_i = mk_i - v_i;
            if !err_i.is_finite() {
                return false;
            }
            for (j, &k_j) in key.iter().enumerate() {
                let grad_ij = err_i * k_j;
                let s_new = self.eta * self.momentum[row_start + j] - self.theta * grad_ij;
                if !s_new.is_finite() {
                    return false;
                }
                new_s[row_start + j] = s_new;
            }
        }

        // Bound the momentum Frobenius norm to prevent runaway divergence.
        let mut norm_sq = 0.0_f64;
        for &v in &new_s {
            norm_sq += (v as f64) * (v as f64);
        }
        let norm = norm_sq.sqrt();
        if !norm.is_finite() {
            return false;
        }
        if norm > MAX_MOMENTUM_FROB_NORM as f64 {
            let scale = (MAX_MOMENTUM_FROB_NORM as f64 / norm) as f32;
            for v in &mut new_s {
                *v *= scale;
                if !v.is_finite() {
                    return false;
                }
            }
        }

        let mut new_w = Vec::with_capacity(expected_len);
        for i in 0..expected_len {
            let w_new = retain * self.fast_weights[i] + new_s[i];
            if !w_new.is_finite() {
                return false;
            }
            new_w.push(w_new);
        }

        self.momentum.copy_from_slice(&new_s);
        self.fast_weights.copy_from_slice(&new_w);
        self.updates_applied = self.updates_applied.saturating_add(1);
        true
    }

    /// Return the Frobenius norm `||fast_weights||_F`.
    pub fn norm_frob(&self) -> f32 {
        self.fast_weights
            .iter()
            .map(|&w| w * w)
            .sum::<f32>()
            .sqrt()
    }

    /// Reset fast weights, momentum, and update counter for a fresh session.
    pub fn reset(&mut self) {
        let len = self.dim.saturating_mul(self.dim);
        self.fast_weights = CowF32Buffer::zeroed_shared(len);
        self.momentum = CowF32Buffer::zeroed_shared(len);
        self.updates_applied = 0;
    }
}

/// Typed node in the post-KV [`RelationalGraph`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RelationalNode {
    pub id: String,
    pub kind: String,
    pub label: String,
}

/// Directed weighted edge in the post-KV [`RelationalGraph`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RelationalEdge {
    pub src: String,
    pub dst: String,
    pub rel: String,
    pub weight: f32,
}

/// Post-KV relational working-memory graph tracking entities, hypotheses, and violations.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct RelationalGraph {
    nodes: BTreeMap<String, RelationalNode>,
    edges: Vec<RelationalEdge>,
    resolved_nodes: HashSet<String>,
}

impl RelationalGraph {
    /// Create an empty `RelationalGraph`.
    pub fn new() -> Self {
        Self::default()
    }

    /// Insert or update a typed node in the graph.
    pub fn add_node(
        &mut self,
        id: impl Into<String>,
        kind: impl Into<String>,
        label: impl Into<String>,
    ) {
        let id = id.into();
        let kind = kind.into();
        let label = label.into();
        self.nodes
            .insert(id.clone(), RelationalNode { id, kind, label });
    }

    /// Insert or update a directed weighted edge `(src, dst, rel)` in the graph.
    pub fn add_edge(
        &mut self,
        src: impl Into<String>,
        dst: impl Into<String>,
        rel: impl Into<String>,
        weight: f32,
    ) {
        let src = src.into();
        let dst = dst.into();
        let rel = rel.into();
        let weight = if weight.is_finite() {
            weight.max(0.0)
        } else {
            0.0
        };

        if let Some(existing) = self
            .edges
            .iter_mut()
            .find(|e| e.src == src && e.dst == dst && e.rel == rel)
        {
            existing.weight = weight;
        } else {
            self.edges.push(RelationalEdge {
                src,
                dst,
                rel,
                weight,
            });
        }
    }

    /// Mark a node (such as a hypothesis) as resolved so it no longer adds tension.
    pub fn resolve_node(&mut self, id: &str) {
        self.resolved_nodes.insert(id.to_owned());
    }

    /// Compute total unresolved tension energy across `"violates"` edges and open hypotheses.
    ///
    /// Each `"violates"` edge contributes `edge.weight`. Each `"hypothesis"` node not
    /// explicitly resolved via [`Self::resolve_node`] and lacking a `"verified_by"`
    /// edge contributes `1.0`.
    pub fn tension_energy(&self) -> f32 {
        let mut energy = 0.0_f32;
        let mut verified_ids: HashSet<&str> = HashSet::new();

        for edge in &self.edges {
            if edge.rel == "violates" {
                energy += edge.weight.max(0.0);
            } else if edge.rel == "verified_by" {
                verified_ids.insert(edge.src.as_str());
                verified_ids.insert(edge.dst.as_str());
            }
        }

        for node in self.nodes.values() {
            if node.kind == "hypothesis"
                && !self.resolved_nodes.contains(&node.id)
                && !verified_ids.contains(node.id.as_str())
            {
                energy += 1.0;
            }
        }

        energy
    }

    /// Return the number of distinct nodes in the graph.
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Return the number of directed edges in the graph.
    pub fn edge_count(&self) -> usize {
        self.edges.len()
    }

    /// Look up a node by identifier.
    pub fn get_node(&self, id: &str) -> Option<&RelationalNode> {
        self.nodes.get(id)
    }

    /// Return a slice of all edges in insertion order.
    pub fn edges(&self) -> &[RelationalEdge] {
        &self.edges
    }
}

/// Serializable salient surprise episode emitted for offline `soma sleep` consolidation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SurpriseEvent {
    pub timestamp_ms: u64,
    pub prompt_hash: String,
    pub surprise: f32,
    pub tension: f32,
    pub summary: String,
}

/// Append a single JSON line describing `event` to `path` (creating parent dirs if needed).
///
/// Designed for `<bundle>/plasticity/surprise_replay.jsonl` consumption by offline `soma sleep`.
pub fn append_surprise_replay(path: &Path, event: &SurpriseEvent) -> anyhow::Result<()> {
    let target = if path.is_dir() {
        path.join("surprise_replay.jsonl")
    } else {
        path.to_path_buf()
    };

    if let Some(parent) = target.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).with_context(|| {
                format!(
                    "failed to create surprise replay parent directory {}",
                    parent.display()
                )
            })?;
        }
    }

    let mut line = serde_json::to_string(event).context("failed to serialize SurpriseEvent")?;
    line.push('\n');

    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&target)
        .with_context(|| format!("failed to open surprise replay file {}", target.display()))?;
    let locked = match file.lock() {
        Ok(()) => true,
        Err(e) if e.kind() == std::io::ErrorKind::Unsupported => false,
        Err(e) => {
            return Err(e).with_context(|| {
                format!("failed to lock surprise replay file {}", target.display())
            })
        }
    };
    let result = (|| -> anyhow::Result<()> {
        file.write_all(line.as_bytes())
            .with_context(|| format!("failed to append surprise event to {}", target.display()))?;
        file.flush()
            .with_context(|| format!("failed to flush surprise replay file {}", target.display()))?;
        Ok(())
    })();
    if locked {
        let _ = file.unlock();
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{BufRead, BufReader};

    #[test]
    fn titans_update_rejects_non_finite_and_bounds_momentum() {
        let mut cortex = TitansFastWeightCortex::new(2);
        assert!(!cortex.update_from_surprise(&[f32::NAN, 0.0], &[1.0, 0.0], 0.9));
        assert_eq!(cortex.updates_applied, 0);
        assert_eq!(cortex.norm_frob(), 0.0);

        let mut cortex = TitansFastWeightCortex::new(2);
        cortex.theta = 1.0e30;
        let applied = cortex.update_from_surprise(&[1.0, 0.0], &[1.0, 1.0], 0.9);
        assert!(applied);
        assert!(cortex.fast_weights.iter().all(|v| v.is_finite()));
        assert!(cortex.momentum.iter().all(|v| v.is_finite()));
        let momentum_norm: f32 = cortex
            .momentum
            .iter()
            .map(|v| v * v)
            .sum::<f32>()
            .sqrt();
        assert!(momentum_norm <= MAX_MOMENTUM_FROB_NORM + 1e-2);
    }

    #[test]
    fn titans_surprise_gating_respects_threshold() {
        let mut cortex = TitansFastWeightCortex::new(4);
        let key = [1.0, 0.0, 0.0, 0.0];
        let val = [0.0, 1.0, 0.0, 0.0];

        assert!(!cortex.update_from_surprise(&key, &val, 0.20));
        assert_eq!(cortex.updates_applied, 0);
        assert_eq!(cortex.norm_frob(), 0.0);

        let modulated = cortex.modulate(&key);
        assert_eq!(modulated, key);

        assert!(cortex.update_from_surprise(&key, &val, 0.35));
        assert_eq!(cortex.updates_applied, 1);
        assert!(cortex.norm_frob() > 0.0);
    }

    #[test]
    fn titans_associative_recall_improves_after_high_surprise_updates() {
        let dim = 8;
        let mut cortex = TitansFastWeightCortex::new(dim);

        let mut key = vec![0.0_f32; dim];
        key[0] = 0.6;
        key[1] = 0.8; // unit norm: 0.36 + 0.64 = 1.0

        let mut value = vec![0.0_f32; dim];
        value[2] = 0.5;
        value[3] = -0.5;
        value[4] = std::f32::consts::FRAC_1_SQRT_2;

        let initial_mod = cortex.modulate(&key);
        let initial_delta: f32 = initial_mod
            .iter()
            .zip(&key)
            .zip(&value)
            .map(|((&m, &k), &v)| {
                let recall = m - k;
                (recall - v) * (recall - v)
            })
            .sum();

        for _ in 0..8 {
            assert!(cortex.update_from_surprise(&key, &value, 0.80));
        }
        assert_eq!(cortex.updates_applied, 8);

        let after_mod = cortex.modulate(&key);
        let after_delta: f32 = after_mod
            .iter()
            .zip(&key)
            .zip(&value)
            .map(|((&m, &k), &v)| {
                let recall = m - k;
                (recall - v) * (recall - v)
            })
            .sum();

        assert!(
            after_delta < initial_delta * 0.25,
            "expected recall error to drop significantly: initial={initial_delta}, after={after_delta}"
        );

        cortex.reset();
        assert_eq!(cortex.updates_applied, 0);
        assert_eq!(cortex.norm_frob(), 0.0);
    }

    #[test]
    fn relational_graph_tension_tracks_violations_and_open_hypotheses() {
        let mut graph = RelationalGraph::new();
        assert_eq!(graph.node_count(), 0);
        assert_eq!(graph.edge_count(), 0);
        assert_eq!(graph.tension_energy(), 0.0);

        graph.add_node("fn_a", "entity", "fn_a");
        graph.add_node("inv_1", "invariant", "no_overflow");
        graph.add_edge("fn_a", "inv_1", "depends_on", 1.0);
        assert_eq!(graph.node_count(), 2);
        assert_eq!(graph.edge_count(), 1);
        assert_eq!(graph.tension_energy(), 0.0);

        graph.add_node("hyp_1", "hypothesis", "bounds check might be missing");
        graph.add_edge("fn_a", "inv_1", "violates", 0.75);
        assert!((graph.tension_energy() - 1.75).abs() < 1e-6);

        graph.add_node("hyp_2", "hypothesis", "unaligned DMA buffer");
        assert!((graph.tension_energy() - 2.75).abs() < 1e-6);

        // Resolving hyp_1 via verified_by edge and hyp_2 directly drops hypothesis tension.
        graph.add_edge("hyp_1", "test_1", "verified_by", 1.0);
        graph.resolve_node("hyp_2");
        assert!((graph.tension_energy() - 0.75).abs() < 1e-6);
    }

    #[test]
    fn surprise_replay_append_round_trip() {
        let dir = tempfile::tempdir().expect("tempdir");
        let replay_path = dir.path().join("plasticity").join("surprise_replay.jsonl");

        let e1 = SurpriseEvent {
            timestamp_ms: 1_700_000_000_001,
            prompt_hash: "blake3:aaaa1111".to_owned(),
            surprise: 0.72,
            tension: 1.5,
            summary: "register clobber on ISR path".to_owned(),
        };
        let e2 = SurpriseEvent {
            timestamp_ms: 1_700_000_000_002,
            prompt_hash: "blake3:bbbb2222".to_owned(),
            surprise: 0.91,
            tension: 2.25,
            summary: "stack guard invariant violated".to_owned(),
        };

        append_surprise_replay(&replay_path, &e1).expect("append e1");
        append_surprise_replay(&replay_path, &e2).expect("append e2");

        let file = fs::File::open(&replay_path).expect("open replay");
        let lines: Vec<String> = BufReader::new(file)
            .lines()
            .collect::<Result<Vec<_>, _>>()
            .expect("read lines");
        assert_eq!(lines.len(), 2);

        let d1: SurpriseEvent = serde_json::from_str(&lines[0]).expect("parse e1");
        let d2: SurpriseEvent = serde_json::from_str(&lines[1]).expect("parse e2");
        assert_eq!(d1, e1);
        assert_eq!(d2, e2);
    }
}
